"""The hourly server cleanup job: its order, its locks, its report, its silence and its failures.

Every test uses fake time, fake room readers, fake worktree results and a fake `ssh`. The locks and the report
state are real files in the temporary home, so lock contention is real. No test contacts a server.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import importlib.util
import json
import os
import re
import runpy
import shlex
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

fcntl = pytest.importorskip("fcntl")
pwd = pytest.importorskip("pwd")

from cron.scripts import server_cleanup  # noqa: E402
from hermes_cli import kanban_db, release_cmd  # noqa: E402
from hermes_cli.server_cleanup_room import DOCKER_DF_COMMAND, DOCKER_ROOM_KIB, RoomMargin  # noqa: E402
from hermes_cli.server_cleanup_worktrees import UNKNOWN, CleanupResult, Kept, Refused, Removed  # noqa: E402
from hermes_constants import get_hermes_home  # noqa: E402

_FLOCK = fcntl.flock
_OPEN = os.open
REAL_GETPWUID = pwd.getpwuid

ALIAS = "raphael-s2-runner"
S2_DIR = "/home/raphael-runner/raphael-journeys"
PRUNE = f"cd '{S2_DIR}' && ./prune_build_cache.sh"
USAGE = "usage: server_cleanup.py (takes no arguments)\n"
POISON = "/secret/dir/t_deadbeef token=hunter2 ключ \x00"
POISON_PARTS = ("/secret", "t_deadbeef", "hunter2", "ключ", "\x00")
NOW = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
GiB = 1024**3
FULL_ORDER = ["g8", "df", "worktrees", "prune", "g8", "df"]
REFUSALS = (
    "docker does not answer",
    "the runner's Docker is not rootless",
    "a build machine is running",
    "the platform build lock is held or cannot be taken",
)
STATE_LINE = "Report state could not be read or saved; a short-room warning may repeat."
LOCK_LINE = "Server cleanup did not run: its job lock could not be opened or taken. No cleanup was done."


def g8(margin):
    return RoomMargin(unit="bytes", margin=margin)


def g8_unreadable(text=POISON):
    return RoomMargin(unit="bytes", unreadable=text)


def df(kib):
    """What the runner's `df` answers when Docker's room margin is exactly `kib` KiB."""
    return f"Avail\n{(DOCKER_ROOM_KIB + kib) * 1024}\n"


def prune_ok(before, after, room=None):
    """What prune_build_cache.sh prints on success: its outcome word follows its own final reading."""
    if room is None:
        room = "ok" if isinstance(after, int) and after >= DOCKER_ROOM_KIB else "short"
    return f"before: {before}\nafter: {after}\nroom {room}\n"


def refusal_stderr(reason):
    return f"prune_build_cache: {reason}; nothing was changed\n"


def result(removed=(), kept=(), refused=(), refusal=None):
    return CleanupResult(tuple(removed), tuple(kept), tuple(refused), refusal)


@dataclass
class Reply:
    code: int = 0
    out: str = ""
    err: str = ""


@dataclass
class Run:
    code: int
    out: str
    err: str


def is_free(path) -> bool:
    try:
        fd = _OPEN(path, os.O_RDONLY)
    except FileNotFoundError:
        return True
    try:
        _FLOCK(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


@contextlib.contextmanager
def hold(path):
    fd = _OPEN(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        _FLOCK(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def tree(root, skip=()):
    """Every entry under `root` with its content, so a run that must change nothing can be compared."""
    seen = {}
    for base, dirs, files in os.walk(root):
        for name in sorted(dirs + files):
            path = Path(base, name)
            rel = path.relative_to(root).as_posix()
            if rel in skip:
                continue
            if path.is_symlink():
                seen[rel] = ("link", os.readlink(path))
            elif path.is_dir():
                seen[rel] = ("dir",)
            else:
                seen[rel] = ("file", path.stat().st_mtime_ns, path.read_bytes())
    return seen


class World:
    """The merged parts and the runner, faked; the home, the settings and the locks, real."""

    def __init__(self, monkeypatch):
        self.home = get_hermes_home()
        self.job_lock = self.home / "cron" / "server_cleanup.lock"
        self.state = self.home / "cron" / "server_cleanup_state.json"
        self.journeys_lock = self.home / "journeys" / "run.lock"
        self.settings = self.home / "journeys" / "settings"
        (self.home / "cron").mkdir(parents=True, exist_ok=True)
        (self.home / "journeys").mkdir(parents=True, exist_ok=True)
        self.journeys_lock.write_bytes(b"")
        self.write_settings(f"JOURNEY_RUNNER_SSH={ALIAS}\n")
        self.reader = object()
        self.monkeypatch = monkeypatch
        self.violations: list[str] = []
        self.fresh()
        monkeypatch.setattr(server_cleanup, "_g8_reader", lambda: self.reader)
        monkeypatch.setattr(server_cleanup, "g8_margin", self._g8_margin)
        monkeypatch.setattr(server_cleanup, "remove_finished_worktrees", self._cleanup)
        monkeypatch.setattr(subprocess, "run", self._ssh)

    def fresh(self, **queues):
        """A new run: every read met by 2 GiB (G8) and 5 GiB (Docker), a flat prune, nothing to clean."""
        self.events: list[str] = []
        self.seen: dict[tuple[str, int], dict] = {}
        self.hooks: dict[tuple[str, int], object] = {}
        self.ssh_calls: list[tuple[list[str], dict]] = []
        self.g8 = [g8(2 * GiB), g8(2 * GiB)]
        self.df = [df(5 * 1024 * 1024), df(5 * 1024 * 1024)]
        self.prune = [prune_ok(5_000_000, 5_000_000)]
        self.cleanup = [result()]
        self.cleanup_saw: list[dict] = []
        for name, items in queues.items():
            setattr(self, name, list(items))

    def write_settings(self, text):
        self.settings.write_text(text, encoding="utf-8")

    def skip_server2(self):
        self.df = []
        self.prune = []

    def state_json(self):
        return json.loads(self.state.read_text(encoding="utf-8"))

    def _event(self, name):
        self.events.append(name)
        nth = self.events.count(name)
        self.seen[(name, nth)] = {
            "journeys_held": not is_free(self.journeys_lock),
            "job_held": not is_free(self.job_lock),
        }
        hook = self.hooks.get((name, nth))
        if hook is not None:
            hook()

    def _next(self, queue, name):
        if not queue:
            self.violations.append(f"unexpected {name} call")
            raise AssertionError(f"unexpected {name} call")
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def _g8_margin(self, reader):
        if reader is not self.reader:
            self.violations.append("g8 read through another reader")
        self._event("g8")
        return self._next(self.g8, "g8")

    def _cleanup(self, *args, **kwargs):
        if args or kwargs:
            self.violations.append("worktree cleanup called with arguments")
        try:
            root = kanban_db.kanban_home()  # the folder the real cleanup would take its checkout and boards from
        except Exception as error:
            root = error
        self.cleanup_saw.append({"variable": os.environ.get("HERMES_KANBAN_HOME"), "root": root})
        self._event("worktrees")
        return self._next(self.cleanup, "worktrees")

    def _ssh(self, argv, **kwargs):
        self.ssh_calls.append((list(argv), dict(kwargs)))
        if any(kwargs.get(name) for name in ("text", "encoding", "errors", "universal_newlines")):
            self.violations.append("the ssh output was asked for as text, which translates its line endings")
        command = argv[-1] if argv else ""
        if command == DOCKER_DF_COMMAND:
            kind, queue = "df", self.df
        elif "prune_build_cache.sh" in command:
            kind, queue = "prune", self.prune
        else:
            self.violations.append("an ssh command the job must not run")
            raise AssertionError("an ssh command the job must not run")
        self._event(kind)
        item = self._next(queue, kind)
        if isinstance(item, Reply):
            return subprocess.CompletedProcess(argv, item.code, item.out.encode("utf-8"), item.err.encode("utf-8"))
        return subprocess.CompletedProcess(argv, 0, item.encode("utf-8"), b"")


@pytest.fixture
def world(monkeypatch):
    built = World(monkeypatch)
    yield built
    assert built.violations == []


def go(capsys, *, now=NOW, argv=()):
    code = server_cleanup.main(list(argv), now=now)
    out, err = capsys.readouterr()
    return Run(code, out, err)


# The job takes the home of its account from the user database, not from HOME. Every test has an account of its own: the
# database entry holds `tmp_path/account` and HERMES_HOME is `.hermes` in it. In this process the database is patched. A
# fresh interpreter that is expected to RUN gets that entry from a test-only start-up module (sitecustomize.py on
# PYTHONPATH, or a .pth in a cold environment) that reads ACCOUNT_VARIABLE; one that is expected to REFUSE reads the real
# database, and `real_account_folder()` is what the premise "this is not the folder under test" compares with. The same
# module gives a job process the free disk space that FREE_VARIABLE names (every `shutil.disk_usage` answers it), so that
# a test can put the room margin of G8 on the one-byte edge.
ACCOUNT_VARIABLE = "SERVER_CLEANUP_TEST_ACCOUNT_HOME"
FREE_VARIABLE = "SERVER_CLEANUP_TEST_FREE_BYTES"
ACCOUNT_STARTUP = f'''"""Test-only: the user database and the free disk space of a job process that is expected to run."""
import os
import pwd

_home = os.environ.get({ACCOUNT_VARIABLE!r})
if _home is not None:
    pwd.getpwuid = lambda uid: pwd.struct_passwd(("account", "x", uid, uid, "", _home, "/bin/sh"))
_free = os.environ.get({FREE_VARIABLE!r})
if _free is not None:
    import collections
    import shutil

    _usage = collections.namedtuple("usage", "total used free")
    shutil.disk_usage = lambda path: _usage(int(_free), 0, int(_free))
'''


def account_entry(home, uid=0):
    return pwd.struct_passwd(("account", "x", uid, uid, "", str(home), "/bin/sh"))


def database_says(monkeypatch, home):
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: account_entry(home, uid))


def real_account_folder():
    try:
        return Path(REAL_GETPWUID(os.getuid()).pw_dir) / ".hermes"
    except (KeyError, OSError):
        return None


def account_site(tmp_path):
    """The folder with the start-up module; made once, so that no later call changes a file a test has snapshotted."""
    site = tmp_path / "account-site"
    if not site.exists():
        site.mkdir()
        (site / "sitecustomize.py").write_text(ACCOUNT_STARTUP)
    return site


@pytest.fixture(autouse=True)
def account(tmp_path, monkeypatch, _hermetic_environment):
    home = tmp_path / "account"
    database_says(monkeypatch, home)
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    account_site(tmp_path)
    return home


def assert_silent(run):
    assert (run.code, run.out, run.err) == (0, "", "")


WORKTREE_LINES = (
    "Worktrees: removed 2 (their branches stay), kept 2, refused 1.\n"
    "Size of the removed worktrees: 1.5 GB reported, plus 1 with an unknown size.\n"
    "Kept with unsaved changes: 1 (kept so that no work is lost).\n"
    "Kept as not eligible for removal: 1.\n"
    "Refused because it is a symbolic link: 1.\n"
)
PRUNE_ROSE = (
    "Build-cache prune: completed. Free space rose by 6.1 GB between its two readings; "
    "this is a net change, not a count of bytes removed.\n"
)
GOLDEN = {
    "recovered": (
        "Server cleanup report, 2026-12-09 14:00 UTC\n"
        "\n"
        "Server 1 (platform host)\n"
        "Release room check (G8): before 1.2 GB short, after 0.0 GB spare (met).\n"
        + WORKTREE_LINES
        + "\n"
        "Server 2 (runner)\n"
        "Docker room check for a journeys refresh, target 28 GiB (30.1 GB): "
        "before 3.2 GB short, after 4.3 GB spare (met).\n" + PRUNE_ROSE
    ),
    "still_short": (
        "Server cleanup report, 2026-12-09 14:00 UTC\n"
        "\n"
        "Short on room after cleanup:\n"
        "- Server 1: 1.5 GB short of the release room check (G8).\n"
        "- Server 2: 2.1 GB short of the 28 GiB (30.1 GB) journeys refresh target.\n"
        "\n"
        "Server 1 (platform host)\n"
        "Release room check (G8): before 1.2 GB short, after 1.5 GB short (not met).\n"
        + WORKTREE_LINES
        + "\n"
        "Server 2 (runner)\n"
        "Docker room check for a journeys refresh, target 28 GiB (30.1 GB): "
        "before 3.2 GB short, after 2.1 GB short (not met).\n" + PRUNE_ROSE
    ),
}


# --- the full run: order, shapes, units, wording ---


@pytest.mark.parametrize("case", ["recovered", "still_short"])
def test_full_run_reports_both_servers(world, capsys, case):
    short = case == "still_short"
    world.g8 = [g8(-1_234_567_890), g8(-1_500_000_000 if short else 0)]
    world.df = [df(-3_145_728), df(-2_097_152 if short else 4_194_304)]
    world.prune = [prune_ok(5_000_000, 11_000_000)]
    world.cleanup = [
        result(
            removed=[Removed("t_aaaa1111", 1_500_000_000), Removed("t_bbbb2222", UNKNOWN)],
            kept=[Kept("t_cccc3333", "unsaved changes"), Kept("t_dddd4444", "not finished")],
            refused=[Refused("t_eeee5555", "is a symbolic link")],
        )
    ]
    run = go(capsys)
    assert run.code == 0
    assert world.events == FULL_ORDER
    assert run.out == GOLDEN[case]
    assert run.err == ""
    assert re.search(r"t_[0-9a-f]{4}", run.out) is None


# --- the two early exits ---


@pytest.mark.parametrize(
    "argv",
    [["x"], ["--help"], ["-h"], [""], ["a", "b"], ["ключ"], ["a\x00b"], [POISON], ["-"], ["--"]],
)
def test_rejects_arguments_before_work(world, capsys, argv):
    before = tree(world.home)
    run = go(capsys, argv=argv)
    assert (run.code, run.out, run.err) == (2, "", USAGE)
    assert world.events == []
    assert world.ssh_calls == []
    assert not world.job_lock.exists() and not world.state.exists()
    assert tree(world.home) == before


def test_entry_point_reads_its_arguments_from_the_command_line(world, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["server_cleanup.py", "x"])
    assert server_cleanup.main(now=NOW) == 2
    assert capsys.readouterr() == ("", USAGE)
    assert world.events == []
    monkeypatch.setattr(sys, "argv", ["server_cleanup.py"])
    assert server_cleanup.main(now=NOW) == 0
    assert capsys.readouterr() == ("", "")
    assert world.events == FULL_ORDER
    monkeypatch.setattr(sys, "argv", ["server_cleanup.py", POISON])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(server_cleanup.__file__, run_name="__main__")
    assert exited.value.code == 2
    assert capsys.readouterr() == ("", USAGE)
    assert world.events == FULL_ORDER


def test_overlapping_job_exits_silently(world, capsys):
    with hold(world.job_lock):
        inode = world.job_lock.stat().st_ino
        before = tree(world.home)
        assert_silent(go(capsys))
        assert world.events == [] and world.ssh_calls == []
        assert tree(world.home) == before
        assert not world.state.exists()
        assert is_free(world.journeys_lock)
    assert world.job_lock.stat().st_ino == inode
    assert_silent(go(capsys))
    assert world.events == FULL_ORDER

    inner = []

    def second_job():
        inner.append((server_cleanup.main([], now=NOW), capsys.readouterr(), list(world.events)))

    world.fresh()
    world.hooks[("worktrees", 1)] = second_job
    assert_silent(go(capsys))
    assert inner == [(0, ("", ""), ["g8", "df", "worktrees"])]
    assert world.events == FULL_ORDER


# --- the journeys lock: skip when held, hold through the prune, release on every exit ---


def test_journeys_lock_held_skips_server2_prune(world, capsys):
    world.df = [df(1), df(1)]
    world.prune = []
    world.cleanup = [result(removed=[Removed("t_aaaa1111", 2_000_000_000)])]
    with hold(world.journeys_lock):
        inode = world.journeys_lock.stat().st_ino
        run = go(capsys)
        assert not is_free(world.journeys_lock)
    assert world.journeys_lock.stat().st_ino == inode
    assert run.code == 0 and run.err == ""
    assert world.events == ["g8", "df", "worktrees", "g8", "df"]
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert "Build-cache prune: not run. A journeys run holds the run lock.\n" in run.out
    assert is_free(world.job_lock) and is_free(world.journeys_lock)

    world.fresh()
    assert_silent(go(capsys))
    assert world.events == FULL_ORDER


def locked_fds(world):
    """Whether each lock file's open descriptor is non-inheritable, by the file it points at."""
    found = {}
    if not Path("/proc/self/fd").is_dir():
        return found
    wanted = {os.path.realpath(world.journeys_lock): "journeys", os.path.realpath(world.job_lock): "job"}
    for entry in os.listdir("/proc/self/fd"):
        try:
            target = os.path.realpath(os.readlink(f"/proc/self/fd/{entry}"))
            if target in wanted:
                found[wanted[target]] = os.get_inheritable(int(entry))
        except OSError:
            continue
    return found


TROUBLE = {
    "prune timeout": ({"prune": [subprocess.TimeoutExpired("ssh", 600)]}, None),
    "prune exit 1": ({"prune": [Reply(1, "", "prune_build_cache: docker system prune failed\n")]}, None),
    "prune malformed": ({"prune": ["garbage\n"]}, None),
    "prune call broken": ({"prune": [OSError("no ssh")]}, None),
    "card 1 raises OSError": ({"cleanup": [OSError("boom")]}, None),
    "card 1 raises RuntimeError": ({"cleanup": [RuntimeError("boom")]}, None),
    "unexpected error before the prune": ({"g8": [RuntimeError("bug")]}, RuntimeError),
    "a room read raises": ({"df": [RuntimeError("bug")]}, None),
    "unexpected error after the prune": ({"g8": [g8(1), RuntimeError("bug")]}, RuntimeError),
}


def test_holds_journeys_lock_through_prune(world, capsys):
    fds = {}
    world.hooks[("prune", 1)] = lambda: fds.update(locked_fds(world))
    run = go(capsys)
    assert run.code == 0 and world.events == FULL_ORDER
    for step in [("g8", 1), ("df", 1), ("worktrees", 1), ("prune", 1)]:
        assert world.seen[step] == {"journeys_held": True, "job_held": True}, step
    for step in [("g8", 2), ("df", 2)]:
        assert world.seen[step] == {"journeys_held": False, "job_held": True}, step
    if Path("/proc/self/fd").is_dir():
        assert fds == {"journeys": False, "job": False}
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


@pytest.mark.parametrize("trouble", sorted(TROUBLE))
def test_holds_journeys_lock_through_prune_and_releases_after_failures(world, capsys, trouble):
    queues, error = TROUBLE[trouble]
    for name, items in queues.items():
        setattr(world, name, items + getattr(world, name)[len(items) :])
    journeys_inode = world.journeys_lock.stat().st_ino
    if error is None:
        assert go(capsys).code == 0
    else:
        with pytest.raises(error):
            go(capsys)
    assert is_free(world.journeys_lock) and is_free(world.job_lock)
    assert world.journeys_lock.stat().st_ino == journeys_inode
    inode = world.job_lock.stat().st_ino
    world.fresh()
    assert go(capsys).code == 0
    assert world.job_lock.stat().st_ino == inode


# --- a release at the same time ---


class ReleaseReader:
    """The five reads G8 uses and nothing else; any write or other ask is an AttributeError."""

    def __init__(self, free_answers, snapshots=(3 * GiB, 5 * GiB), environment=7 * GiB):
        self.free_answers = list(free_answers)
        self.sizes = {f"snap-{i}": size for i, size in enumerate(snapshots)}
        self.environment = environment
        self.calls: list[str] = []

    def free_disk_bytes(self):
        self.calls.append("free_disk_bytes")
        answer = self.free_answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def snapshots(self):
        self.calls.append("snapshots")
        return list(self.sizes)

    def snapshot_bytes(self, name):
        self.calls.append("snapshot_bytes")
        return self.sizes[name]

    def environment_sync_available(self):
        self.calls.append("environment_sync_available")
        return True

    def environment_snapshot_bytes(self):
        self.calls.append("environment_snapshot_bytes")
        return self.environment


def free_for(margin, snapshots=(3 * GiB, 5 * GiB), environment=7 * GiB):
    from hermes_cli.release_guards import MIN_FREE_DISK_BYTES

    return snapshots[-1] + environment + MIN_FREE_DISK_BYTES + margin - sum(snapshots[:-1])


@pytest.mark.parametrize(
    "after, expected",
    [
        (-GiB, "before 2.1 GB spare, after 1.1 GB short (not met)."),
        (0, "before 2.1 GB spare, after 0.0 GB spare (met)."),
        (OSError("the disk vanished"), "before 2.1 GB spare, after could not be measured."),
    ],
)
def test_release_overlap_keeps_release_artifacts(world, capsys, monkeypatch, after, expected):
    from hermes_cli.server_cleanup_room import g8_margin as real_g8_margin

    monkeypatch.setattr(server_cleanup, "g8_margin", real_g8_margin)
    free_after = after if isinstance(after, BaseException) else free_for(after)
    world.reader = ReleaseReader([free_for(2 * GiB), free_after])
    world.df = [df(1), df(1)]
    world.cleanup = [result(removed=[Removed("t_aaaa1111", UNKNOWN)])]
    release_files = {
        "release-snapshots/snap-0/data": b"old snapshot",
        "release-snapshots/snap-1/data": b"newest snapshot",
        "release-environment/state": b"environment",
        "release-guards.json": b"{}",
    }
    for name, content in release_files.items():
        (world.home / name).parent.mkdir(parents=True, exist_ok=True)
        (world.home / name).write_bytes(content)
    own = {"cron/server_cleanup.lock", "cron/server_cleanup_state.json"}
    release_lock = world.home / ".release.lock"
    with hold(release_lock):
        inode = release_lock.stat().st_ino
        before = tree(world.home, own)
        run = go(capsys)
        assert tree(world.home, own) == before
        assert not is_free(release_lock)
    assert release_lock.stat().st_ino == inode
    assert run.code == 0 and run.err == ""
    assert world.events == ["df", "worktrees", "prune", "df"]
    assert f"Release room check (G8): {expected}\n" in run.out
    assert set(world.reader.calls) <= {
        "free_disk_bytes",
        "snapshots",
        "snapshot_bytes",
        "environment_sync_available",
        "environment_snapshot_bytes",
    }
    for name, content in release_files.items():
        assert (world.home / name).read_bytes() == content


# --- the Server 2 route: one fixed call, the runner's own identity, finite time ---


@pytest.mark.parametrize(
    "alias, directory_line, directory",
    [
        (ALIAS, "", S2_DIR),
        (ALIAS, "JOURNEY_S2_SCRIPTS_DIR=\n", S2_DIR),
        (ALIAS, f"JOURNEY_S2_SCRIPTS_DIR={S2_DIR}\n", S2_DIR),
        (ALIAS, "JOURNEY_S2_SCRIPTS_DIR=/srv/journeys//\n", "/srv/journeys"),
        ("runner@build-2.example", "JOURNEY_S2_SCRIPTS_DIR=/srv/a.b-c_d/x\n", "/srv/a.b-c_d/x"),
        ("_s2", "", S2_DIR),
    ],
)
def test_server2_runner_and_time_bound(world, capsys, alias, directory_line, directory):
    world.write_settings(f"JOURNEY_RUNNER_SSH={alias}\n{directory_line}")
    run = go(capsys)
    assert run.code == 0 and world.events == FULL_ORDER
    prune = f"cd '{directory}' && ./prune_build_cache.sh"
    assert [argv for argv, _ in world.ssh_calls] == [
        ["ssh", alias, DOCKER_DF_COMMAND],
        ["ssh", alias, prune],
        ["ssh", alias, DOCKER_DF_COMMAND],
    ]
    assert [kwargs["timeout"] for _, kwargs in world.ssh_calls] == [30, 600, 30]
    for _, kwargs in world.ssh_calls:
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert not kwargs.get("shell")
        assert not kwargs.get("check")
    assert sum(1 for argv, _ in world.ssh_calls if "prune_build_cache.sh" in argv[-1]) == 1


# --- Server 2 fails or is unavailable: Server 1's result stays ---

ROUTE_LINE = (
    "Build-cache prune: not run. The Server 2 runner route is not set or not valid, "
    "so Server 2 is not available.\n"
)
UNKNOWN_TEXT = "The Server 2 cleanup result is unknown; changes are possible.\n"
FAILED_LINE = "Build-cache prune: failed. " + UNKNOWN_TEXT
TIMEOUT_LINE = "Build-cache prune: did not finish within 10 minutes. " + UNKNOWN_TEXT
MALFORMED_LINE = "Build-cache prune: its reply could not be understood. " + UNKNOWN_TEXT
BAD_ROUTES = [
    None,
    "",
    "JOURNEY_RUNNER_SSH=\n",
    "JOURNEY_RUNNER_SSH=-oProxyCommand=x\n",
    "JOURNEY_RUNNER_SSH=two words\n",
    "JOURNEY_RUNNER_SSH=a;b\n",
    "JOURNEY_RUNNER_SSH=ключ\n",
    "JOURNEY_RUNNER_SSH=a\x00b\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_S2_SCRIPTS_DIR=relative/dir\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_S2_SCRIPTS_DIR=/\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_S2_SCRIPTS_DIR=//\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_S2_SCRIPTS_DIR=/it's\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_S2_SCRIPTS_DIR=/with space\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_S2_SCRIPTS_DIR=/ключ\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_RUNNER_SSH={ALIAS}\n",
    f"RUNNER_SSH={ALIAS}\n",
    f"JOURNEY_RUNNER_SSH={ALIAS}\n" + "JOURNEY_X=" + "x" * 4000 + "\n",
]
FAILURES = {
    "failed command": (Reply(1, "", "prune_build_cache: docker system prune failed\n"), FAILED_LINE),
    "ssh refused": (Reply(255, "", "ssh: connect to host x port 22: Connection refused\n"), FAILED_LINE),
    "no ssh program": (FileNotFoundError("ssh"), FAILED_LINE),
    "possible partial prune": (Reply(1, "before: 5000000\n", "prune_build_cache: docker system prune failed\n"), FAILED_LINE),
    "complete reply but failed exit": (Reply(1, prune_ok(5, 9), ""), FAILED_LINE),
    "refusal with more text": (Reply(1, "", refusal_stderr(REFUSALS[0]) + "more\n"), FAILED_LINE),
    "unknown refusal": (Reply(1, "", refusal_stderr("something new")), FAILED_LINE),
    "timeout": (subprocess.TimeoutExpired("ssh", 600), TIMEOUT_LINE),
    "empty reply": ("", MALFORMED_LINE),
    "two lines": ("before: 5\nafter: 6\n", MALFORMED_LINE),
    "extra line": (prune_ok(5, 6) + "more\n", MALFORMED_LINE),
}
for _reason in REFUSALS:
    FAILURES[f"refusal: {_reason}"] = (
        Reply(1, "", refusal_stderr(_reason)),
        f"Build-cache prune: refused, no prune ran. Reason: {_reason}.\n",
    )


def server1_removal():
    return result(removed=[Removed("t_aaaa1111", 1_000_000_000)])


@pytest.mark.parametrize("settings", BAD_ROUTES, ids=lambda s: repr(s)[:40])
def test_server2_failure_preserves_server1_result(world, capsys, settings):
    if settings is None:
        world.settings.unlink()
    else:
        world.write_settings(settings)
    world.skip_server2()
    world.cleanup = [server1_removal()]
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert world.events == ["g8", "worktrees", "g8"]
    assert world.ssh_calls == []
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert ROUTE_LINE in run.out
    assert (
        "Docker room check for a journeys refresh, target 28 GiB (30.1 GB): "
        "before could not be measured, after could not be measured.\n"
    ) in run.out
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


@pytest.mark.parametrize("how", ["a directory", "read raises", "unexpected error"])
def test_server2_failure_preserves_server1_result_when_the_settings_read_raises(world, capsys, monkeypatch, how):
    if how == "a directory":
        world.settings.unlink()
        world.settings.mkdir()
    else:
        error = OSError if how == "read raises" else RuntimeError

        def broken(path):
            raise error(POISON)

        monkeypatch.setattr(release_cmd, "_journey_settings", broken)
    world.skip_server2()
    world.cleanup = [server1_removal()]
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert world.events == ["g8", "worktrees", "g8"]
    assert world.ssh_calls == []
    assert ROUTE_LINE in run.out
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert run.out.isascii() and not any(part in run.out for part in POISON_PARTS)
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


@pytest.mark.parametrize("failure", sorted(FAILURES))
def test_server2_failure_preserves_server1_result_after_a_failed_prune(world, capsys, failure):
    reply, expected = FAILURES[failure]
    world.prune = [reply]
    world.cleanup = [server1_removal()]
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert world.events == FULL_ORDER
    assert sum(1 for argv, _ in world.ssh_calls if "prune_build_cache.sh" in argv[-1]) == 1
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert expected in run.out
    if expected.endswith(UNKNOWN_TEXT):
        assert "no prune ran" not in run.out and "nothing was changed" not in run.out
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


MALFORMED = [
    "\n",
    "before: 5\nafter: 6\nroom short",
    "before: 5\nafter: 6\nroom short\n\n",
    "before: 05\nafter: 6\nroom short\n",
    "before: -5\nafter: 6\nroom short\n",
    "before: +5\nafter: 6\nroom short\n",
    "before: 5.5\nafter: 6\nroom short\n",
    "before: 5 \nafter: 6\nroom short\n",
    " before: 5\nafter: 6\nroom short\n",
    "before:5\nafter: 6\nroom short\n",
    "before: ５\nafter: 6\nroom short\n",
    "before: 5\nafter: 6\nroom fine\n",
    "before: 5\nafter: 6\nroom OK\n",
    "before: 5\nafter: 6\nroom shоrt\n",
    "before: 5\nafter: 6\nroom ok\x00\n",
    "before: 5\nafter: 6\nroom \n",
    "before: 5\nafter: 6\nroom\n",
    "before: 5\nafter: -6\nroom short\n",
    "before: 5\nafter: 06\nroom short\n",
    "before: 5\nafter: 6\nroom short\nroom ok\n",
    "before: 5\r\nafter: 6\r\nroom short\r\n",
    "before: 5\nafter: 6\nroom short\x00\n",
    "before: 5\nafter: 6\nroom short\nextra: 1\n",
    "after: 6\nbefore: 5\nroom short\n",
    "before: Unreadable\nafter: 6\nroom short\n",
    "before: unreadable\nafter: unreadable\n",
    f"before: 5\nafter: 6\nroom short\n{POISON}\n",
]


@pytest.mark.parametrize("reply", MALFORMED, ids=lambda s: repr(s)[:50])
def test_server2_failure_preserves_server1_result_on_a_malformed_reply(world, capsys, reply):
    world.prune = [reply]
    world.cleanup = [server1_removal()]
    run = go(capsys)
    assert run.code == 0
    assert MALFORMED_LINE in run.out
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert "Free space" not in run.out


# --- Server 1 returns a refusal, a partial batch, an unknown size, a dirty keep, or raises ---

PRUNE_GAIN = "Build-cache prune: completed. Free space rose by 1.0 GB between its two readings;"
SERVER1_CASES = {
    "whole refusal": (
        result(
            refused=[Refused("t_a1b2c3", "cleanup lock held"), Refused("t_d4e5f6", "cleanup lock held")],
            refusal="cleanup lock held",
        ),
        [
            "Worktrees: removed 0, kept 0, refused 2.\n",
            "The whole cleanup call was refused because another cleanup holds the Server 1 cleanup lock.\n",
        ],
    ),
    "partial batch": (
        result(
            removed=[Removed("t_a1b2c3", 500_000_000)],
            refused=[
                Refused("t_d4e5f6", "card changed during the call: t_d4e5f6: status"),
                Refused("t_0a0b0c", "card changed during the call: t_0a0b0c: status"),
            ],
        ),
        [
            "Worktrees: removed 1 (their branches stay), kept 0, refused 2.\n",
            "Size of the removed worktrees: 0.5 GB reported.\n",
            "Refused because a card changed during the call: 2.\n",
        ],
    ),
    "unknown size": (
        result(removed=[Removed("t_a1b2c3", UNKNOWN), Removed("t_d4e5f6", UNKNOWN)]),
        [
            "Worktrees: removed 2 (their branches stay), kept 0, refused 0.\n",
            "Size of the removed worktrees: unknown for all 2.\n",
        ],
    ),
    "dirty keep": (
        result(kept=[Kept("t_a1b2c3", "unsaved changes"), Kept("t_d4e5f6", "unsaved changes")]),
        [
            "Worktrees: removed 0, kept 2, refused 0.\n",
            "Kept with unsaved changes: 2 (kept so that no work is lost).\n",
        ],
    ),
    "local error": (
        OSError("lock open failed"),
        [
            "Worktrees: the cleanup call failed, so the Server 1 cleanup result is unknown "
            "(some worktrees may have been removed).\n"
        ],
    ),
    "unexpected local error": (
        RuntimeError("bug"),
        [
            "Worktrees: the cleanup call failed, so the Server 1 cleanup result is unknown "
            "(some worktrees may have been removed).\n"
        ],
    ),
}


@pytest.mark.parametrize("case", sorted(SERVER1_CASES))
def test_server1_result_preserves_server2_step(world, capsys, case):
    outcome, lines = SERVER1_CASES[case]
    world.cleanup = [outcome]
    world.prune = [prune_ok(1_000_000, 2_000_000)]
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert world.events == FULL_ORDER
    assert [argv[-1] for argv, _ in world.ssh_calls] == [DOCKER_DF_COMMAND, PRUNE, DOCKER_DF_COMMAND]
    for line in lines:
        assert line in run.out
    assert PRUNE_GAIN in run.out
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


# --- round 4, C3: the whole-call refusal field decides, whatever the reason ---
# Card 1 refuses the whole call before it removes anything (`refusal` is set, every folder carries the reason). A batch
# that stops after its first removal keeps its removals and refuses the folders still to come one by one (`refusal` is
# None). The reasons carry raw text (a board name, a card id, a folder, an error) that must never reach the report.

RAW_DETAIL = "/secret/dir/t_deadbeef token=hunter2 ключ"
WHOLE_CALL_REASONS = {
    "lock held": "cleanup lock held",
    "board unreadable": f"board cannot be read: {RAW_DETAIL}: OperationalError: database is locked",
    "list unreadable": f"worktree list cannot be read: {RAW_DETAIL}",
    "card changed": f"card changed during the call: {RAW_DETAIL}: status",
    "list changed": f"worktree list changed during the call: {RAW_DETAIL}",
    "tree changed": f"tree changed during the call: {RAW_DETAIL}",
    "boards changed": f"board list changed during the call: {RAW_DETAIL}",
    "an unlisted reason": f"a reason nobody listed: {RAW_DETAIL}",
}
CHANGE_REASONS = {"card changed", "list changed", "tree changed", "boards changed"}
BEFORE_ANY_REMOVAL = (
    "The whole cleanup call was refused before any worktree was removed because something changed during the call.\n"
)
WHOLE_CALL_LINES = {
    "lock held": "The whole cleanup call was refused because another cleanup holds the Server 1 cleanup lock.\n",
    "board unreadable": "The whole cleanup call was refused because a board could not be read.\n",
    "list unreadable": "The whole cleanup call was refused because the worktree list could not be read.\n",
    "card changed": BEFORE_ANY_REMOVAL,
    "list changed": BEFORE_ANY_REMOVAL,
    "tree changed": BEFORE_ANY_REMOVAL,
    "boards changed": BEFORE_ANY_REMOVAL,
    "an unlisted reason": "The whole cleanup call was refused for a reason this report does not list.\n",
}
STOPPED_BATCH_LINES = {
    "lock held": "Refused for a reason this report does not list: 2.\n",
    "board unreadable": "Refused because a board could not be read: 2.\n",
    "list unreadable": "Refused because the worktree list could not be read: 2.\n",
    "card changed": "Refused because a card changed during the call: 2.\n",
    "list changed": "Refused because the worktree list changed during the call: 2.\n",
    "tree changed": "Refused because a tree changed during the call: 2.\n",
    "boards changed": "Refused because the board list changed during the call: 2.\n",
    "an unlisted reason": "Refused for a reason this report does not list: 2.\n",
}


def assert_no_raw_refusal_text(run):
    assert run.err == "" and not any(part in run.out for part in POISON_PARTS)
    assert not any(name in run.out for name in ("t_a1b2c3", "t_d4e5f6", "t_0a0b0c", "t_deadbeef", "OperationalError"))


def assert_the_server2_step_ran(world, run):
    assert world.events == FULL_ORDER
    assert [argv[-1] for argv, _ in world.ssh_calls] == [DOCKER_DF_COMMAND, PRUNE, DOCKER_DF_COMMAND]
    assert PRUNE_GAIN in run.out
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


@pytest.mark.parametrize("kind", sorted(WHOLE_CALL_REASONS))
def test_a_whole_call_refusal_before_any_removal_is_never_reported_as_a_stop_part_way(world, capsys, kind):
    reason = WHOLE_CALL_REASONS[kind]
    folders = [Refused("t_a1b2c3", reason), Refused("t_d4e5f6", reason), Refused("t_0a0b0c", "is a symbolic link")]
    world.cleanup = [result(refused=folders, refusal=reason)]
    world.prune = [prune_ok(1_000_000, 2_000_000)]
    run = go(capsys)
    assert run.code == 0
    assert "Worktrees: removed 0, kept 0, refused 3.\n" in run.out
    assert WHOLE_CALL_LINES[kind] in run.out
    assert "Refused because it is a symbolic link: 1.\n" in run.out
    assert STOPPED_BATCH_LINES[kind] not in run.out
    assert "Size of the removed worktrees" not in run.out
    assert "part-way" not in run.out and "stopped" not in run.out.lower()
    assert_no_raw_refusal_text(run)
    assert_the_server2_step_ran(world, run)


@pytest.mark.parametrize("kind", sorted(WHOLE_CALL_REASONS))
def test_a_stopped_batch_keeps_its_removals_and_grouped_refusals_and_is_never_called_a_whole_call_refusal(
    world, capsys, kind
):
    reason = WHOLE_CALL_REASONS[kind]
    world.cleanup = [
        result(
            removed=[Removed("t_a1b2c3", 500_000_000)],
            refused=[Refused("t_d4e5f6", reason), Refused("t_0a0b0c", reason)],
        )
    ]
    world.prune = [prune_ok(1_000_000, 2_000_000)]
    run = go(capsys)
    assert run.code == 0
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 2.\n" in run.out
    assert "Size of the removed worktrees: 0.5 GB reported.\n" in run.out
    assert STOPPED_BATCH_LINES[kind] in run.out
    assert "whole" not in run.out.lower() and "before any worktree was removed" not in run.out
    assert not any(line in run.out for line in WHOLE_CALL_LINES.values())
    assert_no_raw_refusal_text(run)
    assert_the_server2_step_ran(world, run)


# --- an unreadable room is never "met" and never zero ---

REAL_G8_READER = server_cleanup._g8_reader
G8 = "Release room check (G8): "
DOCKER = "Docker room check for a journeys refresh, target 28 GiB (30.1 GB): "
NET_UNKNOWN = (
    "Build-cache prune: completed. Its net change is not known because a reading could not be measured.\n"
)
DOCKER_5GIB = df(5 * 1024 * 1024)
UNREADABLE = {
    "G8 before": ({"g8": [g8_unreadable(), g8(2 * GiB)]}, G8 + "before could not be measured, after 2.1 GB spare (met).\n"),
    "G8 after": ({"g8": [g8(2 * GiB), g8_unreadable()]}, G8 + "before 2.1 GB spare, after could not be measured.\n"),
    "G8 both": ({"g8": [g8_unreadable(), g8_unreadable()]}, G8 + "before could not be measured, after could not be measured.\n"),
    "Docker before: no number": (
        {"df": ["no number here\n", DOCKER_5GIB]},
        DOCKER + "before could not be measured, after 5.4 GB spare (met).\n",
    ),
    "Docker before: failed read": (
        {"df": [Reply(255, "", "ssh failed"), DOCKER_5GIB]},
        DOCKER + "before could not be measured, after 5.4 GB spare (met).\n",
    ),
    "Docker after: timeout": (
        {"df": [DOCKER_5GIB, subprocess.TimeoutExpired("ssh", 30)]},
        DOCKER + "before 5.4 GB spare, after could not be measured.\n",
    ),
    "Docker both": (
        {"df": [OSError("a"), OSError("b")]},
        DOCKER + "before could not be measured, after could not be measured.\n",
    ),
    "prune first reading": ({"prune": [prune_ok("unreadable", 5)]}, NET_UNKNOWN),
    "prune second reading": ({"prune": [prune_ok(5, "unreadable")]}, NET_UNKNOWN),
    "prune both readings": ({"prune": [prune_ok("unreadable", "unreadable", "short")]}, NET_UNKNOWN),
}


@pytest.mark.parametrize("case", sorted(UNREADABLE))
def test_unreadable_room_never_means_met(world, capsys, case):
    queues, expected = UNREADABLE[case]
    for name, items in queues.items():
        setattr(world, name, items + getattr(world, name)[len(items) :])
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert expected in run.out
    assert "0.0 GB" not in run.out
    assert "Short on room" not in run.out


@pytest.mark.parametrize("how", ["refusal", "raises", "adapters raise"])
def test_unreadable_room_never_means_met_without_a_release_reader(world, capsys, monkeypatch, how):
    monkeypatch.setattr(server_cleanup, "_g8_reader", REAL_G8_READER)

    def root_settings():
        print(POISON)
        if how == "raises":
            raise OSError(POISON)
        return 1 if how == "refusal" else ("ROOT", "SETTINGS")

    def adapters(root, settings, new):
        raise ValueError(POISON)

    monkeypatch.setattr(release_cmd, "_root_settings", root_settings)
    monkeypatch.setattr(release_cmd, "_adapters", adapters)
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert world.events == ["df", "worktrees", "prune", "df"]
    assert G8 + "before could not be measured, after could not be measured.\n" in run.out
    assert not any(part in run.out for part in POISON_PARTS)


def test_g8_reader_comes_from_the_release_settings(world, capsys, monkeypatch):
    monkeypatch.setattr(server_cleanup, "_g8_reader", REAL_G8_READER)
    asked = []
    world.reader = "READER"

    def adapters(root, settings, new):
        asked.append((root, settings, new))
        return world.reader, "ACTIONS"

    def root_settings():
        print(POISON)
        return ("ROOT", "SETTINGS")

    monkeypatch.setattr(release_cmd, "_root_settings", root_settings)
    monkeypatch.setattr(release_cmd, "_adapters", adapters)
    run = go(capsys)
    assert world.events == FULL_ORDER
    assert set(asked) == {("ROOT", "SETTINGS", "")}
    assert not any(part in run.out for part in POISON_PARTS)


def test_unreadable_room_never_means_met_and_never_resets_a_short_record(world, capsys):
    short = df(-1_048_576)
    world.fresh(df=[short, short])
    first = go(capsys, now=NOW)
    assert "- Server 2: 1.1 GB short of the 28 GiB (30.1 GB) journeys refresh target.\n" in first.out
    recorded = {"docker": int(NOW.timestamp())}
    assert world.state_json() == recorded

    world.fresh(df=[short, OSError("no answer")])
    second = go(capsys, now=NOW + HOUR)
    assert DOCKER + "before 1.1 GB short, after could not be measured.\n" in second.out
    assert "Short on room" not in second.out and "(met)" not in second.out.split("Server 2")[1]
    recorded = {"docker": int((NOW + HOUR).timestamp())}  # this report showed the measured shortfall: its time is the record
    assert world.state_json() == recorded

    world.fresh(df=[short, short])
    assert_silent(go(capsys, now=NOW + 2 * HOUR))
    assert world.state_json() == recorded


# --- the prune's net change is a net change, never removed bytes ---

TAIL = " between its two readings; this is a net change, not a count of bytes removed"
NET = {
    "flat": (
        prune_ok(7, 7),
        "Free space did not change" + TAIL + ", and it does not show that nothing was removed.\n",
    ),
    "rose": (prune_ok(7, 7 + 1_048_576), "Free space rose by 1.1 GB" + TAIL + ".\n"),
    "fell": (prune_ok(1_048_576 + 7, 7), "Free space fell by 1.1 GB" + TAIL + ".\n"),
    "tiny rise": (prune_ok(7, 8), "Free space rose by less than 0.1 GB" + TAIL + ".\n"),
    "tiny fall": (prune_ok(8, 7), "Free space fell by less than 0.1 GB" + TAIL + ".\n"),
    "largest reading": (prune_ok(0, 999_999_999_999_999), "Free space rose by 1024000000.0 GB" + TAIL + ".\n"),
}
INVENTED = re.compile(r"([0-9.]+ GB (removed|freed|reclaimed|deleted|cleared|recovered)|(removed|freed|reclaimed|deleted|cleared) [0-9.]+ GB)")


@pytest.mark.parametrize("case", sorted(NET))
def test_report_does_not_invent_removed_bytes(world, capsys, case):
    reply, expected = NET[case]
    world.prune = [reply]
    world.cleanup = [result(removed=[Removed("t_aaaa1111", UNKNOWN)])]
    run = go(capsys)
    assert "Build-cache prune: completed. " + expected in run.out
    assert INVENTED.search(run.out) is None
    assert "freed" not in run.out and "reclaimed" not in run.out
    assert run.out.count("nothing was removed") == (1 if case == "flat" else 0)


@pytest.mark.parametrize(
    "sizes, line",
    [
        ([0], "0.0 GB reported."),
        ([1], "less than 0.1 GB reported."),
        ([49_999_999], "less than 0.1 GB reported."),
        ([50_000_000], "0.1 GB reported."),
        ([1_500_000_000, 2_500_000_000], "4.0 GB reported."),
        ([UNKNOWN], "unknown for all 1."),
        ([UNKNOWN, UNKNOWN], "unknown for all 2."),
        ([-5], "unknown for all 1."),
        ([True], "unknown for all 1."),
        ([None], "unknown for all 1."),
        ([1.5], "unknown for all 1."),
        ([1_000_000_000, UNKNOWN, -1], "1.0 GB reported, plus 2 with an unknown size."),
    ],
)
def test_report_does_not_invent_removed_bytes_for_unknown_worktree_sizes(world, capsys, sizes, line):
    world.cleanup = [result(removed=[Removed(f"t_aaaa{i:04d}", size) for i, size in enumerate(sizes)])]
    run = go(capsys)
    assert f"Size of the removed worktrees: {line}\n" in run.out
    assert f"Worktrees: removed {len(sizes)} (their branches stay), kept 0, refused 0.\n" in run.out


@pytest.mark.parametrize(
    "margin, text",
    [
        (0, "0.0 GB spare (met)"),
        (1, "less than 0.1 GB spare (met)"),
        (-1, "less than 0.1 GB short (not met)"),
        (49_999_999, "less than 0.1 GB spare (met)"),
        (50_000_000, "0.1 GB spare (met)"),
        (-50_000_000, "0.1 GB short (not met)"),
        (1_049_999_999, "1.0 GB spare (met)"),
        (1_050_000_000, "1.1 GB spare (met)"),
        (2 * GiB, "2.1 GB spare (met)"),
        (10**13, "10000.0 GB spare (met)"),
        (-(10**13), "10000.0 GB short (not met)"),
    ],
)
def test_room_wording_at_the_edges_of_the_rounding(world, capsys, margin, text):
    world.g8 = [g8(margin), g8(margin)]
    world.cleanup = [result(removed=[Removed("t_aaaa1111", UNKNOWN)])]
    run = go(capsys)
    assert G8 + f"before {text.split(' (')[0]}, after {text}.\n" in run.out


@pytest.mark.parametrize(
    "kib, text",
    [
        (0, "0.0 GB spare (met)"),
        (1, "less than 0.1 GB spare (met)"),
        (-1, "less than 0.1 GB short (not met)"),
        (1_000_000_000, "1024.0 GB spare (met)"),
        (-1_048_576, "1.1 GB short (not met)"),
    ],
)
def test_room_wording_converts_docker_kib_by_1024_bytes(world, capsys, kib, text):
    world.df = [df(kib), df(kib)]
    world.cleanup = [result(removed=[Removed("t_aaaa1111", UNKNOWN)])]
    run = go(capsys)
    assert DOCKER + f"before {text.split(' (')[0]}, after {text}.\n" in run.out


# --- silence, the first warning, the daily repeat ---

OWN = {"cron/server_cleanup.lock", "cron/server_cleanup_state.json"}
ORDINARY_KEEPS = [
    "unknown card",
    "not finished",
    "not delivered",
    "run open",
    "card status changed",
    "name is not a card id",
]
SILENT = {
    "nothing to do": {},
    "flat prune": {"prune": [prune_ok(9, 9)]},
    "negative net change": {"prune": [prune_ok(9, 7)]},
    "zero margins are met": {"g8": [g8(0), g8(0)], "df": [df(0), df(0)]},
    "short before and met after": {"g8": [g8(-5), g8(0)], "df": [df(-5), df(1)]},
    "ordinary keeps": {
        "cleanup": [result(kept=[Kept(f"t_aaaa000{i}", reason) for i, reason in enumerate(ORDINARY_KEEPS)])]
    },
}
SHORT_G8 = [g8(-GiB), g8(-GiB)]
SHORT_DOCKER = [df(-1_048_576), df(-1_048_576)]
REMOVAL = [result(removed=[Removed("t_aaaa1111", 1_000_000_000)])]


def ts(moment):
    return int(moment.timestamp())


def at(world, capsys, moment, **queues):
    world.fresh(**queues)
    return go(capsys, now=moment)


@pytest.mark.parametrize("case", sorted(SILENT))
def test_silent_when_unchanged_and_met(world, capsys, case):
    world.fresh(**SILENT[case])
    before = tree(world.home, OWN)
    assert_silent(go(capsys))
    assert world.events == FULL_ORDER
    assert not world.state.exists()
    assert tree(world.home, OWN) == before
    inode = world.job_lock.stat().st_ino
    assert_silent(at(world, capsys, NOW + HOUR, **SILENT[case]))
    assert world.job_lock.stat().st_ino == inode and not world.state.exists()


def test_silent_when_unchanged_and_met_after_a_recovery(world, capsys):
    world.state.write_text(json.dumps({"g8": ts(NOW - 5 * HOUR), "docker": ts(NOW - 5 * HOUR)}), encoding="utf-8")
    assert_silent(go(capsys))
    assert world.state_json() == {}
    assert_silent(at(world, capsys, NOW + HOUR))
    assert world.state_json() == {}


def test_short_warning_repeats_once_per_day(world, capsys):
    assert_silent(at(world, capsys, NOW))
    assert not world.state.exists()

    first = NOW + HOUR
    run = at(world, capsys, first, g8=SHORT_G8)
    assert run.out.startswith("Server cleanup report, 2026-12-09 15:00 UTC\n\nShort on room after cleanup:\n")
    assert "- Server 1: 1.1 GB short of the release room check (G8).\n" in run.out
    assert "- Server 2" not in run.out
    assert world.state_json() == {"g8": ts(first)}

    kept = world.state.read_bytes()
    stamp = world.state.stat().st_mtime_ns
    for later in range(1, 24):
        assert_silent(at(world, capsys, first + later * HOUR, g8=SHORT_G8))
    assert_silent(at(world, capsys, first + timedelta(hours=24, seconds=-1), g8=SHORT_G8))
    assert world.state.read_bytes() == kept and world.state.stat().st_mtime_ns == stamp

    again = first + timedelta(hours=24)
    run = at(world, capsys, again, g8=SHORT_G8)
    assert "Short on room after cleanup:\n- Server 1: 1.1 GB short" in run.out
    assert world.state_json() == {"g8": ts(again)}
    assert_silent(at(world, capsys, again + 23 * HOUR, g8=SHORT_G8))

    recovered = again + 2 * HOUR
    assert_silent(at(world, capsys, recovered))
    assert world.state_json() == {}
    renewed = at(world, capsys, recovered + HOUR, g8=SHORT_G8)
    assert "Short on room after cleanup:\n- Server 1: 1.1 GB short" in renewed.out
    assert world.state_json() == {"g8": ts(recovered + HOUR)}


def test_short_warning_repeats_once_per_day_for_each_server_alone(world, capsys):
    first = at(world, capsys, NOW, df=SHORT_DOCKER)
    assert "Short on room after cleanup:\n- Server 2: 1.1 GB short of the 28 GiB (30.1 GB)" in first.out
    assert "- Server 1" not in first.out
    assert world.state_json() == {"docker": ts(NOW)}
    assert_silent(at(world, capsys, NOW + 5 * HOUR, df=SHORT_DOCKER))

    second = at(world, capsys, NOW + 6 * HOUR, df=SHORT_DOCKER, g8=SHORT_G8)
    assert "- Server 1: 1.1 GB short of the release room check (G8).\n- Server 2: 1.1 GB short" in second.out
    assert world.state_json() == {"g8": ts(NOW + 6 * HOUR), "docker": ts(NOW + 6 * HOUR)}

    assert_silent(at(world, capsys, NOW + 29 * HOUR, df=SHORT_DOCKER, g8=SHORT_G8))
    third = at(world, capsys, NOW + 30 * HOUR, df=SHORT_DOCKER, g8=SHORT_G8)
    assert "- Server 1:" in third.out and "- Server 2:" in third.out

    fourth = at(world, capsys, NOW + 31 * HOUR, g8=SHORT_G8)
    assert fourth.out == ""
    assert world.state_json() == {"g8": ts(NOW + 30 * HOUR)}


def test_short_warning_repeats_once_per_day_and_another_trigger_speaks_at_once(world, capsys):
    at(world, capsys, NOW, g8=SHORT_G8)
    assert world.state_json() == {"g8": ts(NOW)}

    run = at(world, capsys, NOW + 2 * HOUR, g8=SHORT_G8, cleanup=REMOVAL)
    assert run.out.startswith("Server cleanup report, 2026-12-09 16:00 UTC\n\nShort on room after cleanup:\n")
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert world.state_json() == {"g8": ts(NOW + 2 * HOUR)}

    assert_silent(at(world, capsys, NOW + 25 * HOUR, g8=SHORT_G8))
    assert not at(world, capsys, NOW + 26 * HOUR, g8=SHORT_G8).out == ""


def test_short_warning_repeats_once_per_day_when_a_met_reading_follows_an_unmet_report(world, capsys):
    at(world, capsys, NOW, g8=SHORT_G8)
    run = at(world, capsys, NOW + HOUR, g8=[g8(-GiB), g8(GiB)])
    assert run.out == ""
    assert world.state_json() == {}


def test_short_warning_repeats_once_per_day_from_the_oldest_possible_record(world, capsys):
    world.state.write_text(json.dumps({"g8": 0}), encoding="utf-8")
    run = at(world, capsys, NOW, g8=SHORT_G8)
    assert "Short on room after cleanup:\n- Server 1: 1.1 GB short" in run.out
    assert STATE_LINE not in run.out
    assert world.state_json() == {"g8": ts(NOW)}


# --- unsafe text from any source never reaches the report ---

POISONED = {
    "G8 unreadable text": {"g8": [g8_unreadable(), g8_unreadable()]},
    "Docker read failed": {"df": [Reply(1, POISON, POISON), Reply(255, POISON, POISON)]},
    "Docker read raised": {"df": [OSError(POISON), RuntimeError(POISON)]},
    "Docker read garbage": {"df": [POISON, POISON]},
    "prune failed": {"prune": [Reply(1, POISON, POISON)]},
    "prune broken": {"prune": [OSError(POISON)]},
    "prune timeout": {"prune": [subprocess.TimeoutExpired(POISON, 600)]},
    "prune garbage": {"prune": [POISON]},
    "prune garbage after a good reply": {"prune": [prune_ok(5, 6) + POISON + "\n"]},
    "prune refusal text": {"prune": [Reply(1, POISON, refusal_stderr(POISON))]},
    "card 1 raised": {"cleanup": [OSError(POISON)]},
    "card 1 entries": {
        "cleanup": [
            result(
                removed=[Removed(POISON, 1_000_000_000), Removed(POISON, POISON)],
                kept=[
                    Kept(POISON, "unsaved changes"),
                    Kept(POISON, f"git worktree remove failed: {POISON}"),
                    Kept(POISON, "tree state cannot be read"),
                    Kept(POISON, POISON),
                ],
                refused=[
                    Refused(POISON, f"worktree list cannot be read: {POISON}"),
                    Refused(POISON, f"board cannot be read: {POISON}"),
                    Refused(POISON, f"card changed during the call: {POISON}"),
                    Refused(POISON, POISON),
                ],
            )
        ]
    },
    "card 1 whole refusal": {"cleanup": [result(refused=[Refused(POISON, POISON)], refusal=POISON)]},
}


@pytest.mark.parametrize("case", sorted(POISONED))
def test_unsafe_diagnostics_do_not_reach_output(world, capsys, case):
    world.fresh(**POISONED[case])
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert run.out.startswith("Server cleanup report, 2026-12-09 14:00 UTC\n")
    assert run.out.isascii()
    assert not any(part in run.out for part in POISON_PARTS)


@pytest.mark.parametrize(
    "settings",
    [
        f"JOURNEY_RUNNER_SSH={POISON}\n",
        f"JOURNEY_RUNNER_SSH={ALIAS}\nJOURNEY_S2_SCRIPTS_DIR={POISON}\n",
        f"JOURNEY_RUNNER_SSH={ALIAS}\nbroken line {POISON}\n",
    ],
)
def test_unsafe_diagnostics_do_not_reach_output_from_the_settings(world, capsys, settings):
    world.write_settings(settings)
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert run.out.isascii() and not any(part in run.out for part in POISON_PARTS)
    assert all(ALIAS not in " ".join(argv) or argv[1] == ALIAS for argv, _ in world.ssh_calls)


# --- the job lock, the journeys lock and the report state fail for a reason other than contention ---

JOB_FAILURE = "Server cleanup report, 2026-12-09 14:00 UTC\n\n" + LOCK_LINE + "\n"
JOURNEYS_LOCK_LINE = "Build-cache prune: not run. The journeys run lock could not be opened or taken.\n"


class Fault:
    """A failure injected into one file; `repair()` removes it for the next run."""

    def __init__(self, undo=None, structural=False):
        self.hits = 0
        self.active = True
        self.structural = structural
        self.undo = undo

    def repair(self):
        self.active = False
        if self.undo:
            self.undo()

    @property
    def bit(self):
        return self.structural or self.hits > 0


def deny_open(monkeypatch, path, error):
    fault, real, wanted = Fault(), _OPEN, os.fspath(path)

    def opener(name, flags, *args, **kwargs):
        if fault.active and os.fspath(name) == wanted:
            fault.hits += 1
            raise error
        return real(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", opener)
    return fault


def deny_flock(monkeypatch, path, error):
    fault, wanted = Fault(), os.stat(path).st_ino

    def locker(fd, how):
        if fault.active and os.fstat(fd).st_ino == wanted:
            fault.hits += 1
            raise error
        return _FLOCK(fd, how)

    monkeypatch.setattr(fcntl, "flock", locker)
    return fault


def job_open_denied(world, monkeypatch):
    return deny_open(monkeypatch, world.job_lock, OSError(errno.EACCES, POISON))


def job_flock_failed(world, monkeypatch):
    world.job_lock.write_bytes(b"")
    return deny_flock(monkeypatch, world.job_lock, OSError(errno.ENOLCK, POISON))


def job_lock_is_a_directory(world, monkeypatch):
    world.job_lock.mkdir()
    return Fault(world.job_lock.rmdir, structural=True)


def cron_dir_is_a_file(world, monkeypatch):
    cron = world.home / "cron"
    cron.rmdir()
    cron.write_bytes(b"not a directory")

    def undo():
        cron.unlink()
        cron.mkdir()

    return Fault(undo, structural=True)


def journeys_open_denied(world, monkeypatch):
    return deny_open(monkeypatch, world.journeys_lock, OSError(errno.EACCES, POISON))


def journeys_flock_failed(world, monkeypatch):
    return deny_flock(monkeypatch, world.journeys_lock, OSError(errno.ENOLCK, POISON))


def journeys_lock_is_a_directory(world, monkeypatch):
    world.journeys_lock.unlink()
    world.journeys_lock.mkdir()

    def undo():
        world.journeys_lock.rmdir()
        world.journeys_lock.write_bytes(b"")

    return Fault(undo, structural=True)


def state_is_a_directory(world, monkeypatch):
    world.state.mkdir()
    return Fault(world.state.rmdir, structural=True)


LOCK_AND_STATE = {
    "job lock cannot be opened": ("job", job_open_denied),
    "job lock cannot be taken": ("job", job_flock_failed),
    "job lock is a directory": ("job", job_lock_is_a_directory),
    "job lock directory is a file": ("job", cron_dir_is_a_file),
    "journeys lock cannot be opened": ("journeys", journeys_open_denied),
    "journeys lock cannot be taken": ("journeys", journeys_flock_failed),
    "journeys lock is a directory": ("journeys", journeys_lock_is_a_directory),
    "report state is a directory": ("state", state_is_a_directory),
}


@pytest.mark.parametrize("case", sorted(LOCK_AND_STATE))
def test_lock_and_report_state_errors(world, capsys, monkeypatch, case):
    kind, break_it = LOCK_AND_STATE[case]
    fault = break_it(world, monkeypatch)
    if kind == "job":
        run = go(capsys)
        assert (run.code, run.out, run.err) == (0, JOB_FAILURE, "")
        assert world.events == [] and world.ssh_calls == []
        assert not world.state.exists()
        assert is_free(world.journeys_lock)
    elif kind == "journeys":
        world.cleanup = [server1_removal()]
        world.prune = []
        run = go(capsys)
        assert run.code == 0 and run.err == ""
        assert world.events == ["g8", "df", "worktrees", "g8", "df"]
        assert [argv[-1] for argv, _ in world.ssh_calls] == [DOCKER_DF_COMMAND, DOCKER_DF_COMMAND]
        assert JOURNEYS_LOCK_LINE in run.out
        assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
        assert run.out.isascii() and not any(part in run.out for part in POISON_PARTS)
        assert is_free(world.job_lock)
    else:
        world.fresh(g8=SHORT_G8)
        run = go(capsys)
        assert run.code == 0 and run.err == "" and world.events == FULL_ORDER
        assert "Short on room after cleanup:\n- Server 1: 1.1 GB short of the release room check (G8).\n" in run.out
        assert run.out.endswith("\n" + STATE_LINE + "\n") and run.out.count(STATE_LINE) == 1
        assert is_free(world.job_lock) and is_free(world.journeys_lock)
    assert fault.bit
    fault.repair()

    if kind == "state":
        again = at(world, capsys, NOW + HOUR, g8=SHORT_G8)
        assert "Short on room after cleanup:" in again.out and STATE_LINE not in again.out
        assert world.state_json() == {"g8": ts(NOW + HOUR)}
    else:
        assert_silent(at(world, capsys, NOW + HOUR))
        assert world.events == FULL_ORDER
    assert is_free(world.job_lock) and is_free(world.journeys_lock)


ODD_STATES = {
    "empty file": b"",
    "not json": b"garbage",
    "truncated": b'{"g8": 17',
    "unsafe text": POISON.encode("utf-8"),
    "not utf-8": b"\xff\xfe\x00{}",
    "nul bytes": b"\x00" * 20,
    "a list": b"[]",
    "a string": b'"g8"',
    "a number": b"7",
    "null": b"null",
    "unknown key": b'{"other": 1}',
    "string stamp": b'{"g8": "1"}',
    "string of a fractional stamp": b'{"g8": "1.5"}',
    "null stamp": b'{"g8": null}',
    "list stamp": b'{"g8": [1]}',
    "NaN stamp": b'{"g8": NaN}',
    "infinite stamp": b'{"docker": Infinity}',
    "negative infinite stamp": b'{"g8": -Infinity}',
    "overflowing float stamp": b'{"g8": 1e999}',
    "boolean stamp": b'{"g8": true}',
    "false stamp": b'{"docker": false}',
    "negative stamp": b'{"g8": -1}',
    "negative fractional stamp": b'{"docker": -0.5}',
    "fractional stamp with a NUL": b'{"g8": 1796817600.5\x00}',
    "full-width digits as a stamp": '{"g8": １７９６８１７６００}'.encode("utf-8"),
    "stamp in the future": f'{{"g8": {ts(NOW) + 1}}}'.encode(),
    "fractional stamp in the future": f'{{"docker": {ts(NOW) + 0.5}}}'.encode(),
    "stamp a microsecond after the decision": f'{{"g8": {(NOW + timedelta(microseconds=1)).timestamp()}}}'.encode(),
    "nested too deep": b"[" * 1000,
    "too long": b" " * 5000 + b"{}",
    "far too big": b"{" + b" " * 10**6 + b"}",
}


@pytest.mark.parametrize("name", sorted(ODD_STATES))
def test_lock_and_report_state_errors_for_a_record_the_job_cannot_use(world, capsys, name):
    world.state.write_bytes(ODD_STATES[name])
    run = go(capsys)
    assert run.code == 0 and run.err == "" and world.events == FULL_ORDER
    assert run.out.startswith("Server cleanup report, 2026-12-09 14:00 UTC\n")
    assert run.out.endswith("\n" + STATE_LINE + "\n") and run.out.count(STATE_LINE) == 1
    assert "Short on room" not in run.out and run.out.isascii()
    assert not any(part in run.out for part in POISON_PARTS)
    assert world.state_json() == {}
    assert_silent(at(world, capsys, NOW + HOUR))


def test_lock_and_report_state_errors_still_warn_about_a_short_room(world, capsys):
    world.state.write_bytes(b"garbage")
    run = at(world, capsys, NOW, g8=SHORT_G8)
    assert "Short on room after cleanup:\n- Server 1: 1.1 GB short of the release room check (G8).\n" in run.out
    assert run.out.endswith("\n" + STATE_LINE + "\n")
    assert world.state_json() == {"g8": ts(NOW)}
    assert_silent(at(world, capsys, NOW + HOUR, g8=SHORT_G8))


def test_lock_and_report_state_errors_repeat_the_warning_while_the_state_cannot_be_used(world, capsys):
    world.state.mkdir()
    (world.state / "keep").write_bytes(b"x")
    for hour in range(3):
        run = at(world, capsys, NOW + hour * HOUR, g8=SHORT_G8)
        assert "Short on room after cleanup:\n- Server 1: 1.1 GB short" in run.out
        assert run.out.endswith("\n" + STATE_LINE + "\n")
        assert world.events == FULL_ORDER
    assert (world.state / "keep").read_bytes() == b"x"
    assert sorted(p.name for p in (world.home / "cron").iterdir()) == [
        "server_cleanup.lock",
        "server_cleanup_state.json",
    ]


@pytest.mark.parametrize("step", ["write", "replace"])
def test_lock_and_report_state_errors_when_a_save_fails_after_the_open(world, capsys, monkeypatch, step):
    active = [True]
    hits = []

    def opener(name, flags, *args, **kwargs):
        if active[0] and Path(os.fspath(name)).name.startswith("server_cleanup_state") and flags & (os.O_WRONLY | os.O_RDWR):
            hits.append(name)
            flags &= ~(os.O_WRONLY | os.O_RDWR)
        return _OPEN(name, flags, *args, **kwargs)

    def replacer(source, target, *args, **kwargs):
        if active[0] and Path(os.fspath(target)).name == "server_cleanup_state.json":
            hits.append(target)
            raise OSError(errno.ENOSPC, POISON)
        return os.rename(source, target)

    monkeypatch.setattr(os, "open" if step == "write" else "replace", opener if step == "write" else replacer)
    world.state.write_text(json.dumps({"docker": ts(NOW - 2 * HOUR)}), encoding="utf-8")
    kept = world.state.read_bytes()
    run = at(world, capsys, NOW, g8=SHORT_G8)
    assert hits
    assert run.code == 0 and run.err == "" and world.events == FULL_ORDER
    assert "Short on room after cleanup:\n- Server 1: 1.1 GB short" in run.out
    assert run.out.endswith("\n" + STATE_LINE + "\n")
    assert not any(part in run.out for part in POISON_PARTS)
    assert world.state.read_bytes() == kept
    assert sorted(p.name for p in (world.home / "cron").iterdir()) == [
        "server_cleanup.lock",
        "server_cleanup_state.json",
    ]
    assert is_free(world.job_lock) and is_free(world.journeys_lock)

    active[0] = False
    again = at(world, capsys, NOW + HOUR, g8=SHORT_G8)
    assert "Short on room after cleanup:" in again.out and STATE_LINE not in again.out
    assert world.state_json() == {"g8": ts(NOW + HOUR)}
    assert_silent(at(world, capsys, NOW + 2 * HOUR, g8=SHORT_G8))


def test_lock_and_report_state_errors_keep_the_job_lock_until_the_state_is_saved(world, capsys, monkeypatch):
    held = []

    def spy(source, target, *args, **kwargs):
        held.append(not is_free(world.job_lock))
        return os.rename(source, target)

    monkeypatch.setattr(os, "replace", spy)
    run = at(world, capsys, NOW, g8=SHORT_G8)
    assert held == [True]
    assert "Short on room after cleanup:" in run.out and STATE_LINE not in run.out
    assert world.state_json() == {"g8": ts(NOW)}
    assert is_free(world.job_lock)


def test_lock_and_report_state_errors_create_the_missing_files_and_keep_them(world, capsys):
    (world.home / "cron").rmdir()
    assert_silent(go(capsys))
    assert world.job_lock.is_file() and not world.state.exists()
    inode = world.job_lock.stat().st_ino
    at(world, capsys, NOW + HOUR, g8=SHORT_G8)
    assert world.state_json() == {"g8": ts(NOW + HOUR)}
    assert_silent(at(world, capsys, NOW + 2 * HOUR))
    assert world.job_lock.stat().st_ino == inode


def test_lock_and_report_state_errors_without_a_journeys_directory(world, capsys):
    world.journeys_lock.unlink()
    world.settings.unlink()
    world.journeys_lock.parent.rmdir()
    world.skip_server2()
    world.cleanup = [server1_removal()]
    run = go(capsys)
    assert run.code == 0 and run.err == "" and world.events == ["g8", "worktrees", "g8"]
    assert ROUTE_LINE in run.out
    assert not world.journeys_lock.parent.exists()


# --- review findings 1 and 2, and round 4 correction C2: the job as a fresh process ---
# Nothing may read the platform config or set up the platform home before the arguments and the job lock are
# checked, and the G8 setup may write nothing into the home, whatever the release settings hold. The checks that
# nothing is written anywhere start the job from a cold installed environment, as the owner's wrapper does.

SCRIPT = Path(server_cleanup.__file__).resolve()
REPO = SCRIPT.parents[2]
VALID_CONFIG = b"model:\n  default: x\n"
DIRECTORY = object()
MISSING = object()
UNUSABLE_CONFIGS = {
    "malformed yaml": b"release: [unclosed\n  : : bad\n\t- x\n",
    "top-level list": b"- a\n- b\n",
    "plain text": b"just text\n",
    "invalid utf-8": b"release:\n  health_url: \xff\xfe\xfd\n",
    "nul byte": b"release:\n  health_url: a\x00b\n",
    "multibyte text without release settings": "note: ключ 日本語\n".encode("utf-8"),
    "empty file": b"",
    "a directory in place of the file": DIRECTORY,
    "no file": MISSING,
}
LOADERS = {
    "hermes_cli.config",
    "hermes_cli.plugins",
    "hermes_cli.providers",
    "hermes_cli.release_cmd",
    "hermes_cli.release_guards",
    "hermes_cli.server_cleanup_room",
}
ARGUMENT_WITH_SECRETS = "/secret/dir/t_deadbeef token=hunter2 ключ"
LOCK_ERROR_REPORT = re.compile(
    "Server cleanup report, [0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} UTC\n\n" + re.escape(LOCK_LINE) + "\n"
)
EARLY_EXITS = {
    "one argument": ([ARGUMENT_WITH_SECRETS], (2, "", USAGE)),
    "several arguments": (["a", "--help", ""], (2, "", USAGE)),
    "job lock held": ([], (0, "", "")),
    "job lock is a directory": ([], (0, LOCK_ERROR_REPORT, "")),
}
SKIP = OWN | {"cron"}
G8_NOT_MEASURED = "Release room check (G8): before could not be measured, after could not be measured.\n"
G8_MEASURED = re.compile(
    r"^Release room check \(G8\): before [^,\n]+ (?:spare|short), after [^,\n]+ (?:spare|short) "
    r"\((?:met|not met)\)\.$",
    re.M,
)


def fingerprint(root, skip=()):
    """Every path under `root` with its type, size, content hash and modification time."""
    seen = {}
    for base, dirs, files in os.walk(root):
        for name in sorted(dirs + files):
            path = Path(base, name)
            rel = path.relative_to(root).as_posix()
            if rel in skip:
                continue
            modified = path.lstat().st_mtime_ns
            if path.is_symlink():
                seen[rel] = ("link", os.readlink(path), modified)
            elif path.is_dir():
                seen[rel] = ("dir", modified)
            else:
                seen[rel] = ("file", path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), modified)
    return seen


def populate_home(home, config, *, backups=False):
    """The release settings file as given, and five older backups of it, each with its own text and age."""
    path = home / "config.yaml"
    path.unlink(missing_ok=True)
    if config is DIRECTORY:
        path.mkdir()
    elif config is not MISSING:
        path.write_bytes(config)
    if backups:
        folder = home / "backups" / "config"
        folder.mkdir(parents=True)
        for number in range(5):
            old = folder / f"config.yaml.corrupt.2025010{number + 1}-00000{number}"
            old.write_text(f"an older copy, number {number}\n", encoding="utf-8")
            os.utime(old, (1_700_000_000 + number, 1_700_000_000 + number))
        (home / "config.yaml.bak.7").write_text("a copy from an older version\n", encoding="utf-8")


SCRIPT_ARGUMENT = SCRIPT.relative_to(REPO).as_posix()
WRAPPER_FLAGS = ("-B",)
JOB_OWN_FILES = {"home/cron", "home/cron/server_cleanup.lock", "home/cron/server_cleanup_state.json"}


@pytest.fixture
def bare_pycache(tmp_path):
    """An empty folder of the test for PYTHONPYCACHEPREFIX: Python then writes every bytecode file there, and a child
    that writes none leaves it empty. It exists before the test takes its first snapshot of `tmp_path`."""
    folder = tmp_path / "pycache-prefix"
    folder.mkdir()
    return folder


# A child that starts with an empty bytecode folder compiles all of its ~700 modules from source, which is most of the time
# of a run. The tests of the job in the scheduler and the launchers start their child with a private COPY of one template
# instead: the compiled modules the job imports, made once per session by a real run of the script, except the CANARIES.
# A child that writes bytecode then writes those files, and `written_under` shows them; everything else of the copy it must
# leave as it is. Each canary shows one thing: `decimal`, a standard library module that the script imports before its
# `sys.dont_write_bytecode` line, shows a missing `-B`; `hermes_cli.server_cleanup_worktrees`, imported right after that
# line, shows a guard that is missing or undone in the script after its guard line; `hermes_cli.config_backups`, imported
# lazily inside the run, shows a guard undone before that lazy import; `hermes_cli.server_cleanup_room`, the last module
# that the run imports, shows a guard undone at any earlier point and left off.
CANARIES = (
    "decimal",
    "hermes_cli.server_cleanup_worktrees",
    "hermes_cli.config_backups",
    "hermes_cli.server_cleanup_room",
)
BYTECODE_TEMPLATE_BUILDER = """\
import importlib.util, py_compile, runpy, sys
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit:
    pass
sys.dont_write_bytecode = False
for module in list(sys.modules.values()):
    origin = getattr(module, "__file__", None)
    if origin and origin.endswith(".py"):
        py_compile.compile(origin, cfile=importlib.util.cache_from_source(origin), doraise=True)
"""
SEEDED = {}


def listing(folder):
    """Every file and folder below `folder` by path: the size and modification time of a file, None for a folder."""
    seen = {}
    for path in folder.rglob("*"):
        info = path.stat()
        seen[path.relative_to(folder).as_posix()] = (info.st_size, info.st_mtime_ns) if path.is_file() else None
    return seen


@pytest.fixture(scope="session")
def bytecode_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("bytecode-template")
    template = root / "prefix"
    template.mkdir()
    home = make_platform_home(root, backups=True, journeys=True)
    bindir, _ = fake_ssh(root)
    env = {
        **job_env(home, bindir),
        "PYTHONPATH": os.pathsep.join([str(account_site(root)), str(REPO)]),
        "PYTHONPYCACHEPREFIX": str(template),
    }
    made = subprocess.run(
        [sys.executable, "-c", BYTECODE_TEMPLATE_BUILDER, SCRIPT_ARGUMENT],
        env=env,
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert made.returncode == 0, made.stderr
    for canary in CANARIES:
        origin = importlib.util.find_spec(canary).origin
        mirrored = template / str(Path(origin).parent).lstrip("/") / f"{Path(origin).stem}.{sys.implementation.cache_tag}.pyc"
        assert mirrored.is_file(), f"the template has no bytecode of {canary}, a module that shows a child writing bytecode"
        mirrored.unlink()
    return template


@pytest.fixture
def pycache(tmp_path, bytecode_template):
    """The private folder of the test for PYTHONPYCACHEPREFIX: a copy of the template, which exists before the test takes
    its first snapshot of `tmp_path`. A child that writes no bytecode leaves it as it is (`written_under` is empty)."""
    folder = tmp_path / "pycache-prefix"
    shutil.copytree(bytecode_template, folder)
    SEEDED[folder] = listing(folder)
    return folder


def written_under(folder):
    """Every file and folder below `folder`, by path, that is not there as it was when the test got the folder."""
    seeded = SEEDED.get(folder, {})
    return sorted(name for name, state in listing(folder).items() if name not in seeded or seeded[name] != state)


def snapshot(root):
    """Every entry under `root` by relative path: kind, size, modification time (ns) and a hash of the content."""
    top = str(root)
    seen = {}
    pending = [top]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                name = entry.path[len(top) + 1 :]
                try:
                    info = entry.stat(follow_symlinks=False)
                    if entry.is_symlink():
                        seen[name] = ("link", os.readlink(entry.path), info.st_mtime_ns)
                    elif entry.is_dir(follow_symlinks=False):
                        seen[name] = ("dir", info.st_mtime_ns)
                        pending.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        with open(entry.path, "rb") as handle:
                            digest = hashlib.sha256(handle.read()).hexdigest()
                        seen[name] = ("file", info.st_size, digest, info.st_mtime_ns)
                    else:
                        seen[name] = ("other", info.st_mode, info.st_mtime_ns)
                except FileNotFoundError:
                    continue
    return seen


def cold_snapshot(cold, home):
    """The whole cold environment and the disposable home, each entry named by its area and path."""
    seen = {}
    for area, root in (("environment", cold), ("home", home)):
        seen.update({f"{area}/{name}": entry for name, entry in snapshot(root).items()})
    return seen


def new_bytecode(before, after):
    """The compiled files and cache folders that `after` holds and `before` did not (both from `cold_snapshot`)."""
    return sorted(name for name in after if name not in before and name.endswith((".pyc", "__pycache__")))


def differences(before, after):
    """What `after` has added (`+`), removed (`-`) or changed (`~`) since `before`, by name (both from `cold_snapshot`)."""
    return sorted(
        [f"+{name}" for name in after.keys() - before.keys()]
        + [f"-{name}" for name in before.keys() - after.keys()]
        + [f"~{name}" for name in before.keys() & after.keys() if before[name] != after[name]]
    )


def runner_packages():
    """The site-packages directories of the interpreter that runs the tests: where the project's dependencies are."""
    found = []
    for entry in sys.path:
        if Path(entry).name in ("site-packages", "dist-packages") and Path(entry).is_dir() and entry not in found:
            found.append(entry)
    assert found, "the runner interpreter has no site-packages directory"
    return found


def cold_environment(tmp_path):
    """A new environment that nobody has started, as an installation leaves it: the checkout root and the runner's
    site-packages directories are on its path through .pth files (an editable install adds the first), and it has a
    start-up .pth import (uv and virtualenv ship `_virtualenv.pth`) whose module writes bytecode when Python starts."""
    root = tmp_path / "cold-environment"
    if shutil.which("uv"):
        build = ["uv", "venv", "--python", sys.executable, str(root)]
    else:
        build = [sys.executable, "-m", "venv", "--without-pip", str(root)]
    made = subprocess.run(
        build,
        env={**os.environ, "HOME": str(tmp_path / "builder")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert made.returncode == 0, made.stderr
    packages = next(root.glob("lib/python*/site-packages"))
    (packages / "cold-checkout.pth").write_text(f"{REPO}\n", encoding="utf-8")
    (packages / "cold-dependencies.pth").write_text("".join(f"{entry}\n" for entry in runner_packages()), encoding="utf-8")
    if not (packages / "_virtualenv.pth").exists():
        (packages / "_virtualenv.pth").write_text("import _virtualenv\n", encoding="utf-8")
        (packages / "_virtualenv.py").write_text('"""Start-up patches of a virtual environment."""\n', encoding="utf-8")
    (packages / "cold-account.pth").write_text("import account_startup\n", encoding="utf-8")
    (packages / "account_startup.py").write_text(ACCOUNT_STARTUP, encoding="utf-8")
    return root


def job_env(home, bindir=None, pycache=None):
    """What the scheduler gives the job (`home` is `.hermes` in the home of the account): nothing that changes how Python
    starts or where it writes bytecode, except the private bytecode folder of a test that checks for bytecode (`pycache`);
    the account's home is for the test-only start-up module, which no other code reads."""
    env = {
        "PATH": os.pathsep.join([*([str(bindir)] if bindir else []), "/usr/bin", "/bin"]),
        "HOME": str(home.parents[1] / "user"),
        "HERMES_HOME": str(home),
        ACCOUNT_VARIABLE: str(home.parent),
        "PYTHONUTF8": "1",
    }
    if pycache is not None:
        env["PYTHONPYCACHEPREFIX"] = str(pycache)
    return env


def make_platform_home(tmp_path, config=VALID_CONFIG, *, backups=False, journeys=False):
    home = tmp_path / "account" / ".hermes"
    home.mkdir(parents=True)
    (tmp_path / "user").mkdir()
    populate_home(home, config, backups=backups)
    if journeys:
        (home / "journeys").mkdir()
        (home / "journeys" / "settings").write_text(f"JOURNEY_RUNNER_SSH={ALIAS}\n", encoding="utf-8")
        (home / "journeys" / "run.lock").write_bytes(b"")
    return home


def as_bytes(text):
    return text if isinstance(text, bytes) else text.encode("utf-8")


def fake_ssh(
    tmp_path,
    prune="before: 30000000\nafter: 30000000\nroom ok\n",
    during_prune=":",
    docker=None,
    prune_stderr=b"",
    prune_exit=0,
):
    """An `ssh` on PATH that logs the command it is given and answers the room read and the prune with exactly the
    bytes given (it tells the two apart by the command text)."""
    folder = tmp_path / "bin"
    folder.mkdir()
    (tmp_path / "df.reply").write_bytes(as_bytes(df(5 * 1024 * 1024) if docker is None else docker))
    (tmp_path / "prune.reply").write_bytes(as_bytes(prune))
    (tmp_path / "prune.stderr").write_bytes(as_bytes(prune_stderr))
    log = tmp_path / "ssh.log"
    program = folder / "ssh"
    program.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$2\" >> {shlex.quote(str(log))}\n"
        'case "$2" in\n'
        f"  *prune_build_cache.sh*) {during_prune}; cat {shlex.quote(str(tmp_path / 'prune.reply'))}; "
        f"cat {shlex.quote(str(tmp_path / 'prune.stderr'))} >&2; exit {prune_exit} ;;\n"
        f"  *) cat {shlex.quote(str(tmp_path / 'df.reply'))} ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    return folder, log


def run_job(home, *argv, bindir=None):
    """The job through its real file entry point, `python -B cron/scripts/server_cleanup.py` from the checkout, in a fresh
    interpreter with an explicit environment. The runner's own interpreter finds the project through PYTHONPATH here, and
    the start-up module of the account; the checks that nothing is written start the job from a cold environment
    instead (`cold_run`)."""
    done = subprocess.run(
        [sys.executable, "-B", SCRIPT_ARGUMENT, *argv],
        env={**job_env(home, bindir), "PYTHONPATH": os.pathsep.join([str(account_site(home.parents[1])), str(REPO)])},
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    return Run(done.returncode, done.stdout, done.stderr)


def cold_run(cold, home, *argv, bindir=None, flags=WRAPPER_FLAGS, python_flags=(), pycache=None):
    """The job launched as the owner's wrapper launches it: working directory = the checkout, then
    `<cold python> -B cron/scripts/server_cleanup.py`, the disposable home as HERMES_HOME, nothing on PYTHONPATH."""
    done = subprocess.run(
        [str(cold / "bin" / "python"), *flags, *python_flags, SCRIPT_ARGUMENT, *argv],
        env=job_env(home, bindir, pycache),
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    return Run(done.returncode, done.stdout, done.stderr)


def prepare_early_exit(tmp_path, how, config, stack):
    """A cold environment and a disposable home for one early exit; a job lock that is held stays held until `stack` closes."""
    broken = config != "valid"
    home = make_platform_home(tmp_path, UNUSABLE_CONFIGS["malformed yaml"] if broken else VALID_CONFIG, backups=broken)
    (home / "cron").mkdir()
    lock = home / "cron" / "server_cleanup.lock"
    if how == "job lock held":
        stack.enter_context(hold(lock))
    elif how == "job lock is a directory":
        lock.mkdir()
    argv, expected = EARLY_EXITS[how]
    return cold_environment(tmp_path), home, argv, expected


def same_output(expected, text):
    return expected.fullmatch(text) is not None if isinstance(expected, re.Pattern) else expected == text


# --- round 4, C2: nothing is written into the environment while Python starts, nor later ---
# Start-up .pth imports (uv and virtualenv ship `_virtualenv.pth`) write bytecode before any line of the script runs, so
# the flag in the script cannot stop them; the owner's wrapper passes `-B`. Every check below starts a new, never-started
# environment: nothing is warmed before the first snapshot, and the snapshots cover the whole environment and the
# disposable home. Each launch gets an empty private folder of the test as PYTHONPYCACHEPREFIX (`pycache`), which
# takes every bytecode file Python writes, the checkout's and the environment's included: it must stay empty.


@pytest.mark.parametrize("config", ["valid", "unreadable"])
@pytest.mark.parametrize("how", sorted(EARLY_EXITS))
def test_a_cold_early_exit_leaves_the_environment_and_the_home_unchanged_and_writes_no_bytecode(
    tmp_path, bare_pycache, how, config
):
    with contextlib.ExitStack() as stack:
        cold, home, argv, (code, out, err) = prepare_early_exit(tmp_path, how, config, stack)
        before = cold_snapshot(cold, home)
        run = cold_run(cold, home, *argv, pycache=bare_pycache)
        after = cold_snapshot(cold, home)
    assert run.code == code and run.err == err and same_output(out, run.out)
    assert new_bytecode(before, after) == []
    assert differences(before, after) == []
    assert written_under(bare_pycache) == []
    assert not any(part in run.out + run.err for part in POISON_PARTS[:4])


@pytest.mark.parametrize("how", sorted(EARLY_EXITS))
def test_a_cold_early_exit_does_not_load_the_platform_config(tmp_path, how):
    with contextlib.ExitStack() as stack:
        cold, home, argv, (code, out, _) = prepare_early_exit(tmp_path, how, "valid", stack)
        run = cold_run(cold, home, *argv, python_flags=("-X", "importtime"))
    loaded = {
        line.rsplit("|", 1)[1].strip()
        for line in run.err.splitlines()
        if line.startswith("import time:") and "|" in line
    }
    assert "hermes_constants" in loaded
    assert loaded.isdisjoint(LOADERS)
    assert run.code == code and same_output(out, run.out)


def full_run(tmp_path, config, prepare=None, **ssh):
    home = make_platform_home(tmp_path, config, backups=True, journeys=True)
    if prepare is not None:
        prepare(home)
    bindir, log = fake_ssh(tmp_path, **ssh)
    before = fingerprint(home, skip=SKIP)
    run = run_job(home, bindir=bindir)
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return run, before, fingerprint(home, skip=SKIP), calls


def backups_in(prints):
    return {name: seen for name, seen in prints.items() if name == "backups" or name.startswith("backups/")}


def assert_the_other_steps_ran(
    run, calls, tmp_path, prune_line="Build-cache prune: completed. Free space did not change"
):
    assert DOCKER + "before 5.4 GB spare, after 5.4 GB spare (met).\n" in run.out
    assert "Worktrees: removed 0, kept 0, refused 0.\n" in run.out
    assert prune_line in run.out
    assert sum("prune_build_cache.sh" in call for call in calls) == 1
    assert sum("prune_build_cache.sh" not in call for call in calls) == 2
    assert str(tmp_path) not in run.out and str(REPO) not in run.out


@pytest.mark.parametrize("kind", sorted(UNUSABLE_CONFIGS))
def test_g8_setup_writes_nothing_into_the_home_for_unusable_release_settings(tmp_path, kind):
    run, before, after, calls = full_run(tmp_path, UNUSABLE_CONFIGS[kind])
    assert (run.code, run.err) == (0, "")
    assert len(backups_in(before)) == 7 and backups_in(after) == backups_in(before)
    assert after == before
    assert G8_NOT_MEASURED in run.out
    assert_the_other_steps_ran(run, calls, tmp_path)


def usable_release(tmp_path):
    """Release settings the G8 reader can use (bytes) and a function that puts the `uv` program they need in a home."""
    environment = tmp_path / "platform-environment"
    environment.mkdir()
    (environment / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (environment / "blob").write_bytes(b"x" * 1000)
    config = (
        "release:\n  units:\n    sandbox-tunnel: hermes-sandbox-tunnel\n"
        f"  health_url: http://127.0.0.1:8080/health\n  venv_dir: {environment}\n"
    )

    def with_uv(home):
        (home / "bin").mkdir()
        (home / "bin" / "uv").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (home / "bin" / "uv").chmod(0o755)

    return config.encode("utf-8"), with_uv


def test_g8_setup_with_usable_release_settings_measures_the_room_and_writes_nothing(tmp_path):
    config, with_uv = usable_release(tmp_path)
    gained = "before: 30000000\nafter: 31000000\nroom ok\n"
    run, before, after, calls = full_run(tmp_path, config, with_uv, prune=gained)
    assert (run.code, run.err) == (0, "")
    assert after == before
    assert G8_MEASURED.search(run.out) is not None and "could not be measured" not in run.out
    assert_the_other_steps_ran(run, calls, tmp_path, PRUNE_GAIN)


RELEASE_FILES = {
    "release-snapshots/snap-0/data": b"old snapshot",
    "release-snapshots/snap-1/data": b"newest snapshot",
    "release-environment/state": b"environment",
    "release-guards.json": b"{}",
}


def release_overlap(tmp_path, pycache, flags=WRAPPER_FLAGS):
    """An ordinary run from a cold environment while another process holds the platform's release lock."""
    config, with_uv = usable_release(tmp_path)
    home = make_platform_home(tmp_path, config, backups=True, journeys=True)
    with_uv(home)
    for name, content in RELEASE_FILES.items():
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_bytes(content)
    bindir, log = fake_ssh(tmp_path, prune="before: 30000000\nafter: 31000000\nroom ok\n")
    cold = cold_environment(tmp_path)
    release_lock = home / ".release.lock"
    with hold(release_lock):
        inode = release_lock.stat().st_ino
        before = cold_snapshot(cold, home)
        run = cold_run(cold, home, bindir=bindir, flags=flags, pycache=pycache)
        after = cold_snapshot(cold, home)
        assert not is_free(release_lock)
    assert release_lock.stat().st_ino == inode
    return run, before, after, log.read_text(encoding="utf-8").splitlines(), home


def test_a_cold_ordinary_run_while_the_release_lock_is_held_changes_only_the_jobs_own_files(tmp_path, bare_pycache):
    run, before, after, calls, home = release_overlap(tmp_path, bare_pycache)
    assert (run.code, run.err) == (0, "")
    assert G8_MEASURED.search(run.out) is not None
    assert_the_other_steps_ran(run, calls, tmp_path, PRUNE_GAIN)
    assert new_bytecode(before, after) == []
    assert written_under(bare_pycache) == []
    changes = differences(before, after)
    assert [change for change in changes if not (change[0] == "+" and change[1:] in JOB_OWN_FILES)] == []
    assert "+home/cron/server_cleanup.lock" in changes
    for name, content in RELEASE_FILES.items():
        assert (home / name).read_bytes() == content


@pytest.mark.parametrize("launch", ["an invalid argument", "an ordinary run while the release lock is held"])
def test_the_same_cold_launch_without_the_flag_writes_start_up_bytecode_into_the_environment_only(
    tmp_path, bare_pycache, launch
):
    if launch == "an invalid argument":
        with contextlib.ExitStack() as stack:
            cold, home, argv, _ = prepare_early_exit(tmp_path, "one argument", "valid", stack)
            run = cold_run(cold, home, *argv, flags=(), pycache=bare_pycache)
        assert (run.code, run.out, run.err) == (2, "", USAGE)
    else:
        run, _, _, _, _ = release_overlap(tmp_path, bare_pycache, flags=())
        assert (run.code, run.err) == (0, "")
    def mirror(folder):
        return str(folder).lstrip("/") + "/"  # the prefix mirrors the path of each source file

    environment, working, checkout = mirror(tmp_path / "cold-environment"), mirror(tmp_path), mirror(REPO)
    written = [name for name in written_under(bare_pycache) if (bare_pycache / name).is_file()]
    assert any(name.startswith(environment) and name.endswith("/_virtualenv." + sys.implementation.cache_tag + ".pyc") for name in written)
    # the standard library modules that the script imports before its flag line are written too: the prefix starts empty
    beside = [name for name in written if name.startswith(checkout) or (name.startswith(working) and not name.startswith(environment))]
    assert beside == []


@pytest.mark.parametrize("kind", sorted(UNUSABLE_CONFIGS) + ["a read that raises"])
def test_the_release_settings_read_makes_no_backup_and_puts_the_process_back(world, capsys, monkeypatch, kind):
    from hermes_cli import config_backups, config_home

    if kind == "a read that raises":
        populate_home(world.home, VALID_CONFIG, backups=True)

        def broken():
            raise OSError(errno.EIO, POISON)

        monkeypatch.setattr(release_cmd, "read_raw_config", broken)
    else:
        populate_home(world.home, UNUSABLE_CONFIGS[kind], backups=True)
    originals = (config_backups.backup_config, config_home.initialize_home)
    before = fingerprint(world.home)
    assert REAL_G8_READER() is None
    assert capsys.readouterr() == ("", "")
    assert fingerprint(world.home) == before
    assert (config_backups.backup_config, config_home.initialize_home) == originals


def test_a_real_backup_still_works_after_the_release_settings_read(world):
    from hermes_cli import config_backups

    config = world.home / "config.yaml"
    config.write_text("model:\n  default: x\n", encoding="utf-8")
    assert REAL_G8_READER() is None
    copy = config_backups.backup_config(config, "manual")
    assert copy is not None and copy.read_text(encoding="utf-8") == "model:\n  default: x\n"


# --- review finding 2 of round 2: the ssh adapter keeps the line endings and the bytes it received ---
# A real `ssh` program, first on PATH, writes exactly the bytes a case gives, so the job's own adapter, the reused room
# reader and the prune parser see them (the program tells the prune from the Docker read by the command text).
# Each table has a control with line feeds only, and every other row must come out as "not understood".

REAL_SUBPROCESS_RUN = subprocess.run
GAINED = "before: 30000000\nafter: 31000000\nroom ok\n"
DF_NUMBER = DOCKER_5GIB.splitlines()[1]
DOCKER_MET = DOCKER + "before 5.4 GB spare, after 5.4 GB spare (met).\n"
DOCKER_NOT_MEASURED = DOCKER + "before could not be measured, after could not be measured.\n"
RAW_REPLY_TEXT = ("\r", "\x00", "\ufffd", "ключ", "日本語", "Avail", "room ok", "before:", "30000000", "31000000", DF_NUMBER)
PRUNE_BAD = {
    "carriage returns only": b"before: 30000000\rafter: 31000000\rroom ok\r",
    "carriage returns and line feeds": b"before: 30000000\r\nafter: 31000000\r\nroom ok\r\n",
    "the first line feed is a carriage return": b"before: 30000000\rafter: 31000000\nroom ok\n",
    "the middle line ends with a carriage return and line feed": b"before: 30000000\nafter: 31000000\r\nroom ok\n",
    "the last line feed is a carriage return": b"before: 30000000\nafter: 31000000\nroom ok\r",
    "the last line ends with a carriage return and line feed": b"before: 30000000\nafter: 31000000\nroom ok\r\n",
    "a carriage return after the last line feed": b"before: 30000000\nafter: 31000000\nroom ok\n\r",
    "invalid utf-8 after the reply": b"before: 30000000\nafter: 31000000\nroom ok\n\xff\xfe\n",
    "invalid utf-8 inside a number": b"before: 30\xff000\nafter: 31000000\nroom ok\n",
    "a nul byte after the reply": b"before: 30000000\nafter: 31000000\nroom ok\n\x00",
    "a nul byte inside a line": b"before: 30000000\nafter: 31\x00000000\nroom ok\n",
    "multibyte text after the reply": (GAINED + "ключ 日本語\n").encode("utf-8"),
    "multibyte digits": "before: 30000000\nafter: ３１０００００\nroom ok\n".encode("utf-8"),
    "an empty reply": b"",
}
REFUSAL = refusal_stderr(REFUSALS[0]).encode("utf-8")
REFUSAL_BAD = {
    "carriage returns and line feeds": REFUSAL.replace(b"\n", b"\r\n"),
    "a carriage return in place of the line feed": REFUSAL.replace(b"\n", b"\r"),
    "a carriage return after the line feed": REFUSAL + b"\r",
    "invalid utf-8 inside the reason": b"prune_build_cache: docker does not \xffanswer; nothing was changed\n",
    "a nul byte after the line feed": REFUSAL + b"\x00",
    "multibyte text after the line feed": REFUSAL + "ключ 日本語\n".encode("utf-8"),
    "an empty message": b"",
}
DOCKER_BAD = {
    "carriage returns only": DOCKER_5GIB.replace("\n", "\r").encode("utf-8"),
    "carriage returns and line feeds": DOCKER_5GIB.replace("\n", "\r\n").encode("utf-8"),
    "the header ends with a carriage return": f"Avail\r{DF_NUMBER}\n".encode("utf-8"),
    "the header ends with a carriage return and line feed": f"Avail\r\n{DF_NUMBER}\n".encode("utf-8"),
    "the number ends with a carriage return and line feed": f"Avail\n{DF_NUMBER}\r\n".encode("utf-8"),
    "the number ends with a carriage return": f"Avail\n{DF_NUMBER}\r".encode("utf-8"),
    "invalid utf-8 before the header": b"\xff" + DOCKER_5GIB.encode("utf-8"),
    "invalid utf-8 inside the number": f"Avail\n{DF_NUMBER[:4]}".encode() + b"\xff" + f"{DF_NUMBER[4:]}\n".encode(),
    "a nul byte after the number": DOCKER_5GIB.encode("utf-8") + b"\x00",
    "a nul byte inside the number": f"Avail\n{DF_NUMBER[:4]}\x00{DF_NUMBER[4:]}\n".encode("utf-8"),
    "multibyte text after the answer": (DOCKER_5GIB + "ключ 日本語\n").encode("utf-8"),
    "an empty answer": b"",
}


def real_adapter(monkeypatch, tmp_path, **ssh):
    """Server 2 is reached through the job's own adapter and a real `ssh` that writes exactly the bytes given."""
    folder, log = fake_ssh(tmp_path, **ssh)
    monkeypatch.setattr(subprocess, "run", REAL_SUBPROCESS_RUN)
    monkeypatch.setenv("PATH", os.pathsep.join([str(folder), os.environ.get("PATH", os.defpath)]))
    return log


def reads_and_prunes(log):
    calls = log.read_text(encoding="utf-8").splitlines()
    prunes = [call for call in calls if "prune_build_cache.sh" in call]
    return [call for call in calls if call not in prunes], prunes


def docker_line(run):
    return next(line + "\n" for line in run.out.splitlines() if line.startswith(DOCKER))


def assert_no_raw_reply_text(run):
    assert run.err == "" and run.out.isascii()
    assert [token for token in RAW_REPLY_TEXT if token in run.out] == []


def test_a_prune_reply_with_line_feeds_only_completes_through_the_real_adapter(world, capsys, monkeypatch, tmp_path):
    log = real_adapter(monkeypatch, tmp_path, prune=GAINED)
    run = go(capsys)
    reads, prunes = reads_and_prunes(log)
    assert (run.code, run.err, world.ssh_calls) == (0, "", []) and (len(reads), len(prunes)) == (2, 1)
    assert PRUNE_GAIN in run.out and MALFORMED_LINE not in run.out and DOCKER_MET in run.out
    assert_no_raw_reply_text(run)


@pytest.mark.parametrize("noise", [b"warning \xff\xfe\r\n", b"\x00\r", "ключ 日本語\n".encode("utf-8"), b""], ids=repr)
def test_a_prune_that_completes_is_not_changed_by_what_ssh_writes_to_stderr(world, capsys, monkeypatch, tmp_path, noise):
    real_adapter(monkeypatch, tmp_path, prune=GAINED, prune_stderr=noise)
    run = go(capsys)
    assert (run.code, run.err) == (0, "") and PRUNE_GAIN in run.out and MALFORMED_LINE not in run.out
    assert_no_raw_reply_text(run)


@pytest.mark.parametrize("reply", sorted(PRUNE_BAD))
def test_a_prune_reply_with_other_line_endings_or_bytes_is_not_understood_through_the_real_adapter(
    world, capsys, monkeypatch, tmp_path, reply
):
    log = real_adapter(monkeypatch, tmp_path, prune=PRUNE_BAD[reply])
    run = go(capsys)
    reads, prunes = reads_and_prunes(log)
    assert (run.code, run.err, world.ssh_calls) == (0, "", []) and (len(reads), len(prunes)) == (2, 1)
    assert MALFORMED_LINE in run.out
    assert "completed" not in run.out and "Free space" not in run.out and "net change" not in run.out
    assert "Worktrees: removed 0, kept 0, refused 0.\n" in run.out and DOCKER_MET in run.out
    assert_no_raw_reply_text(run)
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


@pytest.mark.parametrize("reason", REFUSALS)
def test_a_refusal_with_line_feeds_only_is_recognized_through_the_adapter(world, capsys, monkeypatch, tmp_path, reason):
    real_adapter(monkeypatch, tmp_path, prune=b"", prune_stderr=refusal_stderr(reason), prune_exit=1)
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert f"Build-cache prune: refused, no prune ran. Reason: {reason}.\n" in run.out and FAILED_LINE not in run.out


@pytest.mark.parametrize("message", sorted(REFUSAL_BAD))
def test_a_refusal_with_other_line_endings_or_bytes_is_not_recognized(world, capsys, monkeypatch, tmp_path, message):
    real_adapter(monkeypatch, tmp_path, prune=b"", prune_stderr=REFUSAL_BAD[message], prune_exit=1)
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert FAILED_LINE in run.out and "no prune ran" not in run.out and "nothing was changed" not in run.out
    assert "completed" not in run.out and "Free space" not in run.out
    assert_no_raw_reply_text(run)


def test_a_docker_answer_with_line_feeds_only_is_a_met_sample_through_the_adapter(world, capsys, monkeypatch, tmp_path):
    log = real_adapter(monkeypatch, tmp_path, prune=GAINED)
    world.state.write_text(json.dumps({"docker": int(NOW.timestamp()) - 3600}), encoding="utf-8")
    run = go(capsys)
    assert (run.code, run.err, world.ssh_calls) == (0, "", []) and len(reads_and_prunes(log)[0]) == 2
    assert docker_line(run) == DOCKER_MET and PRUNE_GAIN in run.out
    assert world.state_json() == {}


@pytest.mark.parametrize("answer", sorted(DOCKER_BAD))
def test_a_docker_answer_with_other_line_endings_or_bytes_is_never_met(world, capsys, monkeypatch, tmp_path, answer):
    log = real_adapter(monkeypatch, tmp_path, prune=GAINED, docker=DOCKER_BAD[answer])
    stored = {"docker": int(NOW.timestamp()) - 3600}
    world.state.write_text(json.dumps(stored), encoding="utf-8")
    run = go(capsys)
    reads, prunes = reads_and_prunes(log)
    assert (run.code, run.err, world.ssh_calls) == (0, "", []) and (len(reads), len(prunes)) == (2, 1)
    assert docker_line(run) == DOCKER_NOT_MEASURED and PRUNE_GAIN in run.out
    assert "GB spare" not in docker_line(run) and "(met)" not in docker_line(run) and "0.0 GB" not in docker_line(run)
    assert_no_raw_reply_text(run)
    assert world.state_json() == stored


def test_without_an_ssh_program_the_prune_is_unknown_and_the_room_is_not_measured(world, capsys, monkeypatch, tmp_path):
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(subprocess, "run", REAL_SUBPROCESS_RUN)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    run = go(capsys)
    assert (run.code, run.err, world.ssh_calls) == (0, "", [])
    assert FAILED_LINE in run.out and docker_line(run) == DOCKER_NOT_MEASURED
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


def test_the_adapter_returns_text_that_keeps_the_line_endings_it_received(tmp_path, monkeypatch):
    stdout = b"a\r\nb\rc\n\xff\x00 \xd0\xba\xd0\xbb\n"
    log = real_adapter(monkeypatch, tmp_path, prune=stdout, prune_stderr=b"e\r\n\xfe\r", prune_exit=3)
    done = server_cleanup._ssh(ALIAS, PRUNE, 30)
    assert type(done) is subprocess.CompletedProcess
    assert (done.returncode, done.stdout, done.stderr) == (3, "a\r\nb\rc\n\ufffd\x00 кл\n", "e\r\n\ufffd\r")
    assert done.args == ["ssh", ALIAS, PRUNE]
    assert log.read_text(encoding="utf-8") == PRUNE + "\n"


def test_the_adapter_gives_ssh_no_standard_input(tmp_path, monkeypatch):
    seen = shlex.quote(str(tmp_path / "stdin"))
    probe = f"if [ /dev/stdin -ef /dev/null ]; then echo null > {seen}; else echo other > {seen}; fi"
    real_adapter(monkeypatch, tmp_path, during_prune=probe)
    seen = tmp_path / "stdin"
    assert server_cleanup._ssh(ALIAS, PRUNE, 30).returncode == 0
    assert seen.read_text(encoding="utf-8") == "null\n"
    REAL_SUBPROCESS_RUN([str(tmp_path / "bin" / "ssh"), ALIAS, PRUNE], input=b"", capture_output=True, timeout=30)
    assert seen.read_text(encoding="utf-8") == "other\n"


def test_the_adapter_keeps_its_time_bound_and_its_time_out(tmp_path, monkeypatch):
    real_adapter(monkeypatch, tmp_path, during_prune="exec sleep 30")
    with pytest.raises(subprocess.TimeoutExpired):
        server_cleanup._ssh(ALIAS, PRUNE, 0.5)
    monkeypatch.setattr(server_cleanup, "PRUNE_SECONDS", 0.5)
    assert server_cleanup._prune((ALIAS, S2_DIR), "held").kind == "timeout"


FRESH_REPLIES = {
    "a prune reply with line feeds only": (
        {"prune": GAINED},
        (PRUNE_GAIN, DOCKER_MET),
        (MALFORMED_LINE,),
    ),
    "a prune reply with carriage returns only": (
        {"prune": PRUNE_BAD["carriage returns only"]},
        (MALFORMED_LINE, DOCKER_MET),
        ("completed", "Free space", "net change"),
    ),
    "a docker answer with line feeds only": (
        {"prune": GAINED},
        (PRUNE_GAIN, DOCKER_MET),
        (DOCKER_NOT_MEASURED,),
    ),
    "a docker answer with carriage returns only": (
        {"prune": GAINED, "docker": DOCKER_BAD["carriage returns only"]},
        (PRUNE_GAIN, DOCKER_NOT_MEASURED),
        ("GB spare", "(met)"),
    ),
}


@pytest.mark.parametrize("case", sorted(FRESH_REPLIES))
def test_the_job_started_as_a_file_gets_the_line_endings_ssh_wrote(tmp_path, case):
    ssh, wanted, unwanted = FRESH_REPLIES[case]
    run, before, after, calls = full_run(tmp_path, VALID_CONFIG, **ssh)
    assert (run.code, run.err) == (0, "")
    assert [text for text in wanted if text not in run.out] == []
    assert [text for text in unwanted if text in run.out] == []
    assert sum("prune_build_cache.sh" in call for call in calls) == 1 and len(calls) == 3
    assert after == before
    assert_no_raw_reply_text(run)


# --- review finding 3: a reader that could not be set up at first is set up again for the after sample ---
# Only the read-only setup is repeated, and only once; the prune is never repeated.

G8_AFTER_ONLY = re.compile(
    r"^Release room check \(G8\): before could not be measured, after [^,\n]+ (?:spare|short) "
    r"\((?:met|not met)\)\.$",
    re.M,
)
RAISES = object()
PRUNE_OUTCOMES = {
    "done": (None, "Build-cache prune: completed. "),
    "failed": (Reply(1, "", "prune_build_cache: docker system prune failed\n"), FAILED_LINE),
    "timeout": (subprocess.TimeoutExpired("ssh", 600), TIMEOUT_LINE),
}
FIRST_ROUTE_FAILURES = {
    "no settings file": None,
    "empty settings": "",
    "alias with a shell character": "JOURNEY_RUNNER_SSH=a;b\n",
    "multibyte alias": "JOURNEY_RUNNER_SSH=ключ\n",
    "alias with a NUL": "JOURNEY_RUNNER_SSH=a\x00b\n",
    "a directory in place of the settings": DIRECTORY,
    "a read that raises": RAISES,
}


def prune_calls(world):
    return sum(1 for argv, _ in world.ssh_calls if "prune_build_cache.sh" in argv[-1])


def reader_setups(world, monkeypatch, *answers):
    """Stands in for the G8 reader setup; notes what had run at each call and refuses a call beyond `answers`."""
    seen = []

    def setup():
        seen.append(list(world.events))
        if len(seen) > len(answers):
            world.violations.append("one more reader setup than expected")
            raise AssertionError("one more reader setup than expected")
        return answers[len(seen) - 1]

    monkeypatch.setattr(server_cleanup, "_g8_reader", setup)
    return seen


def count_route_reads(monkeypatch, *, first_raises=False):
    reads = []
    real = release_cmd._journey_settings

    def counted(path):
        reads.append(path)
        if first_raises and len(reads) == 1:
            raise OSError(errno.EIO, POISON)
        return real(path)

    monkeypatch.setattr(release_cmd, "_journey_settings", counted)
    return reads


@pytest.mark.parametrize("outcome", sorted(PRUNE_OUTCOMES))
def test_a_failed_first_reader_setup_is_tried_again_for_the_after_sample(world, capsys, monkeypatch, outcome):
    reply, expected = PRUNE_OUTCOMES[outcome]
    setups = reader_setups(world, monkeypatch, None, world.reader)
    world.fresh(g8=[g8(2 * GiB)])
    if reply is not None:
        world.prune = [reply]
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert setups == [[], ["df", "worktrees", "prune"]]
    assert world.events == ["df", "worktrees", "prune", "g8", "df"]
    assert G8 + "before could not be measured, after 2.1 GB spare (met).\n" in run.out
    assert expected in run.out
    assert prune_calls(world) == 1
    assert is_free(world.job_lock) and is_free(world.journeys_lock)


def test_a_reader_setup_that_fails_twice_is_not_tried_a_third_time(world, capsys, monkeypatch):
    setups = reader_setups(world, monkeypatch, None, None)
    world.fresh(g8=[])
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert setups == [[], ["df", "worktrees", "prune"]]
    assert world.events == ["df", "worktrees", "prune", "df"]
    assert G8 + "before could not be measured, after could not be measured.\n" in run.out
    assert prune_calls(world) == 1


def test_a_reader_setup_that_worked_is_not_repeated(world, capsys, monkeypatch):
    setups = reader_setups(world, monkeypatch, world.reader)
    assert_silent(go(capsys))
    assert setups == [[]]
    assert world.events == FULL_ORDER


@pytest.mark.parametrize("how", ["refusal", "raises", "adapters raise"])
def test_release_settings_that_failed_at_first_are_read_again_for_the_after_sample(world, capsys, monkeypatch, how):
    monkeypatch.setattr(server_cleanup, "_g8_reader", REAL_G8_READER)
    asked = []

    def root_settings():
        asked.append("settings")
        print(POISON)
        if len(asked) == 1 and how == "raises":
            raise OSError(POISON)
        if len(asked) == 1 and how == "refusal":
            return 1
        return ("ROOT", "SETTINGS")

    def adapters(root, settings, new):
        if len(asked) == 1:
            raise ValueError(POISON)
        return world.reader, "ACTIONS"

    monkeypatch.setattr(release_cmd, "_root_settings", root_settings)
    monkeypatch.setattr(release_cmd, "_adapters", adapters)
    world.fresh(g8=[g8(2 * GiB)])
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert asked == ["settings", "settings"]
    assert world.events == ["df", "worktrees", "prune", "g8", "df"]
    assert G8 + "before could not be measured, after 2.1 GB spare (met).\n" in run.out
    assert not any(part in run.out for part in POISON_PARTS)
    assert prune_calls(world) == 1


def test_release_settings_that_appear_during_the_run_are_used_for_the_after_sample(tmp_path):
    config, with_uv = usable_release(tmp_path)
    home = make_platform_home(tmp_path, MISSING, journeys=True)
    with_uv(home)
    later = tmp_path / "later.yaml"
    later.write_bytes(config)
    copy = f"cp {shlex.quote(str(later))} {shlex.quote(str(home / 'config.yaml'))}"
    bindir, log = fake_ssh(tmp_path, during_prune=copy)
    skip = SKIP | {"config.yaml"}
    before = fingerprint(home, skip=skip)
    run = run_job(home, bindir=bindir)
    calls = log.read_text(encoding="utf-8").splitlines()
    assert (run.code, run.err) == (0, "")
    assert G8_AFTER_ONLY.search(run.out) is not None
    assert sum("prune_build_cache.sh" in call for call in calls) == 1
    assert (home / "config.yaml").read_bytes() == config
    assert fingerprint(home, skip=skip) == before


@pytest.mark.parametrize("first", sorted(FIRST_ROUTE_FAILURES))
def test_a_runner_route_that_failed_at_first_is_read_again_for_the_after_read(world, capsys, monkeypatch, first):
    broken = FIRST_ROUTE_FAILURES[first]
    reads = count_route_reads(monkeypatch, first_raises=broken is RAISES)
    if broken is None or broken is DIRECTORY:
        world.settings.unlink()
    if broken is DIRECTORY:
        world.settings.mkdir()
    elif broken is not None and broken is not RAISES:
        world.write_settings(broken)

    def repair():
        if world.settings.is_dir():
            world.settings.rmdir()
        world.write_settings(f"JOURNEY_RUNNER_SSH={ALIAS}\n")

    world.fresh(df=[df(5 * 1024 * 1024)], prune=[])
    world.hooks[("worktrees", 1)] = repair
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert world.events == ["g8", "worktrees", "g8", "df"]
    assert len(reads) == 2
    assert ROUTE_LINE in run.out
    assert DOCKER + "before could not be measured, after 5.4 GB spare (met).\n" in run.out
    assert prune_calls(world) == 0
    assert run.out.isascii() and not any(part in run.out for part in POISON_PARTS)
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


def test_a_usable_runner_route_is_read_once(world, capsys, monkeypatch):
    reads = count_route_reads(monkeypatch)
    assert_silent(go(capsys))
    assert len(reads) == 1 and world.events == FULL_ORDER


def test_a_runner_route_that_stays_unusable_is_read_twice_and_never_prunes(world, capsys, monkeypatch):
    reads = count_route_reads(monkeypatch)
    world.settings.unlink()
    world.skip_server2()
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert len(reads) == 2 and world.events == ["g8", "worktrees", "g8"]
    assert ROUTE_LINE in run.out and world.ssh_calls == []


# --- review finding 4: the prune's outcome word must agree with its own final reading ---
# prune_build_cache.sh prints "room ok" exactly when its final reading is readable and at least the target, and
# "room short" otherwise (an unreadable final reading counts as short).

AT_TARGET = DOCKER_ROOM_KIB
LARGEST_READING = 999_999_999_999_999
WORD_AGREES = [
    ("ok", AT_TARGET),
    ("ok", AT_TARGET + 1),
    ("ok", LARGEST_READING),
    ("short", AT_TARGET - 1),
    ("short", 1),
    ("short", 0),
    ("short", "unreadable"),
]
WORD_CONTRADICTS = [
    ("ok", "unreadable"),
    ("ok", 0),
    ("ok", 6),
    ("ok", AT_TARGET - 1),
    ("short", AT_TARGET),
    ("short", AT_TARGET + 1),
    ("short", LARGEST_READING),
]
ROOM_READINGS = {
    "met": ([df(5 * 1024 * 1024)] * 2, "before 5.4 GB spare, after 5.4 GB spare (met).\n"),
    "short": (SHORT_DOCKER, "before 1.1 GB short, after 1.1 GB short (not met).\n"),
    "unreadable": ([OSError("a"), OSError("b")], "before could not be measured, after could not be measured.\n"),
}


@pytest.mark.parametrize("before", [5, "unreadable"])
@pytest.mark.parametrize("word, after", WORD_AGREES, ids=lambda value: str(value))
def test_a_prune_reply_whose_outcome_agrees_with_its_final_reading_is_understood(world, capsys, word, after, before):
    world.cleanup = [server1_removal()]
    world.prune = [prune_ok(before, after, word)]
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert MALFORMED_LINE not in run.out
    assert "Build-cache prune: completed. " in run.out
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out


@pytest.mark.parametrize("room", sorted(ROOM_READINGS))
@pytest.mark.parametrize("before", [5, "unreadable"])
@pytest.mark.parametrize("word, after", WORD_CONTRADICTS, ids=lambda value: str(value))
def test_a_prune_reply_that_contradicts_its_own_final_reading_is_not_understood(
    world, capsys, word, after, before, room
):
    readings, line = ROOM_READINGS[room]
    world.fresh(df=readings, prune=[prune_ok(before, after, word)], cleanup=[server1_removal()])
    run = go(capsys)
    assert run.code == 0 and run.err == ""
    assert MALFORMED_LINE in run.out
    assert "Build-cache prune: completed" not in run.out and "Free space" not in run.out
    assert DOCKER + line in run.out
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert ("Short on room after cleanup:" in run.out) == (room == "short")
    assert prune_calls(world) == 1
    assert is_free(world.journeys_lock) and is_free(world.job_lock)



# --- round 4, C4: a reading of the prune is a canonical decimal of any length ---
# prune_build_cache.sh prints each reading as decimal digits without leading zeros, of any length, or the word
# unreadable. An int converts to and from text only up to sys.get_int_max_str_digits() digits, so the job keeps the
# readings as text. The oracle below works with exact integers in chunks of 500 digits, under any limit.

BEYOND_THE_LIMIT = max(5000, sys.get_int_max_str_digits() + 500)
ROOM_TEXT = str(DOCKER_ROOM_KIB)
READINGS = {
    "15 digits": "999999999999999",
    "16 digits": "1234567890123456",
    "20 digits": "12345678901234567890",
    "2^64 + 5": "18446744073709551621",
    "300 digits": "1234567890" * 30,
    "more digits than an int converts": ("9876543210" * (BEYOND_THE_LIMIT // 10 + 1))[:BEYOND_THE_LIMIT],
}
BIG = READINGS["300 digits"]


def exact_int(text):
    value = 0
    for start in range(0, len(text), 500):
        chunk = text[start : start + 500]
        value = value * 10 ** len(chunk) + int(chunk)
    return value


def exact_text(value):
    chunks = []
    while value:
        value, low = divmod(value, 10**500)
        chunks.append(f"{low:0500d}")
    return "".join(reversed(chunks)).lstrip("0") or "0"


def one_more(reading):
    return exact_text(exact_int(reading) + 1)


def reply_text(before, after, word):
    return f"before: {before}\nafter: {after}\nroom {word}\n"


def net_line(before, after):
    """The sentence the report owes for two readings, worked out with exact integers."""
    if "unreadable" in (before, after):
        return "Its net change is not known because a reading could not be measured.\n"
    net = exact_int(after) - exact_int(before)
    if net == 0:
        return "Free space did not change" + TAIL + ", and it does not show that nothing was removed.\n"
    tenths = (abs(net) * 1024 + 50_000_000) // 100_000_000
    size = "less than 0.1 GB" if tenths == 0 else f"{exact_text(tenths // 10)}.{tenths % 10} GB"
    return f"Free space {'rose' if net > 0 else 'fell'} by {size}" + TAIL + ".\n"


def valid_replies():
    table = {}
    for name, reading in READINGS.items():
        table[f"{name} as the before reading, a short room after"] = (reading, "6", "short")
        table[f"{name} as the before reading, the room target after"] = (reading, ROOM_TEXT, "ok")
        table[f"{name} as the after reading"] = ("5", reading, "ok")
        table[f"{name} as both readings"] = (reading, reading, "ok")
        table[f"{name} rising by one KiB"] = (reading, one_more(reading), "ok")
        table[f"{name} falling by one KiB"] = (one_more(reading), reading, "ok")
        table[f"{name} before an unreadable after reading"] = (reading, "unreadable", "short")
        table[f"{name} after an unreadable before reading"] = ("unreadable", reading, "ok")
    return table


VALID = valid_replies()
NOT_UNDERSTOOD_PARTS = ("\x00", "٣", "１", "\r")


def assert_the_reply_is_not_understood(world, run):
    assert (run.code, run.err) == (0, "")
    assert MALFORMED_LINE in run.out
    assert "Build-cache prune: completed" not in run.out and "Free space" not in run.out
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert world.events == FULL_ORDER and not any(part in run.out for part in NOT_UNDERSTOOD_PARTS)
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


@pytest.mark.parametrize("case", sorted(VALID))
def test_a_prune_reply_with_readings_of_any_length_is_understood_and_its_net_change_is_exact(world, capsys, case):
    before, after, word = VALID[case]
    world.prune = [reply_text(before, after, word)]
    world.cleanup = [server1_removal()]
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert MALFORMED_LINE not in run.out and FAILED_LINE not in run.out
    assert "Build-cache prune: completed. " + net_line(before, after) in run.out
    assert "Worktrees: removed 1 (their branches stay), kept 0, refused 0.\n" in run.out
    assert world.events == FULL_ORDER and run.out.isascii()
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


@pytest.mark.parametrize("name", sorted(READINGS))
@pytest.mark.parametrize("shape", ["flat", "falling by one KiB"])
def test_a_flat_or_falling_prune_with_readings_of_any_length_keeps_the_job_silent(world, capsys, name, shape):
    reading = READINGS[name]
    before, after = (reading, reading) if shape == "flat" else (one_more(reading), reading)
    world.prune = [reply_text(before, after, "ok")]
    assert_silent(go(capsys))
    assert world.events == FULL_ORDER


@pytest.mark.parametrize("digits", [16, 300, BEYOND_THE_LIMIT])
def test_the_net_change_of_readings_of_any_length_is_exact_down_to_one_kib_and_up_to_the_last_digit(
    world, capsys, digits
):
    low, high = "1" + "0" * (digits - 1), "2" + "0" * (digits - 1)
    giant = "1024" + "0" * (digits - 10) + ".0 GB"
    world.fresh(prune=[reply_text(low, high, "ok")], cleanup=[server1_removal()])
    assert f"Free space rose by {giant}{TAIL}.\n" in go(capsys).out
    world.fresh(prune=[reply_text(high, low, "ok")], cleanup=[server1_removal()])
    assert f"Free space fell by {giant}{TAIL}.\n" in go(capsys).out
    world.fresh(prune=[reply_text("9" * digits, "1" + "0" * digits, "ok")], cleanup=[server1_removal()])
    assert f"Free space rose by less than 0.1 GB{TAIL}.\n" in go(capsys).out


MALFORMED_READINGS = {
    "a leading zero": "0" + BIG,
    "a leading zero on a short reading": "05",
    "two zeros": "00",
    "a plus sign": "+" + BIG,
    "a minus sign": "-" + BIG,
    "a minus sign before zero": "-0",
    "an empty reading": "",
    "a trailing space": BIG + " ",
    "a leading space": " " + BIG,
    "a space inside": BIG[:150] + " " + BIG[150:],
    "a decimal point inside": BIG[:150] + "." + BIG[150:],
    "a decimal point at the end": BIG + ".",
    "an exponent": BIG[:20] + "e5",
    "an underscore": BIG[:150] + "_" + BIG[150:],
    "letters": "12abc",
    "full-width digits": "１２３４５６７８９０１２３４５６",
    "Arabic-Indic digits": "١٢٣٤٥٦٧٨٩٠" * 2,
    "one Arabic-Indic digit among ascii digits": BIG[:150] + "٣" + BIG[151:],
    "a nul inside": BIG[:150] + "\x00" + BIG[150:],
    "a nul at the end": BIG + "\x00",
    "the word in capitals": "UNREADABLE",
    "the word with a space": "unreadable ",
    "the word and a digit": "unreadable1",
}


@pytest.mark.parametrize("where", ["before", "after"])
@pytest.mark.parametrize("name", sorted(MALFORMED_READINGS))
def test_a_reading_that_is_not_a_canonical_decimal_is_not_understood_whatever_its_length(world, capsys, name, where):
    bad = MALFORMED_READINGS[name]
    before, after = (bad, BIG) if where == "before" else (BIG, bad)
    world.prune = [reply_text(before, after, "ok")]
    world.cleanup = [server1_removal()]
    assert_the_reply_is_not_understood(world, go(capsys))


STRUCTURE = {
    "a missing line": f"before: {BIG}\nafter: {BIG}\n",
    "a missing final line feed": f"before: {BIG}\nafter: {BIG}\nroom ok",
    "an extra line": f"before: {BIG}\nafter: {BIG}\nroom ok\nextra: 1\n",
    "an empty line after the reply": f"before: {BIG}\nafter: {BIG}\nroom ok\n\n",
    "an empty line before the reply": f"\nbefore: {BIG}\nafter: {BIG}\nroom ok\n",
    "the lines in another order": f"after: {BIG}\nbefore: {BIG}\nroom ok\n",
    "a reading line twice": f"before: {BIG}\nbefore: {BIG}\nafter: {BIG}\nroom ok\n",
    "carriage returns only": f"before: {BIG}\rafter: {BIG}\rroom ok\r",
    "carriage returns and line feeds": f"before: {BIG}\r\nafter: {BIG}\r\nroom ok\r\n",
    "an outcome word that is not listed": f"before: {BIG}\nafter: {BIG}\nroom fine\n",
    "no reply at all": "",
}


@pytest.mark.parametrize("case", sorted(STRUCTURE))
def test_a_reply_that_is_not_exactly_three_lines_is_not_understood_whatever_the_length_of_its_readings(
    world, capsys, case
):
    world.prune = [STRUCTURE[case]]
    world.cleanup = [server1_removal()]
    assert_the_reply_is_not_understood(world, go(capsys))


def contradictions():
    table = {
        "ok beside an unreadable final reading": ("5", "unreadable", "ok"),
        "ok one KiB below the target": ("5", str(DOCKER_ROOM_KIB - 1), "ok"),
        "short at the target": ("5", ROOM_TEXT, "short"),
        "ok beside a final reading of zero": (BIG, "0", "ok"),
    }
    for name, reading in READINGS.items():
        table[f"short beside {name} as the final reading"] = ("5", reading, "short")
        table[f"ok beside a final reading of 6, {name} before"] = (reading, "6", "ok")
    return table


CONTRADICTIONS = contradictions()


@pytest.mark.parametrize("case", sorted(CONTRADICTIONS))
def test_an_outcome_word_that_contradicts_the_final_reading_is_not_understood_whatever_the_length(world, capsys, case):
    before, after, word = CONTRADICTIONS[case]
    world.prune = [reply_text(before, after, word)]
    world.cleanup = [server1_removal()]
    assert_the_reply_is_not_understood(world, go(capsys))


LENGTH_EDGES = [
    ("short", "9999999"),
    ("short", "10000000"),
    ("short", str(DOCKER_ROOM_KIB - 1)),
    ("ok", ROOM_TEXT),
    ("ok", str(DOCKER_ROOM_KIB + 1)),
    ("ok", "99999999"),
    ("ok", "100000000"),
    ("ok", "1" + "0" * 20),
]


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("word, after", LENGTH_EDGES, ids=lambda value: str(value))
def test_the_final_reading_meets_the_target_by_its_length_and_then_its_digits(world, capsys, word, after, flipped):
    world.prune = [reply_text("5", after, {"ok": "short", "short": "ok"}[word] if flipped else word)]
    world.cleanup = [server1_removal()]
    run = go(capsys)
    if flipped:
        assert_the_reply_is_not_understood(world, run)
    else:
        assert (run.code, run.err) == (0, "") and MALFORMED_LINE not in run.out
        assert "Build-cache prune: completed. " + net_line("5", after) in run.out


REAL_ADAPTER_CASES = sorted(
    f"{name} as the {role} reading" + (", a short room after" if role == "before" else "")
    for name in READINGS
    for role in ("before", "after")
)


@pytest.mark.parametrize("case", REAL_ADAPTER_CASES)
def test_a_prune_reply_with_readings_of_any_length_completes_through_the_real_adapter(
    world, capsys, monkeypatch, tmp_path, case
):
    before, after, word = VALID[case]
    log = real_adapter(monkeypatch, tmp_path, prune=reply_text(before, after, word))
    world.cleanup = [server1_removal()]
    run = go(capsys)
    reads, prunes = reads_and_prunes(log)
    assert (run.code, run.err, world.ssh_calls) == (0, "", []) and (len(reads), len(prunes)) == (2, 1)
    assert "Build-cache prune: completed. " + net_line(before, after) in run.out
    assert MALFORMED_LINE not in run.out and DOCKER_MET in run.out and run.out.isascii()
    assert is_free(world.journeys_lock) and is_free(world.job_lock)


PRODUCER = REPO / "scripts" / "journeys" / "prune_build_cache.sh"
PRODUCER_DOCKER = """#!/bin/sh
case "$1" in
  info)
    case "$3" in
      *SecurityOptions*) printf 'name=seccomp,profile=builtin\\nname=rootless\\n' ;;
      *) printf '/fake/docker-root\\n' ;;
    esac ;;
  ps) printf 'raphael-journeys-proxy\\n' ;;
esac
"""
PRODUCER_DF = """#!/bin/sh
queue="$PRODUCER_READINGS"
reading=$(head -n 1 "$queue")
tail -n +2 "$queue" > "$queue.rest"
cat "$queue.rest" > "$queue"
printf 'Filesystem     1024-blocks      Used Available Capacity Mounted on\\n'
printf '/dev/fake       1 1 %s 1%% /fake\\n' "$reading"
"""


def producer_stdout(tmp_path, readings):
    """What the unchanged prune_build_cache.sh prints with a fake docker and a fake df that answers `readings` in turn."""
    for tool in ("bash", "flock"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is not installed")
    folder = tmp_path / "producer-bin"
    folder.mkdir()
    for name, body in (("docker", PRODUCER_DOCKER), ("df", PRODUCER_DF)):
        (folder / name).write_text(body, encoding="utf-8")
        (folder / name).chmod(0o755)
    queue = tmp_path / "producer-readings"
    queue.write_text("".join(f"{reading}\n" for reading in readings), encoding="utf-8")
    scratch = tmp_path / "producer-tmp"
    scratch.mkdir()
    done = REAL_SUBPROCESS_RUN(
        ["bash", str(PRODUCER)],
        env={
            "PATH": os.pathsep.join([str(folder), os.environ.get("PATH", os.defpath)]),
            "TMPDIR": str(scratch),
            "PRODUCER_READINGS": str(queue),
            "LC_ALL": "C",
            "HOME": str(tmp_path),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert (done.returncode, done.stderr) == (0, "")
    return done.stdout


CONTRACT = {
    f"{name} as the {role} reading": (reading, "6", "short") if role == "before" else ("5", reading, "ok")
    for name, reading in READINGS.items()
    if name in ("16 digits", "2^64 + 5", "300 digits", "more digits than an int converts")
    for role in ("before", "after")
}


@pytest.mark.parametrize("case", sorted(CONTRACT))
def test_the_real_reply_of_the_prune_script_is_understood_by_the_job(world, capsys, tmp_path, case):
    before, after, word = CONTRACT[case]
    stdout = producer_stdout(tmp_path, [before, after, after])
    assert stdout == reply_text(before, after, word)
    world.prune = [stdout]
    world.cleanup = [server1_removal()]
    run = go(capsys)
    assert (run.code, run.err) == (0, "") and MALFORMED_LINE not in run.out
    assert "Build-cache prune: completed. " + net_line(before, after) in run.out


# --- review finding 5: a met reading before or after the prune resets the old short record ---
# Zero spare meets the target. An unreadable reading alone proves nothing. Each target has its own record.

OLD = NOW - 5 * HOUR
PREVIOUS_RECORD = b'{"docker": 1796824800, "g8": 1796824800}'
RESET_TABLE = {
    # (reading before, reading after): (the short section is reported, what the record holds afterwards)
    # "new": the report time is recorded, "old": the record stays as it was, "gone": the record is dropped
    ("met", "met"): (False, "gone"),
    ("met", "plus"): (False, "gone"),
    ("met", "short"): (True, "new"),
    ("met", "unreadable"): (False, "gone"),
    ("plus", "met"): (False, "gone"),
    ("plus", "plus"): (False, "gone"),
    ("plus", "short"): (True, "new"),
    ("plus", "unreadable"): (False, "gone"),
    ("short", "met"): (False, "gone"),
    ("short", "plus"): (False, "gone"),
    ("short", "short"): (False, "old"),
    ("short", "unreadable"): (False, "new"),
    ("unreadable", "met"): (False, "gone"),
    ("unreadable", "plus"): (False, "gone"),
    ("unreadable", "short"): (True, "new"),
    ("unreadable", "unreadable"): (False, "old"),
}


def reading(target, kind):
    if target == "g8":
        return {"met": g8(0), "plus": g8(GiB), "short": g8(-GiB), "unreadable": g8_unreadable()}[kind]
    return {
        "met": df(0),
        "plus": df(1_048_576),
        "short": df(-1_048_576),
        "unreadable": OSError("no answer"),
    }[kind]


def two_reads(target, before, after):
    return {"g8" if target == "g8" else "df": [reading(target, before), reading(target, after)]}


@pytest.mark.parametrize("target", ["g8", "docker"])
@pytest.mark.parametrize("before, after", sorted(RESET_TABLE))
def test_a_met_reading_before_or_after_the_prune_resets_the_old_short_record(world, capsys, target, before, after):
    told, record = RESET_TABLE[before, after]
    world.state.write_text(json.dumps({target: ts(OLD)}), encoding="utf-8")
    run = at(world, capsys, NOW, **two_reads(target, before, after))
    assert run.code == 0 and run.err == "" and world.events == FULL_ORDER
    assert ("Short on room after cleanup:" in run.out) == told
    assert world.state_json() == {"gone": {}, "old": {target: ts(OLD)}, "new": {target: ts(NOW)}}[record]
    assert STATE_LINE not in run.out


@pytest.mark.parametrize("target", ["g8", "docker"])
def test_a_short_reading_after_a_recovery_in_the_same_run_starts_a_new_day(world, capsys, target):
    world.state.write_text(json.dumps({target: ts(OLD)}), encoding="utf-8")
    first = at(world, capsys, NOW, **two_reads(target, "met", "short"))
    assert "Short on room after cleanup:" in first.out
    assert world.state_json() == {target: ts(NOW)}
    assert_silent(at(world, capsys, NOW + 23 * HOUR, **two_reads(target, "short", "short")))
    assert world.state_json() == {target: ts(NOW)}
    again = at(world, capsys, NOW + 24 * HOUR, **two_reads(target, "short", "short"))
    assert "Short on room after cleanup:" in again.out
    assert world.state_json() == {target: ts(NOW + 24 * HOUR)}


@pytest.mark.parametrize(
    "after, speaks",
    [("met", False), ("unreadable", True)],
    ids=["recovered", "unreadable after the recovery: the report speaks and lists what is short"],
)
@pytest.mark.parametrize("recovering, staying", [("g8", "docker"), ("docker", "g8")])
def test_a_recovery_of_one_target_leaves_the_other_targets_record_alone(
    world, capsys, recovering, staying, after, speaks
):
    world.state.write_text(json.dumps({"g8": ts(OLD), "docker": ts(OLD)}), encoding="utf-8")
    queues = {**two_reads(recovering, "met", after), **two_reads(staying, "short", "short")}
    run = at(world, capsys, NOW, **queues)
    assert ("Short on room after cleanup:" in run.out) == speaks
    assert world.state_json() == {staying: ts(NOW) if speaks else ts(OLD)}


def test_a_report_state_written_by_the_current_candidate_still_loads_and_keeps_its_format(world, capsys):
    assert ts(NOW) == 1796824800
    world.state.write_bytes(PREVIOUS_RECORD)
    assert_silent(at(world, capsys, NOW + 23 * HOUR, g8=SHORT_G8, df=SHORT_DOCKER))
    assert world.state.read_bytes() == PREVIOUS_RECORD

    later = NOW + 24 * HOUR
    run = at(world, capsys, later, g8=SHORT_G8, df=SHORT_DOCKER)
    assert "- Server 1:" in run.out and "- Server 2:" in run.out and STATE_LINE not in run.out
    assert ts(later) == 1796911200
    assert world.state.read_bytes() == b'{"docker": 1796911200.0, "g8": 1796911200.0}'

    world.state.write_bytes(PREVIOUS_RECORD)
    assert_silent(at(world, capsys, NOW + HOUR))
    assert world.state.read_bytes() == b"{}"


# --- review finding 6: one clock reading, taken when the report is decided ---
# The title, each short target's record and the daily repeat all use that one reading, and the job lock is
# held until the record is saved. A time handed to the job is used as it is and the clock is not read.

REPEATS = [
    # seconds the first run takes, seconds the second run takes, seconds between their starts, second speaks
    pytest.param(0, 0, 86_399, False, id="equal runs, one second short of a day"),
    pytest.param(0, 0, 86_400, True, id="equal runs, exactly a day"),
    pytest.param(599, 0, 86_400, False, id="long first run, a day between the starts"),
    pytest.param(599, 0, 86_999, True, id="long first run, exactly a day between the decisions"),
    pytest.param(599, 0, 86_998, False, id="long first run, one second short between the decisions"),
    pytest.param(0, 599, 85_801, True, id="long second run, exactly a day between the decisions"),
    pytest.param(0, 599, 85_800, False, id="long second run, one second short between the decisions"),
]


class Clock:
    """Stands in for `datetime` in the job; notes what had run, and whether the job lock was held, at each read."""

    def __init__(self, world, moment):
        self.world = world
        self.moment = moment
        self.reads = []

    def now(self, tz=None):
        self.reads.append((list(self.world.events), not is_free(self.world.job_lock)))
        return self.moment if tz is None else self.moment.astimezone(tz)

    def advance(self, seconds):
        self.moment += timedelta(seconds=seconds)


@pytest.fixture
def clock(world, monkeypatch):
    fake = Clock(world, NOW)
    monkeypatch.setattr(server_cleanup, "datetime", fake)
    return fake


def timed(world, capsys, clock, start, seconds, **queues):
    """A run that starts at `start` and is `seconds` further on when its last room read is made."""
    world.fresh(**queues)
    world.hooks[("df", 2)] = lambda: clock.advance(seconds)
    clock.moment = start
    clock.reads.clear()
    return go(capsys, now=None)


def test_the_clock_is_read_once_after_the_last_room_read_with_the_job_lock_held(world, capsys, clock):
    assert_silent(go(capsys, now=None))
    assert clock.reads == [(FULL_ORDER, True)]


def test_the_clock_is_read_once_when_server_2_is_not_available(world, capsys, clock):
    world.settings.unlink()
    world.skip_server2()
    run = go(capsys, now=None)
    assert run.code == 0 and run.err == "" and ROUTE_LINE in run.out
    assert clock.reads == [(["g8", "worktrees", "g8"], True)]


def test_the_early_exits_do_not_read_the_clock(world, capsys, clock):
    run = go(capsys, now=None, argv=["one", "two"])
    assert (run.code, run.out, run.err) == (2, "", USAGE)
    with hold(world.job_lock):
        assert_silent(go(capsys, now=None))
    assert clock.reads == [] and world.events == []


def test_a_job_lock_failure_reads_the_clock_once_for_its_title(world, capsys, clock):
    world.job_lock.mkdir()
    clock.moment = NOW + timedelta(minutes=7)
    run = go(capsys, now=None)
    assert (run.code, run.out, run.err) == (0, "Server cleanup report, 2026-12-09 14:07 UTC\n\n" + LOCK_LINE + "\n", "")
    assert [events for events, _ in clock.reads] == [[]]
    assert world.events == []


def test_a_time_handed_to_the_job_is_used_without_reading_the_clock(world, capsys, clock):
    run = at(world, capsys, NOW + 3 * HOUR, g8=SHORT_G8)
    assert run.out.startswith("Server cleanup report, 2026-12-09 17:00 UTC\n")
    assert world.state_json() == {"g8": ts(NOW + 3 * HOUR)}
    assert clock.reads == []


@pytest.mark.parametrize("first, second, apart, repeats", REPEATS)
def test_the_title_the_record_and_the_repeat_use_the_time_of_the_report_decision(
    world, capsys, clock, first, second, apart, repeats
):
    decided = NOW + timedelta(seconds=first)
    run = timed(world, capsys, clock, NOW, first, g8=SHORT_G8)
    assert run.out.startswith(f"Server cleanup report, {decided:%Y-%m-%d %H:%M} UTC\n\nShort on room after cleanup:\n")
    assert world.state_json() == {"g8": ts(decided)}

    start = NOW + timedelta(seconds=apart)
    decided_again = start + timedelta(seconds=second)
    run = timed(world, capsys, clock, start, second, g8=SHORT_G8)
    if repeats:
        assert run.out.startswith(
            f"Server cleanup report, {decided_again:%Y-%m-%d %H:%M} UTC\n\nShort on room after cleanup:\n"
        )
        assert world.state_json() == {"g8": ts(decided_again)}
    else:
        assert_silent(run)
        assert world.state_json() == {"g8": ts(decided)}


def test_every_short_target_is_recorded_at_the_time_of_the_report_decision(world, capsys, clock):
    decided = NOW + timedelta(seconds=599)
    run = timed(world, capsys, clock, NOW, 599, g8=SHORT_G8, df=SHORT_DOCKER)
    assert run.out.startswith("Server cleanup report, 2026-12-09 14:09 UTC\n")
    assert "- Server 1:" in run.out and "- Server 2:" in run.out
    assert world.state_json() == {"docker": ts(decided), "g8": ts(decided)}


# --- review finding 3 of round 2: a report that shows a measured shortfall records its time for that target ---
# Point 16: the daily repeat counts from the last report that showed the target short. A report that shows a target
# short before the cleanup and not measured after it shows a measured shortfall too, so its time is recorded for the
# target, as it is when the target is short after the cleanup. The short-only warning, the repeat rule, the recoveries
# and the other target's record are as before.

TARGETS = ["g8", "docker"]
SHORT_WARNING = "Short on room after cleanup:\n"
SHORT_LINE = {
    "g8": "- Server 1: 1.1 GB short of the release room check (G8).\n",
    "docker": "- Server 2: 1.1 GB short of the 28 GiB (30.1 GB) journeys refresh target.\n",
}
SHORT_THEN_UNREADABLE = {
    "g8": G8 + "before 1.1 GB short, after could not be measured.\n",
    "docker": DOCKER + "before 1.1 GB short, after could not be measured.\n",
}
NOT_MEASURED = {"g8": G8_NOT_MEASURED, "docker": DOCKER_NOT_MEASURED}
SECOND = timedelta(seconds=1)
KINDS = ["met", "plus", "short", "unreadable"]
PAIRS = [(before, after) for before in KINDS for after in KINDS]


def run_at(world, capsys, clock, offset, **queues):
    """A run that the job itself dates by reading the fake clock, `offset` after NOW."""
    return timed(world, capsys, clock, NOW + offset, 0, **queues)


def listed(run):
    """The targets named under the short-room warning of a report."""
    if SHORT_WARNING not in run.out:
        return set()
    return {name for name in TARGETS if SHORT_LINE[name] in run.out}


def title(offset):
    return f"Server cleanup report, {NOW + offset:%Y-%m-%d %H:%M} UTC\n"


@pytest.mark.parametrize("target", TARGETS)
def test_a_shortfall_before_and_an_unreadable_sample_after_restarts_the_day_of_the_short_warning(
    world, capsys, clock, target
):
    short = two_reads(target, "short", "short")
    first = run_at(world, capsys, clock, 0 * HOUR, **short)
    assert first.out.startswith(title(0 * HOUR) + "\n" + SHORT_WARNING)
    assert listed(first) == {target} and world.state_json() == {target: ts(NOW)}

    second = run_at(world, capsys, clock, 23 * HOUR, **two_reads(target, "short", "unreadable"))
    assert (second.code, second.err) == (0, "") and world.events == FULL_ORDER
    assert second.out.startswith(title(23 * HOUR)) and SHORT_THEN_UNREADABLE[target] in second.out
    assert SHORT_WARNING not in second.out and STATE_LINE not in second.out
    assert world.state_json() == {target: ts(NOW + 23 * HOUR)}

    kept = world.state.read_bytes()
    stamp = world.state.stat().st_mtime_ns
    assert_silent(run_at(world, capsys, clock, 24 * HOUR, **short))
    assert_silent(run_at(world, capsys, clock, 47 * HOUR - SECOND, **short))
    assert world.state.read_bytes() == kept and world.state.stat().st_mtime_ns == stamp

    third = run_at(world, capsys, clock, 47 * HOUR, **short)
    assert third.out.startswith(title(47 * HOUR) + "\n" + SHORT_WARNING)
    assert listed(third) == {target} and world.state_json() == {target: ts(NOW + 47 * HOUR)}


@pytest.mark.parametrize("target", TARGETS)
def test_a_report_with_no_measured_shortfall_keeps_the_old_record_so_the_repeat_stays_due(world, capsys, clock, target):
    short = two_reads(target, "short", "short")
    first = run_at(world, capsys, clock, 0 * HOUR, **short)
    assert listed(first) == {target} and world.state_json() == {target: ts(NOW)}

    kept = world.state.read_bytes()
    second = run_at(world, capsys, clock, 23 * HOUR, **two_reads(target, "unreadable", "unreadable"))
    assert (second.code, second.err) == (0, "") and NOT_MEASURED[target] in second.out
    assert SHORT_WARNING not in second.out and STATE_LINE not in second.out
    assert world.state.read_bytes() == kept

    third = run_at(world, capsys, clock, 24 * HOUR, **short)
    assert third.out.startswith(title(24 * HOUR) + "\n" + SHORT_WARNING)
    assert listed(third) == {target} and world.state_json() == {target: ts(NOW + 24 * HOUR)}
    assert_silent(run_at(world, capsys, clock, 47 * HOUR, **short))
    assert listed(run_at(world, capsys, clock, 48 * HOUR, **short)) == {target}


@pytest.mark.parametrize("refreshed, kept", [("g8", "docker"), ("docker", "g8")])
def test_a_report_records_its_time_for_the_target_it_shows_short_and_not_for_the_other(
    world, capsys, clock, refreshed, kept
):
    both = {**two_reads("g8", "short", "short"), **two_reads("docker", "short", "short")}
    first = run_at(world, capsys, clock, 0 * HOUR, **both)
    assert listed(first) == {"g8", "docker"} and world.state_json() == {"g8": ts(NOW), "docker": ts(NOW)}

    queues = {**two_reads(refreshed, "short", "unreadable"), **two_reads(kept, "unreadable", "unreadable")}
    second = run_at(world, capsys, clock, 23 * HOUR, **queues)
    assert (second.code, second.err) == (0, "") and world.events == FULL_ORDER
    assert SHORT_THEN_UNREADABLE[refreshed] in second.out and NOT_MEASURED[kept] in second.out
    assert SHORT_WARNING not in second.out and STATE_LINE not in second.out
    assert world.state_json() == {refreshed: ts(NOW + 23 * HOUR), kept: ts(NOW)}

    third = run_at(world, capsys, clock, 24 * HOUR, **both)
    assert listed(third) == {"g8", "docker"}
    assert world.state_json() == {"g8": ts(NOW + 24 * HOUR), "docker": ts(NOW + 24 * HOUR)}
    assert_silent(run_at(world, capsys, clock, 47 * HOUR, **both))
    assert listed(run_at(world, capsys, clock, 48 * HOUR, **both)) == {"g8", "docker"}


def expected_record(before, after, speaks):
    """What one target's record holds after a run that found it recorded 5 hours ago: gone, old or new."""
    if "met" in (before, after) or "plus" in (before, after):
        return "new" if after == "short" else "gone"
    if after == "short" or (before, after) == ("short", "unreadable"):
        return "new" if speaks else "old"
    return "old"


def reports(pairs):
    """Whether a run speaks for these samples: an unreadable one, or a shortage that starts after a recovery."""
    return any("unreadable" in pair or (pair[1] == "short" and ("met" in pair or "plus" in pair)) for pair in pairs)


@pytest.mark.parametrize("docker_pair", PAIRS, ids=lambda pair: "docker " + "-".join(pair))
@pytest.mark.parametrize("g8_pair", PAIRS, ids=lambda pair: "g8 " + "-".join(pair))
def test_each_target_keeps_its_own_record_whatever_the_other_target_shows(world, capsys, g8_pair, docker_pair):
    world.state.write_text(json.dumps({"g8": ts(OLD), "docker": ts(OLD)}), encoding="utf-8")
    run = at(world, capsys, NOW, **two_reads("g8", *g8_pair), **two_reads("docker", *docker_pair))
    pairs = {"g8": g8_pair, "docker": docker_pair}
    speaks = reports(pairs.values())
    assert run.code == 0 and run.err == "" and world.events == FULL_ORDER and STATE_LINE not in run.out
    assert (run.out != "") == speaks
    assert listed(run) == ({name for name, pair in pairs.items() if pair[1] == "short"} if speaks else set())
    records = {name: expected_record(*pair, speaks) for name, pair in pairs.items()}
    assert world.state_json() == {
        name: ts(OLD) if record == "old" else ts(NOW) for name, record in records.items() if record != "gone"
    }


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("before, after", PAIRS, ids=lambda kind: kind)
def test_a_report_records_its_time_for_a_target_it_shows_short_when_nothing_was_recorded(
    world, capsys, target, before, after
):
    run = at(world, capsys, NOW, **two_reads(target, before, after))
    assert run.code == 0 and run.err == "" and world.events == FULL_ORDER and STATE_LINE not in run.out
    assert (run.out != "") == ("unreadable" in (before, after) or after == "short")
    assert listed(run) == ({target} if after == "short" else set())
    if after == "short" or (before, after) == ("short", "unreadable"):
        assert world.state_json() == {target: ts(NOW)}
    else:
        assert not world.state.exists()
    if (before, after) == ("short", "unreadable"):
        assert SHORT_THEN_UNREADABLE[target] in run.out and SHORT_WARNING not in run.out


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "margin, record",
    [
        pytest.param(-1, "new", id="short by the least amount"),
        pytest.param(0, "gone", id="zero spare meets the target"),
        pytest.param(1, "gone", id="one unit spare"),
    ],
)
def test_a_before_sample_short_by_the_least_amount_is_a_measured_shortfall_and_zero_spare_is_not(
    world, capsys, target, margin, record
):
    world.state.write_text(json.dumps({target: ts(OLD)}), encoding="utf-8")
    sample = g8(margin) if target == "g8" else df(margin)
    unreadable = reading(target, "unreadable")
    run = at(world, capsys, NOW, **{"g8" if target == "g8" else "df": [sample, unreadable]})
    assert run.code == 0 and run.err == "" and world.events == FULL_ORDER and SHORT_WARNING not in run.out
    assert world.state_json() == ({target: ts(NOW)} if record == "new" else {})


RENEWALS = [("short", "short"), ("unreadable", "short"), ("short", "unreadable")]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("before, after", RENEWALS, ids=lambda kind: kind)
def test_a_shortage_that_returns_after_a_recovery_is_recorded_by_the_first_report_that_shows_it(
    world, capsys, clock, target, before, after
):
    short = two_reads(target, "short", "short")
    first = run_at(world, capsys, clock, 0 * HOUR, **short)
    assert listed(first) == {target} and world.state_json() == {target: ts(NOW)}
    assert_silent(run_at(world, capsys, clock, 1 * HOUR, **two_reads(target, "short", "met")))
    assert world.state_json() == {}

    renewed = run_at(world, capsys, clock, 2 * HOUR, **two_reads(target, before, after))
    assert renewed.out.startswith(title(2 * HOUR))
    assert listed(renewed) == ({target} if after == "short" else set())
    assert world.state_json() == {target: ts(NOW + 2 * HOUR)}

    assert_silent(run_at(world, capsys, clock, 3 * HOUR, **short))
    assert_silent(run_at(world, capsys, clock, 26 * HOUR - SECOND, **short))
    again = run_at(world, capsys, clock, 26 * HOUR, **short)
    assert listed(again) == {target} and world.state_json() == {target: ts(NOW + 26 * HOUR)}


@pytest.mark.parametrize("target", TARGETS)
def test_a_record_the_job_cannot_use_is_replaced_by_the_time_of_a_report_that_shows_a_shortfall(
    world, capsys, target
):
    world.state.write_bytes(b"garbage")
    run = at(world, capsys, NOW, **two_reads(target, "short", "unreadable"))
    assert SHORT_THEN_UNREADABLE[target] in run.out and SHORT_WARNING not in run.out
    assert run.out.endswith("\n" + STATE_LINE + "\n")
    assert world.state_json() == {target: ts(NOW)}
    assert_silent(at(world, capsys, NOW + HOUR, **two_reads(target, "short", "short")))
    assert world.state_json() == {target: ts(NOW)}


@pytest.mark.parametrize("step", ["write", "replace"])
@pytest.mark.parametrize("target", TARGETS)
def test_a_time_that_cannot_be_saved_is_reported_and_the_old_record_stays(world, capsys, monkeypatch, step, target):
    active = [True]
    hits = []

    def opener(name, flags, *args, **kwargs):
        writing = flags & (os.O_WRONLY | os.O_RDWR)
        if active[0] and Path(os.fspath(name)).name.startswith("server_cleanup_state") and writing:
            hits.append(name)
            flags &= ~(os.O_WRONLY | os.O_RDWR)
        return _OPEN(name, flags, *args, **kwargs)

    def replacer(source, target_path, *args, **kwargs):
        if active[0] and Path(os.fspath(target_path)).name == "server_cleanup_state.json":
            hits.append(target_path)
            raise OSError(errno.ENOSPC, POISON)
        return os.rename(source, target_path)

    monkeypatch.setattr(os, "open" if step == "write" else "replace", opener if step == "write" else replacer)
    world.state.write_text(json.dumps({target: ts(NOW - 2 * HOUR)}), encoding="utf-8")
    kept = world.state.read_bytes()
    run = at(world, capsys, NOW, **two_reads(target, "short", "unreadable"))
    assert hits
    assert run.code == 0 and run.err == "" and world.events == FULL_ORDER
    assert SHORT_THEN_UNREADABLE[target] in run.out and SHORT_WARNING not in run.out
    assert run.out.endswith("\n" + STATE_LINE + "\n") and not any(part in run.out for part in POISON_PARTS)
    assert world.state.read_bytes() == kept
    assert sorted(p.name for p in (world.home / "cron").iterdir()) == [
        "server_cleanup.lock",
        "server_cleanup_state.json",
    ]
    assert is_free(world.job_lock) and is_free(world.journeys_lock)

    active[0] = False
    again = at(world, capsys, NOW + HOUR, **two_reads(target, "short", "unreadable"))
    assert SHORT_THEN_UNREADABLE[target] in again.out and STATE_LINE not in again.out
    assert world.state_json() == {target: ts(NOW + HOUR)}


# --- review finding 4 of round 2: the decision time is stored and compared as it is, with its fraction ---
# The record and the 24-hour comparison used the decision time cut to whole seconds, so two decisions 86,399.2 s apart
# could count as a full day. Both now take the time of the decision without rounding it. A record holds a whole or a
# fractional number of seconds, and a record of whole seconds from the previous version still loads.

MORNING = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
SOURCES = ["fake clock", "time handed to the job"]
PHASES = [0, 1, 123_456, 500_000, 900_000, 999_999]
GAPS = [
    pytest.param(86_399_200_000, False, id="86399.2 s apart"),
    pytest.param(86_399_999_999, False, id="one microsecond below a day"),
    pytest.param(86_400_000_000, True, id="exactly a day"),
    pytest.param(86_400_000_001, True, id="one microsecond above a day"),
]


def decide(world, capsys, clock, source, moment, **queues):
    """A run decided at `moment`, which the job reads from the fake clock or is handed."""
    if source == "fake clock":
        return timed(world, capsys, clock, moment, 0, **queues)
    return at(world, capsys, moment, **queues)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("phase", PHASES, ids=lambda microseconds: f"first decision at .{microseconds:06d}")
@pytest.mark.parametrize("gap, repeats", GAPS)
def test_the_daily_repeat_compares_the_decision_times_without_rounding_them(
    world, capsys, clock, target, source, phase, gap, repeats
):
    short = two_reads(target, "short", "short")
    first = MORNING + timedelta(microseconds=phase)
    second = first + timedelta(microseconds=gap)
    warned = decide(world, capsys, clock, source, first, **short)
    assert listed(warned) == {target} and world.state_json() == {target: first.timestamp()}
    kept = world.state.read_bytes()

    run = decide(world, capsys, clock, source, second, **short)
    if repeats:
        assert run.out.startswith(f"Server cleanup report, {second:%Y-%m-%d %H:%M} UTC\n\n{SHORT_WARNING}")
        assert listed(run) == {target} and world.state_json() == {target: second.timestamp()}
    else:
        assert_silent(run)
        assert world.state.read_bytes() == kept


@pytest.mark.parametrize("target", TARGETS)
def test_the_record_keeps_the_fraction_of_the_decision_time(world, capsys, clock, target):
    first = MORNING + timedelta(microseconds=123_456)
    run = timed(world, capsys, clock, first, 0, **two_reads(target, "short", "short"))
    assert listed(run) == {target}
    assert world.state.read_bytes() == f'{{"{target}": 1796817600.123456}}'.encode("ascii")


def test_every_short_target_is_recorded_at_the_fraction_of_the_decision_time(world, capsys, clock):
    first = MORNING + timedelta(microseconds=123_456)
    run = timed(world, capsys, clock, first, 0, g8=SHORT_G8, df=SHORT_DOCKER)
    assert listed(run) == {"g8", "docker"}
    assert world.state.read_bytes() == b'{"docker": 1796817600.123456, "g8": 1796817600.123456}'


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "before, after",
    [("short", "short"), ("met", "short"), ("unreadable", "short"), ("short", "unreadable")],
    ids=lambda kind: kind,
)
def test_every_way_a_report_records_a_target_records_the_fraction_of_the_decision_time(
    world, capsys, clock, target, before, after
):
    world.state.write_text(json.dumps({target: ts(NOW - 25 * HOUR)}), encoding="utf-8")
    decided = NOW + timedelta(microseconds=999_999)
    run = timed(world, capsys, clock, decided, 0, **two_reads(target, before, after))
    assert run.out.startswith("Server cleanup report, 2026-12-09 14:00 UTC\n") and STATE_LINE not in run.out
    assert world.state.read_bytes() == f'{{"{target}": 1796824800.999999}}'.encode("ascii")


PREVIOUS_GAPS = [
    pytest.param(86_399_000_000, False, id="a second below a day"),
    pytest.param(86_399_500_000, False, id="half a second below a day"),
    pytest.param(86_399_999_999, False, id="one microsecond below a day"),
    pytest.param(86_400_000_000, True, id="exactly a day"),
    pytest.param(86_400_000_001, True, id="one microsecond above a day"),
    pytest.param(86_400_500_000, True, id="half a second above a day"),
]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("gap, repeats", PREVIOUS_GAPS)
def test_a_record_of_whole_seconds_from_the_previous_version_is_accepted_and_compared_exactly(
    world, capsys, clock, target, gap, repeats
):
    record = f'{{"{target}": {ts(MORNING)}}}'.encode("ascii")
    assert record.decode("ascii").endswith("1796817600}")
    world.state.write_bytes(record)
    decided = MORNING + timedelta(microseconds=gap)
    run = timed(world, capsys, clock, decided, 0, **two_reads(target, "short", "short"))
    assert STATE_LINE not in run.out
    if repeats:
        assert listed(run) == {target} and world.state_json() == {target: decided.timestamp()}
    else:
        assert_silent(run)
        assert world.state.read_bytes() == record


ACCEPTED_STAMPS = [
    pytest.param("0", True, id="zero"),
    pytest.param("0.0", True, id="zero seconds and a fraction"),
    pytest.param("1.5", True, id="a second and a half after the epoch"),
    pytest.param("1796817600", False, id="whole seconds"),
    pytest.param("1796817600.123456", False, id="a fraction"),
    pytest.param("1796824800", False, id="whole seconds, the decision time"),
    pytest.param("1796824800.0", False, id="whole seconds with a fraction part, the decision time"),
]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("text, speaks", ACCEPTED_STAMPS)
def test_a_record_with_a_whole_or_fractional_stamp_up_to_the_decision_time_is_used(world, capsys, target, text, speaks):
    record = f'{{"{target}": {text}}}'.encode("ascii")
    world.state.write_bytes(record)
    run = at(world, capsys, NOW, **two_reads(target, "short", "short"))
    assert STATE_LINE not in run.out
    if speaks:
        assert listed(run) == {target} and world.state_json() == {target: ts(NOW)}
    else:
        assert_silent(run)
        assert world.state.read_bytes() == record


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("text", ["1796817600.123456", "1796817600.5", "1796817600.999999", "1.5"])
def test_a_stored_fractional_stamp_is_written_back_unchanged_with_the_record_of_the_other_target(
    world, capsys, target, text
):
    other = "docker" if target == "g8" else "g8"
    world.state.write_bytes(f'{{"{target}": {text}}}'.encode("ascii"))
    queues = {**two_reads(target, "unreadable", "unreadable"), **two_reads(other, "short", "short")}
    run = at(world, capsys, NOW, **queues)
    assert listed(run) == {other} and STATE_LINE not in run.out
    stamps = {target: text, other: "1796824800.0"}
    expected = "{" + ", ".join(f'"{name}": {stamps[name]}' for name in sorted(stamps)) + "}"
    assert world.state.read_bytes() == expected.encode("ascii")


# --- round 4, correction 1: the job works in the `.hermes` of its account, not in a profile home under it ---
# The script file runs as the wrapper runs it (working directory = the checkout, a fresh interpreter) with a temporary
# HOME, a fake `ssh` first on PATH that logs the number of arguments, the alias and the command it got, and locks that
# the test holds with a real flock. The account's `.hermes` and the profile home under it name different runner aliases.
# The job runs in the account's `.hermes` only (the shared-home rule): a run in the profile home is refused.

ALIAS_A = "default-home-runner"
ALIAS_B = "profile-home-runner"
NAMED_HOME_RUN = {"docker": df(-3 * 1024 * 1024), "prune": prune_ok(25_000_000, 26_000_000)}


def home_layout(tmp_path):
    """The `.hermes` in the home of the test's account and a named profile home under it, each with its own alias and
    journeys lock file."""
    default = tmp_path / "account" / ".hermes"
    profile = default / "profiles" / "work"
    for home, alias in ((default, ALIAS_A), (profile, ALIAS_B)):
        (home / "journeys").mkdir(parents=True, exist_ok=True)
        (home / "journeys" / "settings").write_text(f"JOURNEY_RUNNER_SSH={alias}\n", encoding="utf-8")
        (home / "journeys" / "run.lock").write_bytes(b"")
    return default, profile


def aliased_ssh(tmp_path, *, docker=NAMED_HOME_RUN["docker"], prune=NAMED_HOME_RUN["prune"], during_prune=":"):
    folder = tmp_path / "bin"
    folder.mkdir()
    log = tmp_path / "ssh.log"
    program = folder / "ssh"
    program.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\t%s\\t%s\\n' \"$#\" \"$1\" \"$2\" >> {shlex.quote(str(log))}\n"
        'case "$2" in\n'
        f"  *prune_build_cache.sh*) {during_prune}; printf '%s' {shlex.quote(prune)} ;;\n"
        f"  *) printf '%s' {shlex.quote(docker)} ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    return folder, log


def ssh_calls(log):
    """(argument count, alias, command) of every `ssh` call the job made, in order."""
    if not log.exists():
        return []
    return [tuple(line.split("\t", 2)) for line in log.read_text(encoding="utf-8").splitlines()]


def job_launch(tmp_path, hermes_home, bindir, *argv, user_home=None, cwd=None, pycache=None, account=None):
    """(command, options of subprocess) for the script file as the entry point; `hermes_home` None leaves HERMES_HOME
    out of the environment, and `user_home` None gives HOME the folder `user` in `tmp_path`. `cwd` None starts it in the
    checkout by its path in the repository; a working folder starts it there by its absolute path (PYTHONPATH leads the
    imports to the checkout). `pycache`, a private empty folder, becomes PYTHONPYCACHEPREFIX, so that a bytecode file is
    written there or nowhere. `account` None leaves the user database as it is, and the premise is that the real
    account's `.hermes` is not `hermes_home`; a home gives the job an account entry with that home (a run is expected)."""
    env = {
        "PATH": os.pathsep.join([str(bindir), "/usr/bin", "/bin"]),
        "HOME": str(tmp_path / "user") if user_home is None else user_home,
        "PYTHONPATH": str(REPO),
        "PYTHONUTF8": "1",
    }
    if hermes_home is not None:
        env["HERMES_HOME"] = str(hermes_home)
    if pycache is not None:
        env["PYTHONPYCACHEPREFIX"] = str(pycache)
    if account is None:
        assert hermes_home is None or real_account_folder() != Path(str(hermes_home))
    else:
        env[ACCOUNT_VARIABLE] = str(account)
        env["PYTHONPATH"] = os.pathsep.join([str(account_site(tmp_path)), str(REPO)])
    command = [sys.executable, "-B", SCRIPT_ARGUMENT if cwd is None else str(SCRIPT), *argv]
    options = {
        "env": env,
        "cwd": REPO if cwd is None else cwd,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "encoding": "utf-8",
        "errors": "replace",
    }
    return command, options


def job_in_home(tmp_path, hermes_home, bindir, *argv, user_home=None, cwd=None, pycache=None, account=None):
    """The script file as the entry point, run to its end; the arguments are those of `job_launch`."""
    command, options = job_launch(
        tmp_path, hermes_home, bindir, *argv, user_home=user_home, cwd=cwd, pycache=pycache, account=account
    )
    done = subprocess.run(command, timeout=300, **options)
    return Run(done.returncode, done.stdout, done.stderr)


def assert_a_full_run_on(log, alias):
    """Both reads and the one prune went to `alias`, each as `ssh <alias> <one command>`, and to nothing else."""
    calls = ssh_calls(log)
    assert [(count, name) for count, name, _ in calls] == [("2", alias)] * 3
    assert ["prune_build_cache.sh" in command for _, _, command in calls] == [False, True, False]


def test_a_run_in_the_account_home_uses_only_that_homes_route_locks_and_state(tmp_path, account):
    default, profile = home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    beside = tree(profile)
    run = job_in_home(tmp_path, default, bindir, account=account)
    assert (run.code, run.err) == (0, "")
    assert_a_full_run_on(log, ALIAS_A)
    assert "Build-cache prune: completed." in run.out
    assert (default / "cron" / "server_cleanup.lock").is_file()
    assert set(json.loads((default / "cron" / "server_cleanup_state.json").read_text(encoding="utf-8"))) == {"docker"}
    assert tree(profile) == beside
    assert not (profile / "cron").exists()


def test_a_journeys_lock_held_in_the_account_home_skips_the_prune_and_keeps_both_reads_on_its_route(tmp_path, account):
    default, profile = home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    with hold(default / "journeys" / "run.lock"):
        run = job_in_home(tmp_path, default, bindir, account=account)
    assert (run.code, run.err) == (0, "")
    calls = ssh_calls(log)
    assert [(count, name) for count, name, _ in calls] == [("2", ALIAS_A)] * 2
    assert not any("prune_build_cache.sh" in command for _, _, command in calls)
    assert "Build-cache prune: not run. A journeys run holds the run lock.\n" in run.out


def test_a_job_lock_held_in_the_account_home_ends_the_second_run_before_any_call(tmp_path, account):
    default, profile = home_layout(tmp_path)
    (default / "cron").mkdir()
    bindir, log = aliased_ssh(tmp_path)
    with hold(default / "cron" / "server_cleanup.lock"):
        before = tree(default)
        run = job_in_home(tmp_path, default, bindir, account=account)
        after = tree(default)
    assert (run.code, run.out, run.err) == (0, "", "")
    assert ssh_calls(log) == []
    assert after == before


def test_locks_held_in_a_profile_home_do_not_touch_a_run_in_the_account_home(tmp_path, account):
    default, profile = home_layout(tmp_path)
    (profile / "cron").mkdir()
    bindir, log = aliased_ssh(tmp_path)
    with hold(profile / "cron" / "server_cleanup.lock"), hold(profile / "journeys" / "run.lock"):
        beside = tree(profile)
        run = job_in_home(tmp_path, default, bindir, account=account)
        still_held = not is_free(profile / "cron" / "server_cleanup.lock") and not is_free(
            profile / "journeys" / "run.lock"
        )
    assert still_held
    assert (run.code, run.err) == (0, "")
    assert_a_full_run_on(log, ALIAS_A)
    assert "Build-cache prune: completed." in run.out
    assert (default / "cron" / "server_cleanup.lock").is_file()
    assert tree(profile) == beside


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_an_unset_or_empty_home_variable_is_refused_though_a_default_home_and_a_profile_exist(tmp_path, value):
    default, _ = home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, value, bindir, user_home=str(default.parent))
    assert_refused_untouched(run, before, tmp_path, log)


@pytest.mark.parametrize("name", ["another-account-home", "an account home with spaces", "ключ-日本語-home"])
def test_the_home_of_the_account_may_be_any_folder_and_its_hermes_folder_is_used_as_it_is(tmp_path, name):
    default, profile = home_layout(tmp_path)
    custom = tmp_path / name / ".hermes"
    (custom / "journeys").mkdir(parents=True)
    (custom / "journeys" / "settings").write_text(f"JOURNEY_RUNNER_SSH={ALIAS_B}\n", encoding="utf-8")
    (custom / "journeys" / "run.lock").write_bytes(b"")
    bindir, log = aliased_ssh(tmp_path)
    everything_else = tree(default)
    run = job_in_home(tmp_path, custom, bindir, account=custom.parent)
    assert (run.code, run.err) == (0, "")
    assert_a_full_run_on(log, ALIAS_B)
    assert (custom / "cron" / "server_cleanup.lock").is_file()
    assert (custom / "cron" / "server_cleanup_state.json").is_file()
    assert tree(default) == everything_else


def test_a_home_that_does_not_exist_yet_gets_its_job_lock_and_reports_no_route(tmp_path):
    default, profile = home_layout(tmp_path)
    missing = tmp_path / "not-created-yet" / ".hermes"
    bindir, log = aliased_ssh(tmp_path)
    everything_else = tree(default)
    run = job_in_home(tmp_path, missing, bindir, account=missing.parent)
    assert (run.code, run.err) == (0, "")
    assert ssh_calls(log) == []
    assert "Build-cache prune: not run. The Server 2 runner route is not set or not valid" in run.out
    assert (missing / "cron" / "server_cleanup.lock").is_file()
    assert not (missing / "journeys").exists()
    assert tree(default) == everything_else


def test_a_home_that_is_a_file_gives_the_lock_failure_line_and_no_calls(tmp_path):
    default, profile = home_layout(tmp_path)
    broken = tmp_path / "home-with-a-file" / ".hermes"
    broken.parent.mkdir()
    broken.write_bytes(b"not a directory\n")
    bindir, log = aliased_ssh(tmp_path)
    everything_else = tree(default)
    run = job_in_home(tmp_path, broken, bindir, account=broken.parent)
    assert (run.code, run.err) == (0, "")
    assert LOCK_ERROR_REPORT.fullmatch(run.out) is not None
    assert ssh_calls(log) == []
    assert broken.read_bytes() == b"not a directory\n"
    assert tree(default) == everything_else


# --- round 4, correction 2: a configured home with blanks at its ends is refused, not trimmed ---
# The journeys launchers read ${HERMES_HOME:-$HOME/.hermes} as it is written; get_hermes_home() trims the value first.
# When the two folders differ the job prints one fixed line and works in neither: no lock, file, read or call. The runs
# use the launch path of the named-home tests above: the script file, a fresh interpreter, a fake `ssh`, real flocks.

HOME_LINE = (
    "Server cleanup did not run: the platform home folder is not the same for the cleanup and for the journeys "
    "launcher. No cleanup was done."
)
HOME_REFUSAL = re.compile(
    "Server cleanup report, [0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} UTC\n\n" + re.escape(HOME_LINE) + "\n"
)
ALIAS_LITERAL = "literal-home-runner"
ALIAS_TRIMMED = "trimmed-home-runner"
MARKER = "m4rk3r-ключ-日本語"
BLANKED_HOMES = {  # the text put before and after the absolute path of a real folder
    "trailing space": ("", " "),
    "leading space": (" ", ""),
    "both ends": (" ", " "),
    "trailing tab": ("", "\t"),
    "trailing newline": ("", "\n"),
    "trailing no-break space": ("", "\u00a0"),
    "trailing ideographic space": ("", "\u3000"),
    "several trailing blanks": ("", " \t\n\u00a0\u3000 "),
    "leading tab and newline": ("\t\n", ""),
    "a blank folder after a trailing slash": ("", "/ "),
}
BLANK_ONLY_HOMES = {
    "one space": " ",
    "several spaces": "   ",
    "tab": "\t",
    "newline": "\n",
    "no-break space": "\u00a0",
    "ideographic space": "\u3000",
    "mixed blanks": " \t\n\u00a0\u3000 ",
}
CONTROL_HOMES = {  # the account a control names, and how its HERMES_HOME value spells the `.hermes` in its home
    "ordinary account": ("ordinary", str),
    "trailing slash": ("ordinary", lambda folder: f"{folder}/"),
    "double slash": ("ordinary", lambda folder: f"{folder.parent}//{folder.name}"),
    "dot component": ("ordinary", lambda folder: f"{folder.parent}/./{folder.name}"),
    "non-ASCII letters": ("non-ASCII", str),
    "non-ASCII letters and a trailing slash": ("non-ASCII", lambda folder: f"{folder}/"),
    "non-ASCII letters and a double slash": ("non-ASCII", lambda folder: f"{folder.parent}//{folder.name}"),
    "non-ASCII letters and a dot component": ("non-ASCII", lambda folder: f"{folder.parent}/./{folder.name}"),
}
HELD_IN_THE_CONFIGURED_HOME = {
    "journeys lock": "journeys/run.lock",
    "job lock": "cron/server_cleanup.lock",
    "no lock": None,
}
REFUSAL_AT_NOW = "Server cleanup report, 2026-12-09 14:00 UTC\n\n" + HOME_LINE + "\n"
RELATIVE_HOMES = {  # HERMES_HOME values that are not absolute paths, however they are spelled
    "a plain name": "relative-home",
    "zero": "0",
    "an inner blank": "relative homes/a home/with inner blanks",
    "a dot and a name": "./relative-home",
    "a parent and a name": "../relative-home",
    "a dot": ".",
    "two dots": "..",
    "a tilde": "~",
    "a tilde and a name": "~/relative-home",
    "non-ASCII letters": "relative-ключ-日本語-home",
    "a trailing slash": "relative-home/",
}
RELATIVE_USER_HOMES = {  # HOME values that are not absolute paths: the default home hangs under them
    "a name": "relative-user",
    "a dot": ".",
    "a parent and a name": "../relative-user",
    "non-ASCII letters": "relative-ключ-日本語-user",
}


def home_with(path, alias, *, cron=False):
    """A home folder of its own: the runner alias in its journeys settings, its run lock file, perhaps a cron folder."""
    (path / "journeys").mkdir(parents=True, exist_ok=True)
    (path / "journeys" / "settings").write_text(f"JOURNEY_RUNNER_SSH={alias}\n", encoding="utf-8")
    (path / "journeys" / "run.lock").write_bytes(b"")
    if cron:
        (path / "cron").mkdir(exist_ok=True)
    return path


def configured_beside_sibling(tmp_path, before="", after=""):
    """(the HERMES_HOME value `before + sibling + after`, the sibling). The sibling is the real folder that the
    platform helper makes of the value. An absolute value also names a second real folder, with another alias, which
    is the one the journeys launchers use."""
    sibling = home_with(tmp_path / "homes" / f"{MARKER}-home", ALIAS_TRIMMED, cron=True)
    value = f"{before}{sibling}{after}"
    if Path(value).is_absolute():
        home_with(Path(value), ALIAS_LITERAL)
    return value, sibling


def assert_refused_untouched(run, before, tmp_path, log, pycache=None):
    """The one refusal and nothing else: no `ssh` call, and no file or folder added, changed or removed under `tmp_path`.
    A `pycache` folder that the run was given as its bytecode folder (empty before it) has to be empty still."""
    assert (run.code, run.err) == (0, "")
    assert HOME_REFUSAL.fullmatch(run.out) is not None, run.out
    assert ssh_calls(log) == []
    assert tree(tmp_path) == before
    if pycache is not None:
        assert written_under(pycache) == []


def private_work(tmp_path):
    """The working folder of a case with a relative path: `tmp_path/work/checkout`. `..` and `../x` lead to folders
    below `tmp_path`, never to the folder that holds the real checkout, so nothing is assumed about that folder."""
    work = tmp_path / "work" / "checkout"
    work.mkdir(parents=True)
    return work


def private_checkout(tmp_path):
    """A private working folder that holds a COPY of the job script at its path in the repository, so that the
    documented line `exec <python> -B cron/scripts/server_cleanup.py` runs as it is written. Never a link into the real
    checkout: a relative home such as `.` would write through it."""
    work = private_work(tmp_path)
    (work / SCRIPT_ARGUMENT).parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, work / SCRIPT_ARGUMENT)
    return work


def seed_the_neighbours(work):
    """Inert state where the relative values of the cases lead from the working folder `work`: in the folder itself, in
    its parent, and in the sibling folders `relative-home` and `relative-user/.hermes`. Each has the job lock file of an
    earlier run (nobody holds it) and that run's report record."""
    for folder in (work, work.parent, work.parent / "relative-home", work.parent / "relative-user" / ".hermes"):
        (folder / "cron").mkdir(parents=True, exist_ok=True)
        (folder / "cron" / "server_cleanup.lock").write_bytes(b"")
        (folder / "cron" / "server_cleanup_state.json").write_bytes(b'{"docker": 1796824800.0}')


def control_home(tmp_path, case):
    """(the `.hermes` of the account the control names, its HERMES_HOME value, its runner alias). The ordinary account is
    the test's own, with a profile home under its `.hermes`; the other has non-ASCII letters in its home."""
    default, _ = home_layout(tmp_path)
    kind, spell = CONTROL_HOMES[case]
    if kind == "ordinary":
        folder, alias = default, ALIAS_A
    else:
        folder, alias = home_with(tmp_path / "ключ-日本語-home" / ".hermes", ALIAS_B), ALIAS_B
    return folder, spell(folder), alias


def outside(tmp_path, folder):
    """Everything under `tmp_path` but the folder and the log of the fake `ssh`."""
    inside = folder.relative_to(tmp_path).as_posix()
    return {
        name: seen
        for name, seen in tree(tmp_path).items()
        if name != "ssh.log" and name != inside and not name.startswith(f"{inside}/")
    }


def test_a_journeys_lock_held_in_a_home_that_ends_in_a_blank_gives_the_refusal_and_touches_nothing(tmp_path):
    value, _ = configured_beside_sibling(tmp_path, after=" ")
    bindir, log = aliased_ssh(tmp_path)
    with hold(Path(value) / "journeys" / "run.lock"):
        before = tree(tmp_path)
        run = job_in_home(tmp_path, value, bindir)
    assert_refused_untouched(run, before, tmp_path, log)


def test_a_job_lock_held_in_a_home_that_ends_in_a_blank_gives_the_refusal_and_touches_nothing(tmp_path):
    value, _ = configured_beside_sibling(tmp_path, after=" ")
    (Path(value) / "cron").mkdir()
    bindir, log = aliased_ssh(tmp_path)
    with hold(Path(value) / "cron" / "server_cleanup.lock"):
        before = tree(tmp_path)
        run = job_in_home(tmp_path, value, bindir)
    assert_refused_untouched(run, before, tmp_path, log)


@pytest.mark.parametrize("case", BLANKED_HOMES)
def test_a_configured_home_that_str_strip_changes_is_refused_with_nothing_done(tmp_path, case):
    value, _ = configured_beside_sibling(tmp_path, *BLANKED_HOMES[case])
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, value, bindir, cwd=work)
    assert_refused_untouched(run, before, tmp_path, log)


@pytest.mark.parametrize("value", list(BLANK_ONLY_HOMES.values()), ids=list(BLANK_ONLY_HOMES))
def test_a_configured_home_of_blanks_only_is_refused_and_not_read_as_the_default_home(tmp_path, value):
    home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, value, bindir, cwd=work)
    assert_refused_untouched(run, before, tmp_path, log)


def test_a_configured_home_that_ends_in_a_blank_and_exists_nowhere_is_refused_and_no_folder_is_made(tmp_path):
    (tmp_path / "homes").mkdir()
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, f"{tmp_path / 'homes' / f'{MARKER}-gone'} ", bindir)
    assert_refused_untouched(run, before, tmp_path, log)
    assert not (tmp_path / "homes" / f"{MARKER}-gone").exists()


def test_the_refusal_comes_after_the_argument_check_and_shows_nothing_of_the_configured_home(tmp_path):
    value, _ = configured_beside_sibling(tmp_path, after=" ")
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    with_argument = job_in_home(tmp_path, value, bindir, ARGUMENT_WITH_SECRETS)
    assert (with_argument.code, with_argument.out, with_argument.err) == (2, "", USAGE)
    assert ssh_calls(log) == [] and tree(tmp_path) == before
    refused = job_in_home(tmp_path, value, bindir)
    assert_refused_untouched(refused, before, tmp_path, log)
    for shown in (with_argument.err, refused.out, refused.err):
        assert MARKER not in shown and str(tmp_path) not in shown and "/" not in shown


def test_a_refused_run_leaves_the_records_an_earlier_run_stored_in_the_trimmed_sibling_alone(tmp_path):
    value, sibling = configured_beside_sibling(tmp_path, after=" ")
    (sibling / "cron" / "server_cleanup.lock").write_bytes(b"")
    (sibling / "cron" / "server_cleanup_state.json").write_bytes(b'{"docker": 1796824800.0}')
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, value, bindir)
    assert_refused_untouched(run, before, tmp_path, log)
    assert (sibling / "cron" / "server_cleanup_state.json").read_bytes() == b'{"docker": 1796824800.0}'


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
def test_a_refused_run_reads_no_room_calls_no_cleanup_and_makes_no_ssh_call(world, capsys, monkeypatch, tmp_path, held):
    value, _ = configured_beside_sibling(tmp_path, after=" ")
    (Path(value) / "cron").mkdir()
    monkeypatch.setenv("HERMES_HOME", value)
    with contextlib.ExitStack() as locks:
        if HELD_IN_THE_CONFIGURED_HOME[held]:
            locks.enter_context(hold(Path(value) / HELD_IN_THE_CONFIGURED_HOME[held]))
        before = tree(tmp_path)
        run = go(capsys)
    assert (run.code, run.out, run.err) == (0, REFUSAL_AT_NOW, "")
    assert world.events == [] and world.ssh_calls == []
    assert tree(tmp_path) == before


@pytest.mark.parametrize("case", CONTROL_HOMES)
def test_a_home_that_agrees_with_the_launchers_runs_in_that_folder_as_before(tmp_path, case):
    folder, value, alias = control_home(tmp_path, case)
    bindir, log = aliased_ssh(tmp_path)
    elsewhere = outside(tmp_path, folder / "cron")
    run = job_in_home(tmp_path, value, bindir, account=folder.parent)
    assert (run.code, run.err) == (0, "")
    assert_a_full_run_on(log, alias)
    assert "Build-cache prune: completed." in run.out and HOME_LINE not in run.out
    assert (folder / "cron" / "server_cleanup.lock").is_file()
    assert set(json.loads((folder / "cron" / "server_cleanup_state.json").read_text(encoding="utf-8"))) == {"docker"}
    assert outside(tmp_path, folder / "cron") == elsewhere


@pytest.mark.parametrize("case", CONTROL_HOMES)
def test_a_journeys_lock_held_in_a_home_that_agrees_skips_only_the_prune(tmp_path, case):
    folder, value, alias = control_home(tmp_path, case)
    bindir, log = aliased_ssh(tmp_path)
    with hold(folder / "journeys" / "run.lock"):
        run = job_in_home(tmp_path, value, bindir, account=folder.parent)
    assert (run.code, run.err) == (0, "")
    calls = ssh_calls(log)
    assert [(count, name) for count, name, _ in calls] == [("2", alias)] * 2
    assert not any("prune_build_cache.sh" in command for _, _, command in calls)
    assert "Build-cache prune: not run. A journeys run holds the run lock.\n" in run.out


@pytest.mark.parametrize("case", CONTROL_HOMES)
def test_a_job_lock_held_in_a_home_that_agrees_ends_the_second_run_silently(tmp_path, case):
    folder, value, _ = control_home(tmp_path, case)
    (folder / "cron").mkdir()
    bindir, log = aliased_ssh(tmp_path)
    with hold(folder / "cron" / "server_cleanup.lock"):
        before = tree(tmp_path)
        run = job_in_home(tmp_path, value, bindir, account=folder.parent)
    assert (run.code, run.out, run.err) == (0, "", "")
    assert ssh_calls(log) == [] and tree(tmp_path) == before


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_with_no_configured_home_a_journeys_lock_held_in_the_default_home_gives_the_refusal_not_a_skipped_prune(
    tmp_path, value
):
    default, _ = home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    with hold(default / "journeys" / "run.lock"):
        before = tree(tmp_path)
        run = job_in_home(tmp_path, value, bindir, user_home=str(default.parent))
        assert not is_free(default / "journeys" / "run.lock")
    assert_refused_untouched(run, before, tmp_path, log)


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_with_no_configured_home_a_job_lock_held_in_the_default_home_gives_the_refusal_not_silence(tmp_path, value):
    default, _ = home_layout(tmp_path)
    (default / "cron").mkdir()
    bindir, log = aliased_ssh(tmp_path)
    with hold(default / "cron" / "server_cleanup.lock"):
        before = tree(tmp_path)
        run = job_in_home(tmp_path, value, bindir, user_home=str(default.parent))
        assert not is_free(default / "cron" / "server_cleanup.lock")
    assert_refused_untouched(run, before, tmp_path, log)


def stripped_characters():
    """Every character that str.strip takes off the ends of a value, found by asking str.strip."""
    return [chr(code) for code in range(sys.maxunicode + 1) if chr(code).strip() == ""]


def test_the_guard_refuses_every_value_that_str_strip_changes(monkeypatch, account):
    base = str(account / ".hermes")
    monkeypatch.setenv("HERMES_HOME", base)
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is True
    blanks = stripped_characters()
    assert {" ", "\t", "\n", "\u00a0", "\u3000"} <= set(blanks)
    accepted = []
    for blank in blanks:
        for value in (f"{base}{blank}", f"{blank}{base}", f"{blank}{base}{blank}", blank, blank * 3):
            monkeypatch.setenv("HERMES_HOME", value)
            if server_cleanup._same_home_as_launchers(get_hermes_home()):
                accepted.append(value)
    assert accepted == []


@pytest.mark.parametrize("case", CONTROL_HOMES)
def test_the_guard_accepts_every_spelling_of_the_hermes_folder_in_the_home_the_database_gives(monkeypatch, tmp_path, case):
    kind, spell = CONTROL_HOMES[case]
    folder = tmp_path / ("account" if kind == "ordinary" else "ключ-日本語-home") / ".hermes"
    database_says(monkeypatch, folder.parent)
    monkeypatch.setenv("HERMES_HOME", spell(folder))
    assert Path(spell(folder)) == folder
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is True


def test_the_guard_takes_the_home_of_the_account_from_the_database_and_not_from_the_home_variables(
    monkeypatch, tmp_path, account
):
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("HERMES_REAL_HOME", str(tmp_path / "user"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "user" / ".hermes"))
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is False
    monkeypatch.setenv("HERMES_HOME", str(account / ".hermes"))
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is True


@pytest.mark.parametrize("entry", ["{}/", "/"], ids=["a trailing slash", "the root folder"])
def test_the_guard_takes_the_hermes_folder_of_an_entry_home_as_pathlib_spells_it(monkeypatch, account, entry):
    entry = entry.format(account)
    database_says(monkeypatch, entry)
    folder = Path(entry) / ".hermes"
    assert str(folder) in (f"{account}/.hermes", "/.hermes")
    monkeypatch.setenv("HERMES_HOME", str(folder))
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is True
    monkeypatch.setenv("HERMES_HOME", str(account / ".hermes-x"))
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is False


def refusal_in_process(world, capsys, tmp_path):
    """The one fixed refusal from `main` in this process, with no read, no `ssh` call and nothing added or changed."""
    before = tree(tmp_path)
    run = go(capsys)
    assert (run.code, run.out, run.err) == (0, REFUSAL_AT_NOW, "")
    assert world.events == [] and world.ssh_calls == []
    assert tree(tmp_path) == before


LOOKUP_FAILURES = {
    "an account that has no entry": KeyError("getpwuid(): uid not found: 0"),
    "a lookup that fails": OSError(errno.EIO, "Input/output error"),
}


@pytest.mark.parametrize("failure", list(LOOKUP_FAILURES.values()), ids=list(LOOKUP_FAILURES))
def test_a_lookup_that_raises_gives_the_refusal_and_nothing_is_done(world, capsys, monkeypatch, tmp_path, failure):
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is True

    def lookup(uid):
        raise failure

    monkeypatch.setattr(pwd, "getpwuid", lookup)
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is False
    refusal_in_process(world, capsys, tmp_path)


@pytest.mark.parametrize("entry", ["", "relative-account", "../account"], ids=["empty", "a name", "a parent and a name"])
def test_an_entry_whose_home_is_empty_or_relative_gives_the_refusal_and_nothing_is_done(
    world, capsys, monkeypatch, tmp_path, entry
):
    database_says(monkeypatch, entry)
    refusal_in_process(world, capsys, tmp_path)


@pytest.mark.parametrize("entry", ["{}\x00", "\x00", "{}/inner\x00/x"], ids=["at the end", "only", "inside"])
def test_an_entry_whose_home_holds_a_nul_gives_the_refusal_and_nothing_is_done(
    world, capsys, monkeypatch, tmp_path, account, entry
):
    database_says(monkeypatch, entry.format(account))
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is False
    refusal_in_process(world, capsys, tmp_path)


def test_an_entry_home_with_a_parent_component_is_compared_as_it_is_spelled(monkeypatch, account):
    (account / "inner").mkdir(parents=True)
    entry = f"{account}/inner/.."
    assert os.path.samefile(entry, account)
    database_says(monkeypatch, entry)
    monkeypatch.setenv("HERMES_HOME", str(account / ".hermes"))
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is False
    monkeypatch.setenv("HERMES_HOME", f"{entry}/.hermes")
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is True


@pytest.mark.parametrize("entry", ["", "relative-account"], ids=["empty", "a name"])
def test_a_fresh_process_refuses_an_entry_whose_home_is_empty_or_relative_and_makes_nothing(tmp_path, pycache, entry):
    default, _ = home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, default, bindir, account=entry, pycache=pycache)
    assert_refused_untouched(run, before, tmp_path, log, pycache)


UNFOLDED_SPELLINGS = {  # name the `.hermes` of the account on disk, though pathlib keeps them apart from its path
    "a parent component": lambda folder: f"{folder.parent}/inner/../{folder.name}",
    "a leading double slash": lambda folder: f"/{folder}",
}


@pytest.mark.parametrize("case", UNFOLDED_SPELLINGS)
def test_a_spelling_that_pathlib_keeps_apart_is_refused_though_it_names_the_same_folder(
    world, capsys, monkeypatch, tmp_path, account, case
):
    (account / "inner").mkdir()
    value = UNFOLDED_SPELLINGS[case](account / ".hermes")
    assert Path(value) != account / ".hermes" and os.path.samefile(value, account / ".hermes")
    monkeypatch.setenv("HERMES_HOME", value)
    refusal_in_process(world, capsys, tmp_path)


def test_a_fresh_process_takes_the_account_home_from_the_database_and_not_from_the_home_variable(tmp_path, pycache):
    default, _ = home_layout(tmp_path)
    named_by_home = home_with(tmp_path / "user" / ".hermes", ALIAS_B, cron=True)  # HOME of the job is `user`
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    refused = job_in_home(tmp_path, named_by_home, bindir, pycache=pycache)
    assert_refused_untouched(refused, before, tmp_path, log, pycache)
    ran = job_in_home(tmp_path, default, bindir, account=default.parent, pycache=pycache)
    assert (ran.code, ran.err) == (0, "")
    assert_a_full_run_on(log, ALIAS_A)
    assert (default / "cron" / "server_cleanup.lock").is_file()
    assert list((named_by_home / "cron").iterdir()) == []


@pytest.mark.parametrize("case", RELATIVE_HOMES)
def test_the_guard_refuses_a_relative_value_whatever_its_spelling(monkeypatch, case):
    monkeypatch.setenv("HERMES_HOME", RELATIVE_HOMES[case])
    home = get_hermes_home()
    assert not home.is_absolute()
    assert server_cleanup._same_home_as_launchers(home) is False


@pytest.mark.parametrize("user", list(RELATIVE_USER_HOMES.values()), ids=list(RELATIVE_USER_HOMES))
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_the_guard_refuses_a_default_home_that_hangs_under_a_relative_home_variable(monkeypatch, tmp_path, value, user):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", user)
    if value is None:
        monkeypatch.delenv("HERMES_HOME", raising=False)
    else:
        monkeypatch.setenv("HERMES_HOME", value)
    home = get_hermes_home()
    assert home == Path(user) / ".hermes" and not home.is_absolute()
    assert server_cleanup._same_home_as_launchers(home) is False


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_the_guard_refuses_the_absolute_default_home_that_an_empty_home_variable_gives(monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", "")
    if value is None:
        monkeypatch.delenv("HERMES_HOME", raising=False)
    else:
        monkeypatch.setenv("HERMES_HOME", value)
    assert get_hermes_home() == Path("/.hermes") and get_hermes_home().is_absolute()
    assert server_cleanup._same_home_as_launchers(get_hermes_home()) is False


# --- round 5: the configured home must be an absolute path ---
# A relative HERMES_HOME names another folder for every process that reads it: the scheduler's working directory, the
# wrapper after its `cd`, the journeys service. The job refuses it, and a default home that hangs under a relative
# HOME, with the one fixed line and before any lock, read, folder, file or `ssh` call. The runs use the launch paths
# above: in-process with the fakes, the script file as a fresh process, and the documented wrapper run by `bash`.

RELATIVE_KINDS = [*RELATIVE_HOMES, "an unset HERMES_HOME and a relative HOME", "an empty HERMES_HOME and a relative HOME"]
WORKING_FOLDER = {  # below tmp_path: where a value that cannot name a real folder from tmp_path itself is read from
    "a parent and a name": "scheduler",
    "a dot": "relative-home",
    "two dots": "relative-home/below",
}
SCHEDULER_VALUE = "relative-homes/work"  # HERMES_HOME as the scheduler holds it: a folder under its working directory


def relative_home(monkeypatch, tmp_path, kind):
    """The real home folder that the configuration `kind` names from the working directory, which the test enters.
    The folder has the runner alias, its run lock file and a cron folder, as a home that works has."""
    if kind in RELATIVE_HOMES:
        work = tmp_path / WORKING_FOLDER.get(kind, "")
        folder = Path(os.path.normpath(work / RELATIVE_HOMES[kind]))
        monkeypatch.setenv("HERMES_HOME", RELATIVE_HOMES[kind])
    else:
        work = tmp_path
        folder = tmp_path / RELATIVE_USER_HOMES["a name"] / ".hermes"
        monkeypatch.setenv("HOME", RELATIVE_USER_HOMES["a name"])
        if kind.startswith("an unset"):
            monkeypatch.delenv("HERMES_HOME", raising=False)
        else:
            monkeypatch.setenv("HERMES_HOME", "")
    home_with(folder, ALIAS_LITERAL, cron=True)
    work.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(work)
    return folder


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
@pytest.mark.parametrize("kind", RELATIVE_KINDS)
def test_a_home_that_is_not_absolute_is_refused_before_any_lock_read_or_call(
    world, capsys, monkeypatch, tmp_path, kind, held
):
    folder = relative_home(monkeypatch, tmp_path, kind)
    with contextlib.ExitStack() as locks:
        if HELD_IN_THE_CONFIGURED_HOME[held]:
            locks.enter_context(hold(folder / HELD_IN_THE_CONFIGURED_HOME[held]))
        before = tree(tmp_path)
        run = go(capsys)
    assert (run.code, run.out, run.err) == (0, REFUSAL_AT_NOW, "")
    assert world.events == [] and world.ssh_calls == []
    assert tree(tmp_path) == before


@pytest.mark.parametrize("kind", RELATIVE_KINDS)
def test_a_refused_home_that_is_not_absolute_leaves_the_records_an_earlier_run_stored_in_it_alone(
    world, capsys, monkeypatch, tmp_path, kind
):
    folder = relative_home(monkeypatch, tmp_path, kind)
    (folder / "cron" / "server_cleanup.lock").write_bytes(b"")
    (folder / "cron" / "server_cleanup_state.json").write_bytes(b'{"docker": 1796824800.0}')
    before = tree(tmp_path)
    run = go(capsys)
    assert (run.code, run.out, run.err) == (0, REFUSAL_AT_NOW, "")
    assert world.events == [] and world.ssh_calls == []
    assert tree(tmp_path) == before
    assert (folder / "cron" / "server_cleanup.lock").read_bytes() == b""
    assert (folder / "cron" / "server_cleanup_state.json").read_bytes() == b'{"docker": 1796824800.0}'


# The cases below start the job from a private working folder (`private_work`), so that `..` and `../x` stay inside
# `tmp_path`. They compare `tmp_path` before and after the run and give the job an empty private bytecode folder
# (`pycache`) that must stay empty; they assume nothing about what exists at a fixed relative target, which a run of
# earlier code or a neighbouring checkout may have left, and they never look at the shared checkout.


@pytest.mark.parametrize("case", RELATIVE_HOMES)
def test_a_fresh_process_refuses_a_relative_home_and_makes_nothing_below_tmp_path_or_in_the_bytecode_folder(
    tmp_path, pycache, case
):
    home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, RELATIVE_HOMES[case], bindir, cwd=work, pycache=pycache)
    assert_refused_untouched(run, before, tmp_path, log, pycache)


@pytest.mark.parametrize("user", list(RELATIVE_USER_HOMES.values()), ids=list(RELATIVE_USER_HOMES))
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_a_fresh_process_refuses_a_default_home_that_hangs_under_a_relative_home_variable(
    tmp_path, pycache, value, user
):
    home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, value, bindir, user_home=user, cwd=work, pycache=pycache)
    assert_refused_untouched(run, before, tmp_path, log, pycache)


def test_a_relative_home_is_refused_after_the_argument_check_and_shows_nothing_of_the_configured_value(
    tmp_path, pycache
):
    value = f"{MARKER}-homes/work"
    home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    before = tree(tmp_path)
    with_argument = job_in_home(tmp_path, value, bindir, ARGUMENT_WITH_SECRETS, cwd=work, pycache=pycache)
    assert (with_argument.code, with_argument.out, with_argument.err) == (2, "", USAGE)
    assert ssh_calls(log) == [] and tree(tmp_path) == before
    refused = job_in_home(tmp_path, value, bindir, cwd=work, pycache=pycache)
    assert_refused_untouched(refused, before, tmp_path, log, pycache)
    for shown in (with_argument.err, refused.out, refused.err):
        assert MARKER not in shown and str(tmp_path) not in shown and str(REPO) not in shown and "/" not in shown


NEIGHBOUR_CASES = {  # (HERMES_HOME, HOME): where it leads from the private working folder
    "the parent folder": ("..", None),
    "a sibling folder": ("../relative-home", None),
    "the working folder itself": (".", None),
    "a default home under a sibling folder, HERMES_HOME unset": (None, "../relative-user"),
    "a default home under a sibling folder, HERMES_HOME empty": ("", "../relative-user"),
}


@pytest.mark.parametrize("case", NEIGHBOUR_CASES)
def test_a_refused_relative_home_leaves_the_neighbours_of_the_working_folder_and_a_prior_job_lock_unchanged(
    tmp_path, pycache, case
):
    value, user = NEIGHBOUR_CASES[case]
    home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    seed_the_neighbours(work)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, value, bindir, user_home=user, cwd=work, pycache=pycache)
    assert_refused_untouched(run, before, tmp_path, log, pycache)


def wrapper_in_a_real_home(tmp_path):
    """(the scheduler's working folder, the real home that SCHEDULER_VALUE names from it, the wrapper). The wrapper is
    `scripts/server-cleanup.sh` of that home, with the two lines the module docstring documents; its `cd` leads to a
    private checkout (`private_checkout`), not to the real one."""
    scheduler = tmp_path / "scheduler"
    home = home_with(scheduler / SCHEDULER_VALUE, ALIAS_LITERAL, cron=True)
    (home / "scripts").mkdir()
    wrapper = home / "scripts" / "server-cleanup.sh"
    wrapper.write_text(
        f"cd {shlex.quote(str(private_checkout(tmp_path)))}\n"
        f"exec {shlex.quote(sys.executable)} {' '.join(WRAPPER_FLAGS)} {SCRIPT_ARGUMENT}\n",
        encoding="utf-8",
    )
    return scheduler, home, wrapper


def run_the_wrapper_as_the_scheduler_does(tmp_path, hermes_home, bindir, pycache=None):
    """The scheduler's steps for a `.sh` job, taken from the test's own working directory: the wrapper is
    `<HERMES_HOME as written>/scripts/server-cleanup.sh`, resolved against it; `bash <that file>` runs in the
    wrapper's own folder, with HERMES_HOME as written, a fake `ssh` first on PATH and real flocks. `pycache` is the
    private bytecode folder (PYTHONPYCACHEPREFIX) of a test that checks for bytecode."""
    wrapper = (Path(hermes_home) / "scripts" / "server-cleanup.sh").resolve()
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    done = subprocess.run(
        [bash, str(wrapper)],
        env={
            "PATH": os.pathsep.join([str(bindir), "/usr/bin", "/bin"]),
            "HOME": str(tmp_path / "user"),
            "HERMES_HOME": str(hermes_home),
            "PYTHONPATH": str(REPO),
            "PYTHONUTF8": "1",
            **({"PYTHONPYCACHEPREFIX": str(pycache)} if pycache is not None else {}),
        },
        cwd=wrapper.parent,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    return Run(done.returncode, done.stdout, done.stderr)


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
def test_the_documented_wrapper_run_as_the_scheduler_runs_it_refuses_a_relative_home_and_changes_nothing(
    tmp_path, pycache, monkeypatch, held
):
    scheduler, home, wrapper = wrapper_in_a_real_home(tmp_path)
    (home / "cron" / "server_cleanup.lock").write_bytes(b"")
    (home / "cron" / "server_cleanup_state.json").write_bytes(b'{"docker": 1796824800.0}')
    bindir, log = aliased_ssh(tmp_path)
    monkeypatch.chdir(scheduler)
    with contextlib.ExitStack() as locks:
        if HELD_IN_THE_CONFIGURED_HOME[held]:
            locks.enter_context(hold(home / HELD_IN_THE_CONFIGURED_HOME[held]))
        before = tree(tmp_path)
        run = run_the_wrapper_as_the_scheduler_does(tmp_path, SCHEDULER_VALUE, bindir, pycache)
    assert_refused_untouched(run, before, tmp_path, log, pycache)


# --- round 6: HERMES_HOME must be set to an absolute path; a default home is no proof of the journeys home ---
# With HERMES_HOME unset or empty the default home hangs under HOME. The scheduler may give its child another HOME than
# its own (TERMINAL_HOME_MODE=real with HERMES_REAL_HOME) while the journeys launchers keep theirs. The job prints the one
# fixed line for it, as it does for a relative or a blanked value, also when HOME is the home of the account. The runs:
# the guard in process, the script file as a fresh process (the launch path of the tests above) and the real scheduler
# function with the documented wrapper and a HOME that the scheduler rewrites. Then the run in the `.hermes` of the
# account, with the same rewritten HOME, and the homes that are refused.

THE_ACCOUNT_HOME = "the home of the account"  # HOME is the home in the user database entry: `tmp_path/account`
GUARD_USER_HOMES = {  # HOME values whose default home is an absolute path
    "an absolute folder": lambda tmp_path: str(tmp_path / "user"),
    "an absolute folder with non-ASCII letters": lambda tmp_path: str(tmp_path / "ключ-日本語-user"),
    "the root folder": lambda tmp_path: "/",
    THE_ACCOUNT_HOME: lambda tmp_path: str(tmp_path / "account"),
}
FRESH_USER_HOMES = {  # HOME as the job process gets it; a relative one is read from the private working folder
    "an absolute folder": lambda tmp_path: str(tmp_path / "user"),
    "an absolute folder with non-ASCII letters": lambda tmp_path: str(tmp_path / "ключ-日本語-user"),
    "a name": lambda tmp_path: "relative-user",
    THE_ACCOUNT_HOME: lambda tmp_path: str(tmp_path / "account"),
}
SCHEDULER_USER_HOMES = ["an absolute HOME", "a relative HOME", THE_ACCOUNT_HOME]  # HOME of the scheduler and launcher


@pytest.mark.parametrize("user", GUARD_USER_HOMES)
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_the_guard_refuses_an_unset_or_empty_home_variable_whatever_the_default_home_is(
    monkeypatch, tmp_path, value, user
):
    monkeypatch.setenv("HOME", GUARD_USER_HOMES[user](tmp_path))
    if value is None:
        monkeypatch.delenv("HERMES_HOME", raising=False)
    else:
        monkeypatch.setenv("HERMES_HOME", value)
    default = get_hermes_home()
    assert default.is_absolute() and default == Path.home() / ".hermes"
    assert server_cleanup._same_home_as_launchers(default) is False
    assert server_cleanup._same_home_as_launchers(tmp_path / "any other folder") is False


@pytest.mark.parametrize("user", FRESH_USER_HOMES)
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_a_fresh_process_refuses_an_unset_or_empty_home_variable_and_keeps_the_records_of_an_earlier_run(
    tmp_path, pycache, value, user
):
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    home = FRESH_USER_HOMES[user](tmp_path)
    relative = not Path(home).is_absolute()
    default = home_with(Path(work, home, ".hermes"), ALIAS_A, cron=True)  # an absolute HOME leaves `work` out
    (default / "cron" / "server_cleanup.lock").write_bytes(b"")
    (default / "cron" / "server_cleanup_state.json").write_bytes(b'{"docker": 1796824800.0}')
    before = tree(tmp_path)
    run = job_in_home(
        tmp_path,
        value,
        bindir,
        user_home=home,
        cwd=work if relative else None,
        pycache=pycache,
        account=tmp_path / "account" if user == THE_ACCOUNT_HOME else None,  # the entry and HOME name the same home
    )
    assert_refused_untouched(run, before, tmp_path, log, pycache)


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_a_fresh_process_refuses_an_unset_or_empty_home_variable_before_any_home_exists(tmp_path, value):
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, value, bindir)
    assert_refused_untouched(run, before, tmp_path, log)


@pytest.mark.parametrize("user", list(RELATIVE_USER_HOMES.values()), ids=list(RELATIVE_USER_HOMES))
def test_an_explicit_absolute_home_runs_normally_whatever_the_relative_home_variable_says(tmp_path, user):
    default, profile = home_layout(tmp_path)
    bindir, log = aliased_ssh(tmp_path)
    work = private_work(tmp_path)
    elsewhere = outside(tmp_path, default / "cron")
    run = job_in_home(tmp_path, default, bindir, user_home=user, cwd=work, account=default.parent)
    assert (run.code, run.err) == (0, "")
    assert_a_full_run_on(log, ALIAS_A)
    assert "Build-cache prune: completed." in run.out and HOME_LINE not in run.out
    assert (default / "cron" / "server_cleanup.lock").is_file()
    assert set(json.loads((default / "cron" / "server_cleanup_state.json").read_text(encoding="utf-8"))) == {"docker"}
    assert outside(tmp_path, default / "cron") == elsewhere


def original_home(tmp_path, kind):
    """(HOME as the scheduler and the journeys launcher both have it, the default home that hangs under it). A relative
    HOME is a name read from the working folder of the scheduler, `tmp_path/scheduler`."""
    if kind == "a relative HOME":
        return "relative-user", tmp_path / "scheduler" / "relative-user" / ".hermes"
    if kind == THE_ACCOUNT_HOME:
        return str(tmp_path / "account"), tmp_path / "account" / ".hermes"
    return str(tmp_path / "user"), tmp_path / "user" / ".hermes"


def released_python(tmp_path, account=None, free=None):
    """The `python` of the released checkout, whose own environment has the project installed. The scheduler takes the
    checkout out of the PYTHONPATH of its child, so this script, made at run time in `tmp_path`, puts it back and starts
    the real interpreter. `account` None leaves the user database as it is; a home gives the job the entry that holds it
    (the start-up module of `account_site`), as a run in that home is expected. `free`, a number of bytes, is the free
    disk space that every disk reading of the job gets (it needs `account`, whose start-up module applies it)."""
    program = tmp_path / "released" / "python"
    program.parent.mkdir()
    path, entry = str(REPO), ""
    if account is not None:
        path, entry = f"{account_site(tmp_path)}{os.pathsep}{REPO}", f" {ACCOUNT_VARIABLE}={shlex.quote(str(account))}"
    if free is not None:
        assert account is not None, "the start-up module that applies the free space is the account's"
        entry += f" {FREE_VARIABLE}={int(free)}"
    launch = f'exec env PYTHONPATH={shlex.quote(path)}{entry} {shlex.quote(sys.executable)} "$@"'
    program.write_text(f"#!/bin/sh\n{launch}\n", encoding="utf-8")
    program.chmod(0o755)
    return program


def scheduler_that_rewrites_home(
    monkeypatch, tmp_path, kind, hermes_home, *, mode="real", wrapper_in=None, pycache=None, account=None, free=None
):
    """The test process plays the scheduler. Its HOME is the one that the journeys launcher keeps (`original_home`). In
    `mode` "real" another HERMES_REAL_HOME, `tmp_path/other`, gives its child that folder as HOME; in `mode` "profile"
    the child gets `<hermes_home>/home` (made here). `hermes_home` None leaves HERMES_HOME out of its environment and ""
    empties it. Each home has a runner alias of its own, its run lock and a cron folder; the wrapper
    `scripts/server-cleanup.sh` has the two documented lines and sits in the original home, or in `wrapper_in`, the home
    that the scheduler is given (the folder may not exist yet). `pycache`, a private empty folder, becomes
    PYTHONPYCACHEPREFIX of the scheduler and so of its child. `account` is the home in the user database entry of a job
    that is expected to run (see `released_python`); None leaves the database as it is, and the premise is that the real
    account's `.hermes` is not `hermes_home`. `free` is the free disk space of the job (see `released_python`).
    Returns (original home, `.hermes` in the home of the child, folder of the fake `ssh`, its log) after the premise is
    pinned: the environment that `build_subprocess_env()` makes for the child has the HOME of its mode, the HERMES_HOME
    of the scheduler and the bytecode folder."""
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    if account is None and hermes_home:
        assert real_account_folder() != Path(hermes_home)
    scheduler = tmp_path / "scheduler"
    scheduler.mkdir(exist_ok=True)
    user, original = original_home(tmp_path, kind)
    home_with(original, ALIAS_A, cron=True)
    child_home = tmp_path / "other" if mode == "real" else Path(hermes_home) / "home"
    other = home_with(child_home / ".hermes", ALIAS_B, cron=True)
    bindir, log = aliased_ssh(tmp_path)
    wrapper = (original if wrapper_in is None else wrapper_in) / "scripts" / "server-cleanup.sh"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(
        f"cd {shlex.quote(str(REPO))}\n"
        f"exec {shlex.quote(str(released_python(tmp_path, account, free)))} {' '.join(WRAPPER_FLAGS)} {SCRIPT_ARGUMENT}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(scheduler)
    monkeypatch.setenv("HOME", user)
    monkeypatch.setenv("TERMINAL_HOME_MODE", mode)
    monkeypatch.setenv("HERMES_REAL_HOME", str(tmp_path / "other"))
    monkeypatch.setenv("PATH", os.pathsep.join([str(bindir), "/usr/bin", "/bin"]))
    monkeypatch.setenv("HERMES_CRON_SCRIPT_TIMEOUT", "120")  # the scheduler then loads no config file from a home
    if hermes_home is None:
        monkeypatch.delenv("HERMES_HOME", raising=False)
    else:
        monkeypatch.setenv("HERMES_HOME", hermes_home)
    if pycache is not None:
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(pycache))
    from tools.environments.local import build_subprocess_env

    child = build_subprocess_env()
    assert child["HOME"] == str(child_home), "the scheduler no longer rewrites the HOME of its child"
    assert child["HOME"] != os.environ["HOME"]
    assert child.get("HERMES_HOME", "") == (hermes_home or "")
    assert child.get("PYTHONPYCACHEPREFIX") == (None if pycache is None else str(pycache)), "the child loses the folder"
    return original, other, bindir, log


def run_in_the_real_scheduler():
    """The scheduler's own function for a job script: it finds `server-cleanup.sh` in `scripts` of its home, makes the
    environment of the child and runs `bash` on the file, as `hermes cron tick` does. (success, output)."""
    from cron.scheduler import _run_job_script

    return _run_job_script("server-cleanup.sh")


@pytest.mark.parametrize("kind", SCHEDULER_USER_HOMES)
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_the_scheduler_gives_its_child_another_default_home_than_the_one_the_launcher_keeps(
    monkeypatch, tmp_path, value, kind
):
    original, other, _, _ = scheduler_that_rewrites_home(monkeypatch, tmp_path, kind, value)
    from tools.environments.local import build_subprocess_env

    assert Path(build_subprocess_env()["HOME"]) / ".hermes" == other
    assert other != original


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
@pytest.mark.parametrize("kind", SCHEDULER_USER_HOMES)
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_the_scheduler_run_wrapper_refuses_an_unset_or_empty_home_variable_when_the_child_home_is_rewritten(
    monkeypatch, tmp_path, pycache, value, kind, held
):
    original, other, bindir, log = scheduler_that_rewrites_home(
        monkeypatch,
        tmp_path,
        kind,
        value,
        pycache=pycache,
        account=tmp_path / "account" if kind == THE_ACCOUNT_HOME else None,  # the entry and HOME name the same home
    )
    lock = HELD_IN_THE_CONFIGURED_HOME[held]
    with contextlib.ExitStack() as locks:
        if lock:
            locks.enter_context(hold(original / lock))
        before = tree(tmp_path)
        success, output = run_in_the_real_scheduler()
        assert lock is None or not is_free(original / lock)
    assert success is True and HOME_REFUSAL.fullmatch(output + "\n") is not None, output
    assert ssh_calls(log) == []
    assert tree(tmp_path) == before
    assert list((other / "cron").iterdir()) == []
    assert written_under(pycache) == []


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
@pytest.mark.parametrize("kind", SCHEDULER_USER_HOMES)
@pytest.mark.parametrize("mode", ["real", "profile"])
def test_the_scheduler_run_wrapper_works_in_the_hermes_folder_of_the_account_when_the_child_home_is_rewritten(
    monkeypatch, tmp_path, pycache, account, mode, kind, held
):
    home = account / ".hermes"
    original, other, bindir, log = scheduler_that_rewrites_home(
        monkeypatch, tmp_path, kind, str(home), mode=mode, wrapper_in=home, pycache=pycache, account=account
    )
    home_with(home, ALIAS_LITERAL, cron=True)
    wrapper = home / "scripts" / "server-cleanup.sh"
    written = wrapper.read_bytes()
    lock = HELD_IN_THE_CONFIGURED_HOME[held]
    in_the_other_home, elsewhere = tree(other), outside(tmp_path, home)
    with contextlib.ExitStack() as locks:
        if lock:
            locks.enter_context(hold(home / lock))
        before = tree(tmp_path)
        success, output = run_in_the_real_scheduler()
    assert success is True and HOME_LINE not in output
    assert tree(other) == in_the_other_home and written_under(pycache) == [] and wrapper.read_bytes() == written
    assert outside(tmp_path, home) == elsewhere
    if held == "job lock":
        assert output == "" and ssh_calls(log) == [] and tree(tmp_path) == before
    elif held == "journeys lock":
        calls = ssh_calls(log)
        assert [(count, name) for count, name, _ in calls] == [("2", ALIAS_LITERAL)] * 2
        assert not any("prune_build_cache.sh" in command for _, _, command in calls)
        assert "Build-cache prune: not run. A journeys run holds the run lock." in output
    else:
        assert_a_full_run_on(log, ALIAS_LITERAL)
        assert "Build-cache prune: completed." in output
        assert (home / "cron" / "server_cleanup.lock").is_file()
        state = json.loads((home / "cron" / "server_cleanup_state.json").read_text(encoding="utf-8"))
        assert set(state) == {"docker"}


# --- G8 reads its two release paths in the home of the account ---
# The release's own run expands release.venv_dir and release.snapshot_dir against the home of the account: `~` through HOME,
# `${HOME}` and `${env:HOME}` through the environment. The scheduler gives the job's child another HOME (mode "real": the
# HERMES_REAL_HOME `tmp_path/other`; mode "profile": `<HERMES_HOME>/home`). Every case has the release folders in the home of
# the account and look-alikes of the same names in the HOME of the child, one byte off, and the free disk space is set so
# that the margin of the account's folders is exactly 0 bytes: a read of a look-alike, or of nothing, prints another line.

ENVIRONMENT_NAME = "platform-environment"
SNAPSHOTS_NAME = "release-snaps"
ENVIRONMENT_BYTES = 1000
SNAPSHOT_BYTES = (300, 200)  # the older snapshot and the newest
HOME_REFERENCES = {"a tilde": "~", "a ${HOME} reference": "${HOME}", "an ${env:HOME} reference": "${env:HOME}"}
MARGIN_LINES = {  # the margin of G8 in bytes (None: not read at all) -> the rest of its report line
    0: "before 0.0 GB spare, after 0.0 GB spare (met).\n",
    -1: "before less than 0.1 GB short, after less than 0.1 GB short (not met).\n",
    None: "before could not be measured, after could not be measured.\n",
}


def put_release_folders(base, *, environment=None, snapshots=None):
    """In `base`: a platform environment whose regular files hold `environment` bytes (the `pyvenv.cfg` that marks it and
    one more file), and state snapshots of the sizes `snapshots` (older, newest). The names sort the other way round than
    the modification times, so only the time tells which snapshot is the newest."""
    if environment is not None:
        marker = "home = /usr/bin\n"
        (base / ENVIRONMENT_NAME).mkdir(parents=True)
        (base / ENVIRONMENT_NAME / "pyvenv.cfg").write_text(marker, encoding="utf-8")
        (base / ENVIRONMENT_NAME / "blob").write_bytes(b"x" * (environment - len(marker)))
    if snapshots is not None:
        state = base / SNAPSHOTS_NAME / "state"
        state.mkdir(parents=True)
        for name, size, seconds in zip(("b-older", "a-newest"), snapshots, (1_700_000_000, 1_700_000_100)):
            (state / name).write_bytes(b"s" * size)
            os.utime(state / name, (seconds, seconds))


def release_config(home, venv_dir, snapshot_dir=None):
    """The release settings that G8 can use, in the `config.yaml` of `home`, and the `uv` that G5 needs in its `bin`."""
    text = (
        "release:\n  units:\n    sandbox-tunnel: hermes-sandbox-tunnel\n  health_url: http://127.0.0.1:8080/health\n"
        f"  venv_dir: '{venv_dir}'\n"
    )
    if snapshot_dir is not None:
        text += f"  snapshot_dir: '{snapshot_dir}'\n"
    (home / "config.yaml").write_text(text, encoding="utf-8")
    (home / "bin").mkdir()
    (home / "bin" / "uv").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (home / "bin" / "uv").chmod(0o755)


def g8_in_the_scheduler(
    monkeypatch, tmp_path, pycache, account, mode, *, free, margin, venv_dir, snapshot_dir=None, in_account, in_child
):
    """The job in the real scheduler, in the `.hermes` of the account, whose release settings are `venv_dir` and
    `snapshot_dir`. The home of the account and the home of the child hold the release folders `in_account` and
    `in_child` (the keywords of `put_release_folders`); `free` is the free disk space of the job. The report has the
    G8 line of `margin` (a key of MARGIN_LINES), and then the checks that every case shares hold: a full run on the
    alias of the account, nothing written, every folder of both homes as it was."""
    home = account / ".hermes"
    _, other, _, log = scheduler_that_rewrites_home(
        monkeypatch,
        tmp_path,
        THE_ACCOUNT_HOME,
        str(home),
        mode=mode,
        wrapper_in=home,
        pycache=pycache,
        account=account,
        free=free,
    )
    child_home = other.parent
    home_with(home, ALIAS_LITERAL, cron=True)
    release_config(home, venv_dir, snapshot_dir)
    put_release_folders(account, **in_account)
    put_release_folders(child_home, **in_child)
    wrapper = home / "scripts" / "server-cleanup.sh"
    written = wrapper.read_bytes()
    in_the_child_home, elsewhere = tree(child_home), outside(tmp_path, home)
    success, output = run_in_the_real_scheduler()
    assert success is True and HOME_LINE not in output
    assert G8 + MARGIN_LINES[margin] in output
    assert_a_full_run_on(log, ALIAS_LITERAL)
    assert "Build-cache prune: completed." in output
    assert tree(child_home) == in_the_child_home and written_under(pycache) == [] and wrapper.read_bytes() == written
    assert outside(tmp_path, home) == elsewhere


@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("reference", HOME_REFERENCES)
def test_g8_measures_the_environment_that_a_home_reference_names_in_the_home_of_the_account(
    monkeypatch, tmp_path, pycache, account, mode, reference
):
    g8_in_the_scheduler(
        monkeypatch,
        tmp_path,
        pycache,
        account,
        mode,
        free=free_for(0, (0,), ENVIRONMENT_BYTES),
        margin=0,
        venv_dir=f"{HOME_REFERENCES[reference]}/{ENVIRONMENT_NAME}",
        in_account={"environment": ENVIRONMENT_BYTES},
        in_child={"environment": ENVIRONMENT_BYTES + 1},
    )


@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("reference", ["a tilde", "a ${HOME} reference"])
def test_g8_counts_the_snapshots_in_the_folder_that_a_home_reference_names_in_the_home_of_the_account(
    monkeypatch, tmp_path, pycache, account, mode, reference
):
    older, newest = SNAPSHOT_BYTES
    g8_in_the_scheduler(
        monkeypatch,
        tmp_path,
        pycache,
        account,
        mode,
        free=free_for(0, SNAPSHOT_BYTES, ENVIRONMENT_BYTES),
        margin=0,
        venv_dir=str(account / ENVIRONMENT_NAME),
        snapshot_dir=f"{HOME_REFERENCES[reference]}/{SNAPSHOTS_NAME}",
        in_account={"environment": ENVIRONMENT_BYTES, "snapshots": SNAPSHOT_BYTES},
        in_child={"snapshots": (older, newest + 1)},
    )


@pytest.mark.parametrize("mode", ["real", "profile"])
def test_g8_reads_both_paths_in_the_home_of_the_account_when_both_are_home_references(
    monkeypatch, tmp_path, pycache, account, mode
):
    older, newest = SNAPSHOT_BYTES
    g8_in_the_scheduler(
        monkeypatch,
        tmp_path,
        pycache,
        account,
        mode,
        free=free_for(0, SNAPSHOT_BYTES, ENVIRONMENT_BYTES),
        margin=0,
        venv_dir=f"{HOME_REFERENCES['an ${env:HOME} reference']}/{ENVIRONMENT_NAME}",
        snapshot_dir=f"{HOME_REFERENCES['a tilde']}/{SNAPSHOTS_NAME}",
        in_account={"environment": ENVIRONMENT_BYTES, "snapshots": SNAPSHOT_BYTES},
        in_child={"environment": ENVIRONMENT_BYTES + 1, "snapshots": (older, newest + 1)},
    )


@pytest.mark.parametrize("mode", ["real", "profile"])
def test_g8_reads_both_paths_in_a_home_of_the_account_that_has_multibyte_letters(
    monkeypatch, tmp_path, pycache, mode
):
    older, newest = SNAPSHOT_BYTES
    g8_in_the_scheduler(
        monkeypatch,
        tmp_path,
        pycache,
        tmp_path / "ключ-日本語-home",
        mode,
        free=free_for(0, SNAPSHOT_BYTES, ENVIRONMENT_BYTES),
        margin=0,
        venv_dir=f"{HOME_REFERENCES['a ${HOME} reference']}/{ENVIRONMENT_NAME}",
        snapshot_dir=f"{HOME_REFERENCES['an ${env:HOME} reference']}/{SNAPSHOTS_NAME}",
        in_account={"environment": ENVIRONMENT_BYTES, "snapshots": SNAPSHOT_BYTES},
        in_child={"environment": ENVIRONMENT_BYTES + 1, "snapshots": (older, newest + 1)},
    )


@pytest.mark.parametrize("mode", ["real", "profile"])
def test_g8_counts_the_snapshots_of_the_account_though_the_child_home_has_none(
    monkeypatch, tmp_path, pycache, account, mode
):
    g8_in_the_scheduler(
        monkeypatch,
        tmp_path,
        pycache,
        account,
        mode,
        free=free_for(0, SNAPSHOT_BYTES, ENVIRONMENT_BYTES),
        margin=0,
        venv_dir=str(account / ENVIRONMENT_NAME),
        snapshot_dir=f"{HOME_REFERENCES['a tilde']}/{SNAPSHOTS_NAME}",
        in_account={"environment": ENVIRONMENT_BYTES, "snapshots": SNAPSHOT_BYTES},
        in_child={},
    )


@pytest.mark.parametrize("mode", ["real", "profile"])
def test_g8_reports_the_environment_of_the_account_one_byte_short_though_the_look_alike_would_fit(
    monkeypatch, tmp_path, pycache, account, mode
):
    g8_in_the_scheduler(
        monkeypatch,
        tmp_path,
        pycache,
        account,
        mode,
        free=free_for(-1, (0,), ENVIRONMENT_BYTES),
        margin=-1,
        venv_dir=f"{HOME_REFERENCES['a tilde']}/{ENVIRONMENT_NAME}",
        in_account={"environment": ENVIRONMENT_BYTES},
        in_child={"environment": ENVIRONMENT_BYTES - 1},
    )


@pytest.mark.parametrize("mode", ["real", "profile"])
def test_g8_does_not_fall_back_to_the_environment_of_the_child_home_when_the_account_has_none(
    monkeypatch, tmp_path, pycache, account, mode
):
    g8_in_the_scheduler(
        monkeypatch,
        tmp_path,
        pycache,
        account,
        mode,
        free=free_for(0, (0,), ENVIRONMENT_BYTES),
        margin=None,
        venv_dir=f"{HOME_REFERENCES['a tilde']}/{ENVIRONMENT_NAME}",
        in_account={},
        in_child={"environment": ENVIRONMENT_BYTES},
    )


# --- the HOME of the process while the reader of G8 is built ---
# `main` has proved that the home of the run is `.hermes` in the home that the user database gives, so the home of the account
# is its parent and nothing looks the account up again. HOME names that home only while the release's reader is built (in
# both builds of a run: before the cleanup and, when that gave nothing, again after it). Every other step, the lock handling,
# the runner route, the margin reads, the ssh calls and the worktree cleanup, sees the HOME the process was started with, which
# may be another folder, none, an empty value, or the home of the account itself. Afterwards HOME is exactly as it was found.

NOT_SET = object()
HOMES_AS_FOUND = {  # HOME of the process -> (tmp_path, home of the account) -> its value, NOT_SET for none
    "another folder": lambda tmp_path, account: str(tmp_path / "child-home"),
    "unset": lambda tmp_path, account: NOT_SET,
    "empty": lambda tmp_path, account: "",
    "the home of the account": lambda tmp_path, account: str(account),
}
ACCOUNT_FOLDERS = {"an ordinary account": "account", "an account with multibyte letters": "ключ-日本語-home"}
READER_STEPS = ("settings", "adapters")  # the two reads of the release that build the reader; the others are not the reader's
STEPS_OF_A_RUN = {  # how the release's reads go -> every step of a run that sees HOME, in order
    "works": ["lock", "lock", "route", "settings", "adapters", "g8", "df", "worktrees", "prune", "g8", "df"],
    "refusal": ["lock", "lock", "route", "settings", "df", "worktrees", "prune", "settings", "df"],
    "settings raise": ["lock", "lock", "route", "settings", "df", "worktrees", "prune", "settings", "df"],
    "adapters raise": [
        "lock", "lock", "route", "settings", "adapters", "df", "worktrees", "prune", "settings", "adapters", "df",
    ],
}


def home_now():
    return os.environ.get("HOME", NOT_SET)


def put_home_as_found(monkeypatch, value):
    if value is NOT_SET:
        monkeypatch.delenv("HOME", raising=False)
    else:
        monkeypatch.setenv("HOME", value)


@pytest.fixture(params=list(ACCOUNT_FOLDERS))
def world_in_an_account(request, tmp_path, monkeypatch):
    """The `world`, in an account of its own: the user database and HERMES_HOME name it before the world is made."""
    home = tmp_path / ACCOUNT_FOLDERS[request.param]
    database_says(monkeypatch, home)
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    built = World(monkeypatch)
    yield built
    assert built.violations == []


@pytest.mark.parametrize("how", STEPS_OF_A_RUN)
@pytest.mark.parametrize("found", HOMES_AS_FOUND)
def test_g8_reader_is_built_in_the_home_of_the_account_and_home_is_put_back_as_found(
    world_in_an_account, capsys, monkeypatch, tmp_path, found, how
):
    world = world_in_an_account
    account_home = world.home.parent
    kept = HOMES_AS_FOUND[found](tmp_path, account_home)
    put_home_as_found(monkeypatch, kept)
    seen = []

    def seen_by(step, original):
        def wrapper(*args, **kwargs):
            seen.append((step, home_now()))
            return original(*args, **kwargs)

        return wrapper

    def root_settings():
        seen.append(("settings", home_now()))
        if how == "settings raise":
            raise OSError("the release settings cannot be read")
        return 1 if how == "refusal" else ("ROOT", "SETTINGS")

    def adapters(root, settings, new):
        seen.append(("adapters", home_now()))
        if how == "adapters raise":
            raise ValueError("the release adapters cannot be made")
        return world.reader, "ACTIONS"

    monkeypatch.setattr(server_cleanup, "_g8_reader", REAL_G8_READER)
    monkeypatch.setattr(server_cleanup, "_try_lock", seen_by("lock", server_cleanup._try_lock))
    monkeypatch.setattr(server_cleanup, "_runner_route", seen_by("route", server_cleanup._runner_route))
    monkeypatch.setattr(release_cmd, "_root_settings", root_settings)
    monkeypatch.setattr(release_cmd, "_adapters", adapters)
    for name, nth in (("g8", 1), ("g8", 2), ("df", 1), ("df", 2), ("worktrees", 1), ("prune", 1)):
        world.hooks[(name, nth)] = lambda step=name: seen.append((step, home_now()))
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert seen == [(step, str(account_home) if step in READER_STEPS else kept) for step in STEPS_OF_A_RUN[how]]
    assert home_now() == kept
    assert (G8_NOT_MEASURED in run.out) == (how != "works")


@pytest.mark.parametrize("found", HOMES_AS_FOUND)
def test_home_is_put_back_as_found_when_the_build_of_the_reader_is_interrupted(monkeypatch, tmp_path, account, found):
    kept = HOMES_AS_FOUND[found](tmp_path, account)
    put_home_as_found(monkeypatch, kept)
    seen = []

    def interrupted():
        seen.append(home_now())
        raise KeyboardInterrupt

    monkeypatch.setattr(server_cleanup, "_g8_reader", interrupted)
    with pytest.raises(KeyboardInterrupt):
        server_cleanup._g8_reader_for(account / ".hermes")
    assert seen == [str(account)]
    assert home_now() == kept


def test_home_of_the_reader_build_is_the_parent_of_the_home_it_is_given_and_the_account_is_not_looked_up_again(
    monkeypatch, tmp_path
):
    asked = []
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: asked.append(uid) or account_entry(tmp_path / "another-home", uid))
    monkeypatch.setattr(server_cleanup, "_g8_reader", home_now)
    given = tmp_path / "given-home" / ".hermes"
    assert server_cleanup._g8_reader_for(given) == str(given.parent)
    assert asked == []


SCHEDULER_CONTROLS = {  # HERMES_HOME as the scheduler is given it, and the folder whose `scripts` it takes the value for
    "a blank-only value": lambda tmp_path: (" ", None),
    "a blank at the end of an absolute value": lambda tmp_path: (f"{tmp_path / 'homes' / 'home'} ", tmp_path / "homes" / "home"),
    "a relative value": lambda tmp_path: ("relative-home", tmp_path / "scheduler" / "relative-home"),
}


@pytest.mark.parametrize("control", SCHEDULER_CONTROLS)
def test_the_scheduler_run_wrapper_refuses_a_blank_or_a_relative_home_when_the_child_home_is_rewritten(
    monkeypatch, tmp_path, pycache, control
):
    value, wrapper_in = SCHEDULER_CONTROLS[control](tmp_path)
    _, _, _, log = scheduler_that_rewrites_home(
        monkeypatch, tmp_path, "an absolute HOME", value, wrapper_in=wrapper_in, pycache=pycache
    )
    before = tree(tmp_path)
    success, output = run_in_the_real_scheduler()
    assert success is True and HOME_REFUSAL.fullmatch(output + "\n") is not None, output
    assert ssh_calls(log) == [] and tree(tmp_path) == before and written_under(pycache) == []


# --- the homes the job refuses: every HERMES_HOME that is not the `.hermes` folder in the home of the account ---
# The job runs only in `<home of the account>/.hermes`, the home that the user database gives, whatever HOME says. Each of
# these homes gets the one fixed line before either lock, though a launcher may work in it or in the `.hermes` folder that
# it leads to: a named profile, another folder inside `.hermes`, a stable link elsewhere to `.hermes` or to a profile, a
# custom root outside the account, the home of the account itself, a sibling of `.hermes`, `.Hermes`; a profile and a
# custom root also come with non-ASCII letters in the name. A refused home holds the job lock file and the report record
# that the previous version left; the lock files of the account's `.hermes` and of the refused home are the ones that a
# test holds.

THE_HERMES_FOLDER = "the .hermes folder of the account"
REFUSED_HOMES = {  # HERMES_HOME below `tmp_path`, and what a link there leads to: the account's `.hermes` or its profile
    "a named profile": ("account/.hermes/profiles/work", None),
    "a named profile with non-ASCII letters": ("account/.hermes/profiles/ключ-日本語-work", None),
    "a folder inside .hermes that is no profile": ("account/.hermes/cache", None),
    "a link elsewhere to the .hermes folder": ("elsewhere/hermes-link", "native"),
    "a link elsewhere to a named profile": ("elsewhere/profile-link", "profile"),
    "a custom root outside the account": ("custom-root", None),
    "a custom root with non-ASCII letters": ("ключ-日本語-root", None),
    "the home of the account": ("account", None),
    "a sibling of the .hermes folder": ("account/.hermes-x", None),
    "the .hermes folder in another case": ("account/.Hermes", None),
}
RELEASE_REFUSED_BY_THE_LOCK = "Journeys not started: a journey run is still at work (the run lock is held)."


def made_home(tmp_path, kind):
    """(HERMES_HOME of the job, the folder that holds its files) for THE_HERMES_FOLDER or a key of REFUSED_HOMES. The
    `.hermes` of the account and a profile `work` in it are made, each with an alias of its own, a cron folder and a run
    lock file; a refused home also holds the job lock file and the report record of the previous version."""
    native = home_with(tmp_path / "account" / ".hermes", ALIAS_A, cron=True)
    profile = home_with(native / "profiles" / "work", ALIAS_B, cron=True)
    if kind == THE_HERMES_FOLDER:
        return str(native), native
    path, link = REFUSED_HOMES[kind]
    home = tmp_path / path
    if link is None:
        files = home_with(home, ALIAS_B, cron=True)
    else:
        files = {"native": native, "profile": profile}[link]
        home.parent.mkdir()
        home.symlink_to(files)
    (files / "cron" / "server_cleanup.lock").write_bytes(b"")
    (files / "cron" / "server_cleanup_state.json").write_bytes(b'{"docker": 1796824800.0}')
    return str(home), files


def hold_the_locks(stack, held, *homes):
    """Hold, until `stack` ends, the lock file that `held` names in each of `homes` (once, if two homes lead to the same
    file). Returns the files held."""
    name = HELD_IN_THE_CONFIGURED_HOME[held]
    files = {os.path.realpath(home / name): home / name for home in homes if name}
    for file in files.values():
        stack.enter_context(hold(file))
    return list(files.values())


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
@pytest.mark.parametrize("kind", REFUSED_HOMES)
def test_a_home_that_is_not_the_hermes_folder_of_the_account_is_refused_in_process_before_any_lock_read_or_call(
    world, capsys, monkeypatch, tmp_path, kind, held
):
    value, files = made_home(tmp_path, kind)
    monkeypatch.setenv("HERMES_HOME", value)
    with contextlib.ExitStack() as stack:
        locked = hold_the_locks(stack, held, world.home, files)
        before = tree(tmp_path)
        run = go(capsys)
        assert all(not is_free(file) for file in locked)
    assert (run.code, run.out, run.err) == (0, REFUSAL_AT_NOW, "")
    assert world.events == [] and world.ssh_calls == []
    assert tree(tmp_path) == before


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
@pytest.mark.parametrize("kind", REFUSED_HOMES)
def test_a_home_that_is_not_the_hermes_folder_of_the_account_is_refused_by_a_fresh_process_before_any_lock_read_or_call(
    tmp_path, pycache, kind, held
):
    value, files = made_home(tmp_path, kind)
    bindir, log = aliased_ssh(tmp_path)
    with contextlib.ExitStack() as stack:
        locked = hold_the_locks(stack, held, tmp_path / "account" / ".hermes", files)
        before = tree(tmp_path)
        run = job_in_home(tmp_path, value, bindir, pycache=pycache)
        assert all(not is_free(file) for file in locked)
    assert_refused_untouched(run, before, tmp_path, log, pycache)


@pytest.mark.parametrize("held", HELD_IN_THE_CONFIGURED_HOME)
@pytest.mark.parametrize("kind", REFUSED_HOMES)
def test_a_home_that_is_not_the_hermes_folder_of_the_account_is_refused_through_the_real_scheduler_and_the_two_line_wrapper(
    monkeypatch, tmp_path, pycache, kind, held
):
    value, files = made_home(tmp_path, kind)
    _, _, _, log = scheduler_that_rewrites_home(
        monkeypatch, tmp_path, "an absolute HOME", value, wrapper_in=Path(value), pycache=pycache
    )
    with contextlib.ExitStack() as stack:
        locked = hold_the_locks(stack, held, tmp_path / "account" / ".hermes", files)
        before = tree(tmp_path)
        success, output = run_in_the_real_scheduler()
        assert all(not is_free(file) for file in locked)
    assert success is True and HOME_REFUSAL.fullmatch(output + "\n") is not None, output
    assert ssh_calls(log) == [] and tree(tmp_path) == before and written_under(pycache) == []


def test_a_refused_home_that_exists_nowhere_is_refused_and_no_folder_is_made(tmp_path, pycache):
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, tmp_path / "account" / ".hermes" / "profiles" / "gone", bindir, pycache=pycache)
    assert_refused_untouched(run, before, tmp_path, log, pycache)
    assert not (tmp_path / "account").exists()


def fake_user_manager(tmp_path):
    """(folder, log): a `systemctl` that lists no unit, and a `systemd-run` that is the user manager. Each call that the
    manager gets adds one line to the log: its arguments, a tab after each."""
    folder = tmp_path / "user-manager"
    folder.mkdir()
    log = tmp_path / "systemd-run.log"
    quoted = shlex.quote(str(log))
    programs = {
        "systemctl": "exit 0",
        "systemd-run": f"printf '%s\\t' \"$@\" >> {quoted}\nprintf '\\n' >> {quoted}\nexit 0",
    }
    for name, body in programs.items():
        (folder / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (folder / name).chmod(0o755)
    return folder, log


def systemd_run_calls(log):
    """The arguments of every call that the fake user manager got, in order."""
    if not log.exists():
        return []
    return [line.rstrip("\t").split("\t") for line in log.read_text(encoding="utf-8").splitlines()]


def release_that_starts_journeys(monkeypatch, tmp_path, home):
    """The test process plays the release of the account that was given `home`, the home the job is configured with:
    the home of the account as HOME, `home` as HERMES_HOME, the fake user manager first on PATH, and the owner's messages
    kept in a list instead of sent. Returns (messages, log of the user manager); `release_cmd._start_journeys()` is the
    real launch, which takes the root home that `get_default_hermes_root()` gives."""
    manager, log = fake_user_manager(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join([str(manager), "/usr/bin", "/bin"]))
    monkeypatch.setenv("HOME", str(tmp_path / "account"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    told = []
    monkeypatch.setattr(release_cmd, "_tell_owner", told.append)
    return told, log


@pytest.mark.linux_only
@pytest.mark.parametrize("kind", [THE_HERMES_FOLDER, *REFUSED_HOMES])
def test_a_job_that_starts_after_the_release_started_journeys_skips_only_its_prune_or_refuses_by_home(
    monkeypatch, tmp_path, capsys, account, kind
):
    aligned = kind == THE_HERMES_FOLDER
    value, files = made_home(tmp_path, kind)
    profile = files / "profiles" / "work"  # in the aligned case a run in .hermes leaves it alone
    told, manager = release_that_starts_journeys(monkeypatch, tmp_path, value)
    root = release_cmd.get_default_hermes_root()
    assert root == files or not aligned  # the release gives the journeys the folder that the job works in
    release_cmd._start_journeys()
    assert "Started the unit hermes-journeys" in capsys.readouterr().out and told == []
    assert [f"--setenv=HERMES_HOME={root}" in call for call in systemd_run_calls(manager)] == [True]
    bindir, log = aliased_ssh(tmp_path)
    with hold(root / "journeys" / "run.lock"):  # the service that the unit runs holds it from now on
        before, in_the_profile = tree(tmp_path), tree(profile)
        # the HOME of the job is `user`, not the HOME of the release: the scheduler may replace it
        run = job_in_home(tmp_path, value, bindir, account=account if aligned else None)
        assert not is_free(root / "journeys" / "run.lock")
    assert (run.code, run.err) == (0, "")
    if aligned:
        calls = ssh_calls(log)
        assert [(count, name) for count, name, _ in calls] == [("2", ALIAS_A)] * 2
        assert not any("prune_build_cache.sh" in command for _, _, command in calls)
        assert "Build-cache prune: not run. A journeys run holds the run lock.\n" in run.out
        assert (root / "cron" / "server_cleanup.lock").is_file()
        assert tree(profile) == in_the_profile
    else:
        assert HOME_REFUSAL.fullmatch(run.out) is not None, run.out
        assert ssh_calls(log) == [] and tree(tmp_path) == before


@pytest.mark.linux_only
@pytest.mark.parametrize("kind", [THE_HERMES_FOLDER, *REFUSED_HOMES])
def test_a_release_that_starts_the_journeys_while_the_job_prunes_is_refused_only_in_the_hermes_folder_of_the_account(
    monkeypatch, tmp_path, capsys, account, kind
):
    aligned = kind == THE_HERMES_FOLDER
    value, files = made_home(tmp_path, kind)
    profile = files / "profiles" / "work"  # in the aligned case a run in .hermes leaves it alone
    told, manager = release_that_starts_journeys(monkeypatch, tmp_path, value)
    root = release_cmd.get_default_hermes_root()
    assert root == files or not aligned  # the release gives the journeys the folder that the job works in
    started, may_end = tmp_path / "prune-started", tmp_path / "prune-may-end"
    bindir, log = aliased_ssh(
        tmp_path,
        during_prune=f"touch {shlex.quote(str(started))}; while [ ! -e {shlex.quote(str(may_end))} ]; do sleep 0.05; done",
    )
    # the HOME of the job is `user`, not the HOME of the release: the scheduler may replace it
    command, options = job_launch(tmp_path, value, bindir, account=account if aligned else None)
    before, in_the_profile = tree(tmp_path), tree(profile)
    job = subprocess.Popen(command, **options)
    try:
        for _ in range(1200):  # at most a minute, for the job to reach its prune or to end
            if started.exists():
                break
            try:
                job.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                continue
            break
        in_the_prune = started.exists()
        root_lock_held = not is_free(root / "journeys" / "run.lock")
        release_cmd._start_journeys()
    finally:
        may_end.write_bytes(b"")
        out, err = job.communicate(timeout=120)
    printed, calls = capsys.readouterr().out, systemd_run_calls(manager)
    assert (job.returncode, err) == (0, "")
    if aligned:
        assert in_the_prune and root_lock_held
        assert calls == [] and printed == "" and told == [RELEASE_REFUSED_BY_THE_LOCK]
        assert "Build-cache prune: completed." in out
        assert_a_full_run_on(log, ALIAS_A)
        assert (root / "cron" / "server_cleanup.lock").is_file()
        assert tree(profile) == in_the_profile
    else:
        assert not in_the_prune and not root_lock_held
        assert HOME_REFUSAL.fullmatch(out) is not None, out
        assert [f"--setenv=HERMES_HOME={root}" in call for call in calls] == [True]
        assert "Started the unit hermes-journeys" in printed and told == []
        assert ssh_calls(log) == [] and tree(tmp_path, skip=("prune-may-end", "systemd-run.log")) == before


def test_a_home_that_loops_through_links_gives_one_fixed_line_and_nothing_else(tmp_path, pycache):
    loop = tmp_path / "loop"
    loop.mkdir()
    (loop / "a").symlink_to("b")
    (loop / "b").symlink_to("a")
    bindir, log = aliased_ssh(tmp_path)
    before = tree(tmp_path)
    run = job_in_home(tmp_path, loop / "a", bindir, pycache=pycache)
    assert_refused_untouched(run, before, tmp_path, log, pycache)


# --- round 7: the worktree cleanup reads its checkout and its boards under the verified home ---
# The cleanup call takes its checkout, `<kanban root>/hermes-agent`, and every board store from the platform's kanban root,
# the answer of `hermes_cli.kanban_db.kanban_home()`: HERMES_KANBAN_HOME when that is set, else a root that depends on HOME.
# The scheduler gives its child another HOME than the account's, and when the home folder of the account is named
# `profiles` that generic root is the folder ABOVE the account. The job has proved its home (`.hermes` in the home of the
# user database entry), so during the one cleanup call HERMES_KANBAN_HOME is that home, whatever HOME or an inherited
# HERMES_KANBAN_HOME says, and afterwards the variable is exactly as it was found. When the platform's resolver does not
# answer that home, or raises, the cleanup is not called: Server 1 is unknown and Server 2 goes on as usual. The tests in
# process see what the cleanup call finds (the variable and the resolver's answer) through the fake of the `World`; the
# tests through the real scheduler run the real cleanup in a fresh interpreter, with the folders of a wrong root beside it.

KANBAN_VARIABLE = "HERMES_KANBAN_HOME"
DISPATCHER_DECOYS = {  # the variables of a kanban dispatcher, which the cleanup does not read -> a decoy value
    "HERMES_KANBAN_DB": lambda tmp_path: str(tmp_path / "decoy" / "kanban.db"),
    "HERMES_KANBAN_BOARD": lambda tmp_path: "decoy-board",
    "HERMES_KANBAN_TASK": lambda tmp_path: "t_deadbeef",
    "HERMES_KANBAN_WORKSPACES_ROOT": lambda tmp_path: str(tmp_path / "decoy" / "workspaces"),
}
UNKNOWN_SERVER1 = SERVER1_CASES["local error"][1][0]
KANBAN_ACCOUNTS = {  # the home folder of the account, below `tmp_path`: with the name `profiles` the generic root is above it
    "a folder named profiles": "profiles",
    "a folder named profiles below multibyte letters": "ключ-日本語-base/profiles",
    "an ordinary folder": "account",
    "an ordinary folder with multibyte letters": "ключ-日本語-home",
}
KANBAN_AS_FOUND = {  # HERMES_KANBAN_HOME of the process when the job starts: (tmp_path, verified home) -> its value
    "unset": lambda tmp_path, home: NOT_SET,
    "empty": lambda tmp_path, home: "",
    "blanks only": lambda tmp_path, home: " \t ",
    "another folder": lambda tmp_path, home: str(tmp_path / "kanban-elsewhere"),
    "another folder with multibyte letters": lambda tmp_path, home: str(tmp_path / "ключ-日本語-kanban"),
    "a relative folder": lambda tmp_path, home: "kanban-relative",
    "a tilde": lambda tmp_path, home: "~/kanban-root",
    "the verified home": lambda tmp_path, home: str(home),
    "the verified home with a trailing slash": lambda tmp_path, home: f"{home}/",
}
KANBAN_SPELLINGS = {  # HERMES_HOME as the process has it, for the `.hermes` of the account: pathlib reads each as the same folder
    "a trailing slash": lambda folder: f"{folder}/",
    "a double slash": lambda folder: f"{folder.parent}//{folder.name}",
    "a dot component": lambda folder: f"{folder.parent}/./{folder.name}",
}


def kanban_now():
    return os.environ.get(KANBAN_VARIABLE, NOT_SET)


def put_kanban_variable(monkeypatch, value):
    """The process holds HERMES_KANBAN_HOME as `value` says (NOT_SET: none). The first setenv makes the end of the test put
    the variable back as the test found it, whatever the job did to it (`delenv` of a variable that is not there records
    nothing)."""
    monkeypatch.setenv(KANBAN_VARIABLE, "registered")
    if value is NOT_SET:
        monkeypatch.delenv(KANBAN_VARIABLE)
    else:
        monkeypatch.setenv(KANBAN_VARIABLE, value)


@pytest.fixture(params=list(KANBAN_ACCOUNTS))
def kanban_world(request, tmp_path, monkeypatch):
    """The `world`, in the account `KANBAN_ACCOUNTS` names: the user database and HERMES_HOME say so before it is made."""
    account = tmp_path / KANBAN_ACCOUNTS[request.param]
    database_says(monkeypatch, account)
    monkeypatch.setenv("HERMES_HOME", str(account / ".hermes"))
    built = World(monkeypatch)
    assert built.home == account / ".hermes"
    yield built
    assert built.violations == []


def the_cleanup_saw(world):
    """What the cleanup call finds, once: HERMES_KANBAN_HOME is the verified home, and the platform's resolver answers it."""
    return [{"variable": str(world.home), "root": world.home}]


@pytest.mark.parametrize("found", HOMES_AS_FOUND)
def test_the_cleanup_call_takes_the_verified_home_as_its_kanban_root_whatever_home_names(
    kanban_world, capsys, monkeypatch, tmp_path, found
):
    world = kanban_world
    put_home_as_found(monkeypatch, HOMES_AS_FOUND[found](tmp_path, world.home.parent))
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert world.events == FULL_ORDER
    assert world.cleanup_saw == the_cleanup_saw(world)
    assert kanban_now() is NOT_SET


@pytest.mark.parametrize("found", KANBAN_AS_FOUND)
def test_an_inherited_kanban_home_does_not_move_the_cleanup_and_is_put_back_as_found(
    kanban_world, capsys, monkeypatch, tmp_path, found
):
    world = kanban_world
    kept = KANBAN_AS_FOUND[found](tmp_path, world.home)
    put_home_as_found(monkeypatch, str(tmp_path / "child-home"))
    put_kanban_variable(monkeypatch, kept)
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert world.events == FULL_ORDER
    assert world.cleanup_saw == the_cleanup_saw(world)
    assert kanban_now() == kept


@pytest.mark.parametrize("found", ["unset", "another folder"])
def test_the_dispatchers_variables_do_not_move_the_cleanup_and_stay_as_they_are(
    kanban_world, capsys, monkeypatch, tmp_path, found
):
    world = kanban_world
    kept = KANBAN_AS_FOUND[found](tmp_path, world.home)
    put_home_as_found(monkeypatch, str(tmp_path / "child-home"))
    put_kanban_variable(monkeypatch, kept)
    decoys = {name: make(tmp_path) for name, make in DISPATCHER_DECOYS.items()}
    for name, value in decoys.items():
        monkeypatch.setenv(name, value)
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert world.events == FULL_ORDER
    assert world.cleanup_saw == the_cleanup_saw(world)
    assert kanban_now() == kept
    assert {name: os.environ.get(name) for name in decoys} == decoys
    assert not (tmp_path / "decoy").exists()


def failing(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def ends_with_a_result(world, monkeypatch, tmp_path):
    """The cleanup call returns what the world holds, the empty result."""


def ends_with_an_error_of_the_cleanup(error):
    def end(world, monkeypatch, tmp_path):
        world.cleanup = [error]

    return end


def ends_with_a_resolver_that_names_another_folder(world, monkeypatch, tmp_path):
    monkeypatch.setattr(server_cleanup, "kanban_home", lambda: tmp_path / "kanban-elsewhere")


def ends_with_a_resolver_that_raises(world, monkeypatch, tmp_path):
    monkeypatch.setattr(server_cleanup, "kanban_home", failing(OSError("the home cannot be resolved")))


KANBAN_ENDINGS = {  # how Server 1 ends -> (what that does to the world, whether the cleanup is called)
    "a result": (ends_with_a_result, True),
    "an OSError of the cleanup call": (ends_with_an_error_of_the_cleanup(OSError("lock open failed")), True),
    "a RuntimeError of the cleanup call": (ends_with_an_error_of_the_cleanup(RuntimeError("bug")), True),
    "a resolver that names another folder": (ends_with_a_resolver_that_names_another_folder, False),
    "a resolver that raises": (ends_with_a_resolver_that_raises, False),
}


@pytest.mark.parametrize("ending", KANBAN_ENDINGS)
@pytest.mark.parametrize("found", KANBAN_AS_FOUND)
def test_the_kanban_variable_is_put_back_as_found_whatever_the_server_1_step_does(
    kanban_world, capsys, monkeypatch, tmp_path, found, ending
):
    world = kanban_world
    kept = KANBAN_AS_FOUND[found](tmp_path, world.home)
    put_kanban_variable(monkeypatch, kept)
    end, called = KANBAN_ENDINGS[ending]
    end(world, monkeypatch, tmp_path)
    world.prune = [prune_ok(1_000_000, 2_000_000)]
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert (UNKNOWN_SERVER1 in run.out) == (ending != "a result")
    assert ("worktrees" in world.events) == called
    assert world.cleanup_saw == (the_cleanup_saw(world) if called else [])
    assert kanban_now() == kept


@pytest.mark.parametrize("found", KANBAN_AS_FOUND)
def test_the_kanban_variable_is_the_verified_home_only_during_the_cleanup_call(
    kanban_world, capsys, monkeypatch, tmp_path, found
):
    world = kanban_world
    kept = KANBAN_AS_FOUND[found](tmp_path, world.home)
    put_home_as_found(monkeypatch, str(tmp_path / "child-home"))
    put_kanban_variable(monkeypatch, kept)
    seen = []

    def seen_by(step, original):
        def wrapper(*args, **kwargs):
            seen.append((step, kanban_now()))
            return original(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(server_cleanup, "_try_lock", seen_by("lock", server_cleanup._try_lock))
    monkeypatch.setattr(server_cleanup, "_runner_route", seen_by("route", server_cleanup._runner_route))
    monkeypatch.setattr(server_cleanup, "_g8_reader", seen_by("reader", server_cleanup._g8_reader))
    for name, nth in (("g8", 1), ("g8", 2), ("df", 1), ("df", 2), ("worktrees", 1), ("prune", 1)):
        world.hooks[(name, nth)] = lambda step=name: seen.append((step, kanban_now()))
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    steps = ["lock", "lock", "route", "reader", "g8", "df", "worktrees", "prune", "g8", "df"]
    assert seen == [(step, str(world.home) if step == "worktrees" else kept) for step in steps]
    assert kanban_now() == kept


@pytest.mark.parametrize("spelling", KANBAN_SPELLINGS)
def test_a_home_spelled_another_way_is_still_the_kanban_root_of_the_cleanup(monkeypatch, tmp_path, capsys, spelling):
    account = tmp_path / "profiles"
    database_says(monkeypatch, account)
    monkeypatch.setenv("HERMES_HOME", KANBAN_SPELLINGS[spelling](account / ".hermes"))
    world = World(monkeypatch)
    put_home_as_found(monkeypatch, str(tmp_path / "child-home"))
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert world.events == FULL_ORDER and world.violations == []
    assert world.home == account / ".hermes"
    assert world.cleanup_saw == the_cleanup_saw(world)


@pytest.mark.parametrize("where", ["the cleanup call", "the scope check"])
@pytest.mark.parametrize("found", KANBAN_AS_FOUND)
def test_an_interrupt_in_the_cleanup_call_or_the_scope_check_propagates_and_the_variable_is_put_back(
    monkeypatch, tmp_path, account, found, where
):
    home = account / ".hermes"
    kept = KANBAN_AS_FOUND[found](tmp_path, home)
    put_kanban_variable(monkeypatch, kept)
    seen = []

    def interrupted(*args, **kwargs):
        seen.append(kanban_now())
        raise KeyboardInterrupt

    target = "kanban_home" if where == "the scope check" else "remove_finished_worktrees"
    monkeypatch.setattr(server_cleanup, target, interrupted)
    with pytest.raises(KeyboardInterrupt):
        server_cleanup._cleanup(home)
    assert seen == [str(home)]
    assert kanban_now() == kept


@pytest.mark.parametrize("found", ["unset", "another folder"])
def test_a_home_that_cannot_be_put_into_the_environment_gives_the_unknown_result_without_a_call(
    monkeypatch, tmp_path, account, found
):
    called = []
    monkeypatch.setattr(server_cleanup, "remove_finished_worktrees", lambda *args, **kwargs: called.append(1))
    kept = KANBAN_AS_FOUND[found](tmp_path, account / ".hermes")
    put_kanban_variable(monkeypatch, kept)
    assert server_cleanup._cleanup(tmp_path / "ac\x00count" / ".hermes") is None
    assert called == [] and kanban_now() == kept


def test_the_scope_check_asks_the_resolver_of_the_platform():
    assert server_cleanup.kanban_home is kanban_db.kanban_home


@pytest.mark.parametrize("found", ["another folder", "empty"])
def test_the_generic_kanban_root_is_above_the_account_only_for_a_home_folder_named_profiles(
    kanban_world, monkeypatch, tmp_path, found
):
    home = kanban_world.home
    put_home_as_found(monkeypatch, HOMES_AS_FOUND[found](tmp_path, home.parent))
    put_kanban_variable(monkeypatch, NOT_SET)
    root = kanban_db.kanban_home()
    if home.parent.name == "profiles":
        assert root != home and root in home.parents
    else:
        assert root == home


# The scope check: right after the pin the platform's resolver has to answer exactly the verified home. When it answers
# another folder, or raises, the cleanup is not called, and Server 1 is the unknown result it is when the call fails. Server 2
# does what it does in any other run: both room reads on the same route, the prune, both locks in the same order.

KANBAN_WRONG_ROOTS = {  # what a platform resolver that does not agree answers: (tmp_path, verified home) -> its answer
    "the folder above the account": lambda tmp_path, home: home.parent.parent,
    "the home of the account": lambda tmp_path, home: home.parent,
    "a folder inside the home": lambda tmp_path, home: home / "hermes-agent",
    "a sibling of the home": lambda tmp_path, home: home.parent / ".hermes-x",
    "another folder": lambda tmp_path, home: tmp_path / "kanban-elsewhere",
    "a relative folder": lambda tmp_path, home: Path("kanban-relative"),
    "the root folder": lambda tmp_path, home: Path("/"),
    "no folder": lambda tmp_path, home: None,
}
KANBAN_ERRORS = {  # what a platform resolver that fails raises
    "an OSError": lambda: OSError("the home cannot be resolved"),
    "a RuntimeError": lambda: RuntimeError("Could not determine home directory."),
    "a ValueError": lambda: ValueError("embedded null byte"),
    "a KeyError": lambda: KeyError("HOME"),
}


def server_2_of(world, run):
    """What Server 2 did and said in a run, so that two runs can be compared: its steps, the calls it made to the runner,
    what each step saw of the two locks, the prune line of the report, and both locks free at the end."""
    return {
        "steps": [name for name in world.events if name != "worktrees"],
        "calls": [argv for argv, _ in world.ssh_calls],
        "locks": {step: held for step, held in world.seen.items() if step[0] != "worktrees"},
        "prune line": PRUNE_GAIN in run.out,
        "free": (is_free(world.journeys_lock), is_free(world.job_lock)),
    }


def a_normal_run(world, capsys):
    """A run whose cleanup call returns a result and whose prune gains: what Server 2 did in it."""
    world.fresh(prune=[prune_ok(1_000_000, 2_000_000)])
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert world.events == FULL_ORDER
    return server_2_of(world, run)


@pytest.mark.parametrize("answer", KANBAN_WRONG_ROOTS)
def test_a_resolver_that_names_another_folder_means_no_cleanup_call_an_unknown_server_1_and_a_usual_server_2(
    kanban_world, capsys, monkeypatch, tmp_path, answer
):
    world = kanban_world
    reference = a_normal_run(world, capsys)
    world.fresh(prune=[prune_ok(1_000_000, 2_000_000)])
    asked = []

    def resolver():
        asked.append(kanban_now())
        return KANBAN_WRONG_ROOTS[answer](tmp_path, world.home)

    monkeypatch.setattr(server_cleanup, "kanban_home", resolver)
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert asked == [str(world.home)]
    assert "worktrees" not in world.events and world.cleanup_saw == []
    assert UNKNOWN_SERVER1 in run.out
    assert server_2_of(world, run) == reference
    assert kanban_now() is NOT_SET


@pytest.mark.parametrize("error", KANBAN_ERRORS)
def test_a_resolver_that_raises_means_no_cleanup_call_an_unknown_server_1_and_a_usual_server_2(
    kanban_world, capsys, monkeypatch, tmp_path, error
):
    world = kanban_world
    reference = a_normal_run(world, capsys)
    world.fresh(prune=[prune_ok(1_000_000, 2_000_000)])
    asked = []

    def resolver():
        asked.append(kanban_now())
        raise KANBAN_ERRORS[error]()

    monkeypatch.setattr(server_cleanup, "kanban_home", resolver)
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert asked == [str(world.home)]
    assert "worktrees" not in world.events and world.cleanup_saw == []
    assert UNKNOWN_SERVER1 in run.out
    assert server_2_of(world, run) == reference
    assert kanban_now() is NOT_SET


@pytest.mark.parametrize("ending", KANBAN_ENDINGS)
def test_server_2_does_the_same_in_a_run_whose_server_1_ended_in_any_way(
    kanban_world, capsys, monkeypatch, tmp_path, ending
):
    world = kanban_world
    reference = a_normal_run(world, capsys)
    world.fresh(prune=[prune_ok(1_000_000, 2_000_000)])
    end, _ = KANBAN_ENDINGS[ending]
    end(world, monkeypatch, tmp_path)
    run = go(capsys)
    assert (run.code, run.err) == (0, "")
    assert (UNKNOWN_SERVER1 in run.out) == (ending != "a result")
    assert server_2_of(world, run) == reference


# The same through the real scheduler: `cron.scheduler._run_job_script`, the two-line `-B` wrapper in the home, a child whose
# HOME the scheduler rewrites (mode "real": HERMES_REAL_HOME; mode "profile": `<HERMES_HOME>/home`), and the REAL worktree
# cleanup (nothing of it is faked). The home folder of the account is named `profiles`, so that the generic kanban root of
# the child is the folder above the account, or has an ordinary name (the control). The verified home holds the checkout
# and the boards the cleanup has to read; the folder above the account holds a checkout and boards of its own that the
# generic root would lead to. That folder must come out exactly as it went in, and the cleanup lock must appear in the
# checkout of the verified home.

SCHEDULER_ACCOUNTS = {
    "a folder named profiles": "profiles",
    "a folder named profiles below multibyte letters": "ключ-日本語-base/profiles",
    "an ordinary folder": "account",
}
THE_ACCOUNTS_THAT_MATTER = ["a folder named profiles", "an ordinary folder"]
CARD_FOLDER = "t_abcd1234"  # named like a card, so that the cleanup reads every board before it may touch the folder
NOTHING_REMOVED = "Worktrees: removed 0, kept 0, refused 0.\n"
KEPT_AS_UNKNOWN = ("Worktrees: removed 0, kept 1, refused 0.\n", "Kept as not eligible for removal: 1.\n")
BOARD_REFUSED = ("Worktrees: removed 0, kept 0, refused 1.\n", WHOLE_CALL_LINES["board unreadable"])
BOARD_VARIANTS = {  # the default store and the board `work`, readable or not: (below the home, above the account, report)
    "readable below the home, unreadable above the account": (
        {"default": "readable", "work": "readable"},
        {"default": "unreadable", "work": "unreadable"},
        KEPT_AS_UNKNOWN,
    ),
    "the default store below the home unreadable, readable above the account": (
        {"default": "unreadable", "work": "readable"},
        {"default": "readable", "work": "readable"},
        BOARD_REFUSED,
    ),
    "a named store below the home unreadable, readable above the account": (
        {"default": "readable", "work": "unreadable"},
        {"default": "readable", "work": "readable"},
        BOARD_REFUSED,
    ),
    "the default store below the home missing, readable above the account": (
        {"default": "missing", "work": "readable"},
        {"default": "readable", "work": "readable"},
        BOARD_REFUSED,
    ),
}
CARRIED_BY_THE_SCHEDULER = {  # what the environment of the scheduler holds when the job starts: tmp_path -> its variables
    "a kanban home elsewhere": lambda tmp_path: {KANBAN_VARIABLE: str(tmp_path / "kanban-elsewhere")},
    "an empty kanban home": lambda tmp_path: {KANBAN_VARIABLE: ""},
    "the variables of a dispatcher": lambda tmp_path: {name: make(tmp_path) for name, make in DISPATCHER_DECOYS.items()},
}


def account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, folder):
    """The test process plays the scheduler of the account whose home folder is `tmp_path/<folder>`: the user database of the
    job says so, HERMES_HOME is its `.hermes` and the wrapper sits there, and the scheduler keeps the HOME of the account
    while its child gets another one in `mode`. Returns (the verified home, the log of the fake `ssh`)."""
    account = tmp_path / folder
    home = account / ".hermes"
    database_says(monkeypatch, account)
    _, _, _, log = scheduler_that_rewrites_home(
        monkeypatch, tmp_path, "an absolute HOME", str(home), mode=mode, wrapper_in=home, pycache=pycache, account=account
    )
    monkeypatch.setenv("HOME", str(account))
    home_with(home, ALIAS_LITERAL, cron=True)
    return home, log


def decoys_above(home):
    """The folder above the account, with a checkout (an empty `.worktrees`) and a `kanban/boards` folder of its own: what the
    generic kanban root of the child leads to when the home folder of the account is named `profiles`. Returns that folder."""
    above = home.parent.parent
    (above / "hermes-agent" / ".worktrees").mkdir(parents=True)
    (above / "kanban" / "boards").mkdir(parents=True)
    return above


def put_stores(root, kinds):
    """The board stores of the kanban root `root`: the default one and the board `work`, readable (the platform's own schema,
    no card in it), unreadable (bytes that are no database) or missing."""
    for board, kind in kinds.items():
        store = root / "kanban.db" if board == "default" else root / "kanban" / "boards" / board / "kanban.db"
        if kind == "missing":
            continue
        store.parent.mkdir(parents=True, exist_ok=True)
        if kind == "readable":
            with contextlib.closing(sqlite3.connect(store)) as database:
                database.executescript(kanban_db.SCHEMA_SQL)
        else:
            store.write_bytes(b"this is not a database\n" * 10)


def run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log):
    """The job through the real scheduler function and the wrapper in `home`, as the tests of G8 run it: a full run on the alias
    of the home, no bytecode written, the wrapper as it was. Returns (the output, `outside` as it was before the run)."""
    wrapper = home / "scripts" / "server-cleanup.sh"
    written, elsewhere = wrapper.read_bytes(), outside(tmp_path, home)
    success, output = run_in_the_real_scheduler()
    assert success is True and HOME_LINE not in output
    assert_a_full_run_on(log, ALIAS_LITERAL)
    assert "Build-cache prune: completed." in output
    assert written_under(pycache) == [] and wrapper.read_bytes() == written
    return output, elsewhere


@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("folder", SCHEDULER_ACCOUNTS)
def test_the_generic_root_of_the_scheduler_child_is_above_the_account_only_for_a_folder_named_profiles(
    monkeypatch, tmp_path, pycache, mode, folder
):
    home, _ = account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, SCHEDULER_ACCOUNTS[folder])
    from tools.environments.local import build_subprocess_env

    monkeypatch.setenv("HOME", build_subprocess_env()["HOME"])  # the HOME the child's `Path.home()` reads
    put_kanban_variable(monkeypatch, NOT_SET)
    root = kanban_db.kanban_home()
    if home.parent.name == "profiles":
        assert root != home and root in home.parents
    else:
        assert root == home


@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("folder", SCHEDULER_ACCOUNTS)
def test_the_scheduler_job_cleans_the_checkout_of_the_verified_home_and_none_above_the_account(
    monkeypatch, tmp_path, pycache, mode, folder
):
    home, log = account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, SCHEDULER_ACCOUNTS[folder])
    (home / "hermes-agent" / ".worktrees").mkdir(parents=True)
    decoys_above(home)
    output, elsewhere = run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log)
    assert NOTHING_REMOVED in output
    assert (home / "hermes-agent" / ".worktrees" / ".cleanup.lock").is_file()
    assert outside(tmp_path, home) == elsewhere


@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("folder", THE_ACCOUNTS_THAT_MATTER)
def test_the_scheduler_job_meets_the_cleanup_lock_of_the_verified_home(monkeypatch, tmp_path, pycache, mode, folder):
    home, log = account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, SCHEDULER_ACCOUNTS[folder])
    worktrees = home / "hermes-agent" / ".worktrees"
    worktrees.mkdir(parents=True)
    decoys_above(home)
    with hold(worktrees / ".cleanup.lock"):
        output, elsewhere = run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log)
    assert NOTHING_REMOVED in output and WHOLE_CALL_LINES["lock held"] in output
    assert outside(tmp_path, home) == elsewhere


@pytest.mark.parametrize("variant", BOARD_VARIANTS)
@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("folder", THE_ACCOUNTS_THAT_MATTER)
def test_the_scheduler_job_reads_the_boards_of_the_verified_home_and_none_above_the_account(
    monkeypatch, tmp_path, pycache, folder, mode, variant
):
    below, above_the_account, lines = BOARD_VARIANTS[variant]
    home, log = account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, SCHEDULER_ACCOUNTS[folder])
    above = decoys_above(home)
    for root in (home, above):
        (root / "hermes-agent" / ".worktrees" / CARD_FOLDER).mkdir(parents=True, exist_ok=True)
    put_stores(home, below)
    put_stores(above, above_the_account)
    stores = [home / "kanban.db", home / "kanban" / "boards" / "work" / "kanban.db"]
    written = {store: store.read_bytes() if store.exists() else None for store in stores}
    output, elsewhere = run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log)
    for line in lines:
        assert line in output
    assert (home / "hermes-agent" / ".worktrees" / CARD_FOLDER).is_dir()
    assert (home / "hermes-agent" / ".worktrees" / ".cleanup.lock").is_file()
    assert {store: store.read_bytes() if store.exists() else None for store in stores} == written
    assert outside(tmp_path, home) == elsewhere


@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("folder", SCHEDULER_ACCOUNTS)
def test_the_scheduler_job_without_a_checkout_in_the_verified_home_makes_nothing_and_reads_nothing_above_the_account(
    monkeypatch, tmp_path, pycache, mode, folder
):
    home, log = account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, SCHEDULER_ACCOUNTS[folder])
    above = decoys_above(home)
    (above / "hermes-agent" / ".worktrees" / CARD_FOLDER).mkdir()
    put_stores(above, {"default": "readable", "work": "readable"})
    output, elsewhere = run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log)
    assert NOTHING_REMOVED in output
    assert not (home / "hermes-agent").exists()
    assert outside(tmp_path, home) == elsewhere


@pytest.mark.parametrize("carried", CARRIED_BY_THE_SCHEDULER)
@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("folder", THE_ACCOUNTS_THAT_MATTER)
def test_what_the_scheduler_carries_into_its_child_does_not_move_the_cleanup(
    monkeypatch, tmp_path, pycache, folder, mode, carried
):
    home, log = account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, SCHEDULER_ACCOUNTS[folder])
    above = decoys_above(home)
    carried_root = tmp_path / "kanban-elsewhere"
    for root in (home, above, carried_root):
        (root / "hermes-agent" / ".worktrees" / CARD_FOLDER).mkdir(parents=True, exist_ok=True)
    put_stores(home, {"default": "readable", "work": "readable"})
    for root in (above, carried_root):
        put_stores(root, {"default": "unreadable", "work": "unreadable"})
    variables = CARRIED_BY_THE_SCHEDULER[carried](tmp_path)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    from tools.environments.local import build_subprocess_env

    child = build_subprocess_env()
    assert {name: child.get(name) for name in variables} == variables  # the scheduler gives them to its child
    output, elsewhere = run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log)
    for line in KEPT_AS_UNKNOWN:
        assert line in output
    assert (home / "hermes-agent" / ".worktrees" / CARD_FOLDER).is_dir()
    assert (home / "hermes-agent" / ".worktrees" / ".cleanup.lock").is_file()
    assert outside(tmp_path, home) == elsewhere


@pytest.mark.parametrize("mode", ["real", "profile"])
@pytest.mark.parametrize("folder", THE_ACCOUNTS_THAT_MATTER)
def test_a_lock_of_the_verified_checkout_that_cannot_be_opened_gives_the_unknown_result_and_no_fallback_above_the_account(
    monkeypatch, tmp_path, pycache, mode, folder
):
    home, log = account_in_the_scheduler(monkeypatch, tmp_path, pycache, mode, SCHEDULER_ACCOUNTS[folder])
    lock = home / "hermes-agent" / ".worktrees" / ".cleanup.lock"
    lock.mkdir(parents=True)  # a folder where the lock file should be: opening it fails, as root too
    decoys_above(home)
    output, elsewhere = run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log)
    assert UNKNOWN_SERVER1 in output and "Worktrees: removed" not in output
    assert lock.is_dir()
    assert outside(tmp_path, home) == elsewhere


# --- the weekly step of the role profiles' session stores (card of 2026-12-18) ---
# At most once per 7 days for each role profile, inside the hourly run: prune its sessions older than 30 days (never a
# pinned one), then optimize its store, with one report line for it. The two session commands are reached only through
# the fake runner `Sessions`, which takes the place of `server_cleanup._hermes_sessions`; the clock is the `now` of
# `main`. The `World` makes any other command a failure, so the real commands cannot run here. The step acts only in the
# owner's quiet hours, 01:00 to 03:59 UTC, so the tests that need it to act run at QUIET. There is no hold of a profile's
# runs (the owner's decision of 2026-12-18 on finding 3): its open runs are checked again right before each command.

QUIET = NOW.replace(hour=2)  # 2026-12-09 02:00 UTC, inside the owner's quiet hours
DAY = timedelta(days=1)
WEEK = timedelta(days=7)
ROLES = ("raphael-builder", "raphael-verifier")
CUTOFF = "2026-11-09T02:00:00+00:00"  # QUIET less 30 days, in UTC
CUTOFF_TS = (QUIET - 30 * DAY).timestamp()
PRUNE_ARGS = ["prune", "--older-than", CUTOFF, "--yes"]
OPTIMIZE_ARGS = ["optimize"]
RECORD_UNREAD = "the record of the weekly step could not be read"
NOT_CONFIRMED = "Sessions of {}: not pruned, the prune could not be confirmed to keep pinned sessions."
SAVE_LINE = "Sessions of the role profiles: the record of the weekly step could not be saved."
STEP_FAILED_LINE = "Sessions of the role profiles: the weekly step failed."
NO_TIME_LEFT = "the weekly step has no time left in this run"
NO_STORE = "it has no session store"
NO_ALLOWANCE = "the time the scheduler allows this run could not be read"
RELEASE_RUNNING = "a release is running"
KEPT_CHILD = "Sessions of {}: not pruned, the prune would rewrite a kept session that is the child of a session it removes."
CHILDREN_UNREAD = "Sessions of {}: not pruned, its sessions could not be checked for kept child sessions."


def session_store(path, size=None):
    """A session store at `path` with the platform's own schema, in the rollback journal mode (SQLite reads no side file
    of it), the file then padded with zero bytes to `size`: the logical size stays that of the schema."""
    from hermes_state_common import SCHEMA_SQL

    with contextlib.closing(sqlite3.connect(path)) as database:
        database.executescript(SCHEMA_SQL)
        database.commit()
    if size is not None:
        assert size >= path.stat().st_size
        with open(path, "ab") as handle:
            handle.write(b"\0" * (size - path.stat().st_size))


def empty_store_bytes():
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        session_store(Path(folder) / "state.db")
        return (Path(folder) / "state.db").stat().st_size


SHRUNK = empty_store_bytes()  # bytes of the store after the fake optimize: its padding and side files are gone
STORE = (SHRUNK + 5000, 300, 32)  # bytes of state.db, state.db-wal and state.db-shm


def role_profile(home, name, store=STORE):
    """A profile `name` of `home` with a session store of `store` bytes (None: that file is not there; a state.db of 0
    bytes is an empty file, which SQLite reads as a store with no table)."""
    profile = home / "profiles" / name
    profile.mkdir(parents=True, exist_ok=True)
    database, *sides = store
    if database == 0:
        (profile / "state.db").write_bytes(b"")
    elif database is not None:
        session_store(profile / "state.db", database)
    for suffix, size in zip(("-wal", "-shm"), sides):
        if size is not None:
            (profile / f"state.db{suffix}").write_bytes(b"\0" * size)
    return profile


def optimized(store):
    """What the fake optimize leaves: the store without its padding (a fresh one for a store with no page yet)."""
    if store.stat().st_size < 100:
        store.unlink()
        session_store(store)
        return
    header = store.read_bytes()[:100]
    page_size = int.from_bytes(header[16:18], "big")
    os.truncate(store, (65536 if page_size == 1 else page_size) * int.from_bytes(header[28:32], "big"))


class Sessions:
    """The fake runner of `hermes sessions`: it records (profile, arguments) and the time each command is given, and
    answers "done" unless `answers` names another answer for "<profile> <command>"; an optimize that is done leaves the
    store without its padding and side files. It is also the step's fake clock: each command moves it on by `spends`
    seconds, and a command that needs its whole time or more (every command of a profile in `stuck`) moves it on by that
    time and answers "timeout", as the real runner does."""

    def __init__(self, monkeypatch, answers=None):
        self.calls, self.answers, self.timeouts = [], dict(answers or {}), []
        self.clock, self.spends, self.stuck = 0.0, 0, set()
        monkeypatch.setattr(server_cleanup, "_hermes_sessions", self)
        monkeypatch.setattr(server_cleanup, "_monotonic", lambda: self.clock)

    def __call__(self, profile_home, arguments, timeout=None):
        profile_home = Path(profile_home)
        self.calls.append((profile_home.name, list(arguments)))
        self.timeouts.append(timeout)
        if profile_home.name in self.stuck or self.spends >= timeout:
            self.clock += timeout
            return "timeout"
        self.clock += self.spends
        answer = self.answers.get(f"{profile_home.name} {arguments[0]}", "done")
        if answer == "done" and arguments[0] == "optimize":
            optimized(profile_home / "state.db")
            for side in ("state.db-wal", "state.db-shm"):
                (profile_home / side).unlink(missing_ok=True)
        return answer

    def of(self, name):
        return [arguments for profile, arguments in self.calls if profile == name]


@pytest.fixture
def roles(world, monkeypatch):
    for name in ROLES:
        role_profile(world.home, name)
    return Sessions(monkeypatch)


def both_commands(*names, cutoff=CUTOFF):
    return [(name, arguments) for name in names for arguments in (["prune", "--older-than", cutoff, "--yes"], OPTIMIZE_ARGS)]


def done_line(name, before=sum(STORE), after=SHRUNK):
    return f"Sessions of {name}: {before} bytes before, {after} bytes after the weekly prune and optimize."


def skip_line(name, reason):
    return f"Sessions of {name}: skipped, {reason}."


def session_lines(run):
    return [line for line in run.out.splitlines() if line.startswith("Sessions of ")]


def record_path(world):
    return world.home / "cron" / "server_cleanup_sessions.json"


def record_of(world):
    """The weekly step's record as saved, None when there is none."""
    path = record_path(world)
    return json.loads(path.read_text()) if path.exists() else None


def board_store(home, board):
    return home / "kanban.db" if board == "default" else home / "kanban" / "boards" / board / "kanban.db"


def add_runs(home, board, *runs):
    """Runs on `board` of `home`, each (profile, ended_at), in a store with the platform's own schema."""
    store = board_store(home, board)
    store.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(store)) as database:
        database.executescript(kanban_db.SCHEMA_SQL)
        first = database.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0]
        database.executemany(
            "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at) VALUES (?, ?, ?, ?, ?)",
            [
                (f"t_{board[:2]}{first + index:06x}", profile, "running" if ended is None else "done", 1, ended)
                for index, (profile, ended) in enumerate(runs)
            ],
        )
        database.commit()


def end_runs(home, board):
    with contextlib.closing(sqlite3.connect(board_store(home, board))) as database:
        database.execute("UPDATE task_runs SET ended_at = 100 WHERE ended_at IS NULL")
        database.commit()


def test_the_weekly_step_runs_on_the_first_eligible_hour_and_not_again_until_seven_days_have_passed(world, roles, capsys):
    first = at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    assert session_lines(first) == [done_line(name) for name in ROLES]
    assert world.events == FULL_ORDER
    assert record_of(world) == {name: ts(QUIET) for name in ROLES}
    roles.calls.clear()
    for later in (QUIET + HOUR, QUIET + 3 * DAY, QUIET + WEEK - timedelta(seconds=1)):
        assert_silent(at(world, capsys, later))
        assert roles.calls == []
    again = at(world, capsys, QUIET + WEEK)
    assert roles.calls == both_commands(*ROLES, cutoff="2026-11-16T02:00:00+00:00")
    assert session_lines(again) == [done_line(name, SHRUNK, SHRUNK) for name in ROLES]
    assert record_of(world) == {name: ts(QUIET + WEEK) for name in ROLES}


def test_a_profile_with_an_open_run_is_skipped_and_retried_next_hour_while_the_others_run(world, roles, capsys):
    add_runs(world.home, "ops", ("raphael-builder", None), ("raphael-verifier", 99))
    first = at(world, capsys, QUIET)
    assert roles.calls == both_commands("raphael-verifier")
    assert session_lines(first) == [skip_line("raphael-builder", "it has an open run"), done_line("raphael-verifier")]
    assert record_of(world) == {"raphael-verifier": ts(QUIET)}
    end_runs(world.home, "ops")
    roles.calls.clear()
    later = at(world, capsys, QUIET + HOUR)
    assert roles.calls == both_commands("raphael-builder", cutoff="2026-11-09T03:00:00+00:00")
    assert session_lines(later) == [done_line("raphael-builder")]
    assert record_of(world) == {"raphael-verifier": ts(QUIET), "raphael-builder": ts(QUIET + HOUR)}


def test_open_runs_that_cannot_be_read_skip_the_profile(world, roles, capsys):
    board_store(world.home, "ops").parent.mkdir(parents=True)
    board_store(world.home, "ops").write_bytes(b"this is not a database\n" * 10)
    run = at(world, capsys, QUIET)
    assert roles.calls == []
    assert session_lines(run) == [skip_line(name, "its open runs could not be read") for name in ROLES]
    assert not world.state.exists() and record_of(world) is None


PAUSES = {  # the platform's pause sentinel (ESTOP) -> the reason in the report
    "a release": (lambda path: path.write_text(json.dumps({"reason": "release", "release_token": "hunter2"})), "a release is draining"),
    "the owner": (lambda path: path.write_text(json.dumps({"engaged_at": None, "reason": "owner"})), "the platform is paused"),
    "an empty sentinel": (lambda path: path.write_bytes(b""), "the platform is paused"),
    "a sentinel of NUL, multibyte and broken bytes": (
        lambda path: path.write_bytes("\x00ключ-日本語 ".encode() + b"\xff\xfe"),
        "the platform is paused",
    ),
    "a release token in multibyte text": (
        lambda path: path.write_text(json.dumps({"reason": "ключ\x00日本語", "release_token": "ключ"}), encoding="utf-8"),
        "a release is draining",
    ),
    "a sentinel that cannot be read": (lambda path: path.mkdir(), "the pause state could not be read"),
}


@pytest.mark.parametrize("place", ["root", "profile"])
@pytest.mark.parametrize("pause", sorted(PAUSES))
def test_a_pause_or_a_draining_release_stops_the_whole_step_and_each_profile_shows_the_reason(
    world, roles, capsys, place, pause
):
    make, reason = PAUSES[pause]
    make((world.home if place == "root" else world.home / "profiles" / ROLES[0]) / "ESTOP")
    run = at(world, capsys, QUIET)
    assert roles.calls == []
    assert session_lines(run) == [skip_line(name, reason) for name in ROLES]
    assert "hunter2" not in run.out and world.events == FULL_ORDER
    assert not world.state.exists() and record_of(world) is None


@pytest.mark.parametrize("after", ["prune", "optimize"])
def test_a_release_that_starts_draining_during_the_step_stops_it_before_the_next_action(world, monkeypatch, capsys, after):
    for name in ROLES:
        role_profile(world.home, name)

    class Draining(Sessions):
        def __call__(self, profile_home, arguments, *timeout):
            answer = super().__call__(profile_home, arguments, *timeout)
            if arguments[0] == after:
                PAUSES["a release"][0](world.home / "ESTOP")
            return answer

    roles = Draining(monkeypatch)
    run = at(world, capsys, QUIET)
    draining = skip_line(ROLES[1], "a release is draining")
    if after == "prune":
        assert roles.calls == [(ROLES[0], PRUNE_ARGS)]
        first = f"Sessions of {ROLES[0]}: pruned, but not optimized, a release is draining."
        assert session_lines(run) == [first, draining]
        assert record_of(world) is None
    else:
        assert roles.calls == both_commands(ROLES[0])
        assert session_lines(run) == [done_line(ROLES[0]), draining]
        assert record_of(world) == {ROLES[0]: ts(QUIET)}


@pytest.mark.parametrize("zone", [timezone.utc, timezone(timedelta(hours=5, minutes=30)), timezone(-timedelta(hours=8))])
def test_prune_gets_only_the_age_filter_of_30_days_in_utc_and_no_opt_in_to_pinned_or_archived(world, roles, capsys, zone):
    at(world, capsys, QUIET.astimezone(zone))
    for name in ROLES:
        assert roles.of(name) == [PRUNE_ARGS, OPTIMIZE_ARGS]
    assert not any("--include" in argument for _, arguments in roles.calls for argument in arguments)


def test_the_arguments_given_to_prune_select_only_unpinned_sessions_older_than_30_days(world, roles, capsys):
    """The platform's own parser and filters read the exact arguments the fake runner got; the filter is then run on a
    small table, so the boundary and the pinned rows are proved without the command."""
    import argparse

    from hermes_cli.session_filters import build_prune_filters
    from hermes_cli.subcommands.sessions import build_sessions_parser
    from hermes_state_maintenance import SessionMaintenanceMixin

    at(world, capsys, QUIET)
    parser = argparse.ArgumentParser()
    build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=lambda args: 0)
    args = parser.parse_args(["sessions", *roles.of(ROLES[0])[0]])
    assert (args.include_pinned, args.include_archived, args.yes) == (False, False, True)
    cutoff = (QUIET - 30 * DAY).timestamp()
    filters = build_prune_filters(args)
    assert {key: value for key, value in filters.items() if value is not None and value is not False} == {
        "last_active_before": cutoff
    }
    where, params = SessionMaintenanceMixin._prune_filter_where(
        last_active_before=cutoff, archived=False, include_pinned=args.include_pinned
    )
    sessions = {  # id -> (last activity, pinned)
        "older by one second": (cutoff - 1, 0),
        "exactly 30 days old": (cutoff, 0),
        "younger": (cutoff + 1, 0),
        "pinned and a year old": (cutoff - 365 * 86400, 1),
    }
    from hermes_state_common import SCHEMA_SQL

    with contextlib.closing(sqlite3.connect(":memory:")) as database:
        database.executescript(SCHEMA_SQL)  # the platform's own session store schema
        for name, (active, pinned) in sessions.items():
            database.execute(
                "INSERT INTO sessions (id, source, started_at, ended_at, pinned) VALUES (?, 'cli', ?, ?, ?)",
                (name, active - 10, active, pinned),
            )
            database.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', 'hi', ?)", (name, active)
            )
        chosen = {row[0] for row in database.execute(f"SELECT s.id FROM sessions s WHERE {where}", params)}
    assert chosen == {"older by one second"}


@pytest.mark.parametrize("how", ["leaves pinned rows in", "raises"])
def test_a_prune_that_cannot_be_confirmed_to_keep_pinned_sessions_is_not_run_and_the_step_stops(
    world, roles, capsys, monkeypatch, how
):
    import hermes_state_maintenance

    def where(**filters):
        if how == "raises":
            raise RuntimeError("no filter")
        return "s.ended_at IS NOT NULL", []

    monkeypatch.setattr(hermes_state_maintenance.SessionMaintenanceMixin, "_prune_filter_where", staticmethod(where))
    run = at(world, capsys, QUIET)
    assert roles.calls == []
    assert session_lines(run) == [NOT_CONFIRMED.format(name) for name in ROLES]
    assert not world.state.exists() and record_of(world) is None


SESSION_FAILURES = {  # the answer of the fake runner -> (calls of the builder, its report line)
    "raphael-builder prune failed": (["prune"], "Sessions of raphael-builder: prune failed, so it was not optimized."),
    "raphael-builder prune timeout": (["prune"], "Sessions of raphael-builder: prune timed out, so it was not optimized."),
    "raphael-builder optimize failed": (["prune", "optimize"], "Sessions of raphael-builder: pruned, but optimize failed."),
    "raphael-builder optimize timeout": (["prune", "optimize"], "Sessions of raphael-builder: pruned, but optimize timed out."),
}


@pytest.mark.parametrize("failure", sorted(SESSION_FAILURES))
def test_optimize_only_after_a_successful_prune_and_a_failure_goes_on_to_the_next_profile(world, roles, capsys, failure):
    key, answer = failure.rsplit(" ", 1)
    roles.answers[key] = answer
    commands, line = SESSION_FAILURES[failure]
    run = at(world, capsys, QUIET)
    assert [arguments[0] for arguments in roles.of("raphael-builder")] == commands
    assert roles.calls[len(commands):] == both_commands("raphael-verifier")
    assert session_lines(run) == [line, done_line("raphael-verifier")]
    assert record_of(world) == {"raphael-verifier": ts(QUIET)}
    roles.answers.clear()
    roles.calls.clear()
    at(world, capsys, QUIET + HOUR)
    assert [name for name, _ in roles.calls] == ["raphael-builder", "raphael-builder"]


# --- finding 1: the prune takes the parent off every child of a session it removes, a kept child included ---


def add_sessions(profile, *sessions):
    """Ended sessions in the profile's store, each (id, last activity, pinned, parent id): no message, so the platform takes
    the start as the last activity."""
    with contextlib.closing(sqlite3.connect(profile / "state.db")) as database:
        database.executemany(
            "INSERT INTO sessions (id, source, started_at, ended_at, pinned, parent_session_id) VALUES (?, 'cli', ?, ?, ?, ?)",
            [(name, active, active + 10, pinned, parent) for name, active, pinned, parent in sessions],
        )
        database.commit()


OLD_PARENT = ("ключ-日本語\x00 old parent", CUTOFF_TS - 2 * 86400, 0, None)  # one the prune removes
KEPT_CHILDREN = {  # a child of OLD_PARENT that the prune keeps: (last activity, pinned)
    "a pinned child a year old": (CUTOFF_TS - 365 * 86400, 1),
    "a child exactly 30 days old": (CUTOFF_TS, 0),
    "a younger child": (CUTOFF_TS + 1, 0),
}


@pytest.mark.parametrize("child", sorted(KEPT_CHILDREN))
def test_a_prune_that_would_rewrite_a_kept_child_of_an_old_session_is_not_run_and_the_profile_stays_due(
    world, roles, capsys, child
):
    active, pinned = KEPT_CHILDREN[child]
    profile = world.home / "profiles" / ROLES[0]
    add_sessions(profile, OLD_PARENT, ("ключ child\x00", active, pinned, OLD_PARENT[0]))
    store = (profile / "state.db").read_bytes()
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[1])
    assert session_lines(run) == [KEPT_CHILD.format(ROLES[0]), done_line(ROLES[1])]
    assert (profile / "state.db").read_bytes() == store
    assert record_of(world) == {ROLES[1]: ts(QUIET)}
    roles.calls.clear()
    # the next run, at the same moment: an hour later the child of 30 days would be older and go with its parent
    assert session_lines(at(world, capsys, QUIET)) == [KEPT_CHILD.format(ROLES[0])]
    assert roles.calls == []


def test_a_child_that_the_prune_removes_with_its_old_parent_does_not_stop_it(world, roles, capsys):
    add_sessions(world.home / "profiles" / ROLES[0], OLD_PARENT, ("old child", CUTOFF_TS - 1, 0, OLD_PARENT[0]))
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    assert session_lines(run)[1:] == [done_line(ROLES[1])]


def test_a_store_whose_sessions_cannot_be_read_is_not_pruned(world, roles, capsys):
    store = world.home / "profiles" / ROLES[0] / "state.db"
    store.write_bytes(b"this is not a database\n" * 400)
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[1])
    assert session_lines(run) == [CHILDREN_UNREAD.format(ROLES[0]), done_line(ROLES[1])]


# --- finding 2: the release's own host lock keeps a release out of its drain while the step checks and acts ---


def test_a_release_that_holds_its_lock_stops_the_whole_step_and_every_profile_stays_due(world, roles, capsys):
    lock = world.home / ".release.lock"
    with hold(lock):
        run = at(world, capsys, QUIET)
    assert roles.calls == []
    assert session_lines(run) == [skip_line(name, RELEASE_RUNNING) for name in ROLES]
    assert record_of(world) is None and lock.exists()  # the release's lock file is the release's
    lock.unlink()
    at(world, capsys, QUIET + HOUR)
    assert roles.calls == both_commands(*ROLES, cutoff="2026-11-09T03:00:00+00:00")
    assert not lock.exists()


def test_a_release_lock_that_cannot_be_opened_stops_the_whole_step(world, roles, capsys):
    (world.home / ".release.lock").mkdir()  # a folder where the lock file should be: opening it fails, as root too
    run = at(world, capsys, QUIET)
    assert roles.calls == []
    assert session_lines(run) == [skip_line(name, "the release lock could not be taken") for name in ROLES]


def test_a_release_lock_that_fails_after_its_open_stops_the_whole_step_and_is_left_in_place(
    world, roles, capsys, monkeypatch
):
    lock = world.home / ".release.lock"

    def failing(fd, operation):
        if lock.exists() and os.path.samestat(os.fstat(fd), os.stat(lock)):
            raise OSError(errno.ENOLCK, "no locks available")
        return _FLOCK(fd, operation)

    monkeypatch.setattr(fcntl, "flock", failing)
    run = at(world, capsys, QUIET)
    assert roles.calls == []
    assert session_lines(run) == [skip_line(name, "the release lock could not be taken") for name in ROLES]
    assert lock.exists()  # a lock the step did not get is not its own to remove


def test_a_release_lock_file_that_an_ended_release_left_behind_is_taken_and_removed(world, roles, capsys):
    lock = world.home / ".release.lock"
    lock.write_bytes("\x00ключ-日本語".encode() + b"\xff")  # no one holds it; its bytes are never read
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    assert session_lines(run) == [done_line(name) for name in ROLES]
    assert not lock.exists()


def test_a_release_that_publishes_its_drain_during_the_board_scan_is_seen_by_the_last_check_before_the_prune(
    world, roles, capsys, monkeypatch
):
    scan = server_cleanup._open_runs

    def scan_while_a_release_starts(home, profile):
        found = scan(home, profile)
        PAUSES["a release"][0](world.home / "ESTOP")
        return found

    monkeypatch.setattr(server_cleanup, "_open_runs", scan_while_a_release_starts)
    run = at(world, capsys, QUIET)
    assert roles.calls == []
    assert session_lines(run) == [skip_line(name, "a release is draining") for name in ROLES]


@pytest.mark.parametrize("command", ["prune", "optimize"])
def test_a_release_that_starts_during_a_session_command_is_refused_before_its_drain(world, monkeypatch, capsys, command):
    for name in ROLES:
        role_profile(world.home, name)
    tries = []

    class Release(Sessions):
        def __call__(self, profile_home, arguments, *timeout):
            if arguments[0] == command:
                ran = []
                code = release_cmd._locked(lambda batch: ran.append(batch) or 0, 7)  # the release's own run lock
                tries.append((code, ran))
            return super().__call__(profile_home, arguments, *timeout)

    roles = Release(monkeypatch)
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    assert len(tries) == 2 and all(code != 0 and ran == [] for code, ran in tries)
    assert session_lines(run) == [done_line(name) for name in ROLES]
    assert release_cmd._locked(lambda batch: 0, 7) == 0  # and after the step the release runs
    assert not (world.home / ".release.lock").exists()


# --- finding 3: no hold of a profile's runs (the owner's decision of 2026-12-18, a brief overlap accepted); its open
# runs are checked again right before the prune and right before the optimize, and the step acts only in quiet hours ---


def test_a_run_admitted_after_the_board_scan_is_seen_before_the_prune(world, roles, capsys, monkeypatch):
    scan = server_cleanup._open_runs
    scans = []

    def scan_then_admit(home, profile):
        found = scan(home, profile)
        scans.append(profile)
        if scans == [ROLES[0]]:
            add_runs(world.home, "ops", (ROLES[0], None))  # the dispatcher admits a run right after the first scan
        return found

    monkeypatch.setattr(server_cleanup, "_open_runs", scan_then_admit)
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[1])
    assert session_lines(run) == [skip_line(ROLES[0], "it has an open run"), done_line(ROLES[1])]
    assert record_of(world) == {ROLES[1]: ts(QUIET)}
    end_runs(world.home, "ops")
    roles.calls.clear()
    # its files as they are now: the read-only check of its sessions before the last check of its runs grew a side file
    before = sum(path.stat().st_size for path in (world.home / "profiles" / ROLES[0]).glob("state.db*"))
    later = at(world, capsys, QUIET + HOUR)  # 03:00 UTC, the next hourly run inside the quiet hours
    assert roles.calls == both_commands(ROLES[0], cutoff="2026-11-09T03:00:00+00:00")
    assert session_lines(later) == [done_line(ROLES[0], before)]
    assert record_of(world) == {ROLES[1]: ts(QUIET), ROLES[0]: ts(QUIET + HOUR)}


def test_a_run_that_opens_between_the_prune_and_the_optimize_stops_the_optimize_and_the_profile_stays_due(
    world, monkeypatch, capsys
):
    for name in ROLES:
        role_profile(world.home, name)
    opened = []

    class Admitting(Sessions):
        def __call__(self, profile_home, arguments, *timeout):
            answer = super().__call__(profile_home, arguments, *timeout)
            if arguments[0] == "prune" and Path(profile_home).name == ROLES[0] and not opened:
                add_runs(world.home, "ops", (ROLES[0], None))  # once, right after the first prune
                opened.append(ROLES[0])
            return answer

    roles = Admitting(monkeypatch)
    first = QUIET - HOUR  # 01:00 UTC: this test's three hourly runs stay inside the quiet hours
    run = at(world, capsys, first)
    cutoff = "2026-11-09T01:00:00+00:00"
    assert roles.calls == [(ROLES[0], PRUNE_ARGS[:2] + [cutoff, "--yes"]), *both_commands(ROLES[1], cutoff=cutoff)]
    assert session_lines(run) == [
        f"Sessions of {ROLES[0]}: pruned, but not optimized, it has an open run.",
        done_line(ROLES[1]),
    ]
    assert record_of(world) == {ROLES[1]: ts(first)}
    roles.calls.clear()
    assert session_lines(at(world, capsys, first + HOUR)) == [skip_line(ROLES[0], "it has an open run")]
    assert roles.calls == []
    end_runs(world.home, "ops")
    before = sum(path.stat().st_size for path in (world.home / "profiles" / ROLES[0]).glob("state.db*"))
    again = at(world, capsys, first + 2 * HOUR)  # 03:00 UTC
    assert roles.calls == both_commands(ROLES[0], cutoff="2026-11-09T03:00:00+00:00")
    assert session_lines(again) == [done_line(ROLES[0], before)]
    assert record_of(world) == {ROLES[1]: ts(first), ROLES[0]: ts(first + 2 * HOUR)}


def test_with_no_hold_of_any_kind_a_due_role_with_no_open_run_is_pruned_and_then_optimized(world, roles, capsys):
    assert not hasattr(server_cleanup, "_runs_held_off") and not hasattr(server_cleanup, "_NO_RUN_HOLD")
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    assert session_lines(run) == [done_line(name) for name in ROLES]
    assert record_of(world) == {name: ts(QUIET) for name in ROLES}


def test_the_open_run_check_is_the_last_call_before_each_command(world, roles, capsys, monkeypatch):
    order = []
    for name, step in (("_pause_reason", "pause"), ("_kept_children", "children"), ("_open_runs", "runs")):
        real = getattr(server_cleanup, name)
        monkeypatch.setattr(server_cleanup, name, lambda *args, _real=real, _step=step: order.append(_step) or _real(*args))
    clock, locked = server_cleanup._monotonic, server_cleanup._release_locked

    @contextlib.contextmanager
    def release_locked(home):
        with locked(home) as refused:
            order.append("lock")
            yield refused

    monkeypatch.setattr(server_cleanup, "_monotonic", lambda: order.append("clock") or clock())
    monkeypatch.setattr(server_cleanup, "_release_locked", release_locked)
    monkeypatch.setattr(server_cleanup, "_hermes_sessions", lambda *args: order.append(args[1][0]) or roles(*args))
    at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    for _ in ROLES:  # from the release lock of each profile to its optimize
        lock = order.index("lock")
        prune = order.index("prune", lock)
        optimize = order.index("optimize", prune)
        assert order[lock + 1 : prune] == ["pause", "children", "clock", "runs"]
        assert order[prune + 1 : optimize] == ["pause", "clock", "runs"]
        del order[: optimize + 1]


# --- the owner's quiet hours of 2026-12-18: the step acts only in a run whose time in UTC is 01:00 to 03:59 ---

QUIET_EDGES = {  # the run's time in UTC -> whether the weekly step acts
    "00:59": (datetime(2026, 12, 9, 0, 59, tzinfo=timezone.utc), False),
    "01:00": (datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc), True),
    "03:59": (datetime(2026, 12, 9, 3, 59, tzinfo=timezone.utc), True),
    "04:00": (datetime(2026, 12, 9, 4, 0, tzinfo=timezone.utc), False),
    "14:00": (NOW, False),
}
TOUCHED = (  # what the step reads or takes: the profiles, its record, the boards, the stores, the release lock
    "_role_profiles",
    "_read_record",
    "_open_runs",
    "_store_bytes",
    "_pause_reason",
    "_kept_children",
    "_release_locked",
    "_scheduler_allowance",
)


@pytest.mark.parametrize("case", sorted(QUIET_EDGES))
def test_outside_the_quiet_hours_the_step_reads_nothing_and_does_nothing_whatever_is_due(
    world, roles, capsys, monkeypatch, case
):
    moment, acts = QUIET_EDGES[case]
    touched = []
    for name in TOUCHED:
        real = getattr(server_cleanup, name)
        monkeypatch.setattr(server_cleanup, name, lambda *args, _real=real, _name=name: touched.append(_name) or _real(*args))
    before = tree(world.home / "profiles")
    run = at(world, capsys, moment)
    assert world.events == FULL_ORDER
    if acts:
        assert roles.calls == both_commands(*ROLES, cutoff=(moment - 30 * DAY).isoformat())
        assert session_lines(run) == [done_line(name) for name in ROLES]
        assert record_of(world) == {name: ts(moment) for name in ROLES}
        assert set(touched) == set(TOUCHED)
    else:
        assert_silent(run)
        assert roles.calls == [] and touched == []
        assert record_of(world) is None and not (world.home / ".release.lock").exists()
        assert tree(world.home / "profiles") == before


ZONED = {  # a run's time in another zone -> (its time in UTC, whether the step acts)
    "Europe/Vienna 03:30 in winter": (("Europe/Vienna", 2026, 12, 9, 3, 30), "2026-12-09T02:30:00+00:00", True),
    "Europe/Vienna 05:00 in winter": (("Europe/Vienna", 2026, 12, 9, 5, 0), "2026-12-09T04:00:00+00:00", False),
    "America/New_York 21:30 the evening before": (("America/New_York", 2026, 12, 8, 21, 30), "2026-12-09T02:30:00+00:00", True),
}


@pytest.mark.parametrize("case", sorted(ZONED))
def test_a_time_in_another_zone_is_judged_by_its_hour_in_utc(world, roles, capsys, case):
    from zoneinfo import ZoneInfo

    (zone, *fields), utc, acts = ZONED[case]
    moment = datetime(*fields, tzinfo=ZoneInfo(zone))
    assert moment.astimezone(timezone.utc).isoformat() == utc
    run = at(world, capsys, moment)
    if acts:
        assert roles.calls == both_commands(*ROLES, cutoff="2026-11-09T02:30:00+00:00")
        assert session_lines(run) == [done_line(name) for name in ROLES]
    else:
        assert_silent(run)
        assert roles.calls == [] and record_of(world) is None


@pytest.mark.parametrize("acts", [True, False])
def test_without_a_time_given_the_step_judges_the_clock_of_the_run(world, roles, capsys, monkeypatch, acts):
    moment = QUIET if acts else NOW

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.astimezone(tz)

    monkeypatch.setattr(server_cleanup, "datetime", Clock)
    world.fresh()
    run = go(capsys, now=None)
    assert roles.calls == (both_commands(*ROLES) if acts else [])
    assert session_lines(run) == ([done_line(name) for name in ROLES] if acts else [])


def test_the_weekly_gate_counts_seven_days_from_completion_over_the_quiet_hours_of_each_night(world, roles, capsys):
    roles.spends = 60  # each command takes a minute on the step's clock
    first = at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    assert session_lines(first) == [done_line(name) for name in ROLES]
    assert record_of(world) == {ROLES[0]: ts(QUIET) + 120, ROLES[1]: ts(QUIET) + 240}
    roles.calls.clear()
    nights = [QUIET + HOUR] + [QUIET.replace(hour=hour) + night * DAY for night in range(1, 8) for hour in (1, 2, 3)]
    for moment in nights[: nights.index(QUIET + WEEK + HOUR)]:  # up to 02:00 seven days on, before 02:02 and 02:04
        assert_silent(at(world, capsys, moment))
    assert roles.calls == []
    again = at(world, capsys, QUIET + WEEK + HOUR)  # 03:00 UTC, the first quiet-hour run once 7 days have passed
    assert roles.calls == both_commands(*ROLES, cutoff="2026-11-16T03:00:00+00:00")
    assert session_lines(again) == [done_line(name, SHRUNK, SHRUNK) for name in ROLES]
    assert record_of(world) == {ROLES[0]: ts(QUIET + WEEK + HOUR) + 120, ROLES[1]: ts(QUIET + WEEK + HOUR) + 240}


def test_a_record_the_previous_version_wrote_outside_the_quiet_hours_counts_seven_days_from_its_time(
    world, roles, capsys
):
    done = NOW - WEEK  # 2026-12-02 14:00 UTC: the previous version acted at any hour
    record_path(world).write_text(json.dumps({name: ts(done) for name in ROLES}))
    assert_silent(at(world, capsys, QUIET))  # 6.5 days after it
    assert_silent(at(world, capsys, NOW))  # 7 days after it, outside the quiet hours
    assert roles.calls == []
    run = at(world, capsys, QUIET + 23 * HOUR)  # 2026-12-10 01:00 UTC
    assert roles.calls == both_commands(*ROLES, cutoff="2026-11-10T01:00:00+00:00")
    assert session_lines(run) == [done_line(name) for name in ROLES]
    assert record_of(world) == {name: ts(QUIET + 23 * HOUR) for name in ROLES}


# --- finding 4: only the profiles of the platform's role inventory ---


def test_only_profiles_of_the_platforms_role_inventory_get_the_step(world, monkeypatch, capsys):
    role_profile(world.home, "raphael-designer")  # a role of the inventory beside the two usual ones
    role_profile(world.home, "work")  # an ordinary named profile with a store of its own
    role_profile(world.home, "raphael-tester")  # named like a role, but no role of the inventory
    others = {name: tree(world.home / "profiles" / name) for name in ("work", "raphael-tester")}
    roles = Sessions(monkeypatch)
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands("raphael-designer")
    assert session_lines(run) == [done_line("raphael-designer")]
    assert {name: tree(world.home / "profiles" / name) for name in others} == others
    assert record_of(world) == {"raphael-designer": ts(QUIET)}


@pytest.mark.parametrize("inventory", ["not a mapping", "missing"])
def test_a_role_inventory_that_cannot_be_read_gives_one_line_and_no_command(world, roles, capsys, monkeypatch, inventory):
    if inventory == "missing":
        monkeypatch.delattr(release_cmd, "_ROLE_NAMES")
    else:
        monkeypatch.setattr(release_cmd, "_ROLE_NAMES", list(ROLES))
    run = at(world, capsys, QUIET)
    assert roles.calls == [] and world.events == FULL_ORDER
    assert session_lines(run) == ["Sessions of the role profiles: skipped, the role profiles could not be listed."]


def test_an_empty_role_inventory_leaves_every_profile_alone_and_the_run_silent(world, roles, capsys, monkeypatch):
    monkeypatch.setattr(release_cmd, "_ROLE_NAMES", {})
    assert_silent(at(world, capsys, QUIET))
    assert roles.calls == []


# --- finding 5: the record is the time each profile's optimize completed ---


def test_the_record_holds_when_each_optimize_completed_and_the_next_run_waits_seven_days_from_it(world, roles, capsys):
    roles.spends = 60  # each command takes a minute on the step's clock
    at(world, capsys, QUIET)
    assert record_of(world) == {ROLES[0]: ts(QUIET) + 120, ROLES[1]: ts(QUIET) + 240}
    roles.calls.clear()
    assert_silent(at(world, capsys, QUIET + WEEK))
    assert_silent(at(world, capsys, QUIET + WEEK + timedelta(seconds=119)))
    assert roles.calls == []
    at(world, capsys, QUIET + WEEK + timedelta(seconds=120))
    assert roles.calls == both_commands(ROLES[0], cutoff="2026-11-16T02:02:00+00:00")
    roles.calls.clear()
    at(world, capsys, QUIET + WEEK + timedelta(seconds=240))
    assert roles.calls == both_commands(ROLES[1], cutoff="2026-11-16T02:04:00+00:00")


# --- findings 6 and 7: each profile's share of the time, inside what the scheduler allows the run ---


def test_a_profile_whose_commands_run_out_their_time_every_hour_never_starves_the_others(world, roles, capsys):
    role_profile(world.home, "raphael-planner")
    roles.stuck.add("raphael-builder")  # each of its commands runs until it is stopped
    roles.answers["raphael-planner prune"] = "failed"  # so that it is due again in the next hour
    first = at(world, capsys, QUIET - HOUR)  # 01:00 UTC: the three hourly runs stay inside the quiet hours
    assert roles.timeouts == [600, 600, 1200, 1200]
    assert session_lines(first) == [
        "Sessions of raphael-builder: prune timed out, so it was not optimized.",
        "Sessions of raphael-planner: prune failed, so it was not optimized.",
        done_line("raphael-verifier"),
    ]
    roles.answers.clear()
    roles.calls.clear()
    roles.timeouts.clear()
    # its files as they are now: the read-only check of its sessions in the first hour has its side file grown
    planner = sum(path.stat().st_size for path in (world.home / "profiles" / "raphael-planner").glob("state.db*"))
    second = at(world, capsys, QUIET)
    assert roles.calls == [
        ("raphael-builder", PRUNE_ARGS[:2] + ["2026-11-09T02:00:00+00:00", "--yes"]),
        *both_commands("raphael-planner", cutoff="2026-11-09T02:00:00+00:00"),
    ]
    assert roles.timeouts == [900, 900, 900]
    assert session_lines(second)[1] == done_line("raphael-planner", planner)
    roles.timeouts.clear()
    at(world, capsys, QUIET + HOUR)
    assert roles.timeouts == [1800]


ALLOWANCES = {  # the scheduler's allowance as set -> (variable, config value, the step's time in seconds)
    "the default": (None, None, 1800),
    "a variable of 8 seconds": ("8", None, 0),
    "a variable of 15 seconds, the reserve alone": ("15", None, 0),
    "a variable of 100 seconds": ("100", None, 85),
    "a variable with a fraction": (" 100.9 ", None, 85),
    "a variable in full-width digits": ("１００", None, 85),
    "a variable of zero": ("0", 100, 85),
    "a negative variable": ("-5", 100, 85),
    "an empty variable": ("", 100, 85),
    "a variable that is no number": ("ключ日", 100, 85),
    "a config of 100 seconds": (None, 100, 85),
    "a config of zero": (None, 0, 1800),
    "a negative config": (None, -100, 1800),
    "a config that is no number": (None, "x\\0ключ", 1800),
    "a config of NUL and multibyte text": (None, "\x00ключ-日本語", 1800),
    "an empty config value": (None, "", 1800),
    "a config beyond the step's half hour": (None, 7200, 1800),
}


@pytest.mark.parametrize("case", sorted(ALLOWANCES))
def test_the_step_takes_no_more_time_than_the_scheduler_allows_the_run_less_its_reserve(
    world, monkeypatch, capsys, case
):
    variable, configured, seconds = ALLOWANCES[case]
    if variable is None:
        monkeypatch.delenv("HERMES_CRON_SCRIPT_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("HERMES_CRON_SCRIPT_TIMEOUT", variable)
    if configured is not None:
        (world.home / "config.yaml").write_text(f"cron:\n  script_timeout_seconds: {json.dumps(configured)}\n")
    role_profile(world.home, ROLES[0])
    roles = Sessions(monkeypatch)
    run = at(world, capsys, QUIET)
    if seconds:
        assert roles.timeouts == [seconds, seconds]
        assert session_lines(run) == [done_line(ROLES[0])]
    else:
        assert roles.calls == []
        assert session_lines(run) == [skip_line(ROLES[0], NO_TIME_LEFT)]


def test_the_time_the_run_spent_before_the_step_counts_against_the_allowance(world, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_CRON_SCRIPT_TIMEOUT", "2000")
    role_profile(world.home, ROLES[0])
    roles = Sessions(monkeypatch)
    world.fresh()
    world.hooks[("worktrees", 1)] = lambda: setattr(roles, "clock", roles.clock + 1000)  # a slow worktree cleanup
    go(capsys, now=QUIET)
    assert roles.timeouts == [985, 985]


def test_an_allowance_that_cannot_be_read_skips_every_due_profile(world, roles, capsys, monkeypatch):
    from hermes_cli import config

    def broken():
        raise OSError(errno.EIO, "/secret/dir token=hunter2")

    monkeypatch.delenv("HERMES_CRON_SCRIPT_TIMEOUT", raising=False)
    monkeypatch.setattr(config, "load_config", broken)
    run = at(world, capsys, QUIET)
    assert roles.calls == [] and "hunter2" not in run.out
    assert session_lines(run) == [skip_line(name, NO_ALLOWANCE) for name in ROLES]


LAUNCHED_WITH_A_FAKE_COMMAND = '''"""Test-only: the job as the wrapper starts it, at 02:00 UTC inside the owner's quiet hours, with a fake session
command that runs until it is stopped; each command it is given goes to the log as (profile, arguments, time-out)."""
import json
import sys
import time
from datetime import datetime, timezone

sys.dont_write_bytecode = True
sys.path.insert(0, {repo!r})
from cron.scripts import server_cleanup as job  # noqa: E402


def command(profile_home, arguments, timeout):
    with open({log!r}, "a", encoding="utf-8") as log:
        log.write(json.dumps([profile_home.name, arguments, timeout]) + "\\n")
    time.sleep(timeout)
    return "timeout"


job._hermes_sessions = command
sys.exit(job.main([], now=datetime(2026, 12, 9, 2, 0, tzinfo=timezone.utc)))
'''


@pytest.mark.parametrize("allowance", [8, 21])
def test_in_the_real_scheduler_a_slow_session_command_never_costs_the_report(monkeypatch, tmp_path, pycache, allowance):
    """The scheduler's own launcher with a short allowance of the script: the fake command would run for half an hour if
    it were let, the scheduler would stop the job and its report would be lost."""
    home, log = account_in_the_scheduler(monkeypatch, tmp_path, pycache, "real", "account")
    role_profile(home, ROLES[0])
    monkeypatch.setenv("HERMES_CRON_SCRIPT_TIMEOUT", str(allowance))
    commands = tmp_path / "commands.log"
    launcher = tmp_path / "launched_with_a_fake_command.py"
    launcher.write_text(LAUNCHED_WITH_A_FAKE_COMMAND.format(repo=str(REPO), log=str(commands)), encoding="utf-8")
    wrapper = home / "scripts" / "server-cleanup.sh"
    wrapper.write_text(wrapper.read_text().replace(SCRIPT_ARGUMENT, shlex.quote(str(launcher))), encoding="utf-8")
    output, _ = run_the_cleanup_in_the_scheduler(tmp_path, pycache, home, log)
    assert "Server 2 (runner)" in output
    given = [json.loads(line) for line in commands.read_text().splitlines()] if commands.exists() else []
    assert all(timeout <= allowance - 15 for _, _, timeout in given)
    if not given:
        assert skip_line(ROLES[0], NO_TIME_LEFT) in output.splitlines()


# --- finding 8: a session line alone neither repeats nor postpones the short-room warning ---


def test_a_session_line_alone_neither_repeats_nor_postpones_the_short_room_warning(world, roles, capsys):
    add_runs(world.home, "ops", (ROLES[0], None))  # the builder stays skipped, hour after hour
    short = {"g8": [g8(-GiB), g8(-GiB)]}
    first = at(world, capsys, QUIET, **short)
    assert SHORT_WARNING in first.out
    assert session_lines(first) == [skip_line(ROLES[0], "it has an open run"), done_line(ROLES[1])]
    recorded = world.state_json()
    spoken = []
    for hour in range(1, 24):
        moment = QUIET + hour * HOUR
        later = at(world, capsys, moment, **short)
        if later.out:  # only inside the quiet hours, and then the skipped builder's line alone
            spoken.append(moment)
            assert later.out == (
                f"Server cleanup report, {moment:%Y-%m-%d %H:%M} UTC\n\n"
                f"Server 1 (platform host)\n{skip_line(ROLES[0], 'it has an open run')}\n"
            )
        else:
            assert_silent(later)
        assert world.state_json() == recorded
    assert spoken == [QUIET + HOUR, QUIET + 23 * HOUR]  # 03:00 and the next night's 01:00 UTC
    day = at(world, capsys, QUIET + 24 * HOUR, **short)
    assert SHORT_WARNING in day.out and skip_line(ROLES[0], "it has an open run") in day.out.splitlines()
    assert world.state_json() == {"g8": ts(QUIET + 24 * HOUR)}


def test_without_the_weekly_step_the_short_room_warning_keeps_its_day(world, capsys):
    short = {"g8": [g8(-GiB), g8(-GiB)]}
    assert SHORT_WARNING in at(world, capsys, QUIET, **short).out
    assert_silent(at(world, capsys, QUIET + HOUR, **short))
    assert SHORT_WARNING in at(world, capsys, QUIET + 24 * HOUR, **short).out


@pytest.mark.parametrize("case", ["recovered", "still_short"])
def test_each_profile_gets_one_line_in_the_server_1_part_and_the_rest_of_the_report_is_unchanged(world, roles, capsys, case):
    short = case == "still_short"
    world.g8 = [g8(-1_234_567_890), g8(-1_500_000_000 if short else 0)]
    world.df = [df(-3_145_728), df(-2_097_152 if short else 4_194_304)]
    world.prune = [prune_ok(5_000_000, 11_000_000)]
    world.cleanup = [
        result(
            removed=[Removed("t_aaaa1111", 1_500_000_000), Removed("t_bbbb2222", UNKNOWN)],
            kept=[Kept("t_cccc3333", "unsaved changes"), Kept("t_dddd4444", "not finished")],
            refused=[Refused("t_eeee5555", "is a symbolic link")],
        )
    ]
    run = go(capsys, now=QUIET)
    lines = "".join(done_line(name) + "\n" for name in ROLES)
    title = "Server cleanup report, 2026-12-09 02:00 UTC\n"  # the quiet hour's, in place of the golden report's 14:00
    golden = GOLDEN[case].replace("Server cleanup report, 2026-12-09 14:00 UTC\n", title, 1)
    assert run.out == golden.replace(WORKTREE_LINES, WORKTREE_LINES + lines)
    assert (run.code, run.err, world.events) == (0, "", FULL_ORDER)


def test_store_sizes_are_measured_before_the_prune_and_after_the_optimize(world, monkeypatch, capsys):
    """Before: the files as they were before the step read them (its read-only check of a store's sessions may add the
    side file of SQLite). After: the files as the optimize left them."""
    role_profile(world.home, "raphael-builder", (SHRUNK + 7000, None, None))
    role_profile(world.home, "raphael-verifier", (SHRUNK + 4096, 8192, None))
    seen = []

    class Measuring(Sessions):
        def __call__(self, profile_home, arguments, *timeout):
            answer = super().__call__(profile_home, arguments, *timeout)
            seen.append((arguments[0], sum(f.stat().st_size for f in Path(profile_home).glob("state.db*"))))
            return answer

    Measuring(monkeypatch)
    run = at(world, capsys, QUIET)
    builder, verifier = SHRUNK + 7000, SHRUNK + 4096 + 8192
    assert [command for command, _ in seen] == ["prune", "optimize", "prune", "optimize"]
    assert seen[1] == seen[3] == ("optimize", SHRUNK)
    assert session_lines(run) == [done_line("raphael-builder", builder), done_line("raphael-verifier", verifier)]


def test_an_empty_store_is_still_pruned_and_reported_with_zero_bytes_before(world, monkeypatch, capsys):
    role_profile(world.home, ROLES[0], (0, None, None))
    roles = Sessions(monkeypatch)
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[0])
    assert session_lines(run) == [done_line(ROLES[0], 0)]


def test_role_profiles_that_cannot_be_listed_give_one_line_and_no_command(world, monkeypatch, capsys):
    roles = Sessions(monkeypatch)
    (world.home / "profiles").write_bytes(b"\0")  # a file where the profiles folder should be: listing it raises
    run = at(world, capsys, QUIET)
    assert roles.calls == [] and world.events == FULL_ORDER
    assert session_lines(run) == ["Sessions of the role profiles: skipped, the role profiles could not be listed."]
    assert not world.state.exists() and record_of(world) is None


def test_a_store_size_that_cannot_be_read_skips_the_profile(world, roles, capsys):
    wal = world.home / "profiles" / ROLES[0] / "state.db-wal"
    wal.unlink()
    wal.symlink_to(wal)  # a link to itself: reading its size fails, as root too
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[1])
    assert session_lines(run) == [skip_line(ROLES[0], "its store size could not be read"), done_line(ROLES[1])]


@pytest.mark.parametrize("layout", ["no profiles folder", "an empty profiles folder", "no role profile"])
def test_with_nothing_for_the_weekly_step_the_run_stays_silent_and_calls_nothing(world, monkeypatch, capsys, layout):
    from hermes_constants import mark_named_profile_deleted

    roles = Sessions(monkeypatch)
    profiles = world.home / "profiles"
    if layout == "an empty profiles folder":
        profiles.mkdir()
    elif layout == "no role profile":
        for name in ("default", "Upper", "ключ-日本語", ".hidden", "-dash", "a" * 65, "work", "raphael-planner"):
            role_profile(world.home, name)
        mark_named_profile_deleted(profiles / "raphael-planner")  # a role whose profile was deleted
        (profiles / "raphael-designer").write_bytes(b"\0" * 10)  # a file named like a role
    assert_silent(at(world, capsys, QUIET))
    assert roles.calls == [] and not world.state.exists() and record_of(world) is None


# --- finding 10: a due role without a store gets its line ---


@pytest.mark.parametrize("left", ["nothing", "only the side files", "a dangling link"])
def test_a_due_role_without_a_store_gets_one_line_no_command_and_stays_due(world, monkeypatch, capsys, left):
    profile = role_profile(world.home, ROLES[0], (None, 300 if left == "only the side files" else None, 32))
    if left == "a dangling link":
        (profile / "state.db").symlink_to(profile / "gone.db")
    role_profile(world.home, ROLES[1])
    roles = Sessions(monkeypatch)
    run = at(world, capsys, QUIET)
    expected = CHILDREN_UNREAD.format(ROLES[0]) if left == "a dangling link" else skip_line(ROLES[0], NO_STORE)
    assert roles.calls == both_commands(ROLES[1])
    assert session_lines(run) == [expected, done_line(ROLES[1])]
    assert record_of(world) == {ROLES[1]: ts(QUIET)}
    assert session_lines(at(world, capsys, QUIET + HOUR)) == [expected]
    assert roles.calls == both_commands(ROLES[1])


def test_the_record_of_a_profile_that_is_gone_is_dropped(world, roles, capsys):
    record_path(world).write_text(json.dumps({"raphael-gone": ts(QUIET - HOUR), ROLES[0]: ts(QUIET - HOUR)}))
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[1])
    assert session_lines(run) == [done_line(ROLES[1])]
    assert record_of(world) == {ROLES[0]: ts(QUIET - HOUR), ROLES[1]: ts(QUIET)}


# --- finding 9: the record is a file of its own; the report state stays as the previous version reads it ---

PREVIOUS_STATE = {"g8": ts(QUIET - HOUR)}  # what the previous version leaves: a short G8 room reported an hour ago
STILL_SHORT = {"g8": [g8(-GiB), g8(-GiB)]}  # and the room is still short, so that state stays as it is
RECORDS = {  # the record file as found (None: no file; bytes: as they are) -> whether the step may act this hour
    "none, as the previous version leaves it": (None, True),
    "an empty file": (b"", False),
    "an empty record": ({}, True),
    "a zero time": ({ROLES[0]: 0, ROLES[1]: 0}, True),
    "a name with multibyte letters and a NUL": ({"ключ-日本語\x00": ts(QUIET - HOUR)}, True),
    "bytes of NUL and multibyte text": ("\x00ключ-日本語".encode() + b"\xff", False),
    "a negative time": ({ROLES[0]: -1}, False),
    "a time after now": ({ROLES[0]: ts(QUIET) + 1}, False),
    "a time that is no number": ({ROLES[0]: "2026-12-09"}, False),
    "a time that is true": ({ROLES[0]: True}, False),
    "a time that is not a number at all": (b'{"raphael-builder": NaN}', False),
    "a record that is a list": ([ROLES[0]], False),
    "a record longer than its limit": ({f"raphael-{index}": 1 for index in range(5000)}, False),
}


@pytest.mark.parametrize("case", sorted(RECORDS))
def test_the_record_as_found_decides_whether_the_step_acts_and_never_the_short_room_state(world, roles, capsys, case):
    found, acts = RECORDS[case]
    world.state.write_text(json.dumps(PREVIOUS_STATE))
    if isinstance(found, bytes):
        record_path(world).write_bytes(found)
    elif found is not None:
        record_path(world).write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    run = at(world, capsys, QUIET, **STILL_SHORT)
    assert STATE_LINE not in run.out and SHORT_WARNING not in run.out and world.state_json() == PREVIOUS_STATE
    if acts:
        assert roles.calls == both_commands(*ROLES)
        assert session_lines(run) == [done_line(name) for name in ROLES]
        assert record_of(world) == {name: ts(QUIET) for name in ROLES}
    else:
        assert roles.calls == []
        assert session_lines(run) == [skip_line(name, RECORD_UNREAD) for name in ROLES]
        assert record_of(world) == {}  # put right, so that the next hour may act
        at(world, capsys, QUIET + HOUR, **STILL_SHORT)
        assert roles.calls == both_commands(*ROLES, cutoff="2026-11-09T03:00:00+00:00")
        assert world.state_json() == PREVIOUS_STATE


def test_a_report_state_whose_read_raises_gives_the_state_line_and_the_step_still_runs(world, roles, capsys):
    world.state.mkdir(parents=True)  # a folder where the state file should be: reading it raises, as root too
    run = at(world, capsys, QUIET)
    assert STATE_LINE in run.out and SAVE_LINE not in run.out
    assert roles.calls == both_commands(*ROLES)
    assert session_lines(run) == [done_line(name) for name in ROLES]


def test_a_record_whose_read_raises_skips_every_due_profile_and_leaves_the_report_state_alone(world, roles, capsys):
    record_path(world).mkdir()  # a folder where the record should be: reading it raises, as root too
    run = at(world, capsys, QUIET)
    assert STATE_LINE not in run.out
    assert roles.calls == []
    assert session_lines(run) == [skip_line(name, RECORD_UNREAD) for name in ROLES] + [SAVE_LINE]
    assert not world.state.exists() and list(world.state.parent.glob("*.tmp")) == []


def test_a_record_that_cannot_be_written_after_its_open_gives_its_own_line_and_not_the_state_line(
    world, roles, capsys, monkeypatch
):
    def fsync(fd):
        raise OSError(errno.EIO, "no room")

    monkeypatch.setattr(server_cleanup.os, "fsync", fsync)
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(*ROLES)
    assert session_lines(run)[-1] == SAVE_LINE and STATE_LINE not in run.out
    assert record_of(world) is None and list(world.state.parent.glob("*.tmp")) == []


PREVIOUS_READER = '''def _read_state(path: Path, now_ts: float) -> tuple[dict[str, float], bool]:
    """The report time recorded for each short target, and whether the record could not be used."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(_STATE_MAX_BYTES + 1)
    except FileNotFoundError:
        return {}, False
    except OSError:
        return {}, True
    try:
        if len(raw) > _STATE_MAX_BYTES:
            raise ValueError("too long")
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return {}, True
    if (
        not isinstance(data, dict)
        or not set(data) <= set(_TARGETS)
        or any(type(stamp) not in (int, float) or not 0 <= stamp <= now_ts for stamp in data.values())
    ):
        return {}, True
    return data, False
'''  # the report-state reader of the version before the weekly step, as it was


def test_after_a_weekly_run_the_previous_versions_reader_takes_the_state_and_keeps_its_cooldown(world, roles, capsys):
    at(world, capsys, QUIET, g8=[g8(-GiB), g8(-GiB)])
    assert record_of(world) == {name: ts(QUIET) for name in ROLES}
    previous = dict(vars(server_cleanup))
    exec(PREVIOUS_READER, previous)
    assert previous["_read_state"](world.state, ts(QUIET + HOUR)) == ({"g8": ts(QUIET)}, False)
    roles.calls.clear()
    assert_silent(at(world, capsys, QUIET + HOUR, g8=[g8(-GiB), g8(-GiB)]))  # the cooldown holds
    assert roles.calls == []


def test_a_report_state_with_the_rejected_candidates_record_inside_is_read_as_the_previous_version_reads_it(
    world, roles, capsys
):
    world.state.write_text(json.dumps({"docker": ts(QUIET - HOUR), "sessions": {ROLES[0]: ts(QUIET - HOUR)}}))
    run = at(world, capsys, QUIET)
    assert STATE_LINE in run.out
    assert roles.calls == both_commands(*ROLES)
    assert_silent(at(world, capsys, QUIET + HOUR))


def test_a_failure_inside_the_step_changes_no_other_step(world, roles, capsys, monkeypatch):
    def broken(*args):
        raise RuntimeError("/secret/dir token=hunter2")

    monkeypatch.setattr(server_cleanup, "_store_bytes", broken)
    world.cleanup = [result(removed=[Removed("t_aaaa1111", 1_500_000_000)])]
    run = go(capsys, now=QUIET)
    assert (run.code, run.err, world.events) == (0, "", FULL_ORDER)
    assert session_lines(run) == [STEP_FAILED_LINE]
    assert "hunter2" not in run.out and "Worktrees: removed 1" in run.out
    assert roles.calls == []


RUNNER_ANSWERS = {  # what subprocess.run gives -> the answer of the runner
    "status 0": (lambda argv: subprocess.CompletedProcess(argv, 0, b"Optimized 1 FTS index(es).\n", b""), "done"),
    "status 0 with an error line": (
        lambda argv: subprocess.CompletedProcess(argv, 0, b"Optimizing\nError: optimization failed: x\n", b""),
        "failed",
    ),
    "status 1": (lambda argv: subprocess.CompletedProcess(argv, 1, b"", b"Error: no store\n"), "failed"),
    "a timeout": (lambda argv: (_ for _ in ()).throw(subprocess.TimeoutExpired(argv, 1)), "timeout"),
    "an error to start": (lambda argv: (_ for _ in ()).throw(OSError(errno.ENOENT, "no python")), "failed"),
    "status 0 with output that is no text": (
        lambda argv: subprocess.CompletedProcess(argv, 0, b"\xff\xfe\x00" + "ключ\n".encode(), "\x00日本語".encode()),
        "done",
    ),
}


@pytest.mark.parametrize("answer", sorted(RUNNER_ANSWERS))
def test_the_runner_runs_the_platforms_sessions_command_for_that_profile_only(monkeypatch, tmp_path, answer):
    make, expected = RUNNER_ANSWERS[answer]
    seen = []

    def run(argv, **kwargs):
        seen.append((argv, kwargs))
        return make(argv)

    monkeypatch.setattr(subprocess, "run", run)
    profile = tmp_path / "account" / ".hermes" / "profiles" / "raphael-verifier"
    assert server_cleanup._hermes_sessions(profile, OPTIMIZE_ARGS, 1234.5) == expected
    ((argv, kwargs),) = seen
    assert argv == [sys.executable, "-B", "-m", "hermes_cli.main", "sessions", "optimize"]
    assert kwargs["env"] == {**os.environ, "HERMES_HOME": str(profile)}
    assert (kwargs["stdin"], kwargs["capture_output"], kwargs["timeout"]) == (subprocess.DEVNULL, True, 1234.5)


def test_in_a_workers_environment_the_step_reaches_every_board_and_the_root_registry(world, monkeypatch, tmp_path):
    """The environment the dispatcher gives a worker: the kanban store and board pinned to the worker's own board, a task
    set, HERMES_HOME on a profile home below the root. The step still reads the root's registry of profiles and every
    board; what it does is held against a count made here from the runs written, not through the platform's paths."""
    root = world.home
    names = ("raphael-builder", "raphael-planner", "raphael-verifier")
    for name in names:
        role_profile(root, name)
    runs = {  # board -> (profile, ended_at) of each run
        "default": [("raphael-verifier", None), ("raphael-builder", 5)],
        "worker": [("raphael-builder", None)],
        "other": [("raphael-verifier", None), ("raphael-verifier", None), ("raphael-planner", 7)],
    }
    for board, board_runs in runs.items():
        add_runs(root, board, *board_runs)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(board_store(root, "worker")))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "worker")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0123abcd")
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "raphael-builder"))
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    found = dict(os.environ)
    independent = {
        name: sum(profile == name and ended is None for board_runs in runs.values() for profile, ended in board_runs)
        for name in names
    }
    assert independent == {"raphael-builder": 1, "raphael-planner": 0, "raphael-verifier": 3}
    assert {name: server_cleanup._open_runs(root, name) for name in names} == independent
    assert sorted(server_cleanup._role_profiles(root)) == sorted(entry.name for entry in (root / "profiles").iterdir())
    roles = Sessions(monkeypatch)
    lines = server_cleanup._sessions_step(root, QUIET, roles.clock)
    assert roles.calls == both_commands("raphael-planner")
    assert lines == [
        skip_line("raphael-builder", "it has an open run"),
        done_line("raphael-planner"),
        skip_line("raphael-verifier", "it has an open run"),
    ]
    assert record_of(world) == {"raphael-planner": QUIET.timestamp()}
    assert dict(os.environ) == found


# --- the open runs as each board store is found: the cases of the board read that the tests above leave out ---
# The default board keeps an open run of the builder in every case, so each count also shows that the other boards are
# still read. The counts are written out here from the runs the case writes, not taken through the platform's paths.

RUN_INSERT = "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at) VALUES (?, ?, 'running', 1, ?)"
PREVIOUS_RUNS = (  # task_runs as a board store of the previous version holds it: no worker_pid and no worker_start_time
    "CREATE TABLE task_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, profile TEXT, step_key TEXT,"
    " status TEXT NOT NULL, claim_lock TEXT, claim_expires INTEGER, max_runtime_seconds INTEGER, last_heartbeat_at"
    " INTEGER, started_at INTEGER NOT NULL, ended_at INTEGER, outcome TEXT, summary TEXT, metadata TEXT, error TEXT)"
)
NO_RUNS_TABLE = "CREATE TABLE tasks (id TEXT PRIMARY KEY, assignee TEXT, status TEXT NOT NULL)"  # a minimal legacy store


def ops_board(home, schema=None, *rows):
    """The folder of the board `ops` of `home` with its board.json, and a store of `schema` alone (None: no store,
    b"": an empty file) with `rows`, each an INSERT and its values."""
    store = board_store(home, "ops")
    store.parent.mkdir(parents=True)
    (store.parent / "board.json").write_text(json.dumps({"name": "Ops"}))
    if isinstance(schema, bytes):
        store.write_bytes(schema)
    elif schema is not None:
        with contextlib.closing(sqlite3.connect(store)) as database:
            database.execute(schema)
            for statement, values in rows:
                database.execute(statement, values)
            database.commit()


BOARD_STORES = {  # what the board `ops` holds -> the open runs of (builder, verifier) on all boards; None: not readable
    "only its board.json, no store": (lambda home: ops_board(home), (1, 0)),
    "an empty store file": (lambda home: ops_board(home, b""), None),
    "runs ended at zero and at a negative time": (lambda home: add_runs(home, "ops", (ROLES[0], 0), (ROLES[1], -5)), (1, 0)),
    "open runs of names with multibyte letters and a NUL": (
        lambda home: add_runs(home, "ops", (f"{ROLES[1]}\x00", None), ("ключ-日本語", None), (f"{ROLES[1]}\x00ключ", None)),
        (1, 0),
    ),
    "a store of the previous version": (
        lambda home: ops_board(
            home, PREVIOUS_RUNS, (RUN_INSERT, ("t_0000aaaa", ROLES[1], None)), (RUN_INSERT, ("t_0000bbbb", ROLES[0], 3))
        ),
        (1, 1),
    ),
    "a store from before the runs table": (
        lambda home: ops_board(home, NO_RUNS_TABLE, ("INSERT INTO tasks VALUES (?, ?, 'running')", ("t_0000aaaa", ROLES[1]))),
        None,
    ),
}


@pytest.mark.parametrize("case", sorted(BOARD_STORES))
def test_each_board_store_as_found_counts_its_open_runs_or_skips_every_profile_and_is_left_as_it_was(
    world, roles, capsys, case
):
    make, counts = BOARD_STORES[case]
    add_runs(world.home, "default", (ROLES[0], None))
    make(world.home)
    stores = (tree(world.home / "kanban"), board_store(world.home, "default").read_bytes())
    expected = dict(zip(ROLES, counts or (None, None)))
    assert {name: server_cleanup._open_runs(world.home, name) for name in ROLES} == expected
    run = at(world, capsys, QUIET)
    pruned = [name for name in ROLES if expected[name] == 0]
    reasons = {None: "its open runs could not be read", 1: "it has an open run"}
    assert roles.calls == both_commands(*pruned)
    assert session_lines(run) == [done_line(name) if name in pruned else skip_line(name, reasons[expected[name]]) for name in ROLES]
    assert record_of(world) == ({name: ts(QUIET) for name in pruned} or None)
    assert (tree(world.home / "kanban"), board_store(world.home, "default").read_bytes()) == stores


def test_a_session_store_from_before_the_pinned_flag_is_not_pruned_and_the_profile_stays_due(world, roles, capsys):
    """A store whose sessions have no pinned or archived column yet: the prune cannot be checked on it, so it is not
    run, and the profile is due again in the next quiet hour."""
    store = world.home / "profiles" / ROLES[0] / "state.db"
    for name in ("state.db", "state.db-wal", "state.db-shm"):
        (store.parent / name).unlink()
    with contextlib.closing(sqlite3.connect(store)) as database:
        database.executescript(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL, started_at REAL NOT NULL, ended_at REAL,"
            " parent_session_id TEXT);"
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, role TEXT, content TEXT,"
            " timestamp REAL NOT NULL);"
        )
        database.execute("INSERT INTO sessions VALUES ('old', 'cli', ?, ?, NULL)", (CUTOFF_TS - 86400, CUTOFF_TS - 86390))
        database.commit()
    kept = store.read_bytes()
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[1])
    assert session_lines(run) == [CHILDREN_UNREAD.format(ROLES[0]), done_line(ROLES[1])]
    assert store.read_bytes() == kept and record_of(world) == {ROLES[1]: ts(QUIET)}
    roles.calls.clear()
    assert session_lines(at(world, capsys, QUIET + HOUR)) == [CHILDREN_UNREAD.format(ROLES[0])]
    assert roles.calls == []


# --- points 3 and 4 of the owner's decisions of 2026-12-18, held by what a run leaves and by the platform's own command ---


def test_while_the_step_acts_no_role_is_paused_and_every_run_and_board_is_left_as_it_was(world, monkeypatch, capsys):
    for name in ROLES:
        role_profile(world.home, name)
    add_runs(world.home, "ops", (ROLES[1], None), (ROLES[0], 50))  # the verifier is at work
    boards = tree(world.home / "kanban")
    pauses = []

    class Watching(Sessions):
        def __call__(self, profile_home, arguments, *timeout):
            pauses.append(sorted(path.relative_to(world.home).as_posix() for path in world.home.rglob("ESTOP")))
            return super().__call__(profile_home, arguments, *timeout)

    roles = Watching(monkeypatch)
    run = at(world, capsys, QUIET)
    assert roles.calls == both_commands(ROLES[0])
    assert session_lines(run) == [done_line(ROLES[0]), skip_line(ROLES[1], "it has an open run")]
    assert pauses == [[], []] and list(world.home.rglob("ESTOP")) == []
    assert tree(world.home / "kanban") == boards


def test_the_platforms_own_prune_given_the_steps_arguments_keeps_pinned_sessions_and_removes_only_older_ones(
    monkeypatch, account
):
    """The step's own runner, no fake: the platform's `hermes sessions` command prunes and optimizes a store of the
    platform's schema with the arguments the step builds. Only the unpinned session older than 30 days goes."""
    monkeypatch.chdir(REPO)  # the wrapper's `cd <released checkout>`, from where the runner starts the platform
    home = account / ".hermes"
    (home / "cron").mkdir(parents=True)
    profile = home / "profiles" / ROLES[0]
    profile.mkdir(parents=True)
    session_store(profile / "state.db")
    pinned = "pinned and a year old ключ\x00"
    add_sessions(
        profile,
        (pinned, CUTOFF_TS - 365 * 86400, 1, None),
        ("older by a day", CUTOFF_TS - 86400, 0, None),
        ("exactly 30 days old", CUTOFF_TS, 0, None),
        ("younger", CUTOFF_TS + 86400, 0, None),
    )
    before = sum(os.stat(profile / name).st_size for name in ("state.db", "state.db-wal", "state.db-shm") if (profile / name).exists())
    runner, given = server_cleanup._hermes_sessions, []

    def recording(profile_home, arguments, timeout):
        given.append(list(arguments))
        return runner(profile_home, arguments, timeout)

    monkeypatch.setattr(server_cleanup, "_hermes_sessions", recording)
    lines = server_cleanup._sessions_step(home, QUIET, server_cleanup._monotonic())
    after = sum(os.stat(profile / name).st_size for name in ("state.db", "state.db-wal", "state.db-shm") if (profile / name).exists())
    assert given == [PRUNE_ARGS, OPTIMIZE_ARGS]
    assert lines == [done_line(ROLES[0], before, after)]
    with contextlib.closing(sqlite3.connect(f"file:{profile / 'state.db'}?mode=ro", uri=True)) as database:
        kept = {row[0] for row in database.execute("SELECT id FROM sessions")}
    assert kept == {pinned, "exactly 30 days old", "younger"}
