"""The hourly server cleanup job: its order, its locks, its report, its silence and its failures.

Every test uses fake time, fake room readers, fake worktree results and a fake `ssh`. The locks and the report
state are real files in the temporary home, so lock contention is real. No test contacts a server.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import runpy
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

fcntl = pytest.importorskip("fcntl")

from cron.scripts import server_cleanup  # noqa: E402
from hermes_cli import release_cmd  # noqa: E402
from hermes_cli.server_cleanup_room import DOCKER_DF_COMMAND, DOCKER_ROOM_KIB, RoomMargin  # noqa: E402
from hermes_cli.server_cleanup_worktrees import UNKNOWN, CleanupResult, Kept, Refused, Removed  # noqa: E402
from hermes_constants import get_default_hermes_root  # noqa: E402

_FLOCK = fcntl.flock
_OPEN = os.open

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
        self.home = get_default_hermes_root()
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
        self._event("worktrees")
        return self._next(self.cleanup, "worktrees")

    def _ssh(self, argv, **kwargs):
        self.ssh_calls.append((list(argv), dict(kwargs)))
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
            return subprocess.CompletedProcess(argv, item.code, item.out, item.err)
        return subprocess.CompletedProcess(argv, 0, item, "")


@pytest.fixture
def world(monkeypatch):
    built = World(monkeypatch)
    yield built
    assert built.violations == []


def go(capsys, *, now=NOW, argv=()):
    code = server_cleanup.main(list(argv), now=now)
    out, err = capsys.readouterr()
    return Run(code, out, err)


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
    "before: 5\nafter: 1234567890123456\nroom ok\n",
    "before: 5\nafter: 6\nroom short\nroom ok\n",
    "before: 5\r\nafter: 6\r\nroom short\r\n",
    "before: 1234567890123456\nafter: 6\nroom short\n",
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
    "float stamp": b'{"g8": 1.5}',
    "boolean stamp": b'{"g8": true}',
    "negative stamp": b'{"g8": -1}',
    "stamp in the future": f'{{"g8": {ts(NOW) + 1}}}'.encode(),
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


# --- review findings 1 and 2: the job as a fresh process ---
# Nothing may read the platform config or set up the platform home before the arguments and the job lock are
# checked, and the G8 setup may write nothing into the home, whatever the release settings hold.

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


def make_platform_home(tmp_path, config=VALID_CONFIG, *, backups=False, journeys=False):
    home = tmp_path / "platform"
    home.mkdir()
    (tmp_path / "user").mkdir()
    populate_home(home, config, backups=backups)
    if journeys:
        (home / "journeys").mkdir()
        (home / "journeys" / "settings").write_text(f"JOURNEY_RUNNER_SSH={ALIAS}\n", encoding="utf-8")
        (home / "journeys" / "run.lock").write_bytes(b"")
    return home


def fake_ssh(tmp_path, prune="before: 30000000\nafter: 30000000\nroom ok\n", during_prune=":"):
    """An `ssh` on PATH that logs the command it is given and answers the room read and the prune."""
    folder = tmp_path / "bin"
    folder.mkdir()
    (tmp_path / "df.reply").write_text(df(5 * 1024 * 1024), encoding="utf-8")
    (tmp_path / "prune.reply").write_text(prune, encoding="utf-8")
    log = tmp_path / "ssh.log"
    program = folder / "ssh"
    program.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$2\" >> {shlex.quote(str(log))}\n"
        'case "$2" in\n'
        f"  *prune_build_cache.sh*) {during_prune}; cat {shlex.quote(str(tmp_path / 'prune.reply'))} ;;\n"
        f"  *) cat {shlex.quote(str(tmp_path / 'df.reply'))} ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    return folder, log


def run_job(home, *argv, bindir=None, python_flags=()):
    """The job through its real file entry point, in a fresh interpreter with a minimal environment."""
    env = {
        "PATH": os.pathsep.join([*([str(bindir)] if bindir else []), "/usr/bin", "/bin"]),
        "HOME": str(home.parent / "user"),
        "HERMES_HOME": str(home),
        "PYTHONPATH": str(REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
    done = subprocess.run(
        [sys.executable, *python_flags, str(SCRIPT), *argv],
        env=env,
        cwd=home.parent,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    return Run(done.returncode, done.stdout, done.stderr)


def early_exit(tmp_path, how, config="valid", python_flags=()):
    broken = config != "valid"
    home = make_platform_home(tmp_path, UNUSABLE_CONFIGS["malformed yaml"] if broken else VALID_CONFIG, backups=broken)
    (home / "cron").mkdir()
    lock = home / "cron" / "server_cleanup.lock"
    argv, expected = EARLY_EXITS[how]
    with contextlib.ExitStack() as stack:
        if how == "job lock held":
            stack.enter_context(hold(lock))
        elif how == "job lock is a directory":
            lock.mkdir()
        before = fingerprint(home)
        run = run_job(home, *argv, python_flags=python_flags)
        after = fingerprint(home)
    return run, expected, before, after


def same_output(expected, text):
    return expected.fullmatch(text) is not None if isinstance(expected, re.Pattern) else expected == text


@pytest.mark.parametrize("config", ["valid", "unreadable"])
@pytest.mark.parametrize("how", sorted(EARLY_EXITS))
def test_early_exits_leave_the_home_byte_for_byte_unchanged(tmp_path, how, config):
    run, (code, out, err), before, after = early_exit(tmp_path, how, config)
    assert after == before
    assert run.code == code and run.err == err and same_output(out, run.out)
    assert not any(part in run.out + run.err for part in POISON_PARTS[:4])


@pytest.mark.parametrize("how", sorted(EARLY_EXITS))
def test_early_exits_do_not_load_the_platform_config(tmp_path, how):
    run, (code, out, _), _, _ = early_exit(tmp_path, how, python_flags=("-X", "importtime"))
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



# --- review finding 5: a met reading before or after the prune resets the old short record ---
# Zero spare meets the target. An unreadable reading alone proves nothing. Each target has its own record.

OLD = NOW - 5 * HOUR
PREVIOUS_RECORD = b'{"docker": 1796824800, "g8": 1796824800}'
RESET_TABLE = {
    # (reading before, reading after): (the short section is reported, what the record holds afterwards)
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
    ("short", "unreadable"): (False, "old"),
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
    assert world.state.read_bytes() == f'{{"docker": {ts(later)}, "g8": {ts(later)}}}'.encode("ascii")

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
