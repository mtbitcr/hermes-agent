"""Tests for scripts/journeys/prune_build_cache.sh (card t_f55f0d11).

The script runs against stand-ins for docker, df and flock that sit first on PATH in the folder of the
harness class Host (the fake Server 2). The harness fake docker refuses info, ps, builder and image, so this
file writes its own stand-ins after the Host is built. They answer from a scripted scenario, record every
docker and df call in the harness format (a start line and an end line of calls.jsonl) and add to the start
line the key lock_held: true when a fresh open of the platform build lock cannot take the lock at that
moment. The stand-in of flock writes its record to a file of its own (flock.log), so the call sequences of
calls.jsonl hold only docker and df; it runs the real flock except in the scenario mode error. The tools rm,
ln, mv, mktemp, unlink and rmdir have stand-ins that record each call as unlisted in calls.jsonl and answer 97:
the script makes none of these calls, so a removing call of any kind fails the call record. No real docker
runs and no server is touched: every run gets a TMPDIR of its own and a DOCKER_HOST that nothing answers. The
tests never read the script's text.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pytest

from journeys_stack_harness import JOURNEYS, Host, host, snapshot  # noqa: F401  (host is the fixture)

pytestmark = pytest.mark.linux_only

SCRIPT = JOURNEYS / "prune_build_cache.sh"
STACK_UP = JOURNEYS / "stack_up.sh"
LOCK_NAME = "stack_up-platform-build.lock"
DOCKER_HOST = "unix:///nonexistent/docker.sock"

# The room of the owner's correction: 28 GiB in KiB. The guard of stack_up.sh keeps its own 20 GiB.
ROOM = 28 * 1024 * 1024
OLD_ROOM = 20 * 1024 * 1024

# A copy of the texts of the script: a change of one of them turns the tests red.
FMT_SECURITY = "{{range .SecurityOptions}}{{println .}}{{end}}"
FMT_ROOT = "{{.DockerRootDir}}"
FMT_NAMES = "{{.Names}}"
ROOT_PATH = "/var/lib/docker-journeys-stand-in"
PRUNE_ERROR = "Error response from daemon: prune failed (stand-in)"

USAGE = "usage: prune_build_cache.sh (no argument)\n"


def refusal(reason: str) -> str:
    return f"prune_build_cache: {reason}; nothing was changed\n"


NO_ANSWER = refusal("docker does not answer")
NOT_ROOTLESS = refusal("the runner's Docker is not rootless")
BUILD_MACHINE = refusal("a build machine is running")
LOCK_REFUSED = refusal("the platform build lock is held or cannot be taken")

SECURITY = ["info", "--format", FMT_SECURITY]
ROOT = ["info", "--format", FMT_ROOT]
PS = ["ps", "--format", FMT_NAMES]
PRUNE_72H = ["builder", "prune", "--filter", "until=72h", "-f"]
PRUNE_IMAGE = ["image", "prune", "-f"]
PRUNE_ALL = ["builder", "prune", "-a", "-f"]
LISTED = {
    ("docker", tuple(SECURITY)): "security",
    ("docker", tuple(ROOT)): "root",
    ("docker", tuple(PS)): "ps",
    ("docker", tuple(PRUNE_72H)): "prune-72h",
    ("docker", tuple(PRUNE_IMAGE)): "prune-image",
    ("docker", tuple(PRUNE_ALL)): "prune-all",
    ("df", ("-Pk", ROOT_PATH)): "df",
}
PRUNES = {"prune-72h", "prune-image", "prune-all"}
# The script makes no call of these tools (fact 9): each has a stand-in that records the call as unlisted.
NO_CALL_TOOLS = ("rm", "ln", "mv", "mktemp", "unlink", "rmdir")

HEAD = ["security", "ps"]
READ = ["root", "df"]
ROOM_ENOUGH = HEAD + READ + ["prune-72h", "prune-image"] + READ + READ
ROOM_SHORT = HEAD + READ + ["prune-72h", "prune-image"] + READ + ["prune-all"] + READ

ROOTLESS = ["name=seccomp,profile=builtin", "name=rootless", "name=cgroupns"]
QUIET_HOST = ["raphael-journeys-proxy", "raphael-journeys-app"]

# Bad answers of the free-space read: df answers (a dict is a mode, a string is the text of the fourth
# column) or the docker call for the data folder fails or answers nothing.
DF_FAILS = {"mode": "fail"}
DF_HEADER = {"mode": "header"}
DF_EMPTY = {"mode": "empty"}
DF_TEXT = "lots"
DF_NEGATIVE = "-5"
DF_PLUS = "+5"
DF_FULLWIDTH = "\uff11\uff12\uff13\uff14\uff15\uff16\uff17"
DF_LETTERS = "123abc"
DF_POINT = "12.5"
DF_SHORT_ROW = {"mode": "short"}
# df prints a numeric row and then exits 1: a complete row far above the room, a complete row with a small
# value, and a truncated row (no final newline, no mounted-on column) one KiB below the room.
DF_FAILS_AFTER_BIG_ROW = {"mode": "row-then-fail", "avail": str(10 * ROOM)}
DF_FAILS_AFTER_SMALL_ROW = {"mode": "row-then-fail", "avail": "1234"}
DF_FAILS_AFTER_TRUNCATED_ROW = {"mode": "truncated-then-fail", "avail": str(ROOM - 1)}
ROOT_FAILS = "root-fails"
ROOT_EMPTY = "root-empty"
ROOT_BLANK = "root-blank"
ROOT_BAD = (ROOT_FAILS, ROOT_EMPTY, ROOT_BLANK)
BAD_READS = {
    "df-fails": DF_FAILS,
    "df-header-only": DF_HEADER,
    "df-empty": DF_EMPTY,
    "text": DF_TEXT,
    "negative": DF_NEGATIVE,
    "plus-sign": DF_PLUS,
    "fullwidth-digits": DF_FULLWIDTH,
    "digits-then-letters": DF_LETTERS,
    "decimal-point": DF_POINT,
    "df-short-row": DF_SHORT_ROW,
    "df-fails-after-big-row": DF_FAILS_AFTER_BIG_ROW,
    "df-fails-after-small-row": DF_FAILS_AFTER_SMALL_ROW,
    "df-fails-after-truncated-row": DF_FAILS_AFTER_TRUNCATED_ROW,
    "root-fails": ROOT_FAILS,
    "root-empty": ROOT_EMPTY,
    "root-blank-line": ROOT_BLANK,
}

# The stand-ins: one small program, started like the harness starts its fakes, behind tiny shell wrappers.
FAKE_SOURCE = r'''
import fcntl, json, os, sys, time
from pathlib import Path

ROOT = Path(os.environ["FAKE_HOST_ROOT"])
LOG = ROOT / "calls.jsonl"
QUEUES = ROOT / "queues.json"
S = json.loads((ROOT / "scenario.json").read_text(encoding="utf-8"))
HEADER = b"Filesystem     1024-blocks      Used Available Capacity Mounted on\n"


def lock_held():
    path = os.path.join(os.environ.get("TMPDIR") or "/tmp", "stack_up-platform-build.lock")
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    finally:
        os.close(fd)
    return False


def log(**record):
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def start(tool, argv):
    seq = "%d-%d" % (time.time_ns(), os.getpid())
    log(seq=seq, tool=tool, argv=argv, lock_held=lock_held())
    return seq


def finish(seq, rc, out=b"", err=b""):
    sys.stdout.buffer.write(out)
    sys.stdout.buffer.flush()
    sys.stderr.buffer.write(err)
    sys.stderr.buffer.flush()
    log(seq=seq, end=True, rc=rc, stdout=out.decode("utf-8", "replace"), stderr=err.decode("utf-8", "replace"))
    return rc


def pop(name):
    queues = json.loads(QUEUES.read_text(encoding="utf-8"))
    if not queues[name]:
        return None
    first = queues[name].pop(0)
    tmp = QUEUES.with_name("queues.json.tmp")
    tmp.write_text(json.dumps(queues), encoding="utf-8")
    os.replace(tmp, QUEUES)
    return first


def unlisted(tool, argv, why):
    seq = start(tool, argv)
    return finish(seq, 97, err=("stand-in %s: %s\n" % (tool, why)).encode("utf-8"))


def note(name, record):
    with open(ROOT / name, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def tool_docker(argv):
    if argv == ["info", "--format", S["fmt_security"]]:
        seq = start("docker", argv)
        if S["security_rc"]:
            return finish(seq, S["security_rc"], err=b"Cannot connect to the Docker daemon (stand-in)\n")
        return finish(seq, 0, out="".join(line + "\n" for line in S["security"]).encode("utf-8"))
    if argv == ["info", "--format", S["fmt_root"]]:
        seq = start("docker", argv)
        kind = pop("root")
        if kind is None:
            return finish(seq, 97, err=b"stand-in docker: no answer scripted for the data folder\n")
        if kind == "root-fails":
            return finish(seq, 1, err=b"Cannot connect to the Docker daemon (stand-in)\n")
        if kind == "root-empty":
            return finish(seq, 0)
        if kind == "root-blank":
            return finish(seq, 0, out=b"\n")
        return finish(seq, 0, out=(S["root_path"] + "\n").encode("utf-8"))
    if argv == ["ps", "--format", S["fmt_names"]]:
        seq = start("docker", argv)
        if S["ps_rc"]:
            return finish(seq, S["ps_rc"], err=b"Cannot connect to the Docker daemon (stand-in)\n")
        names = [c["name"] for c in S["containers"] if c["running"]]
        return finish(seq, 0, out="".join(n + "\n" for n in names).encode("utf-8"))
    prunes = (("72h", ["builder", "prune", "--filter", "until=72h", "-f"]),
              ("image", ["image", "prune", "-f"]), ("all", ["builder", "prune", "-a", "-f"]))
    for key, expected in prunes:
        if argv == expected:
            seq = start("docker", argv)
            if S["prune_rc"][key]:
                return finish(seq, S["prune_rc"][key], err=(S["prune_error"] + "\n").encode("utf-8"))
            return finish(seq, 0, out=b"Deleted build cache objects:\nabc123\nTotal reclaimed space: 1.5GB\n")
    return unlisted("docker", argv, "this call is not one of the listed calls")


def tool_df(argv):
    if argv != ["-Pk", S["root_path"]]:
        return unlisted("df", argv, "unexpected arguments")
    seq = start("df", argv)
    entry = pop("df")
    if entry is None:
        return finish(seq, 97, err=b"stand-in df: no answer scripted\n")
    if isinstance(entry, dict):
        if entry["mode"] == "fail":
            return finish(seq, 1)
        if entry["mode"] == "header":
            return finish(seq, 0, out=HEADER)
        if entry["mode"] == "short":
            return finish(seq, 0, out=HEADER + b"/dev/stand-in 104857600 1000\n")
        if entry["mode"] == "row-then-fail":
            line = "/dev/stand-in 104857600 1000 %s 50%% %s\n" % (entry["avail"], S["root_path"])
            return finish(seq, 1, out=HEADER + line.encode("utf-8"))
        if entry["mode"] == "truncated-then-fail":
            return finish(seq, 1, out=HEADER + ("/dev/stand-in 104857600 1000 %s" % entry["avail"]).encode("utf-8"))
        return finish(seq, 0)
    line = "/dev/stand-in 104857600 1000 %s 50%% %s\n" % (entry, S["root_path"])
    return finish(seq, 0, out=HEADER + line.encode("utf-8"))


def tool_flock(argv):
    note("flock.log", argv)
    if "--nonblock" not in argv:
        sys.stderr.write("stand-in flock: a take that can block is not allowed\n")
        return 97
    if S["flock"] == "error":
        sys.stderr.write("flock: 9: stand-in diagnostic\n")
        return 71
    os.execv("/usr/bin/flock", ["/usr/bin/flock"] + argv)


def main():
    tool, argv = sys.argv[1], sys.argv[2:]
    handler = {"docker": tool_docker, "df": tool_df, "flock": tool_flock}.get(tool)
    if handler is None:
        sys.exit(unlisted(tool, argv, "no call of this tool is allowed"))
    sys.exit(handler(argv))


main()
'''


# ------------------------------------------------------------------ helpers


def label(call: dict) -> str:
    return LISTED.get((call["tool"], tuple(call["argv"])), f"unlisted {call['tool']} {call['argv']}")


def report(before: object, after: object, outcome: str) -> str:
    return f"before: {before}\nafter: {after}\n{outcome}\n"


def running(*names: str, stopped: tuple[str, ...] = ()) -> list[dict]:
    return [{"name": n, "running": True} for n in names] + [{"name": n, "running": False} for n in stopped]


@contextmanager
def holding(path: Path, shared: bool = False) -> Iterator[None]:
    """Another open file description holds the lock, as a running platform build does."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def lock_is_held(path: Path) -> bool:
    """A fresh open that cannot take the lock; a missing file is not held and is never created."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    finally:
        os.close(fd)
    return False


def listing(folder: Path) -> dict[str, tuple[str, int, str]]:
    """Every entry under the folder with its kind, size and content hash (a link: its target text)."""
    found = {}
    for entry in sorted(folder.rglob("*")):
        name = str(entry.relative_to(folder))
        if entry.is_symlink():
            found[name] = ("link", 0, os.readlink(entry))
            continue
        is_file = entry.is_file()
        digest = hashlib.sha256(entry.read_bytes()).hexdigest() if is_file else ""
        found[name] = ("file" if is_file else "dir", entry.stat().st_size, digest)
    return found


EMPTY_FILE = ("file", 0, hashlib.sha256(b"").hexdigest())


DEFAULT_READS = (ROOM + 1024, ROOM + 1024, ROOM + 1024)


def make_scenario(reads: tuple, over: dict) -> dict:
    """The answers of the stand-ins. Each read is one answer of the data-folder call and, unless the read
    is a bad answer of that call, one answer of df."""
    scenario = {
        "fmt_security": FMT_SECURITY, "fmt_root": FMT_ROOT, "fmt_names": FMT_NAMES, "root_path": ROOT_PATH,
        "security": ROOTLESS, "security_rc": 0,
        "containers": running(*QUIET_HOST), "ps_rc": 0,
        "root": ["path" if read not in ROOT_BAD else read for read in reads],
        "df": [read for read in reads if read not in ROOT_BAD],
        "prune_rc": {"72h": 0, "image": 0, "all": 0}, "prune_error": PRUNE_ERROR,
        "flock": "real",  # real | error (diagnostic, exit 71, no lock)
    }
    scenario.update(over)
    return scenario


@dataclass
class Case:
    """One run of the script: the arguments, the three reads, the state of the lock and scenario changes."""

    args: tuple[str, ...] = ()
    reads: tuple = DEFAULT_READS
    # free | stale | stale-empty | held | directory | dangling-link | missing-tmpdir | tmpdir-is-a-file
    lock: str = "free"
    over: dict = field(default_factory=dict)


class Server:
    """A fake Server 2 for one test: the harness Host, this file's stand-ins and TMPDIR folders of their own."""

    def __init__(self, host: Host, base: Path):
        self.host = host
        self.base = base
        self.count = 0
        (host.root / "prune_fakes.py").write_text(FAKE_SOURCE, encoding="utf-8")
        python = shlex.quote(sys.executable)
        for tool in ("docker", "df", "flock", *NO_CALL_TOOLS):
            wrapper = host.root / "bin" / tool
            wrapper.write_text(f'#!/bin/sh\nexec {python} -S -E "$FAKE_HOST_ROOT/prune_fakes.py" {tool} "$@"\n',
                               encoding="utf-8")
            wrapper.chmod(0o755)
        self.volumes = snapshot(host)
        self.tmp = self.fresh_tmp()
        self.used = self.tmp
        self.before: dict = {}

    def fresh_tmp(self) -> Path:
        self.count += 1
        self.tmp = self.base / f"tmp{self.count}"
        self.tmp.mkdir(parents=True)
        return self.tmp

    @property
    def lock(self) -> Path:
        return self.tmp / LOCK_NAME

    def run(self, *args: str, reads: tuple = DEFAULT_READS, tmp: Path | None = None, env: dict | None = None,
            **over) -> subprocess.CompletedProcess:
        scenario = make_scenario(reads, over)
        (self.host.root / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")
        queues = {"root": scenario["root"], "df": scenario["df"]}
        (self.host.root / "queues.json").write_text(json.dumps(queues), encoding="utf-8")
        (self.host.root / "flock.log").unlink(missing_ok=True)
        self.used = tmp or self.tmp
        self.before = listing(self.used)
        run_env = {"TMPDIR": str(self.used), "DOCKER_HOST": DOCKER_HOST, **(env or {})}
        return self.host.run(SCRIPT, *args, env=run_env)

    def play(self, case: Case) -> subprocess.CompletedProcess:
        """A run of the case on a clean call record and a new TMPDIR folder."""
        self.host.clear_calls()
        self.fresh_tmp()
        tmp = self.tmp
        if case.lock == "stale":
            self.lock.write_text("stale\n", encoding="utf-8")
        elif case.lock == "stale-empty":
            self.lock.write_bytes(b"")
        elif case.lock == "directory":
            self.lock.mkdir()
        elif case.lock == "dangling-link":
            self.lock.symlink_to(self.tmp / "no-such-target")
        elif case.lock == "missing-tmpdir":
            tmp = self.tmp / "missing"
        elif case.lock == "tmpdir-is-a-file":
            tmp = self.tmp / "a-file"
            tmp.write_text("not a folder\n", encoding="utf-8")
        if case.lock == "held":
            with holding(self.lock):
                return self.run(*case.args, reads=case.reads, **case.over)
        return self.run(*case.args, reads=case.reads, tmp=tmp, **case.over)

    def labels(self) -> list[str]:
        return [label(call) for call in self.host.calls()]

    def left_over(self) -> dict:
        return json.loads((self.host.root / "queues.json").read_text(encoding="utf-8"))

    def flock_calls(self) -> list[list[str]]:
        """The arguments of each call that the flock stand-in recorded in the last run."""
        path = self.host.root / "flock.log"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.fixture
def srv(host: Host, tmp_path: Path) -> Server:
    return Server(host, tmp_path / "server")


def assert_flock_record(srv: Server) -> None:
    """flock is only the non-blocking take on descriptor 9. The call record of calls.jsonl holds no call of rm, ln,
    mv, mktemp, unlink or rmdir: a stand-in would have recorded it as unlisted, which every call-record check rejects."""
    for argv in srv.flock_calls():
        assert argv == ["--nonblock", "9"], argv


def assert_refusal_changed_nothing(srv: Server, folder: dict | None = None) -> None:
    """A refusal prunes nothing and changes no Docker state: the harness snapshot of the fake volumes, the call
    record (no prune, no call of any tool but docker and df, so no removing call) and the record of flock. The
    TMPDIR listing is the one of just before the run, or the given one: the owner decided that the empty lock
    file that the take of an absent lock creates may stay when that take fails. The harness
    assert_nothing_changed is not used: it admits only inspect, exec and id docker calls and would flag the
    read-only info and ps calls that a refusal makes."""
    assert snapshot(srv.host) == srv.volumes
    assert not srv.host.state().get("created_volumes")
    assert listing(srv.used) == (srv.before if folder is None else folder)
    for call in srv.host.calls():
        assert label(call) not in PRUNES and call["tool"] in ("docker", "df"), call
    assert_flock_record(srv)


# ------------------------------------------------------------------ the file and the lock name (points 3, 5, 15)


def test_script_is_executable_bash():
    assert SCRIPT.is_file(), "prune_build_cache.sh is missing"
    assert SCRIPT.parent == JOURNEYS
    assert os.access(SCRIPT, os.X_OK)
    assert SCRIPT.read_text(encoding="utf-8").splitlines()[0] == "#!/usr/bin/env bash"
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0


def test_lock_name_is_the_one_stack_up_uses():
    assert "$dir/" + LOCK_NAME in STACK_UP.read_text(encoding="utf-8")


# ------------------------------------------------------------------ the steps of point 8 in their order


def test_steps_run_in_order_when_the_room_is_enough(srv: Server):
    result = srv.run(reads=(ROOM - 5000, ROOM + 7000, ROOM + 9000))
    assert result.returncode == 0, result.stderr
    assert result.stdout == report(ROOM - 5000, ROOM + 9000, "room ok")
    assert result.stderr == ""
    calls = srv.host.calls()
    assert [label(call) for call in calls] == ROOM_ENOUGH
    assert all(call["rc"] == 0 for call in calls)
    assert "prune-all" not in srv.labels()
    # the lock is taken after steps b and c and held for each later call; it is free after the run
    assert [call["lock_held"] for call in calls] == [False, False] + [True] * (len(calls) - 2)
    assert srv.lock.exists() and not lock_is_held(srv.lock)
    assert srv.left_over() == {"root": [], "df": []}


def test_steps_run_in_order_when_the_room_is_short(srv: Server):
    result = srv.run(reads=(ROOM + 5, ROOM - 6000, ROOM + 9000))
    assert result.returncode == 0, result.stderr
    assert result.stdout == report(ROOM + 5, ROOM + 9000, "room ok")
    calls = srv.host.calls()
    assert [label(call) for call in calls] == ROOM_SHORT
    assert [call["lock_held"] for call in calls] == [False, False] + [True] * (len(calls) - 2)
    assert srv.left_over() == {"root": [], "df": []}


# ------------------------------------------------------------------ the prune with -a only below the room (point 8h, C1, C3)

BELOW_ROOM = {
    "room-minus-1": ROOM - 1,
    "old-room-20-gib": OLD_ROOM,
    "21-gib": 21 * 1024 * 1024,
    "1000": 1000,
    "zero": 0,
    "leading-zero-below-room": "0" + str(ROOM - 1),
    "leading-zeros-nines": "00000999",
}
AT_OR_ABOVE_ROOM = {
    "room": ROOM,
    "room-plus-1": ROOM + 1,
    "twice-the-room": 2 * ROOM,
    "leading-zero-room": "0" + str(ROOM),
    "octal-trap": "035000000",
    "eight-digits-above-the-room": "99999999",
    "nine-digits": "100000000",
    "fifteen-digits": "999999999999999",
}


@pytest.mark.parametrize("second", list(BELOW_ROOM.values()), ids=list(BELOW_ROOM))
def test_prune_all_runs_once_below_the_room(srv: Server, second):
    result = srv.run(reads=(ROOM + 100, second, ROOM + 200))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_SHORT
    assert srv.labels().count("prune-all") == 1
    assert result.stdout == report(ROOM + 100, ROOM + 200, "room ok")


@pytest.mark.parametrize("second", list(AT_OR_ABOVE_ROOM.values()), ids=list(AT_OR_ABOVE_ROOM))
def test_prune_all_does_not_run_at_the_room_or_above(srv: Server, second):
    result = srv.run(reads=(1000, second, ROOM + 200))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_ENOUGH
    assert result.stdout == report(1000, ROOM + 200, "room ok")


# ------------------------------------------------------------------ the outcome line follows the third read (point 8i, C1)

THIRD_READS = [
    (ROOM, "room ok"),
    (ROOM + 1, "room ok"),
    ("0" + str(ROOM), "room ok"),
    ("035000000", "room ok"),
    (ROOM - 1, "room short"),
    (OLD_ROOM, "room short"),
    (21 * 1024 * 1024, "room short"),
    (0, "room short"),
    ("00000999", "room short"),
]


@pytest.mark.parametrize(("third", "outcome"), THIRD_READS, ids=[f"{third}-{outcome}" for third, outcome in THIRD_READS])
def test_outcome_line_follows_the_third_read(srv: Server, third, outcome):
    result = srv.run(reads=(ROOM + 5, ROOM + 6, third))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_ENOUGH
    assert result.stdout == report(ROOM + 5, int(third), outcome)


def test_room_short_after_the_prune_with_a_is_no_failure(srv: Server):
    result = srv.run(reads=(ROOM - 10, ROOM - 20, ROOM - 30))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_SHORT
    assert result.stdout == report(ROOM - 10, ROOM - 30, "room short")
    assert result.stderr == ""


FIFTEEN = "999999999999999"
READ_TEXTS = [
    (("5", FIFTEEN, "9"), ("5", "9"), "room short", ROOM_ENOUGH),
    ((FIFTEEN, "5", FIFTEEN), (FIFTEEN, FIFTEEN), "room ok", ROOM_SHORT),
    (("00123", "000", "0007"), ("123", "7"), "room short", ROOM_SHORT),
    (("08", "000000000000009", "09"), ("8", "9"), "room short", ROOM_SHORT),
    ((0, 0, 0), ("0", "0"), "room short", ROOM_SHORT),
]


@pytest.mark.parametrize(
    ("reads", "shown", "outcome", "sequence"),
    READ_TEXTS,
    ids=["fifteen-digits-second", "fifteen-digits-first-and-third", "leading-zeros", "digits-8-and-9-after-a-zero", "zero"],
)
def test_numbers_print_as_plain_decimal_integers_and_zero_is_a_number(srv: Server, reads, shown, outcome, sequence):
    result = srv.run(reads=reads)
    assert result.returncode == 0, result.stderr
    assert srv.labels() == sequence
    assert result.stdout == report(shown[0], shown[1], outcome)
    assert result.stderr == ""


# ------------------------------------------------------------------ large values are readable numbers (points 8e to 8i)

# 2^63 is negative, 2^64 is 0 and 2^64+5 is 5 in 64-bit shell arithmetic: a wrapped number would run the prune.
LARGE_DIGITS = {
    "16-digits": "1234567890123456",
    "2-pow-63": "9223372036854775808",
    "2-pow-64": "18446744073709551616",
    "2-pow-64-plus-5": "18446744073709551621",
    "26-nines": "9" * 26,
    "300-digits": "1234567890" * 30,
}
LARGE_READS = {
    name + suffix: (zeros + digits, digits)
    for name, digits in LARGE_DIGITS.items()
    for suffix, zeros in (("", ""), ("-with-20-leading-zeros", "0" * 20))
}


@pytest.mark.parametrize("where", ["first", "second", "third"])
@pytest.mark.parametrize(("raw", "digits"), list(LARGE_READS.values()), ids=list(LARGE_READS))
def test_a_large_value_is_a_readable_number_above_the_room(srv: Server, raw, digits, where):
    reads, shown = {
        "first": ((raw, ROOM + 6, ROOM + 7), (digits, ROOM + 7)),
        "second": ((1000, raw, ROOM + 7), (1000, ROOM + 7)),
        "third": ((1000, ROOM + 6, raw), (1000, digits)),
    }[where]
    result = srv.run(reads=reads)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert srv.labels() == ROOM_ENOUGH
    assert result.stdout == report(shown[0], shown[1], "room ok")


def test_a_long_run_of_zeros_before_a_value_below_the_room_prunes_with_a(srv: Server):
    result = srv.run(reads=(1000, "0" * 25 + str(ROOM - 1), ROOM + 200))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_SHORT
    assert result.stdout == report(1000, ROOM + 200, "room ok")


def test_a_long_run_of_zeros_alone_prints_zero_and_prunes_with_a(srv: Server):
    result = srv.run(reads=("0" * 25,) * 3)
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_SHORT
    assert result.stdout == report(0, 0, "room short")
    assert result.stderr == ""


# ------------------------------------------------------------------ the refusals of steps a to d (points 8a-8d, 10, 11c)

USAGE_ARGS = {"one-word": ("x",), "help-flag": ("--help",), "empty-string": ("",), "two-arguments": ("a", "b")}


@pytest.mark.parametrize("args", list(USAGE_ARGS.values()), ids=list(USAGE_ARGS))
def test_any_argument_is_refused_as_usage_before_any_docker_call(srv: Server, args):
    result = srv.run(*args)
    assert result.returncode == 2
    assert result.stderr == USAGE
    assert result.stdout == ""
    assert srv.host.calls() == []
    assert_refusal_changed_nothing(srv)
    assert not srv.lock.exists()


def with_security(*lines: str) -> Case:
    return Case(over={"security": list(lines)})


def with_containers(*names: str) -> Case:
    return Case(over={"containers": running(*names)})


REFUSALS = {
    "docker-info-fails": (Case(over={"security_rc": 1}), NO_ANSWER, ["security"]),
    "no-security-option": (with_security(), NOT_ROOTLESS, ["security"]),
    "seccomp-only": (with_security("name=seccomp,profile=builtin"), NOT_ROOTLESS, ["security"]),
    "near-miss-rootless2": (with_security("name=seccomp,profile=builtin", "name=rootless2"), NOT_ROOTLESS, ["security"]),
    "leading-space": (with_security("name=seccomp,profile=builtin", " name=rootless"), NOT_ROOTLESS, ["security"]),
    "trailing-space": (with_security("name=rootless "), NOT_ROOTLESS, ["security"]),
    "other-case": (with_security("Name=rootless"), NOT_ROOTLESS, ["security"]),
    "prefixed": (with_security("xname=rootless"), NOT_ROOTLESS, ["security"]),
    "sandbox-alone": (with_containers("sandbox-abc"), BUILD_MACHINE, HEAD),
    "sandbox-among-others": (with_containers("raphael-journeys-proxy", "sandbox-abc", "raphael-journeys-app"),
                             BUILD_MACHINE, HEAD),
    "sandbox-last": (with_containers("raphael-journeys-app", "sandbox-9"), BUILD_MACHINE, HEAD),
    "sandbox-multibyte": (with_containers("sandbox-\u00e9"), BUILD_MACHINE, HEAD),
    "sandbox-bare-prefix": (with_containers("sandbox-"), BUILD_MACHINE, HEAD),
    "ps-fails": (Case(over={"ps_rc": 1}), NO_ANSWER, HEAD),
    "lock-held": (Case(lock="held"), LOCK_REFUSED, HEAD),
    "lock-is-a-directory": (Case(lock="directory"), LOCK_REFUSED, HEAD),
    "lock-is-a-dangling-link": (Case(lock="dangling-link"), LOCK_REFUSED, HEAD),
    "lock-take-error-no-lock-file": (Case(over={"flock": "error"}), LOCK_REFUSED, HEAD),
    "lock-take-error-stale-lock": (Case(lock="stale", over={"flock": "error"}), LOCK_REFUSED, HEAD),
    "lock-take-error-empty-lock": (Case(lock="stale-empty", over={"flock": "error"}), LOCK_REFUSED, HEAD),
    "tmpdir-missing": (Case(lock="missing-tmpdir"), LOCK_REFUSED, HEAD),
    "tmpdir-is-a-file": (Case(lock="tmpdir-is-a-file"), LOCK_REFUSED, HEAD),
}


@pytest.mark.parametrize(("case", "stderr", "sequence"), list(REFUSALS.values()), ids=list(REFUSALS))
def test_each_refusal_of_steps_b_to_d_prunes_nothing_and_changes_nothing(srv: Server, case, stderr, sequence):
    result = srv.play(case)
    assert result.returncode == 1
    assert result.stderr == stderr
    assert result.stdout == ""
    assert srv.labels() == sequence
    # A refused take from an absent lock leaves the empty lock file that the open created (owner decision).
    left_by_the_open = case.lock == "free" and stderr == LOCK_REFUSED
    assert_refusal_changed_nothing(srv, folder={LOCK_NAME: EMPTY_FILE} if left_by_the_open else None)
    if stderr != LOCK_REFUSED:
        assert srv.flock_calls() == []
        assert listing(srv.used) == {}
    if case.lock == "missing-tmpdir":
        assert not srv.used.exists()


def test_a_held_lock_is_refused_and_stays_with_its_holder(srv: Server):
    with holding(srv.lock):
        result = srv.run()
        assert result.returncode == 1
        assert result.stderr == LOCK_REFUSED
        assert result.stdout == ""
        assert srv.labels() == HEAD
        assert_refusal_changed_nothing(srv)
        assert srv.flock_calls() == [["--nonblock", "9"]]
        assert lock_is_held(srv.lock)
    assert not lock_is_held(srv.lock)


def test_a_lock_held_by_a_reader_is_refused_too(srv: Server):
    with holding(srv.lock, shared=True):
        result = srv.run()
        assert result.returncode == 1
        assert result.stderr == LOCK_REFUSED
        assert result.stdout == ""
        assert srv.labels() == HEAD
        assert_refusal_changed_nothing(srv)
        assert srv.flock_calls() == [["--nonblock", "9"]]


# ------------------------------------------------------------------ the take of the lock: a refusal prunes nothing (points 8d, 10, 11c, 14)

STALE_BYTES = {"stale-lock-with-text": b"stale\n", "stale-empty-lock": b""}


@pytest.mark.parametrize("content", list(STALE_BYTES.values()), ids=list(STALE_BYTES))
def test_an_error_of_flock_on_an_existing_lock_refuses_with_one_line_and_changes_nothing(srv: Server, content):
    srv.lock.write_bytes(content)
    inode = srv.lock.stat().st_ino
    result = srv.run(flock="error")
    assert result.returncode == 1
    assert result.stderr == LOCK_REFUSED
    assert result.stdout == ""
    assert srv.labels() == HEAD
    assert_refusal_changed_nothing(srv)
    assert srv.flock_calls() == [["--nonblock", "9"]]
    assert srv.lock.stat().st_ino == inode and srv.lock.read_bytes() == content


def test_an_error_of_flock_on_an_absent_lock_refuses_with_one_line_and_leaves_only_the_empty_lock_file(srv: Server):
    """The owner's decision: the open created the shared lock file, the take failed, the empty file stays."""
    result = srv.play(Case(over={"flock": "error"}))
    assert result.returncode == 1
    assert result.stderr == LOCK_REFUSED
    assert result.stdout == ""
    assert srv.labels() == HEAD  # no prune call and no removing call: a stand-in would have recorded one
    assert srv.flock_calls() == [["--nonblock", "9"]]
    assert srv.before == {}
    assert listing(srv.used) == {LOCK_NAME: EMPTY_FILE}
    assert_refusal_changed_nothing(srv, folder={LOCK_NAME: EMPTY_FILE})
    assert not lock_is_held(srv.lock)


def test_the_empty_lock_file_that_a_failed_take_leaves_is_taken_by_the_next_run(srv: Server):
    assert srv.run(flock="error").returncode == 1
    inode = srv.lock.stat().st_ino
    assert listing(srv.tmp) == {LOCK_NAME: EMPTY_FILE}
    srv.host.clear_calls()
    result = srv.run()
    assert result.returncode == 0, result.stderr
    calls = srv.host.calls()
    assert [label(call) for call in calls] == ROOM_ENOUGH
    assert [call["lock_held"] for call in calls] == [False, False] + [True] * (len(calls) - 2)
    assert srv.lock.stat().st_ino == inode and listing(srv.tmp) == {LOCK_NAME: EMPTY_FILE}
    assert srv.flock_calls() == [["--nonblock", "9"]]
    assert not lock_is_held(srv.lock)


def test_a_run_from_an_absent_lock_creates_exactly_the_lock_and_holds_it(srv: Server):
    result = srv.run()
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert srv.before == {}
    assert listing(srv.used) == {LOCK_NAME: EMPTY_FILE}  # exactly one new name: the empty lock file
    calls = srv.host.calls()
    assert [label(call) for call in calls] == ROOM_ENOUGH
    assert [call["lock_held"] for call in calls] == [False, False] + [True] * (len(calls) - 2)
    assert not lock_is_held(srv.lock)
    assert srv.flock_calls() == [["--nonblock", "9"]]


# A DEBUG trap, loaded through BASH_ENV: when the script reaches its exec on descriptor 9 and the lock is still
# absent, the file turns up first, as if a platform build had just created it. The trap leaves the marker "planted"
# in the host folder, outside TMPDIR.
PLANT_HOOK = rf"""trap '
  if [[ $BASH_COMMAND == exec\ 9* && ! -e "$TMPDIR/{LOCK_NAME}" ]]; then
    printf %s "$PLANTED" > "$TMPDIR/{LOCK_NAME}"
    : > "$FAKE_HOST_ROOT/planted"
  fi
' DEBUG
"""


def test_a_lock_file_that_turns_up_just_before_the_open_is_not_truncated(srv: Server):
    """The owner decided that an absent lock is created without truncation. Only a file that turns up after the
    script saw no lock can show it, so the hook makes one turn up at the open: its bytes stay, the lock is taken."""
    planted = b"stale\n"
    hook = srv.host.root / "plant_lock.sh"
    hook.write_text(PLANT_HOOK, encoding="utf-8")
    result = srv.run(env={"BASH_ENV": str(hook), "PLANTED": planted.decode("utf-8")})
    assert result.returncode == 0, result.stderr
    assert (srv.host.root / "planted").exists(), "the hook found no exec to open the lock: the test hits nothing"
    assert result.stderr == ""
    assert srv.before == {}
    assert listing(srv.used) == {LOCK_NAME: ("file", len(planted), hashlib.sha256(planted).hexdigest())}
    calls = srv.host.calls()
    assert [label(call) for call in calls] == ROOM_ENOUGH
    assert [call["lock_held"] for call in calls] == [False, False] + [True] * (len(calls) - 2)
    assert srv.flock_calls() == [["--nonblock", "9"]]
    assert not lock_is_held(srv.lock)


LOCK_CONTENTS = {
    "empty": b"",
    "text": b"stale\n",
    "multibyte-and-nul": "caf\u00e9 \u4e2d\n".encode("utf-8") + b"\x00\xff\n",
}


@pytest.mark.parametrize("content", list(LOCK_CONTENTS.values()), ids=list(LOCK_CONTENTS))
def test_a_run_on_an_existing_lock_file_leaves_its_inode_bytes_and_folder_alone(srv: Server, content):
    srv.lock.write_bytes(content)
    inode = srv.lock.stat().st_ino
    folder = listing(srv.tmp)
    for _ in range(2):
        srv.host.clear_calls()
        result = srv.run()
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        calls = srv.host.calls()
        assert [label(call) for call in calls] == ROOM_ENOUGH
        assert [call["lock_held"] for call in calls] == [False, False] + [True] * (len(calls) - 2)
        assert srv.lock.stat().st_ino == inode and srv.lock.read_bytes() == content
        assert listing(srv.tmp) == folder
        assert srv.flock_calls() == [["--nonblock", "9"]]
        assert not lock_is_held(srv.lock)


ODD_TMPDIRS = {
    "space": "a folder",
    "multibyte": "m\u00e9\u00fc-\u4e2d",
    "quote": "it's",
    "glob": "star*[x]",
    "dash": "-dash",
}


@pytest.mark.parametrize("name", list(ODD_TMPDIRS.values()), ids=list(ODD_TMPDIRS))
def test_a_run_from_an_absent_lock_creates_exactly_the_lock_in_any_tmpdir_name(srv: Server, name):
    folder = srv.base / name
    folder.mkdir(parents=True)
    result = srv.run(tmp=folder)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert srv.before == {}
    assert listing(folder) == {LOCK_NAME: EMPTY_FILE}
    assert srv.labels() == ROOM_ENOUGH
    assert srv.flock_calls() == [["--nonblock", "9"]]
    assert not lock_is_held(folder / LOCK_NAME)


@pytest.mark.parametrize("name", list(ODD_TMPDIRS.values()), ids=list(ODD_TMPDIRS))
def test_a_held_lock_is_refused_in_any_tmpdir_name(srv: Server, name):
    folder = srv.base / name
    folder.mkdir(parents=True)
    with holding(folder / LOCK_NAME):
        result = srv.run(tmp=folder)
        assert result.returncode == 1
        assert result.stderr == LOCK_REFUSED
        assert result.stdout == ""
        assert srv.labels() == HEAD
        assert_refusal_changed_nothing(srv)
        assert srv.flock_calls() == [["--nonblock", "9"]]
        assert listing(folder) == {LOCK_NAME: EMPTY_FILE}
        assert lock_is_held(folder / LOCK_NAME)


NO_TAKE = {
    "lock-is-a-directory": "directory",
    "lock-is-a-dangling-link": "dangling-link",
    "tmpdir-missing": "missing-tmpdir",
    "tmpdir-is-a-file": "tmpdir-is-a-file",
}


@pytest.mark.parametrize("lock", list(NO_TAKE.values()), ids=list(NO_TAKE))
def test_a_lock_path_that_is_no_regular_file_is_refused_before_any_take(srv: Server, lock):
    result = srv.play(Case(lock=lock))
    assert result.returncode == 1
    assert result.stderr == LOCK_REFUSED
    assert srv.flock_calls() == []
    assert_refusal_changed_nothing(srv)


# ------------------------------------------------------------------ no refusal (points 8b to 8d)

NO_REFUSAL_NAMES = {
    "no-container": running(),
    "quiet-host": running(*QUIET_HOST),
    "sandbox-without-hyphen": running("sandbox"),
    "sandbox-underscore": running("sandbox_1"),
    "capital-sandbox": running("Sandbox-1"),
    "sandbox-inside-the-name": running("my-sandbox-1"),
    "fullwidth-s": running("\uff53andbox-1"),
    "stopped-sandbox": running("raphael-journeys-app", stopped=("sandbox-abc",)),
}
PASSING_SECURITY = {
    "rootless-alone": ["name=rootless"],
    "rootless-first": ["name=rootless", "name=seccomp,profile=builtin"],
    "rootless-last": ["name=seccomp,profile=builtin", "name=cgroupns", "name=rootless"],
}


@pytest.mark.parametrize("containers", list(NO_REFUSAL_NAMES.values()), ids=list(NO_REFUSAL_NAMES))
def test_no_refusal_for_names_that_do_not_start_with_sandbox_hyphen(srv: Server, containers):
    result = srv.play(Case(over={"containers": containers}))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_ENOUGH
    assert result.stdout == report(ROOM + 1024, ROOM + 1024, "room ok")


@pytest.mark.parametrize("lines", list(PASSING_SECURITY.values()), ids=list(PASSING_SECURITY))
def test_no_refusal_when_a_line_is_exactly_name_rootless(srv: Server, lines):
    result = srv.play(Case(over={"security": lines}))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_ENOUGH


@pytest.mark.parametrize("lock", ["stale", "stale-empty"])
def test_a_stale_lock_file_is_no_refusal_and_is_never_truncated(srv: Server, lock):
    result = srv.play(Case(lock=lock))
    assert result.returncode == 0, result.stderr
    assert srv.labels() == ROOM_ENOUGH
    assert srv.lock.read_text(encoding="utf-8") == {"stale": "stale\n", "stale-empty": ""}[lock]
    assert not lock_is_held(srv.lock)


# ------------------------------------------------------------------ the lock for the whole prune (point 8d, 14)


@pytest.mark.parametrize("reads", [(ROOM + 1, ROOM + 2, ROOM + 3), (1000, 2000, 3000)], ids=["no-prune-all", "prune-all"])
def test_lock_is_held_for_every_call_after_step_d(srv: Server, reads):
    result = srv.run(reads=reads)
    assert result.returncode == 0, result.stderr
    calls = srv.host.calls()
    assert [label(call) for call in calls][:2] == HEAD
    assert [call["lock_held"] for call in calls[:2]] == [False, False]
    later = calls[2:]
    assert {label(call) for call in later} >= {"df", "prune-72h", "prune-image"}
    assert all(call["lock_held"] for call in later), [(label(c), c["lock_held"]) for c in later]
    assert ("prune-all" in srv.labels()) == (reads[0] < ROOM)


def test_lock_is_free_after_a_normal_run_and_after_a_failed_prune(srv: Server):
    assert srv.run().returncode == 0
    assert srv.lock.exists() and not lock_is_held(srv.lock)
    assert srv.run().returncode == 0
    failed = srv.run(prune_rc={"72h": 0, "image": 1, "all": 0})
    assert failed.returncode == 1
    assert not lock_is_held(srv.lock)


# ------------------------------------------------------------------ a failing prune call (point 11a)

PRUNE_FAILURES = {
    "builder-prune-72h": ("72h", (1000, ROOM + 2, ROOM + 3), HEAD + READ + ["prune-72h"],
                          "docker builder prune --filter until=72h -f"),
    "image-prune": ("image", (1000, ROOM + 2, ROOM + 3), HEAD + READ + ["prune-72h", "prune-image"],
                    "docker image prune -f"),
    "builder-prune-all": ("all", (1000, 2000, ROOM + 3), HEAD + READ + ["prune-72h", "prune-image"] + READ + ["prune-all"],
                          "docker builder prune -a -f"),
}


def failing(which: str) -> dict:
    return {"prune_rc": {"72h": 0, "image": 0, "all": 0, which: 1}}


@pytest.mark.parametrize(("which", "reads", "sequence", "command"), list(PRUNE_FAILURES.values()), ids=list(PRUNE_FAILURES))
def test_a_failing_prune_stops_the_run_with_a_reason_line(srv: Server, which, reads, sequence, command):
    result = srv.run(reads=reads, **failing(which))
    assert result.returncode == 1
    assert srv.labels() == sequence
    assert srv.host.calls()[-1]["rc"] == 1
    assert result.stderr == f"{PRUNE_ERROR}\nprune_build_cache: {command} failed\n"
    assert result.stdout == f"before: {reads[0]}\n"
    assert not lock_is_held(srv.lock)


# ------------------------------------------------------------------ an unreadable free space (point 11b)

POSITIONS = {"first": (0,), "second": (1,), "third": (2,), "all-three": (0, 1, 2)}
GOOD_READS = (1000, 2000, 3000)


def unreadable_reads(bad: object, positions: tuple[int, ...]) -> tuple:
    return tuple(bad if i in positions else GOOD_READS[i] for i in range(3))


def calls_of_read(read: object) -> list[str]:
    return ["root"] if read in ROOT_BAD else READ


@pytest.mark.parametrize("where", list(POSITIONS), ids=list(POSITIONS))
@pytest.mark.parametrize("bad", list(BAD_READS.values()), ids=list(BAD_READS))
def test_an_unreadable_free_space_is_no_failure(srv: Server, bad, where):
    positions = POSITIONS[where]
    reads = unreadable_reads(bad, positions)
    result = srv.run(reads=reads)
    assert result.returncode == 0, result.stderr
    prune_all = [] if 1 in positions else ["prune-all"]
    assert srv.labels() == (HEAD + calls_of_read(reads[0]) + ["prune-72h", "prune-image"]
                            + calls_of_read(reads[1]) + prune_all + calls_of_read(reads[2]))
    before = "unreadable" if 0 in positions else GOOD_READS[0]
    after = "unreadable" if 2 in positions else GOOD_READS[2]
    assert result.stdout == report(before, after, "room short")
    assert result.stderr == ""
    assert srv.left_over() == {"root": [], "df": []}


# ------------------------------------------------------------------ the output (decision 4)


def test_stdout_holds_only_the_three_lines(srv: Server):
    result = srv.run(reads=(1000, 2000, 3000))
    assert srv.labels() == ROOM_SHORT
    prunes = [call for call in srv.host.calls() if label(call) in PRUNES]
    assert len(prunes) == 3
    assert all("Total reclaimed space" in call["stdout"] for call in prunes)
    assert result.stdout.splitlines() == ["before: 1000", "after: 3000", "room short"]
    assert "Deleted" not in result.stdout and "reclaimed" not in result.stdout


# ------------------------------------------------------------------ the record of all calls (points 9, 14, 16)


def all_cases() -> dict[str, Case]:
    cases: dict[str, Case] = {}
    for name, args in USAGE_ARGS.items():
        cases[f"usage-{name}"] = Case(args=args)
    for name, (case, _, _) in REFUSALS.items():
        cases[f"refusal-{name}"] = case
    for name, containers in NO_REFUSAL_NAMES.items():
        cases[f"names-{name}"] = Case(over={"containers": containers})
    for name, lines in PASSING_SECURITY.items():
        cases[f"security-{name}"] = Case(over={"security": lines})
    for lock in ("stale", "stale-empty"):
        cases[f"lock-{lock}"] = Case(lock=lock)
    for name, second in BELOW_ROOM.items():
        cases[f"below-the-room-{name}"] = Case(reads=(ROOM + 100, second, ROOM + 200))
    for name, second in AT_OR_ABOVE_ROOM.items():
        cases[f"at-the-room-{name}"] = Case(reads=(1000, second, ROOM + 200))
    for third, outcome in THIRD_READS:
        cases[f"third-read-{third}"] = Case(reads=(ROOM + 5, ROOM + 6, third))
    for name, (which, reads, _, _) in PRUNE_FAILURES.items():
        cases[f"prune-failure-{name}"] = Case(reads=reads, over=failing(which))
    for where, positions in POSITIONS.items():
        for name, bad in BAD_READS.items():
            cases[f"unreadable-{where}-{name}"] = Case(reads=unreadable_reads(bad, positions))
    for name, (raw, _) in LARGE_READS.items():
        cases[f"large-{name}"] = Case(reads=(raw, raw, raw))
    cases["zeros-then-below-the-room"] = Case(reads=(1000, "0" * 25 + str(ROOM - 1), ROOM + 200))
    cases["zeros-alone"] = Case(reads=("0" * 25,) * 3)
    return cases


@pytest.mark.parametrize("tool", NO_CALL_TOOLS)
def test_a_call_of_a_removing_tool_is_recorded_as_unlisted(srv: Server, tool):
    srv.run("x")  # the usage refusal makes no call and writes the scenario that the stand-ins read
    srv.host.clear_calls()
    result = srv.host.run(srv.host.root / "bin" / tool, "-f", "--", "name", env={"TMPDIR": str(srv.tmp)})
    assert result.returncode == 97
    calls = srv.host.calls()
    assert [label(call) for call in calls] == [f"unlisted {tool} ['-f', '--', 'name']"]
    assert calls[0]["tool"] == tool and calls[0]["rc"] == 97


def test_only_listed_prune_commands_are_issued(srv: Server):
    """No removing call but the three prunes: no call of rm, ln, mv, mktemp, unlink or rmdir at all, flock only as
    --nonblock 9, and docker and df only as the listed calls."""
    cases = all_cases()
    assert len(cases) > 100
    for name, case in cases.items():
        srv.play(case)
        calls = srv.host.calls()
        labels = [label(call) for call in calls]
        assert not [one for one in labels if one.startswith("unlisted")], (name, labels)
        assert not [call for call in calls if call["tool"] in NO_CALL_TOOLS], (name, labels)
        assert all(call["rc"] != 97 for call in calls), name
        assert all(call["tool"] in ("docker", "df") for call in calls), name
        assert_flock_record(srv)
        assert not [call for call in calls if call["argv"][:2] == ["image", "prune"] and call["argv"] != PRUNE_IMAGE], name
        if "prune-all" in labels:
            at = labels.index("prune-all")
            assert labels.index("prune-72h") < labels.index("prune-image") < at, (name, labels)
            assert labels[at - 2:at] == READ and labels[:at].count("root") >= 2, (name, labels)
