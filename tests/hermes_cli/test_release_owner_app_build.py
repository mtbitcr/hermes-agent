"""Card 3: the owner app's image built from its merge commit, run against a stand-in docker and a stand-in reader.

The stand-in docker is the only docker on PATH, so no test can reach a real image build, container or server. It
records every call it gets, what it read on its standard input, where its output went, and the file-creation mask
and the process group it ran with; it can start a second process that shares its output, as docker's build client
does, and leave in its process group a process that has ended and that nobody reaps. The stand-in reader answers G8's reads and Docker's free space from numbers each test sets, and records every
read in the same timeline as the docker calls, so each test asserts the exact steps of the build, in order, and the
result or refusal they end in.
"""

from __future__ import annotations

import builtins
import dataclasses
import errno
import io
import json
import os
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

import pytest

from hermes_cli import release_owner_app_build, release_owner_app_guards
from hermes_cli.release_guards import MIN_FREE_DISK_BYTES, Pins, RecordedMerge
from hermes_cli.release_owner_app_build import BuildRefused, BuildResult, build_image

GiB = 1024**3
COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba9876543210fedcba98"
# The owner's words, not the module's constants, so a constant that drifts from them fails here.
IMAGE = f"raphael-workspace:{COMMIT}"
LABEL = "org.opencontainers.image.revision"
RESERVE = 6 * GiB  # one build keeps 6 GiB free above G8's own need: the owner's answer to plan question Q2
BUILD_CALL = ["docker", "build", "--build-arg", f"SOURCE_REVISION={COMMIT}", "--tag", IMAGE, "-"]
INSPECT_CALL = ["docker", "inspect", "--type", "image", IMAGE]
ROOM_CHECK = ["room check", RESERVE]
FREE_READ = ["reader", "docker_free_bytes"]
PINS = Pins(new=COMMIT, prev="1" * 40)
MERGES = (RecordedMerge(commit=COMMIT, reviewed_base="1" * 40, reviewed_head="2" * 40, reviewed_tree="3" * 40),)
# G8's own need on the stand-in host: the newest state snapshot, the environment's full size and G8's own margin.
SNAPSHOTS = {"state-1": 11 * GiB, "state-2": 13 * GiB}
ENVIRONMENT = 2 * GiB
NEED = SNAPSHOTS["state-2"] + ENVIRONMENT + MIN_FREE_DISK_BYTES
FREE_AT_CHECK, FREE_BEFORE, FREE_AFTER = 40 * GiB, 39 * GiB, 31 * GiB
# What a host read that fails may say, and a value of the environment docker runs with: neither may reach a
# refusal (D-10).
UNREADABLE = "no answer from 192.0.2.10 within 30 s"
SECRET = "stand-in-secret-value"
# What the stand-in docker writes while it builds, to its standard output (1) and standard error (2), in this order.
OUTPUT = [(1, b"#1 [internal] load build definition from Dockerfile\n"), (2, b"#1 DONE 0.0s\n")]
# A failed build's five lines: multibyte text, a NUL, bytes that are not UTF-8, a value of the environment, and a
# last line with no newline.
FAILED_OUTPUT = [
    (1, b"#1 load build context\n"),
    (2, "#2 ビルド – сборка failed\n".encode()),
    (1, b"#3 a NUL \x00 and \xff\xfe bytes\n"),
    (2, f"#4 STAND_IN_TOKEN={SECRET}\n".encode()),
    (1, b"ERROR: the last line has no newline"),
]
# The last line of docker's build client, a second process that shares the log and cancels its build when docker
# has gone away, as the Buildx client of Docker 29.1.3 does.
LAST_LINE = b"#9 ERROR: canceled: the build client has lost docker\n"
WATCHDOG_SECONDS = 20  # a wait of the module's that lasts this long would not end: the test fails instead of hanging
THREAD_EXIT = {"x86_64": 60, "aarch64": 93}  # the raw system call that ends the calling thread alone
DOCKERFILE = b"FROM scratch\nARG SOURCE_REVISION\nLABEL org.opencontainers.image.revision=$SOURCE_REVISION\n"

STAND_IN_DOCKER = r'''
import ctypes
import json
import os
import resource
import signal
import stat
import sys
import threading
import time

FOLDER = os.environ["STAND_IN_DOCKER_FOLDER"]
LIBC = ctypes.CDLL(None, use_errno=True)
PR_SET_NAME = 15
# The file-creation mask docker inherited, recorded; the stand-in's own files stay readable to their owner.
UMASK = os.umask(0o022)


def path(name):
    return os.path.join(FOLDER, name)


with open(path("state.json"), encoding="utf-8") as file:
    state = json.load(file)
args = sys.argv[1:]
with open(path("timeline.jsonl"), "a", encoding="utf-8") as file:
    file.write(json.dumps(["docker", *args]) + "\n")

if args[:1] == ["build"]:
    def where(fd):
        found = os.fstat(fd)
        return [found.st_dev, found.st_ino]

    seen = {"stdin": where(0), "stdout": where(1), "stderr": where(2),
            "stdout_mode": stat.S_IMODE(os.fstat(1).st_mode), "pid": os.getpid(),
            "group": os.getpgrp(), "session": os.getsid(0), "umask": UMASK,
            "input": sys.stdin.buffer.read().hex()}
    if state.get("keeper"):
        # A zombie of docker's group that nobody reaps: a keeper, in a process group of its own in docker's session and
        # holding none of the log, forks a child that joins docker's group and exits at once. The keeper reaps it only
        # when the given time is over, and then ends.
        told, tell = os.pipe()
        keeper = os.fork()
        if not keeper:
            os.close(told)
            os.setpgid(0, 0)
            null = os.open(os.devnull, os.O_RDWR)
            os.dup2(null, 1)
            os.dup2(null, 2)
            os.close(null)
            zombie = os.fork()
            if not zombie:
                os.setpgid(0, seen["pid"])
                os._exit(0)
            os.waitid(os.P_PID, zombie, os.WEXITED | os.WNOWAIT)  # it has ended, and is left unreaped
            os.write(tell, str(zombie).encode())
            os.close(tell)
            time.sleep(state["keeper"])
            os.waitpid(zombie, 0)
            os._exit(0)
        os.close(tell)
        seen["keeper"], seen["zombie"] = keeper, int(os.read(told, 32))
        os.close(told)
    if state.get("client"):
        # A second process that shares the log, as docker's build client does: when docker has gone away, which the
        # end of a pipe that only docker holds open tells it, it takes the given delay to cancel, then writes a line.
        # It can give itself a command name (<group> stands for its process group), and it can cancel in a second
        # thread after its first thread has ended, as a thread of Go's runtime can.
        wanted = state["client"]
        name = bytes.fromhex(wanted.get("name", "")).replace(b"<group>", str(os.getpgrp()).encode())
        watch, held = os.pipe()
        client = os.fork()
        if not client:
            os.close(held)
            if name:
                LIBC.prctl(PR_SET_NAME, name, 0, 0, 0)

            def cancel():
                os.read(watch, 1)
                time.sleep(wanted["delay"])
                os.write(2, bytes.fromhex(wanted["line"]))
                os._exit(0)

            if wanted.get("thread_exit"):
                threading.Thread(target=cancel).start()
                LIBC.syscall(wanted["thread_exit"], 0)  # the raw thread exit: the first thread alone ends
            cancel()
        os.close(watch)
        seen["client"] = client
        # Docker goes on once /proc shows the client as the test wants it: named, or with its first thread ended.
        for _ in range(1000):
            with open(f"/proc/{client}/stat", "rb") as file:
                status = file.read()
            named, _, rest = status.partition(b" (")[2].rpartition(b") ")
            if named == (name[:15] or named) and rest.split()[0] == (b"Z" if wanted.get("thread_exit") else rest[:1]):
                break
            time.sleep(0.01)
        seen["client_stat"] = status.hex()
    with open(path("seen.json"), "w", encoding="utf-8") as file:
        json.dump(seen, file)
    if state.get("log_limit") is not None:  # the log takes no more bytes than this, as on a full disk
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (state["log_limit"], state["log_limit"]))
    try:
        for fd, data in state["output"]:
            os.write(fd, bytes.fromhex(data))
    except OSError:
        sys.exit(1)
    time.sleep(state["sleep"])
    if state["signal"]:
        os.kill(os.getpid(), state["signal"])
    if state["exit"] == 0 and state["makes_image"]:
        # The owner app's Dockerfile labels the image with the revision it is given.
        revision = args[args.index("--build-arg") + 1].partition("=")[2]
        labels = state["labels"] if "labels" in state else {"org.opencontainers.image.revision": revision}
        state["images"][args[args.index("--tag") + 1]] = {"Config": {"Labels": labels}}
        with open(path("state.json"), "w", encoding="utf-8") as file:
            json.dump(state, file)
    sys.exit(state["exit"])

if args[:3] == ["inspect", "--type", "image"] and len(args) == 4:
    if "inspect_prints" in state:
        sys.stdout.write(state["inspect_prints"])
        sys.exit(0)
    if args[3] in state["images"]:
        sys.stdout.write(json.dumps([state["images"][args[3]]]))
        sys.exit(0)
    sys.stderr.write("Error: No such object: " + args[3] + "\n")
    sys.exit(1)

sys.stderr.write("the stand-in docker knows no such call\n")
sys.exit(2)
'''


class StandIn:
    """The stand-in docker's state, and the timeline of its calls and of the reader's reads, in their files."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.docker = folder / "bin" / "docker"

    def state(self) -> dict:
        return json.loads((self.folder / "state.json").read_text(encoding="utf-8"))

    def set(self, **values) -> None:
        (self.folder / "state.json").write_text(json.dumps({**self.state(), **values}), encoding="utf-8")

    def output(self, writes: list[tuple[int, bytes]]) -> None:
        self.set(output=[[fd, data.hex()] for fd, data in writes])

    def record(self, entry: list) -> None:
        with (self.folder / "timeline.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")

    def timeline(self) -> list[list]:
        path = self.folder / "timeline.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def steps(self) -> list[list]:
        """The timeline, the reads of G8's room check folded into its one step: those reads are the guard's own."""
        steps, inside = [], False
        for entry in self.timeline():
            if entry[0] == "room check":
                steps.append(entry)
                inside = True
            elif entry[0] == "room checked":
                inside = False
            elif not inside:
                steps.append(entry)
        return steps

    def docker_calls(self) -> list[list]:
        return [entry for entry in self.timeline() if entry[0] == "docker"]

    def seen(self) -> dict:
        """What the build call found on its standard input, output and error, and its process id."""
        return json.loads((self.folder / "seen.json").read_text(encoding="utf-8"))


class StandInReader:
    """G8's reads and Docker's free space, as an OwnerAppReader answers them, each read recorded in the timeline.

    `free` are the free-space readings in the order they are read; one that is an exception is raised instead.
    `raises` names reads that raise the exception given.
    """

    def __init__(self, stand_in: StandIn, free=(FREE_AT_CHECK, FREE_BEFORE, FREE_AFTER), raises=None) -> None:
        self.stand_in = stand_in
        self.free = list(free)
        self.raises = dict(raises or {})

    def _read(self, name: str) -> None:
        self.stand_in.record(["reader", name])
        if name in self.raises:
            raise self.raises[name]

    def docker_free_bytes(self) -> int:
        self._read("docker_free_bytes")
        value = self.free.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    def environment_snapshot_bytes(self) -> int | None:
        self._read("environment_snapshot_bytes")
        return ENVIRONMENT

    def snapshots(self) -> list[str]:
        self._read("snapshots")
        return list(SNAPSHOTS)

    def snapshot_bytes(self, name: str) -> int:
        self._read("snapshot_bytes")
        return SNAPSHOTS[name]


@pytest.fixture(autouse=True)
def stand_in(tmp_path, monkeypatch) -> StandIn:
    """Every test runs with the stand-in docker alone on PATH, so none can reach a real docker, image or server,
    and with the start and the end of the guards' room check marked in the timeline."""
    stand_in = StandIn(tmp_path / "stand-in")
    stand_in.docker.parent.mkdir(parents=True)
    stand_in.docker.write_text(f"#!{sys.executable}\n{STAND_IN_DOCKER}", encoding="utf-8")
    stand_in.docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(stand_in.docker.parent))
    monkeypatch.setenv("STAND_IN_DOCKER_FOLDER", str(stand_in.folder))
    monkeypatch.setenv("STAND_IN_TOKEN", SECRET)
    (stand_in.folder / "state.json").write_text(
        json.dumps({"images": {}, "exit": 0, "signal": 0, "sleep": 0, "makes_image": True}), encoding="utf-8"
    )
    stand_in.output(OUTPUT)
    check = release_owner_app_guards._room_for_the_build

    def marked(reader, pins, merges, build_reserve_bytes):
        stand_in.record(["room check", build_reserve_bytes])
        try:
            return check(reader, pins, merges, build_reserve_bytes)
        finally:
            stand_in.record(["room checked"])

    monkeypatch.setattr(release_owner_app_guards, "_room_for_the_build", marked)
    return stand_in


def make_archive(folder: Path) -> Path:
    """The commit's git archive as fetch_source leaves it: a tar file alone in a private build folder."""
    folder.mkdir(mode=0o700)
    path = folder / f"{COMMIT}.tar"
    with tarfile.open(path, "w") as tar:
        member = tarfile.TarInfo("Dockerfile")
        member.size = len(DOCKERFILE)
        tar.addfile(member, io.BytesIO(DOCKERFILE))
    return path


@pytest.fixture
def archive(tmp_path) -> Path:
    return make_archive(tmp_path / "build")


@pytest.fixture
def log(tmp_path) -> Path:
    (tmp_path / "logs").mkdir()
    return tmp_path / "logs" / f"build-{COMMIT}.log"


def build(archive, log, reader, commit=COMMIT, merges=MERGES) -> BuildResult:
    return build_image(archive, commit, reader, PINS, merges, log=log)


def assert_no_secret_in(error: BaseException) -> None:
    """D-10: the refusal names no line of the log, no value of the environment and no text of an exception, and
    carries no other error along that could."""
    text = "".join(traceback.format_exception(error))
    for secret in (SECRET, UNREADABLE, "ビルド", "No such object", "exited"):
        assert secret not in text
    assert (error.__cause__, error.__context__) == (None, None)


def refusal(stand_in, archive, log, reader=None, commit=COMMIT) -> BuildRefused:
    with pytest.raises(BuildRefused) as caught:
        build(archive, log, reader or StandInReader(stand_in), commit=commit)
    assert isinstance(caught.value, RuntimeError)
    assert_no_secret_in(caught.value)
    return caught.value


def entries(folder: Path) -> dict:
    """Each entry under `folder`: its kind, mode and bytes, as lstat and the file show them."""
    found = {}
    for path in sorted(folder.rglob("*")):
        status = path.lstat()
        kind = "link" if path.is_symlink() else "folder" if path.is_dir() else "file"
        found[str(path.relative_to(folder))] = (kind, stat.S_IMODE(status.st_mode),
                                                path.read_bytes() if kind == "file" else None)
    return found


def stat_fields(path: Path) -> list[bytes]:
    """The fields of a /proc stat file after the command name, which can hold spaces and parentheses; none once the
    process or thread has ended and gone."""
    try:
        return path.read_bytes().rpartition(b")")[2].split()
    except OSError:
        return []


def running_in(group: int) -> list[int]:
    """The processes of `group` that can still write, as /proc shows them: one whose every thread has ended has closed
    its files, though /proc shows it until it is reaped, and one whose first thread alone has ended has not."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or stat_fields(entry / "stat")[2:3] != [str(group).encode()]:
            continue
        try:
            threads = list((entry / "task").iterdir())
        except OSError:  # it ended and was reaped while /proc was read
            continue
        if any(stat_fields(thread / "stat")[:1] not in ([b"Z"], [b"X"], []) for thread in threads):
            found.append(int(entry.name))
    return found


def descriptors_on(path: Path) -> list[int]:
    """The descriptors this process holds open on the file at `path`."""
    target = path.stat()
    found = []
    for name in os.listdir("/proc/self/fd"):
        try:
            status = os.fstat(int(name))
        except OSError:  # the descriptor the listing used, closed by now
            continue
        if (status.st_dev, status.st_ino) == (target.st_dev, target.st_ino):
            found.append(int(name))
    return found


class ModuleClock:
    """The module's clock. Its sleeps are real, but fail the test once WATCHDOG_SECONDS have passed since it was set,
    as a wait that does not end would hang it. A clock that runs ahead reads an hour later at every reading, so a time
    limit of the module's own would be over at once; one that does not reads the real clock."""

    def __init__(self, ahead: bool) -> None:
        self.ahead = ahead
        self.started = self.now = time.monotonic()
        self.slept: list[float] = []

    def watch(self) -> None:
        assert time.monotonic() - self.started < WATCHDOG_SECONDS, "the wait for docker's group does not end"

    def monotonic(self) -> float:
        if not self.ahead:
            return time.monotonic()
        self.now += 3600
        return self.now

    def sleep(self, seconds: float) -> None:
        self.watch()
        self.slept.append(seconds)
        time.sleep(seconds)

    def __getattr__(self, name: str):  # any other reading is the real clock's
        return getattr(time, name)


def module_clock(monkeypatch, ahead: bool) -> ModuleClock:
    clock = ModuleClock(ahead)
    monkeypatch.setattr(release_owner_app_build, "time", clock)
    return clock


def kill_docker_alone(monkeypatch, clock: ModuleClock) -> list[float]:
    """The module's kill of docker's group reaches docker alone, as when the build client is in the middle of a write
    the kill cannot stop: the client goes on until it ends on its own. As os.killpg does, the kill raises
    ProcessLookupError only when no process of the group is left. Returns the times the kill was sent at."""
    killpg, killed = os.killpg, []

    def docker_alone(group, sig):
        if sig != signal.SIGKILL:
            clock.watch()
            return killpg(group, sig)
        killed.append(time.time())
        try:
            os.kill(group, sig)  # the group's id is docker's process id
        except ProcessLookupError:  # docker has ended and been reaped: the kill reaches no process
            killpg(group, 0)

    monkeypatch.setattr(os, "killpg", docker_alone)
    return killed


# --- the build: one docker call, the archive on its input, the new log as its output (points 10 and 21 a) ---


@pytest.mark.parametrize("name", ["build", "ビルド-сборка"], ids=["ascii", "multibyte"])
def test_the_build_is_one_docker_call_with_the_archive_as_its_input_and_a_new_private_log_as_its_output(
    stand_in, tmp_path, name
):
    archive = make_archive(tmp_path / name)
    (tmp_path / "logs").mkdir()
    log = tmp_path / "logs" / f"{name}.log"
    result = build(archive, log, StandInReader(stand_in))
    assert result == BuildResult(IMAGE, FREE_BEFORE, FREE_AFTER)
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ, BUILD_CALL, INSPECT_CALL, FREE_READ]
    seen, source, made = stand_in.seen(), archive.stat(), log.stat()
    assert seen["stdin"] == [source.st_dev, source.st_ino]
    assert bytes.fromhex(seen["input"]) == archive.read_bytes()
    assert seen["stdout"] == seen["stderr"] == [made.st_dev, made.st_ino]
    assert seen["stdout_mode"] == stat.S_IMODE(made.st_mode) == 0o600
    assert log.read_bytes() == b"".join(data for _fd, data in OUTPUT)
    assert archive.exists()  # the caller removes the build folder and the log (17 b)


@pytest.mark.parametrize("commit", ["0" * 40, "f" * 40], ids=["zeros", "all f"])
def test_a_commit_of_40_lowercase_hex_is_built_under_its_own_tag(stand_in, archive, log, commit):
    result = build(archive, log, StandInReader(stand_in), commit=commit)
    assert result.image == f"raphael-workspace:{commit}"
    assert stand_in.docker_calls() == [
        ["docker", "build", "--build-arg", f"SOURCE_REVISION={commit}", "--tag", f"raphael-workspace:{commit}", "-"],
        ["docker", "inspect", "--type", "image", f"raphael-workspace:{commit}"],
    ]


def test_the_build_call_ends_after_build_seconds(stand_in, archive, log, monkeypatch):
    waits = []
    wait = subprocess.Popen.wait

    def recorded(process, timeout=None):
        waits.append((process.args, timeout))
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", recorded)
    build(archive, log, StandInReader(stand_in))
    [timeout] = [timeout for argv, timeout in waits if argv == BUILD_CALL]
    assert timeout == 1800


def test_no_file_of_the_archive_is_written_to_the_host(stand_in, archive, log, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(tempfile, "tempdir", None)
    before = {name: found for name, found in entries(tmp_path).items() if not name.startswith("stand-in")}
    build(archive, log, StandInReader(stand_in))
    after = {name: found for name, found in entries(tmp_path).items() if not name.startswith("stand-in")}
    # The one new file is the log: the archive is unchanged, and nothing was unpacked or written beside it.
    assert after == {**before, str(log.relative_to(tmp_path)): ("file", 0o600, log.read_bytes())}


def test_the_log_is_a_keyword_only_argument_and_the_result_is_frozen(stand_in, archive, log):
    with pytest.raises(TypeError):
        build_image(archive, COMMIT, StandInReader(stand_in), PINS, MERGES, log)
    assert stand_in.timeline() == []
    result = build(archive, log, StandInReader(stand_in))
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.free_after = None


# --- the commit: 40 lowercase hex, checked before any read (point 11 and 21 f) ---


@pytest.mark.parametrize(
    "commit",
    [
        COMMIT[:7], COMMIT[:39], COMMIT.upper(), COMMIT + "0", "", COMMIT + "\n", " " + COMMIT[1:], "g" * 40,
        COMMIT[:39] + "é", "０" * 40, COMMIT[:39] + "\x00", "HEAD", None, COMMIT.encode(),
    ],
    ids=[
        "short", "39 characters", "upper case", "41 characters", "empty", "a newline after", "a space before",
        "not hex", "multibyte", "full-width digits", "a NUL", "a symbolic name", "none", "bytes",
    ],
)
def test_a_commit_that_is_not_40_lowercase_hex_is_refused_before_any_read(stand_in, archive, log, commit):
    refused = refusal(stand_in, archive, log, commit=commit)
    assert (refused.reason, str(refused)) == ("bad_commit", "bad_commit")
    assert stand_in.timeline() == []
    assert not log.exists()


# --- the room before the build: G8's own rule with the owner's reserve (points 10 a, 10 b, 13 a, 13 b) ---


def test_the_room_check_passes_with_exactly_g8s_own_need_and_the_build_reserve_free(stand_in, archive, log):
    reader = StandInReader(stand_in, free=[NEED + RESERVE, FREE_BEFORE, FREE_AFTER])
    assert build(archive, log, reader) == BuildResult(IMAGE, FREE_BEFORE, FREE_AFTER)


@pytest.mark.parametrize(
    "free", [NEED + RESERVE - 1, NEED, 0, -1], ids=["one byte short", "no reserve", "zero", "below zero"]
)
def test_a_room_check_that_fails_refuses_no_room_before_any_other_read_or_docker_call(stand_in, archive, log, free):
    refused = refusal(stand_in, archive, log, StandInReader(stand_in, free=[free]))
    assert (refused.reason, str(refused)) == ("no_room", "no_room")
    assert stand_in.steps() == [ROOM_CHECK]
    assert not log.exists()


@pytest.mark.parametrize("merges", [MERGES, ()], ids=["merges", "no merges"])
def test_the_room_check_is_the_guards_own_and_its_answer_alone_decides(stand_in, archive, log, monkeypatch, merges):
    asked = []

    def answering(answer):
        def room_for_the_build(*args):
            asked.append(args)
            return answer
        return room_for_the_build

    # Refused on the guard's False, with all the room there is...
    reader = StandInReader(stand_in, free=[1024 * GiB])
    monkeypatch.setattr(release_owner_app_guards, "_room_for_the_build", answering(False))
    with pytest.raises(BuildRefused) as refused:
        build(archive, log, reader, merges=merges)
    assert refused.value.reason == "no_room"
    [(given_reader, given_pins, given_merges, reserve)] = asked
    assert (given_reader, given_pins, given_merges, reserve) == (reader, PINS, merges, RESERVE)
    assert given_reader is reader and given_merges is merges
    # ...and built on its True, with none: the build holds no second copy of G8's rule.
    monkeypatch.setattr(release_owner_app_guards, "_room_for_the_build", answering(True))
    assert build(archive, log, StandInReader(stand_in, free=[0, 0]), merges=merges) == BuildResult(IMAGE, 0, 0)
    assert stand_in.docker_calls() == [BUILD_CALL, INSPECT_CALL]


@pytest.mark.parametrize("read", ["environment_snapshot_bytes", "snapshots", "snapshot_bytes", "docker_free_bytes"])
def test_a_read_of_the_room_check_that_raises_refuses_room_unreadable_before_any_docker_call(
    stand_in, archive, log, read
):
    reader = StandInReader(stand_in, raises={read: TimeoutError(UNREADABLE)})
    refused = refusal(stand_in, archive, log, reader)
    assert (refused.reason, str(refused)) == ("room_unreadable", "room_unreadable")
    assert stand_in.steps() == [ROOM_CHECK]
    assert not log.exists()


def test_a_read_of_the_free_space_before_the_build_that_raises_refuses_room_unreadable(stand_in, archive, log):
    reader = StandInReader(stand_in, free=[FREE_AT_CHECK, OSError(errno.EIO, UNREADABLE)])
    refused = refusal(stand_in, archive, log, reader)
    assert (refused.reason, str(refused)) == ("room_unreadable", "room_unreadable")
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ]
    assert not log.exists()


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_a_process_control_exception_is_no_refusal_and_reaches_the_caller(stand_in, archive, log, stop):
    # The process stopping in the middle is the caller's to handle (point 16).
    with pytest.raises(stop):
        build(archive, log, StandInReader(stand_in, raises={"snapshots": stop()}))
    assert stand_in.docker_calls() == []


# --- the log: a new file of mode 0600 (points 10 c and 13 c) ---


def a_log_an_earlier_build_left(log: Path) -> Path:
    log.write_bytes(b"an earlier build's log\n")
    log.chmod(0o640)
    return log


def a_folder(log: Path) -> Path:
    log.mkdir()
    return log


def a_dangling_symlink(log: Path) -> Path:
    log.symlink_to(log.parent / "elsewhere.log")
    return log


def a_symlink_to_a_file(log: Path) -> Path:
    (log.parent / "elsewhere.log").write_bytes(b"not the build's\n")
    log.symlink_to(log.parent / "elsewhere.log")
    return log


@pytest.mark.parametrize(
    "make",
    [
        a_log_an_earlier_build_left, a_folder, a_dangling_symlink, a_symlink_to_a_file,
        lambda log: log.parent / "missing" / log.name, lambda log: "", lambda log: f"{log}\x00",
    ],
    ids=[
        "a log an earlier build left", "a folder", "a dangling symlink", "a symlink to a file",
        "a missing folder", "an empty path", "a NUL",
    ],
)
def test_a_log_path_that_exists_or_cannot_be_made_refuses_log_exists_before_any_docker_call(
    stand_in, archive, log, make
):
    path = make(log)
    before = entries(log.parent)
    refused = refusal(stand_in, archive, path)
    assert (refused.reason, str(refused)) == ("log_exists", "log_exists")
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ]
    assert entries(log.parent) == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_a_log_folder_the_build_cannot_write_refuses_log_exists_before_any_docker_call(stand_in, archive, log):
    log.parent.chmod(0o500)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == ("log_exists", "log_exists")
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ]
    assert not log.exists()


@pytest.mark.parametrize(
    "mask", [0o400, 0o200, 0o777, 0o000], ids=["owner read masked", "owner write masked", "all masked", "none masked"]
)
def test_the_log_is_0600_before_docker_runs_whatever_file_creation_mask_the_caller_has(
    stand_in, archive, log, monkeypatch, mask
):
    (stand_in.folder / "timeline.jsonl").touch()  # made under the usual mask, so the timeline stays readable
    umask, masks = os.umask, []
    monkeypatch.setattr(os, "umask", lambda value: masks.append(value) or umask(value))
    previous = umask(mask)
    try:
        result = build(archive, log, StandInReader(stand_in))
    finally:
        kept = umask(previous)
    assert result == BuildResult(IMAGE, FREE_BEFORE, FREE_AFTER)
    assert (kept, masks) == (mask, [])  # the caller's mask is left as it was, and the build sets none
    seen = stand_in.seen()
    assert seen["umask"] == mask  # docker ran under the caller's mask, with its log already of mode 0600
    assert seen["stdout_mode"] == stat.S_IMODE(log.stat().st_mode) == 0o600
    assert log.read_bytes() == b"".join(data for _fd, data in OUTPUT)


def test_a_log_whose_mode_cannot_be_set_is_closed_and_refuses_log_exists_before_any_docker_call(
    stand_in, archive, log, monkeypatch
):
    asked = []

    def refused_mode(fd, mode):
        status = os.fstat(fd)
        asked.append(((status.st_dev, status.st_ino), mode))
        raise OSError(errno.EPERM, UNREADABLE)

    monkeypatch.setattr(os, "fchmod", refused_mode)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == ("log_exists", "log_exists")
    made = log.stat()
    assert asked == [((made.st_dev, made.st_ino), 0o600)]  # asked of the descriptor of the new log ...
    assert descriptors_on(log) == []  # ... which is closed
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ]
    assert not (stand_in.folder / "seen.json").exists()
    assert log.read_bytes() == b""  # the caller removes the log (17 b)


# --- the docker call: not launched, failed, timed out (points 13 d to 13 f, 15 and 21 c) ---


def no_docker_on_path(stand_in: StandIn, archive: Path) -> Path:
    stand_in.docker.unlink()
    return archive


def a_docker_that_cannot_run(stand_in: StandIn, archive: Path) -> Path:
    stand_in.docker.chmod(0o644)
    return archive


def a_missing_archive(stand_in: StandIn, archive: Path) -> Path:
    archive.unlink()
    return archive


def a_folder_for_an_archive(stand_in: StandIn, archive: Path) -> Path:
    return archive.parent


@pytest.mark.parametrize(
    "make, number",
    [
        (no_docker_on_path, errno.ENOENT), (a_docker_that_cannot_run, errno.EACCES),
        (a_missing_archive, errno.ENOENT), (a_folder_for_an_archive, errno.EISDIR),
    ],
    ids=["no docker on PATH", "a docker that cannot run", "a missing archive", "a folder for an archive"],
)
def test_a_docker_call_that_does_not_launch_refuses_not_launched_with_its_error_number(
    stand_in, archive, log, make, number
):
    refused = refusal(stand_in, make(stand_in, archive), log)
    assert (refused.reason, str(refused)) == ("not_launched", f"not_launched: errno {number}, log lines 0")
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ]
    assert log.read_bytes() == b""


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_an_archive_the_build_cannot_read_refuses_not_launched_with_its_error_number(stand_in, archive, log):
    archive.chmod(0o000)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == ("not_launched", f"not_launched: errno {errno.EACCES}, log lines 0")
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ]
    assert log.read_bytes() == b""


@pytest.mark.parametrize("code", [1, 125])
def test_a_build_that_exits_nonzero_refuses_build_failed_with_its_exit_code_and_the_count_of_log_lines_only(
    stand_in, archive, log, code
):
    stand_in.output(FAILED_OUTPUT)
    stand_in.set(exit=code)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == ("build_failed", f"build_failed: exit code {code}, log lines 5")
    written = log.read_bytes()
    assert written == b"".join(data for _fd, data in FAILED_OUTPUT)
    assert len(written.splitlines()) == 5  # an independent count of the same log
    shown = "".join(traceback.format_exception(refused))
    assert not [line for line in written.splitlines() if line.decode("utf-8", "replace") in shown]
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ, BUILD_CALL]
    assert archive.exists() and log.exists()  # the caller removes both (17 b)


def test_a_build_that_a_signal_ends_refuses_build_failed_with_its_negative_exit_code(stand_in, archive, log):
    stand_in.set(signal=signal.SIGTERM)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == (
        "build_failed", f"build_failed: exit code {-signal.SIGTERM}, log lines 2"
    )


def test_a_build_that_fails_without_output_counts_zero_log_lines(stand_in, archive, log):
    stand_in.output([])
    stand_in.set(exit=1)
    assert str(refusal(stand_in, archive, log)) == "build_failed: exit code 1, log lines 0"


def test_an_empty_archive_reaches_docker_as_it_is(stand_in, archive, log):
    archive.write_bytes(b"")
    stand_in.set(exit=1)  # docker refuses a build context that is no tar
    assert str(refusal(stand_in, archive, log)) == "build_failed: exit code 1, log lines 2"
    assert stand_in.seen()["input"] == ""


def test_a_log_write_that_fails_after_the_log_is_open_counts_the_lines_the_log_holds(stand_in, archive, log):
    # The log's disk takes 30 bytes: the first line and 8 bytes of the second reach it, then docker cannot write.
    stand_in.output(FAILED_OUTPUT)
    stand_in.set(log_limit=30)
    refused = refusal(stand_in, archive, log)
    written = log.read_bytes()
    assert (len(written), len(written.splitlines())) == (30, 2)
    assert (refused.reason, str(refused)) == ("build_failed", "build_failed: exit code 1, log lines 2")


def test_an_image_an_earlier_build_left_under_the_tag_is_not_read_when_this_build_fails(stand_in, archive, log):
    stand_in.set(images={IMAGE: {"Config": {"Labels": {LABEL: COMMIT}}}}, exit=1)
    assert refusal(stand_in, archive, log).reason == "build_failed"
    assert stand_in.docker_calls() == [BUILD_CALL]


def test_a_build_that_runs_longer_than_its_limit_is_ended_and_refused_timed_out(stand_in, archive, log, monkeypatch):
    monkeypatch.setattr(release_owner_app_build, "BUILD_SECONDS", 2)
    stand_in.set(sleep=600)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == ("timed_out", "timed_out: limit 2 s, log lines 2")
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ, BUILD_CALL]
    with pytest.raises(ProcessLookupError):  # the docker process is ended, not left running
        os.kill(stand_in.seen()["pid"], 0)


# --- the build's process group: ended before the log is counted (points 10 d, 13 e, 13 f and 15) ---


@pytest.mark.parametrize(
    "state, message",
    [({"sleep": 600}, "timed_out: limit 2 s, log lines 2"), ({"exit": 1}, "build_failed: exit code 1, log lines 2")],
    ids=["timed out", "exit code 1"],
)
def test_a_build_that_ends_in_a_refusal_ends_its_whole_process_group_before_the_log_is_counted(
    stand_in, archive, log, monkeypatch, state, message
):
    # Docker's build client shares the log; left alone, it would write its last line 30 s after docker went away.
    monkeypatch.setattr(release_owner_app_build, "BUILD_SECONDS", 2)
    stand_in.set(**state, client={"delay": 30, "line": LAST_LINE.hex()})
    refused = refusal(stand_in, archive, log)
    seen = stand_in.seen()
    assert seen["client"] > 0 and seen["group"] == seen["session"] == seen["pid"]  # docker leads a group of its own
    assert running_in(seen["pid"]) == []  # no process of the group is left, the build client included
    assert str(refused) == message
    assert log.read_bytes() == b"".join(data for _fd, data in OUTPUT)  # the completed log, as it was counted


def test_a_last_line_the_build_client_writes_after_docker_is_killed_is_counted(stand_in, archive, log, monkeypatch):
    # The kill reaches docker first, and the build client writes its last line while it handles docker's exit.
    monkeypatch.setattr(release_owner_app_build, "BUILD_SECONDS", 2)
    killpg = os.killpg

    def docker_first(group, sig):
        if sig == signal.SIGKILL:
            os.kill(group, sig)  # the group's id is docker's process id
        else:
            killpg(group, sig)

    monkeypatch.setattr(os, "killpg", docker_first)
    stand_in.set(sleep=600, client={"delay": 0.3, "line": LAST_LINE.hex()})
    refused = refusal(stand_in, archive, log)
    assert running_in(stand_in.seen()["pid"]) == []
    assert (refused.reason, str(refused)) == ("timed_out", "timed_out: limit 2 s, log lines 3")
    assert log.read_bytes() == b"".join(data for _fd, data in OUTPUT) + LAST_LINE


# A write a process of the group is in the middle of when the kill comes lands after the kill. The tests below stand
# for it with a build client the kill does not reach: it writes its last line once docker has gone and a delay is over.


@pytest.mark.parametrize(
    "state, message",
    [({"sleep": 600}, "timed_out: limit 2 s, log lines 3"), ({"exit": 1}, "build_failed: exit code 1, log lines 3")],
    ids=["timed out", "exit code 1"],
)
def test_a_line_a_process_of_the_group_writes_however_long_after_the_kill_is_counted(
    stand_in, archive, log, monkeypatch, state, message
):
    # The module's clock reads an hour later at every reading: a time limit of the wait's own would be over at once.
    monkeypatch.setattr(release_owner_app_build, "BUILD_SECONDS", 2)
    clock = module_clock(monkeypatch, ahead=True)
    kill_docker_alone(monkeypatch, clock)
    stand_in.set(**state, client={"delay": 0.5, "line": LAST_LINE.hex()})
    refused = refusal(stand_in, archive, log)
    assert str(refused) == message
    assert log.read_bytes() == b"".join(data for _fd, data in OUTPUT) + LAST_LINE
    assert running_in(stand_in.seen()["pid"]) == []
    assert clock.slept and all(0.02 <= seconds <= 0.05 for seconds in clock.slept)  # it looks again, not busily


def test_a_line_a_process_of_the_group_writes_more_than_5_s_after_the_kill_is_counted(
    stand_in, archive, log, monkeypatch
):
    # On the real clock, past the 5 s an earlier version of the module waited for the group at most.
    killed = kill_docker_alone(monkeypatch, module_clock(monkeypatch, ahead=False))
    stand_in.set(exit=1, client={"delay": 6, "line": LAST_LINE.hex()})
    refused = refusal(stand_in, archive, log)
    assert str(refused) == "build_failed: exit code 1, log lines 3"
    assert log.read_bytes() == b"".join(data for _fd, data in OUTPUT) + LAST_LINE
    assert log.stat().st_mtime - killed[0] > 5
    assert running_in(stand_in.seen()["pid"]) == []


def test_docker_is_reaped_once_the_wait_for_its_group_is_over(stand_in, archive, log, monkeypatch):
    # The test holds docker's process, so nothing but the module can have reaped it.
    monkeypatch.setattr(release_owner_app_build, "BUILD_SECONDS", 2)
    module_clock(monkeypatch, ahead=True)
    wait, waited = subprocess.Popen.wait, []

    def recorded(process, timeout=None):
        waited.append(process)
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", recorded)
    stand_in.set(sleep=600)
    refused = refusal(stand_in, archive, log)
    [docker] = {process for process in waited if process.args == BUILD_CALL}
    assert (refused.reason, docker.returncode) == ("timed_out", -signal.SIGKILL)


@pytest.mark.live_system_guard_bypass  # the keeper, which docker's end leaves to PID 1, is no child of the test's
def test_a_process_of_the_group_that_has_ended_and_that_nobody_reaps_does_not_hold_the_count(
    stand_in, archive, log, monkeypatch
):
    # The keeper, which would reap it 600 s on, is killed once the build has returned.
    module_clock(monkeypatch, ahead=False)
    stand_in.set(exit=1, keeper=600)
    try:
        refused = refusal(stand_in, archive, log)
        seen = stand_in.seen()
        zombie = stat_fields(Path(f"/proc/{seen['zombie']}/stat"))
    finally:
        os.kill(stand_in.seen()["keeper"], signal.SIGKILL)
    assert str(refused) == "build_failed: exit code 1, log lines 2"
    assert (zombie[0], zombie[2]) == (b"Z", str(seen["pid"]).encode())  # still in the group, as it was at the count


@pytest.mark.skipif(os.uname().machine not in THREAD_EXIT, reason="the raw thread exit is known on x86_64 and aarch64")
def test_a_process_of_the_group_whose_first_thread_has_ended_can_still_write_from_another(
    stand_in, archive, log, monkeypatch
):
    # Its own stat file shows such a process as ended (Z); its second thread writes the last line.
    kill_docker_alone(monkeypatch, module_clock(monkeypatch, ahead=True))
    client = {"delay": 0.5, "line": LAST_LINE.hex(), "thread_exit": THREAD_EXIT[os.uname().machine]}
    stand_in.set(exit=1, client=client)
    refused = refusal(stand_in, archive, log)
    seen = stand_in.seen()
    assert bytes.fromhex(seen["client_stat"]).rpartition(b")")[2].split()[0] == b"Z"
    assert running_in(seen["pid"]) == []
    assert str(refused) == "build_failed: exit code 1, log lines 3"
    assert log.read_bytes() == b"".join(data for _fd, data in OUTPUT) + LAST_LINE


@pytest.mark.parametrize(
    "name",
    [") Z 1 <group> (", "ビルド-сборка"],
    ids=["spaces and parentheses, its group after an ended state", "multibyte, cut by the kernel inside a character"],
)
def test_the_command_name_of_a_process_of_the_group_does_not_change_whether_it_can_still_write(
    stand_in, archive, log, monkeypatch, name
):
    # Read up to its first ')', the first name shows an ended process of the group; the kernel keeps 15 bytes of a name.
    kill_docker_alone(monkeypatch, module_clock(monkeypatch, ahead=True))
    stand_in.set(exit=1, client={"delay": 0.5, "line": LAST_LINE.hex(), "name": name.encode().hex()})
    refused = refusal(stand_in, archive, log)
    seen = stand_in.seen()
    named = name.encode().replace(b"<group>", str(seen["pid"]).encode())[:15]
    assert b" (" + named + b") " in bytes.fromhex(seen["client_stat"])
    assert running_in(seen["pid"]) == []
    assert str(refused) == "build_failed: exit code 1, log lines 3"


@pytest.mark.live_system_guard_bypass  # the keeper, which docker's end leaves to PID 1, is no child of the test's
def test_an_entry_of_proc_that_ends_while_it_is_read_is_passed_over_alone(stand_in, archive, log, monkeypatch):
    # First in each listing of /proc and of a process's threads: a process that has ended and been reaped by the time
    # it is read. The group holds a zombie too, so passing over the build client along with it would count too early.
    kill_docker_alone(monkeypatch, module_clock(monkeypatch, ahead=True))
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    listdir, listed = os.listdir, []

    def an_ended_entry_first(path="."):
        names = listdir(path)
        if isinstance(path, str) and (path == "/proc" or path.startswith("/proc/") and path.endswith("/task")):
            listed.append(path)
            return [str(ended.pid), *names]
        return names

    monkeypatch.setattr(os, "listdir", an_ended_entry_first)
    stand_in.set(exit=1, keeper=600, client={"delay": 0.5, "line": LAST_LINE.hex()})
    try:
        refused = refusal(stand_in, archive, log)
    finally:
        os.kill(stand_in.seen()["keeper"], signal.SIGKILL)
    assert running_in(stand_in.seen()["pid"]) == []
    assert str(refused) == "build_failed: exit code 1, log lines 3"
    assert "/proc" in listed and any(path.endswith("/task") for path in listed)


@pytest.mark.parametrize("listing", ["without the group", "unreadable"])
def test_a_group_the_probe_finds_and_proc_does_not_show_is_waited_for_until_no_process_of_it_is_left(
    stand_in, archive, log, monkeypatch, listing
):
    # The group holds a zombie its keeper reaps 1 s on; /proc does not show it, or cannot be listed, as off Linux.
    module_clock(monkeypatch, ahead=True)
    listdir, listed = os.listdir, []

    def hidden(path="."):
        if path != "/proc":
            return listdir(path)
        listed.append(path)
        if listing == "unreadable":
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        return [name for name in listdir(path) if name != str(stand_in.seen()["zombie"])]

    monkeypatch.setattr(os, "listdir", hidden)
    stand_in.set(exit=1, keeper=1)
    refused = refusal(stand_in, archive, log)
    with pytest.raises(ProcessLookupError):  # it was counted once no process of the group was left
        os.killpg(stand_in.seen()["pid"], 0)
    assert str(refused) == "build_failed: exit code 1, log lines 2"
    assert listed


def test_a_build_that_succeeds_ends_no_process_of_its_group(stand_in, archive, log, monkeypatch):
    # Its log is not counted, so nothing waits for the group, and no process is ended.
    signals = []
    monkeypatch.setattr(os, "killpg", lambda group, sig: signals.append(sig))
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append(sig))
    assert build(archive, log, StandInReader(stand_in)) == BuildResult(IMAGE, FREE_BEFORE, FREE_AFTER)
    assert signals == []


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_a_stop_in_the_middle_of_the_build_kills_docker_alone_and_reaches_the_caller(
    stand_in, archive, log, monkeypatch, stop
):
    # The stop is the caller's to handle (point 16); docker is not left building, and no log is counted.
    wait, building, groups = subprocess.Popen.wait, [], []

    def stopped(process, timeout=None):
        if process.args != BUILD_CALL:
            return wait(process, timeout)
        building.append(process)
        raise stop()

    monkeypatch.setattr(subprocess.Popen, "wait", stopped)
    monkeypatch.setattr(os, "killpg", lambda group, sig: groups.append(sig))
    stand_in.set(sleep=600)
    with pytest.raises(stop):
        build(archive, log, StandInReader(stand_in))
    [docker] = building
    try:
        assert wait(docker, 10) == -signal.SIGKILL
    finally:
        docker.kill()  # no stand-in is left building when the assertion fails
    assert groups == []


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_a_stop_while_the_group_is_waited_for_reaches_the_caller(stand_in, archive, log, monkeypatch, stop):
    # The stop is the caller's to handle (point 16): it comes while the build client still runs, and is no refusal.
    clock = module_clock(monkeypatch, ahead=True)
    kill_docker_alone(monkeypatch, clock)
    running = []

    def stopped(seconds):
        running.extend(running_in(stand_in.seen()["pid"]))
        raise stop()

    monkeypatch.setattr(clock, "sleep", stopped)
    stand_in.set(exit=1, client={"delay": 1, "line": LAST_LINE.hex()})
    with pytest.raises(stop):
        build(archive, log, StandInReader(stand_in))
    assert running == [stand_in.seen()["client"]]
    assert descriptors_on(log) == []


# --- the image: its revision label is the commit (points 10 e, 13 g, 13 h and 21 d) ---


@pytest.mark.parametrize(
    "state",
    [{"makes_image": False}, {"inspect_prints": "not json"}, {"inspect_prints": "[]"}],
    ids=["no image", "no record", "an empty list"],
)
def test_an_image_whose_configuration_cannot_be_read_refuses_no_image(stand_in, archive, log, state):
    stand_in.set(**state)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == ("no_image", "no_image")
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ, BUILD_CALL, INSPECT_CALL]


@pytest.mark.parametrize(
    "state",
    [
        {"labels": {LABEL: OTHER}}, {"labels": {LABEL: COMMIT.upper()}}, {"labels": {LABEL: COMMIT + "\n"}},
        {"labels": {LABEL: COMMIT[:39] + "\x00"}}, {"labels": {LABEL: "ビルド"}}, {"labels": {LABEL: ""}},
        {"labels": {"org.opencontainers.image.version": COMMIT}}, {"labels": {}}, {"labels": None},
        {"inspect_prints": '[{"Config": null}]'},
    ],
    ids=[
        "another commit", "upper case", "a newline after", "a NUL", "multibyte", "empty",
        "the commit under another label", "no label", "labels null", "configuration null",
    ],
)
def test_a_label_that_differs_from_the_commit_or_is_missing_refuses_label_differs(stand_in, archive, log, state):
    stand_in.set(**state)
    refused = refusal(stand_in, archive, log)
    assert (refused.reason, str(refused)) == ("label_differs", "label_differs")
    # No free space is read after it, and no docker call removes the refused image: card 8 does (17 a).
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ, BUILD_CALL, INSPECT_CALL]


# --- the room after the build: read and returned (points 10 f, 10 g, 14 and 21 e) ---


def test_a_read_of_the_free_space_after_the_build_that_raises_gives_none_and_no_refusal(stand_in, archive, log):
    reader = StandInReader(stand_in, free=[FREE_AT_CHECK, FREE_BEFORE, OSError(errno.EIO, UNREADABLE)])
    assert build(archive, log, reader) == BuildResult(IMAGE, FREE_BEFORE, None)
    assert stand_in.steps() == [ROOM_CHECK, FREE_READ, BUILD_CALL, INSPECT_CALL, FREE_READ]


@pytest.mark.parametrize("before, after", [(0, 0), (-1, -1)], ids=["zero", "below zero"])
def test_the_readings_before_and_after_the_build_are_returned_as_read(stand_in, archive, log, before, after):
    reader = StandInReader(stand_in, free=[FREE_AT_CHECK, before, after])
    assert build(archive, log, reader) == BuildResult(IMAGE, before, after)


# --- the module makes every import when it loads (point 12) ---


@pytest.mark.parametrize(
    "state, reason",
    [
        ({}, None), ({"exit": 1}, "build_failed"),
        ({"exit": 1, "client": {"delay": 30, "line": LAST_LINE.hex()}}, "build_failed"),
        ({"exit": 1, "keeper": 1}, "build_failed"),
        ({"makes_image": False}, "no_image"), ({"labels": {}}, "label_differs"),
    ],
    ids=[
        "built", "build_failed", "build_failed with a build client", "build_failed with a zombie in the group",
        "no_image", "label_differs",
    ],
)
def test_the_build_imports_nothing_after_the_module_loaded(stand_in, archive, log, monkeypatch, state, reason):
    stand_in.set(**state)
    reader = StandInReader(stand_in)
    imported, real_import = [], builtins.__import__

    def recorded(name, globals=None, *args, **kwargs):
        if (globals or {}).get("__name__") == release_owner_app_build.__name__:
            imported.append(name)
        return real_import(name, globals, *args, **kwargs)

    outcome = None
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", recorded)
        try:
            build(archive, log, reader)
        except BuildRefused as refused:
            outcome = refused.reason
    assert (outcome, imported) == (reason, [])
