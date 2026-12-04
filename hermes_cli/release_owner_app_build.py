"""The owner app's image, built on the release host from one exact merge commit (owner app release plan, card 3).

build_image first checks G8's room for the build with the owner's build reserve, through the guards' own rule, and
reads Docker's free space. Then it makes the build's log as a new private file, and runs the one docker build with
the commit's git archive as the build context on its standard input, so no file of the archive is written to the
host. It checks that the new image's revision label is the commit and reads Docker's free space again. It returns the
image with both readings, or it refuses with one reason of the closed list of card 3. A refusal names its reason and,
for a docker build that did not succeed, the exit code, the error number or the limit, and the count of lines in the
log. It never holds a line of the log, a value of the environment or the text of an error, which can hold what the
build saw. The caller removes the build folder and the log. A refused image stays on the host until card 8 removes
old images.

When docker times out or fails, its whole process group, with the build client that shares the log, is killed, and
the log's lines are counted once no process of the group can still write to it: a killed process can finish a write it
was in the middle of. That wait has no time limit of its own. Linux's /proc tells a process that has ended, which stays
in its group until its parent reaps it, from one that can still write; where /proc does not tell, the wait lasts until
no process of the group is left. The log's mode is set on its descriptor, as the caller's file-creation mask filters
the mode a new file is made with.

Nothing calls this module yet: the release run starts it at the owner app's build (card 9). Every import is made at
load.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass

from hermes_cli import release_owner_app_guards, release_owner_app_host
from hermes_cli.release_guards import Pins, RecordedMerge
from hermes_cli.release_owner_app_guards import IMAGE, OwnerAppReader

BUILD_RESERVE_BYTES = 6 * 1024**3  # one build keeps 6 GiB free above G8's own need: the owner's answer to plan Q2
BUILD_SECONDS = 1800
REVISION_LABEL = "org.opencontainers.image.revision"

_COMMIT = re.compile(r"[0-9a-f]{40}")
_POLL_SECONDS = 0.05  # how often the wait after the kill looks at docker's group again


class BuildRefused(RuntimeError):
    """The build gave no checked image; `reason` is one of the closed list of card 3."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class BuildResult:
    """The built and checked image, and Docker's free space before and after its build (None: not read)."""

    image: str
    free_before: int
    free_after: int | None


def _build(archive: str | os.PathLike[str], commit: str, image: str, log: int) -> tuple[str, str]:
    """The one docker build: the archive is its standard input, the log its standard output and standard error.

    Docker leads a process group of its own, which the processes it starts, its build client among them, are in.
    Returns no reason when docker exits with zero, else the reason and its exit code, error number or limit, after a
    docker that timed out or failed is killed with its group and no process of the group can still write.
    """
    argv = ["docker", "build", "--build-arg", f"SOURCE_REVISION={commit}", "--tag", image, "-"]
    try:
        with open(archive, "rb") as context:
            docker = subprocess.Popen(argv, stdin=context, stdout=log, stderr=log, start_new_session=True)
    except OSError as error:  # docker, or the archive it reads, could not be opened
        return "not_launched", f"errno {error.errno}"
    try:
        code = docker.wait(timeout=BUILD_SECONDS)
    except subprocess.TimeoutExpired:
        code = None
    except BaseException:  # a stop in the middle of the build is the caller's (point 16): docker is not left building
        docker.kill()
        raise
    if code == 0:
        return "", ""
    _end(docker)
    if code is None:
        return "timed_out", f"limit {BUILD_SECONDS} s"
    return "build_failed", f"exit code {code}"


def _end(docker: subprocess.Popen) -> None:
    """Kill docker's process group, then wait, with no time limit of its own, until no process of it can still write
    to the log, and reap docker."""
    try:
        os.killpg(docker.pid, signal.SIGKILL)  # windows-footgun: ok — POSIX only: the release runs on Linux
        while True:
            docker.poll()  # reaps docker once it has ended: until then, it is in its group
            os.killpg(docker.pid, 0)  # windows-footgun: ok — POSIX only: the release runs on Linux; raises ProcessLookupError when no process of the group is left
            if _none_can_write(docker.pid):
                break
            time.sleep(_POLL_SECONDS)
    except ProcessLookupError:
        pass
    docker.wait()


def _none_can_write(group: int) -> bool:
    """Whether /proc shows processes of `group` and none of them can still write: every thread of each has ended, as
    in a process that has ended and is not reaped yet. A process whose first thread alone has ended shows as ended in
    its own stat file, but its other threads can still write. An entry of /proc that ends while it is read is passed
    over alone. Where /proc shows no process of the group, or cannot be listed, as off Linux, this is False."""
    try:
        pids = os.listdir("/proc")
    except OSError:
        return False
    shown = False
    for pid in pids:
        if not pid.isdigit() or _stat_field(f"/proc/{pid}/stat", 2) != str(group).encode():
            continue
        try:
            threads = os.listdir(f"/proc/{pid}/task")
        except OSError:  # the process ended, and was reaped, while /proc was read
            continue
        for thread in threads:
            state = _stat_field(f"/proc/{pid}/task/{thread}/stat", 0)
            if state is None:  # the thread ended while /proc was read
                continue
            if state not in (b"Z", b"X"):
                return False
            shown = True
    return shown


def _stat_field(path: str, index: int) -> bytes | None:
    """A field of a /proc stat file, counted from the first one after the command name, which can hold spaces and
    parentheses and ends at the file's last ')'; None when the file cannot be read or has no such field."""
    try:
        with open(path, "rb") as file:
            fields = file.read().rpartition(b")")[2].split()
    except OSError:
        return None
    return fields[index] if index < len(fields) else None


def _lines(log: int) -> int:
    """The count of lines the log holds, a last line without a newline included."""
    count, offset, last = 0, 0, b"\n"
    while chunk := os.pread(log, 1 << 20, offset):
        count, offset, last = count + chunk.count(b"\n"), offset + len(chunk), chunk[-1:]
    return count + (last != b"\n")


def build_image(
    archive: str | os.PathLike[str],
    commit: str,
    reader: OwnerAppReader,
    pins: Pins,
    merges: Sequence[RecordedMerge],
    *,
    log: str | os.PathLike[str],
) -> BuildResult:
    """Build raphael-workspace:<commit> from the commit's git archive, with G8's room checked before and read after.

    Each refusal is a BuildRefused raised outside the handler of the error it follows, so no error's text travels
    with it. bad_commit, no_room, room_unreadable and log_exists come before any docker call.
    """
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise BuildRefused("bad_commit")
    try:
        room = release_owner_app_guards._room_for_the_build(reader, pins, merges, BUILD_RESERVE_BYTES)
    except Exception:
        room = None
    if room is None:
        raise BuildRefused("room_unreadable")
    if not room:
        raise BuildRefused("no_room")
    try:
        free_before = reader.docker_free_bytes()
    except Exception:
        free_before = None
    if free_before is None:
        raise BuildRefused("room_unreadable")
    try:
        log_fd = os.open(log, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    except (OSError, ValueError):  # the path exists or cannot be made: an empty path or a NUL in it included
        log_fd = None
    else:
        try:
            os.fchmod(log_fd, 0o600)  # the caller's file-creation mask filters the mode open made the file with
        except OSError:  # the log cannot be made private: it is closed, and docker does not start
            os.close(log_fd)
            log_fd = None
    if log_fd is None:
        raise BuildRefused("log_exists")
    image = f"{IMAGE}:{commit}"
    try:
        reason, detail = _build(archive, commit, image, log_fd)
        lines = _lines(log_fd) if reason else 0
    finally:
        os.close(log_fd)
    if reason:
        raise BuildRefused(reason, f"{detail}, log lines {lines}")
    try:
        config = release_owner_app_host._image(image)
    except Exception:
        config = None
    if config is None:
        raise BuildRefused("no_image")
    labels = config.get("Labels")
    if not isinstance(labels, dict) or labels.get(REVISION_LABEL) != commit:
        raise BuildRefused("label_differs")
    try:
        free_after = reader.docker_free_bytes()
    except Exception:  # the image is built and checked: an unknown reading is no refusal
        free_after = None
    return BuildResult(image, free_before, free_after)
