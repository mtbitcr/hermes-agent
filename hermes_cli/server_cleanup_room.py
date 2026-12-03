"""The room of both servers, read for the cleanup report.

`g8_margin` says how far Server 1 is from failing guard G8; `docker_margin` says how far
Docker's data folder on Server 2 is from the room a journeys refresh needs. Both only read: they
write, remove, prune and move nothing. A value that cannot be read is never a number and never
"met"; it comes back as `unreadable`, with the reason.

The rule of G8 is `_snapshot_fits` of `release_guards`, with its constant `MIN_FREE_DISK_BYTES`;
`g8_margin` asks that function for the boundary and holds no copy of the rule.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from hermes_cli.release_guards import MIN_FREE_DISK_BYTES, HostReader, Pins, _snapshot_fits

# The room before a journeys refresh: `guard_docker` needs 20 GiB at each call of stack_up.sh,
# also after the platform build of the refresh, which takes about 8 GiB (decision of 2026-12-02).
DOCKER_ROOM_KIB = 28 * 1024 * 1024
RUNNER_USER = "raphael-runner"
DOCKER_READ_TIMEOUT_SECONDS = 30
# The same read as `guard_docker`: Docker's data folder, then `df -Pk` of it in the C locale, with
# the header dropped only when the first line is the header. A failed `docker info`, an empty root
# and a failed `df` exit non-zero. The `x` after the output keeps the trailing newlines out of the
# command substitution's reach, so every line after the header is printed as df wrote it and more
# than one row, or a blank line after the row, is not an answer. A first line that is not the header
# prints a line that is not a data row.
DOCKER_DF_COMMAND = (
    "root=$(docker info --format '{{.DockerRootDir}}') || exit 1; "
    '[ -n "$root" ] || exit 1; '
    'out=$(LC_ALL=C df -Pk -- "$root"; status=$?; printf x; exit "$status") || exit 1; '
    'out=${out%x}; nl="\n"; first=${out%%"$nl"*}; '
    "set -f; IFS=' '; set -- $first; "
    'if [ "$first" != "$out" ] && '
    '[ "$*" = "Filesystem 1024-blocks Used Available Capacity Mounted on" ]; '
    "then printf '%s' \"${out#*\"$nl\"}\"; "
    "else printf '%s\\n' 'df: the first line is not the df -Pk header'; fi"
)

# Filesystem, 1024-blocks, used, available, capacity, mount point: the data line of `df -Pk`, read
# from the right of the filesystem: three integers and the capacity (`NN%`, or `-` where df leaves
# it undefined). POSIX lets the available field be negative. The filesystem and the mount point
# start with a character that is not a space and may hold spaces.
_DF_NUMBERS = re.compile(
    r"(?<= )([0-9]+) +([0-9]+) +(-?[0-9]+) +(?:[0-9]+%|-) +(?=[^\s\x00])", re.ASCII
)
_DF_LINE_TEXT = re.compile(r"[^\s\x00][^\x00\n]*\n?", re.ASCII)


def _df_available(answer: str) -> int | None:
    """The available field of a row of `df -Pk`, or None where the row is not one data line or
    where its columns can be read in more than one way with different available fields."""
    if _DF_LINE_TEXT.fullmatch(answer) is None:
        return None
    row = answer.removesuffix("\n")
    readings = set()
    start = 0
    while (found := _DF_NUMBERS.search(row, start)) is not None:
        try:
            readings.add(int(found.group(3)))
        except ValueError:  # more digits than the limit of int()
            return None
        start = found.start() + 1
    return readings.pop() if len(readings) == 1 else None


class ServerRun(Protocol):
    """Runs one command on Server 2 as `user`, bounded by `timeout` seconds, and returns what
    it wrote to standard output. A time-out raises `TimeoutError` or `subprocess.TimeoutExpired`.
    A command that exits non-zero raises (for example `subprocess.CalledProcessError`)."""

    def __call__(self, command: str, *, user: str, timeout: float) -> str: ...


@dataclass(frozen=True)
class RoomMargin:
    """A margin in `unit`, exact, or the reason it could not be read; never both, never neither.

    A margin below 0 is a real reading: the room is short by that much.
    """

    unit: str
    margin: int | None = None
    unreadable: str | None = None

    def __post_init__(self) -> None:
        if (self.margin is None) != bool(self.unreadable):
            raise ValueError("a room margin holds either a margin or an unreadable reason")

    @property
    def readable(self) -> bool:
        return self.margin is not None


def _unreadable(unit: str, reason: str) -> RoomMargin:
    return RoomMargin(unit=unit, unreadable=reason)


_PINS = Pins(new="x", prev="x")  # `_snapshot_fits` ignores the pins and the merges


class _RecordingReader:
    """Forwards each of the five reads of G8 to the live reader and records the answer."""

    def __init__(self, reader: HostReader) -> None:
        self._reader = reader
        self.answers: dict[str, object] = {}
        self.sizes: list[int] = []

    def environment_sync_available(self):
        answer = self._reader.environment_sync_available()
        self.answers["environment_sync_available"] = answer
        return answer

    def environment_snapshot_bytes(self):
        answer = self._reader.environment_snapshot_bytes()
        self.answers["environment_snapshot_bytes"] = answer
        return answer

    def snapshots(self):
        answer = list(self._reader.snapshots())
        self.answers["snapshots"] = answer
        return answer

    def snapshot_bytes(self, name):
        answer = self._reader.snapshot_bytes(name)
        self.sizes.append(answer)
        return answer

    def free_disk_bytes(self):
        answer = self._reader.free_disk_bytes()
        self.answers["free_disk_bytes"] = answer
        return answer


class _ReplayReader:
    """The recorded answers again, the free space replaced by `free`; it never asks the host."""

    def __init__(self, recorded: _RecordingReader, free: int) -> None:
        self._answers = recorded.answers
        self._sizes = iter(recorded.sizes)
        self._free = free

    def environment_sync_available(self):
        return self._answers["environment_sync_available"]

    def environment_snapshot_bytes(self):
        return self._answers["environment_snapshot_bytes"]

    def snapshots(self):
        return list(self._answers["snapshots"])

    def snapshot_bytes(self, name):
        return next(self._sizes)

    def free_disk_bytes(self):
        return self._free


def _smallest_free_that_fits(fits, free: int, passes: bool) -> int:
    """The smallest integer `f` with `fits(f)`, where `fits` is monotone and `fits(free) is
    passes`: an exponential search away from `free`, then a binary search, on integers."""
    step = 1
    if passes:
        high = free
        while fits(free - step):
            high = free - step
            step *= 2
        low = free - step
    else:
        low = free
        high = free + step
        while not fits(high):
            low = high
            step *= 2
            high = free + step
    while high - low > 1:
        middle = (low + high) // 2
        if fits(middle):
            high = middle
        else:
            low = middle
    return high


def g8_margin(reader: HostReader) -> RoomMargin:
    """Server 1's margin against guard G8, in bytes: 0 or more where G8 passes, below 0 where it
    fails. `_snapshot_fits` makes the reads, once each, through a recording adapter; its decision
    is then asked again on the recorded answers, with the free space as a probe, to find the
    least free space that passes. The margin is the free space read minus that boundary."""
    recorder = _RecordingReader(reader)
    try:
        passes = _snapshot_fits(recorder, _PINS, ())
    except Exception as exc:
        return _unreadable("bytes", f"a read of the host failed: {type(exc).__name__}: {exc}")
    answers = recorder.answers
    if "free_disk_bytes" not in answers:
        if "environment_sync_available" in answers and not answers["environment_sync_available"]:
            return _unreadable("bytes", "the environment sync is not available")
        environment = answers.get("environment_snapshot_bytes", 0)
        if environment is None:
            return _unreadable("bytes", "the environment is not found")
        return _unreadable("bytes", "G8 decided without a read of the free space")
    free = answers["free_disk_bytes"]

    def fits(probe: int) -> bool:
        return _snapshot_fits(_ReplayReader(recorder, probe), _PINS, ())

    return RoomMargin(unit="bytes", margin=free - _smallest_free_that_fits(fits, free, passes))


def docker_margin(run: ServerRun) -> RoomMargin:
    """Server 2's margin of Docker's data folder against 28 GiB, in KiB."""
    try:
        answer = run(DOCKER_DF_COMMAND, user=RUNNER_USER, timeout=DOCKER_READ_TIMEOUT_SECONDS)
    except (TimeoutError, subprocess.TimeoutExpired):
        return _unreadable(
            "KiB", f"the call to Server 2 timed out after {DOCKER_READ_TIMEOUT_SECONDS} seconds"
        )
    except Exception as exc:
        return _unreadable("KiB", f"the call to Server 2 failed: {type(exc).__name__}: {exc}")
    available = _df_available(answer) if isinstance(answer, str) else None
    if available is None:
        shown = repr(answer[:120]) if isinstance(answer, str) else type(answer).__name__
        return _unreadable("KiB", f"the answer of Server 2 is not one df -Pk data line: {shown}")
    return RoomMargin(unit="KiB", margin=available - DOCKER_ROOM_KIB)
