"""The room of both servers, read for the cleanup report.

`g8_margin` says how far Server 1 is from failing guard G8; `docker_margin` says how far
Docker's data folder on Server 2 is from the room a journeys refresh needs. Both only read: they
write, remove, prune and move nothing. A value that cannot be read is never a number and never
"met"; it comes back as `unreadable`, with the reason.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from hermes_cli.release_guards import MIN_FREE_DISK_BYTES, HostReader

# The room before a journeys refresh: `guard_docker` needs 20 GiB at each call of stack_up.sh,
# also after the platform build of the refresh, which takes about 8 GiB (decision of 2026-12-02).
DOCKER_ROOM_KIB = 28 * 1024 * 1024
RUNNER_USER = "raphael-runner"
DOCKER_READ_TIMEOUT_SECONDS = 30
# The same read as `guard_docker`: Docker's data folder, then the one data line of `df -Pk`.
DOCKER_DF_COMMAND = "df -Pk \"$(docker info --format '{{.DockerRootDir}}')\" | tail -n 1"

# Filesystem, 1024-blocks, used, available, capacity, mount point: the data line of `df -Pk`.
_DF_DATA_LINE = re.compile(
    r"([^\s\x00]+) +([0-9]+) +([0-9]+) +([0-9]+) +([0-9]+)% +([^\x00\n]+)\n?",
    re.ASCII,
)


class ServerRun(Protocol):
    """Runs one command on Server 2 as `user`, bounded by `timeout` seconds, and returns what
    it wrote to standard output. A time-out raises `TimeoutError` or `subprocess.TimeoutExpired`."""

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


def g8_margin(reader: HostReader) -> RoomMargin:
    """Server 1's margin against guard G8, in bytes: 0 or more where G8 passes, below 0 where it
    fails. It makes the reads of `_snapshot_fits`, in its order."""
    try:
        if not reader.environment_sync_available():
            return _unreadable("bytes", "the environment sync is not available")
        environment = reader.environment_snapshot_bytes()
        if environment is None:
            return _unreadable("bytes", "the environment is not found")
        sizes = [reader.snapshot_bytes(name) for name in reader.snapshots()]
        newest = sizes.pop() if sizes else 0
        free = reader.free_disk_bytes()
    except Exception as exc:
        return _unreadable("bytes", f"a read of the host failed: {type(exc).__name__}: {exc}")
    return RoomMargin(
        unit="bytes", margin=free + sum(sizes) - (newest + environment + MIN_FREE_DISK_BYTES)
    )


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
    match = _DF_DATA_LINE.fullmatch(answer) if isinstance(answer, str) else None
    if match is None:
        shown = repr(answer[:120]) if isinstance(answer, str) else type(answer).__name__
        return _unreadable("KiB", f"the answer of Server 2 is not one df -Pk data line: {shown}")
    return RoomMargin(unit="KiB", margin=int(match.group(4)) - DOCKER_ROOM_KIB)
