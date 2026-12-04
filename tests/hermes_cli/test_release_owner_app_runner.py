"""Tests for the runner of the owner app part of a release: its moves in order, the failure rule
and the recovery of a run that stopped midway (card 6 of the owner app release unit plan).

Every test drives a fake part that records each call and keeps the versions under the name and
under the backup name as OwnerAppHost's moves leave them, and a stub reader on which every owner
app guard holds. The runner's wait is replaced, so no test sleeps, and no test starts a process:
no docker, no server.
"""

from __future__ import annotations

import builtins
import importlib.util
import inspect
import logging
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from hermes_cli import release_owner_app_guards, release_runner
from hermes_cli import release_owner_app_runner as runner
from hermes_cli.release_guards import MIN_FREE_DISK_BYTES, Pins, RecordedMerge
from hermes_cli.release_host_actions import ReleaseHostActions
from hermes_cli.release_owner_app_host import OwnerAppHost, PutBack
from hermes_cli.release_runner import (
    READBACK_ATTEMPTS,
    READBACK_INTERVAL_SECONDS,
    Readback,
    ReleaseResult,
)

NEW = "5d41402abc4b2a76b9719d911017c592ae0f61c3"
PREV = "7c4a8d09ca3762af61e59520943dc26494f8941b"
THIRD = "e4d909c290d0fb1ca068ffaddf22cbd0dd4ac0e1"  # neither pin
LATER = "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3"  # the release after this one
PINS = Pins(new=NEW, prev=PREV)
REVIEWED_HEAD = "aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d"
REVIEWED_TREE = "2fd4e1c67a2d28fced849ee1bb76e7391b93eb12"
SNAPSHOT_BYTES = 3 * 1024**3
ENVIRONMENT_BYTES = 2 * 1024**3
# G8's own need. With exactly this much free, G8 holds only when the build reserve is 0.
G8_NEED = SNAPSHOT_BYTES + ENVIRONMENT_BYTES + MIN_FREE_DISK_BYTES
NEVER = 1000  # more failed health reads than any readback takes

OWNER_APP_METHODS = (
    "forward",
    "back",
    "forward_repeat",
    "remove_backup",
    "restore",
    "revision_is",
    "running_unrestarted",
    "health_ok",
)
HOST_STEPS = ("forward", "back", "forward_repeat", "remove_backup", "restore")


def image(commit: str) -> str:
    return f"{release_owner_app_guards.IMAGE}:{commit}"


def merges_of(pins: Pins) -> tuple[RecordedMerge, ...]:
    """The one reviewed merge on the stub reader's chain from `pins.prev` to `pins.new`."""
    return (RecordedMerge(pins.new, pins.prev, REVIEWED_HEAD, REVIEWED_TREE),)


MERGES = merges_of(PINS)

# The four moves of a run, each as the part is called and as the fake counts it, and the version
# the readback after it expects.
MOVE_IDS = ("forward", "back", "forward-again", "forward-repeat")
MOVE_CALLS = (
    ("forward", image(NEW)),
    ("back",),
    ("forward", image(NEW)),
    ("forward_repeat", image(NEW)),
)
MOVE_KEYS = (("forward", 1), ("back", 1), ("forward", 2), ("forward_repeat", 1))
EXPECTED = (NEW, PREV, NEW, NEW)
RUN_STEPS = (
    "guards",
    "forward",
    "readback",
    "back",
    "readback",
    "forward",
    "readback",
    "forward-repeat",
    "readback",
)


def one_read(expected: str) -> list[tuple[str, ...]]:
    """The part's calls of one read of the four readbacks, in their order."""
    return [
        ("revision_is", expected),
        ("running_unrestarted",),
        ("health_ok",),
        ("workspace_reads_ok",),
    ]


def ok(expected: str) -> Readback:
    return Readback(expected, {"R1-app": True, "R3-app": True, "R4-app": True, "R6": True})


def sick(expected: str) -> Readback:
    return Readback(expected, {"R1-app": True, "R3-app": True, "R4-app": False, "R6": True})


def moves_and_reads(stop: int, start: int = 0) -> list[tuple[str, ...]]:
    """The part's calls of the moves from `start` to `stop`, each read back once."""
    calls: list[tuple[str, ...]] = []
    for index in range(start, stop):
        calls += [MOVE_CALLS[index], *one_read(EXPECTED[index])]
    return calls


def host_steps(part: FakePart) -> list[tuple[str, ...]]:
    return [call for call in part.calls if call[0] in HOST_STEPS]


def raising(error: BaseException):
    def read(*arguments):
        raise error

    return read


STOPPED = "the release process was stopped"


def stop() -> SystemExit:
    """A process-control exception, as a stop of the release process raises it. It is not an
    error, so the guards let it through, but the runner's failure rule takes it like any other.
    Unlike KeyboardInterrupt, one that escapes fails its test and leaves the session running."""
    return SystemExit(STOPPED)


def guards(reader: StubReader | None = None, pins: Pins = PINS):
    """The guard results the owner app guards give on the stub reader, with a reserve of 0."""
    return release_owner_app_guards.prepare(
        reader or StubReader(pins), pins, merges_of(pins), build_reserve_bytes=0
    )


class FakePart:
    """The owner app part as the runner drives it: OwnerAppHost's moves and readbacks and the
    platform host's R6 on one object.

    It keeps the version under the name (`running`, None when no container has the name) and
    under the backup name (`backup`) as the host's moves leave them, and records each call in
    order. As the host does, a forward refuses while a backup is there, back and forward-repeat
    refuse without one, and the restore puts the backup back when the old version is not under
    the name already, and refuses when it is in neither place. A call in `raises`, keyed by the
    method and its count from 1, raises before it changes anything; a forward also in `halfway`
    first takes the old container to the backup name and leaves the name free. After a move or a
    restore, health reads False as many times as `unhealthy` holds for that call.
    """

    def __init__(self, running: str | None = PREV, backup: str | None = None, sick_reads: int = 0):
        self.running = running
        self.backup = backup
        self.calls: list[tuple[str, ...]] = []
        self.raises: dict[tuple[str, int], BaseException] = {}
        self.halfway: set[tuple[str, int]] = set()
        self.unhealthy: dict[tuple[str, int], int] = {}
        self._counts: Counter[str] = Counter()
        self._sick_reads = sick_reads

    def _call(self, method: str, *arguments: str) -> tuple[str, int]:
        self.calls.append((method, *arguments))
        self._counts[method] += 1
        key = (method, self._counts[method])
        if key in self.raises:
            if key in self.halfway:
                self.running, self.backup = None, self.running
            raise self.raises[key]
        return key

    def _moved(self, key: tuple[str, int], running: str | None, backup: str | None) -> None:
        self.running, self.backup = running, backup
        self._sick_reads = self.unhealthy.get(key, 0)

    # Moves.

    def forward(self, image: str) -> None:
        key = self._call("forward", image)
        if self.backup is not None:
            raise RuntimeError("docker refused: rename, exit 1")
        self._moved(key, _commit(image), self.running)

    def back(self) -> None:
        key = self._call("back")
        if self.backup is None:
            raise RuntimeError("no backup container to go back to")
        self._moved(key, self.backup, None)

    def forward_repeat(self, image: str) -> None:
        key = self._call("forward_repeat", image)
        if self.backup is None:
            raise RuntimeError("no backup container docker can put back as it was")
        self._moved(key, _commit(image), self.backup)

    def remove_backup(self) -> None:
        self._call("remove_backup")
        self.backup = None

    def restore(self, old_image: str) -> None:
        key = self._call("restore", old_image)
        old = _commit(old_image)
        if self.running == old:
            self._moved(key, old, self.backup)
        elif self.backup == old:
            self._moved(key, old, None)
        else:
            raise RuntimeError("no backup container on the old image to put back")

    # Readbacks.

    def revision_is(self, commit: str) -> bool:
        self._call("revision_is", commit)
        return self.running == commit

    def running_unrestarted(self) -> bool:
        self._call("running_unrestarted")
        return self.running is not None

    def health_ok(self) -> bool:
        self._call("health_ok")
        if self._sick_reads:
            self._sick_reads -= 1
            return False
        return self.running is not None

    def workspace_reads_ok(self) -> bool:
        self._call("workspace_reads_ok")
        return True


def _commit(image: str) -> str:
    return image.removeprefix(f"{release_owner_app_guards.IMAGE}:")


class StubReader:
    """The owner app guards' reads, answering so that every guard holds for `pins`: the running
    container on PREV's label and image, NEW on main with PREV its ancestor, one reviewed merge
    on the chain, the page check's lock unchanged and exactly G8's own need free. A test sets an
    answer otherwise on the instance."""

    def __init__(self, pins: Pins = PINS) -> None:
        self.pins = pins

    def running_revision_label(self) -> str | None:
        return self.pins.prev

    def running_image(self) -> str | None:
        return image(self.pins.prev)

    def on_main(self, commit: str) -> bool:
        return commit == self.pins.new

    def first_parent_chain(self, prev: str, new: str) -> list[str]:
        return [new]

    def commit_parents(self, commit: str) -> tuple[str, ...]:
        return (self.pins.prev, REVIEWED_HEAD)

    def commit_tree(self, commit: str) -> str:
        return REVIEWED_TREE

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        return (ancestor, descendant) == (self.pins.prev, self.pins.new)

    def changed_paths(self, prev: str, new: str) -> list[str]:
        return ["src/app/page.tsx"]

    def docker_free_bytes(self) -> int:
        return G8_NEED

    def snapshots(self) -> list[str]:
        return ["state-before-the-release"]

    def snapshot_bytes(self, name: str) -> int:
        return SNAPSHOT_BYTES

    def environment_snapshot_bytes(self) -> int | None:
        return ENVIRONMENT_BYTES


# Each owner app guard, failed by one answer of the stub reader, and the read it asks.
FAILED_GUARD = {
    "G1": ("running_revision_label", lambda *arguments: NEW),
    "G2": ("on_main", lambda *arguments: False),
    "G3": ("commit_tree", lambda *arguments: "a tree review never saw"),
    "G4": ("is_ancestor", lambda *arguments: False),
    "G5": ("changed_paths", lambda *arguments: [release_owner_app_guards.PAGE_CHECK_LOCK]),
    "G8": ("docker_free_bytes", lambda *arguments: G8_NEED - 1),
}


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds of each wait between two reads of a readback, in order: the runner's wait
    function is replaced with this record, so no test sleeps."""
    asked: list[float] = []
    monkeypatch.setattr(release_runner, "_wait", asked.append)
    return asked


@pytest.fixture(autouse=True)
def no_process(monkeypatch: pytest.MonkeyPatch):
    """No test here starts a process, so no docker and no command on a server: each attempt is
    refused and recorded, and the record must stay empty."""
    started: list[tuple] = []

    def refuse(*arguments, **settings):
        started.append(arguments)
        raise AssertionError("a test of the owner app runner started a process")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "system", refuse)
    yield started
    assert started == []


def run(part: FakePart, reader: StubReader | None = None) -> ReleaseResult:
    return runner.run_owner_app(part, reader or StubReader(), PINS, MERGES)


# --- the module: its moves, its readbacks and the names it takes from release_runner ---


def test_the_moves_are_tier_two_then_forward_repeat():
    assert runner.APP_MOVES == release_runner.TIER_MOVES[2] + ("forward-repeat",)


def test_the_four_readbacks_read_the_part_for_the_expected_version():
    part = FakePart(running=NEW)
    assert [name for name, _check in runner.APP_READBACKS] == ["R1-app", "R3-app", "R4-app", "R6"]
    assert [check(part, NEW) for _name, check in runner.APP_READBACKS] == [True] * 4
    assert [check(part, PREV) for _name, check in runner.APP_READBACKS] == [False, True, True, True]
    assert part.calls == one_read(NEW) + one_read(PREV)


@pytest.mark.parametrize(
    "name",
    [
        "TIER_MOVES",
        "READBACK_ATTEMPTS",
        "READBACK_INTERVAL_SECONDS",
        "Readback",
        "ReleaseResult",
        "ReadbackFailed",
        "_read_back",
        "_require",
    ],
)
def test_each_name_taken_from_release_runner_is_its_object(name):
    assert getattr(runner, name) is getattr(release_runner, name)


def test_the_readback_numbers_are_read_from_release_runner_when_the_module_loads(monkeypatch):
    """A small int is one object wherever it comes from, so the two numbers are proved apart: the
    module loads again while release_runner holds numbers that no copy in the module could be."""
    attempts, interval = int("1000003"), float("0.25")
    monkeypatch.setattr(release_runner, "READBACK_ATTEMPTS", attempts)
    monkeypatch.setattr(release_runner, "READBACK_INTERVAL_SECONDS", interval)
    name = "hermes_cli._owner_app_runner_probe"
    spec = importlib.util.spec_from_file_location(name, runner.__file__)
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, probe)
    spec.loader.exec_module(probe)
    assert probe.READBACK_ATTEMPTS is attempts
    assert probe.READBACK_INTERVAL_SECONDS is interval


def test_the_fake_part_has_the_interface_of_the_owner_app_host_and_r6():
    """The fake stands for OwnerAppHost's moves and readbacks and the platform host's R6, as the
    module's protocol of the part does: each method has the same parameters in all three."""

    def parameters(owner, method):
        return list(inspect.signature(getattr(owner, method)).parameters)

    for method in OWNER_APP_METHODS:
        assert parameters(FakePart, method) == parameters(OwnerAppHost, method), method
        assert parameters(runner.OwnerAppPart, method) == parameters(OwnerAppHost, method), method
    r6 = parameters(ReleaseHostActions, "workspace_reads_ok")
    assert parameters(FakePart, "workspace_reads_ok") == r6
    assert parameters(runner.OwnerAppPart, "workspace_reads_ok") == r6


# --- the guards ---


@pytest.mark.parametrize("guard", sorted(FAILED_GUARD))
def test_a_failed_guard_refuses_with_no_call_to_the_part(guard):
    reader, part = StubReader(), FakePart()
    method, answer = FAILED_GUARD[guard]
    setattr(reader, method, answer)
    result = run(part, reader)
    assert result == ReleaseResult("refused", ("guards",), guards(reader))
    assert [each.guard for each in result.guards if not each.ok] == [guard]
    assert part.calls == []


@pytest.mark.parametrize("guard", sorted(FAILED_GUARD))
def test_a_guard_whose_read_raises_refuses_with_no_call_to_the_part(guard):
    reader, part = StubReader(), FakePart()
    setattr(reader, FAILED_GUARD[guard][0], raising(TimeoutError("the read timed out")))
    result = run(part, reader)
    assert result.outcome == "refused" and result.steps == ("guards",)
    assert [each.guard for each in result.guards if not each.ok] == [guard]
    assert part.calls == []


def test_the_guards_are_asked_once_with_a_build_reserve_of_0(monkeypatch):
    """The spy sees the call; the stub reader's free space, exactly G8's own need, passes G8
    only with a reserve of exactly 0 (below 0 fails G8, above 0 needs more room)."""
    asked = []

    def spy(*arguments, **settings):
        asked.append((arguments, settings))
        return release_owner_app_guards.prepare(*arguments, **settings)

    monkeypatch.setattr(runner, "prepare", spy)
    reader = StubReader()
    result = run(FakePart(), reader)
    assert asked == [((reader, PINS, MERGES), {"build_reserve_bytes": 0})]
    assert result.outcome == "released" and all(each.ok for each in result.guards)


def test_no_recorded_merge_refuses_before_any_move():
    part = FakePart()
    result = runner.run_owner_app(part, StubReader(), PINS, ())
    assert result.outcome == "refused"
    assert [each.guard for each in result.guards if not each.ok] == ["G3"]
    assert part.calls == []


def test_an_empty_new_commit_refuses_before_any_move():
    part = FakePart()
    result = runner.run_owner_app(part, StubReader(), Pins(new="", prev=PREV), MERGES)
    assert result.outcome == "refused" and part.calls == []


def test_a_process_control_exception_in_a_guard_read_stops_the_run_before_any_move():
    """The guards fail a read that raises an error, but let a process-control exception stop
    their pass; it then stops the run, still before any call to the part."""
    reader, part = StubReader(), FakePart()
    reader.on_main = raising(stop())
    with pytest.raises(SystemExit):
        run(part, reader)
    assert part.calls == []


# --- a run: the moves in order, a readback after each, then the removal of the backup ---


def test_a_healthy_run_takes_the_four_moves_in_order_with_a_readback_after_each(waits):
    part = FakePart()
    result = run(part)
    assert result == ReleaseResult(
        "released", RUN_STEPS + ("remove backup",), guards(), tuple(ok(each) for each in EXPECTED)
    )
    assert [each.expected for each in result.readbacks] == [NEW, PREV, NEW, NEW]
    assert part.calls == [*moves_and_reads(4), ("remove_backup",)]
    assert (part.running, part.backup) == (NEW, None)
    assert waits == []


def test_a_readback_that_holds_on_its_third_read_lets_the_run_go_on(waits):
    part = FakePart()
    part.unhealthy[("forward", 1)] = 2
    result = run(part)
    assert result == ReleaseResult(
        "released", RUN_STEPS + ("remove backup",), guards(), tuple(ok(each) for each in EXPECTED)
    )
    assert part.calls == [
        MOVE_CALLS[0],
        *one_read(NEW) * 3,
        *moves_and_reads(4, start=1),
        ("remove_backup",),
    ]
    assert waits == [READBACK_INTERVAL_SECONDS] * 2


def test_a_check_that_raises_fails_its_read_and_the_next_read_decides(waits):
    part = FakePart()
    part.raises[("health_ok", 1)] = OSError("docker exec timed out")
    result = run(part)
    assert result.outcome == "released"
    assert result.readbacks[0] == ok(NEW)  # only the last read is recorded
    assert part.calls[:9] == [MOVE_CALLS[0], *one_read(NEW) * 2]
    assert waits == [READBACK_INTERVAL_SECONDS]


@pytest.mark.parametrize(
    "error", [RuntimeError("docker rm: exit 1"), stop()], ids=["error", "stop"]
)
def test_a_removal_of_the_backup_that_raises_ends_released_with_its_step(error):
    part = FakePart()
    part.raises[("remove_backup", 1)] = error
    result = run(part)
    assert result == ReleaseResult(
        "released",
        RUN_STEPS + ("remove backup", "remove backup failed"),
        guards(),
        tuple(ok(each) for each in EXPECTED),
    )
    assert part.calls == [*moves_and_reads(4), ("remove_backup",)]
    assert (part.running, part.backup) == (NEW, PREV)


# --- the failure rule ---


@pytest.mark.parametrize("error_type", [RuntimeError, PutBack])
@pytest.mark.parametrize("index", range(4), ids=MOVE_IDS)
def test_a_move_that_raises_restores_prev_and_reads_it_back(index, error_type, waits):
    part = FakePart()
    part.raises[MOVE_KEYS[index]] = error_type("docker refused: start, exit 1")
    result = run(part)
    assert result == ReleaseResult(
        "restored",
        RUN_STEPS[: 2 + 2 * index] + ("restore", "readback"),
        guards(),
        (*(ok(each) for each in EXPECTED[:index]), ok(PREV)),
        f"{error_type.__name__}: docker refused: start, exit 1",
    )
    assert part.calls == [
        *moves_and_reads(index),
        MOVE_CALLS[index],
        ("restore", image(PREV)),
        *one_read(PREV),
    ]
    assert (part.running, part.backup) == (PREV, None)
    assert waits == []


@pytest.mark.parametrize("index", range(4), ids=MOVE_IDS)
def test_a_readback_that_never_holds_restores_prev_after_readback_attempts_reads(index, waits):
    part = FakePart()
    part.unhealthy[MOVE_KEYS[index]] = NEVER
    result = run(part)
    expected = EXPECTED[index]
    assert result == ReleaseResult(
        "restored",
        RUN_STEPS[: 3 + 2 * index] + ("restore", "readback"),
        guards(),
        (*(ok(each) for each in EXPECTED[:index]), sick(expected), ok(PREV)),
        f"ReadbackFailed: R4-app did not hold on {expected}",
    )
    assert part.calls == [
        *moves_and_reads(index),
        MOVE_CALLS[index],
        *one_read(expected) * READBACK_ATTEMPTS,
        ("restore", image(PREV)),
        *one_read(PREV),
    ]
    assert waits == [READBACK_INTERVAL_SECONDS] * (READBACK_ATTEMPTS - 1)


@pytest.mark.parametrize("index", range(4), ids=MOVE_IDS)
def test_a_readback_after_the_restore_that_does_not_hold_ends_failed_with_no_call_after_it(
    index, waits
):
    part = FakePart()
    part.raises[MOVE_KEYS[index]] = PutBack("the container that took the place did not pass")
    part.unhealthy[("restore", 1)] = NEVER
    result = run(part)
    assert result == ReleaseResult(
        "failed",
        RUN_STEPS[: 2 + 2 * index] + ("restore", "readback"),
        guards(),
        (*(ok(each) for each in EXPECTED[:index]), sick(PREV)),
        "PutBack: the container that took the place did not pass",
    )
    assert part.calls == [
        *moves_and_reads(index),
        MOVE_CALLS[index],
        ("restore", image(PREV)),
        *one_read(PREV) * READBACK_ATTEMPTS,
    ]
    assert waits == [READBACK_INTERVAL_SECONDS] * (READBACK_ATTEMPTS - 1)


def test_a_restore_that_raises_is_kept_and_the_readback_after_it_is_one_read(waits):
    """A forward that stopped after it took the old container to the backup name, then a
    restore that raised: the restore's error is kept, PREV is read once and the run fails."""
    part = FakePart()
    part.raises[("forward", 1)] = RuntimeError("docker run: exit 125")
    part.halfway.add(("forward", 1))
    part.raises[("restore", 1)] = RuntimeError("docker start: exit 1")
    result = run(part)
    assert result == ReleaseResult(
        "failed",
        ("guards", "forward", "restore", "readback"),
        guards(),
        (Readback(PREV, {"R1-app": False, "R3-app": False, "R4-app": False, "R6": True}),),
        "RuntimeError: docker run: exit 125",
        ("RuntimeError: docker start: exit 1",),
    )
    assert part.calls == [MOVE_CALLS[0], ("restore", image(PREV)), *one_read(PREV)]
    assert waits == []


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (RuntimeError("docker start: exit 1"), "RuntimeError: docker start: exit 1"),
        (stop(), f"SystemExit: {STOPPED}"),
    ],
    ids=["error", "stop"],
)
def test_a_restore_that_raises_is_kept_and_the_readback_after_it_decides(error, text, waits):
    part = FakePart()
    part.raises[("forward", 2)] = RuntimeError("docker refused: rename, exit 1")
    part.raises[("restore", 1)] = error
    result = run(part)
    assert result == ReleaseResult(
        "restored",
        RUN_STEPS[:6] + ("restore", "readback"),
        guards(),
        (ok(NEW), ok(PREV), ok(PREV)),
        "RuntimeError: docker refused: rename, exit 1",
        (text,),
    )
    assert part.calls[-5:] == [("restore", image(PREV)), *one_read(PREV)]
    assert waits == []


def test_a_forward_that_stopped_halfway_is_restored(waits):
    part = FakePart()
    part.raises[("forward", 1)] = RuntimeError("docker run: exit 125")
    part.halfway.add(("forward", 1))
    result = run(part)
    assert result.outcome == "restored" and result.readbacks == (ok(PREV),)
    assert part.calls == [MOVE_CALLS[0], ("restore", image(PREV)), *one_read(PREV)]
    assert (part.running, part.backup) == (PREV, None)


def test_a_process_control_exception_from_a_move_runs_the_restore_too():
    part = FakePart()
    part.raises[("back", 1)] = stop()
    result = run(part)
    assert result.outcome == "restored" and result.error == f"SystemExit: {STOPPED}"
    assert result.steps == RUN_STEPS[:4] + ("restore", "readback")
    assert host_steps(part) == [MOVE_CALLS[0], ("back",), ("restore", image(PREV))]


@pytest.mark.parametrize(
    "message",
    ["", "docker a refusé : ça a échoué, 名前", "exit 1\x00after the NUL"],
    ids=["empty", "multibyte", "nul"],
)
def test_each_failure_text_is_kept_verbatim(message):
    part = FakePart()
    part.raises[("forward_repeat", 1)] = PutBack(message)
    part.raises[("restore", 1)] = RuntimeError(message)
    part.raises[("health_ok", 4)] = OSError(message)  # the one read after the restore
    result = run(part)
    assert result.outcome == "failed"
    assert result.error == f"PutBack: {message}"
    assert result.restore_errors == (f"RuntimeError: {message}",)
    assert result.readbacks[-1].errors == {"R4-app": f"OSError: {message}"}


def test_multibyte_and_nul_commits_reach_the_images_and_readbacks_verbatim():
    odd = Pins(new="nouvelle-été-名前-\x00-tip", prev="ancienne-\U0001f600-\x00")
    part = FakePart(running=odd.prev)
    result = runner.run_owner_app(part, StubReader(odd), odd, merges_of(odd))
    assert result.outcome == "released"
    assert host_steps(part) == [
        ("forward", image(odd.new)),
        ("back",),
        ("forward", image(odd.new)),
        ("forward_repeat", image(odd.new)),
        ("remove_backup",),
    ]
    assert [each.expected for each in result.readbacks] == [odd.new, odd.prev, odd.new, odd.new]


def test_a_part_without_r6_never_releases():
    """An owner app host alone, without the platform host's R6: R6 fails every read with its
    cause kept, so the run restores and ends failed."""
    part = FakePart()
    bare = SimpleNamespace(**{method: getattr(part, method) for method in OWNER_APP_METHODS})
    result = runner.run_owner_app(bare, StubReader(), PINS, MERGES)  # type: ignore[arg-type]
    assert result.outcome == "failed"
    assert result.steps == ("guards", "forward", "readback", "restore", "readback")
    for readback in result.readbacks:
        assert readback.checks["R6"] is False
        assert readback.errors["R6"].startswith("AttributeError: ")
    assert host_steps(part) == [MOVE_CALLS[0], ("restore", image(PREV))]


def test_the_runner_returns_the_outcome_and_tells_no_one(capsys, caplog):
    caplog.set_level(logging.DEBUG)
    part = FakePart()
    part.raises[("back", 1)] = PutBack("docker refused: start, exit 1")
    part.unhealthy[("restore", 1)] = NEVER
    assert run(part).outcome == "failed"
    assert runner.recover_owner_app(FakePart(running=THIRD), PINS).outcome == "failed"
    assert capsys.readouterr() == ("", "")
    assert caplog.records == []


# --- recovery ---


def test_recovery_at_new_reads_it_back_once_and_removes_the_backup(waits):
    part = FakePart(running=NEW, backup=PREV)
    result = runner.recover_owner_app(part, PINS)
    assert result == ReleaseResult("released", ("readback", "remove backup"), (), (ok(NEW),))
    assert part.calls == [("revision_is", NEW), *one_read(NEW), ("remove_backup",)]
    assert (part.running, part.backup) == (NEW, None)
    assert waits == []


def test_recovery_at_prev_reads_it_back_and_ends_restored_with_no_host_step(waits):
    part = FakePart(running=PREV)
    result = runner.recover_owner_app(part, PINS)
    assert result == ReleaseResult("restored", ("readback",), (), (ok(PREV),))
    assert part.calls == [("revision_is", NEW), ("revision_is", PREV), *one_read(PREV)]
    assert waits == []


def test_recovery_at_a_third_revision_restores_prev_and_ends_restored(waits):
    part = FakePart(running=THIRD, backup=PREV)
    result = runner.recover_owner_app(part, PINS)
    assert result.outcome == "restored"
    assert result.steps == ("restore", "readback") and result.guards == ()
    assert result.readbacks == (ok(PREV),) and result.restore_errors == ()
    assert result.error.startswith("ReadbackFailed: ")
    assert NEW in result.error and PREV in result.error
    assert part.calls == [
        ("revision_is", NEW),
        ("revision_is", PREV),
        ("restore", image(PREV)),
        *one_read(PREV),
    ]
    assert (part.running, part.backup) == (PREV, None)


def test_recovery_at_a_third_revision_with_nothing_to_restore_ends_failed(waits):
    part = FakePart(running=THIRD)
    result = runner.recover_owner_app(part, PINS)
    assert result.outcome == "failed"
    assert result.steps == ("restore", "readback") and result.guards == ()
    assert result.restore_errors == (
        "RuntimeError: no backup container on the old image to put back",
    )
    assert part.calls == [
        ("revision_is", NEW),
        ("revision_is", PREV),
        ("restore", image(PREV)),
        *one_read(PREV),
    ]
    assert waits == []


def test_recovery_reads_the_version_it_finds_once_with_no_repeat(waits):
    part = FakePart(running=NEW, backup=PREV, sick_reads=1)
    result = runner.recover_owner_app(part, PINS)
    assert result == ReleaseResult(
        "restored",
        ("readback", "restore", "readback"),
        (),
        (sick(NEW), ok(PREV)),
        f"ReadbackFailed: R4-app did not hold on {NEW}",
    )
    assert part.calls == [
        ("revision_is", NEW),
        *one_read(NEW),
        ("restore", image(PREV)),
        *one_read(PREV),
    ]
    assert waits == []


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (TimeoutError("docker inspect timed out"), "TimeoutError: docker inspect timed out"),
        (stop(), f"SystemExit: {STOPPED}"),
    ],
    ids=["error", "stop"],
)
def test_recovery_whose_first_read_raises_restores(error, text, waits):
    part = FakePart(running=NEW, backup=PREV)
    part.raises[("revision_is", 1)] = error
    result = runner.recover_owner_app(part, PINS)
    assert result == ReleaseResult("restored", ("restore", "readback"), (), (ok(PREV),), text)
    assert part.calls == [("revision_is", NEW), ("restore", image(PREV)), *one_read(PREV)]


def test_recovery_at_new_whose_removal_of_the_backup_raises_stays_released():
    part = FakePart(running=NEW, backup=PREV)
    part.raises[("remove_backup", 1)] = RuntimeError("docker rm: exit 1")
    result = runner.recover_owner_app(part, PINS)
    assert result == ReleaseResult(
        "released", ("readback", "remove backup", "remove backup failed"), (), (ok(NEW),)
    )
    assert (part.running, part.backup) == (NEW, PREV)


def _stopped_after(moves: int) -> FakePart:
    """The part as a run leaves it when its process stops right after its first `moves` moves."""
    part = FakePart()
    for method, *arguments in MOVE_CALLS[:moves]:
        getattr(part, method)(*arguments)
    part.calls.clear()
    return part


@pytest.mark.parametrize(
    ("moves", "outcome"),
    [(0, "restored"), (1, "released"), (2, "restored"), (3, "released"), (4, "released")],
    ids=["before-any-move", *(f"after-{each}" for each in MOVE_IDS)],
)
def test_recovery_after_a_run_stopped_between_two_moves_keeps_the_version_it_finds(moves, outcome):
    part = _stopped_after(moves)
    found = part.running
    first = runner.recover_owner_app(part, PINS)
    assert first.outcome == outcome
    assert (part.running, part.backup) == (found, None)
    assert host_steps(part) == ([("remove_backup",)] if found == NEW else [])

    part.calls.clear()
    second = runner.recover_owner_app(part, PINS)
    assert second == first
    assert (part.running, part.backup) == (found, None)
    assert [call for call in host_steps(part) if call[0] != "remove_backup"] == []


def test_recovery_after_a_run_stopped_inside_a_forward_restores_prev():
    """The process stopped after the forward took the old container to the backup name: nothing
    runs under the name, so recovery restores PREV, and a second recovery keeps it."""
    part = FakePart(running=None, backup=PREV)
    first = runner.recover_owner_app(part, PINS)
    assert first.outcome == "restored" and first.steps == ("restore", "readback")
    assert (part.running, part.backup) == (PREV, None)

    part.calls.clear()
    second = runner.recover_owner_app(part, PINS)
    assert second == ReleaseResult("restored", ("readback",), (), (ok(PREV),))
    assert host_steps(part) == []


def test_a_second_recovery_after_a_failed_one_changes_nothing_more():
    part = FakePart(running=THIRD)
    first = runner.recover_owner_app(part, PINS)
    second = runner.recover_owner_app(part, PINS)
    assert first.outcome == second.outcome == "failed"
    assert second == first
    assert (part.running, part.backup) == (THIRD, None)


# --- the limits the owner accepts ---


def test_a_backup_left_by_a_failed_removal_is_left_as_found_and_the_next_forward_refuses():
    """A failed removal leaves the run released and the backup there. The next release's
    recovery keeps its PREV with no host step, so the backup stays, and that release's forward
    refuses before anything stops: the restore keeps PREV, and a person removes the backup."""
    part = FakePart()
    part.raises[("remove_backup", 1)] = RuntimeError("docker rm: exit 1")
    assert run(part).outcome == "released"
    assert (part.running, part.backup) == (NEW, PREV)

    later = Pins(new=LATER, prev=NEW)
    part.calls.clear()
    assert runner.recover_owner_app(part, later) == ReleaseResult(
        "restored", ("readback",), (), (ok(NEW),)
    )
    assert host_steps(part) == [] and (part.running, part.backup) == (NEW, PREV)

    part.calls.clear()
    result = runner.run_owner_app(part, StubReader(later), later, merges_of(later))
    assert result.outcome == "restored"
    assert result.error == "RuntimeError: docker refused: rename, exit 1"
    assert host_steps(part) == [("forward", image(LATER)), ("restore", image(NEW))]
    assert (part.running, part.backup) == (NEW, PREV)


# --- imports ---


def test_a_run_and_a_recovery_import_nothing(monkeypatch):
    """Every import of the module happens when it loads: while the functions run, on each
    path, the import statement is never reached and no module loads."""
    real_import, imported = builtins.__import__, []

    def recording(name, globals=None, locals=None, fromlist=(), level=0):
        imported.append(name)
        return real_import(name, globals, locals, fromlist, level)

    refusing = StubReader()
    refusing.on_main = raising(TimeoutError("the read timed out"))
    restored, failed, removal = FakePart(), FakePart(), FakePart()
    restored.raises[("back", 1)] = PutBack("docker refused: start, exit 1")
    failed.raises[("forward", 1)] = RuntimeError("docker run: exit 125")
    failed.halfway.add(("forward", 1))
    failed.raises[("restore", 1)] = RuntimeError("docker start: exit 1")
    removal.raises[("remove_backup", 1)] = RuntimeError("docker rm: exit 1")
    loaded = set(sys.modules)
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", recording)
        outcomes = [
            run(FakePart()).outcome,
            run(FakePart(), refusing).outcome,
            run(restored).outcome,
            run(failed).outcome,
            run(removal).outcome,
            runner.recover_owner_app(FakePart(running=NEW, backup=PREV), PINS).outcome,
            runner.recover_owner_app(FakePart(running=PREV), PINS).outcome,
            runner.recover_owner_app(FakePart(running=THIRD, backup=PREV), PINS).outcome,
            runner.recover_owner_app(FakePart(running=THIRD), PINS).outcome,
        ]
    assert outcomes == [
        "released",
        "refused",
        "restored",
        "failed",
        "released",
        "released",
        "restored",
        "restored",
        "failed",
    ]
    assert imported == []
    assert set(sys.modules) - loaded == set()
