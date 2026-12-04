"""The runner of the owner app part of a release: which move runs when, the readback after each,
the failure rule, and the recovery of a run that stopped midway (card 6 of the owner app release
unit plan).

`run_owner_app` asks the owner app guards first, with a build reserve of 0 because the image is
built before the cutover, and refuses before any move when one fails. It then takes the moves of
tier 2 and a forward-repeat (`APP_MOVES`), reads the version each move should leave back with the
four readbacks of `APP_READBACKS`, and removes the backup once the last readback held. From the
first move on, any failure, raised or read back, restores the old version and reads it back, as
`release_runner.run_release` does: the outcome is `restored` when that readback holds and `failed`
when it does not, and nothing is called after it (MASTER_PLAN item 197).

`recover_owner_app` finds the version a stopped run left under the name, reads it back once and
keeps it, as `release_runner.recover` does: the new one with its backup removed, the old one with
no host step. A version that is neither, or one that does not read back, is restored as in a run.

Every step goes through the part, `OwnerAppHost`'s moves and readbacks and the platform host's
readback R6 on one object; the module holds no command, no shell and no repository call. The
readback and its numbers are `release_runner`'s, taken by name and never copied. Every import
happens when the module loads, none while a function runs. Nothing imports the module before
card 9 of the plan, so it is dormant until then.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from hermes_cli.release_guards import GuardResult, Pins, RecordedMerge
from hermes_cli.release_owner_app_guards import IMAGE, OwnerAppReader, prepare
from hermes_cli.release_runner import (
    READBACK_ATTEMPTS,  # `_read_back` reads a started readback up to this many times,
    READBACK_INTERVAL_SECONDS,  # this many seconds apart.
    TIER_MOVES,
    Readback,
    ReadbackFailed,
    ReleaseResult,
    _read_back,
    _require,
)


class OwnerAppPart(Protocol):
    """The owner app part as the runner drives it: the moves and readbacks of `OwnerAppHost`
    and the platform host's readback R6, `workspace_reads_ok`, on one object."""

    def forward(self, image: str) -> None: ...

    def back(self) -> None: ...

    def forward_repeat(self, image: str) -> None: ...

    def remove_backup(self) -> None: ...

    def restore(self, old_image: str) -> None: ...

    def revision_is(self, commit: str) -> bool: ...

    def running_unrestarted(self) -> bool: ...

    def health_ok(self) -> bool: ...

    def workspace_reads_ok(self) -> bool: ...


# The moves of tier 2, then a forward-repeat: the new version, the old one, the new one again,
# and the new one made once more from the settings the backup keeps.
APP_MOVES = TIER_MOVES[2] + ("forward-repeat",)

# The checks of each readback, by name, each asked of the part for the version expected.
# `_read_back` is typed for the platform host, and it hands the host to these checks only, so
# the part reads back with it: hence the `type: ignore[arg-type]` at each of its calls.
APP_READBACKS: tuple[tuple[str, Callable[[OwnerAppPart, str], bool]], ...] = (
    ("R1-app", lambda part, expected: part.revision_is(expected)),
    ("R3-app", lambda part, expected: part.running_unrestarted()),
    ("R4-app", lambda part, expected: part.health_ok()),
    ("R6", lambda part, expected: part.workspace_reads_ok()),
)


def _image(commit: str) -> str:
    return f"{IMAGE}:{commit}"


def _forward(part: OwnerAppPart, pins: Pins) -> str:
    part.forward(_image(pins.new))
    return pins.new


def _back(part: OwnerAppPart, pins: Pins) -> str:
    part.back()
    return pins.prev


def _forward_repeat(part: OwnerAppPart, pins: Pins) -> str:
    part.forward_repeat(_image(pins.new))
    return pins.new


# Each move of `APP_MOVES`, run on the part; it gives the version its readback expects.
_MOVES: dict[str, Callable[[OwnerAppPart, Pins], str]] = {
    "forward": _forward,
    "back": _back,
    "forward-repeat": _forward_repeat,
}


def run_owner_app(
    part: OwnerAppPart,
    reader: OwnerAppReader,
    pins: Pins,
    merges: Sequence[RecordedMerge],
) -> ReleaseResult:
    """Release the owner app part from `pins.prev` to `pins.new`, or refuse, restore or fail.

    The guards are asked once, and a failed one refuses before any move. Each move of
    `APP_MOVES` is read back until it holds, up to `READBACK_ATTEMPTS` reads. Any failure from
    the first move on, `PutBack` and a readback that did not hold included, runs the restore of
    `pins.prev` and its readback, and nothing after them. A removal of the backup that raises
    adds its step and leaves the outcome `released`.
    """
    steps = ["guards"]
    # The image is built before the cutover, so the guards keep no room for a build.
    guards = prepare(reader, pins, merges, build_reserve_bytes=0)
    if not all(result.ok for result in guards):
        return ReleaseResult("refused", tuple(steps), guards)
    readbacks: list[Readback] = []
    try:
        for move in APP_MOVES:
            steps.append(move)
            expected = _MOVES[move](part, pins)
            _require(_read_back(part, expected, steps, readbacks, APP_READBACKS, started=True))  # type: ignore[arg-type]
    except BaseException as failure:
        return _restore(part, pins, failure, steps, guards, readbacks)
    return _released(part, steps, guards, readbacks)


def recover_owner_app(part: OwnerAppPart, pins: Pins) -> ReleaseResult:
    """Keep the version a stopped run left under the name, or restore `pins.prev`.

    The version found is read back once, with no repeat. The new one that holds stays and its
    backup goes; the old one that holds stays with no host step. Any failure, a third version
    included, runs the restore of a run, with no guards.
    """
    steps: list[str] = []
    readbacks: list[Readback] = []
    try:
        if part.revision_is(pins.new):
            found = pins.new
        elif part.revision_is(pins.prev):
            found = pins.prev
        else:
            raise ReadbackFailed(f"the owner app runs neither NEW {pins.new} nor PREV {pins.prev}")
        _require(_read_back(part, found, steps, readbacks, APP_READBACKS))  # type: ignore[arg-type]
    except BaseException as failure:
        return _restore(part, pins, failure, steps, (), readbacks)
    if found == pins.new:
        return _released(part, steps, (), readbacks)
    return ReleaseResult("restored", tuple(steps), (), tuple(readbacks))


def _restore(
    part: OwnerAppPart,
    pins: Pins,
    failure: BaseException,
    steps: list[str],
    guards: tuple[GuardResult, ...],
    readbacks: list[Readback],
) -> ReleaseResult:
    """Put `pins.prev` back under the name after `failure` and read it back; nothing follows.

    An exception of the restore is kept, and the readback after it is then one read: that
    readback, not the restore, decides between `restored` and `failed`.
    """
    steps.append("restore")
    restore_errors: tuple[str, ...] = ()
    try:
        part.restore(_image(pins.prev))
    except BaseException as error:
        restore_errors = (_text(error),)
    started = not restore_errors
    readback = _read_back(part, pins.prev, steps, readbacks, APP_READBACKS, started=started)  # type: ignore[arg-type]
    return ReleaseResult(
        "restored" if readback.ok else "failed",
        tuple(steps),
        guards,
        tuple(readbacks),
        error=_text(failure),
        restore_errors=restore_errors,
    )


def _released(
    part: OwnerAppPart,
    steps: list[str],
    guards: tuple[GuardResult, ...],
    readbacks: list[Readback],
) -> ReleaseResult:
    """Remove the backup once the last readback held. A removal that raises adds its step and
    nothing else."""
    steps.append("remove backup")
    try:
        part.remove_backup()
    except BaseException:
        steps.append("remove backup failed")
    return ReleaseResult("released", tuple(steps), guards, tuple(readbacks))


def _text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"
