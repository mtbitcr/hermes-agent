"""The release runner: guards, cutover, the tier's moves, and a readback after every move; and the
recovery of a release that stopped midway.

Like the guards, these steps come from the per-release wrapper script on the release server and
now run against a host adapter, `ReleaseHost`. Pins, the tier and the batch's recorded merges
are arguments; nothing here reads the release record yet.

Design rule (K6): every import this module needs happens when it loads, before any cutover,
and no function imports anything. Once the units stop, the checkout on disk is swapped under
the running process, so a late import would load code from the version being installed
instead of the one running the release.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from hermes_cli.release_job_script import JobScriptMove

from hermes_cli.release_guards import (
    GATEWAY_UNIT,
    SERVE_UNIT,
    GuardResult,
    HostReader,
    Pins,
    RecordedMerge,
    prepare,
)

PLATFORM_UNITS = (GATEWAY_UNIT, SERVE_UNIT)
SANDBOX_TUNNEL_UNIT = "sandbox-tunnel"
KEEP_SNAPSHOTS = 1

# Freshly started units need not answer at once, so a readback after a start of the units reads
# the whole host again until every check holds, as the manual release wrapper does: at most
# READBACK_ATTEMPTS reads, READBACK_INTERVAL_SECONDS apart. Release and recovery share it.
READBACK_ATTEMPTS = 12
READBACK_INTERVAL_SECONDS = 5

# Tier 2 rehearses the way back before settling forward. Tiers 0 and 1 only go forward; if a
# readback after that fails, the failure rule brings them back.
TIER_MOVES: dict[int, tuple[str, ...]] = {
    0: ("forward",),
    1: ("forward",),
    2: ("forward", "back", "forward"),
}


class ReleaseHost(HostReader, Protocol):
    """Everything the runner asks of the release host, on top of the guards' reads.

    The readback reads answer False, rather than raising, when the host does not answer. A read
    that raises anyway counts as a failed check.
    """

    def unit_active(self, unit: str) -> bool: ...

    def health_ok(self) -> bool:
        """The local health endpoint answers ok."""

    def workspace_reads_ok(self) -> bool:
        """A projects list and one board read both succeed from inside the Workspace container."""

    def fleet_version(self) -> str:
        """The version the running gateways report."""

    def stop_units(self, units: Sequence[str]) -> None: ...

    def start_units(self, units: Sequence[str]) -> None: ...

    def checkout(self, commit: str) -> None: ...

    def restore_config(self) -> None:
        """Put the named configuration snapshot, the one G11 compared, back in place."""

    def write_route_entries(self) -> None:
        """Write the planned route entries into the live configuration files, each from its saved
        copy. With no planned change nothing is read or written. Raises when a change cannot be
        written, and no file is written unless every change was checked and each planned live
        file still equals its saved copy."""

    def expected_config(self, version: str, snapshot: Mapping[str, str]) -> dict[str, str]:
        """The digests of the live configuration as a readback of ``version`` expects them: the
        snapshot's, with the planned entries added for NEW alone. Reads only the saved copies."""

    def take_snapshot(self, name: str) -> None:
        """Copy every application database and configuration file, WAL checkpointed first."""

    def delete_snapshot(self, name: str) -> None: ...

    def sync_environment(self) -> None:
        """Sync the platform environment in place from the checkout's lock file, frozen and
        inexact, with the all extra and no default groups. Raises when uv does not finish."""

    def environment_matches_lock(self) -> bool:
        """Every package the checkout's lock file names for this host is installed at its locked
        version. Packages outside the lock, such as those installed on demand, may stay."""

    def environment_differences(self) -> Sequence[str]:
        """Each package the checkout's lock file names for this host that is not installed at its
        locked version, by normalised name and with names and versions only: "NAME expected
        LOCKED, installed VERSION", or "NAME expected LOCKED, missing". Raises
        EnvironmentUnreadable, with a short reason, when the comparison cannot be read."""

    def take_environment_snapshot(self, name: str) -> None:
        """Copy the real folder the platform environment's link names, as the way back."""

    def restore_environment(self) -> None:
        """Move the environment snapshot this release took back into the same real folder. With
        no snapshot taken, the environment never changed and nothing moves."""

    def delete_environment_snapshot(self, name: str) -> None: ...


@dataclass(frozen=True)
class Readback:
    """What one readback saw, checked against the version the host should now be running.

    A read that raises fails its check; `errors` keeps its cause, "Type: message", under the
    check's name, as evidence for the release journal and the operator.
    """

    expected: str
    checks: Mapping[str, bool]
    errors: Mapping[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(self.checks.values())


READBACKS: tuple[tuple[str, Callable[[ReleaseHost, str], bool]], ...] = (
    ("R1", lambda host, expected: host.checkout_head() == expected),
    ("R2", lambda host, expected: host.venv_import_root() == host.checkout_root()),
    ("R3", lambda host, expected: all(host.unit_active(unit) for unit in PLATFORM_UNITS)),
    ("R4", lambda host, expected: host.health_ok()),
    ("R5", lambda host, expected: host.unit_active(SANDBOX_TUNNEL_UNIT)),
    ("R6", lambda host, expected: host.workspace_reads_ok()),
    ("fleet version", lambda host, expected: host.fleet_version() == expected),
    # After each move the live configuration equals the saved snapshot with the planned entries
    # for NEW, and the saved snapshot itself for PREV: the restore puts that snapshot back.
    (
        "configuration",
        lambda host, expected: host.live_config()
        == host.expected_config(expected, host.named_config_snapshot()),
    ),
    # The platform environment holds the checked-out lock file's packages.
    ("environment", lambda host, expected: host.environment_matches_lock()),
    # Each route the release's plan adds answers on the local listener for each of its roles
    # (plan 2.6). Only a readback of NEW asks it, and only when the plan adds an entry (_asked).
    ("routes", lambda host, expected: host.routes_answer(expected)),
)
# Recovery compares the configuration only when NEW's configuration snapshot may exist (see
# recover). Without it, the check is left out, or counts as not held.
_NO_CONFIGURATION = tuple(read for read in READBACKS if read[0] != "configuration")
_CONFIGURATION_NOT_HELD = (*_NO_CONFIGURATION, ("configuration", lambda host, expected: False))
# A release with a job script move reads its state back too: the published file on NEW, the
# baseline on any other version. A release without one reads back as before.
_JOB_SCRIPT_READ = ("job script", lambda host, expected: host.job_script.holds(expected))


@dataclass(frozen=True)
class _WithJobScript:
    """The release host with its batch's one job script move (release_job_script), which the
    forward move applies before its start, the back steps reverse before theirs, and every
    readback reads. Every other name is the host's own."""

    host: ReleaseHost
    job_script: JobScriptMove

    def __getattr__(self, name: str):
        return getattr(self.host, name)


def _with_job_script(
    host: ReleaseHost, job_script: JobScriptMove | None, reads: Sequence
) -> tuple[ReleaseHost, tuple]:
    if job_script is None:
        return host, tuple(reads)
    return _WithJobScript(host, job_script), (*reads, _JOB_SCRIPT_READ)


@dataclass(frozen=True)
class ReleaseResult:
    """How a release ended, with every step and readback on the way.

    `outcome` is "refused" (a guard failed and nothing was written), "released", "restored" (a
    failure after cutover was undone and PREV read back), or "failed" (the readback after the
    restore did not hold either, so the host needs a person). `error` is the failure that started
    the restore, and `restore_errors` holds every failure inside the restore.
    """

    outcome: str
    steps: tuple[str, ...]
    guards: tuple[GuardResult, ...]
    readbacks: tuple[Readback, ...] = ()
    error: str = ""
    restore_errors: tuple[str, ...] = ()


class ReadbackFailed(Exception):
    """A readback after a move did not hold. The failure rule treats it like any other error."""


class EnvironmentMismatch(ReadbackFailed):
    """The environment did not match the lock file after its sync, before any unit started."""


class EnvironmentUnreadable(ReadbackFailed):
    """The environment's comparison with the lock file could not be read. Its message is a short
    reason, which names no path, address or setting."""


class RouteNotProven(ReadbackFailed):
    """A route the release's plan adds did not prove itself for a role on the local listener
    (plan 2.6). Its message is the owner's sentence: the route, the role, the verdict word and the
    status, and never a path, an address or a key."""

    def __init__(self, route: str, role: str, verdict: str, status: int | str) -> None:
        super().__init__(
            f"The route {route} did not answer for role {role} after the release: "
            f"{verdict} ({status})."
        )
        self.route, self.role, self.verdict, self.status = route, role, verdict, status


def route_not_proven(readbacks: Sequence[Readback]) -> str:
    """The sentence of the last readback whose routes check found a route not proven, or "". Any
    other error there may name a path or a key, so it gives none."""
    prefix = f"{RouteNotProven.__name__}: "
    for readback in reversed(readbacks):
        error = readback.errors.get("routes", "")
        if error.startswith(prefix):
            return error[len(prefix):]
    return ""


# An environment mismatch names at most this many differing packages, then how many more.
DIFFERENCES_SHOWN = 10


def run_release(
    host: ReleaseHost,
    pins: Pins,
    tier: int,
    merges: Sequence[RecordedMerge],
    *,
    job_script: JobScriptMove | None = None,
) -> ReleaseResult:
    """Run one release of the batch's tier, from PREV to NEW, with the batch's bound job script
    move when it has one."""
    moves = TIER_MOVES[tier]
    steps = ["guards"]
    guards = prepare(host, pins, merges)
    if not all(result.ok for result in guards):
        return ReleaseResult("refused", tuple(steps), guards)
    host, reads = _with_job_script(host, job_script, READBACKS)

    readbacks: list[Readback] = []
    # From the stop on, any failure, raised or read back, takes the host back to PREV and its
    # configuration and reads back again.
    try:
        steps.append("stop")
        host.stop_units(PLATFORM_UNITS)
        steps.append("snapshot")
        _snapshot(host, pins)
        for move in moves:
            steps.append(move)
            expected = MOVES[move](host, pins)
            asked = _asked(host, expected, pins, reads)
            _require(_read_back(host, expected, steps, readbacks, asked, started=True))
        # The last move already brought both units up on NEW, so this start changes nothing on a
        # healthy host; it closes the sequence the way the plan lays it out, after the same proof
        # as every other start.
        steps.append("start")
        _prove_start(host, pins.new)
        host.start_units(PLATFORM_UNITS)
        asked = _asked(host, pins.new, pins, reads)
        _require(_read_back(host, pins.new, steps, readbacks, asked, started=True))
    except BaseException as failure:
        steps.append("restore")
        restore_errors, started, script_restored = _restore(host, pins)
        asked = _asked(host, pins.prev, pins, reads)
        restored = _read_back(host, pins.prev, steps, readbacks, asked, started=started).ok
        return ReleaseResult(
            "restored" if restored and script_restored else "failed",
            tuple(steps),
            guards,
            tuple(readbacks),
            f"{type(failure).__name__}: {failure}",
            restore_errors,
        )
    return ReleaseResult("released", tuple(steps), guards, tuple(readbacks))


def recover(
    host: ReleaseHost, pins: Pins, *, saved: bool = True, job_script: JobScriptMove | None = None
) -> ReleaseResult:
    """Bring the host back after a release stopped midway, to exactly PREV or exactly NEW.

    The checked-out version is read back when it is PREV or NEW, and kept when the readback holds:
    NEW ends released, PREV restored. Otherwise the merged restore steps run and PREV is read
    back, and the outcome is failed when that fails too. Recovery never checks NEW out, and asks
    no guard: the release asked them all before its cutover. As in a release, the readback after
    the restore steps, once their start of the units went through, reads until every check
    holds, at most READBACK_ATTEMPTS times; the first readback, of the host as recovery finds
    it, follows no start and reads once.

    The live configuration is compared with NEW's configuration snapshot unless ``saved`` is False:
    the caller's readback of its path found no such name, which alone proves it was not published.
    The release publishes it before its cutover, so without it PREV is read back without the
    configuration and, when that holds, kept with no host step. Any other readback then counts the
    configuration as not held.

    ``job_script`` is the move the release recorded, read from the same transaction record: every
    readback reads its state too, and the restore steps put its baseline back. It is never applied
    forward here.
    """
    steps: list[str] = []
    readbacks: list[Readback] = []
    host, reads = _with_job_script(host, job_script, READBACKS if saved else _CONFIGURATION_NOT_HELD)
    try:
        head = host.checkout_head()
        if head not in (pins.new, pins.prev):
            raise ReadbackFailed(f"the checkout is at {head}, neither PREV nor NEW")
        first = reads
        if head == pins.prev and not saved:
            first = _with_job_script(host, job_script, _NO_CONFIGURATION)[1]
        _require(_read_back(host, head, steps, readbacks, _asked(host, head, pins, first)))
    except BaseException as failure:
        steps.append("restore")
        restore_errors, started, script_restored = _restore(host, pins)
        asked = _asked(host, pins.prev, pins, reads)
        restored = _read_back(host, pins.prev, steps, readbacks, asked, started=started).ok
        return ReleaseResult(
            "restored" if restored and script_restored else "failed",
            tuple(steps),
            (),
            tuple(readbacks),
            f"{type(failure).__name__}: {failure}",
            restore_errors,
        )
    outcome = "released" if head == pins.new else "restored"
    return ReleaseResult(outcome, tuple(steps), (), tuple(readbacks))


def take_back(host: ReleaseHost, pins: Pins, *, job_script: JobScriptMove | None = None) -> ReleaseResult:
    """Take a released platform part back to PREV: its batch's owner app part was refused or
    restored after it, in the release or in its recovery (owner app release plan, card 10).

    The way back is the failure rule's: every step of BACK_STEPS, even after one fails, then the
    readback of PREV, with the batch's job script move, the one the release was given, when it has
    one. The outcome is restored when PREV reads back and the job script's rollback and its proof
    held, and failed otherwise. Nothing here asks a guard, fetches, syncs forward, takes a snapshot
    or restores a database.
    """
    steps = ["restore"]
    readbacks: list[Readback] = []
    host, reads = _with_job_script(host, job_script, READBACKS)
    restore_errors, started, script_restored = _restore(host, pins)
    asked = _asked(host, pins.prev, pins, reads)
    restored = _read_back(host, pins.prev, steps, readbacks, asked, started=started).ok
    return ReleaseResult(
        "restored" if restored and script_restored else "failed",
        tuple(steps),
        (),
        tuple(readbacks),
        restore_errors=restore_errors,
    )


def _snapshot(host: ReleaseHost, pins: Pins) -> None:
    # The older state snapshots go before the copy, so it needs room beside the newest one only,
    # as G8 checked. Once the copy is made, only this release's own snapshot is kept. The
    # environment snapshot of each name goes with its state snapshot, and this release's copy of
    # the environment, PREV's packages, is the way back.
    for name in host.snapshots()[:-KEEP_SNAPSHOTS]:
        host.delete_snapshot(name)
        host.delete_environment_snapshot(name)
    host.take_snapshot(pins.snapshot)
    for name in host.snapshots():
        if name != pins.snapshot:
            host.delete_snapshot(name)
            host.delete_environment_snapshot(name)
    host.take_environment_snapshot(pins.snapshot)


def _forward(host: ReleaseHost, pins: Pins) -> str:
    """Bring both units up on NEW, so the readback after the move sees NEW running.

    NEW's lock file is synced into the environment before the start, and an environment that
    does not match it fails the move before any unit runs NEW, naming the packages that differ;
    one that cannot be compared fails it too, with its reason. With a job script move, the units
    start only once the shared proof (_prove_start) holds for NEW after the last write.
    """
    host.stop_units(PLATFORM_UNITS)
    # The reviewed job script is written, its transaction record first, before the checkout
    # moves: a checkout at NEW always has the record its recovery reads.
    if isinstance(host, _WithJobScript):
        host.job_script.install()
    host.checkout(pins.new)
    host.sync_environment()
    try:
        differences = host.environment_differences()
    except EnvironmentUnreadable as unreadable:
        raise EnvironmentUnreadable(
            f"environment could not be read on {pins.new}: {unreadable}"
        ) from None
    if differences:
        shown = "; ".join(differences[:DIFFERENCES_SHOWN])
        more = len(differences) - DIFFERENCES_SHOWN
        raise EnvironmentMismatch(
            f"environment did not hold on {pins.new}: {shown}"
            + (f"; and {more} more" if more > 0 else "")
        )
    host.write_route_entries()
    _prove_start(host, pins.new)
    host.start_units(PLATFORM_UNITS)
    return pins.new


def _prove_checkout(host: ReleaseHost, version: str) -> None:
    """With a job script move, the script in place belongs to one version, so its units may start
    only on that version's checkout: a fresh read must find the checkout at ``version``. A
    checkout that did not move, or that cannot be read, fails the step before any start."""
    if isinstance(host, _WithJobScript) and (head := host.checkout_head()) != version:
        raise ReadbackFailed(f"the checkout is at {head}, not {version}: no unit starts")


def _prove_start(host: ReleaseHost, version: str) -> None:
    """The one proof every start of the units takes with a job script move, right before the
    start and after the last write: a fresh read finds the checkout at ``version``, and the job
    script in the state that version needs (JobScriptMove.holds): on NEW, the published file, its
    rollback evidence and its receipt; on PREV, the baseline and the receipt the move began from.
    A proof that fails, or a read that raises, fails the step before any start. Without a move
    nothing is read."""
    if isinstance(host, _WithJobScript):
        _prove_checkout(host, version)
        if not host.job_script.holds(version):
            raise ReadbackFailed(f"the job script does not hold on {version}: no unit starts")


def _checkout_prev(host: ReleaseHost, pins: Pins) -> None:
    host.checkout(pins.prev)


def _restore_job_script(host: ReleaseHost, pins: Pins) -> None:
    """Put the job script's baseline back before PREV starts, when the release has a move: only
    once a fresh read finds the checkout at PREV, whose script the baseline is. The proof of PREV
    follows it, right before the start."""
    if isinstance(host, _WithJobScript):
        _prove_checkout(host, pins.prev)
        host.job_script.restore()


def _prove_prev(host: ReleaseHost, pins: Pins) -> None:
    """The shared proof before the units start on PREV, after the job script's restore."""
    _prove_start(host, pins.prev)


# Going back brings both units up on PREV, its environment, its configuration and its job script,
# proved right before the start; a restore takes the same steps.
BACK_STEPS: tuple[Callable[[ReleaseHost, Pins], None], ...] = (
    lambda host, pins: host.stop_units(PLATFORM_UNITS),
    _checkout_prev,
    lambda host, pins: host.restore_environment(),
    lambda host, pins: host.restore_config(),
    _restore_job_script,
    _prove_prev,
    lambda host, pins: host.start_units(PLATFORM_UNITS),
)
# The steps whose failure means the job script's rollback did not go through, or was not proved.
_SCRIPT_STEPS = frozenset({_restore_job_script, _prove_prev})


def _back(host: ReleaseHost, pins: Pins) -> str:
    """The back move. Like any move, a step that fails here sets off the failure rule."""
    for step in BACK_STEPS:
        step(host, pins)
    return pins.prev


def _restore(host: ReleaseHost, pins: Pins) -> tuple[tuple[str, ...], bool, bool]:
    """Take every step of going back, even after one fails, and return each failure, whether
    the last, the start of the units, went through, and whether the job script's rollback did.

    Only the restore contains its own failures, so the readback of PREV after it always runs.
    With a job script move, the units start on PREV only once its rollback went through and the
    shared proof of PREV held right after it: PREV never starts with a script state nothing
    proves, and a restore whose rollback failed or was not proved is never restored, whatever a
    later readback finds. The rollback itself waits for the checkout of PREV: after a checkout
    that failed, PREV's script is not put back and no unit starts, so NEW's checkout never starts
    with PREV's script.
    """
    errors: list[str] = []
    started = False
    failed: set[Callable[[ReleaseHost, Pins], None]] = set()
    script = isinstance(host, _WithJobScript)
    for step in BACK_STEPS:
        if step is _restore_job_script and script and _checkout_prev in failed:
            errors.append("the job script was not restored: the checkout of PREV failed")
            failed.add(step)
            continue
        if step is _prove_prev and _restore_job_script in failed:
            continue  # nothing was restored to prove; the start below is skipped too
        if step is BACK_STEPS[-1] and _restore_job_script in failed:
            errors.append("the units were not started on PREV: the job script was not restored")
            continue
        if step is BACK_STEPS[-1] and _prove_prev in failed:
            errors.append("the units were not started on PREV: the job script's restore was not proved")
            continue
        try:
            step(host, pins)
        except BaseException as error:
            errors.append(f"{type(error).__name__}: {error}")
            failed.add(step)
        else:
            started = step is BACK_STEPS[-1]  # the last step starts the units
    return tuple(errors), started, failed.isdisjoint(_SCRIPT_STEPS)


MOVES: dict[str, Callable[[ReleaseHost, Pins], str]] = {"forward": _forward, "back": _back}


def _asked(host: ReleaseHost, expected: str, pins: Pins, reads: Sequence) -> tuple:
    """The reads of a readback expecting ``expected``: the routes check only for NEW, and only when
    the release's plan adds an entry. A readback of PREV never reads the plan."""
    if expected == pins.new and adds_routes(getattr(host, "planned_routes", None)):
        return tuple(reads)
    return tuple(read for read in reads if read[0] != "routes")


def adds_routes(plan: object) -> bool:
    """Whether ``plan`` is a route plan that adds at least one entry."""
    added = getattr(plan, "added", None)
    return callable(added) and bool(added())


def _read_back(
    host: ReleaseHost,
    expected: str,
    steps: list[str],
    readbacks: list[Readback],
    reads: Sequence[tuple[str, Callable[[ReleaseHost, str], bool]]] = READBACKS,
    *,
    started: bool = False,
) -> Readback:
    """Read the host back as running ``expected``, recorded as one step and one readback.

    Right after a start of the units that went through, ``started``, a read whose checks do not
    all hold is repeated whole, READBACK_INTERVAL_SECONDS apart, up to READBACK_ATTEMPTS reads.
    Only the last read decides, and only it is recorded.
    """
    steps.append("readback")
    readback = _read(host, expected, reads)
    for _attempt in range(1, READBACK_ATTEMPTS if started else 1):
        if readback.ok:
            break
        _wait(READBACK_INTERVAL_SECONDS)
        readback = _read(host, expected, reads)
    readbacks.append(readback)
    return readback


def _read(
    host: ReleaseHost,
    expected: str,
    reads: Sequence[tuple[str, Callable[[ReleaseHost, str], bool]]],
) -> Readback:
    """One read of the host: every check in ``reads``, each read afresh."""
    errors: dict[str, str] = {}
    checks = {name: _holds(name, check, host, expected, errors) for name, check in reads}
    return Readback(expected, checks, errors)


def _wait(seconds: float) -> None:
    """Every wait between two reads of a readback goes through here, so a test can replace it."""
    time.sleep(seconds)


def _holds(
    name: str,
    check: Callable[[ReleaseHost, str], bool],
    host: ReleaseHost,
    expected: str,
    errors: dict[str, str],
) -> bool:
    """A read that raises counts as a failed check, so it can neither pass nor skip a readback.

    Its cause goes into `errors` under the check's name.
    """
    try:
        return check(host, expected)
    except BaseException as error:
        errors[name] = f"{type(error).__name__}: {error}"
        return False


def _require(readback: Readback) -> None:
    if not readback.ok:
        failed = ", ".join(name for name, ok in readback.checks.items() if not ok)
        raise ReadbackFailed(f"{failed} did not hold on {readback.expected}")
