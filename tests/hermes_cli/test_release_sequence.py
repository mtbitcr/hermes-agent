"""T22 to T27: the release runner's tier sequences, its readbacks and its restore path.

Every test drives the runner through FakeHost, an in-memory release host, so no real host
command runs.
"""

from __future__ import annotations

import errno
import inspect
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from hermes_cli import release_runner
from hermes_cli.release_guards import Pins, RecordedMerge
from hermes_cli.release_host import LiveHostReader
from hermes_cli.release_host_actions import ReleaseHostActions
from hermes_cli.release_routes import RouteChange, RoutePlan
from hermes_cli.release_runner import PLATFORM_UNITS, SANDBOX_TUNNEL_UNIT, run_release
from hermes_constants import mark_named_profile_deleted

PREV = "prev-sha"
NEW = "new-sha"
CHECKOUT = "/srv/hermes/checkout"
PREV_CONFIG = {"config.yaml": "prev-digest"}
DRIFTED_CONFIG = {"config.yaml": "digest-after-a-start-rewrote-it"}

PINS = Pins(new=NEW, prev=PREV)
MERGES = (
    RecordedMerge(NEW, reviewed_base=PREV, reviewed_head="feature-sha", reviewed_tree="new-tree"),
)
# A code-only release: both versions lock the same packages. A test that raises a version gives
# each version its own lock (RAISED_LOCKS).
LOCK = {"pillow": "12.3.0", "certifi": "2026.5.20"}
RAISED_LOCKS = {PREV: LOCK, NEW: {"pillow": "13.0.0", "certifi": "2026.10.18"}}
# Installed on demand, outside the lock: an inexact sync keeps them.
ON_DEMAND = {"discord-py": "2.7.1", "python-telegram-bot": "22.8"}
FORWARD_ONLY = ("guards", "stop", "snapshot", "forward", "readback", "start", "readback")
RESTORE_AFTER_FORWARD = (
    "guards", "stop", "snapshot", "forward", "readback", "restore", "readback",
)


@dataclass
class FakeHost:
    """A healthy release host in memory, running PREV, on which every guard passes.

    Each switch breaks one thing; a set switch breaks it only for the versions it holds.
    `config_drifts_on_start` makes a start rewrite the configuration, as a migration or startup
    drift would, so a test can tell whether a readback compared it with the named snapshot.

    The environment holds `installed`, and each version's checkout locks `locks[version]`. A sync
    installs the checked-out lock and keeps every other package, as a frozen inexact sync does.
    `sync_fails` makes the sync of those versions change the environment, then fail;
    `sync_mismatches` makes it leave one package off its locked version, and
    `environment_unreadable` makes the comparison of those versions unreadable. `calls` notes the
    moves and the environment's reads in order.
    """

    head: str = PREV
    running: str | None = PREV
    active: set[str] = field(default_factory=lambda: {*PLATFORM_UNITS, SANDBOX_TUNNEL_UNIT})
    config: dict[str, str] = field(default_factory=lambda: dict(PREV_CONFIG))
    snapshot_dirs: list[str] = field(default_factory=lambda: ["release-1"])
    unhealthy: set[str] = field(default_factory=set)
    will_not_start: set[str] = field(default_factory=set)
    will_not_stop: set[str] = field(default_factory=set)
    checkout_fails: set[str] = field(default_factory=set)
    health_unanswered: set[str] = field(default_factory=set)
    config_drifts_on_start: set[str] = field(default_factory=set)
    snapshot_fails: bool = False
    restore_config_fails: bool = False
    # Interruptions are BaseException, not Exception: a person's Ctrl-C or an exit inside a call.
    snapshot_interrupted: bool = False
    checkout_interrupted: set[str] = field(default_factory=set)
    health_exits: set[str] = field(default_factory=set)
    workspace_ok: bool = True
    modules_at_stop: set[str] | None = None
    locks: dict[str, dict[str, str]] = field(default_factory=lambda: {PREV: LOCK, NEW: LOCK})
    installed: dict[str, str] = field(default_factory=lambda: {**LOCK, **ON_DEMAND})
    environment_snapshots: dict[str, dict[str, str]] = field(
        default_factory=lambda: {"release-1": {**LOCK, **ON_DEMAND}}
    )
    # The environment snapshot this release took: the one its restore moves back.
    environment_snapshot: str | None = None
    sync_fails: set[str] = field(default_factory=set)
    sync_mismatches: set[str] = field(default_factory=set)
    environment_unreadable: set[str] = field(default_factory=set)
    environment_restore_fails: bool = False
    started_on: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)

    def checkout_head(self):
        return self.head

    def checkout_is_clean(self):
        return True

    def origin_main(self):
        return NEW

    def first_parent_chain(self, prev, new):
        return [NEW]

    def commit_parents(self, commit):
        return (PREV, "feature-sha")

    def commit_tree(self, commit):
        return "new-tree"

    def is_ancestor(self, ancestor, descendant):
        # As in git, a commit is its own ancestor.
        return ancestor == descendant or (ancestor, descendant) == (PREV, NEW)

    def changed_paths(self, prev, new):
        return {"hermes_cli/main.py"}

    def checkout_root(self):
        return CHECKOUT

    def venv_import_root(self):
        return CHECKOUT

    def unit_property(self, unit, name):
        return {"KillSignal": "SIGINT", "KillMode": "mixed"}[name]

    def free_disk_bytes(self):
        return 5 * 1024**3

    def snapshots(self):
        return list(self.snapshot_dirs)

    def snapshot_bytes(self, name):
        return 0

    def environment_sync_available(self):
        return True

    def environment_snapshot_bytes(self):
        return 0

    def open_native_runs(self):
        return []

    def live_config(self):
        return dict(self.config)

    def named_config_snapshot(self):
        return dict(PREV_CONFIG)

    def unit_active(self, unit):
        return unit in self.active

    def health_ok(self):
        if self.running in self.health_exits:
            raise SystemExit(f"health check exited on {self.running}")
        if self.running in self.health_unanswered:
            raise ConnectionError(f"health endpoint did not answer on {self.running}")
        return self.running is not None and self.running not in self.unhealthy

    def workspace_reads_ok(self):
        return self.running is not None and self.workspace_ok

    def fleet_version(self):
        return self.running or ""

    def stop_units(self, units):
        self.calls.append("stop")
        if self.running in self.will_not_stop:
            raise RuntimeError(f"units did not stop on {self.running}")
        if self.modules_at_stop is None:
            self.modules_at_stop = set(sys.modules)
        self.active -= set(units)
        self.running = None

    def start_units(self, units):
        self.calls.append("start")
        if self.head in self.will_not_start:
            raise RuntimeError(f"units failed to start on {self.head}")
        self.active |= set(units)
        # Starting units that never stopped changes nothing; they keep running what they ran.
        if self.running is None:
            self.running = self.head
            self.started_on.append(self.head)
            if self.head in self.config_drifts_on_start:
                self.config = dict(DRIFTED_CONFIG)

    def checkout(self, commit):
        self.calls.append(f"checkout {commit}")
        if commit in self.checkout_interrupted:
            raise KeyboardInterrupt(f"checkout of {commit} interrupted")
        if commit in self.checkout_fails:
            raise OSError(f"checkout of {commit} failed")
        self.head = commit

    def sync_environment(self):
        self.calls.append(f"sync {self.head}")
        self.installed.update(self.locks[self.head])
        if self.head in self.sync_fails:
            raise RuntimeError(f"uv sync exited 2 on {self.head}")
        if self.head in self.sync_mismatches:
            self.installed["pillow"] = "0.0.0"

    def environment_differences(self):
        self.calls.append(f"environment check {self.head}")
        return self.environment_lock_differences()

    def environment_lock_differences(self):
        """G12's read before the cutover: the same comparison, for the checked-out lock."""
        if self.head in self.environment_unreadable:
            raise release_runner.EnvironmentUnreadable("the installed list timed out")
        return tuple(
            f"{name} expected {version}, "
            + (f"installed {self.installed[name]}" if name in self.installed else "missing")
            for name, version in sorted(self.locks[self.head].items())
            if self.installed.get(name) != version
        )

    def route_plan(self, prev, new, *, from_snapshot=False):
        from hermes_cli.release_routes import RoutePlan

        return RoutePlan((), ())

    def _git(self, *argv, accept=(0,)):
        """The job script's two pinned reads, of its descriptor in PREV and in NEW: absent in both."""
        import subprocess

        assert argv[0] == "ls-tree" and argv[-1] == "scripts/release-jobs/model-steward-monthly.release.json"
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    def environment_matches_lock(self):
        try:
            return not self.environment_differences()
        except release_runner.EnvironmentUnreadable:
            return False

    def take_environment_snapshot(self, name):
        self.environment_snapshots[name] = dict(self.installed)
        self.environment_snapshot = name

    def restore_environment(self):
        self.calls.append("restore environment")
        if self.environment_restore_fails:
            raise OSError("the environment snapshot could not be moved back")
        if self.environment_snapshot is not None:  # none taken: the environment never changed
            self.installed = dict(self.environment_snapshots[self.environment_snapshot])

    def delete_environment_snapshot(self, name):
        self.environment_snapshots.pop(name, None)

    def restore_config(self):
        if self.restore_config_fails:
            raise OSError("the named configuration snapshot could not be copied back")
        self.config = dict(PREV_CONFIG)

    def write_route_entries(self):
        pass

    def expected_config(self, version, snapshot):
        return dict(snapshot)

    def take_snapshot(self, name):
        if self.snapshot_interrupted:
            raise KeyboardInterrupt("snapshot interrupted")
        if self.snapshot_fails:
            raise OSError("no space left for the state snapshot")
        self.snapshot_dirs.append(name)

    def delete_snapshot(self, name):
        self.snapshot_dirs.remove(name)


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds asked for by each wait between two reads of a readback, in order. Every test
    here replaces the runner's wait function with this record, so no test sleeps."""
    asked: list[float] = []
    monkeypatch.setattr(release_runner, "_wait", asked.append)
    return asked


def test_tier2_forward_back_forward():
    host = FakeHost()

    result = run_release(host, PINS, 2, MERGES)
    imported_after_stop = set(sys.modules) - host.modules_at_stop

    assert result.steps == (
        "guards", "stop", "snapshot",
        "forward", "readback", "back", "readback", "forward", "readback",
        "start", "readback",
    )
    assert result.outcome == "released"
    assert [(readback.expected, readback.ok) for readback in result.readbacks] == [
        (NEW, True), (PREV, True), (NEW, True), (NEW, True),
    ]
    # The readbacks after forward, back, forward again and the closing start each compared the
    # live configuration with the named snapshot.
    assert [readback.checks.get("configuration") for readback in result.readbacks] == [True] * 4
    assert (host.head, host.running) == (NEW, NEW)
    # K6 design rule: once the units stop, the runner imports nothing, so no code can load
    # from the checkout it is swapping.
    assert imported_after_stop == set()


def test_tier1_rolls_back_by_itself_on_failed_health_check():
    host = FakeHost(unhealthy={NEW}, config_drifts_on_start={NEW})

    result = run_release(host, PINS, 1, MERGES)

    assert result.steps == (
        "guards", "stop", "snapshot", "forward", "readback", "restore", "readback",
    )
    assert result.readbacks[0].checks["R4"] is False
    # NEW rewrote the configuration when it started, and the readback after forward saw it.
    assert result.readbacks[0].checks.get("configuration") is False
    assert result.outcome == "restored"
    assert (result.readbacks[-1].expected, result.readbacks[-1].ok) == (PREV, True)
    assert (host.head, host.running, host.config) == (PREV, PREV, PREV_CONFIG)


def test_tier1_stays_forward_when_check_passes():
    host = FakeHost()

    result = run_release(host, PINS, 1, MERGES)

    assert result.steps == FORWARD_ONLY
    assert result.outcome == "released"
    assert [(readback.expected, readback.ok) for readback in result.readbacks] == [
        (NEW, True), (NEW, True),
    ]
    assert (host.head, host.running) == (NEW, NEW)


def test_tier0_goes_forward_only():
    host = FakeHost()

    result = run_release(host, PINS, 0, MERGES)

    assert result.steps == FORWARD_ONLY
    assert result.outcome == "released"
    assert (host.head, host.running) == (NEW, NEW)


def test_a_start_is_read_back_until_every_check_holds(waits):
    """As on 2026-10-09, one to two seconds after a start a healthy host's checks need not hold
    yet. A readback after a start reads the whole host again, 5 seconds apart, until every check
    holds, here first on the third read. That read alone decides and is recorded: the steps and
    readbacks are those of a release whose checks held at once."""
    host, reads = FakeHost(), []

    def health_ok():  # NEW's health endpoint answers from 10 seconds after its start
        reads.append((host.running, sum(waits)))  # only the waits move time on
        return sum(waits) >= 10

    host.health_ok = health_ok
    result = run_release(host, PINS, 1, MERGES)

    assert waits == [5, 5]
    # Three reads after the forward move, 5 seconds apart, then one after the closing start.
    assert reads == [(NEW, 0), (NEW, 5), (NEW, 10), (NEW, 10)]
    assert (result.outcome, result.steps) == ("released", FORWARD_ONLY)
    assert [(readback.expected, readback.ok) for readback in result.readbacks] == [
        (NEW, True), (NEW, True),
    ]
    assert (host.head, host.running) == (NEW, NEW)


def test_a_start_that_never_holds_fails_the_release_after_twelve_reads(waits):
    """A host whose checks never all hold after the start: the readback reads it 12 times, 5
    seconds apart, and the release fails with the last read's errors, the only read it records.
    The restore then brings PREV back, which holds on its first read."""
    host, reads = FakeHost(), []

    def health_ok():  # NEW's health endpoint never answers; each error says when it was read
        reads.append((host.running, sum(waits)))
        if host.running != NEW:
            return True
        raise ConnectionError(f"no answer from {NEW} {sum(waits)} seconds after its start")

    host.health_ok = health_ok
    result = run_release(host, PINS, 1, MERGES)

    assert waits == [5] * 11
    assert reads == [(NEW, 5 * read) for read in range(12)] + [(PREV, 55)]
    assert (result.outcome, result.steps) == ("restored", RESTORE_AFTER_FORWARD)
    assert result.error == f"ReadbackFailed: R4 did not hold on {NEW}"
    assert [(readback.expected, readback.ok) for readback in result.readbacks] == [
        (NEW, False), (PREV, True),
    ]
    assert result.readbacks[0].errors == {
        "R4": f"ConnectionError: no answer from {NEW} 55 seconds after its start",
    }


def test_a_readback_after_a_start_that_failed_is_read_once(waits):
    """A start of the units that fails starts nothing to wait for, so the readback after it is
    read once, like any readback that follows no start. Here NEW never holds after its start and
    is read 12 times; the restore's start of PREV then fails, and PREV is read once."""
    host, reads = FakeHost(unhealthy={NEW}, will_not_start={PREV}), []
    health_ok = host.health_ok

    def counted_health_ok():  # each read of the host asks its health once
        reads.append(host.head)
        return health_ok()

    host.health_ok = counted_health_ok
    result = run_release(host, PINS, 1, MERGES)

    assert waits == [5] * 11  # all of them between two reads of NEW
    assert reads == [NEW] * 12 + [PREV]
    assert (result.outcome, result.steps) == ("failed", RESTORE_AFTER_FORWARD)
    assert result.restore_errors == (f"RuntimeError: units failed to start on {PREV}",)


@pytest.mark.parametrize(
    ("host_setup", "steps", "outcome", "failed_checks", "errors", "read_errors"),
    [
        pytest.param(
            {"will_not_start": {NEW}},
            ("guards", "stop", "snapshot", "forward", "restore", "readback"),
            "restored",
            [],
            (f"RuntimeError: units failed to start on {NEW}",),
            {},
            id="new-version-will-not-start",
        ),
        pytest.param(
            {"snapshot_fails": True},
            ("guards", "stop", "snapshot", "restore", "readback"),
            "restored",
            [],
            ("OSError: no space left for the state snapshot",),
            {},
            id="snapshot-fails",
        ),
        pytest.param(
            {"health_unanswered": {NEW}},
            RESTORE_AFTER_FORWARD,
            "restored",
            [],
            (f"ReadbackFailed: R4 did not hold on {NEW}",),
            {0: {"R4": f"ConnectionError: health endpoint did not answer on {NEW}"}},
            id="forward-readback-read-raises",
        ),
        pytest.param(
            {"workspace_ok": False},
            ("guards", "stop", "snapshot", "forward", "readback", "restore", "readback"),
            "failed",
            ["R6"],
            (f"ReadbackFailed: R6 did not hold on {NEW}",),
            {},
            id="readback-after-restore-fails-too",
        ),
        # In the cases below NEW is unhealthy, so the readback after forward starts the restore,
        # and one step of the restore, or a read in the readback after it, goes wrong.
        pytest.param(
            # Units that never stopped keep running NEW under PREV's checkout.
            {"unhealthy": {NEW}, "will_not_stop": {NEW}},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["R4", "fleet version"],
            (
                f"ReadbackFailed: R4 did not hold on {NEW}",
                f"RuntimeError: units did not stop on {NEW}",
            ),
            {},
            id="recovery-stop-fails",
        ),
        pytest.param(
            {"unhealthy": {NEW}, "checkout_fails": {PREV}},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["R1", "R4", "fleet version"],
            (
                f"ReadbackFailed: R4 did not hold on {NEW}",
                f"OSError: checkout of {PREV} failed",
            ),
            {},
            id="recovery-checkout-fails",
        ),
        pytest.param(
            {"unhealthy": {NEW}, "config_drifts_on_start": {NEW}, "restore_config_fails": True},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["configuration"],
            (
                f"ReadbackFailed: R4, configuration did not hold on {NEW}",
                "OSError: the named configuration snapshot could not be copied back",
            ),
            {},
            id="recovery-config-restore-fails",
        ),
        pytest.param(
            {"unhealthy": {NEW}, "will_not_start": {PREV}},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["R3", "R4", "R6", "fleet version"],
            (
                f"ReadbackFailed: R4 did not hold on {NEW}",
                f"RuntimeError: units failed to start on {PREV}",
            ),
            {},
            id="recovery-prev-start-fails",
        ),
        pytest.param(
            {"unhealthy": {NEW}, "health_unanswered": {PREV}},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["R4"],
            (f"ReadbackFailed: R4 did not hold on {NEW}",),
            {-1: {"R4": f"ConnectionError: health endpoint did not answer on {PREV}"}},
            id="recovery-readback-read-raises",
        ),
        pytest.param(
            # Startup drift: PREV's start rewrites the configuration the restore just put back.
            {"unhealthy": {NEW}, "config_drifts_on_start": {PREV}},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["configuration"],
            (f"ReadbackFailed: R4 did not hold on {NEW}",),
            {},
            id="config-drifts-when-prev-starts",
        ),
        # Interruptions (security review of PR 143): each of the three barriers holds for a
        # BaseException that is not an Exception, as it does for an ordinary failure.
        pytest.param(
            {"snapshot_interrupted": True},
            ("guards", "stop", "snapshot", "restore", "readback"),
            "restored",
            [],
            ("KeyboardInterrupt: snapshot interrupted",),
            {},
            id="interrupted-after-the-stop",
        ),
        pytest.param(
            {"unhealthy": {NEW}, "checkout_interrupted": {PREV}},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["R1", "R4", "fleet version"],
            (
                f"ReadbackFailed: R4 did not hold on {NEW}",
                f"KeyboardInterrupt: checkout of {PREV} interrupted",
            ),
            {},
            id="recovery-step-interrupted",
        ),
        pytest.param(
            {"unhealthy": {NEW}, "health_exits": {PREV}},
            RESTORE_AFTER_FORWARD,
            "failed",
            ["R4"],
            (f"ReadbackFailed: R4 did not hold on {NEW}",),
            {-1: {"R4": f"SystemExit: health check exited on {PREV}"}},
            id="recovery-readback-read-exits",
        ),
    ],
)
def test_failure_after_cutover_restores_previous_and_reads_back(
    host_setup, steps, outcome, failed_checks, errors, read_errors
):
    host = FakeHost(**host_setup)

    result = run_release(host, PINS, 2, MERGES)

    assert result.steps == steps
    assert result.outcome == outcome
    readback = result.readbacks[-1]
    assert readback.expected == PREV
    assert "configuration" in readback.checks
    assert [name for name, ok in readback.checks.items() if not ok] == failed_checks
    # The failure that started the restore comes first, then every failure inside the restore.
    assert (result.error, *result.restore_errors) == errors
    # A read that raised fails its check, and the readback it ran in keeps its cause by check
    # name. read_errors names each such readback by its index in readbacks.
    assert {index: result.readbacks[index].errors for index in read_errors} == read_errors
    # A restored result holds for the host itself, not only for its readback.
    if outcome == "restored":
        assert (host.head, host.running, host.config) == (PREV, PREV, PREV_CONFIG)


def test_a_release_keeps_only_its_own_snapshot():
    """With snapshots a, b and c, oldest first, the release deletes a and b before it takes its
    copy, so the copy needs room beside c alone, and c after it. Only its own snapshot remains."""
    host, order = FakeHost(snapshot_dirs=["a", "b", "c"]), []
    take_snapshot, delete_snapshot = host.take_snapshot, host.delete_snapshot

    def noted_take_snapshot(name):
        order.append(f"take {name}")
        take_snapshot(name)

    def noted_delete_snapshot(name):
        order.append(f"delete {name}")
        delete_snapshot(name)

    host.take_snapshot, host.delete_snapshot = noted_take_snapshot, noted_delete_snapshot
    result = run_release(host, PINS, 0, MERGES)

    assert result.outcome == "released"
    assert order == ["delete a", "delete b", f"take {NEW}", "delete c"]
    assert host.snapshot_dirs == [NEW]


def _raised(**host_setup) -> FakeHost:
    """A host at PREV whose NEW raises versions in the lock; the environment holds PREV's lock
    and the packages installed on demand."""
    return FakeHost(locks=dict(RAISED_LOCKS), **host_setup)


def test_forward_syncs_environment_before_start():
    host = _raised()

    result = run_release(host, PINS, 1, MERGES)

    # The forward move: its stop, the checkout of NEW, the sync of NEW's lock, the environment
    # check before any start, then the start.
    forward = host.calls.index(f"checkout {NEW}") - 1
    assert host.calls[forward : host.calls.index("start") + 1] == [
        "stop", f"checkout {NEW}", f"sync {NEW}", f"environment check {NEW}", "start",
    ]
    assert result.outcome == "released"
    assert host.installed == {**RAISED_LOCKS[NEW], **ON_DEMAND}


def test_sync_failure_restores_previous_environment():
    host = _raised(sync_fails={NEW})

    result = run_release(host, PINS, 2, MERGES)

    assert result.outcome == "restored"
    assert result.error == f"RuntimeError: uv sync exited 2 on {NEW}"
    assert result.steps == ("guards", "stop", "snapshot", "forward", "restore", "readback")
    assert NEW not in host.started_on  # the units never ran NEW
    assert host.installed == {**RAISED_LOCKS[PREV], **ON_DEMAND}
    assert result.readbacks[-1].checks["environment"] is True


def test_mismatch_after_sync_fails_before_start():
    host = _raised(sync_mismatches={NEW})

    result = run_release(host, PINS, 1, MERGES)

    assert result.outcome == "restored"
    # The error names the package with the version NEW's lock expects and the one installed.
    assert result.error == (
        f"EnvironmentMismatch: environment did not hold on {NEW}: pillow expected 13.0.0,"
        " installed 0.0.0"
    )
    assert isinstance(release_runner.EnvironmentMismatch(""), release_runner.ReadbackFailed)
    assert NEW not in host.started_on
    assert host.installed == {**RAISED_LOCKS[PREV], **ON_DEMAND}


def test_a_mismatch_names_the_first_ten_differences_and_counts_the_rest():
    host = _raised()
    missing = tuple(f"package-{number:02} expected 1.0.0, missing" for number in range(12))
    host.environment_differences = lambda: missing if host.head == NEW else ()

    result = run_release(host, PINS, 1, MERGES)

    assert result.outcome == "restored"
    assert result.error == (
        f"EnvironmentMismatch: environment did not hold on {NEW}: {'; '.join(missing[:10])};"
        " and 2 more"
    )
    assert NEW not in host.started_on


def test_an_environment_without_packages_of_prevs_lock_is_refused_before_the_first_stop():
    """5 November: the environment never held packages that PREV's lock names for the all extra,
    so after the restore PREV could never read back. G12 compares the environment with the
    checkout's lock, PREV's, before the cutover, and the release refuses having written nothing."""
    never_installed = {f"package-{number:02}": "1.0.0" for number in range(18)}
    host = FakeHost(locks={PREV: {**LOCK, **never_installed}, NEW: {**LOCK, **never_installed}})

    result = run_release(host, PINS, 2, MERGES)

    assert (result.outcome, result.steps) == ("refused", ("guards",))
    assert [check.guard for check in result.guards if not check.ok] == ["G12"]
    assert (host.calls, host.running, host.snapshot_dirs) == ([], PREV, ["release-1"])
    assert host.installed == {**LOCK, **ON_DEMAND} and host.environment_snapshot is None


def test_an_unreadable_environment_fails_before_start_as_unreadable():
    host = _raised(environment_unreadable={NEW})

    result = run_release(host, PINS, 1, MERGES)

    # Not a mismatch: the comparison could not be read, and the error gives its short reason.
    assert result.outcome == "restored"
    assert result.error == (
        f"EnvironmentUnreadable: environment could not be read on {NEW}: the installed list timed"
        " out"
    )
    assert isinstance(release_runner.EnvironmentUnreadable(""), release_runner.ReadbackFailed)
    assert NEW not in host.started_on
    assert host.installed == {**RAISED_LOCKS[PREV], **ON_DEMAND}
    assert result.readbacks[-1].checks["environment"] is True


def test_start_failure_after_sync_restores_environment():
    host = _raised(will_not_start={NEW})

    result = run_release(host, PINS, 1, MERGES)

    assert result.outcome == "restored"
    assert result.error == f"RuntimeError: units failed to start on {NEW}"
    # NEW's lock was synced before its start failed; the restore moved PREV's environment back.
    assert host.calls.index(f"sync {NEW}") < host.calls.index("restore environment")
    assert host.installed == {**RAISED_LOCKS[PREV], **ON_DEMAND}
    assert result.readbacks[-1].checks["environment"] is True


def test_environment_restore_failure_leaves_release_failed():
    host = _raised(unhealthy={NEW}, environment_restore_fails=True)

    result = run_release(host, PINS, 1, MERGES)

    assert result.outcome == "failed"
    assert result.restore_errors == ("OSError: the environment snapshot could not be moved back",)
    readback = result.readbacks[-1]
    assert (readback.expected, [name for name, ok in readback.checks.items() if not ok]) == (
        PREV, ["environment"],
    )


def test_tier2_environment_follows_each_move():
    host = _raised()

    result = run_release(host, PINS, 2, MERGES)

    assert result.outcome == "released"
    assert [(readback.expected, readback.checks["environment"]) for readback in result.readbacks] == [
        (NEW, True), (PREV, True), (NEW, True), (NEW, True),
    ]
    assert host.installed == {**RAISED_LOCKS[NEW], **ON_DEMAND}


def test_snapshot_keeps_only_this_release_environment_copy():
    copies = {name: {**LOCK, **ON_DEMAND} for name in ("a", "b", "c")}
    host = _raised(snapshot_dirs=["a", "b", "c"], environment_snapshots=copies)

    result = run_release(host, PINS, 2, MERGES)

    assert result.outcome == "released"
    # One state snapshot and one environment snapshot, both named after NEW; the environment
    # copy holds PREV's packages, the way back.
    assert host.snapshot_dirs == [NEW]
    assert host.environment_snapshots == {NEW: {**RAISED_LOCKS[PREV], **ON_DEMAND}}


def test_no_import_after_stop_with_sync():
    host = _raised()

    result = run_release(host, PINS, 2, MERGES)
    imported_after_stop = set(sys.modules) - host.modules_at_stop

    assert result.outcome == "released"
    assert host.calls.count(f"sync {NEW}") == 2  # each forward move synced NEW's lock
    assert imported_after_stop == set()


# Card 5: the route entries a release writes in its forward move. Their tests run the runner over
# a host whose configuration is real: files under a temporary root home, digested by the real
# reader, saved, written, expected and restored by the real actions.
ROUTE_TEXT = (
    "model: 模型é\ngateway:\n  api_server:\n    allowed_routes:\n      - GET /v1/models\n"
).encode()
CODER_TEXT = ROUTE_TEXT.replace("模型é".encode(), b"coder")
ADD_JOBS = RouteChange("default", ("GET /v1/jobs",), ())
ADD_RUNS = RouteChange("coder", ("POST /v1/runs",), ())
WITH_JOBS = ROUTE_TEXT + b"      - GET /v1/jobs\n"
WITH_RUNS = CODER_TEXT + b"      - POST /v1/runs\n"
SAVED = {"config.yaml": ROUTE_TEXT, "profiles/coder/config.yaml": CODER_TEXT}
BOTH = RoutePlan((ADD_RUNS, ADD_JOBS), ())  # the coder's change first, then the root's
TIER2 = (
    "guards", "stop", "snapshot", "forward", "readback", "back", "readback", "forward", "readback",
    "start", "readback",
)
STAND_INS = {
    "gateway": "stand-in-gateway", "serve": "stand-in-serve", "sandbox-tunnel": "stand-in-tunnel",
}


def real_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    plan: RoutePlan,
    *,
    coder: bytes = CODER_TEXT,
) -> tuple[LiveHostReader, ReleaseHostActions]:
    """A root home with a config.yaml and a .env, and a coder profile whose config.yaml is
    ``coder``. The release saves them as the configuration snapshot ``version`` before its pause,
    and the actions hold the plan. Returns the reader of the live digests and the actions."""
    root = tmp_path / "root"
    (root / "profiles" / "coder").mkdir(parents=True)
    (root / "config.yaml").write_bytes(ROUTE_TEXT)
    (root / ".env").write_bytes(b"KEY=1\n")
    (root / "profiles" / "coder" / "config.yaml").write_bytes(coder)
    monkeypatch.setenv("HERMES_HOME", str(root))  # the reader finds its root through the process
    settings = {
        "checkout": tmp_path / "checkout",
        "root_home": root,
        "units": STAND_INS,
        "snapshot_root": tmp_path / "snapshots",
    }
    actions = ReleaseHostActions(**settings, health_url="", workspace_container="stand-in-workspace")
    actions.save_config_snapshot(version)
    actions.planned_routes = plan
    return LiveHostReader(**settings, snapshot_name=version), actions


def live_files(actions: ReleaseHostActions) -> dict[str, bytes]:
    return {rel: (actions.root_home / rel).read_bytes() for rel in SAVED}


def refuse_the_first_rename_onto(monkeypatch, destination: Path, seen=lambda: None) -> list:
    """The first os.replace onto ``destination`` raises PermissionError; later ones go through,
    so a restore can put the file back. The list gets what ``seen()`` answered at that moment."""
    refused, real_replace = [], os.replace

    def replace(source, target):
        if not refused and os.path.realpath(target) == os.path.realpath(destination):
            refused.append(seen())
            raise PermissionError(errno.EACCES, "Permission denied", str(target))
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", replace)
    return refused


class RouteFiles:
    """Mixed into a fake host: its configuration is that of real_config. The reader digests the
    live files, and the actions write the planned entries, expect them and restore the saved
    copies. Writing the entries is noted in ``calls``."""

    def __init__(self, reader, actions, **setup):
        super().__init__(**setup)
        self.reader, self.actions = reader, actions

    def live_config(self):
        return self.reader.live_config()

    def named_config_snapshot(self):
        return self.reader.named_config_snapshot()

    def expected_config(self, version, snapshot):
        return self.actions.expected_config(version, snapshot)

    def write_route_entries(self):
        self.calls.append("write routes")
        self.actions.write_route_entries()

    def routes_answer(self, version):
        return True  # no listener here: test_release_routes_proof asks the real one

    def restore_config(self):
        super().restore_config()
        self.actions.restore_config()


class RouteHost(RouteFiles, FakeHost):
    """FakeHost with real configuration files. ``live_at_start`` holds the live config.yaml files
    as each start of the units finds them. Right after a start on a version in ``rewrites``,
    another writer replaces the root's config.yaml text by the bytes given for that version."""

    def __init__(self, reader, actions, rewrites=None, **setup):
        super().__init__(reader, actions, **setup)
        self.rewrites = rewrites or {}
        self.live_at_start = []

    def start_units(self, units):
        self.live_at_start.append(live_files(self.actions))
        super().start_units(units)
        if self.head in self.rewrites:
            (self.actions.root_home / "config.yaml").write_bytes(self.rewrites[self.head])


@pytest.mark.linux_only
def test_a_plan_with_an_added_entry_is_written_after_the_environment_check_and_before_the_start(
    tmp_path, monkeypatch
):
    reader, actions = real_config(tmp_path, monkeypatch, NEW, RoutePlan((ADD_JOBS,), ()))
    host = RouteHost(reader, actions)

    result = run_release(host, PINS, 0, MERGES)

    assert (result.outcome, result.steps) == ("released", FORWARD_ONLY)
    assert live_files(actions) == {**SAVED, "config.yaml": WITH_JOBS}
    # Both starts, the forward move's and the closing one, find the entry written.
    assert host.live_at_start == [live_files(actions)] * 2
    assert host.calls == [
        "stop", "stop", f"checkout {NEW}", f"sync {NEW}", f"environment check {NEW}",
        "write routes", "start", f"environment check {NEW}", "start", f"environment check {NEW}",
    ]
    assert [(readback.expected, readback.checks["configuration"]) for readback in result.readbacks] == [
        (NEW, True), (NEW, True),
    ]


@pytest.mark.linux_only
def test_tier2_writes_the_entries_in_each_forward_move_and_the_back_move_takes_them_out(
    tmp_path, monkeypatch
):
    reader, actions = real_config(tmp_path, monkeypatch, NEW, BOTH)
    host = RouteHost(reader, actions)

    result = run_release(host, PINS, 2, MERGES)
    imported_after_stop = set(sys.modules) - host.modules_at_stop

    planned = {"config.yaml": WITH_JOBS, "profiles/coder/config.yaml": WITH_RUNS}
    assert (result.outcome, result.steps) == ("released", TIER2)
    # The forward move, the back move, the second forward move, then the closing start.
    assert host.live_at_start == [planned, SAVED, planned, planned]
    assert host.calls.count("write routes") == 2
    # The readback after the back move holds against the bare snapshot, the others against it
    # with the entries.
    assert [(readback.expected, readback.checks["configuration"]) for readback in result.readbacks] == [
        (NEW, True), (PREV, True), (NEW, True), (NEW, True),
    ]
    assert live_files(actions) == planned
    assert imported_after_stop == set()


@pytest.mark.linux_only
def test_a_start_that_fails_after_the_write_is_restored_to_the_saved_bytes(tmp_path, monkeypatch):
    reader, actions = real_config(tmp_path, monkeypatch, NEW, BOTH)
    host = RouteHost(reader, actions, will_not_start={NEW})

    result = run_release(host, PINS, 1, MERGES)

    assert (result.outcome, result.error) == ("restored", f"RuntimeError: units failed to start on {NEW}")
    assert result.steps == ("guards", "stop", "snapshot", "forward", "restore", "readback")
    # The failing start found both entries written; the restore's start finds the saved bytes.
    assert host.live_at_start == [{"config.yaml": WITH_JOBS, "profiles/coder/config.yaml": WITH_RUNS}, SAVED]
    assert live_files(actions) == SAVED
    assert [(readback.expected, readback.checks["configuration"]) for readback in result.readbacks] == [
        (PREV, True),
    ]


@pytest.mark.parametrize(
    "coder", [b"model: coder\n", CODER_TEXT + b"\x00"], ids=["no route list", "NUL"],
)
def test_a_change_that_apply_routes_refuses_takes_the_release_back_with_nothing_written(
    tmp_path, monkeypatch, coder
):
    reader, actions = real_config(tmp_path, monkeypatch, NEW, BOTH, coder=coder)
    saved = live_files(actions)
    host = RouteHost(reader, actions)

    result = run_release(host, PINS, 1, MERGES)

    assert (result.outcome, result.steps) == (
        "restored", ("guards", "stop", "snapshot", "forward", "restore", "readback"),
    )
    assert result.error.startswith("RoutePlanError:")
    assert host.calls.count("write routes") == 1
    assert host.live_at_start == [saved]  # the only start is the restore's
    assert live_files(actions) == saved == {**SAVED, "profiles/coder/config.yaml": coder}


@pytest.mark.linux_only
def test_a_write_that_raises_after_its_first_file_takes_the_release_back(tmp_path, monkeypatch):
    """The coder's file is replaced, then the rename onto the root's config.yaml is refused."""
    reader, actions = real_config(tmp_path, monkeypatch, NEW, BOTH)
    refused = refuse_the_first_rename_onto(
        monkeypatch, actions.root_home / "config.yaml", lambda: live_files(actions)
    )
    host = RouteHost(reader, actions)

    result = run_release(host, PINS, 1, MERGES)

    assert refused == [{"config.yaml": ROUTE_TEXT, "profiles/coder/config.yaml": WITH_RUNS}]
    assert (result.outcome, result.steps) == (
        "restored", ("guards", "stop", "snapshot", "forward", "restore", "readback"),
    )
    assert result.error.startswith("PermissionError:")
    assert host.live_at_start == [SAVED]  # no unit started on a half written configuration
    assert live_files(actions) == SAVED
    assert [(readback.expected, readback.checks["configuration"]) for readback in result.readbacks] == [
        (PREV, True),
    ]


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "rewrite",
    [WITH_JOBS + b"# another writer\n", ROUTE_TEXT],
    ids=["a line appended after the entry", "the saved text put back"],
)
def test_a_live_file_changed_by_another_writer_after_the_write_fails_the_configuration_check(
    tmp_path, monkeypatch, rewrite
):
    """Putting the saved text back leaves the file as the bare snapshot has it, which is no longer
    what the readback of NEW expects."""
    reader, actions = real_config(tmp_path, monkeypatch, NEW, BOTH)
    host = RouteHost(reader, actions, rewrites={NEW: rewrite})

    result = run_release(host, PINS, 0, MERGES)

    first = result.readbacks[0]
    assert (first.expected, [name for name, ok in first.checks.items() if not ok]) == (
        NEW, ["configuration"],
    )
    assert (result.outcome, result.steps) == ("restored", RESTORE_AFTER_FORWARD)
    assert live_files(actions) == SAVED
    assert (result.readbacks[-1].expected, result.readbacks[-1].ok) == (PREV, True)


@pytest.mark.linux_only
def test_a_file_changed_between_the_save_and_the_write_that_the_plan_does_not_name_fails_the_check(
    tmp_path, monkeypatch
):
    """Another writer changes the .env after the guards (G11 holds the live files to the save) and
    before the write. The write neither reads nor touches it, the readback of NEW finds it
    differing from the snapshot, and the failure rule puts the saved bytes back."""

    class WriterAtCheckout(RouteHost):
        def checkout(self, commit):
            super().checkout(commit)
            (self.actions.root_home / ".env").write_bytes(b"KEY=another writer\n")

    reader, actions = real_config(tmp_path, monkeypatch, NEW, RoutePlan((ADD_JOBS,), ()))
    host = WriterAtCheckout(reader, actions)

    result = run_release(host, PINS, 0, MERGES)

    first = result.readbacks[0]
    assert (first.expected, [name for name, ok in first.checks.items() if not ok]) == (
        NEW, ["configuration"],
    )
    assert host.live_at_start[0] == {**SAVED, "config.yaml": WITH_JOBS}  # the entry was written
    assert (result.outcome, result.steps) == ("restored", RESTORE_AFTER_FORWARD)
    assert live_files(actions) == SAVED
    assert (actions.root_home / ".env").read_bytes() == b"KEY=1\n"
    assert (result.readbacks[-1].expected, result.readbacks[-1].ok) == (PREV, True)


@pytest.mark.parametrize(
    "edited", ["config.yaml", "profiles/coder/config.yaml"], ids=["default", "coder"]
)
def test_a_planned_file_changed_between_the_save_and_the_write_takes_the_release_back(
    tmp_path, monkeypatch, edited
):
    """Another writer changes a file that the plan names, during the environment sync: after G11
    held the live files to the save, before the write. The write finds the file differing from its
    save and raises before it writes anything, so the failure rule puts the saved bytes back. A
    write over the edit would hide it from the readback, which compares with the same rewrite:
    that release came out released."""

    class WriterDuringSync(RouteHost):
        def sync_environment(self):
            super().sync_environment()
            live = self.actions.root_home / edited
            live.write_bytes(live.read_bytes() + b"# another writer\n")

    reader, actions = real_config(tmp_path, monkeypatch, NEW, BOTH)
    host = WriterDuringSync(reader, actions)

    result = run_release(host, PINS, 0, MERGES)

    assert (result.outcome, result.steps) == (
        "restored",
        ("guards", "stop", "snapshot", "forward", "restore", "readback"),
    )
    assert result.error.startswith(f"RuntimeError: {edited} changed or is missing after ")
    assert host.calls.count("write routes") == 1
    assert host.started_on == [PREV]  # no unit started on NEW
    assert host.live_at_start == [SAVED]  # the only start is the restore's
    assert live_files(actions) == SAVED
    for text in live_files(actions).values():
        assert b"/v1/jobs" not in text and b"/v1/runs" not in text
    assert (result.readbacks[-1].expected, result.readbacks[-1].ok) == (PREV, True)


@pytest.mark.parametrize(
    "kind",
    ["a regular file", pytest.param("a symbolic link", marks=pytest.mark.linux_only)],
)
def test_a_profile_marked_deleted_between_the_save_and_the_write_takes_the_release_back(
    tmp_path, monkeypatch, kind
):
    """Another process marks the coder profile deleted during the environment sync: after G11 held
    the live files to the save, before the write. The restore skips a deleted profile, so an entry
    written into it would stay. The write raises before it writes either planned file, though its
    first change is for the root home, and the failure rule takes the release back. The release
    ends failed, not released: the live listing leaves a deleted profile out and the snapshot holds
    its file, so the readback of PREV cannot hold. The profile's config.yaml, its link and the
    link's target keep what they held."""

    class DeletedDuringSync(RouteHost):
        def sync_environment(self):
            super().sync_environment()
            mark_named_profile_deleted(self.actions.root_home / "profiles" / "coder")

    reader, actions = real_config(tmp_path, monkeypatch, NEW, RoutePlan((ADD_JOBS, ADD_RUNS), ()))
    coder = actions.root_home / "profiles" / "coder" / "config.yaml"
    holder = coder
    if kind == "a symbolic link":
        holder = tmp_path / "elsewhere" / "config.yaml"
        holder.parent.mkdir()
        holder.write_bytes(CODER_TEXT)
        coder.unlink()
        coder.symlink_to(holder)
    host = DeletedDuringSync(reader, actions)

    result = run_release(host, PINS, 0, MERGES)

    assert result.error == (
        "RuntimeError: profiles/coder/config.yaml belongs to a profile that is marked deleted"
    )
    assert (result.outcome, result.steps, result.restore_errors) == (
        "failed", ("guards", "stop", "snapshot", "forward", "restore", "readback"), (),
    )
    last = result.readbacks[-1]
    assert (last.expected, [name for name, ok in last.checks.items() if not ok]) == (
        PREV, ["configuration"],
    )
    assert host.calls.count("write routes") == 1
    assert host.started_on == [PREV]  # no unit started on NEW
    assert host.live_at_start == [SAVED]  # the only start is the restore's
    assert live_files(actions) == SAVED
    assert holder.read_bytes() == CODER_TEXT
    assert coder.is_symlink() == (kind == "a symbolic link")
    for text in live_files(actions).values():
        assert b"/v1/jobs" not in text and b"/v1/runs" not in text
    assert sorted(tmp_path.rglob("*.release-*")) == []


# The old fixed staging name beside the root home's config.yaml, and the placeholder bytes that a
# file there holds, multibyte and with a NUL so that a copy or a rewrite of them shows.
OLD_STAGING = ".config.yaml.release-routes"
PLACEHOLDER = "占位 placeholder é\x00 end\n".encode()


@pytest.mark.linux_only
@pytest.mark.parametrize("profile", ["a profile marked deleted", "a served profile"])
def test_a_link_to_the_old_staging_name_in_another_home_keeps_its_target_through_a_release(
    tmp_path, monkeypatch, profile
):
    """The finding, through the real sequence: the config.yaml of another home links to the old
    fixed staging name beside the root home's config.yaml, which the plan names. The write stages
    under a new name, so the file that the link leads to is neither removed nor replaced: the
    release is released, the root home's config.yaml holds the entry, the link keeps its target and
    the target its bytes. As a release does, the configuration is saved after the link and, for the
    profile that is marked deleted, after the mark."""
    reader, actions = real_config(tmp_path, monkeypatch, NEW, RoutePlan((ADD_JOBS,), ()))
    root = actions.root_home
    staged, other = root / OLD_STAGING, root / "profiles" / "other"
    staged.write_bytes(PLACEHOLDER)
    other.mkdir()
    (other / "config.yaml").symlink_to(staged)
    if profile == "a profile marked deleted":
        mark_named_profile_deleted(other)
    actions.save_config_snapshot(NEW)
    host = RouteHost(reader, actions)

    result = run_release(host, PINS, 0, MERGES)

    assert (result.outcome, result.steps) == ("released", FORWARD_ONLY)
    assert live_files(actions) == {**SAVED, "config.yaml": WITH_JOBS}
    assert staged.is_file() and not staged.is_symlink() and staged.read_bytes() == PLACEHOLDER
    assert os.readlink(other / "config.yaml") == str(staged)
    assert sorted(tmp_path.rglob(OLD_STAGING + "-*")) == []


@pytest.mark.parametrize("switch", ["sync_fails", "sync_mismatches", "environment_unreadable"])
def test_nothing_is_written_when_the_environment_does_not_hold(tmp_path, monkeypatch, switch):
    reader, actions = real_config(tmp_path, monkeypatch, NEW, BOTH)
    host = RouteHost(reader, actions, **{switch: {NEW}})

    result = run_release(host, PINS, 1, MERGES)

    assert result.outcome == "restored"
    assert "write routes" not in host.calls
    assert host.live_at_start == [SAVED]
    assert live_files(actions) == SAVED
    assert sorted(tmp_path.rglob(OLD_STAGING + "*")) == []


def test_with_the_empty_plan_each_move_takes_its_steps_and_no_file_changes(tmp_path, monkeypatch):
    reader, actions = real_config(tmp_path, monkeypatch, NEW, RoutePlan((), ()))

    def tree():
        return {
            path: (path.read_bytes(), path.stat().st_mode)
            for path in tmp_path.rglob("*")
            if path.is_file()
        }

    before = tree()
    host = RouteHost(reader, actions)

    result = run_release(host, PINS, 2, MERGES)

    assert (result.outcome, result.steps) == ("released", TIER2)
    assert host.calls.count("write routes") == 2  # asked at each forward move, and wrote nothing
    assert host.live_at_start == [SAVED] * 4
    assert [readback.checks["configuration"] for readback in result.readbacks] == [True] * 4
    assert tree() == before


def test_the_protocol_names_the_two_route_members_with_the_signatures_of_the_actions():
    """Point 9: ReleaseHost holds write_route_entries and expected_config as points 7 and 8 give
    them, and the real actions have the same two signatures."""

    def shape(function):
        signature = inspect.signature(function, eval_str=True)
        parameters = [(name, held.annotation) for name, held in signature.parameters.items()]
        return parameters, signature.return_annotation

    bare = inspect.Parameter.empty
    signatures = {
        "write_route_entries": ([("self", bare)], None),
        "expected_config": (
            [("self", bare), ("version", str), ("snapshot", Mapping[str, str])], dict[str, str],
        ),
    }
    for name, signature in signatures.items():
        assert shape(getattr(release_runner.ReleaseHost, name)) == signature
        assert shape(getattr(ReleaseHostActions, name)) == signature


# The routes readback (card 7): asked of each readback of NEW, and only when the plan adds an entry.

ADDS_MODELS = RoutePlan((RouteChange("coder", ("GET /v1/models",), ()),), ())
NOT_PROVEN = "The route GET /v1/models did not answer for role coder after the release: entry missing (403)."


def _routes(host: FakeHost, plan: RoutePlan = ADDS_MODELS, proves_from: int | None = None) -> list[str]:
    """Give ``host`` the release's plan and a routes readback that holds from its read numbered
    ``proves_from`` on (never when None); returns the versions it was asked, in order."""
    asked: list[str] = []

    def routes_answer(version):
        asked.append(version)
        if proves_from is None or len(asked) < proves_from:
            raise release_runner.RouteNotProven("GET /v1/models", "coder", "entry missing", 403)
        return True

    host.planned_routes, host.routes_answer = plan, routes_answer
    return asked


def test_the_routes_check_is_asked_of_each_readback_of_new_and_of_none_of_prev():
    host = FakeHost()
    asked = _routes(host, proves_from=1)

    result = run_release(host, PINS, 2, MERGES)

    assert result.outcome == "released"
    assert [(readback.expected, list(readback.checks)[-1]) for readback in result.readbacks] == [
        (NEW, "routes"), (PREV, "environment"), (NEW, "routes"), (NEW, "routes"),
    ]
    assert asked == [NEW, NEW, NEW]


@pytest.mark.parametrize(
    "plan",
    [RoutePlan((), ()), RoutePlan((RouteChange("coder", (), ("GET /v1/models",)),), ()), None],
    ids=["empty", "removes-only", "missing"],
)
def test_a_plan_that_adds_no_entry_asks_no_routes_check(plan):
    host = FakeHost()
    asked = _routes(host, plan)

    result = run_release(host, PINS, 2, MERGES)

    assert result.outcome == "released"
    assert not any("routes" in readback.checks for readback in result.readbacks)
    assert asked == []


def test_a_route_that_never_proves_itself_takes_the_release_back_after_twelve_reads(waits):
    """Twelve reads, five seconds apart; the restore's PREV readback does not ask the check."""
    host = FakeHost()
    asked = _routes(host)

    result = run_release(host, PINS, 1, MERGES)

    assert (result.outcome, result.steps) == ("restored", RESTORE_AFTER_FORWARD)
    assert (waits, asked) == ([5] * 11, [NEW] * 12)
    assert result.error == f"ReadbackFailed: routes did not hold on {NEW}"
    assert [(readback.expected, readback.ok) for readback in result.readbacks] == [
        (NEW, False), (PREV, True),
    ]
    assert result.readbacks[0].errors == {"routes": f"RouteNotProven: {NOT_PROVEN}"}
    assert release_runner.route_not_proven(result.readbacks) == NOT_PROVEN


def test_a_route_that_proves_itself_on_a_later_read_keeps_new(waits):
    host = FakeHost()
    asked = _routes(host, proves_from=3)

    result = run_release(host, PINS, 1, MERGES)

    assert result.outcome == "released"
    assert (waits, asked) == ([5, 5], [NEW] * 4)  # three reads after the move, one after the start
    assert release_runner.route_not_proven(result.readbacks) == ""


def test_a_take_back_reads_prev_without_the_routes_check(waits):
    host = FakeHost(head=NEW, running=NEW)
    asked = _routes(host)

    result = release_runner.take_back(host, PINS)

    assert asked == [] and not any("routes" in readback.checks for readback in result.readbacks)
