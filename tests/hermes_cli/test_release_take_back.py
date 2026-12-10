"""Card 10 of the owner app release plan: in a batch with a platform part and an owner app part,
the platform goes back to PREV when the owner app part is refused or restored after the platform
part was released, in ``hermes release run`` and in its recovery (owner facts m3-card-10, point
29; F1 to F8 are the failures of its point 19).

Each test parses the registered command and runs it under a temporary root home, on the release
record of that home, with test_release_owner_app_run's owner app stubs. In a run the platform host
is Host: test_release_owner_app_run's PlatformHost, whose units, checkout and environment move as
on the release host, each move noted in its journal in the words of RESTORE. In a recovery it is
test_release_recover's FakeHost, which notes the same moves. A batch's job script move is Move. No
test runs a command on a server or makes a docker, git or GitHub call."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent import estop
from hermes_cli import release_job_script, release_runner, release_unit
from hermes_cli import release_ledger as ledger
from hermes_cli.release_guards import Pins
from tests.hermes_cli.test_release_owner_app_run import (
    _NUMBERS, APP_GUARDS_FAILED, APP_NEW, APP_OTHER, APP_PREV, APP_STEPS, CONTAINER, EXIT, FAILED,
    FAILED_AFTER, GOING_BACK, MIDWAY, NOTHING_WRITTEN, OWNER_LINES, PLATFORM_PR, PLATFORM_STEPS, RESTORED,
    SECRET, STAYS_PAUSED, STEP_FAILED, STOPPED, App, PlatformHost, _accepted_parts, _app_recovery, _batch,
    _commit, _reason, _released_app_part, _releasing, _result,
)
from tests.hermes_cli.test_release_recover import RESTORE, _command, _midway, _snapshots
from tests.hermes_cli.test_release_recover import FakeHost as RecoverHost
from tests.hermes_cli.test_release_run import (
    BEFORE_PAUSE, FEATURE, NEW, OWNER, PREV, SETTINGS, TOKEN, TREE, _batches, _parsed_run,
    _platform_environment, _sentinel, _spy, _stop_signal,
)

PINS = Pins(new=NEW, prev=PREV)
ATTEMPTS = release_runner.READBACK_ATTEMPTS
# The platform runner's moves in a run of tier 1 on Host: its stop, then its forward move, which
# stops the units, checks NEW out and starts them, and the start that closes the sequence.
FORWARD = ["stop", "stop", f"checkout {NEW}", "start", "start"]
# The same with a job script move (Move): its install before the checkout, the proof of NEW right
# before each start, and the job script read of each readback.
READ_NEW, READ_PREV = f"script read {NEW}", f"script read {PREV}"
FORWARD_MOVED = [
    "stop", "stop", "script install", f"checkout {NEW}", READ_NEW, "start", READ_NEW, READ_NEW, "start", READ_NEW,
]
# BACK_STEPS with a job script move: RESTORE with the rollback of the script and the proof of PREV
# right before the start.
SCRIPT_BACK = [*RESTORE[:4], "script restore", READ_PREV, "start"]
# The line before the take-back's steps, then its readback of PREV as _print_readbacks prints it.
TAKING_BACK = "The owner app part was {}: the platform goes back to PREV {}."
CHECKS = ("R1", "R2", "R3", "R4", "R5", "R6", "fleet version", "configuration", "environment")
# The two fixed restore errors of the runner, up to their first colon.
NOT_RESTORED = "the job script was not restored"
NOT_STARTED = "the units were not started on PREV"
# The last lines of a run or a recovery.
ROLLED_BACK = "Batch {} was rolled back; its changes went back to the waiting decision."
KEPT = "Batch {} failed midway and is kept for recovery."
STAYS = "The platform stays paused ({})."
CAPPED = "Batch {} stays failed after {} recovery attempts: a person must bring the platform back."
# The text of each error a step of a take-back raises here: a key file's path, a multibyte
# character and a NUL. No printed line and no owner line may hold any of it.
ERROR = f"{SECRET} ☃\x00"
# What the take-back may ask of the host: the actions of BACK_STEPS, and the reads of PREV.
BACK_ACTIONS = {"stop_units", "checkout", "restore_environment", "restore_config", "start_units"}
PREV_READS = {
    "checkout_head", "venv_import_root", "checkout_root", "unit_active", "health_ok", "workspace_reads_ok",
    "fleet_version", "live_config", "expected_config", "named_config_snapshot", "environment_matches_lock",
}


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The root Hermes home at ``<tmp>/.hermes``, as in test_release_owner_app_run."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    temp = tmp_path / "tmp"  # the system's temporary folder, where card 2 makes the build folder
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setenv("HERMES_HOME", str(home))
    settings = {
        **SETTINGS, "venv_dir": str(_platform_environment(tmp_path, home)),
        "workspace_container": CONTAINER,
    }
    (home / "config.yaml").write_text(yaml.safe_dump({"release": settings}))
    return home


@pytest.fixture(autouse=True)
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The lines a release told the owner, in order."""
    from hermes_cli import release_cmd

    lines: list[str] = []
    monkeypatch.setattr(release_cmd, "_tell_owner", lines.append)
    return lines


@pytest.fixture(autouse=True)
def delivered(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The batch of each skill delivery; test_release_skills_delivery.py tests the step."""
    from hermes_cli import release_cmd

    batches: list[int] = []
    monkeypatch.setattr(release_cmd, "_deliver_skills", lambda batch_id, actions: batches.append(batch_id))
    return batches


@pytest.fixture(autouse=True)
def journeys(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry for each start of the owner journeys; test_release_run.py tests the start."""
    from hermes_cli import release_cmd

    starts: list[int] = []
    monkeypatch.setattr(release_cmd, "_start_journeys", lambda: starts.append(len(starts) + 1))
    return starts


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds of each wait between two reads of a readback, in order: none sleeps."""
    asked: list[float] = []
    monkeypatch.setattr(release_runner, "_wait", asked.append)
    return asked


@pytest.fixture(autouse=True)
def _default_sigint():
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous or signal.SIG_DFL)


@dataclass
class Host(PlatformHost):
    """test_release_owner_app_run's PlatformHost, whose platform units, checkout and environment
    move as on the release host, each move noted in the journal in the words of RESTORE. A unit
    stop leaves no platform unit running, and a start runs the checkout's version on units that
    stopped; a sync installs the checkout's packages, a restore PREV's. The health check fails on
    a version in ``unhealthy``, on the next ``flaky`` reads, and with ``raises`` on every read once
    set. A hook of ``at`` that raises is a step that fails before it changes anything."""

    running: str | None = PREV
    environment: str = PREV
    flaky: int = 0
    raises: BaseException | None = None

    def stop_units(self, units):
        self.note("stop")
        super().stop_units(units)
        self.running = None

    def start_units(self, units):
        self.note("start")
        if self.running is None:  # units that never stopped keep running what they ran
            self.running = self.head

    def checkout(self, commit):
        self.note(f"checkout {commit}")
        super().checkout(commit)

    def sync_environment(self):
        self.environment = self.head

    def restore_environment(self):
        self.note("restore environment")
        self.environment = PREV  # the release's copy of PREV's packages

    def restore_config(self):
        self.note("restore config")

    def environment_matches_lock(self):
        return self.environment == self.head

    def unit_active(self, unit):
        return unit == release_runner.SANDBOX_TUNNEL_UNIT or self.running is not None

    def health_ok(self):
        if self.raises is not None:
            raise self.raises
        if self.flaky:
            self.flaky -= 1
            return False
        return self.running is not None and self.running not in self.unhealthy

    def fleet_version(self):
        return self.running or ""


@dataclass(eq=False)
class Move:
    """The batch's job script move (release_job_script.JobScriptMove) as the platform runner uses
    it, its script in the state of version ``state``: install publishes NEW's file, restore puts
    PREV's baseline back, and holds(version) reads whether the script is in the state ``version``
    needs, on PREV its baseline and the receipt the move began from. Each call is noted. restore
    raises ``restore_raises`` before it changes anything, and the next ``unproved`` reads of PREV
    find it not proved."""

    note: Callable[[str], None]
    state: str = PREV
    restore_raises: BaseException | None = None
    unproved: int = 0

    def install(self):
        self.note("script install")
        self.state = NEW

    def restore(self):
        self.note("script restore")
        if self.restore_raises is not None:
            raise self.restore_raises
        self.state = PREV

    def holds(self, version):
        self.note(f"script read {version}")
        if version == PREV and self.unproved:
            self.unproved -= 1
            return False
        return self.state == version


class Asked:
    """A host that notes the name of each thing asked of it in ``names``, then lets ``host``
    answer."""

    def __init__(self, host) -> None:
        self.host, self.names = host, []

    def __getattr__(self, name):
        self.names.append(name)
        return getattr(self.host, name)


def _run_on(monkeypatch: pytest.MonkeyPatch, host: PlatformHost, move: Move | None = None) -> int:
    """``hermes release run`` on ``host``, as test_release_run's _run runs it, whose spy of the
    platform runner also takes a job script move and keeps the host, pins and move of each call in
    ``host.given``; with ``move``, the batch's job script move is ``move``."""
    from hermes_cli import release_cmd

    if move is not None:
        monkeypatch.setattr(release_cmd, "_job_script", lambda *args: move)
    args = _parsed_run()
    for adapter in ("LiveHostReader", "ReleaseHostActions"):
        monkeypatch.setattr(release_cmd, adapter, lambda **settings: host)
    monkeypatch.setattr(release_cmd, "secrets", SimpleNamespace(token_hex=lambda nbytes: TOKEN))
    host.clock.install(monkeypatch)
    _spy(monkeypatch, ledger, "begin_release", lambda *args, **versions: host.note("begin"))
    _spy(monkeypatch, ledger, "finish_release", lambda *_, outcome: host.note(f"outcome {outcome}"))
    _spy(monkeypatch, estop, "disengage", lambda: host.note("resume"))
    host.given = []

    def runner(given, pins, tier, merges, *, job_script=None):
        host.given.append((given, pins, job_script))
        host.note("runner")

    host.results = _spy(monkeypatch, release_cmd, "run_release", runner)
    host.pause = _sentinel()
    try:
        code = args.func(args)
    except KeyboardInterrupt:  # an interrupt the run lets through would end the whole session
        pytest.fail("an interrupt escaped the run")
    assert not host.at, "a hook was never reached"
    return code


def _run_parts(monkeypatch, root, *kinds, host=None, move=None, **app) -> tuple[int, int, PlatformHost, App]:
    """Accept a batch of ``kinds`` and run ``hermes release run`` on it, on ``host`` (a Host unless
    given), the owner app stubbed as ``app`` says."""
    batch_id = _accepted_parts(*kinds)
    host = host or Host()
    stub = App(root.parent, host.note, **app).install(monkeypatch)
    return batch_id, _run_on(monkeypatch, host, move), host, stub


def _asked(monkeypatch: pytest.MonkeyPatch, name: str) -> list[tuple]:
    """The host, pins and job script move of each call of the platform runner's ``name``, which
    then runs; on a runner without it (main before card 10, for take_back), no call is noted."""
    calls, real = [], getattr(release_runner, name, None)

    def spy(host, pins, **kwargs):
        calls.append((host, pins, kwargs.get("job_script")))
        return real(host, pins, **kwargs)

    monkeypatch.setattr(release_runner, name, spy, raising=False)
    return calls


def _raising(error: BaseException) -> Callable[..., None]:
    """A call, or a hook of Host's ``at``, that raises ``error``."""

    def call(*args, **kwargs):
        raise error

    return call


def _prev_line(*failed: str, raised: str = "", script: bool = False) -> str:
    """The line _print_readbacks prints for the take-back's one readback of PREV: each check in
    ``failed`` failed, R4 with the error type ``raised`` when its read raised."""
    checks = ", ".join(
        f"{name} failed" + (f" with {raised}" if raised and name == "R4" else "") if name in failed
        else f"{name} held"
        for name in (*CHECKS, *(("job script",) if script else ()))
    )
    return f"Readback 1 of 1, expecting {PREV}: {'failed' if failed else 'held'} ({checks})."


def _members(batch_id: int) -> list[str]:
    """The merge commits of the batch's changes, in its order."""
    return [member["merge_commit"] for member in _batch(batch_id)["members"]]


def _waiting() -> list[str]:
    """The merge commits of the one waiting decision's changes, in its order."""
    [waiting] = [batch for batch in _batches() if batch["state"] in ("open", "deferred")]
    return [member["merge_commit"] for member in waiting["members"]]


def _merged_later() -> str:
    """Record a platform change merged after the batch was accepted, which waits in the one
    waiting decision; returns its commit."""
    number = next(_NUMBERS)
    commit = _commit(f"platform change {number}")
    with contextlib.closing(ledger.connect()) as conn:
        ledger.record_merge(
            conn, merge_commit=commit, pr_url=PLATFORM_PR.format(number), reviewed_base=PREV,
            reviewed_head=FEATURE, reviewed_tree=TREE, tier=1, card_id=f"t_{commit[:8]}", on_main=True,
        )
    return commit


def _back_at_prev() -> RecoverHost:
    """A host whose take-back stopped right after its checkout of PREV: the units stopped, the
    checkout at PREV and the environment still NEW's."""
    return RecoverHost(head=PREV, running=None, active={release_runner.SANDBOX_TUNNEL_UNIT}, environment=NEW)


def _no_trace(out: str) -> bool:
    """Whether the output holds no part of ERROR."""
    return SECRET not in out and "☃" not in out and "\x00" not in out


# --- point 14: the one take-back of the platform runner -----------------------------------------


@pytest.mark.parametrize("moved", [False, True], ids=["no-job-script", "job-script"])
def test_take_back_is_the_runner_s_way_back_with_its_readback_of_prev_and_nothing_forward(
    root, monkeypatch, moved
):
    """Point 14: take_back takes the same _with_job_script, _restore and _read_back as the failure
    path of run_release, so BACK_STEPS through _restore, on a host the platform part left at NEW,
    with the job script proof before the start and its read after it when the batch has a move.
    Its result holds its restore steps, its readback of PREV and its restore errors, and no guard.
    It asks no guard, fetches nothing, syncs nothing forward, takes no snapshot and restores no
    database: the host is asked the back steps' actions and the reads of PREV, nothing else."""
    host = Host(head=NEW, running=NEW, environment=NEW)
    move = Move(host.note, state=NEW) if moved else None
    asked, used = Asked(host), []
    for name in ("_with_job_script", "_restore", "_read_back"):
        real = getattr(release_runner, name)
        monkeypatch.setattr(
            release_runner, name,
            lambda *args, real=real, name=name, **kwargs: used.append(name) or real(*args, **kwargs),
        )

    result = release_runner.take_back(asked, PINS, job_script=move)

    assert used == ["_with_job_script", "_restore", "_read_back"]
    assert (result.outcome, result.steps, result.guards, result.error, result.restore_errors) == (
        "restored", ("restore", "readback"), (), "", ()
    )
    [readback] = result.readbacks
    assert (readback.expected, readback.ok) == (PREV, True)
    assert list(readback.checks) == [*CHECKS, *(["job script"] if moved else [])]
    assert host.journal == ([*SCRIPT_BACK, READ_PREV] if moved else RESTORE)
    assert set(asked.names) == BACK_ACTIONS | PREV_READS


# --- point 15 and point 29 a: the take-back of a run --------------------------------------------


@pytest.mark.parametrize("kinds", [("platform", "app"), ("app", "platform")], ids=["platform-first", "app-first"])
@pytest.mark.parametrize(
    ("app", "stop_at", "part", "app_steps", "line"),
    [
        ({"result": _result("refused")}, None, "refused", [*APP_STEPS[:4], "app move back"],
         APP_GUARDS_FAILED.format("s", "G1, G3")),
        ({"result": _result("restored")}, None, "restored", [*APP_STEPS[:4], "app move back"],
         FAILED_AFTER.format("ReadbackFailed: the owner app did not read back")),
        ({"fetched": RuntimeError(SECRET)}, None, "refused", ["app fetch"], STEP_FAILED.format("RuntimeError")),
        ({"result": _result("released")}, "app build", "refused", [*APP_STEPS[:3], "app move back"], STOPPED),
    ],
    ids=["fresh-guard", "restored", "before-runner", "stop-flag"],
)
def test_a_mixed_run_takes_the_platform_back_once_after_an_owner_app_part_refused_or_restored(
    root, monkeypatch, capsys, sent, delivered, journeys, kinds, app, stop_at, part, app_steps, line
):
    """F1 and F2, points 15, 17 and 29 a: an owner app part refused on a fresh guard, before its
    runner or on the stop flag, or restored by its runner, after the platform part was released.
    After the part and its page check's move back, and before the outcome, the run takes the
    platform back once, on its own host, with the platform runner's pins: the units stop, PREV is
    checked out with its environment and configuration, the units start, and PREV reads back.
    The batch is restored: its changes, both parts', go back to the waiting decision in merge
    order, the release's own pause goes, and no route line, skill delivery or journey follows."""
    host = Host()
    if stop_at is not None:
        host.at[(stop_at, 1)] = _stop_signal
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, host, _app = _run_parts(monkeypatch, root, *kinds, host=host, **app)

    assert code == release_unit.RESTORED_EXIT_STATUS
    paused = f"pause 'release {batch_id}' at {root / 'ESTOP'}"
    assert host.journal == [
        "app label", *BEFORE_PAUSE, paused, *PLATFORM_STEPS, *FORWARD, *app_steps, *RESTORE,
        "outcome restored", "resume",
    ]
    assert len(taken) == 1 and taken == host.given  # the run's host and pins, and no job script move
    assert (host.head, host.running, host.environment) == (PREV, PREV, PREV)
    batch = _batch(batch_id)
    assert (batch["state"], batch["outcome"], batch["members"]) == ("folded", "restored", [])
    assert (batch["prev"], batch["new"], batch["app_prev"], batch["app_new"]) == (PREV, NEW, APP_PREV, APP_NEW)
    assert _waiting() == [NEW if kind == "platform" else APP_NEW for kind in kinds]
    assert sent == [RESTORED.format(batch_id)]
    assert delivered == [] and journeys == [] and _sentinel() is None
    out = capsys.readouterr().out.splitlines()
    assert line in out
    start = out.index(TAKING_BACK.format(part, PREV))
    assert out[start:] == [TAKING_BACK.format(part, PREV), _prev_line(), ROLLED_BACK.format(batch_id)]


@pytest.mark.parametrize("kinds", [("platform", "app"), ("app", "platform")], ids=["platform-first", "app-first"])
def test_a_take_back_returns_both_parts_after_a_waiting_member_and_keeps_the_last_released_versions(
    root, monkeypatch, sent, kinds
):
    """Points 13, 17 and 29 a: the waiting decision already holds a change merged after the batch
    was accepted. The restored batch's changes join it in merge order, before that change, and the
    last released versions stay those of the batch released before."""
    _released_app_part()  # last released: PREV, and APP_PREV
    batch_id = _accepted_parts(*kinds)
    members = _members(batch_id)
    later = _merged_later()
    host = Host()
    App(root.parent, host.note, result=_result("refused")).install(monkeypatch)

    assert _run_on(monkeypatch, host) == release_unit.RESTORED_EXIT_STATUS
    assert host.journal[-len(RESTORE) - 2:] == [*RESTORE, "outcome restored", "resume"]
    assert _waiting() == [*members, later]
    with contextlib.closing(ledger.connect()) as conn:
        assert (ledger.last_released(conn), ledger.last_released_app(conn)) == (PREV, APP_PREV)
    assert sent == [RESTORED.format(batch_id)]


@pytest.mark.parametrize("result", [_result("failed"), RuntimeError(ERROR)], ids=["failed", "raises"])
@pytest.mark.parametrize(
    ("running", "outcome", "calls"),
    [
        (APP_NEW, "released", ["app recover", "app remove backup"]),
        (APP_PREV, "restored", ["app recover", "app move back", *RESTORE]),
    ],
    ids=["next-start-at-app-new", "next-start-at-app-prev"],
)
def test_a_failed_owner_app_part_keeps_the_batch_failed_for_a_recovery_that_reads_both_parts(
    root, monkeypatch, capsys, sent, delivered, journeys, result, running, outcome, calls
):
    """F3 and point 15: an owner app part that failed, or whose runner raised with no result,
    leaves the batch failed with both parts' changes and the release's own pause, and takes nothing
    back. The next start reads both parts: NEW with APP_NEW stays released, NEW with APP_PREV is
    taken back (point 16)."""
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, host, _app = _run_parts(monkeypatch, root, "platform", "app", result=result)

    assert code == 1 and taken == []
    assert host.journal[-2:] == ["app runner", "outcome failed"]  # no platform step after the part
    assert (host.head, host.running) == (NEW, NEW)
    assert (_batch(batch_id)["state"], _members(batch_id)) == ("failed", [NEW, APP_NEW])
    assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
    assert _reason(_sentinel()) == f"release {batch_id}"
    assert delivered == [] and journeys == []
    out = capsys.readouterr().out
    assert _no_trace(out) and (MIDWAY in out.splitlines()) == isinstance(result, Exception)

    recovering = RecoverHost()  # the platform at NEW, as the run left it
    App(root.parent, recovering.calls.append, running=running).install(monkeypatch)
    assert _command(monkeypatch, recovering, "run", str(batch_id)) == EXIT[outcome]
    assert recovering.calls == calls
    assert len(taken) == (1 if outcome == "restored" else 0)
    assert _batch(batch_id)["outcome"] == outcome
    assert sent[1:] == [OWNER_LINES[outcome].format(batch_id)]


# --- F4 to F6 and point 29 b and c: a take-back that fails, and the read budget -----------------


@pytest.mark.parametrize(
    ("at", "failed", "reads", "outcome"),
    [
        (("stop", 3), ("fleet version",), ATTEMPTS, "failed"),
        ((f"checkout {PREV}", 1), ("R1", "fleet version", "environment"), ATTEMPTS, "failed"),
        (("restore environment", 1), ("environment",), ATTEMPTS, "failed"),
        (("restore config", 1), (), 1, "restored"),
        (("start", 3), ("R3", "R4", "fleet version"), 1, "failed"),
    ],
    ids=["stop", "checkout", "environment", "configuration", "start"],
)
def test_a_failed_platform_step_of_a_take_back_keeps_its_error_and_the_restore_sequence(
    root, monkeypatch, capsys, sent, delivered, journeys, waits, at, failed, reads, outcome
):
    """F4: one platform step of the take-back fails, its error a key file's path with a multibyte
    character and a NUL. Every other step of the restore sequence is still taken and PREV is read
    back, until it holds or the read budget is spent after a start that went through, once after
    one that did not. The batch is restored only when PREV reads back: an error of the
    configuration's restore with PREV read back is restored (point 8). The error shows its type
    only."""
    host = Host()
    host.at[at] = _raising(OSError(ERROR))
    batch_id, code, host, _app = _run_parts(
        monkeypatch, root, "platform", "app", host=host, result=_result("refused")
    )

    assert code == EXIT[outcome] and _batch(batch_id)["outcome"] == outcome
    assert host.journal[host.journal.index("app move back") + 1:] == [
        *RESTORE, f"outcome {outcome}", *(["resume"] if outcome == "restored" else []),
    ]
    assert waits == [release_runner.READBACK_INTERVAL_SECONDS] * (reads - 1)
    out = capsys.readouterr().out
    lines = out.splitlines()
    end = (
        [ROLLED_BACK.format(batch_id)] if outcome == "restored"
        else [KEPT.format(batch_id), STAYS.format(f"release {batch_id}")]
    )
    start = lines.index(TAKING_BACK.format("refused", PREV))
    assert lines[start:] == [TAKING_BACK.format("refused", PREV), _prev_line(*failed), GOING_BACK.format("OSError"), *end]
    assert _no_trace(out) and not [line for line in sent if not _no_trace(line)]
    if outcome == "failed":
        assert sent == [FAILED.format(batch_id) + STAYS_PAUSED] and _members(batch_id) == [NEW, APP_NEW]
        assert _reason(_sentinel()) == f"release {batch_id}"
    else:
        assert sent == [RESTORED.format(batch_id)] and _sentinel() is None
    assert delivered == [] and journeys == []


_HOOKS = {
    "stop": ("stop", 3), "checkout": (f"checkout {PREV}", 1), "environment": ("restore environment", 1),
    "configuration": ("restore config", 1), "start": ("start", 3),
}


@pytest.mark.parametrize(
    ("fault", "noted", "reads", "failed", "errors", "outcome"),
    [
        (None, SCRIPT_BACK, 1, (), [], "restored"),
        ("stop", SCRIPT_BACK, ATTEMPTS, ("fleet version",), ["OSError"], "failed"),
        ("checkout", SCRIPT_BACK[:4], 1, ("R1", "R3", "R4", "fleet version", "environment", "job script"),
         ["OSError", NOT_RESTORED, NOT_STARTED], "failed"),
        ("environment", SCRIPT_BACK, ATTEMPTS, ("environment",), ["OSError"], "failed"),
        ("configuration", SCRIPT_BACK, 1, (), ["OSError"], "restored"),
        ("rollback", SCRIPT_BACK[:5], 1, ("R3", "R4", "fleet version", "job script"), ["OSError", NOT_STARTED],
         "failed"),
        ("proof", SCRIPT_BACK[:6], 1, ("R3", "R4", "fleet version"), ["ReadbackFailed", NOT_STARTED], "failed"),
        ("start", SCRIPT_BACK, 1, ("R3", "R4", "fleet version"), ["OSError"], "failed"),
    ],
    ids=["no-fault", "stop", "checkout", "environment", "configuration", "rollback", "proof", "start"],
)
def test_a_single_fault_at_each_back_step_of_a_take_back_with_a_job_script_move(
    root, monkeypatch, capsys, sent, waits, fault, noted, reads, failed, errors, outcome
):
    """F4, F5 and point 29 c: a batch with a bound platform job script move. The run gives its
    take-back the move it gave the platform runner, and PREV starts only once the script's
    rollback went through and the proof of PREV, its baseline and the receipt the move began from,
    held right before the start. One fault at a time at each back step keeps the runner's rules: a
    checkout of PREV that failed restores no script and starts nothing, a rollback or proof that
    failed starts nothing, and each of them leaves the batch failed."""
    host = Host()
    move = Move(
        host.note, restore_raises=OSError(ERROR) if fault == "rollback" else None, unproved=int(fault == "proof")
    )
    if fault in _HOOKS:
        host.at[_HOOKS[fault]] = _raising(OSError(ERROR))
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, host, _app = _run_parts(
        monkeypatch, root, "platform", "app", host=host, move=move, result=_result("refused")
    )

    assert code == EXIT[outcome] and _batch(batch_id)["outcome"] == outcome
    paused = f"pause 'release {batch_id}' at {root / 'ESTOP'}"
    assert host.journal == [
        "app label", *BEFORE_PAUSE, paused, *PLATFORM_STEPS, *FORWARD_MOVED, *APP_STEPS[:4], "app move back",
        *noted, *[READ_PREV] * reads, f"outcome {outcome}", *(["resume"] if outcome == "restored" else []),
    ]
    assert len(taken) == 1 and taken == host.given and taken[0][2] is move
    assert waits == [release_runner.READBACK_INTERVAL_SECONDS] * (reads - 1)
    out = capsys.readouterr().out
    lines = out.splitlines()
    end = (
        [ROLLED_BACK.format(batch_id)] if outcome == "restored"
        else [KEPT.format(batch_id), STAYS.format(f"release {batch_id}")]
    )
    start = lines.index(TAKING_BACK.format("refused", PREV))
    assert lines[start:] == [
        TAKING_BACK.format("refused", PREV), _prev_line(*failed, script=True),
        *[GOING_BACK.format(error) for error in errors], *end,
    ]
    assert _no_trace(out)
    assert sent == [OWNER_LINES[outcome].format(batch_id) + (STAYS_PAUSED if outcome == "failed" else "")]


def test_a_take_back_whose_job_script_proof_fails_is_failed_even_when_prev_then_reads_back(
    root, monkeypatch, capsys, sent
):
    """F5: the proof of PREV right after the script's rollback fails, so the units do not start
    on PREV. On test_release_run's host, whose reads do not follow its units, PREV then reads back
    whole on that attempt: the batch is still failed, and keeps the release's pause."""
    host = PlatformHost()
    move = Move(host.note, unproved=1)
    batch_id, code, host, _app = _run_parts(
        monkeypatch, root, "platform", "app", host=host, move=move, result=_result("refused")
    )

    assert code == 1 and _batch(batch_id)["outcome"] == "failed"
    assert host.journal[host.journal.index("app move back"):] == [
        "app move back", "script restore", READ_PREV, READ_PREV, "outcome failed",
    ]
    assert (host.stops, host.head) == (3, PREV)
    out = capsys.readouterr().out.splitlines()
    start = out.index(TAKING_BACK.format("refused", PREV))
    assert out[start:start + 4] == [
        TAKING_BACK.format("refused", PREV), _prev_line(script=True), GOING_BACK.format("ReadbackFailed"),
        GOING_BACK.format(NOT_STARTED),
    ]
    assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
    assert _reason(_sentinel()) == f"release {batch_id}"


@pytest.mark.parametrize("start", ["started", "start-failed"])
@pytest.mark.parametrize("check", ["false", "raises"])
def test_a_prev_check_that_does_not_hold_within_the_read_budget_keeps_the_batch_failed(
    root, monkeypatch, capsys, sent, delivered, journeys, waits, check, start
):
    """F6 and point 29 b: PREV's health check, from the take-back's first step on, returns false
    or raises. After a start that went through it is read the whole budget, after one that failed
    once. The batch is failed: it keeps both parts' changes, the failed check and the release's
    pause, and no success line, skill delivery or journey follows."""
    host = Host()

    def unhealthy():
        if check == "false":
            host.unhealthy.add(PREV)
        else:
            host.raises = RuntimeError(ERROR)

    host.at[("stop", 3)] = unhealthy
    if start == "start-failed":
        host.at[("start", 3)] = _raising(OSError(ERROR))
    batch_id, code, host, _app = _run_parts(
        monkeypatch, root, "platform", "app", host=host, result=_result("refused")
    )

    started = start == "started"
    assert code == 1
    assert host.journal[host.journal.index("app move back") + 1:] == [*RESTORE, "outcome failed"]
    assert waits == [release_runner.READBACK_INTERVAL_SECONDS] * ((ATTEMPTS if started else 1) - 1)
    assert (_batch(batch_id)["state"], _members(batch_id)) == ("failed", [NEW, APP_NEW])
    assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
    assert _reason(_sentinel()) == f"release {batch_id}"
    assert delivered == [] and journeys == []
    out = capsys.readouterr().out
    lines = out.splitlines()
    failed = ("R4",) if started else ("R3", "R4", "fleet version")
    start_at = lines.index(TAKING_BACK.format("refused", PREV))
    assert lines[start_at:] == [
        TAKING_BACK.format("refused", PREV), _prev_line(*failed, raised="RuntimeError" if check == "raises" else ""),
        *([] if started else [GOING_BACK.format("OSError")]),
        KEPT.format(batch_id), STAYS.format(f"release {batch_id}"),
    ]
    assert _no_trace(out)


def test_a_transient_prev_failure_after_the_take_back_s_start_clears_within_the_read_budget(
    root, monkeypatch, capsys, sent, waits
):
    """Point 29 b: PREV's health check fails on every read of the budget but the last after the
    take-back's start: the batch is restored."""
    host = Host()
    host.at[("start", 3)] = lambda: setattr(host, "flaky", ATTEMPTS - 1)
    batch_id, code, host, _app = _run_parts(
        monkeypatch, root, "platform", "app", host=host, result=_result("refused")
    )

    assert code == release_unit.RESTORED_EXIT_STATUS and _batch(batch_id)["outcome"] == "restored"
    assert waits == [release_runner.READBACK_INTERVAL_SECONDS] * (ATTEMPTS - 1)
    assert _prev_line() in capsys.readouterr().out.splitlines()
    assert sent == [RESTORED.format(batch_id)] and _sentinel() is None


# --- point 16, point 18 and point 29 d: the take-back of a recovery -----------------------------


@pytest.mark.parametrize("command", ["recover", "run"])
@pytest.mark.parametrize(
    ("running", "app_calls"),
    [(APP_PREV, ["app recover", "app move back"]), (APP_OTHER, ["app recover", "app restore", "app move back"])],
    ids=["at-app-prev", "at-neither"],
)
def test_a_mixed_recovery_that_proves_new_and_restores_the_owner_app_takes_the_platform_back(
    root, monkeypatch, capsys, sent, delivered, journeys, command, running, app_calls
):
    """Point 16 and O1: the recovery proves the platform at NEW, and the owner app recovery
    restores APP_PREV and moves the page check back. Then the same take-back runs once, on the
    host the platform recovery read, with the stored pins: the batch is restored, its changes go
    back to the waiting decision and the release's own pause goes."""
    host = RecoverHost()  # the platform at NEW, released before the stop
    recovered, taken = _asked(monkeypatch, "recover"), _asked(monkeypatch, "take_back")
    batch_id, code, _app = _app_recovery(
        monkeypatch, root, host, "platform", "app", command=command, running=running
    )

    assert code == release_unit.RESTORED_EXIT_STATUS
    assert host.calls == [*app_calls, *RESTORE]
    assert len(taken) == 1 and taken == recovered and taken[0][1:] == (PINS, None)
    batch = _batch(batch_id)
    assert (batch["state"], batch["outcome"], batch["recovery_attempts"]) == ("folded", "restored", 1)
    assert _waiting() == [NEW, APP_NEW]
    assert sent == [RESTORED.format(batch_id)]
    assert delivered == [] and journeys == [] and _sentinel() is None
    out = capsys.readouterr().out.splitlines()
    start = out.index(TAKING_BACK.format("restored", PREV))
    assert out[start:] == [TAKING_BACK.format("restored", PREV), _prev_line(), ROLLED_BACK.format(batch_id)]


@pytest.mark.parametrize(
    ("restore_raises", "outcome"), [(None, "restored"), (OSError(ERROR), "failed")],
    ids=["rollback-proved", "rollback-fails"],
)
def test_a_mixed_recovery_takes_the_platform_back_with_the_job_script_move_it_recorded(
    root, monkeypatch, capsys, sent, restore_raises, outcome
):
    """Points 16 and 29 c: the take-back of a recovery is given the job script move the recovery
    rebuilt from its record, the one NEW was read back with. PREV starts only once the rollback
    and the proof of PREV held; a rollback that fails starts nothing and leaves the batch failed
    (F5)."""
    host = RecoverHost()
    move = Move(host.calls.append, state=NEW, restore_raises=restore_raises)
    monkeypatch.setattr(release_job_script, "recovery", lambda *args: move)
    recovered, taken = _asked(monkeypatch, "recover"), _asked(monkeypatch, "take_back")
    batch_id, code, _app = _app_recovery(monkeypatch, root, host, "platform", "app", running=APP_PREV)

    assert code == EXIT[outcome] and _batch(batch_id)["outcome"] == outcome
    assert len(taken) == 1 and taken == recovered and taken[0][2] is move
    back = SCRIPT_BACK if restore_raises is None else SCRIPT_BACK[:5]
    assert host.calls == [READ_NEW, "app recover", "app move back", *back, READ_PREV]
    out = capsys.readouterr().out
    assert _no_trace(out)
    if outcome == "failed":
        assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
        assert _reason(_sentinel()) == f"release {batch_id}"
        assert [GOING_BACK.format("OSError"), GOING_BACK.format(NOT_STARTED)] == [
            line for line in out.splitlines() if line.startswith(GOING_BACK.format(""))
        ]
    else:
        assert sent == [RESTORED.format(batch_id)] and _sentinel() is None


@pytest.mark.parametrize(
    ("make_host", "running", "calls", "taken_back", "outcome"),
    [
        (lambda: RecoverHost(head=PREV, running=PREV), APP_PREV, ["app recover", "app move back"], 0, "restored"),
        (_back_at_prev, APP_PREV, [*RESTORE, "app recover", "app move back"], 0, "restored"),
        (_midway, APP_PREV, [*RESTORE, "app recover", "app move back"], 0, "restored"),
        (RecoverHost, APP_PREV, ["app recover", "app move back", *RESTORE], 1, "restored"),
        (RecoverHost, APP_NEW, ["app recover", "app remove backup"], 0, "released"),
    ],
    ids=["both-old-pins", "partial-at-prev", "partial-at-new", "new-and-app-prev", "new-and-app-new"],
)
def test_the_next_start_follows_the_state_a_stopped_take_back_left(
    root, monkeypatch, sent, delivered, make_host, running, calls, taken_back, outcome
):
    """Point 18 and point 29 d: the release unit starts the batch again after a stop before its
    outcome. Both parts at their old pins are kept with no host step. A take-back stopped midway,
    the checkout at PREV or still at NEW, is finished by the platform recovery's own restore, with
    no second platform move. NEW with APP_PREV is taken back, and NEW with APP_NEW kept."""
    host = make_host()
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, _app = _app_recovery(
        monkeypatch, root, host, "platform", "app", command="run", running=running
    )

    assert code == EXIT[outcome] and _batch(batch_id)["outcome"] == outcome
    assert host.calls == calls
    assert len(taken) == taken_back
    assert _batch(batch_id)["recovery_attempts"] == 1
    assert sent == [OWNER_LINES[outcome].format(batch_id)] and _sentinel() is None
    assert delivered == ([batch_id] if outcome == "released" else [])


@pytest.mark.parametrize(
    ("kinds", "make_host", "app", "calls", "outcome"),
    [
        (("app",), RecoverHost, {"running": APP_PREV}, ["app recover", "app move back"], "restored"),
        (("platform", "app"), RecoverHost, {"running": APP_NEW, "healthy": False}, ["app recover", "app restore"],
         "failed"),
        (("platform", "app"), _midway, {"running": APP_PREV}, [*RESTORE, "app recover", "app move back"],
         "restored"),
        (("platform", "app"), _midway, {"running": APP_NEW}, [*RESTORE, "app recover", "app remove backup"],
         "failed"),
        (("platform", "app"), lambda: _midway(NEW, PREV), {"running": APP_PREV},
         [*RESTORE, "app recover", "app move back"], "failed"),
    ],
    ids=["app-only", "new-and-app-failed", "prev-and-app-prev", "prev-and-app-new", "failed-and-app-prev"],
)
def test_no_take_back_in_a_recovery_without_platform_new_and_a_restored_owner_app(
    root, monkeypatch, sent, kinds, make_host, app, calls, outcome
):
    """Points 16 and 29 f: only NEW with APP_PREV is taken back. An owner-app-only batch keeps its
    recovery; both parts restored finish restored with no second platform move; APP_NEW proved
    with the platform restored or failed stays failed, with no reverse owner app move."""
    host = make_host()
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, _app = _app_recovery(monkeypatch, root, host, *kinds, **app)

    assert taken == []
    assert host.calls == calls
    assert (code, _batch(batch_id)["outcome"]) == (EXIT[outcome], outcome)


def test_a_take_back_that_fails_at_the_last_attempt_ends_at_the_cap_and_asks_nothing_more(
    root, monkeypatch, capsys, sent
):
    """Points 20 and 29 d: the third recovery attempt proves NEW and APP_PREV, and its take-back
    does not read PREV back. The batch stays failed under the release's pause at the cap, and the
    next start asks the host nothing and takes nothing back."""
    batch_id = _releasing("platform", "app")
    with contextlib.closing(ledger.connect()) as conn:
        for _attempt in range(2):  # two recoveries that failed before
            ledger.begin_recovery(conn, batch_id)
            ledger.finish_release(conn, batch_id, outcome="failed")
    _snapshots(root, f"config/{NEW}")
    host = RecoverHost(unhealthy={PREV})
    App(root.parent, host.calls.append, running=APP_PREV).install(monkeypatch)
    taken = _asked(monkeypatch, "take_back")

    assert _command(monkeypatch, host, "run", str(batch_id)) == 0
    assert host.calls == ["app recover", "app move back", *RESTORE] and len(taken) == 1
    batch = _batch(batch_id)
    assert (batch["outcome"], batch["recovery_attempts"]) == ("failed", 3)
    assert _members(batch_id) == [NEW, APP_NEW]
    assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
    assert _reason(_sentinel()) == f"release {batch_id}"
    out = capsys.readouterr().out.splitlines()
    assert out[-3:] == [KEPT.format(batch_id), STAYS.format(f"release {batch_id}"), CAPPED.format(batch_id, 3)]

    assert _command(monkeypatch, host, "run", str(batch_id)) == 0
    assert host.calls == ["app recover", "app move back", *RESTORE] and len(taken) == 1
    assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
    assert capsys.readouterr().out.splitlines()[-1] == CAPPED.format(batch_id, 3)


def test_a_batch_restored_by_its_take_back_is_never_taken_back_again(root, monkeypatch, capsys, sent):
    """Points 18 and 29 d: once restored is recorded, the run exits with the status the release
    unit never starts again on, and a recovery asked of the folded batch refuses before any host
    step."""
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, _host, _app = _run_parts(monkeypatch, root, "platform", "app", result=_result("refused"))
    assert code == release_unit.RESTORED_EXIT_STATUS and len(taken) == 1
    capsys.readouterr()

    recovering = RecoverHost(head=PREV, running=PREV)
    app = App(root.parent, recovering.calls.append).install(monkeypatch)
    assert _command(monkeypatch, recovering, "recover", str(batch_id)) == 1
    assert recovering.calls == [] and app.calls == {} and len(taken) == 1
    assert _batch(batch_id)["state"] == "folded" and sent == [RESTORED.format(batch_id)]
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"Refused: batch {batch_id} is folded, not releasing or failed.", NOTHING_WRITTEN,
    ]


# --- O3: an owner's pause, F7 and F8 ------------------------------------------------------------


def test_an_owner_pause_written_over_the_release_s_own_before_a_run_s_take_back_stays(
    root, monkeypatch, capsys, sent
):
    """O3 and point 26: the owner pauses the platform over the release's own pause after the owner
    app part. The take-back reads no pause and runs, the batch is restored, and the owner's pause
    stays."""
    host = Host()
    host.at[("app move back", 1)] = lambda: estop.engage(OWNER).read_bytes()
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, host, _app = _run_parts(
        monkeypatch, root, "platform", "app", host=host, result=_result("refused")
    )

    assert code == release_unit.RESTORED_EXIT_STATUS and len(taken) == 1
    assert host.journal[host.journal.index("app move back") + 1:] == [
        f"pause {OWNER!r} at {root / 'ESTOP'}", *RESTORE, "outcome restored",
    ]
    assert _batch(batch_id)["outcome"] == "restored" and _reason(_sentinel()) == OWNER
    assert sent == [RESTORED.format(batch_id)]
    assert capsys.readouterr().out.splitlines()[-2:] == [ROLLED_BACK.format(batch_id), STAYS.format(OWNER)]


def test_an_owner_pause_found_at_the_end_of_a_recovery_s_take_back_stays(root, monkeypatch, capsys, sent):
    """O3 and point 29 d: an owner's pause stands in place of the release's own when the next
    start recovers the batch. The take-back runs, the batch is restored, and the owner's pause
    stays."""
    batch_id = _accepted_parts("platform", "app")
    with contextlib.closing(ledger.connect()) as conn:
        ledger.begin_release(conn, batch_id, prev=PREV, new=NEW, app_prev=APP_PREV, app_new=APP_NEW)
    estop.engage(OWNER)
    _snapshots(root, f"config/{NEW}")
    host = RecoverHost()
    App(root.parent, host.calls.append, running=APP_PREV).install(monkeypatch)
    taken = _asked(monkeypatch, "take_back")

    assert _command(monkeypatch, host, "run", str(batch_id)) == release_unit.RESTORED_EXIT_STATUS
    assert host.calls == ["app recover", "app move back", *RESTORE] and len(taken) == 1
    assert _batch(batch_id)["outcome"] == "restored" and _reason(_sentinel()) == OWNER
    assert sent == [RESTORED.format(batch_id)]
    assert capsys.readouterr().out.splitlines()[-2:] == [ROLLED_BACK.format(batch_id), STAYS.format(OWNER)]


@pytest.mark.parametrize("evidence", ["route snapshot", "job script record"])
def test_unreadable_route_or_job_script_evidence_leaves_the_platform_failed_with_no_platform_move(
    root, monkeypatch, sent, evidence
):
    """F7 and point 29 e: the recovery cannot read the route snapshot or the job script record it
    needs. The platform part is failed with no platform move, the owner app recovery still reads
    its part, and nothing is taken back: the batch stays failed under the release's pause."""
    from hermes_cli import release_cmd

    owner, name = (release_cmd, "_snapshot_plan") if evidence == "route snapshot" else (release_job_script, "recovery")
    monkeypatch.setattr(owner, name, _raising(OSError(ERROR)))
    taken = _asked(monkeypatch, "take_back")
    host = RecoverHost()
    batch_id, code, _app = _app_recovery(monkeypatch, root, host, "platform", "app", running=APP_PREV)

    assert code == 1 and taken == []
    assert host.calls == ["app recover", "app move back"]
    assert (_batch(batch_id)["outcome"], _members(batch_id)) == ("failed", [NEW, APP_NEW])
    assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
    assert _reason(_sentinel()) == f"release {batch_id}"


def _sentinel_fails(monkeypatch: pytest.MonkeyPatch, failure: str) -> Callable[[], None]:
    """Fail the pause sentinel's removal with EIO, and its read too for "readback", as a failing
    disk fails them, from the call of what this returns on (test_release_run's pattern)."""
    read_text, unlink = Path.read_text, os.unlink

    def eio(real):
        def call(path, *args, **kwargs):
            if Path(path).name == estop.SENTINEL_NAME:
                raise OSError(errno.EIO, os.strerror(errno.EIO), os.fspath(path))
            return real(path, *args, **kwargs)

        return call

    def fail():
        if failure == "readback":
            monkeypatch.setattr(Path, "read_text", eio(read_text))
        monkeypatch.setattr(os, "unlink", eio(unlink))

    return fail


@pytest.mark.parametrize("failure", ["removal", "readback"])
def test_a_run_restored_by_its_take_back_keeps_its_outcome_when_the_pause_cannot_be_removed_or_read(
    root, monkeypatch, capsys, sent, failure
):
    """F8 and point 29 e: restored is recorded, then the removal of the release's own pause fails,
    or the read of the pause. The run keeps the outcome and exit status 8, warns as today, and
    never tries the removal again."""
    host = Host()
    host.at[("outcome restored", 1)] = _sentinel_fails(monkeypatch, failure)
    batch_id, code, host, _app = _run_parts(
        monkeypatch, root, "platform", "app", host=host, result=_result("refused")
    )

    assert code == release_unit.RESTORED_EXIT_STATUS and _batch(batch_id)["outcome"] == "restored"
    assert json.loads(_sentinel())["release_token"] == TOKEN  # the release's own pause stays
    assert host.journal.count("resume") == (1 if failure == "removal" else 0)
    assert sent == [RESTORED.format(batch_id)]
    out = capsys.readouterr().out.splitlines()
    assert out[-2] == ROLLED_BACK.format(batch_id)
    assert out[-1] == (
        "The pause could not be read: the platform may still be paused by this release." if failure == "readback"
        else f"The platform is still paused (release {batch_id}): the release could not remove its pause"
        f" at {estop.sentinel_path()}."
    )


@pytest.mark.parametrize("failure", ["removal", "readback"])
def test_a_recovery_restored_by_its_take_back_keeps_its_outcome_when_the_pause_cannot_be_removed_or_read(
    root, monkeypatch, capsys, sent, failure
):
    """F8: as in the run, for the take-back of a recovery."""
    fail, finish = _sentinel_fails(monkeypatch, failure), ledger.finish_release

    def finished(conn, batch_id, *, outcome):
        result = finish(conn, batch_id, outcome=outcome)
        fail()
        return result

    monkeypatch.setattr(ledger, "finish_release", finished)
    host = RecoverHost()
    batch_id, code, _app = _app_recovery(monkeypatch, root, host, "platform", "app", running=APP_PREV)

    assert code == release_unit.RESTORED_EXIT_STATUS and _batch(batch_id)["outcome"] == "restored"
    assert host.calls == ["app recover", "app move back", *RESTORE]
    assert json.loads(_sentinel())["release_token"] == TOKEN
    assert sent == [RESTORED.format(batch_id)]
    out = capsys.readouterr().out.splitlines()
    assert out[-2] == ROLLED_BACK.format(batch_id)
    assert out[-1] == (
        "The pause could not be read: the platform may still be paused by this release." if failure == "readback"
        else f"The platform is still paused (release {batch_id}): the recovery could not remove its pause"
        f" at {estop.sentinel_path()}."
    )


# --- point 29 f: no take-back anywhere else, the earlier record and K6 --------------------------


@pytest.mark.parametrize(
    ("kinds", "app", "unhealthy", "paused", "outcome"),
    [
        (("platform",), {}, (), False, "released"),
        (("platform",), {}, (NEW,), False, "restored"),
        (("app",), {"result": _result("refused")}, (), False, "refused"),
        (("app",), {"result": _result("restored")}, (), False, "restored"),
        (("platform", "app"), {"result": _result("released")}, (), False, "released"),
        (("platform", "app"), {"result": _result("released")}, (), True, "refused"),
        (("platform", "app"), {"result": _result("released")}, (NEW,), False, "restored"),
        (("platform", "app"), {"result": _result("released")}, (NEW, PREV), False, "failed"),
        (("platform", "app"), {"result": _result("failed")}, (), False, "failed"),
        (("platform", "app"), {"result": RuntimeError(ERROR)}, (), False, "failed"),
    ],
    ids=[
        "platform-only", "platform-only-restored-by-its-runner", "app-only-refused", "app-only-restored",
        "mixed-released", "platform-part-refused", "platform-part-restored", "platform-part-failed",
        "app-part-failed", "app-part-raises",
    ],
)
def test_no_take_back_in_a_run_without_a_released_platform_part_and_a_refused_or_restored_owner_app(
    root, monkeypatch, kinds, app, unhealthy, paused, outcome
):
    """Points 15 and 29 f: a platform-only or an owner-app-only batch, a mixed batch released, one
    whose platform part was refused, restored or failed, and one whose owner app part failed:
    each keeps today's outcome, and nothing is taken back."""
    if paused:
        estop.engage(OWNER)
    taken = _asked(monkeypatch, "take_back")
    batch_id, code, host, _app = _run_parts(monkeypatch, root, *kinds, host=Host(unhealthy=set(unhealthy)), **app)

    assert taken == []
    assert (code, _batch(batch_id)["outcome"]) == (EXIT[outcome], outcome)
    assert "app move back" not in host.journal or host.journal[-2:] == ["app move back", f"outcome {outcome}"]


@pytest.mark.parametrize("kinds", [("platform",), ("platform", "app")], ids=["platform-only", "mixed"])
def test_an_earlier_record_without_owner_app_pins_never_takes_the_platform_back(
    root, monkeypatch, sent, delivered, kinds
):
    """Point 29 f: a batch the release command of before card 9 began, with PREV and NEW stored
    and no owner app pair. A platform-only one recovers as today; a mixed one refuses before any
    host step, as card 9 refuses it. Neither takes anything back."""
    batch_id = _accepted_parts(*kinds)
    with contextlib.closing(ledger.connect()) as conn, conn:
        conn.execute(
            "UPDATE release_batches SET state = 'releasing', prev = ?, new = ? WHERE id = ?", (PREV, NEW, batch_id)
        )
    _snapshots(root, f"config/{NEW}")
    host = RecoverHost()
    app = App(root.parent, host.calls.append, running=APP_PREV).install(monkeypatch)
    taken = _asked(monkeypatch, "take_back")

    code = _command(monkeypatch, host, "recover", str(batch_id))

    assert taken == [] and host.calls == [] and app.calls == {}
    if kinds == ("platform",):
        assert (code, _batch(batch_id)["outcome"], delivered) == (0, "released", [batch_id])
    else:
        assert (code, _batch(batch_id)["state"], sent) == (1, "releasing", [])


def test_nothing_is_imported_after_the_first_unit_stop_of_a_run_that_takes_the_platform_back(root, monkeypatch):
    """K6 (point 28): no module is imported after the run's first unit stop, the take-back's
    included."""
    _batch_id, code, host, _app = _run_parts(monkeypatch, root, "platform", "app", result=_result("restored"))

    assert code == release_unit.RESTORED_EXIT_STATUS and host.journal.count("stop") == 3
    assert host.modules_at_stop is not None and set(sys.modules) - host.modules_at_stop == set()


def test_nothing_is_imported_after_the_first_unit_stop_of_a_recovery_s_take_back(root, monkeypatch):
    """K6 (point 28): in a recovery whose platform read back at NEW, the take-back's unit stop is
    the first; no module is imported after it, or after the owner app's first container move."""
    host = RecoverHost()
    _batch_id, code, app = _app_recovery(monkeypatch, root, host, "platform", "app", running=APP_OTHER)

    assert code == release_unit.RESTORED_EXIT_STATUS and host.calls[-len(RESTORE):] == RESTORE
    assert host.modules_at_stop is not None and set(sys.modules) - host.modules_at_stop == set()
    assert app.modules_at_move is not None and set(sys.modules) - app.modules_at_move == set()
