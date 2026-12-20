"""Card 9 of the owner app release plan: a batch's owner app part in ``hermes release run`` and
``hermes release recover`` (owner facts m3-card-9, point 52).

Each test parses the registered command and runs it under a temporary root home, on the release
record of that home. The platform host is test_release_run's FakeHost in a run and in prepare, and
test_release_recover's in a recovery. The owner app functions of cards 2 to 8, the live owner app
reader and the owner app container are the stubs of App, which note each call in the platform
host's journal, so one list shows the order of every step. Where a test needs the merged runner
itself, App hands its container to it. No test runs a command on a server or makes a docker, git
or GitHub call."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from agent import estop
from hermes_cli import (
    release_job_script, release_owner_app_build, release_owner_app_cleanup, release_owner_app_guards,
    release_owner_app_host, release_owner_app_page_check, release_owner_app_reader,
    release_owner_app_rehearsal, release_owner_app_runner, release_owner_app_source, release_runner, release_unit,
)
from hermes_cli import release_ledger as ledger
from hermes_cli.kanban_delivery_github import GitHubTransportError
from hermes_cli.release_guards import GUARDS, MIN_FREE_DISK_BYTES, GuardResult, Pins, RecordedMerge
from hermes_cli.release_owner_app_build import BUILD_RESERVE_BYTES, REVISION_LABEL, BuildRefused, BuildResult
from hermes_cli.release_owner_app_cleanup import CleanupRefused, CleanupResult
from hermes_cli.release_owner_app_page_check import PageCheckRefused
from hermes_cli.release_runner import Readback, ReleaseResult
from tests.hermes_cli.test_release_recover import RESTORE, _command, _midway, _snapshots
from tests.hermes_cli.test_release_recover import FakeHost as RecoverHost
from tests.hermes_cli.test_release_run import (
    BEFORE_PAUSE, FEATURE, FORWARD_ONLY, NEW, OWNER, PREV, SETTINGS, TIER_2, TOKEN, TREE, FakeHost,
    _batches, _platform_environment, _run, _sentinel, _stop_signal,
)

_REPO = Path(__file__).resolve().parents[2]


def _commit(label: str) -> str:
    return hashlib.sha1(label.encode()).hexdigest()


APP_PREV, APP_NEW, APP_FEATURE, APP_TREE, APP_EARLIER, APP_OTHER = (
    _commit(f"owner app {label}") for label in ("prev", "new", "feature", "tree", "earlier", "other")
)
# release.workspace_container of every root home here: the card adds no setting of its own.
CONTAINER = "raphael-workspace-under-test"
PLATFORM_PR = "https://github.com/mtbitcr/hermes-agent/pull/{}"
APP_PR = "https://github.com/mtbitcr/raphael-workspace/pull/{}"
_NUMBERS = itertools.count(1)  # every change of every batch here has its own number and commit
# A line of the build log and the text of an error that can name a key file: no printed line and
# no owner line may hold either.
LOG_LINE = "Step 1/9 : COPY id_owner_app_key /app"
SECRET = "/root/.ssh/id_owner_app_key"
FREE_BEFORE, FREE_AFTER, FREE_LEFT = 7 * 1024**3, 5 * 1024**3, 6 * 1024**3

# The printed lines of the owner app part.
APP_VERSIONS = "Batch {}: APP_PREV {}, APP_NEW {}"
BUILT = "Owner app image {} built: Docker's free space was {} before the build and is {} after it."
FETCH_REFUSED = "Refused: the owner app source could not be fetched ({})."
BUILD_REFUSED = "Refused: the owner app image could not be built ({})."
MOVE_REFUSED = "Refused: the hourly page check could not be moved ({})."
STEP_FAILED = "Refused: a step of the owner app part failed before its cutover ({})."
STOPPED = "Refused: stopped before cutover."
APP_GUARDS_FAILED = "Refused: owner app release guard{} {} failed."
MIDWAY = "The release failed after the cutover (stopped midway)."
FAILED_AFTER = "The release failed after the cutover ({})."
GOING_BACK = "    Going back, a step failed too: {}"
NOT_MOVED_BACK = "The hourly page check was not moved back ({})."
CLEANED_LINE = "Old owner app images: {} removed, {} failed; the prune {}; Docker's free space is {} after it."
NOT_CLEANED = "Old owner app images were not removed ({})."
NO_LABEL = "Refused: the owner app container shows no revision label, so APP_PREV is unknown."
LABEL_UNREADABLE = (
    "Refused: the owner app container's revision label could not be read, so APP_PREV is unknown ({})."
)
NOT_READ_BACK = "The owner app version did not read back ({})."
NOTHING_WRITTEN = "Nothing in the release state was written."
APP_GUARD = "Owner app {} {}: {}"
AFTER_FETCH = (
    "Owner app {} is asked by the run after its fetch, which brings APP_NEW into the owner app copy: {}"
)
ALL_ASKED = (
    "All {} release guards asked passed; the run asks owner app G3, G4 and G5 after its fetch."
    " Nothing in the release state was written."
)
# The owner lines: the lines of today (_OUTCOMES), the pause clause only with a platform part.
RELEASED = "Release {} was released."
RESTORED = "Release {} was rolled back; its changes went back to the waiting decision."
REFUSED = "Release {} was refused before anything changed; its changes went back to the waiting decision."
FAILED = "Release {} failed midway and is kept for recovery."
STAYS_PAUSED = " The platform stays paused."
OWNER_LINES = {"released": RELEASED, "restored": RESTORED, "refused": REFUSED, "failed": FAILED}
EXIT = {"released": 0, "restored": release_unit.RESTORED_EXIT_STATUS, "refused": 1, "failed": 1}
# The owner app part's own steps after the label read and the begin, for a released part.
APP_STEPS = ["app fetch", "app build", "app move", "app runner", "app cleanup"]
APP_MOVES = ["app forward", "app back", "app forward", "app forward-repeat", "app remove backup"]
CONTAINER_MOVES = {"forward", "back", "forward-repeat", "remove backup", "restore"}
# The platform part of a released batch after its pause, as test_release_run's FakeHost notes it:
# the drain, the runner, and the runner's fresh guards.
PLATFORM_STEPS = ["G10", "runner", "preflight", "G10", "G12"]
CLEANED = CleanupResult(("raphael-workspace:" + APP_EARLIER,), (), True, FREE_LEFT)
REAL_RUN = release_owner_app_runner.run_owner_app
REAL_RECOVER = release_owner_app_runner.recover_owner_app
REAL_CLEANUP = release_owner_app_cleanup.remove_old_images


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The root Hermes home at ``<tmp>/.hermes``, with test_release_run's release settings and
    the owner app container's name."""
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
    """No readback of the merged runners waits here."""
    asked: list[float] = []
    monkeypatch.setattr(release_runner, "_wait", asked.append)
    return asked


@pytest.fixture(autouse=True)
def _default_sigint():
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous or signal.SIG_DFL)


@dataclass
class PlatformHost(FakeHost):
    """test_release_run's FakeHost, which also keeps the commit of each fetch, the modules at its
    first unit stop and, for each R6 read of the actions, the pause sentinel in place then."""

    fetched: list = field(default_factory=list)
    modules_at_stop: set | None = None
    r6: list = field(default_factory=list)

    def fetch(self, commit):
        self.fetched.append(commit)
        super().fetch(commit)

    def stop_units(self, units):
        if self.modules_at_stop is None:
            self.modules_at_stop = set(sys.modules)
        super().stop_units(units)

    def workspace_reads_ok(self):
        self.r6.append(_sentinel())
        return True


class Container:
    """The owner app container as OwnerAppHost moves and reads it, with no R6 of its own."""

    def __init__(self, app: App) -> None:
        self._app = app

    def forward(self, image):
        self._app.moved_to("forward", image)

    def back(self):
        self._app.moved_to("back", None)

    def forward_repeat(self, image):
        self._app.moved_to("forward-repeat", image)

    def remove_backup(self):
        self._app.moved_to("remove backup", None)

    def restore(self, old_image):
        self._app.moved_to("restore", old_image)

    def revision_is(self, commit):
        return self._app.running == commit

    def running_unrestarted(self):
        return True

    def health_ok(self):
        return self._app.healthy


@dataclass(eq=False)
class App:
    """The owner app side of the release host, stubbed, each call noted with ``note``.

    The live owner app reader answers the running revision label ``label`` (an exception is
    raised); the container runs ``running``. fetch_source makes a fresh build folder with the
    archive in it, unless ``fetched`` is raised; build_image writes the log, then raises ``built``
    or gives the image; move gives ``moved``, move_back raises ``moved_back`` and
    remove_old_images gives ``cleaned`` (None: the merged function). Each exception is raised.
    ``result`` and ``recovered`` are the runner's (None: the merged runner drives the container,
    its own guards all passing). prepare asks the merged owner app guards of GuardReader."""

    tmp: Path
    note: Callable[[str], None]
    label: object = APP_PREV
    running: str = APP_PREV
    healthy: bool = True
    fetched: BaseException | None = None
    built: BaseException | None = None
    free_after: int | None = FREE_AFTER
    moved: BaseException | str = "moved"
    moved_back: BaseException | None = None
    cleaned: BaseException | CleanupResult | None = CLEANED
    result: BaseException | ReleaseResult | None = None
    recovered: BaseException | ReleaseResult | None = None
    readers: list = field(default_factory=list)
    containers: list = field(default_factory=list)
    calls: dict = field(default_factory=dict)
    folders: list = field(default_factory=list)
    pauses: list = field(default_factory=list)
    folders_at_first_move: list | None = None
    modules_at_move: set | None = None
    backup: str = ""
    # Card 11: the journeys rehearsal; None passes it unnoted (test_release_owner_app_rehearsal.py).
    rehearsal: Callable[..., str | None] | None = None
    rehearsed: list = field(default_factory=list)
    # Card 12: the page check after a released part, noted here only (test_release_owner_app_after.py).
    page_checks: list = field(default_factory=list)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> App:
        from hermes_cli import release_cmd

        # raising=False: on a release command without the owner app part (main before card 9) the
        # tests fail on what the run does, not here.
        monkeypatch.setattr(release_cmd, "LiveOwnerAppReader", self.reader, raising=False)
        monkeypatch.setattr(release_cmd, "OwnerAppHost", self.container, raising=False)
        for module, name in (
            (release_owner_app_source, "fetch_source"), (release_owner_app_build, "build_image"),
            (release_owner_app_page_check, "move"), (release_owner_app_page_check, "move_back"),
            (release_owner_app_runner, "run_owner_app"), (release_owner_app_runner, "recover_owner_app"),
            (release_owner_app_cleanup, "remove_old_images"),
        ):
            monkeypatch.setattr(module, name, getattr(self, name))
        # The merged runner asks the owner app guards through its own name: here they all pass.
        monkeypatch.setattr(release_owner_app_runner, "prepare", self.passing)
        monkeypatch.setattr(release_owner_app_rehearsal, "rehearse", self.rehearsal or self.rehearse)
        monkeypatch.setattr(release_cmd, "_check_pages", self.check_pages)
        return self

    def rehearse(self, image, pins, settings, journey_settings):
        """Card 11's rehearsal passes, out of the journal, so each order and outcome here stays."""
        self.rehearsed.append((image, pins))

    def check_pages(self, batch_id):
        """Card 12's page check after a released part, out of the journal and with no owner line, so
        each order, outcome and line here stays (test_release_owner_app_after.py runs the real one)."""
        self.page_checks.append(batch_id)

    def _called(self, name: str, *args, **kwargs) -> None:
        self.calls.setdefault(name, []).append((args, kwargs))
        self.pauses.append(_sentinel())
        self.note(f"app {name}")

    def reader(self, **kwargs):
        self.readers.append(kwargs)
        return self

    def container(self, **kwargs):
        self.containers.append(kwargs)
        return Container(self)

    def running_revision_label(self):
        self._called("label")
        if isinstance(self.label, BaseException):
            raise self.label
        return self.label

    def moved_to(self, move: str, image: str | None) -> None:
        if self.folders_at_first_move is None:
            self.folders_at_first_move = [folder.exists() for folder in self.folders]
            self.modules_at_move = set(sys.modules)
        self._called(move, image)
        if move == "forward":
            self.backup = self.running
        if move == "back":
            self.running = self.backup
        elif image is not None:
            self.running = image.partition(":")[2]

    def fetch_source(self, commit):
        self._called("fetch", commit)
        if self.fetched is not None:
            raise self.fetched
        folder = Path(tempfile.mkdtemp(prefix="hermes-release-build-"))  # mode 0700, as card 2's
        self.folders.append(folder)
        archive = folder / f"{commit}.tar"
        archive.write_bytes(b"the archive")
        return archive

    def build_image(self, archive, commit, reader, pins, merges, *, log):
        self._called("build", archive, commit, reader, pins, merges, log=log)
        Path(log).write_text(LOG_LINE + "\n")
        if self.built is not None:
            raise self.built
        return BuildResult(f"raphael-workspace:{commit}", FREE_BEFORE, self.free_after)

    def move(self, commit, archive, *, scripts=None, copies=None):
        self._called("move", commit, archive, scripts=scripts, copies=copies)
        if isinstance(self.moved, BaseException):
            raise self.moved
        return self.moved

    def move_back(self, commit, *, scripts=None):
        self._called("move back", commit, scripts=scripts)
        if self.moved_back is not None:
            raise self.moved_back

    def run_owner_app(self, part, reader, pins, merges):
        self._called("runner", part, reader, pins, merges)
        if self.result is None:
            return REAL_RUN(part, reader, pins, merges)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    def recover_owner_app(self, part, pins):
        self._called("recover", part, pins)
        if self.recovered is None:
            return REAL_RECOVER(part, pins)
        if isinstance(self.recovered, BaseException):
            raise self.recovered
        return self.recovered

    def remove_old_images(self, app_prev, app_new, reader):
        self._called("cleanup", app_prev, app_new, reader)
        if self.cleaned is None:
            return REAL_CLEANUP(app_prev, app_new, reader)
        if isinstance(self.cleaned, BaseException):
            raise self.cleaned
        return self.cleaned

    @staticmethod
    def passing(reader, pins, merges, *, build_reserve_bytes):
        return tuple(GuardResult(guard, rule, True) for guard, rule, _check in release_owner_app_guards.GUARDS)


def _accepted_parts(*kinds: str, app_new: str = APP_NEW, tiers: tuple = ()) -> int:
    """Record one change of each kind, "platform" or "app", in this merge order, the last platform
    change NEW and the last owner app change ``app_new``, each of tier 1 or of its tier in
    ``tiers``, and accept the batch they joined."""
    last = {kind: max(index for index, other in enumerate(kinds) if other == kind) for kind in kinds}
    tiers = tiers or (1,) * len(kinds)
    with contextlib.closing(ledger.connect()) as conn:
        for index, kind in enumerate(kinds):
            number = next(_NUMBERS)
            if kind == "platform":
                commit = NEW if index == last[kind] else _commit(f"platform change {number}")
                pr_url, base, head, tree = PLATFORM_PR.format(number), PREV, FEATURE, TREE
            else:
                commit = app_new if index == last[kind] else _commit(f"owner app change {number}")
                pr_url, base, head, tree = APP_PR.format(number), APP_PREV, APP_FEATURE, APP_TREE
            batch = ledger.record_merge(
                conn, merge_commit=commit, pr_url=pr_url, reviewed_base=base, reviewed_head=head,
                reviewed_tree=tree, tier=tiers[index], card_id=f"t_{commit[:8]}", on_main=True,
            )["batch"]
        return ledger.decide_release(
            conn, batch["batch_id"], decision="accepted", shown_digest=batch["digest"],
            expected_version=batch["version"], decision_ref="decisions-page:release",
        )["batch_id"]


def _batch(batch_id: int) -> dict:
    return next(batch for batch in _batches() if batch["batch_id"] == batch_id)


def _merges_of(batch_id: int, kind: str) -> list[RecordedMerge]:
    """The recorded merges of the batch's part of ``kind``, in merge order."""
    return [
        RecordedMerge(m["merge_commit"], m["reviewed_base"], m["reviewed_head"], m["reviewed_tree"])
        for m in _batch(batch_id)["members"]
        if m["pr_url"].startswith(APP_PR.format("")) == (kind == "app")
    ]


def _releasing(*kinds: str) -> int:
    """The record a hard kill leaves: the batch begun with both pairs stored, and the release's own
    pause when the batch has a platform part (an owner-app-only run never pauses)."""
    from hermes_cli import release_cmd

    batch_id = _accepted_parts(*kinds)
    with contextlib.closing(ledger.connect()) as conn:
        ledger.begin_release(
            conn, batch_id, prev=PREV, new=NEW if "platform" in kinds else PREV,
            app_prev=APP_PREV, app_new=APP_NEW,
        )
    if "platform" in kinds:
        assert release_cmd._pause(f"release {batch_id}", TOKEN)
    return batch_id


def _released_app_part() -> int:
    """An earlier owner-app-only batch, released from APP_EARLIER to APP_PREV: last_released_app is
    APP_PREV, and last_released is PREV."""
    batch_id = _accepted_parts("app", app_new=APP_PREV)
    with contextlib.closing(ledger.connect()) as conn:
        ledger.begin_release(conn, batch_id, prev=PREV, new=PREV, app_prev=APP_EARLIER, app_new=APP_PREV)
        ledger.finish_release(conn, batch_id, outcome="released")
    return batch_id


def _versions(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """The versions each begin_release call is given, by keyword."""
    given, real = [], ledger.begin_release

    def begin(conn, batch_id, **versions):
        given.append(versions)
        return real(conn, batch_id, **versions)

    monkeypatch.setattr(ledger, "begin_release", begin)
    return given


def _reason(pause: bytes | None) -> str | None:
    """The reason of a pause sentinel's bytes."""
    return None if pause is None else json.loads(pause).get("reason")


def _readbacks(*expected: str) -> tuple[Readback, ...]:
    checks = {"R1-app": True, "R3-app": True, "R4-app": True, "R6": True}
    return tuple(Readback(version, dict(checks)) for version in expected)


def _result(outcome: str) -> ReleaseResult:
    """A result of the owner app runner with this outcome, as the merged runner gives it."""
    passing = App.passing(None, None, None, build_reserve_bytes=0)
    if outcome == "refused":
        failing = tuple(GuardResult(g.guard, g.rule, g.guard not in ("G1", "G3")) for g in passing)
        return ReleaseResult("refused", ("guards",), failing)
    if outcome == "released":
        steps = ("guards", "forward", "readback", "back", "readback", "forward", "readback",
                 "forward-repeat", "readback", "remove backup")
        return ReleaseResult("released", steps, passing, _readbacks(APP_NEW, APP_PREV, APP_NEW, APP_NEW))
    failed = Readback(APP_NEW, {"R1-app": True, "R3-app": True, "R4-app": False, "R6": True})
    back = Readback(APP_PREV, {"R1-app": True, "R3-app": True, "R4-app": outcome == "restored", "R6": True})
    return ReleaseResult(
        outcome, ("guards", "forward", "readback", "restore", "readback"), passing, (failed, back),
        error="ReadbackFailed: the owner app did not read back", restore_errors=("PutBack: not back",),
    )


def _readback_lines(result: ReleaseResult) -> list[str]:
    """The lines _print_readbacks prints for the result's readbacks, none of which raised."""
    lines = []
    for number, readback in enumerate(result.readbacks, 1):
        checks = ", ".join(f"{name} {'held' if held else 'failed'}" for name, held in readback.checks.items())
        lines.append(
            f"Readback {number} of {len(result.readbacks)}, expecting {readback.expected}:"
            f" {'held' if readback.ok else 'failed'} ({checks})."
        )
    return lines


def _bytes(value: int | None) -> str:
    return "unknown" if value is None else f"{value} bytes"


def _built_line(free_after: int | None = FREE_AFTER) -> str:
    return BUILT.format(f"raphael-workspace:{APP_NEW}", _bytes(FREE_BEFORE), _bytes(free_after))


def _cleaned_line(result: CleanupResult = CLEANED) -> str:
    return CLEANED_LINE.format(
        len(result.removed), len(result.failed), "went through" if result.pruned else "failed",
        _bytes(result.free_after),
    )


def _app_run(monkeypatch, root, *kinds, host=None, **app) -> tuple[int, int, PlatformHost, App]:
    """Accept a batch of ``kinds`` and run ``hermes release run`` on it, the owner app stubbed."""
    batch_id = _accepted_parts(*kinds)
    host = host or PlatformHost()
    stub = App(root.parent, host.note, **app).install(monkeypatch)
    return batch_id, _run(monkeypatch, host), host, stub


def _app_recovery(monkeypatch, root, host, *kinds, command="recover", **app) -> tuple[int, int, App]:
    """A record left releasing with both pairs stored (and NEW's configuration snapshot published,
    as the release did before its cutover), then ``hermes release COMMAND BATCH`` on ``host``."""
    batch_id = _releasing(*kinds)
    _snapshots(root, f"config/{NEW}")
    stub = App(root.parent, host.calls.append, **app).install(monkeypatch)
    return batch_id, _command(monkeypatch, host, command, str(batch_id)), stub


# --- 52 a: the five tests of the plan ---------------------------------------------------------


def test_an_owner_app_only_batch_never_pauses_the_platform_and_never_stops_a_platform_unit(
    root, monkeypatch, capsys, sent, delivered, journeys
):
    versions = _versions(monkeypatch)
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", result=None)

    assert code == 0
    # No G12, fetch of NEW, configuration snapshot, preflight, pause, drain or platform runner.
    assert host.journal == ["app label", "begin", *APP_STEPS[:4], *APP_MOVES, "app cleanup", "outcome released"]
    assert host.stops == 0 and host.fetched == [] and host.modules_at_stop is None
    assert app.pauses == [None] * len(app.pauses) and _sentinel() is None
    assert versions == [{"prev": PREV, "new": PREV, "app_prev": APP_PREV, "app_new": APP_NEW}]
    batch = _batch(batch_id)
    assert (batch["state"], batch["prev"], batch["new"]) == ("released", PREV, PREV)
    assert (batch["app_prev"], batch["app_new"]) == (APP_PREV, APP_NEW)
    assert sent == [RELEASED.format(batch_id)]
    assert delivered == [] and journeys == [1]
    assert capsys.readouterr().out.endswith(f"Batch {batch_id} was released.\n")


def test_a_platform_only_batch_takes_exactly_the_steps_of_today(
    root, monkeypatch, capsys, sent, delivered, journeys
):
    versions = _versions(monkeypatch)
    host = PlatformHost()
    # Both platform changes are on the first-parent chain from PREV to NEW, newest first, as the
    # merge-chain check must see them (member-order facts, point 9).
    host.first_parent_chain = lambda prev, new: [
        member["merge_commit"] for member in reversed(_batches()[0]["members"])
    ]
    batch_id, code, host, app = _app_run(monkeypatch, root, "platform", "platform", host=host)

    assert code == 0
    assert host.journal == BEFORE_PAUSE + [
        f"pause 'release {batch_id}' at {root / 'ESTOP'}", *PLATFORM_STEPS, "outcome released", "resume",
    ]
    assert host.fetched == [NEW]
    # No owner app adapter is made and no owner app function is called.
    assert app.readers == [] and app.containers == [] and app.calls == {}
    assert versions == [{"prev": PREV, "new": NEW}]  # no app_prev, no app_new
    batch = _batch(batch_id)
    assert (batch["state"], batch["prev"], batch["new"]) == ("released", PREV, NEW)
    assert "app_prev" not in batch and "app_new" not in batch
    assert sent == [RELEASED.format(batch_id)]
    assert delivered == [batch_id] and journeys == [1]
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"Batch {batch_id}: PREV {PREV}, NEW {NEW}"
    assert out[1 : 1 + len(GUARDS)] == [f"{guard} passed: {rule}" for guard, rule, _check in GUARDS]
    assert out[-1] == f"Batch {batch_id} was released."
    assert not [line for line in out if "APP_" in line or "owner app" in line.lower()]
    assert _sentinel() is None


def test_a_mixed_batch_runs_the_platform_part_first(root, monkeypatch, capsys, sent, delivered, journeys):
    versions = _versions(monkeypatch)
    batch_id, code, host, app = _app_run(monkeypatch, root, "platform", "app", result=None)

    assert code == 0
    paused = f"pause 'release {batch_id}' at {root / 'ESTOP'}"
    assert host.journal == ["app label", *BEFORE_PAUSE, paused, *PLATFORM_STEPS, *APP_STEPS[:4], *APP_MOVES,
                            "app cleanup", "outcome released", "resume"]
    # The platform part went first, to its released result; the owner app part ran under its pause.
    assert [result.outcome for result in host.results] == ["released"]
    # The platform runner's own two unit stops, its stop step and its forward move, as today.
    assert host.stops == 2 and host.fetched == [NEW]
    assert app.pauses[0] is None  # the label is read before anything is written
    assert {_reason(pause) for pause in app.pauses[1:]} == {f"release {batch_id}"}
    assert versions == [{"prev": PREV, "new": NEW, "app_prev": APP_PREV, "app_new": APP_NEW}]
    assert sent == [RELEASED.format(batch_id)]
    assert delivered == [batch_id] and journeys == [1]
    assert _sentinel() is None


@pytest.mark.parametrize(
    "kinds",
    [("platform", "app"), ("app", "platform"), ("app",), ("platform", "app", "app"), ("app", "platform", "app")],
    ids=["platform-then-app", "app-then-platform", "app-only", "app-last-twice", "app-around-platform"],
)
def test_new_is_never_an_owner_app_commit(root, monkeypatch, kinds):
    versions = _versions(monkeypatch)
    batch_id, code, host, app = _app_run(monkeypatch, root, *kinds, result=_result("released"))

    assert code == 0
    app_commits = {merge.commit for merge in _merges_of(batch_id, "app")}
    [given] = versions
    assert given["new"] == (NEW if "platform" in kinds else PREV)
    assert given["new"] not in app_commits and given["app_new"] == APP_NEW
    assert APP_NEW in app_commits and not app_commits & set(host.fetched)
    batch = _batch(batch_id)
    assert batch["new"] not in app_commits and batch["app_new"] == APP_NEW


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
@pytest.mark.parametrize(
    ("running", "part", "calls"),
    [
        (APP_NEW, "released", ["app recover", "app remove backup"]),
        (APP_PREV, "restored", ["app recover", "app move back"]),
        (APP_OTHER, "restored", ["app recover", "app restore", "app move back"]),
    ],
    ids=["at-app-new", "at-app-prev", "at-neither"],
)
def test_a_hard_kill_in_the_owner_app_part_is_recovered_by_the_next_start(
    root, monkeypatch, capsys, sent, delivered, journeys, kinds, running, part, calls
):
    """The record keeps the batch releasing with both pairs stored, the platform at NEW when the
    batch has a platform part, and the stub part at APP_NEW, at APP_PREV or at neither."""
    host = RecoverHost()  # the platform at NEW, released before the kill
    batch_id, code, app = _app_recovery(monkeypatch, root, host, *kinds, command="run", running=running)

    mixed = "platform" in kinds
    outcome = part  # a mixed batch's platform goes back to PREV after a restored owner app (card 10)
    assert code == EXIT[outcome]
    # The platform at NEW reads back with no step, and is then taken back after a restored owner app.
    assert host.calls == calls + (RESTORE if mixed and part == "restored" else [])
    assert [pins for (_part, pins), _kw in app.calls["recover"]] == [Pins(new=APP_NEW, prev=APP_PREV)]
    assert "cleanup" not in app.calls  # a recovery removes no old image (limit 47 d)
    batch = _batch(batch_id)
    assert (batch["outcome"], batch["recovery_attempts"]) == (outcome, 1)
    assert sent == [OWNER_LINES[outcome].format(batch_id) + (STAYS_PAUSED if mixed and outcome == "failed" else "")]
    assert delivered == ([batch_id] if mixed and outcome == "released" else [])
    assert journeys == []  # a recovery starts no journeys, as today
    out = capsys.readouterr().out
    assert out.startswith(
        f"Batch {batch_id} stopped midway: recovery attempt 1 of 3, PREV {PREV},"
        f" NEW {NEW if mixed else PREV}\n"
    )
    assert APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW) in out.splitlines()


# --- 52 b and 52 i: the order of point 32, and no container move after a refusal ----------------


def test_a_released_part_takes_the_steps_of_point_32_in_order(root, monkeypatch, capsys):
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", result=None)

    assert code == 0
    assert host.journal[2:-1] == [*APP_STEPS[:4], *APP_MOVES, "app cleanup"]
    [folder] = app.folders
    archive = folder / f"{APP_NEW}.tar"
    app_pins, app_merges = Pins(new=APP_NEW, prev=APP_PREV), _merges_of(batch_id, "app")
    assert app.calls["fetch"] == [((APP_NEW,), {})]
    assert app.calls["build"] == [((archive, APP_NEW, app, app_pins, app_merges), {"log": folder / "build.log"})]
    assert app.calls["move"] == [((APP_NEW, archive), {"scripts": None, "copies": None})]
    [((_part, reader, pins, merges), _kw)] = app.calls["runner"]
    assert (reader, pins, merges) == (app, app_pins, app_merges)
    assert app.calls["cleanup"] == [((APP_PREV, APP_NEW, app), {})]
    # The build folder, with the archive and the log, is gone before the first container move.
    assert app.folders_at_first_move == [False] and not folder.exists()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW)
    assert out[1] == _built_line()
    assert out[2:6] == _readback_lines(_result("released"))
    assert out[6] == _cleaned_line()
    assert out[7] == f"Batch {batch_id} was released."
    assert all(LOG_LINE not in line for line in out)


REFUSALS = {
    "fetch-refused": ({"fetched": GitHubTransportError("archive_failed")}, FETCH_REFUSED.format("archive_failed"), 1),
    "build-refused": (
        {"built": BuildRefused("build_failed", "exit 1, log lines 1")},
        BUILD_REFUSED.format("build_failed: exit 1, log lines 1"), 2,
    ),
    "build-no-room": ({"built": BuildRefused("no_room")}, BUILD_REFUSED.format("no_room"), 2),
    "move-refused": ({"moved": PageCheckRefused("copy_unclear")}, MOVE_REFUSED.format("copy_unclear"), 3),
    "fetch-raises": ({"fetched": OSError(SECRET)}, STEP_FAILED.format("OSError"), 1),
    "build-raises": ({"built": ValueError(SECRET)}, STEP_FAILED.format("ValueError"), 2),
    "move-raises": ({"moved": PermissionError(13, "denied", SECRET)}, STEP_FAILED.format("PermissionError"), 3),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_refusal_before_the_cutover_ends_the_part_refused_with_no_container_move(
    root, monkeypatch, capsys, sent, journeys, case
):
    """Point 44 d to g: each refusal of steps b to d ends an owner-app-only batch refused, before
    any container move and with no move back, and the build folder is gone."""
    stubbed, line, steps = REFUSALS[case]
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", **stubbed)

    assert code == 1
    assert host.journal == ["app label", "begin", *APP_STEPS[:steps], "outcome refused"]
    assert not CONTAINER_MOVES & set(app.calls)
    assert not {"runner", "move back", "cleanup"} & set(app.calls)
    assert all(not folder.exists() for folder in app.folders)
    assert _batch(batch_id)["outcome"] == "refused"
    assert sent == [REFUSED.format(batch_id)] and journeys == []
    out = capsys.readouterr().out
    assert line in out.splitlines()
    assert SECRET not in out and LOG_LINE not in out and all(SECRET not in s for s in sent)


def test_a_stop_before_the_runner_refuses_the_part_and_moves_the_page_check_back(
    root, monkeypatch, capsys, sent
):
    """Point 44 h: a stop signal in step d is read at step f, after the build folder is gone."""
    host = PlatformHost(at={("app move", 1): _stop_signal})
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", host=host)

    assert code == 1
    assert host.journal == ["app label", "begin", *APP_STEPS[:3], "app move back", "outcome refused"]
    assert app.calls["move back"] == [((APP_NEW,), {"scripts": None})]
    assert not CONTAINER_MOVES & set(app.calls) and not app.folders[0].exists()
    assert sent == [REFUSED.format(batch_id)]
    assert STOPPED in capsys.readouterr().out.splitlines()


# --- 52 c: the closed list of point 44 ----------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "line"),
    [
        (None, NO_LABEL), ("", NO_LABEL),
        (RuntimeError(SECRET), LABEL_UNREADABLE.format("RuntimeError")),
        (TimeoutError(SECRET), LABEL_UNREADABLE.format("TimeoutError")),
    ],
    ids=["no-label", "empty-label", "read-raises", "read-times-out"],
)
@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_no_running_label_refuses_before_any_write(root, monkeypatch, capsys, sent, kinds, label, line):
    """Point 44 a: with no released owner app part, APP_PREV is the running label."""
    batch_id, code, host, app = _app_run(monkeypatch, root, *kinds, label=label)

    assert code == 1
    assert host.journal == ["app label"]  # no G12, no begin
    assert set(app.calls) == {"label"} and sent == []
    assert _batch(batch_id)["state"] == "accepted"
    out = capsys.readouterr().out
    assert out.splitlines() == [line, NOTHING_WRITTEN] and SECRET not in out


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_an_app_prev_record_read_that_raises_refuses_before_any_write(root, monkeypatch, capsys, sent, kinds):
    """Point 29 c: a last_released_app that cannot be read refuses as an unreadable record does;
    the running label is not read in its place."""
    def unreadable(conn):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ledger, "last_released_app", unreadable)
    batch_id, code, host, app = _app_run(monkeypatch, root, *kinds)

    assert code == 1
    assert host.journal == [] and not app.calls and sent == []
    assert _batch(batch_id)["state"] == "accepted"
    assert capsys.readouterr().out.splitlines() == [
        f"Refused: the release record {ledger.ledger_path()} could not be read"
        " (OperationalError: database is locked).",
        NOTHING_WRITTEN,
    ]


@pytest.mark.parametrize("label", ["ä" * 40, APP_PREV[:39] + "\0", APP_PREV.upper()], ids=["multibyte", "nul", "upper"])
def test_a_label_that_is_no_commit_is_refused_by_begin_release_before_any_write(
    root, monkeypatch, capsys, sent, label
):
    """Point 44 b: card 1's begin_release refuses an APP_PREV that is no commit, and writes nothing."""
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", label=label)

    assert code == 1
    assert host.journal == ["app label", "begin"] and set(app.calls) == {"label"} and sent == []
    assert _batch(batch_id)["state"] == "accepted"
    assert capsys.readouterr().out.splitlines() == [
        f"Refused: batch {batch_id} could not begin its release"
        " (app_prev must be a 40-character lowercase hex commit id).",
        NOTHING_WRITTEN,
    ]


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_a_begin_release_that_refuses_after_the_record_is_open_writes_nothing(
    root, monkeypatch, capsys, sent, kinds
):
    """Point 44 b, as today: the refusal of begin_release is printed, and nothing else runs."""
    def refuse(conn, batch_id, **versions):
        raise ValueError("release batch 99 has not finished its release")

    monkeypatch.setattr(ledger, "begin_release", refuse)
    batch_id, code, host, app = _app_run(monkeypatch, root, *kinds)

    assert code == 1
    assert host.journal[-1] == "begin" and "fetch" not in host.journal
    assert set(app.calls) == {"label"} and sent == []
    assert _batch(batch_id)["state"] == "accepted"
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"Refused: batch {batch_id} could not begin its release (release batch 99 has not finished its release).",
        NOTHING_WRITTEN,
    ]


def test_an_owner_app_only_batch_under_a_pause_is_refused(root, monkeypatch, capsys, sent, journeys):
    """Point 44 c (decision Q5 b): the owner's pause stays, and the part does not start."""
    estop.engage(OWNER)
    before = _sentinel()
    batch_id, code, host, app = _app_run(monkeypatch, root, "app")

    assert code == 1
    assert host.journal == ["app label", "begin", "outcome refused"]
    assert set(app.calls) == {"label"}
    assert _batch(batch_id)["outcome"] == "refused" and _sentinel() == before
    assert sent == [REFUSED.format(batch_id)] and journeys == []
    out = capsys.readouterr().out.splitlines()
    assert "Refused: the platform is already paused." in out
    assert out[-1] == f"The platform stays paused ({OWNER})."


def test_a_refused_owner_app_runner_names_the_owner_app_guards(root, monkeypatch, capsys, sent):
    """Point 44 i: the refusal moved nothing, so the page check moves back once."""
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", result=_result("refused"))

    assert code == 1
    assert host.journal == ["app label", "begin", *APP_STEPS[:4], "app move back", "outcome refused"]
    assert sent == [REFUSED.format(batch_id)]
    assert APP_GUARDS_FAILED.format("s", "G1, G3") in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    ("result", "outcome", "after"),
    [
        (_result("restored"), "restored", ["app move back"]),
        (_result("failed"), "failed", []),
        (RuntimeError(SECRET), "failed", []),
    ],
    ids=["restored", "failed", "raises"],
)
def test_a_runner_that_restores_fails_or_raises(root, monkeypatch, capsys, sent, journeys, result, outcome, after):
    """Point 44 j: the move back only after restored; nothing after failed, the recovery decides."""
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", result=result)

    assert code == EXIT[outcome]
    assert host.journal == ["app label", "begin", *APP_STEPS[:4], *after, f"outcome {outcome}"]
    assert _batch(batch_id)["outcome"] == outcome
    assert sent == [OWNER_LINES[outcome].format(batch_id)]  # no pause clause: no platform part
    assert journeys == []
    out = capsys.readouterr().out.splitlines()
    if isinstance(result, ReleaseResult):
        start = out.index(_built_line()) + 1
        assert out[start : start + 4] == [
            *_readback_lines(result), FAILED_AFTER.format(result.error), GOING_BACK.format("PutBack: not back"),
        ]
    else:
        assert MIDWAY in out and SECRET not in "\n".join(out)


@pytest.mark.parametrize(
    ("error", "line"),
    [(PageCheckRefused("no_way_back"), NOT_MOVED_BACK.format("no_way_back")),
     (OSError(SECRET), NOT_MOVED_BACK.format("OSError"))],
    ids=["refuses", "raises"],
)
def test_a_move_back_that_refuses_or_raises_changes_no_outcome(root, monkeypatch, capsys, sent, error, line):
    """Point 44 k."""
    batch_id, code, host, app = _app_run(
        monkeypatch, root, "app", result=_result("restored"), moved_back=error
    )

    assert code == release_unit.RESTORED_EXIT_STATUS
    assert len(app.calls["move back"]) == 1 and _batch(batch_id)["outcome"] == "restored"
    assert sent == [RESTORED.format(batch_id)]
    out = capsys.readouterr().out
    assert line in out.splitlines() and SECRET not in out


@pytest.mark.parametrize(
    ("cleaned", "line"),
    [
        (CleanupRefused("no_prev_image"), NOT_CLEANED.format("no_prev_image")),
        (CleanupRefused("list_failed"), NOT_CLEANED.format("list_failed")),
        (RuntimeError(SECRET), NOT_CLEANED.format("RuntimeError")),
        (CleanupResult(("raphael-workspace:a",), ("raphael-workspace:b", "raphael-workspace:c"), False, None),
         CLEANED_LINE.format(1, 2, "failed", "unknown")),
        (CleanupResult((), (), True, 0), CLEANED_LINE.format(0, 0, "went through", "0 bytes")),
    ],
    ids=["refused", "list-failed", "raises", "removal-prune-and-read-failed", "nothing-to-remove"],
)
def test_a_cleanup_that_refuses_or_fails_changes_no_outcome(
    root, monkeypatch, capsys, sent, journeys, cleaned, line
):
    """Point 44 l: one printed line; the batch stays released and exits 0."""
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", result=_result("released"), cleaned=cleaned)

    assert code == 0 and _batch(batch_id)["outcome"] == "released"
    assert sent == [RELEASED.format(batch_id)] and journeys == [1]
    out = capsys.readouterr().out
    assert line in out.splitlines() and SECRET not in out


def test_app_prev_equal_to_app_new_is_released_and_its_cleanup_refuses(root, monkeypatch, capsys, sent):
    """Point 47 h: the merged cleanup refuses bad_commit before any docker call."""
    batch_id, code, host, app = _app_run(
        monkeypatch, root, "app", label=APP_NEW, result=_result("released"), cleaned=None
    )

    assert code == 0 and _batch(batch_id)["outcome"] == "released"
    assert app.calls["cleanup"] == [((APP_NEW, APP_NEW, app), {})]
    assert NOT_CLEANED.format("bad_commit") in capsys.readouterr().out.splitlines()


def test_a_built_image_whose_free_space_after_is_unknown_says_so(root, monkeypatch, capsys):
    _batch_id, code, _host, _app = _app_run(monkeypatch, root, "app", result=_result("released"), free_after=None)

    assert code == 0
    assert _built_line(None) in capsys.readouterr().out.splitlines()


def test_a_hard_kill_of_a_mixed_run_in_its_platform_part_recovers_both_parts(
    root, monkeypatch, capsys, sent, delivered
):
    """Point 44 n: the platform comes back as today; the owner app part finds APP_PREV and keeps
    it with no host step; the move back finds no way-back copy (limit 47 g)."""
    host = _midway()
    batch_id, code, app = _app_recovery(
        monkeypatch, root, host, "platform", "app", command="run", moved_back=PageCheckRefused("no_way_back")
    )

    assert code == release_unit.RESTORED_EXIT_STATUS
    assert host.calls == RESTORE + ["app recover", "app move back"]
    assert _batch(batch_id)["outcome"] == "restored" and _sentinel() is None
    assert sent == [RESTORED.format(batch_id)] and delivered == []
    assert NOT_MOVED_BACK.format("no_way_back") in capsys.readouterr().out.splitlines()


# --- 52 d: R6 ------------------------------------------------------------------------------------


def test_r6_of_an_owner_app_only_release_holds_with_no_pause_in_place(root, monkeypatch, capsys):
    """The part reads R6 from the actions themselves, never through the run's host, which refuses
    each action until the release's own pause is in place."""
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", result=None)

    assert code == 0 and _batch(batch_id)["outcome"] == "released"
    assert host.r6 == [None] * 4  # each of the four readbacks asked R6 of the actions, unpaused
    out = capsys.readouterr().out.splitlines()
    assert [line for line in out if line.startswith("Readback")] == _readback_lines(_result("released"))


# --- 52 e: the outcome tables of points 36 e and 40 ---------------------------------------------


@pytest.mark.parametrize(
    ("result", "outcome", "after"),
    [
        (_result("released"), "released", ["app cleanup"]),
        (_result("refused"), "restored", ["app move back"]),
        (_result("restored"), "restored", ["app move back"]),
        (_result("failed"), "failed", []),
        (RuntimeError("lost"), "failed", []),
    ],
    ids=["released", "refused", "restored", "failed", "raises"],
)
def test_the_outcome_of_a_mixed_run(root, monkeypatch, sent, delivered, journeys, result, outcome, after):
    """Point 36 e (decision Q3): released only when the owner app part is released. A refused or
    restored owner app part takes the platform back to PREV (card 10)."""
    batch_id, code, host, app = _app_run(monkeypatch, root, "platform", "app", result=result)

    assert code == EXIT[outcome]
    paused = f"pause 'release {batch_id}' at {root / 'ESTOP'}"
    assert host.journal == [
        "app label", *BEFORE_PAUSE, paused, *PLATFORM_STEPS, *APP_STEPS[:4], *after, f"outcome {outcome}",
        *(["resume"] if outcome != "failed" else []),
    ]
    assert (host.stops, host.head) == ((3, PREV) if outcome == "restored" else (2, NEW))  # the take-back's stop
    assert _batch(batch_id)["outcome"] == outcome
    if outcome == "released":
        assert sent == [RELEASED.format(batch_id)] and _sentinel() is None
        assert delivered == [batch_id] and journeys == [1]
    elif outcome == "restored":
        assert sent == [RESTORED.format(batch_id)] and _sentinel() is None
        assert delivered == [] and journeys == []
    else:
        assert sent == [FAILED.format(batch_id) + STAYS_PAUSED]
        assert _reason(_sentinel()) == f"release {batch_id}"  # the platform stays paused
        assert delivered == [] and journeys == []


@pytest.mark.parametrize(
    ("make_host", "outcome"),
    [(lambda: PlatformHost(unhealthy={NEW}), "restored"), (lambda: PlatformHost(unhealthy={NEW, PREV}), "failed"),
     (None, "refused")],
    ids=["platform-restored", "platform-failed", "platform-refused"],
)
def test_a_mixed_run_whose_platform_part_is_not_released_starts_no_owner_app_part(
    root, monkeypatch, sent, delivered, journeys, make_host, outcome
):
    """Point 36 c: the batch outcome is the platform part's."""
    if make_host is None:
        estop.engage(OWNER)
    batch_id, code, host, app = _app_run(
        monkeypatch, root, "platform", "app", host=make_host and make_host(), result=_result("released")
    )

    assert code == EXIT[outcome]
    assert set(app.calls) == {"label"}
    assert _batch(batch_id)["outcome"] == outcome
    assert sent == [OWNER_LINES[outcome].format(batch_id) + (STAYS_PAUSED if outcome == "failed" else "")]
    assert delivered == [] and journeys == []


@pytest.mark.parametrize(
    ("make_host", "platform", "platform_calls"),
    [(RecoverHost, "released", []), (_midway, "restored", RESTORE), (lambda: _midway(NEW, PREV), "failed", RESTORE)],
    ids=["platform-released", "platform-restored", "platform-failed"],
)
@pytest.mark.parametrize(
    ("app_state", "part", "app_calls"),
    [
        ({"running": APP_NEW}, "released", ["app recover", "app remove backup"]),
        ({"running": APP_PREV}, "restored", ["app recover", "app move back"]),
        ({"running": APP_NEW, "healthy": False}, "failed", ["app recover", "app restore"]),
    ],
    ids=["app-released", "app-restored", "app-failed"],
)
def test_the_outcome_of_a_mixed_recovery(
    root, monkeypatch, sent, delivered, journeys, make_host, platform, platform_calls, app_state, part, app_calls
):
    """Point 40 (decision Q3): first the platform recovery of today, then the owner app part's,
    whatever the platform's outcome: a failed platform recovery is followed by the owner app
    recovery too (limit 47 i)."""
    host = make_host()
    batch_id, code, app = _app_recovery(monkeypatch, root, host, "platform", "app", **app_state)

    taken_back = (platform, part) == ("released", "restored")  # NEW goes back to PREV (card 10)
    outcome = "restored" if taken_back else platform if platform == part else "failed"
    assert host.calls == platform_calls + app_calls + (RESTORE if taken_back else [])
    assert [pins for (_part, pins), _kw in app.calls["recover"]] == [Pins(new=APP_NEW, prev=APP_PREV)]
    assert code == EXIT[outcome]
    assert _batch(batch_id)["outcome"] == outcome
    assert sent == [OWNER_LINES[outcome].format(batch_id) + (STAYS_PAUSED if outcome == "failed" else "")]
    assert delivered == ([batch_id] if outcome == "released" else []) and journeys == []
    assert (_sentinel() is None) == (outcome != "failed")


# --- 52 f: APP_PREV ------------------------------------------------------------------------------


def test_app_prev_is_the_last_released_owner_app_part(root, monkeypatch):
    """Once an owner app part was released, APP_PREV is its APP_NEW, read from the record: the
    running label, here another commit, is not read."""
    _released_app_part()
    versions = _versions(monkeypatch)
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", label=APP_OTHER, result=_result("released"))

    assert code == 0
    assert "label" not in app.calls
    assert versions == [{"prev": PREV, "new": PREV, "app_prev": APP_PREV, "app_new": APP_NEW}]
    assert _batch(batch_id)["app_prev"] == APP_PREV
    assert app.calls["cleanup"] == [((APP_PREV, APP_NEW, app), {})]


def test_app_prev_is_the_running_label_while_no_owner_app_part_was_released(root, monkeypatch):
    versions = _versions(monkeypatch)
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", label=APP_EARLIER, result=_result("released"))

    assert code == 0
    assert len(app.calls["label"]) == 1
    assert versions == [{"prev": PREV, "new": PREV, "app_prev": APP_EARLIER, "app_new": APP_NEW}]
    assert _batch(batch_id)["app_prev"] == APP_EARLIER
    assert app.calls["cleanup"] == [((APP_EARLIER, APP_NEW, app), {})]


# --- 52 g: skills and journeys -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kinds", "skills"),
    [(("platform",), True), (("app",), False), (("platform", "app"), True)],
    ids=["platform-only", "app-only", "mixed"],
)
def test_the_skills_go_only_with_a_platform_part_and_the_journeys_after_each_released_batch(
    root, monkeypatch, delivered, journeys, kinds, skills
):
    batch_id, code, _host, _app = _app_run(monkeypatch, root, *kinds, result=_result("released"))

    assert code == 0
    assert delivered == ([batch_id] if skills else [])
    assert journeys == [1]


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_a_released_recovery_delivers_the_skills_only_with_a_platform_part(
    root, monkeypatch, delivered, journeys, kinds
):
    batch_id, code, _app = _app_recovery(monkeypatch, root, RecoverHost(), *kinds, running=APP_NEW)

    assert code == 0 and _batch(batch_id)["outcome"] == "released"
    assert delivered == ([batch_id] if "platform" in kinds else [])
    assert journeys == []


def test_an_owner_app_only_recovery_takes_no_platform_step(root, monkeypatch, capsys, sent):
    """Point 39: no _saved, route plan, job script read or platform runner."""
    from hermes_cli import release_cmd

    asked = []
    for owner, name in (
        (release_cmd, "_saved"), (release_cmd, "_snapshot_plan"), (release_cmd, "_job_script_plan"),
        (release_job_script, "recovery"), (release_runner, "recover"),
    ):
        monkeypatch.setattr(owner, name, lambda *args, name=name, **kwargs: asked.append(name))
    host = RecoverHost()
    batch_id, code, _app = _app_recovery(monkeypatch, root, host, "app", running=APP_OTHER)

    assert code == release_unit.RESTORED_EXIT_STATUS
    assert asked == [] and host.calls == ["app recover", "app restore", "app move back"]
    assert sent == [RESTORED.format(batch_id)]
    out = capsys.readouterr().out.splitlines()
    assert out[1] == APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW)
    assert NOT_READ_BACK.format(f"ReadbackFailed: the owner app runs neither NEW {APP_NEW} nor PREV {APP_PREV}") in out


# --- 52 h: no import after the first unit stop or the first container move ----------------------


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_nothing_is_imported_after_the_first_unit_stop_or_the_first_container_move(root, monkeypatch, kinds):
    _batch_id, code, host, app = _app_run(monkeypatch, root, *kinds, result=None)

    assert code == 0
    assert app.modules_at_move is not None
    assert set(sys.modules) - app.modules_at_move == set()
    if "platform" in kinds:
        assert host.modules_at_stop is not None and set(sys.modules) - host.modules_at_stop == set()


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_nothing_is_imported_after_the_first_container_move_of_a_recovery(root, monkeypatch, kinds):
    _batch_id, code, app = _app_recovery(monkeypatch, root, RecoverHost(), *kinds, running=APP_OTHER)

    assert code == release_unit.RESTORED_EXIT_STATUS  # a mixed batch's platform is taken back (card 10)
    assert app.modules_at_move is not None
    assert set(sys.modules) - app.modules_at_move == set()


def test_the_owner_app_modules_load_with_the_release_command(tmp_path):
    """K6 (point 43): loading release_cmd loads each owner app module it calls."""
    names = [
        f"hermes_cli.release_owner_app_{name}"
        for name in ("build", "cleanup", "guards", "host", "page_check", "reader", "runner", "source")
    ]
    code = (
        "import sys; import hermes_cli.release_cmd; "
        f"print(sorted(name for name in {names!r} if name not in sys.modules))"
    )
    env = {
        **os.environ, "HERMES_HOME": str(tmp_path / ".hermes"), "HOME": str(tmp_path),
        "PYTHONPATH": str(_REPO), "PYTHONDONTWRITEBYTECODE": "1",
    }
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=_REPO, env=env, capture_output=True, text=True, timeout=120
    )
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr[-2000:]


# The child of the fresh-process test of K6 (point 43): a fresh interpreter loads release_cmd and
# nothing else of the release, takes its modules where a mixed run stops its first platform unit,
# then runs what follows there: the real fetch_source and its real archive check on a plain tar, as
# git archive writes it, the real move of the hourly page check to the fetched copy and back, and
# an owner line. Only git, git's lookup on PATH, the transport and the send are stood in. It prints
# the modules loaded since, and imports no test module and no pytest. Its arguments are APP_NEW,
# APP_PREV, then each module this Python build lacks: none of those can be imported.
_FRESH_FETCH = r"""
import sys

for name in sys.argv[3:]:
    sys.modules[name] = None

import hashlib, io, json, os, shutil, subprocess, tarfile
from pathlib import Path

from hermes_cli import release_cmd, release_owner_app_page_check, release_owner_app_source
from hermes_constants import get_default_hermes_root

commit, prev = sys.argv[1:3]
copies = Path.home() / "page-check"  # the hourly page check runs from the copy of APP_PREV
(copies / prev / "tools" / "page-check" / "node_modules").mkdir(parents=True)
(copies / prev / "tools" / "page-check" / "package-lock.json").write_bytes(b"{}\n")
(get_default_hermes_root() / "scripts").mkdir(parents=True)
hourly = get_default_hermes_root() / "scripts" / release_owner_app_page_check.HOURLY
hourly.write_bytes(b"cd " + os.fsencode(copies / prev / "tools" / "page-check") + b" && node check.js\n")
blobs = [
    (b"100644", "tools/page-check/package-lock.json", b"{}\n"), (b"100755", "run.sh", b"#!/bin/sh\n"),
    (b"120000", "current", b"run.sh"),
]
ids = {path: hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() for _, path, data in blobs}
listing = b"".join(b"%s blob %s\t%s\0" % (mode, ids[path].encode(), path.encode()) for mode, path, _ in blobs)
tree = release_owner_app_source._tree_id([(path.encode(), mode, bytes.fromhex(ids[path])) for mode, path, _ in blobs])
written = io.BytesIO()
with tarfile.open(fileobj=written, mode="w", format=tarfile.PAX_FORMAT, pax_headers={"comment": commit}) as tar:
    for name in ("tools", "tools/page-check"):
        member = tarfile.TarInfo(name)
        member.type, member.mode = tarfile.DIRTYPE, 0o775
        tar.addfile(member)
    for mode, path, data in blobs:
        member = tarfile.TarInfo(path)
        if mode == b"120000":
            member.type, member.linkname = tarfile.SYMTYPE, data.decode()
            tar.addfile(member)
        else:
            member.size, member.mode = len(data), int(mode[-3:], 8)
            tar.addfile(member, io.BytesIO(data))


def run(argv, **options):
    words, out = argv[1:], b""
    if words[:2] == ["init", "--bare"]:
        Path(words[-1]).mkdir(parents=True, exist_ok=True)
    elif "archive" in words:
        Path(next(word for word in words if word.startswith("--output="))[9:]).write_bytes(written.getvalue())
    elif "ls-tree" in words:
        out = listing
    elif "rev-parse" in words:
        out = tree + b"\n"
    return subprocess.CompletedProcess(argv, 0, out, b"")


class Transport:
    def __init__(self, step, repository):
        pass

    def fetch_commit(self, copy, sha):
        return sha


subprocess.run, shutil.which = run, lambda name, mode=None, path=None: "/usr/bin/" + name
release_owner_app_source.GitHubTransport = Transport
loaded = set(sys.modules)  # where the run stops its first platform unit
archive = release_owner_app_source.fetch_source(commit)
moved = release_owner_app_page_check.move(commit, archive)
release_owner_app_page_check.move_back(commit)
release_cmd._tell_owner("Release 1 was released.")
print(json.dumps({"archive": archive.name, "moved": moved, "late": sorted(set(sys.modules) - loaded)}))
"""


@pytest.mark.parametrize(
    "missing", [(), ("lzma",), ("bz2", "gzip", "lzma")], ids=["every-format", "no-lzma", "no-compression"]
)
def test_a_fresh_release_process_loads_no_module_in_the_owner_app_fetch(tmp_path, missing):
    """K6 (point 43), in a fresh interpreter: the owner app fetch after the first platform unit stop
    of a mixed run, the real fetch_source and its archive check, loads no module (finding 1 of
    round 2: tarfile's own import of gzip). A compression module the Python build lacks stops
    neither the load of release_cmd nor the check of a plain tar."""
    temp = tmp_path / "tmp"
    temp.mkdir()
    env = {
        **os.environ, "HERMES_HOME": str(tmp_path / ".hermes"), "HOME": str(tmp_path), "TMPDIR": str(temp),
        "PYTHONPATH": str(_REPO), "PYTHONDONTWRITEBYTECODE": "1",
    }
    done = subprocess.run(
        [sys.executable, "-c", _FRESH_FETCH, APP_NEW, APP_PREV, *missing], cwd=_REPO, env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout) == {"archive": f"{APP_NEW}.tar", "moved": "moved", "late": []}
    hourly = tmp_path / ".hermes" / "scripts" / release_owner_app_page_check.HOURLY
    assert hourly.read_bytes() == f"cd {tmp_path}/page-check/{APP_PREV}/tools/page-check && node check.js\n".encode()
    assert (tmp_path / "page-check" / APP_NEW / "tools" / "page-check" / "node_modules").is_dir()


def test_the_release_command_names_the_owner_app_adapters_and_functions_it_calls():
    from hermes_cli import release_cmd

    assert getattr(release_cmd, "OwnerAppHost", None) is release_owner_app_host.OwnerAppHost
    assert getattr(release_cmd, "LiveOwnerAppReader", None) is release_owner_app_reader.LiveOwnerAppReader
    for module in (
        release_owner_app_build, release_owner_app_cleanup, release_owner_app_guards,
        release_owner_app_page_check, release_owner_app_runner, release_owner_app_source,
    ):
        assert getattr(release_cmd, module.__name__.rpartition(".")[2], None) is module


# --- the adapters (point 31) and the record (points 30 and 37) ----------------------------------


def test_the_owner_app_adapters_are_built_from_the_settings_and_the_record(root, monkeypatch):
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", "app", result=_result("released"))

    assert code == 0
    assert app.containers == [{"container": CONTAINER, "label": REVISION_LABEL}]
    [reader] = app.readers
    assert (reader["container"], reader["label"], reader["platform"]) == (CONTAINER, REVISION_LABEL, host)
    assert list(reader["recorded"]) == [merge.commit for merge in _merges_of(batch_id, "app")]
    # The part has the container's moves and readbacks, and R6 of the actions themselves.
    [((part, _reader, _pins, _merges), _kw)] = app.calls["runner"]
    assert part.workspace_reads_ok() is True and host.r6 == [None]
    part.forward(f"raphael-workspace:{APP_NEW}")
    assert app.running == APP_NEW and part.revision_is(APP_NEW)


def test_the_platform_part_of_a_mixed_batch_gets_the_platform_merges_only(root, monkeypatch):
    """Point 29 e: the platform guards and the platform runner of a mixed batch get the platform
    members' merges, and the owner app part the owner app members'."""
    from hermes_cli import release_cmd

    given = []
    preflight, runner = release_cmd._preflight, release_cmd.run_release

    def asked(batch, merges, pins, reader):
        given.append(("guards", list(merges)))
        return preflight(batch, merges, pins, reader)

    def ran(host, pins, tier, merges, **moved):
        given.append(("runner", list(merges)))
        return runner(host, pins, tier, merges, **moved)

    monkeypatch.setattr(release_cmd, "_preflight", asked)
    monkeypatch.setattr(release_cmd, "run_release", ran)
    batch_id, code, host, app = _app_run(monkeypatch, root, "platform", "app", result=_result("released"))

    assert code == 0
    platform = _merges_of(batch_id, "platform")
    assert given == [("guards", platform), ("runner", platform)]
    [((_part, _reader, _pins, merges), _kw)] = app.calls["runner"]
    assert merges == _merges_of(batch_id, "app")


def test_record_keeps_its_three_values(root):
    from hermes_cli import release_cmd

    _released_app_part()
    batch_id = _accepted_parts("app")
    batches, live, finished = release_cmd._record()
    assert batch_id in [batch["batch_id"] for batch in batches]
    assert live == PREV and finished == batch_id - 1


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_a_recovery_without_a_stored_owner_app_pair_refuses(root, monkeypatch, capsys, sent, kinds):
    """Point 37: a batch read of the earlier form, with no app_prev and no app_new, refuses as a
    missing PREV refuses, and writes nothing."""
    batch_id = _accepted_parts(*kinds)
    with contextlib.closing(ledger.connect()) as conn, conn:
        conn.execute(
            "UPDATE release_batches SET state = 'releasing', prev = ?, new = ? WHERE id = ?",
            (PREV, NEW if "platform" in kinds else PREV, batch_id),
        )
    host = RecoverHost()
    app = App(root.parent, host.calls.append).install(monkeypatch)

    assert _command(monkeypatch, host, "recover", str(batch_id)) == 1
    assert host.calls == [] and app.calls == {} and sent == []
    batch = _batch(batch_id)
    assert (batch["state"], batch["recovery_attempts"]) == ("releasing", 0)
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == NOTHING_WRITTEN
    assert out[0].startswith("Refused: the release record ")
    assert out[0].endswith(f"could not be read (batch {batch_id} has no stored APP_NEW).")


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_the_cap_line_names_the_pause_only_with_a_platform_part(root, monkeypatch, sent, kinds):
    """Point 42: the third attempt ended before its outcome; the host is not asked again."""
    batch_id = _releasing(*kinds)
    with contextlib.closing(ledger.connect()) as conn:
        for _attempt in range(3):
            ledger.begin_recovery(conn, batch_id)
    host = RecoverHost()
    app = App(root.parent, host.calls.append).install(monkeypatch)

    assert _command(monkeypatch, host, "run", str(batch_id)) == 0
    assert host.calls == [] and app.calls == {}
    assert _batch(batch_id)["outcome"] == "failed"
    assert sent == [FAILED.format(batch_id) + (STAYS_PAUSED if "platform" in kinds else "")]


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_the_cap_line_of_a_count_past_the_cap_names_the_pause_only_with_a_platform_part(
    root, monkeypatch, sent, kinds
):
    """Point 42, the second cap line: the count the attempt's own write returned is past the cap
    (another recovery counted in between); the host is not asked."""
    batch_id = _releasing(*kinds)
    monkeypatch.setattr(ledger, "begin_recovery", lambda conn, batch_id: {"recovery_attempts": 4})
    host = RecoverHost()
    app = App(root.parent, host.calls.append).install(monkeypatch)

    assert _command(monkeypatch, host, "run", str(batch_id)) == 0
    assert host.calls == [] and app.calls == {}
    assert _batch(batch_id)["outcome"] == "failed"
    assert sent == [FAILED.format(batch_id) + (STAYS_PAUSED if "platform" in kinds else "")]


# --- prepare (point 41, decisions Q5 c and N1) -------------------------------------------------


# G8's own need with no state snapshot is the platform environment's full size and its margin; the
# room here is exactly that need and the build reserve, so a reserve of 0 would pass one byte less.
ENVIRONMENT_BYTES = 3 * 1024**3
ROOM = ENVIRONMENT_BYTES + MIN_FREE_DISK_BYTES + BUILD_RESERVE_BYTES
# The reads of G1, G2 and G8 as GuardReader notes them, in the registry's order: G1 reads the label
# again, then the image.
APP_GUARD_READS = [
    "app label", "app read running_image", "app read on_main", "app read environment_snapshot_bytes",
    "app read snapshots", "app read docker_free_bytes",
]


@dataclass(eq=False)
class GuardReader:
    """The live owner app reader as prepare asks it: the label is App's, and G1's image, G2's main
    and G8's room answer from ``reads``, each read noted in the journal (an exception is raised).
    Each read of the owner app copy's history, which G3, G4 and G5 make, is noted in ``history``
    and answers so that each of them would fail: prepare makes none, since the copy may not hold
    APP_NEW before the run's fetch (decision N1)."""

    app: App
    reads: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def made(self, **kwargs):  # release_cmd.LiveOwnerAppReader
        self.app.reader(**kwargs)
        return self

    def running_revision_label(self):
        return self.app.running_revision_label()

    def _read(self, name, value):
        self.app.note(f"app read {name}")
        value = self.reads.get(name, value)
        if isinstance(value, BaseException):
            raise value
        return value

    def running_image(self):
        return self._read("running_image", f"{release_owner_app_guards.IMAGE}:{APP_PREV}")

    def on_main(self, commit):
        return self._read("on_main", commit == APP_NEW)

    def environment_snapshot_bytes(self):
        return self._read("environment_snapshot_bytes", ENVIRONMENT_BYTES)

    def snapshots(self):
        return self._read("snapshots", [])

    def snapshot_bytes(self, name):
        return self._read("snapshot_bytes", 0)

    def docker_free_bytes(self):
        return self._read("docker_free_bytes", ROOM)

    def _history(self, name, value):
        self.history.append(name)
        return value

    def first_parent_chain(self, prev, new):
        return self._history("first_parent_chain", [APP_OTHER])

    def commit_parents(self, commit):
        return self._history("commit_parents", ())

    def commit_tree(self, commit):
        return self._history("commit_tree", APP_TREE)

    def is_ancestor(self, ancestor, descendant):
        return self._history("is_ancestor", False)

    def changed_paths(self, prev, new):
        return self._history("changed_paths", [release_owner_app_guards.PAGE_CHECK_LOCK])


def _prepared(monkeypatch, root, *kinds, reads=None, **app) -> tuple[int, int, PlatformHost, GuardReader]:
    """``hermes release prepare`` of a batch of ``kinds``, its owner app reader GuardReader."""
    from hermes_cli import release_cmd

    batch_id = _accepted_parts(*kinds)
    host = PlatformHost()
    reader = GuardReader(App(root.parent, host.note, **app).install(monkeypatch), reads or {})
    monkeypatch.setattr(release_cmd, "LiveOwnerAppReader", reader.made)
    return batch_id, _command(monkeypatch, host, "prepare"), host, reader


def _asked(monkeypatch) -> list[tuple]:
    """Each owner app guard the merged fail-closed evaluator is asked, with what it is given."""
    asked, real = [], release_owner_app_guards._holds
    names = {check: guard for guard, _rule, check in release_owner_app_guards.GUARDS}

    def holds(check, reader, pins, merges, build_reserve_bytes):
        asked.append((names[check], reader, pins, list(merges), build_reserve_bytes))
        return real(check, reader, pins, merges, build_reserve_bytes)

    monkeypatch.setattr(release_owner_app_guards, "_holds", holds)
    return asked


def _app_guard_lines(failed: tuple[str, ...] = ()) -> list[str]:
    return [
        AFTER_FETCH.format(guard, rule) if guard in ("G3", "G4", "G5")
        else APP_GUARD.format(guard, "failed" if guard in failed else "passed", rule)
        for guard, rule, _check in release_owner_app_guards.GUARDS
    ]


def test_prepare_of_an_owner_app_only_batch_asks_no_platform_guard(root, monkeypatch, capsys):
    """G3 to G5, which would fail here, are not asked before the run's fetch (decision N1)."""
    batch_id, code, host, reader = _prepared(monkeypatch, root, "app")

    assert code == 0
    assert host.journal == ["app label", *APP_GUARD_READS]  # no platform guard, nothing written
    assert reader.history == []
    assert capsys.readouterr().out.splitlines() == [
        APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW), *_app_guard_lines(), ALL_ASKED.format(3),
    ]
    assert _batch(batch_id)["state"] == "accepted"


def test_prepare_of_a_mixed_batch_asks_both_parts(root, monkeypatch, capsys):
    batch_id, code, host, reader = _prepared(monkeypatch, root, "platform", "app")

    assert code == 0
    assert host.journal == ["app label", "preflight", "G10", "G12", *APP_GUARD_READS]
    assert reader.history == []
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"Batch {batch_id}: PREV {PREV}, NEW {NEW}"
    assert out[1 : 1 + len(GUARDS)] == [f"{guard} passed: {rule}" for guard, rule, _check in GUARDS]
    assert out[1 + len(GUARDS) :] == [
        APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW), *_app_guard_lines(), ALL_ASKED.format(len(GUARDS) + 3),
    ]


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
def test_prepare_asks_g1_g2_and_g8_only_and_reads_no_history_of_the_owner_app_copy(
    root, monkeypatch, capsys, kinds
):
    """Decision N1 (points 41 and 47 j): prepare asks G1, G2 and G8 through the merged registry and
    its fail-closed evaluator, in the registry's order and with the build reserve, and prints G3,
    G4 and G5 as asked by the run after its fetch, with no read of the owner app copy's history."""
    asked = _asked(monkeypatch)
    batch_id, code, host, reader = _prepared(monkeypatch, root, *kinds)

    assert code == 0
    assert reader.history == []
    given = (reader, Pins(new=APP_NEW, prev=APP_PREV), _merges_of(batch_id, "app"), BUILD_RESERVE_BYTES)
    assert asked == [(guard, *given) for guard in ("G1", "G2", "G8")]
    asked_count = 3 + (len(GUARDS) if "platform" in kinds else 0)
    assert capsys.readouterr().out.splitlines()[-len(release_owner_app_guards.GUARDS) - 2 :] == [
        APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW), *_app_guard_lines(), ALL_ASKED.format(asked_count),
    ]


def test_prepare_refuses_when_an_owner_app_guard_fails(root, monkeypatch, capsys):
    """G8 fails one byte below its own need and the build reserve."""
    reads = {"on_main": False, "docker_free_bytes": ROOM - 1}
    batch_id, code, host, reader = _prepared(monkeypatch, root, "app", reads=reads)

    assert code == 1
    assert capsys.readouterr().out.splitlines() == [
        APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW), *_app_guard_lines(("G2", "G8")),
        "Refused: 2 of 3 release guards failed.", NOTHING_WRITTEN,
    ]
    assert reader.history == []


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
@pytest.mark.parametrize(
    ("read", "guard"),
    [("running_image", "G1"), ("on_main", "G2"), ("docker_free_bytes", "G8")],
    ids=["G1", "G2", "G8"],
)
def test_prepare_refuses_when_an_owner_app_guard_read_raises(root, monkeypatch, capsys, kinds, read, guard):
    """A read that raises fails its guard, with nothing of its error kept, and prepare refuses with
    exit 1, writing nothing."""
    batch_id, code, host, reader = _prepared(monkeypatch, root, *kinds, reads={read: OSError(SECRET)})

    assert code == 1
    out = capsys.readouterr().out
    asked_count = 3 + (len(GUARDS) if "platform" in kinds else 0)
    assert out.splitlines()[-len(release_owner_app_guards.GUARDS) - 3 :] == [
        APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW), *_app_guard_lines((guard,)),
        f"Refused: 1 of {asked_count} release guards failed.", NOTHING_WRITTEN,
    ]
    assert SECRET not in out
    assert reader.history == []
    assert _batch(batch_id)["state"] == "accepted" and _sentinel() is None


@pytest.mark.parametrize(
    ("reads", "guard"),
    [
        ({"docker_free_bytes": -1}, "G8"),
        ({"docker_free_bytes": 0}, "G8"),
        ({"environment_snapshot_bytes": None}, "G8"),
        ({"running_image": ""}, "G1"),
        ({"running_image": f"{release_owner_app_guards.IMAGE}:{'ä' * 40}"}, "G1"),
        ({"running_image": f"{release_owner_app_guards.IMAGE}:{APP_PREV[:39]}\0"}, "G1"),
    ],
    ids=["negative-room", "zero-room", "missing-snapshot-size", "empty-image", "multibyte-image", "nul-image"],
)
def test_prepare_refuses_on_an_edge_value_of_an_owner_app_guard_read(root, monkeypatch, capsys, reads, guard):
    """Each value goes to the merged registry's own check: its guard fails, and prepare refuses with
    exit 1, writing nothing."""
    batch_id, code, host, reader = _prepared(monkeypatch, root, "app", reads=reads)

    assert code == 1
    assert capsys.readouterr().out.splitlines() == [
        APP_VERSIONS.format(batch_id, APP_PREV, APP_NEW), *_app_guard_lines((guard,)),
        "Refused: 1 of 3 release guards failed.", NOTHING_WRITTEN,
    ]
    assert reader.history == []
    assert _batch(batch_id)["state"] == "accepted" and _sentinel() is None


def test_prepare_of_a_platform_only_batch_prints_the_lines_of_today(root, monkeypatch, capsys):
    batch_id, code, host, reader = _prepared(monkeypatch, root, "platform")

    assert code == 0
    assert host.journal == ["preflight", "G10", "G12"] and reader.app.calls == {} and reader.app.readers == []
    assert reader.history == []
    assert capsys.readouterr().out.splitlines() == [
        f"Batch {batch_id}: PREV {PREV}, NEW {NEW}",
        *[f"{guard} passed: {rule}" for guard, rule, _check in GUARDS],
        f"All {len(GUARDS)} release guards passed. Nothing in the release state was written.",
    ]


# --- the rows of review round 1 (finding 6) -----------------------------------------------------


@pytest.mark.parametrize(
    ("kinds", "tiers", "steps"),
    [
        (("platform", "app"), (1, 2), TIER_2),
        (("platform",), (1,), FORWARD_ONLY),
        (("platform", "app"), (1, 1), FORWARD_ONLY),
        (("app", "platform"), (2, 1), TIER_2),
    ],
    ids=["mixed-app-tier-2", "platform-only-tier-1", "mixed-tier-1", "app-first-tier-2"],
)
def test_the_platform_part_of_a_mixed_batch_runs_at_the_tier_of_all_its_members(root, monkeypatch, kinds, tiers, steps):
    """Decision Q5 a (point 36 b): the tier is that of today's line, from all members, so an owner
    app member of tier 2 makes the platform part of a mixed batch take the moves of tier 2, which
    a tier from the platform members alone would not."""
    batch_id = _accepted_parts(*kinds, tiers=tiers)
    host = PlatformHost()
    app = App(root.parent, host.note, result=_result("released")).install(monkeypatch)

    assert _run(monkeypatch, host) == 0
    assert [result.steps for result in host.results] == [steps]
    assert _batch(batch_id)["outcome"] == "released"
    assert len(app.calls.get("runner", [])) == ("app" in kinds)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
@pytest.mark.parametrize("step", ["app fetch", "app build"], ids=["fetch", "build"])
def test_a_stop_during_the_fetch_or_the_build_refuses_the_part_before_any_container_move(
    root, monkeypatch, capsys, sent, journeys, signum, step
):
    """Point 44 h and limit 47 b: a SIGINT or SIGTERM in step b or c only sets the stop flag. The
    step ends, the build folder goes (step e), and step f refuses before any container move; the
    page check, moved in step d, moves back once."""
    host = PlatformHost(at={(step, 1): lambda: _stop_signal(signum)})
    batch_id, code, host, app = _app_run(monkeypatch, root, "app", host=host, result=_result("released"))

    assert code == 1
    assert host.journal == ["app label", "begin", *APP_STEPS[:3], "app move back", "outcome refused"]
    assert not CONTAINER_MOVES & set(app.calls) and not {"runner", "cleanup"} & set(app.calls)
    assert [folder.exists() for folder in app.folders] == [False]
    assert not list(Path(tempfile.gettempdir()).glob("hermes-release-build-*"))
    assert _batch(batch_id)["outcome"] == "refused"
    assert sent == [REFUSED.format(batch_id)] and journeys == []
    assert STOPPED in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
@pytest.mark.parametrize(
    ("module", "name"),
    [(release_owner_app_source, "fetch_source"), (release_owner_app_build, "build_image")],
    ids=["fetch", "build"],
)
def test_a_hard_kill_in_the_fetch_or_the_build_leaves_the_private_build_folder(
    root, monkeypatch, sent, delivered, journeys, kinds, module, name
):
    """Limits 47 b and f: the service manager's kill in step b or c ends the run before its stop
    flag is read. The build folder stays in the system's temporary folder, mode 0700; the record
    keeps the batch releasing with both pairs stored; the next start finds the owner app at
    APP_PREV, keeps it with no container move, and leaves the folder."""
    batch_id = _accepted_parts(*kinds)
    host = PlatformHost()
    App(root.parent, host.note).install(monkeypatch)
    stubbed = getattr(module, name)

    def killed(*args, **kwargs):
        stubbed(*args, **kwargs)  # the folder with the archive, or the log in it, is written
        os.kill(os.getpid(), signal.SIGKILL)

    monkeypatch.setattr(module, name, killed)
    pid = os.fork()
    if pid == 0:  # the run, killed in the step
        try:
            _run(monkeypatch, host)
        finally:
            os._exit(70)
    _pid, status = os.waitpid(pid, 0)
    assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL, status

    [folder] = Path(tempfile.gettempdir()).glob("hermes-release-build-*")
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert (folder / f"{APP_NEW}.tar").is_file()
    batch = _batch(batch_id)
    assert (batch["state"], batch["app_prev"], batch["app_new"]) == ("releasing", APP_PREV, APP_NEW)

    # NEW's configuration snapshot is the one the killed run's platform part saved, if it had one.
    recovering = RecoverHost()  # the platform at NEW, released before the kill
    app = App(root.parent, recovering.calls.append).install(monkeypatch)
    code = _command(monkeypatch, recovering, "run", str(batch_id))

    mixed = "platform" in kinds
    outcome = "restored"  # a mixed batch's platform at NEW is taken back too (card 10)
    assert code == EXIT[outcome]
    assert recovering.calls == ["app recover", "app move back", *(RESTORE if mixed else [])]
    assert [pins for (_part, pins), _kw in app.calls["recover"]] == [Pins(new=APP_NEW, prev=APP_PREV)]
    assert "cleanup" not in app.calls
    assert _batch(batch_id)["outcome"] == outcome
    assert sent == [OWNER_LINES[outcome].format(batch_id)]
    assert delivered == [] and journeys == []
    assert folder.is_dir()  # the recovery removes no build folder


def test_prepare_splits_the_batch_with_the_rule_of_the_ledger(root, monkeypatch, capsys):
    """Point 27 (defect 48 h): the parts are release_ledger._parts', with no second copy of its rule."""
    split, real = [], ledger._parts
    monkeypatch.setattr(ledger, "_parts", lambda members: split.append(members) or real(members))
    batch_id, code, host, app = _prepared(monkeypatch, root, "app", "platform")

    assert code == 0
    assert split == [_batch(batch_id)["members"]]


def test_a_platform_only_recovery_takes_the_steps_of_today_with_no_owner_app_adapter(
    root, monkeypatch, capsys, sent, delivered
):
    """Points 31 and 38 (defect 48 a)."""
    from hermes_cli import release_cmd

    batch_id = _accepted_parts("platform")
    with contextlib.closing(ledger.connect()) as conn:
        ledger.begin_release(conn, batch_id, prev=PREV, new=NEW)
    assert release_cmd._pause(f"release {batch_id}", TOKEN)
    _snapshots(root, f"config/{NEW}")
    host = _midway()
    app = App(root.parent, host.calls.append).install(monkeypatch)

    assert _command(monkeypatch, host, "recover", str(batch_id)) == release_unit.RESTORED_EXIT_STATUS
    assert host.calls == RESTORE
    assert app.readers == [] and app.containers == [] and app.calls == {}
    assert _batch(batch_id)["outcome"] == "restored" and _sentinel() is None
    assert sent == [RESTORED.format(batch_id)] and delivered == []
    out = capsys.readouterr().out
    assert "APP_" not in out and "owner app" not in out.lower()
