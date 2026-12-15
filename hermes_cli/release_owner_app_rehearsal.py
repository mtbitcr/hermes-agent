"""The rehearsal of the owner app part on the Server 2 journeys stack, before production (card 11 of
the owner app release plan; owner facts m3-card-11, points 15 to 24).

`rehearse` runs in the normal owner app part once APP_NEW is built, the hourly page check moved and
the build folder removed, and before the production owner app runner. It returns None when the
rehearsal passed, or when release.owner_app.rehearse_on_journeys is false, the only value that skips
it; any other result is the owner app part's refusal, in fixed words. A missing key of an older
config takes the default, true; a value that is not a Boolean, or a config that cannot be read,
refuses before the stack is touched.

The runner identity is the one the journeys already use: JOURNEY_RUNNER_SSH of journeys/settings in
the root home, read by the release's own reader, and JOURNEY_S2_SCRIPTS_DIR, by the plain rules of
refresh_stack.sh. The rehearsal takes the journeys run lock, journeys/run.lock, exclusively and
without waiting before its first ssh call and holds it to its last; a held or unusable lock refuses
with no call to Server 2, and the lock file stays.

Every Server 2 step is ``ssh <runner> <one command>``, two arguments, with a deadline. stack_up.sh
versions proves the host and the stack's ownership label, and the five roles the layout; docker
info and df -Pk prove rootless Docker and 20 GiB free before the load and the build. The running
stack app's exact image ID, reference and revision are pinned, with its gateway's image, settings
digest and namespace, and that baseline must read back before any write. APP_NEW, by its exact ID,
is shipped with docker save into ssh docker load only when Server 2 lacks it, then checked, tagged
as the stack's base and given the stack's CA layer by stack_up.sh build app; the candidate must
carry APP_NEW's revision and the baseline's CA. The moves are card 6's (`APP_MOVES`), each a
converge of the app revision alone, which applies the stack's own gateway namespace rule; each is
read back with card 6's four checks (`APP_READBACKS`) plus the exact image and the gateway, with
card 6's readback budget. After forward-repeat, or after any failure from the first move on, one
converge returns the prior revision under a restore allowance of its own, and the same proof tells
the prior state from an unconfirmed one. A failed rehearsal refuses production either way.

No value of journeys/settings but the two named is used, and none reaches a command; no output of
ssh or docker, no probe answer and no exception text is printed: only fixed stage and result words.
Every import happens when the module loads, none while a function runs.
"""

from __future__ import annotations

import fcntl
import os
import re
import shlex
import stat
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.release_guards import Pins
from hermes_cli.release_host_actions import READBACK_TIMEOUT_SECONDS, _WORKSPACE_READS
from hermes_cli.release_owner_app_build import REVISION_LABEL
from hermes_cli.release_owner_app_host import HEALTH_READ
from hermes_cli.release_owner_app_runner import APP_MOVES, APP_READBACKS
from hermes_cli.release_runner import _read_back, _require
from hermes_constants import get_default_hermes_root

SETTING = "rehearse_on_journeys"
DEFAULT_SCRIPTS_DIR = "/home/raphael-runner/raphael-journeys"
APP_CONTAINER, GATEWAY_CONTAINER = "raphael-journeys-app", "raphael-journeys-gateway"
MIN_FREE_KIB = 20 * 1024 * 1024  # 20 GiB, the Server 2 Docker guard of stack_up.sh
# Deadlines: the rehearsal's box up to its last forward readback, each command's own limit within
# it, and the restore's allowance of its own, its converge and its proof.
REHEARSAL_SECONDS = 2700
RESTORE_SECONDS = 900
READ_SECONDS = 60
LOAD_SECONDS = 1800
BUILD_SECONDS = 1200
CONVERGE_SECONDS = 600
PROBE_SECONDS = READBACK_TIMEOUT_SECONDS + 30

# The printed lines and the refusals, fixed words only. PASSED_LINE is the journal result of a
# passed rehearsal (card 17 reads it).
SKIPPED_LINE = "Owner app rehearsal on the journeys stack: skipped (release.owner_app.rehearse_on_journeys is false)."
STARTED_LINE = "Owner app rehearsal on the journeys stack: APP_NEW {} against the stack's revision {}."
MOVES_FAILED_LINE = "Owner app rehearsal on the journeys stack: a move or readback failed; the prior image goes back."
PASSED_LINE = "Owner app rehearsal on the journeys stack: passed; the stack runs its prior image again."
NOT_VALID_SETTING = "release.owner_app.rehearse_on_journeys is neither true nor false"
NO_RUNNER_SETTINGS = "the journeys settings give no usable runner for the owner app rehearsal"
LOCK_HELD = "the journeys run lock is held, so the owner app rehearsal did not start"
LOCK_UNUSABLE = "the journeys run lock could not be taken, so the owner app rehearsal did not start"
NOT_PROVED = "the journeys stack's host, ownership, layout or baseline could not be proved"
NO_ROOM = "the journeys host's Docker is not rootless or has less than 20 GiB free"
NOT_SHIPPED = "APP_NEW could not be shipped to the journeys stack or built there"
RESTORED = "the owner app rehearsal failed; the journeys stack runs its prior image again"
UNCONFIRMED = "the owner app rehearsal failed; the journeys stack's restoration is unconfirmed"

# The plain rules of refresh_stack.sh for the two settings, and of stack_up.sh for tags.
_SSH_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")
_DIR_RE = re.compile(r"/[A-Za-z0-9_./-]+")
_TAG_RE = re.compile(r"[A-Za-z0-9._-]{1,63}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_APP_TAG_RE = re.compile(r"([0-9a-f]{40})-([0-9a-f]{12})")
_IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")
_CONTAINER_ID_RE = re.compile(r"[0-9a-f]{64}")
_DIGEST_RE = re.compile(r"([0-9a-f]{64})  -")
_EMPTY_DIGEST = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"  # docker gave nothing
_ROLES = ("proxy", "app", "dashboard", "gateway", "browser")
_IDENTITY = '{{.Id}} {{index .Config.Labels "%s"}}' % REVISION_LABEL
_APP_RECORD = (
    '{{.Id}} {{.Image}} {{.Config.Image}} {{index .Config.Labels "%s"}} {{.State.Status}} {{.RestartCount}}'
    " {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}"
) % REVISION_LABEL
_GATEWAY_RECORD = "{{.Image}} {{.HostConfig.NetworkMode}} {{.State.Running}}"
# The gateway's settings, digested on Server 2: only the digest comes back, never a value.
_GATEWAY_SETTINGS = (
    "{{json .Config.Env}}{{json .Config.Cmd}}{{json .Config.Entrypoint}}{{json .Config.Labels}}"
    "{{json .HostConfig.Binds}}{{json .HostConfig.Mounts}}"
)


class _Refused(Exception):
    """A stage before the first move refused; its reason is fixed words."""


class _Late(Exception):
    """The deadline of the box or of the restore allowance passed."""


class _Clock:
    def __init__(self, seconds: float) -> None:
        self._end = time.monotonic() + seconds

    def left(self, limit: float) -> float:
        left = self._end - time.monotonic()
        if left <= 0:
            raise _Late()
        return min(limit, left)


def rehearse(
    image: str,
    pins: Pins,
    release_settings: Callable[[], Mapping[str, Any]],
    journey_settings: Callable[[Path], Mapping[str, str] | None],
) -> str | None:
    """Rehearse the built ``image`` of ``pins.new`` on the journeys stack; None when it passed or
    is switched off, else the refusal's fixed reason. ``release_settings`` gives the release
    settings over their defaults, ``journey_settings`` reads journeys/settings."""
    enabled = _enabled(release_settings)
    if enabled is None:
        return NOT_VALID_SETTING
    if not enabled:
        print(SKIPPED_LINE)
        return None
    root = get_default_hermes_root()
    target = _target(journey_settings, root / "journeys" / "settings")
    if target is None:
        return NO_RUNNER_SETTINGS
    try:
        new_id = _local_identity(image, pins.new)
    except Exception:  # its text could name a path: no text
        new_id = None
    if new_id is None:
        return NOT_SHIPPED
    lock = _lock(root / "journeys" / "run.lock")
    if isinstance(lock, str):
        return lock
    try:
        return _Rehearsal(*target, new_id, pins.new).run()
    finally:
        os.close(lock)  # the lock goes with its descriptor, on every way out


def _enabled(release_settings: Callable[[], Mapping[str, Any]]) -> bool | None:
    """The setting: True or False, or None when it cannot be read or is not a Boolean."""
    try:
        section = release_settings().get("owner_app", DEFAULT_CONFIG["release"]["owner_app"])
    except Exception:
        return None
    if not isinstance(section, Mapping):
        return None
    value = section.get(SETTING, DEFAULT_CONFIG["release"]["owner_app"][SETTING])
    return value if isinstance(value, bool) else None


def _target(
    journey_settings: Callable[[Path], Mapping[str, str] | None], path: Path
) -> tuple[str, str] | None:
    """The runner's ssh destination and the scripts folder on Server 2, by refresh_stack.sh's
    rules; None when the file is missing, breaks a rule or gives no usable value."""
    try:
        settings = journey_settings(path)
    except Exception:  # its message names a rule, never a value; and no value is shown
        return None
    if not settings:
        return None
    runner = settings.get("JOURNEY_RUNNER_SSH", "")
    scripts = settings.get("JOURNEY_S2_SCRIPTS_DIR") or DEFAULT_SCRIPTS_DIR
    while scripts.endswith("/") and scripts != "/":
        scripts = scripts[:-1]
    if not _SSH_RE.fullmatch(runner) or not _DIR_RE.fullmatch(scripts):
        return None
    return runner, scripts


def _local_identity(image: str, revision: str) -> str | None:
    """The built image's exact ID on Server 1, when it carries ``revision``."""
    status, out = _call(["docker", "image", "inspect", "--format", _IDENTITY, image], READ_SECONDS)
    found = _identity(out) if status == 0 else None
    return found[0] if found is not None and found[1] == revision else None


def _identity(out: bytes) -> tuple[str, str] | None:
    """An image's "<ID> <revision>" answer, or None when it is not one."""
    words = out.decode("ascii").split("\n")
    if len(words) != 2 or words[1] != "":
        return None
    parts = words[0].split(" ")
    if len(parts) != 2 or not _IMAGE_ID_RE.fullmatch(parts[0]) or not _COMMIT_RE.fullmatch(parts[1]):
        return None
    return parts[0], parts[1]


def _lock(path: Path) -> int | str:
    """The journeys run lock, held: its descriptor; or the refusal. No link is followed."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    except OSError:
        return LOCK_UNUSABLE
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a plain file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return LOCK_HELD
    except OSError:
        os.close(fd)
        return LOCK_UNUSABLE
    return fd


def _call(argv: list[str], timeout: float) -> tuple[int, bytes]:
    """One command with no input and its deadline: its exit status and standard output. Its
    standard error goes nowhere; the deadline raises subprocess.TimeoutExpired."""
    done = subprocess.run(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        timeout=timeout, check=False,
    )
    return done.returncode, done.stdout


def _pipe(producer: list[str], consumer: list[str], timeout: float) -> tuple[int, int]:
    """``producer``'s standard output as ``consumer``'s standard input, under one deadline: both
    exit statuses. At the deadline both are killed and subprocess.TimeoutExpired is raised."""
    end = time.monotonic() + timeout
    with subprocess.Popen(producer, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as first:
        try:
            with subprocess.Popen(
                consumer, stdin=first.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            ) as second:
                first.stdout.close()  # the consumer alone holds the stream now
                try:
                    received = second.wait(timeout=max(0.0, end - time.monotonic()))
                    produced = first.wait(timeout=max(0.0, end - time.monotonic()))
                except BaseException:
                    second.kill()
                    raise
        except BaseException:
            first.kill()
            raise
    return produced, received


def _last_line(out: bytes) -> str:
    lines = out.decode("ascii").rstrip("\n").split("\n")
    return lines[-1]


class _Rehearsal:
    """One rehearsal under the held lock, on the runner's Server 2 stack. It is also the part card
    6's readbacks read: R1-app, R3-app, R4-app and R6 of the stack app, then its exact image and
    the gateway."""

    def __init__(self, runner: str, scripts: str, new_id: str, new: str) -> None:
        self.runner, self.scripts, self.new_id, self.new = runner, scripts, new_id, new
        self.clock = _Clock(REHEARSAL_SECONDS)
        self.images: dict[str, str] = {}  # revision -> the exact image the stack app must run
        self.base = self.proxy = self.platform = self.browser = self.ca = ""
        self.gateway: dict[str, str] = {}

    def run(self) -> str | None:
        try:
            self._check(NOT_PROVED, self._layout)
            self._check(NO_ROOM, self._room)
            self._check(NOT_PROVED, self._baseline)
            print(STARTED_LINE.format(self.new, self.base))
            self._check(NOT_SHIPPED, self._ship)
            self._check(NOT_SHIPPED, self._candidate)
        except _Refused as refused:
            return str(refused)
        steps: list[str] = []
        try:
            for move in APP_MOVES:  # card 6: forward, back, forward, forward-repeat
                steps.append(move)
                revision = self.base if move == "back" else self.new
                self._converge(revision)
                _require(_read_back(self, revision, steps, [], _STACK_READBACKS, started=True))  # type: ignore[arg-type]
        except BaseException:
            print(MOVES_FAILED_LINE)
            return RESTORED if self._restore()[1] else UNCONFIRMED
        converged, proved = self._restore()
        if not (converged and proved):  # F6: a failed final restore refuses even when the prior image reads back
            return RESTORED if proved else UNCONFIRMED
        print(PASSED_LINE)
        return None

    @staticmethod
    def _check(reason: str, stage: Callable[[], bool]) -> None:
        try:
            held = stage()
        except Exception:  # a refused, failed, late or unreadable step: fixed words only
            held = False
        if not held:
            raise _Refused(reason)

    def _remote(self, command: str, limit: float) -> tuple[int, bytes]:
        return _call(["ssh", self.runner, command], self.clock.left(limit))

    def _stack_up(self, verb: str, *values: str) -> str:
        """``stack_up.sh <verb>`` in the scripts folder, each value quoted: all checked plain."""
        return f"cd '{self.scripts}' && ./stack_up.sh {verb}" + "".join(f" '{value}'" for value in values)

    # Stages before the first move.

    def _layout(self) -> bool:
        """stack_up.sh versions: the host and the ownership label (it refuses otherwise), and the
        five roles of the supported layout, the app and the browser on one CA."""
        status, out = self._remote(self._stack_up("versions"), READ_SECONDS)
        lines = out.decode("ascii").split("\n")
        if status != 0 or len(lines) != 6 or lines[5] != "":
            return False
        tags = []
        for role, line in zip(_ROLES, lines):
            name, _space, tag = line.partition(" ")
            if name != role or not _TAG_RE.fullmatch(tag):
                return False
            tags.append(tag)
        app, browser = _APP_TAG_RE.fullmatch(tags[1]), _APP_TAG_RE.fullmatch(tags[4])
        if app is None or browser is None or app.group(2) != browser.group(2):
            return False
        if tags[2] != tags[3] or not _COMMIT_RE.fullmatch(tags[3]):
            return False
        self.proxy, self.base, self.ca, self.platform, self.browser = tags[0], app.group(1), app.group(2), tags[3], browser.group(1)
        return True

    def _room(self) -> bool:
        """Rootless Docker and at least 20 GiB free in Docker's data folder."""
        status, out = self._remote("docker info --format '{{range .SecurityOptions}}{{println .}}{{end}}'", READ_SECONDS)
        if status != 0 or "name=rootless" not in out.decode("ascii").split("\n"):
            return False
        status, out = self._remote("docker info --format '{{.DockerRootDir}}'", READ_SECONDS)
        folder = out.decode("ascii").removesuffix("\n")
        if status != 0 or not _DIR_RE.fullmatch(folder):
            return False
        status, out = self._remote(f"df -Pk '{folder}'", READ_SECONDS)
        columns = _last_line(out).split()
        if status != 0 or len(columns) < 6 or not re.fullmatch(r"[0-9]+", columns[3]):
            return False
        return int(columns[3]) >= MIN_FREE_KIB

    def _baseline(self) -> bool:
        """Pin the stack app's exact image, reference and revision and its gateway's image,
        settings and namespace; then the baseline must read back."""
        app = self._app()
        if app["ref"] != f"{APP_CONTAINER}:{self.base}-{self.ca}" or app["label"] != self.base:
            return False
        self.images[self.base] = app["image"]
        image, mode, running = self._gateway_record()
        if mode != f"container:{app['id']}" or running != "true":
            return False
        self.gateway = {"image": image, "settings": self._gateway_settings()}
        return _read_back(self, self.base, [], [], _STACK_READBACKS).ok  # type: ignore[arg-type]

    def _ship(self) -> bool:
        """APP_NEW by its exact ID: shipped when Server 2 lacks it, then checked and tagged."""
        found = self._image(self.new_id)
        if found is None:
            produced, received = _pipe(
                ["docker", "save", self.new_id], ["ssh", self.runner, "docker load"], self.clock.left(LOAD_SECONDS)
            )
            if produced != 0 or received != 0:  # a stream that failed on either side is not published
                return False
            found = self._image(self.new_id)
        if found != (self.new_id, self.new):
            return False
        status, _out = self._remote(f"docker tag '{self.new_id}' 'raphael-journeys-app-base:{self.new}'", READ_SECONDS)
        return status == 0

    def _candidate(self) -> bool:
        """The stack's CA layer on APP_NEW, built by stack_up.sh, with the baseline's CA."""
        status, out = self._remote(self._stack_up("build app", self.new), BUILD_SECONDS)
        if status != 0 or _last_line(out) != f"stack_up: built app {self.new}-{self.ca}":
            return False
        found = self._image(f"{APP_CONTAINER}:{self.new}-{self.ca}")
        if found is None or found[1] != self.new:
            return False
        if self.new == self.base and found[0] != self.images[self.base]:
            return False  # the build moved the baseline's own tag: the prior image cannot come back by it
        self.images[self.new] = found[0]
        return True

    def _image(self, name: str) -> tuple[str, str] | None:
        """Server 2's image ``name``: its ID and revision, or None on Docker's own no-such-image
        answer; anything else raises."""
        status, out = self._remote(f"docker image inspect --format '{_IDENTITY}' '{name}' 2>&1", READ_SECONDS)
        if status == 0 and (found := _identity(out)) is not None:
            return found
        text = out.decode("ascii").removeprefix("\n").removeprefix("[]\n").removesuffix("\n")
        if status == 1 and text in (f"Error response from daemon: No such image: {name}", f"Error: No such image: {name}"):
            return None
        raise RuntimeError("unreadable image answer")

    # Moves and the restore.

    def _converge(self, revision: str) -> None:
        """The stack's converge with only the app revision changed; it applies the gateway's
        namespace rule. Anything but its success line raises."""
        status, out = self._remote(
            self._stack_up("converge", self.proxy, revision, self.platform, self.browser), CONVERGE_SECONDS
        )
        if status != 0 or _last_line(out) != "stack_up: the stack answers":
            raise RuntimeError("converge")

    def _restore(self) -> tuple[bool, bool]:
        """One converge back to the prior revision, under the restore allowance, then the proof:
        read back as card 6's restore is, once when the converge failed. Answers (converged, proved)."""
        self.clock = _Clock(RESTORE_SECONDS)
        try:
            self._converge(self.base)
        except BaseException:
            started = False
        else:
            started = True
        return started, _read_back(self, self.base, [], [], _STACK_READBACKS, started=started).ok  # type: ignore[arg-type]

    # Reads. Each answers False on any failure, as card 6's readbacks do.

    def _app(self) -> dict[str, str]:
        status, out = self._remote(
            f"docker inspect --type container --format {shlex.quote(_APP_RECORD)} {APP_CONTAINER}", READ_SECONDS
        )
        words = out.decode("ascii").removesuffix("\n").split(" ")
        if status != 0 or len(words) != 7 or not _CONTAINER_ID_RE.fullmatch(words[0]) or not _IMAGE_ID_RE.fullmatch(words[1]):
            raise RuntimeError("unreadable app record")
        return dict(zip(("id", "image", "ref", "label", "status", "restarts", "health"), words))

    def _gateway_record(self) -> tuple[str, str, str]:
        status, out = self._remote(
            f"docker inspect --type container --format '{_GATEWAY_RECORD}' {GATEWAY_CONTAINER}", READ_SECONDS
        )
        words = out.decode("ascii").removesuffix("\n").split(" ")
        if status != 0 or len(words) != 3 or not _IMAGE_ID_RE.fullmatch(words[0]):
            raise RuntimeError("unreadable gateway record")
        return words[0], words[1], words[2]

    def _gateway_settings(self) -> str:
        status, out = self._remote(
            f"docker inspect --type container --format '{_GATEWAY_SETTINGS}' {GATEWAY_CONTAINER} | sha256sum",
            READ_SECONDS,
        )
        found = _DIGEST_RE.fullmatch(out.decode("ascii").removesuffix("\n"))
        if status != 0 or found is None or found.group(1) == _EMPTY_DIGEST:
            raise RuntimeError("unreadable gateway settings")
        return found.group(1)

    def _probe(self, script: str) -> bool:
        status, _out = self._remote(f"docker exec {APP_CONTAINER} node -e {shlex.quote(script)}", PROBE_SECONDS)
        return status == 0

    def _reads(self, check: Callable[[], bool]) -> bool:
        try:
            return bool(check())
        except Exception:
            return False

    def revision_is(self, commit: str) -> bool:
        return self._reads(lambda: self._app()["label"] == commit)

    def running_unrestarted(self) -> bool:
        return self._reads(lambda: (lambda app: app["status"] == "running" and app["restarts"] == "0")(self._app()))

    def health_ok(self) -> bool:
        return self._reads(lambda: self._app()["health"] == "healthy" and self._probe(HEALTH_READ))

    def workspace_reads_ok(self) -> bool:
        return self._reads(lambda: self._probe(_WORKSPACE_READS))

    def image_is(self, commit: str) -> bool:
        """The stack app runs the exact image pinned for ``commit``: the candidate for APP_NEW,
        the prior image for the stack's own revision."""
        return self._reads(lambda: commit in self.images and self._app()["image"] == self.images[commit])

    def gateway_ok(self) -> bool:
        """The gateway runs its original image and settings in the current app's namespace."""

        def holds() -> bool:
            image, mode, running = self._gateway_record()
            return (
                image == self.gateway["image"] and running == "true"
                and mode == f"container:{self._app()['id']}"
                and self._gateway_settings() == self.gateway["settings"]
            )

        return self._reads(holds)


# Card 6's four checks, then the stack's own two.
_STACK_READBACKS: tuple[tuple[str, Callable[[Any, str], bool]], ...] = APP_READBACKS + (
    ("image", lambda stack, expected: stack.image_is(expected)),
    ("gateway", lambda stack, expected: stack.gateway_ok()),
)
