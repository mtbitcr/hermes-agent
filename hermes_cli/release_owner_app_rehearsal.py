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
versions proves the host and the stack's ownership label, and the five roles the layout; one read
proves each of the five there, made by stack_up.sh, running and healthy, and the app and the gateway
configured as stack_up.sh makes them (docker run --detach, or docker create on a first reset); the
staged stack-app.settings is proved usable to make the app again; docker info and df -Pk, fresh each
time, prove rootless Docker and 20 GiB free before the baseline, the load and the build. The running
stack app's exact image ID, reference and revision are pinned, with its gateway's image, settings
digest and namespace, and that baseline must read back before any write. APP_NEW, by its exact ID,
is shipped with docker save into ssh docker load only when Server 2 lacks it, then checked, tagged
as the stack's base and given the stack's CA layer by stack_up.sh build app; the candidate must
carry APP_NEW's revision and the baseline's CA. The moves are card 6's (`APP_MOVES`); each makes the
app and the gateway alone again, as stack_up.sh makes them, from the exact pinned images already on
Server 2, the gateway in the new app's namespace, and touches no other role and no free space
margin; each is read back with card 6's four checks (`APP_READBACKS`) plus the exact image and the
gateway, running and healthy, with card 6's readback budget. After forward-repeat, or after any
failure from the first move on, one such move returns the prior image under a restore allowance of
its own, and the same proof tells the prior state from an unconfirmed one; a write whose end is
unknown (its deadline, an interrupt, a signal, ssh's own failure) leaves it unconfirmed whatever the
proof reads. A failed rehearsal refuses production either way.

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

import yaml

from hermes_cli.config import _read_raw_config_impl, get_config_path
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.release_guards import Pins
from hermes_cli.release_host_actions import READBACK_TIMEOUT_SECONDS, _WORKSPACE_READS
from hermes_cli.release_owner_app_build import REVISION_LABEL
from hermes_cli.release_owner_app_host import HEALTH_READ
from hermes_cli.release_owner_app_runner import APP_MOVES, APP_READBACKS
from hermes_cli.release_runner import _read_back, _require
from hermes_constants import get_default_hermes_root
from utils import _fast_yaml_loader

SETTING = "rehearse_on_journeys"
DEFAULT_SCRIPTS_DIR = "/home/raphael-runner/raphael-journeys"
APP_CONTAINER, GATEWAY_CONTAINER = "raphael-journeys-app", "raphael-journeys-gateway"
MIN_FREE_KIB = 20 * 1024 * 1024  # 20 GiB, the Server 2 Docker guard of stack_up.sh
# Deadlines: the rehearsal's box up to its last forward readback, each command's own limit within
# it, and the restore's allowance of its own, its move and its proof.
REHEARSAL_SECONDS = 2700
RESTORE_SECONDS = 900
READ_SECONDS = 60
LOAD_SECONDS = 1800
BUILD_SECONDS = 1200
MOVE_SECONDS = 600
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
_EMPTY_DIGEST = "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b"  # docker gave nothing
_ROLES = ("proxy", "app", "dashboard", "gateway", "browser")
_IDENTITY = '{{.Id}} {{index .Config.Labels "%s"}}' % REVISION_LABEL
_APP_RECORD = (
    '{{.Id}} {{.Image}} {{.Config.Image}} {{index .Config.Labels "%s"}} {{.State.Status}} {{.RestartCount}}'
    " {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}"
) % REVISION_LABEL
_GATEWAY_RECORD = (  # with its own health (round 3 finding F-3): a running gateway can be unhealthy
    "{{.Image}} {{.HostConfig.NetworkMode}} {{.State.Running}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}"
)
# Read only, before any write (review finding B): each of the five roles is there, made by stack_up.sh,
# running and healthy, as the stack's own answer requires; and the app and the gateway are configured
# as stack_up.sh makes them, which is how a move and the restore make them again. No value is read.
_ROLE_STATE = (
    '{{.Name}} {{if eq (index .Config.Labels "raphael-journeys.made-by") "stack_up"}}owned{{else}}foreign{{end}}'
    " {{.State.Running}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}"
)
_GATEWAY_CHECK = "curl --silent --fail --max-time 5 127.0.0.1:8642/health > /dev/null"
_MADE = '{{.Names}} {{.ID}} {{if eq (.Label "raphael-journeys.made-by") "stack_up"}}owned{{else}}foreign{{end}}'
_MOVED = "rehearsal: moved"
# Round 3 finding F-1: the staged stack-app.settings that every move and the restore hand to docker,
# proved on Server 2 before any load, tag or build, read only and with stack_up.sh's own rules
# (guard_settings): there and readable, NAME=value lines (blank and # lines skipped) of the owner app's
# names on the template, each once, the proxy's own issuer present, token files under the token folder;
# then stack_up.sh's own token test (tokens_ready), run in the running app, which has the token volume
# mounted, the file through --env-file: every token file is there and not empty. It makes no container,
# not even a throw-away helper (review 3, finding 2). Last, the file's settings must be the running
# app's own (review 3, finding 1): compared on Server 2 as digests, and the digest alone is printed,
# then pinned. Each producer's status decides; no value is printed or put on a command line.
_APP_NAMES = r"""k=$(sed -n '/^\[env raphael-journeys-app\]$/,/^\[/p' stack.env.template) || exit 6
test -n "$k" || exit 6
"""
# Review 3, finding 1: the settings as docker hands them to the app, a digest of their sorted lines,
# blank and # lines skipped: of the staged file (``<file>``; a NUL refuses, as a shell's read drops
# it), and of the running app's config for the template's app names (``k``), the image's own others
# left out. A name on one side only differs. Review 4: each producer's own status decides, none hidden
# by a pipe or by test: the filter's bytes are kept (a dot keeps their last newlines), then counted.
_SETTINGS_DIGEST = (
    r"""f=$(LC_ALL=C sed -e '/^#/d' -e '/^[[:space:]]*$/d' <file>) && z=$(tr -d '\000' < <file> && echo .)"""
    r""" && c=$(printf '%s' "${z%.}" | wc -c) && b=$(wc -c < <file>) && test "$c" -eq "$b" && f=$(printf '%s\n' "$f" | LC_ALL=C sort)"""
    r""" && h=$(printf '%s\n' "$f" | sha256sum)"""
)
_APP_SETTINGS = r"""e=$(docker inspect --type container --format '{{range .Config.Env}}{{println .}}{{end}}' raphael-journeys-app) || exit 15
r=$(printf '%s\n' "$e" | while IFS= read -r l; do
  n=${l%%=*}
  case $k in "$n" | "$n"[[:space:]]* | *[[:space:]]"$n" | *[[:space:]]"$n"[[:space:]]*) printf '%s\n' "$l" ;; esac
done | LC_ALL=C sort) || exit 15
g=$(printf '%s\n' "$r" | sha256sum) || exit 15
"""
_APP_SETTINGS_READ = "cd '<scripts>' || exit 3\n" + _APP_NAMES + _APP_SETTINGS + 'echo "$g"'
_STAGED_LINE = "rehearsal: staged"
_STAGED = r"""cd '<scripts>' || exit 3
test -f stack-app.settings && test -r stack-app.settings || exit 4
i=$(sed -n 's/^ISSUER = "\(.*\)"$/\1/p' synthetic_proxy.py) || exit 5
test -n "$i" || exit 5
""" + _APP_NAMES + r"""s=' ' t=''
while IFS= read -r l || test -n "$l"; do
  case $l in *[![:space:]]*) ;; *) continue ;; esac
  case $l in '#'*) continue ;; esac
  n=${l%%=*} v=${l#*=}
  test "$n" != "$l" || exit 7
  case $n in '' | [!A-Za-z_]* | *[!A-Za-z0-9_]*) exit 7 ;; esac
  case $k in "$n" | "$n"[[:space:]]* | *[[:space:]]"$n" | *[[:space:]]"$n"[[:space:]]*) ;; *) exit 8 ;; esac
  case $s in *" $n "*) exit 9 ;; esac
  s="$s$n "
  case $n in
    RAPHAEL_ACCESS_ISSUER) test "$v" = "$i" || exit 10 ;;
    HERMES_*_TOKEN_FILE) case $v in /var/lib/raphael-tokens/*) t="$t test -s \"\$$n\" &&" ;; *) exit 11 ;; esac ;;
  esac
done < stack-app.settings
case $s in *' RAPHAEL_ACCESS_ISSUER '*) ;; *) exit 12 ;; esac
docker exec --env-file stack-app.settings raphael-journeys-app sh -c "$t true" > /dev/null 2>&1 || exit 13
""" + _SETTINGS_DIGEST.replace("<file>", "stack-app.settings") + " || exit 14\n" + _APP_SETTINGS + r"""test "$g" = "$h" || exit 16
echo "$h"
echo 'rehearsal: staged'"""
_MOUNTS = "{{range .HostConfig.Mounts}}{{.Type}}:{{.Source}}:{{.Target}}:{{.ReadOnly}};{{end}}"
_APP_FORM = (
    '{{.HostConfig.NetworkMode}} {{len .NetworkSettings.Networks}} {{with index .NetworkSettings.Networks "raphael-journeys-net"}}'
    '{{range .Aliases}}{{if eq . "workspace"}}workspace{{end}}{{end}}{{end}} ' + _MOUNTS
    + " {{.HostConfig.RestartPolicy.Name}} {{.Config.AttachStdout}} {{.Config.AttachStderr}}"
)
_APP_FORMED = "raphael-journeys-net 1 workspace volume:raphael-journeys-tokens:/var/lib/raphael-tokens:false; unless-stopped {attach}"
_GATEWAY_FORM = (
    '{{.Config.Image}}|{{join .Config.Cmd " "}}|{{with .Config.Healthcheck}}{{join .Test " "}} {{.Interval}}'
    " {{.Timeout}} {{.StartPeriod}} {{.Retries}}{{end}}|" + _MOUNTS + "|{{.HostConfig.RestartPolicy.Name}}"
    ' {{.Config.AttachStdout}} {{.Config.AttachStderr}} {{range .Config.Env}}{{if eq . "HERMES_HOME=/opt/data"}}home{{end}}{{end}}'
)
_GATEWAY_FORMED = (
    "raphael-journeys-platform:{platform}|gateway run|CMD-SHELL " + _GATEWAY_CHECK
    + " 5s 10s 20s 3|volume:raphael-journeys-home:/opt/data:false;|unless-stopped {attach} home"
)
# The two ways stack_up.sh makes a container (round 3 finding F-2), told by its attached outputs:
# docker run --detach (attached: no), or docker create on a first reset whose token files are missing,
# which attaches standard output and error, and a later reset starts that same container.
_ATTACHED = {"false false": False, "true true": True}
# The gateway's effective settings, digested on Server 2 once their inspect itself succeeded: only
# the digest comes back, never a value. Left out: the network mode, the namespace proved apart, and
# the host name the gateway takes from that namespace (review finding E).
_GATEWAY_SETTINGS = "{{json .Config}} {{json .HostConfig}}"
_GATEWAY_VOLATILE = """sed -e 's/"Hostname":"[^"]*"//' -e 's/"NetworkMode":"[^"]*"//'"""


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


def release_settings() -> Mapping[str, Any]:
    """The ``release`` settings of the root config.yaml as written, for the gate: the existing
    reader of that file in its strict mode, which reads the file itself and logs nothing. A
    missing file or key is absent, so its default applies; a file that cannot be read or parsed, a
    root or a ``release`` that is not a mapping raises. The permissive release reader would turn
    those into the defaults and print the parse error's text (review finding A). The parse keeps
    only the last definition of a key, so the text the strict read parsed, the same before and
    after it, must define each key of the gate's path once (review 3, finding 4)."""
    text = _config_text()
    release = _read_raw_config_impl(want_deepcopy=True, strict=True).get("release", {})
    if not isinstance(release, Mapping):
        raise TypeError("release is not a mapping")
    if _config_text() != text or _defined_twice(text):
        raise ValueError("config.yaml changed while read or defines a key of the gate's path twice")
    return release


def _config_text() -> str:
    """config.yaml's text, decoded as the strict read decodes it; a missing file is empty there too."""
    try:
        with open(get_config_path(), encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def _defined_twice(text: str) -> bool:
    """Whether a mapping on the gate's path, as the strict read's parser composes ``text``, holds
    more than one definition of its key (release, then owner_app, then the setting)."""
    node = yaml.compose(text, Loader=_fast_yaml_loader)
    for key in ("release", "owner_app", SETTING):
        found = _definitions(node, key, set()) if isinstance(node, yaml.MappingNode) else []
        if len(found) != 1:
            return len(found) > 1
        node = found[0]
    return False


def _definitions(mapping: yaml.MappingNode, key: str, seen: set[int]) -> list[yaml.Node]:
    """The value node of each definition of ``key`` in ``mapping``, a key that ``<<`` merges in
    counting; each merged mapping is visited once, so an alias cannot loop."""
    seen.add(id(mapping))
    found = []
    for name, value in mapping.value:
        if name.tag == "tag:yaml.org,2002:merge":
            for source in value.value if isinstance(value, yaml.SequenceNode) else [value]:
                if isinstance(source, yaml.MappingNode) and id(source) not in seen:
                    found += _definitions(source, key, seen)
        elif name.tag == "tag:yaml.org,2002:str" and name.value == key:
            found.append(value)
    return found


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
        self.base = self.platform = self.ca = ""
        self.gateway: dict[str, str] = {}
        self.created: dict[str, bool] = {}  # container -> made by docker create (round 3 finding F-2)
        self.unsettled = False  # a write whose end on Server 2 is unknown (review finding F)
        self.settings = ""  # the digest of the settings the staged check proved, pinned (review 3, finding 1)

    def run(self) -> str | None:
        try:
            self._check(NOT_PROVED, self._layout)
            self._check(NOT_PROVED, self._roles)
            self._check(NO_ROOM, self._room)
            self._check(NOT_PROVED, self._baseline)
            self._check(NOT_PROVED, self._staged)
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
                self._move(revision)
                _require(_read_back(self, revision, steps, [], _STACK_READBACKS, started=True))  # type: ignore[arg-type]
        except BaseException:
            print(MOVES_FAILED_LINE)
            return RESTORED if self._restore()[1] and not self.unsettled else UNCONFIRMED
        moved, proved = self._restore()
        proved = proved and not self.unsettled  # a write of unknown end can still change what was proved
        if not (moved and proved):  # F6: a failed final restore refuses even when the prior image reads back
            return RESTORED if proved else UNCONFIRMED
        print(PASSED_LINE)
        return None

    @staticmethod
    def _check(reason: str, stage: Callable[[], bool]) -> None:
        try:
            held = stage()
        except _Refused:  # a gate inside the stage refused in its own words
            raise
        except Exception:  # a refused, failed, late or unreadable step: fixed words only
            held = False
        if not held:
            raise _Refused(reason)

    def _remote(self, command: str, limit: float) -> tuple[int, bytes]:
        return _call(["ssh", self.runner, command], self.clock.left(limit))

    def _write(self, command: str, limit: float) -> tuple[int, bytes]:
        """A step that changes the stack. Only the command's own exit status tells that it ended: at
        its deadline, on an interrupt, on ssh's own failure (255) or on a signal to the local ssh
        client (a negative status, round 3 finding F-7) it may still run or apply later, so the
        stack stays unconfirmed whatever a later proof reads (review finding F)."""
        timeout = self.clock.left(limit)  # late here: nothing was sent
        try:
            status, out = _call(["ssh", self.runner, command], timeout)
        except BaseException:
            self.unsettled = True
            raise
        if status == 255 or status < 0:
            self.unsettled = True
        return status, out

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
            if name != role or not _TAG_RE.fullmatch(tag) or tag == "none":  # none: the script found no container
                return False
            tags.append(tag)
        app, browser = _APP_TAG_RE.fullmatch(tags[1]), _APP_TAG_RE.fullmatch(tags[4])
        if app is None or browser is None or app.group(2) != browser.group(2):
            return False
        if tags[2] != tags[3] or not _COMMIT_RE.fullmatch(tags[3]):
            return False
        self.base, self.ca, self.platform = app.group(1), app.group(2), tags[3]
        return True

    def _roles(self) -> bool:
        """The five roles, which versions does not tell apart from a stopped or unhealthy one: each is
        there, made by stack_up.sh, running and healthy, read in one command (review finding B)."""
        names = [f"raphael-journeys-{role}" for role in _ROLES]
        status, out = self._remote(
            f"docker inspect --type container --format {shlex.quote(_ROLE_STATE)} {' '.join(names)}", READ_SECONDS
        )
        return status == 0 and out.decode("ascii") == "".join(f"/{name} owned true healthy\n" for name in names)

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
        image, mode, running, health = self._gateway_record()
        if mode != f"container:{app['id']}" or running != "true" or health != "healthy":
            return False
        # Review finding B: the two are configured as they are made again, and their references name
        # the exact images they run, so the restore can bring both back as they were.
        status, out = self._remote(
            f"docker inspect --type container --format {shlex.quote(_APP_FORM)} {APP_CONTAINER}"
            f" && docker inspect --type container --format {shlex.quote(_GATEWAY_FORM)} {GATEWAY_CONTAINER}"
            f" && docker image inspect --format '{{{{.Id}}}}' 'raphael-journeys-platform:{self.platform}'",
            READ_SECONDS,
        )
        lines = out.decode("ascii").split("\n")
        if status != 0 or len(lines) != 4 or lines[2:] != [image, ""]:
            return False
        for name, line, formed in ((APP_CONTAINER, lines[0], _APP_FORMED), (GATEWAY_CONTAINER, lines[1], _GATEWAY_FORMED)):
            shapes = [made for attach, made in _ATTACHED.items() if line == formed.format(platform=self.platform, attach=attach)]
            if len(shapes) != 1:
                return False
            self.created[name] = shapes[0]
        if self._image(app["ref"]) != (app["image"], self.base):
            return False
        self.gateway = {"image": image, "settings": self._gateway_settings()}
        return _read_back(self, self.base, [], [], _STACK_READBACKS).ok  # type: ignore[arg-type]

    def _staged(self) -> bool:
        """The staged stack-app.settings is usable to make the app again and gives the running app's
        own settings (``_STAGED``); their digest is pinned for the moves and the restore (review 3,
        finding 1)."""
        status, out = self._remote(_STAGED.replace("<scripts>", self.scripts), READ_SECONDS)
        found = re.fullmatch(rf"([0-9a-f]{{64}})  -\n{_STAGED_LINE}\n", out.decode("ascii"))
        if status != 0 or found is None:
            return False
        self.settings = found.group(1)
        return True

    def _ship(self) -> bool:
        """APP_NEW by its exact ID: shipped when Server 2 lacks it, after a fresh capacity check
        (round 3 finding F-4), then checked and tagged."""
        found = self._image(self.new_id)
        if found is None:
            self._check(NO_ROOM, self._room)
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
        """The stack's CA layer on APP_NEW, built by stack_up.sh, with the baseline's CA, after a
        fresh capacity check of its own (round 3 finding F-4): the script's guard drops df's status."""
        self._check(NO_ROOM, self._room)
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

    # Moves and the restore: the app and the gateway alone, never a converge of the stack (review
    # findings C and D).

    def _made(self) -> dict[str, str]:
        """The app's and the gateway's containers: the ID of each one stack_up.sh made, or "" for
        none. A foreign, doubled or unreadable one raises: no write follows."""
        status, out = self._remote(f"docker ps --all --no-trunc --format {shlex.quote(_MADE)}", READ_SECONDS)
        if status != 0:
            raise RuntimeError("unreadable containers")
        found = {APP_CONTAINER: "", GATEWAY_CONTAINER: ""}
        for line in out.decode("ascii").splitlines():
            name, _space, rest = line.partition(" ")
            if name in found:
                owned = re.fullmatch(r"([0-9a-f]{64}) owned", rest)
                if owned is None or found[name]:
                    raise RuntimeError("a container not made by stack_up.sh")
                found[name] = owned.group(1)
        return found

    def _move(self, revision: str) -> None:
        """The app at ``revision`` and the gateway made again as stack_up.sh makes them, the gateway
        in the new app's namespace; no other role is read or written, nothing is built or pulled
        and the free space is not looked at. One command: it writes nothing unless both inspects
        succeed and both references still name the pinned images and the staged file still gives
        the pinned settings (review 3, finding 1), and removes only the two containers just read,
        by their IDs.
        Anything but its success line raises."""
        found = self._made()
        app_ref, platform_ref = f"{APP_CONTAINER}:{revision}-{self.ca}", f"raphael-journeys-platform:{self.platform}"
        flags = "--pull never --label raphael-journeys.made-by=stack_up --restart unless-stopped"
        # Each made again as stack_up.sh made it (round 3 finding F-2), its new ID checked before use:
        # docker run --detach, or docker create then docker start of that same ID.
        made, start = {}, {}
        for name, value in ((APP_CONTAINER, "n"), (GATEWAY_CONTAINER, "g")):
            made[name] = f"docker create {flags}" if self.created[name] else f"docker run --detach {flags}"
            start[name] = (f""" && test "${{#{value}}}" -eq 64 && case ${value} in *[!0-9a-f]*) false ;; esac"""
                           + (f""" && docker start "${value}" > /dev/null""" if self.created[name] else ""))
        status, out = self._write(
            f"""a=$(docker image inspect --format '{{{{.Id}}}}' '{app_ref}') && test "$a" = '{self.images[revision]}'"""
            f""" && p=$(docker image inspect --format '{{{{.Id}}}}' '{platform_ref}') && test "$p" = '{self.gateway["image"]}'"""
            + " && " + _SETTINGS_DIGEST.replace("<file>", f"'{self.scripts}/stack-app.settings'")
            + f""" && test "$h" = '{self.settings}  -'"""
            + "".join(f" && docker rm --force {found[name]} > /dev/null" for name in (GATEWAY_CONTAINER, APP_CONTAINER) if found[name])
            + f" && n=$({made[APP_CONTAINER]} --name {APP_CONTAINER} --network raphael-journeys-net --network-alias workspace"
            " --mount type=volume,source=raphael-journeys-tokens,target=/var/lib/raphael-tokens"
            f" --env-file '{self.scripts}/stack-app.settings' '{app_ref}')" + start[APP_CONTAINER]
            + f""" && g=$({made[GATEWAY_CONTAINER]} --name {GATEWAY_CONTAINER} --network "container:$n" """
            "--mount type=volume,source=raphael-journeys-home,target=/opt/data --env HERMES_HOME=/opt/data"
            f" --health-cmd {shlex.quote(_GATEWAY_CHECK)} --health-interval 5s --health-timeout 10s --health-retries 3"
            f" --health-start-period 20s '{platform_ref}' gateway run)" + start[GATEWAY_CONTAINER] + f" && echo '{_MOVED}'",
            MOVE_SECONDS,
        )
        if status != 0 or _last_line(out) != _MOVED:
            raise RuntimeError("move")

    def _restore(self) -> tuple[bool, bool]:
        """One move back to the prior revision, from the prior image and the gateway's, both pinned
        and present, under the restore allowance; then the proof: read back as card 6's restore is,
        once when the move failed, with the app's settings the pinned ones (review 3, finding 1).
        Answers (moved, proved)."""
        self.clock = _Clock(RESTORE_SECONDS)
        try:
            self._move(self.base)
        except BaseException:
            started = False
        else:
            started = True
        return started, _read_back(self, self.base, [], [], _RESTORE_READBACKS, started=started).ok  # type: ignore[arg-type]

    # Reads. Each answers False on any failure, as card 6's readbacks do.

    def _app(self) -> dict[str, str]:
        status, out = self._remote(
            f"docker inspect --type container --format {shlex.quote(_APP_RECORD)} {APP_CONTAINER}", READ_SECONDS
        )
        words = out.decode("ascii").removesuffix("\n").split(" ")
        if status != 0 or len(words) != 7 or not _CONTAINER_ID_RE.fullmatch(words[0]) or not _IMAGE_ID_RE.fullmatch(words[1]):
            raise RuntimeError("unreadable app record")
        return dict(zip(("id", "image", "ref", "label", "status", "restarts", "health"), words))

    def _gateway_record(self) -> tuple[str, str, str, str]:
        status, out = self._remote(
            f"docker inspect --type container --format '{_GATEWAY_RECORD}' {GATEWAY_CONTAINER}", READ_SECONDS
        )
        words = out.decode("ascii").removesuffix("\n").split(" ")
        if status != 0 or len(words) != 4 or not _IMAGE_ID_RE.fullmatch(words[0]):
            raise RuntimeError("unreadable gateway record")
        return words[0], words[1], words[2], words[3]

    def _gateway_settings(self) -> str:
        # Every producer's own status decides and its value is checked before the next step uses
        # it (round 3 finding F-6): the inspect, then the normalization, then the hash.
        status, out = self._remote(
            f"s=$(docker inspect --type container --format '{_GATEWAY_SETTINGS}' {GATEWAY_CONTAINER}) || exit 3"
            f"""; case "$s" in '{{'*'}} {{'*'}}') ;; *) exit 4;; esac"""
            f"""; t=$(printf '%s\\n' "$s" | {_GATEWAY_VOLATILE}) || exit 5"""
            f"""; case "$t" in '{{'*'}} {{'*'}}') ;; *) exit 6;; esac; printf '%s\\n' "$t" | sha256sum""",
            READ_SECONDS,
        )
        found = _DIGEST_RE.fullmatch(out.decode("ascii").removesuffix("\n"))
        if status != 0 or found is None or found.group(1) == _EMPTY_DIGEST:
            raise RuntimeError("unreadable gateway settings")
        return found.group(1)

    def _app_settings(self) -> str:
        """The digest of the running app's settings of the template's app names (``_APP_SETTINGS``);
        no value leaves Server 2 (review 3, finding 1)."""
        status, out = self._remote(_APP_SETTINGS_READ.replace("<scripts>", self.scripts), READ_SECONDS)
        found = _DIGEST_RE.fullmatch(out.decode("ascii").removesuffix("\n"))
        if status != 0 or found is None:
            raise RuntimeError("unreadable app settings")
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

    def _app_as_proved(self, commit: str) -> dict[str, str]:
        """The app record read now, which must still show what R1-app, R3-app and R4-app proved:
        ``commit``'s revision, running, no restart and healthy. A restart after the active probes
        fails the checks that use it (review 3, finding 3)."""
        app = self._app()
        if (app["label"], app["status"], app["restarts"], app["health"]) != (commit, "running", "0", "healthy"):
            raise RuntimeError("the app record contradicts the probes")
        return app

    def image_is(self, commit: str) -> bool:
        """The stack app runs the exact image pinned for ``commit``: the candidate for APP_NEW,
        the prior image for the stack's own revision."""
        return self._reads(lambda: commit in self.images and self._app_as_proved(commit)["image"] == self.images[commit])

    def gateway_ok(self, commit: str) -> bool:
        """The gateway runs, healthy, its original image and settings in the namespace of the
        current app, whose record proves ``commit`` as the image check's does."""

        def holds() -> bool:
            image, mode, running, health = self._gateway_record()
            return (
                image == self.gateway["image"] and running == "true" and health == "healthy"
                and mode == f"container:{self._app_as_proved(commit)['id']}"
                and self._gateway_settings() == self.gateway["settings"]
            )

        return self._reads(holds)

    def settings_pinned(self) -> bool:
        """The app runs with the settings the staged check proved and pinned (review 3, finding 1)."""
        return self._reads(lambda: self._app_settings() == self.settings)


# Card 6's four checks, then the stack's own two.
_STACK_READBACKS: tuple[tuple[str, Callable[[Any, str], bool]], ...] = APP_READBACKS + (
    ("image", lambda stack, expected: stack.image_is(expected)),
    ("gateway", lambda stack, expected: stack.gateway_ok(expected)),
)
# The restore's proof also needs the restored app's settings to be the pinned ones (review 3, finding 1).
_RESTORE_READBACKS: tuple[tuple[str, Callable[[Any, str], bool]], ...] = _STACK_READBACKS + (
    ("settings", lambda stack, _expected: stack.settings_pinned()),
)
