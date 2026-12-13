#!/usr/bin/env python3
"""Script-only hourly cron job: clean up both servers and print one plain report, or nothing.

It adds no cleanup of its own. It composes the Server 1 cleanup of finished-card worktrees, the two
room readers (G8 on Server 1, Docker on Server 2) and one bounded call to the Server 2 build-cache
prune, and takes no argument. The report holds only fixed text, counts and sizes: never a path, card
id, token, command or raw output.

HERMES_HOME must be set to an absolute path, the same one the scheduler and the journeys launcher are given, and it
must be the root home that a release gives the journeys launcher (`get_default_hermes_root()`). After a release the
journeys start in the root home, also when the release was given the home of a named profile, so a profile's home is
not shared with that launcher: a job working in `<root>/profiles/<name>` takes another run lock than the journeys
hold and excludes none of them. The owner gives the scheduler, the release and the journeys launcher the same explicit
absolute root home. A release run with another HERMES_HOME than the job's is not visible to the job. The launchers
read the value as written, while the platform helper trims it: if the two folders differ, or the home is not the root
home, the job prints one fixed line and does nothing; it never falls back to the trimmed folder. It prints the same
line for a relative HERMES_HOME: the scheduler, the wrapper after its `cd` and the journeys service each read a
relative path from another working directory, so it is another folder for each of them and a lock taken in it excludes
none of the others. The job never turns such a path into an absolute one. With HERMES_HOME unset or empty the default
home hangs under HOME, and the scheduler may replace HOME for its child (real-home mode, HERMES_REAL_HOME) while the
journeys launcher keeps its own HOME. The job cannot prove that the default is the journeys home, so it prints the
same line for it too.

The owner installs the wrapper that the scheduler runs, after the release (this card installs nothing
and changes no scheduler). It is two lines:

    cd <released checkout>
    exec <that checkout's python environment>/bin/python -B cron/scripts/server_cleanup.py

-B is required. Start-up imports of the interpreter (the `_virtualenv` module that a uv or virtualenv
environment loads from a .pth file) write bytecode into the environment before any line of this script
runs, and nothing in this script can stop that.
"""

from __future__ import annotations

import contextlib
import decimal
import fcntl
import io
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Union

# No import from here on may write a .pyc, lazy imports included, even if a wrapper omits -B: the checkout can sit in
# the home a release is snapshotting. Interpreter start-up has run already; only -B covers it (see the docstring).
sys.dont_write_bytecode = True

from hermes_cli.server_cleanup_worktrees import CleanupResult, remove_finished_worktrees  # noqa: E402
from hermes_constants import get_default_hermes_root, get_hermes_home  # noqa: E402

if TYPE_CHECKING:
    from hermes_cli.server_cleanup_room import RoomMargin

USAGE = "usage: server_cleanup.py (takes no arguments)\n"
LOCK_LINE = "Server cleanup did not run: its job lock could not be opened or taken. No cleanup was done."
HOME_LINE = (
    "Server cleanup did not run: the platform home folder is not the same for the cleanup and for the journeys "
    "launcher. No cleanup was done."
)
STATE_LINE = "Report state could not be read or saved; a short-room warning may repeat."
UNKNOWN_TEXT = "The Server 2 cleanup result is unknown; changes are possible."

PRUNE_SECONDS = 600
REPEAT_SECONDS = 24 * 60 * 60
_STATE_MAX_BYTES = 1024
_TARGETS = ("g8", "docker")

# The route rules of the journeys scripts (run_once.sh): the same alias and directory shapes.
_SSH_ALIAS = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")
_SCRIPTS_DIR = re.compile(r"/[A-Za-z0-9_./-]+")
_DEFAULT_SCRIPTS_DIR = "/home/raphael-runner/raphael-journeys"

# Exactly what prune_build_cache.sh prints on success (KiB as decimal digits without leading zeros, of any length)
# and on a refusal.
_NUMBER = r"(0|[1-9][0-9]*|unreadable)"
_PRUNE_REPLY = re.compile(rf"before: {_NUMBER}\nafter: {_NUMBER}\nroom (ok|short)\n", re.ASCII)
_PRUNE_REFUSALS = {
    f"prune_build_cache: {reason}; nothing was changed\n": reason
    for reason in (
        "docker does not answer",
        "the runner's Docker is not rootless",
        "a build machine is running",
        "the platform build lock is held or cannot be taken",
    )
}

_ORDINARY_KEEPS = frozenset(
    {"unknown card", "not finished", "not delivered", "run open", "card status changed", "name is not a card id"}
)
_KEPT_LINES = {
    "unsaved": "Kept with unsaved changes: {n} (kept so that no work is lost).",
    "ordinary": "Kept as not eligible for removal: {n}.",
    "unreadable": "Kept because its state could not be read: {n}.",
    "failed": "Kept because its removal failed: {n}.",
    "other": "Kept for a reason this report does not list: {n}.",
}
_REFUSED_LINES = {
    "symlink": "Refused because it is a symbolic link: {n}.",
    "checkout": "Refused because it is the platform checkout itself: {n}.",
    "not_linked": "Refused because it is not a linked worktree of the platform checkout: {n}.",
    "gone": "Refused because the folder no longer exists: {n}.",
    "list_unreadable": "Refused because the worktree list could not be read: {n}.",
    "board_unreadable": "Refused because a board could not be read: {n}.",
    "card_changed": "Refused because a card changed during the call: {n}.",
    "list_changed": "Refused because the worktree list changed during the call: {n}.",
    "tree_changed": "Refused because a tree changed during the call: {n}.",
    "boards_changed": "Refused because the board list changed during the call: {n}.",
    "other": "Refused for a reason this report does not list: {n}.",
}
_REFUSED_PREFIXES = (
    ("worktree list cannot be read", "list_unreadable"),
    ("board cannot be read", "board_unreadable"),
    ("card changed during the call", "card_changed"),
    ("worktree list changed during the call", "list_changed"),
    ("tree changed during the call", "tree_changed"),
    ("board list changed during the call", "boards_changed"),
)
_REFUSED_EXACT = {
    "is a symbolic link": "symlink",
    "is the checkout itself": "checkout",
    "not a linked worktree of the platform checkout": "not_linked",
    "folder no longer exists": "gone",
}


@dataclass(frozen=True)
class Prune:
    """What the Server 2 prune step came to. `before` and `after` are KiB as canonical decimal text, None when
    unreadable: a reading can have more digits than an int converts to or from text."""

    kind: str  # done, failed, timeout, malformed, refused, no_route, held, lock_error
    before: Optional[str] = None
    after: Optional[str] = None
    reason: str = ""

    @property
    def net_kib(self) -> Optional[decimal.Decimal]:
        if self.kind == "done" and self.before is not None and self.after is not None:
            with _exact(max(len(self.before), len(self.after))):
                return decimal.Decimal(self.after) - decimal.Decimal(self.before)
        return None


def _try_lock(path: Path, *, parents: bool) -> tuple[Optional[int], str]:
    """Take a lock without waiting: (fd, "held"), (None, "busy") on contention, (None, "error") otherwise."""
    fd = None
    try:
        if parents:
            path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd, "held"
    except BlockingIOError:
        status = "busy"
    except OSError:
        status = "error"
    if fd is not None:
        os.close(fd)
    return None, status


def _do_nothing(*args, **kwargs) -> None:
    return None


@contextlib.contextmanager
def _read_only_start():
    """Quiet, with the platform config's home setup and config backup switched off while it loads."""
    from hermes_cli import config_backups, config_home

    kept = (config_home.initialize_home, config_backups.backup_config)
    config_home.initialize_home = config_backups.backup_config = _do_nothing
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        config_home.initialize_home, config_backups.backup_config = kept


# Importing either module loads the platform config, which sets up the home, so only inside the window.
def _release():
    with _read_only_start():
        from hermes_cli import release_cmd
    return release_cmd


def _room():
    with _read_only_start():
        from hermes_cli import server_cleanup_room
    return server_cleanup_room


def g8_margin(reader) -> RoomMargin:
    with _read_only_start():
        return _room().g8_margin(reader)


def docker_margin(run) -> RoomMargin:
    with _read_only_start():
        return _room().docker_margin(run)


def _g8_reader():
    """The release's own read-only host reader, built the way the release builds it; None if it cannot be."""
    try:
        with _read_only_start():
            release = _release()
            found = release._root_settings()
            if isinstance(found, int):
                return None
            root, settings = found
            return release._adapters(root, settings, "")[0]
    except Exception:
        return None


def _runner_route(home: Path) -> Optional[tuple[str, str]]:
    """The runner's ssh alias and scripts directory from the journeys settings, or None if not usable."""
    try:
        with _read_only_start():
            values = _release()._journey_settings(home / "journeys" / "settings")
    except Exception:
        return None
    if not values:
        return None
    alias = values.get("JOURNEY_RUNNER_SSH", "")
    if _SSH_ALIAS.fullmatch(alias) is None:
        return None
    given = values.get("JOURNEY_S2_SCRIPTS_DIR", "")
    directory = _DEFAULT_SCRIPTS_DIR if given == "" else given.rstrip("/")
    if _SCRIPTS_DIR.fullmatch(directory) is None:
        return None
    return alias, directory


def _ssh(alias: str, command: str, timeout: float) -> subprocess.CompletedProcess:
    # Captured as bytes and decoded by hand: text mode would turn CR and CRLF into LF before any reply is checked.
    done = subprocess.run(["ssh", alias, command], stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    return subprocess.CompletedProcess(
        done.args,
        done.returncode,
        done.stdout.decode("utf-8", "replace"),
        done.stderr.decode("utf-8", "replace"),
    )


def _server_run(alias: str) -> Callable[..., str]:
    def run(command: str, *, user: str, timeout: float) -> str:
        done = _ssh(alias, command, timeout)
        if done.returncode != 0:
            raise RuntimeError("the call to Server 2 failed")
        return done.stdout

    return run


def _g8(reader) -> RoomMargin:
    if reader is None:
        return _room().RoomMargin(unit="bytes", unreadable="the release reader could not be built")
    return g8_margin(reader)


def _docker(server_run: Optional[Callable[..., str]]) -> RoomMargin:
    if server_run is None:
        return _room().RoomMargin(unit="KiB", unreadable="no usable runner route")
    return docker_margin(server_run)


def _cleanup() -> Optional[CleanupResult]:
    try:
        return remove_finished_worktrees()
    except Exception:
        return None


def _prune(route: Optional[tuple[str, str]], lock: str) -> Prune:
    if route is None:
        return Prune("no_route")
    if lock == "busy":
        return Prune("held")
    if lock == "error":
        return Prune("lock_error")
    alias, directory = route
    try:
        done = _ssh(alias, f"cd '{directory}' && ./prune_build_cache.sh", PRUNE_SECONDS)
    except subprocess.TimeoutExpired:
        return Prune("timeout")
    except Exception:
        return Prune("failed")
    if done.returncode != 0:
        reason = _PRUNE_REFUSALS.get(done.stderr)
        if done.returncode == 1 and done.stdout == "" and reason is not None:
            return Prune("refused", reason=reason)
        return Prune("failed")
    found = _PRUNE_REPLY.fullmatch(done.stdout)
    if found is None:
        return Prune("malformed")
    before, after = (None if part == "unreadable" else part for part in found.group(1, 2))
    # prune_build_cache.sh says "ok" exactly when its final reading is readable and reaches the room target.
    if (found.group(3) == "ok") != (after is not None and _at_least(after, _room().DOCKER_ROOM_KIB)):
        return Prune("malformed")
    return Prune("done", before, after)


def _at_least(reading: str, target: int) -> bool:
    """Whether the canonical decimal text `reading` is at least `target`: more digits is larger, else digit by digit."""
    goal = str(target)
    return (len(reading), reading) >= (len(goal), goal)


def _exact(digits: int):
    """Decimal arithmetic that rounds nothing for numbers of up to `digits` digits (the default context keeps 28)."""
    return decimal.localcontext(decimal.Context(prec=digits + 30, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN))


def _gb(nbytes: Union[int, decimal.Decimal]) -> str:
    """Tenths of a GB, rounded half up, of a number of bytes of any size (never through int to text)."""
    if nbytes == 0:
        return "0.0 GB"
    number = decimal.Decimal(nbytes)
    with _exact(len(number.as_tuple().digits)):
        tenths = (number + 50_000_000) // 100_000_000
        if tenths == 0:
            return "less than 0.1 GB"
        return f"{tenths // 10:f}.{tenths % 10:f} GB"


def _bytes(margin: RoomMargin) -> int:
    return margin.margin * (1024 if margin.unit == "KiB" else 1)


def _spare_or_short(margin: RoomMargin) -> str:
    if not margin.readable:
        return "could not be measured"
    nbytes = _bytes(margin)
    return f"{_gb(nbytes)} spare" if nbytes >= 0 else f"{_gb(-nbytes)} short"


def _room_line(label: str, before: RoomMargin, after: RoomMargin) -> str:
    later = _spare_or_short(after)
    if after.readable:
        later += " (met)" if after.margin >= 0 else " (not met)"
    return f"{label}: before {_spare_or_short(before)}, after {later}."


def _count_lines(items, group, templates) -> list[str]:
    counts: dict[str, int] = {}
    for item in items:
        key = group(item.reason)
        counts[key] = counts.get(key, 0) + 1
    return [templates[key].format(n=n) for key, n in counts.items()]


def _kept_group(reason: object) -> str:
    if reason == "unsaved changes":
        return "unsaved"
    if reason in _ORDINARY_KEEPS:
        return "ordinary"
    if reason == "tree state cannot be read":
        return "unreadable"
    if isinstance(reason, str) and reason.startswith("git worktree remove failed"):
        return "failed"
    return "other"


def _refused_group(reason: object) -> str:
    if reason in _REFUSED_EXACT:
        return _REFUSED_EXACT[reason]
    if isinstance(reason, str):
        for prefix, key in _REFUSED_PREFIXES:
            if reason.startswith(prefix):
                return key
    return "other"


def _whole_refusal_line(refusal: str) -> str:
    group = _refused_group(refusal)
    if refusal == "cleanup lock held":
        return "The whole cleanup call was refused because another cleanup holds the Server 1 cleanup lock."
    if group == "board_unreadable":
        return "The whole cleanup call was refused because a board could not be read."
    if group == "list_unreadable":
        return "The whole cleanup call was refused because the worktree list could not be read."
    if group in ("card_changed", "list_changed", "tree_changed", "boards_changed"):
        return (
            "The whole cleanup call was refused before any worktree was removed "
            "because something changed during the call."
        )
    return "The whole cleanup call was refused for a reason this report does not list."


def _worktree_lines(outcome: Optional[CleanupResult]) -> list[str]:
    if outcome is None:
        return [
            "Worktrees: the cleanup call failed, so the Server 1 cleanup result is unknown "
            "(some worktrees may have been removed)."
        ]
    removed = len(outcome.removed)
    lines = [
        f"Worktrees: removed {removed}{' (their branches stay)' if removed else ''}, "
        f"kept {len(outcome.kept)}, refused {len(outcome.refused)}."
    ]
    if removed:
        known = [r.freed_bytes for r in outcome.removed if type(r.freed_bytes) is int and r.freed_bytes >= 0]
        unknown = removed - len(known)
        if not known:
            size = f"unknown for all {unknown}."
        else:
            size = f"{_gb(sum(known))} reported" + (f", plus {unknown} with an unknown size" if unknown else "") + "."
        lines.append(f"Size of the removed worktrees: {size}")
    if outcome.refusal:
        lines.append(_whole_refusal_line(outcome.refusal))
    lines += _count_lines(outcome.kept, _kept_group, _KEPT_LINES)
    lines += _count_lines([r for r in outcome.refused if r.reason != outcome.refusal], _refused_group, _REFUSED_LINES)
    return lines


def _prune_lines(prune: Prune) -> list[str]:
    fixed = {
        "no_route": "not run. The Server 2 runner route is not set or not valid, so Server 2 is not available.",
        "held": "not run. A journeys run holds the run lock.",
        "lock_error": "not run. The journeys run lock could not be opened or taken.",
        "refused": f"refused, no prune ran. Reason: {prune.reason}.",
        "failed": f"failed. {UNKNOWN_TEXT}",
        "timeout": f"did not finish within {PRUNE_SECONDS // 60} minutes. {UNKNOWN_TEXT}",
        "malformed": f"its reply could not be understood. {UNKNOWN_TEXT}",
    }
    if prune.kind != "done":
        return [f"Build-cache prune: {fixed[prune.kind]}"]
    net = prune.net_kib
    tail = " between its two readings; this is a net change, not a count of bytes removed"
    if net is None:
        text = "Its net change is not known because a reading could not be measured."
    elif net == 0:
        text = f"Free space did not change{tail}, and it does not show that nothing was removed."
    else:
        with _exact(len(net.as_tuple().digits)):
            size = _gb(abs(net) * 1024)
        text = f"Free space {'rose' if net > 0 else 'fell'} by {size}{tail}."
    return [f"Build-cache prune: completed. {text}"]


def _speaks(cleanup: Optional[CleanupResult], prune: Prune, margins: tuple[RoomMargin, ...]) -> bool:
    """Whether anything but a short room or the report state calls for a report (point 16)."""
    if cleanup is None or cleanup.removed or cleanup.refused or cleanup.refusal:
        return True
    if any(kept.reason not in _ORDINARY_KEEPS for kept in cleanup.kept):
        return True
    net = prune.net_kib
    if prune.kind != "done" or net is None or net > 0:
        return True
    return not all(margin.readable for margin in margins)


def _read_state(path: Path, now_ts: float) -> tuple[dict[str, float], bool]:
    """The report time recorded for each short target, and whether the record could not be used."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(_STATE_MAX_BYTES + 1)
    except FileNotFoundError:
        return {}, False
    except OSError:
        return {}, True
    try:
        if len(raw) > _STATE_MAX_BYTES:
            raise ValueError("too long")
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return {}, True
    if (
        not isinstance(data, dict)
        or not set(data) <= set(_TARGETS)
        or any(type(stamp) not in (int, float) or not 0 <= stamp <= now_ts for stamp in data.values())
    ):
        return {}, True
    return data, False


def _write_state(path: Path, state: dict[str, float]) -> bool:
    temporary = path.with_name(path.name + ".tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(json.dumps(state, sort_keys=True).encode("ascii"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        return False
    return True


def _title(now: datetime) -> str:
    return f"Server cleanup report, {now.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"


def _decided(now: Optional[datetime]) -> datetime:
    return datetime.now(timezone.utc) if now is None else now


def _run(home: Path, now: Optional[datetime]) -> str:
    journeys_fd, journeys_lock = _try_lock(home / "journeys" / "run.lock", parents=False)
    try:
        route = _runner_route(home)
        server_run = _server_run(route[0]) if route else None
        reader = _g8_reader()
        before_g8 = _g8(reader)
        before_docker = _docker(server_run)
        cleanup = _cleanup()
        prune = _prune(route, journeys_lock)
    finally:
        if journeys_fd is not None:
            os.close(journeys_fd)
    if reader is None:
        reader = _g8_reader()
    if server_run is None:
        again = _runner_route(home)
        server_run = _server_run(again[0]) if again else None
    after_g8 = _g8(reader)
    after_docker = _docker(server_run)

    decided = _decided(now)
    before = {"g8": before_g8, "docker": before_docker}
    after = {"g8": after_g8, "docker": after_docker}
    short = {name: margin for name, margin in after.items() if margin.readable and margin.margin < 0}
    # Short before the cleanup, not measured after it: the report shows a measured shortfall, so its time is recorded.
    short_before_only = {
        name for name in _TARGETS if before[name].readable and before[name].margin < 0 and not after[name].readable
    }
    met = {
        name
        for name in _TARGETS
        if any(sample.readable and sample.margin >= 0 for sample in (before[name], after[name]))
    }
    now_ts = decided.timestamp()
    state_path = home / "cron" / "server_cleanup_state.json"
    stored, state_error = _read_state(state_path, now_ts)
    state = {name: stamp for name, stamp in stored.items() if name not in met}
    due = any(name not in state or now_ts - state[name] >= REPEAT_SECONDS for name in short)
    margins = (before_g8, after_g8, before_docker, after_docker)
    speak = state_error or due or _speaks(cleanup, prune, margins)
    if speak:
        state.update({name: now_ts for name in (*short, *short_before_only)})
    if (state_error or state != stored) and not _write_state(state_path, state):
        state_error = speak = True
    if not speak:
        return ""

    target_kib = _room().DOCKER_ROOM_KIB
    gib = target_kib // (1024 * 1024)
    docker_label = f"Docker room check for a journeys refresh, target {gib} GiB ({_gb(target_kib * 1024)})"
    lines = [_title(decided), ""]
    if short:
        lines.append("Short on room after cleanup:")
        if "g8" in short:
            lines.append(f"- Server 1: {_gb(-_bytes(after_g8))} short of the release room check (G8).")
        if "docker" in short:
            lines.append(
                f"- Server 2: {_gb(-_bytes(after_docker))} short of the {gib} GiB "
                f"({_gb(target_kib * 1024)}) journeys refresh target."
            )
        lines.append("")
    lines += ["Server 1 (platform host)", _room_line("Release room check (G8)", before_g8, after_g8)]
    lines += _worktree_lines(cleanup)
    lines += ["", "Server 2 (runner)", _room_line(docker_label, before_docker, after_docker)]
    lines += _prune_lines(prune)
    if state_error:
        lines += ["", STATE_LINE]
    return "\n".join(lines) + "\n"


def _same_home_as_launchers(home: Path) -> bool:
    """`home` is what the platform helper returned. HERMES_HOME must be set to an absolute path, the same one the
    scheduler and the journeys launcher are given, and `home` must be that folder as written (the helper trims it, the
    launchers do not). It must also be the root home that `get_default_hermes_root()` gives: after a release the
    journeys start in the root home, also when the release was given a named profile's home, so a profile's home is
    not shared with that launcher and a job in `<root>/profiles/<name>` takes another run lock than the journeys hold.
    The owner gives the scheduler, the release and the journeys launcher the same explicit absolute root home. A
    release run with another HERMES_HOME than the job's is not visible here. With it unset or empty the default home
    hangs under HOME. The scheduler may replace HOME for its child (real-home mode, HERMES_REAL_HOME) while the
    journeys launcher keeps its own HOME, so the job cannot prove that the default is the journeys home: this is False
    for it, and `main` prints the fixed line. It is False too when the helper cannot resolve the folder (a link loop
    raises RuntimeError before Python 3.13)."""
    configured = Path(os.environ.get("HERMES_HOME", ""))
    if not (configured.is_absolute() and configured == home):
        return False
    try:
        return configured == get_default_hermes_root()
    except (OSError, RuntimeError):
        return False


def main(argv: Optional[list[str]] = None, *, now: Optional[datetime] = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args:
        sys.stderr.write(USAGE)
        return 2
    home = get_hermes_home()
    if not _same_home_as_launchers(home):
        sys.stdout.write(f"{_title(_decided(now))}\n\n{HOME_LINE}\n")
        sys.stdout.flush()
        return 0
    job_fd, status = _try_lock(home / "cron" / "server_cleanup.lock", parents=True)
    if status == "busy":
        return 0
    if job_fd is None:
        sys.stdout.write(f"{_title(_decided(now))}\n\n{LOCK_LINE}\n")
        sys.stdout.flush()
        return 0
    try:
        report = _run(home, now)
        if report:
            sys.stdout.write(report)
            sys.stdout.flush()
    finally:
        os.close(job_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
