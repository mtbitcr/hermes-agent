#!/usr/bin/env python3
"""Script-only hourly cron job: clean up both servers and print one plain report, or nothing.

It adds no cleanup of its own. It composes the Server 1 cleanup of finished-card worktrees, the two
room readers (G8 on Server 1, Docker on Server 2) and one bounded call to the Server 2 build-cache
prune, and takes no argument. The report holds only fixed text, counts and sizes: never a path, card
id, token, command or raw output.

The job runs only in `<home of its account>/.hermes`, the home of its account as the system user database gives it (not
the HOME variable), set explicitly as an absolute HERMES_HOME. The scheduler may replace HOME for its child (real-home
mode, HERMES_REAL_HOME) and a release computes the journeys root from the operator's own HOME: only the user database
gives the job, the release and the journeys launcher the same home, so the same run lock. The two paths are compared as
pathlib spells them, with nothing resolved: a link, a `..` component, a leading `//` or another letter case is another
path. Every other home gets one fixed line before either lock and nothing else: a named profile, a folder below or
beside `.hermes`, a link to `.hermes` or to a profile, a custom root outside the account, a relative, unset, empty or
blank-ended HERMES_HOME (the launchers read it as written, the platform helper trims it, and a relative path is another
folder for the scheduler, the wrapper after its `cd` and the journeys service), or an account that the database cannot
answer for. The job never falls back to another folder. The owner gives the scheduler, the release and the journeys
launcher HERMES_HOME=<home of the account>/.hermes. A release run with another HERMES_HOME than the job's is not visible
to the job.

The room check G8 expands its two release paths, release.venv_dir and release.snapshot_dir, as the release's own run
expands them, against the home of the account: `~` through HOME, `${HOME}` and `${env:HOME}` through the environment.
The scheduler's child has another HOME (real-home mode: HERMES_REAL_HOME; profile mode: `<HERMES_HOME>/home`), so HOME is
the home of the account, the parent of the verified `.hermes`, only while the reader is built, and is put back as it was
found, unset or empty included. Every other step sees the HOME the job was started with.

The Server 1 cleanup reads its checkout (`hermes-agent`) and its Kanban boards under the verified `.hermes`, never
under the folder that the platform's generic resolver derives from the HOME of the scheduler's child (a folder above
the account when the home folder of the account is named `profiles`) or from a HERMES_KANBAN_HOME that the child
carries. So HERMES_KANBAN_HOME is the verified `.hermes` for that one call only, and is put back as it was found,
unset or empty included. The job asks the platform resolver for the folder first: if it names any other folder or
fails, the cleanup is not called and the Server 1 result is unknown, as for a failed call. Server 2 never sees it.

The owner installs the wrapper that the scheduler runs, after the release (this card installs nothing
and changes no scheduler). It is two lines:

    cd <released checkout>
    exec <that checkout's python environment>/bin/python -B cron/scripts/server_cleanup.py

-B is required. Start-up imports of the interpreter (the `_virtualenv` module that a uv or virtualenv
environment loads from a .pth file) write bytecode into the environment before any line of this script
runs, and nothing in this script can stop that.
"""

from __future__ import annotations

import argparse
import contextlib
import decimal
import fcntl
import io
import json
import os
import pwd
import re
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Union
from urllib.parse import quote

# No import from here on may write a .pyc, lazy imports included, even if a wrapper omits -B: the checkout can sit in
# the home a release is snapshotting. Interpreter start-up has run already; only -B covers it (see the docstring).
sys.dont_write_bytecode = True

from hermes_cli.server_cleanup_worktrees import CleanupResult, remove_finished_worktrees  # noqa: E402
from hermes_cli.kanban_db import DEFAULT_BOARD, board_dir, kanban_home, list_boards  # noqa: E402
from hermes_constants import get_hermes_home, named_profile_is_deleted  # noqa: E402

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
SESSIONS_WEEK_SECONDS = 7 * 24 * 60 * 60  # the weekly session step: once per 7 days for each role profile at most,
# counted from the time its last optimize completed
SESSIONS_KEPT = timedelta(days=30)  # a session this old or younger is kept; prune removes only older ones
# The most time of the weekly step in one run, all its commands together. It also stays inside what the scheduler allows
# the whole job (cron/scheduler.py, _get_script_timeout), less the time the run has spent and SESSIONS_RESERVE_SECONDS
# for the report and the state write: a slow command must never make the scheduler stop the job and lose its report.
SESSIONS_SECONDS = 30 * 60
SESSIONS_RESERVE_SECONDS = 15
# The owner's quiet hour of 2026-12-18: the step acts only in a run whose time in UTC has one of these hours, 01:00 to
# 03:59 UTC, because no run of a profile is held off while its store changes.
SESSIONS_QUIET_HOURS = (1, 2, 3)
_SCRIPT_TIMEOUT_DEFAULT = 3600  # the scheduler's own default (cron/scheduler.py, _DEFAULT_SCRIPT_TIMEOUT)
# The weekly step's record lives beside the report state, never in it: a reverted version reads its state as before.
_SESSIONS_RECORD = "server_cleanup_sessions.json"
_SESSIONS_MAX_BYTES = 64 * 1024
_PAUSE_MAX_BYTES = 64 * 1024
_PINNED_KEPT = "COALESCE(s.pinned, 0) = 0"  # the platform's prune filter clause that leaves pinned sessions out
_SESSION_STORE = ("state.db", "state.db-wal", "state.db-shm")
_ALL_PROFILES = "Sessions of the role profiles"
_NOT_DONE = {"failed": "failed", "timeout": "timed out"}
_NO_STORE = "it has no session store"
_NO_TIME_LEFT = "the weekly step has no time left in this run"
_NO_ALLOWANCE = "the time the scheduler allows this run could not be read"
_RELEASE_RUNNING = "a release is running"
_NO_RELEASE_LOCK = "the release lock could not be taken"
_KEPT_CHILD = "the prune would rewrite a kept session that is the child of a session it removes"
_CHILDREN_UNREAD = "its sessions could not be checked for kept child sessions"
_RELEASE_LOCK = ".release.lock"  # the release's host lock in the root home (hermes_cli/release_cmd.py, _LOCK)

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


@contextlib.contextmanager
def _release_home(home: Path):
    """HOME names the home of the account, the parent of `home`, which `main` has already proved, until the window ends."""
    kept = os.environ.get("HOME")
    os.environ["HOME"] = str(home.parent)
    try:
        yield
    finally:
        if kept is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = kept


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


def _g8_reader_for(home: Path):
    """`_g8_reader`, built with HOME naming the home of the account: the release expands its two paths against it."""
    with _release_home(home):
        return _g8_reader()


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


@contextlib.contextmanager
def _kanban_root(home: Path):
    """HERMES_KANBAN_HOME names `home`, which `main` has already proved, until the window ends."""
    kept = os.environ.get("HERMES_KANBAN_HOME")
    os.environ["HERMES_KANBAN_HOME"] = str(home)
    try:
        yield
    finally:
        if kept is None:
            os.environ.pop("HERMES_KANBAN_HOME", None)
        else:
            os.environ["HERMES_KANBAN_HOME"] = kept


def _cleanup(home: Path) -> Optional[CleanupResult]:
    try:
        with _kanban_root(home):
            if kanban_home() != home:  # fail closed: the cleanup reads exactly where `main` proved, or not at all
                return None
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


# The weekly step of the role profiles' session stores (owner's decision of 2026-12-18): at most once per 7 days for each
# role profile, the platform's own `hermes sessions prune` removes its sessions older than 30 days, pinned ones never, and
# then `hermes sessions optimize` compacts its store. Its record is a file of its own beside the report state, which stays
# as the version before this step reads and writes it.


_monotonic = time.monotonic  # the clock of the step's time in one run


def _hermes_sessions(profile_home: Path, arguments: list[str], timeout: float) -> str:
    """The platform's `hermes sessions <arguments>` for the profile at `profile_home`, stopped after `timeout` seconds:
    "done", "failed" or "timeout". Its output never goes into the report. The platform's optimize tells a failure by an
    `Error:` line with status 0."""
    try:
        done = subprocess.run(
            [sys.executable, "-B", "-m", "hermes_cli.main", "sessions", *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            env={**os.environ, "HERMES_HOME": str(profile_home)},
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    except Exception:
        return "failed"
    said = (done.stdout or b"").splitlines() + (done.stderr or b"").splitlines()
    if done.returncode != 0 or any(line.startswith(b"Error:") for line in said):
        return "failed"
    return "done"


def _read_record(path: Path, now_ts: float) -> Optional[dict[str, float]]:
    """When each role profile last completed the weekly step ({} when there is no record yet), or None when the record
    cannot be used."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(_SESSIONS_MAX_BYTES + 1)
    except FileNotFoundError:
        return {}
    except OSError:
        return None
    try:
        if len(raw) > _SESSIONS_MAX_BYTES:
            raise ValueError("too long")
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or any(
        type(stamp) not in (int, float) or not 0 <= stamp <= now_ts for stamp in data.values()
    ):
        return None
    return data


def _scheduler_allowance() -> Optional[int]:
    """The seconds the scheduler allows a run of this job before it stops it, resolved as the scheduler resolves them for
    every script (cron/scheduler.py, _get_script_timeout): HERMES_CRON_SCRIPT_TIMEOUT, which the scheduler's child keeps,
    then cron.script_timeout_seconds of the platform config, then its default. The owner's manual run reads the same
    config. None when the config cannot be loaded."""
    value = os.getenv("HERMES_CRON_SCRIPT_TIMEOUT", "").strip()
    if value:
        with contextlib.suppress(Exception):
            timeout = int(float(value))
            if timeout > 0:
                return timeout
    try:
        with _read_only_start():
            from hermes_cli.config import load_config

            config = load_config() or {}
    except Exception:
        return None
    with contextlib.suppress(Exception):
        configured = (config.get("cron", {}) if isinstance(config, dict) else {}).get("script_timeout_seconds")
        if configured is not None:
            timeout = int(float(configured))
            if timeout > 0:
                return timeout
    return _SCRIPT_TIMEOUT_DEFAULT


@contextlib.contextmanager
def _release_locked(home: Path):
    """The release's own host lock (hermes_cli/release_cmd.py, _locked), taken as a release run or recovery takes it: no
    release can start, so none can publish its drain, while the step makes its last checks and runs its two commands.
    Yields None while it is held, else why the step must stop. Like the release, it removes the lock file before it lets
    go of the lock."""
    path = home / _RELEASE_LOCK
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        yield _NO_RELEASE_LOCK
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            refused = None if os.path.samestat(os.fstat(fd), os.stat(path)) else _RELEASE_RUNNING
        except (BlockingIOError, FileNotFoundError):
            refused = _RELEASE_RUNNING
        except OSError:
            refused = _NO_RELEASE_LOCK
        try:
            yield refused
        finally:
            if refused is None:
                with contextlib.suppress(OSError):
                    os.unlink(path)
    finally:
        os.close(fd)


def _kept_children(profile_home: Path, arguments: list[str]) -> Optional[int]:
    """How many sessions that the prune given `arguments` keeps are children of a session it removes: the prune takes
    the parent off each of them. The selection is the platform's own (its parser, its filters and its WHERE), counted on
    the store opened read-only, and the command itself is not run. None when the sessions cannot be checked."""
    try:
        with _read_only_start():
            from hermes_cli.session_filters import build_prune_filters
            from hermes_cli.subcommands.sessions import build_sessions_parser
            from hermes_state_maintenance import SessionMaintenanceMixin

            parser = argparse.ArgumentParser(prog="hermes", add_help=False)
            build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=_do_nothing)
            parsed = parser.parse_args(["sessions", *arguments])
            filters = build_prune_filters(parsed)
        filters["archived"] = None if getattr(parsed, "include_archived", False) else False
        filters["include_pinned"] = getattr(parsed, "include_pinned", False)
        older, source = filters.pop("older_than_days", None), filters.pop("source", None)
        where, params = SessionMaintenanceMixin._prune_where(SessionMaintenanceMixin, older, source, filters)
        uri = f"file:{quote(os.fspath(profile_home / _SESSION_STORE[0]))}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as database:
            tables = database.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'sessions'")
            if tables.fetchone()[0] == 0:
                return 0
            (found,) = database.execute(
                f"SELECT COUNT(*) FROM sessions c WHERE c.parent_session_id IN (SELECT s.id FROM sessions s WHERE {where})"
                f" AND c.id NOT IN (SELECT s.id FROM sessions s WHERE {where})",
                [*params, *params],
            ).fetchone()
        return found
    except (Exception, SystemExit):
        return None


def _role_profiles(home: Path) -> Optional[dict[str, Path]]:
    """The installed role profiles of `home` by name: the profiles of the platform's role inventory (the team roles of the
    owner app, hermes_cli/release_cmd.py, _ROLE_NAMES) but `default`, each a folder below `profiles`, with a valid
    profile id and not deleted, as the platform picks named profiles. None when they cannot be listed."""
    folder = home / "profiles"
    try:
        if not os.path.lexists(folder):
            return {}
        with _read_only_start():
            from hermes_cli.profiles import _PROFILE_ID_RE
        roles = _release()._ROLE_NAMES
        if not isinstance(roles, dict):
            return None
        return {
            entry.name: entry
            for entry in sorted(folder.iterdir())
            if entry.name in roles
            and entry.name != "default"
            and _PROFILE_ID_RE.fullmatch(entry.name)
            and entry.is_dir()
            and not named_profile_is_deleted(entry)
        }
    except Exception:
        return None


def _store_bytes(profile_home: Path) -> Optional[int]:
    """The bytes of the profile's session store, its database with the two side files of SQLite (one that is not there
    counts 0), or None when a size cannot be read."""
    total = 0
    for name in _SESSION_STORE:
        try:
            total += os.stat(profile_home / name).st_size
        except FileNotFoundError:
            continue
        except OSError:
            return None
    return total


def _pause_reason(home: Path, profile_home: Path) -> Optional[str]:
    """Why no session store may be touched now, by the platform's pause sentinel `ESTOP` where a process of the profile
    looks for it (the root and the profile home, agent/estop.py): a release publishes it with its token while it drains,
    the owner's pause has none, and one that cannot be read counts as a pause. None when there is none."""
    reasons = set()
    for sentinel in (home / "ESTOP", profile_home / "ESTOP"):
        try:
            with open(sentinel, "rb") as handle:
                raw = handle.read(_PAUSE_MAX_BYTES)
        except FileNotFoundError:
            continue
        except OSError:
            reasons.add("the pause state could not be read")
            continue
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            data = None
        draining = isinstance(data, dict) and data.get("release_token")
        reasons.add("a release is draining" if draining else "the platform is paused")
    for reason in ("a release is draining", "the pause state could not be read", "the platform is paused"):
        if reason in reasons:
            return reason
    return None


def _open_runs(home: Path, profile: str) -> Optional[int]:
    """How many runs of `profile` are open (no end yet) on all the boards of `home`, read only, whatever board the
    process itself is pinned to; None when a board store cannot be read."""
    try:
        with _kanban_root(home):
            if kanban_home() != home:  # fail closed, as the worktree cleanup does
                return None
            stores = [
                home / "kanban.db" if board["slug"] == DEFAULT_BOARD else board_dir(board["slug"]) / "kanban.db"
                for board in list_boards()
            ]
        count = 0
        for store in stores:
            if not os.path.lexists(store):
                continue
            uri = f"file:{quote(os.fspath(store))}?mode=ro"
            with contextlib.closing(sqlite3.connect(uri, uri=True)) as database:
                (found,) = database.execute(
                    "SELECT COUNT(*) FROM task_runs WHERE profile = ? AND ended_at IS NULL", (profile,)
                ).fetchone()
            count += found
        return count
    except Exception:
        return None


def _prune_keeps_pinned(arguments: list[str]) -> bool:
    """Whether the platform's prune keeps pinned sessions when it is given `arguments` (point 4): its own parser leaves
    the opt-in to pinned sessions off, and its own filter without that opt-in has the clause that leaves pinned rows out.
    This asks the code the command runs; the command itself is not run."""
    try:
        with _read_only_start():
            from hermes_cli.subcommands.sessions import build_sessions_parser
            from hermes_state_maintenance import SessionMaintenanceMixin

            parser = argparse.ArgumentParser(prog="hermes", add_help=False)
            build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=_do_nothing)
            parsed = parser.parse_args(["sessions", *arguments])
            where, _ = SessionMaintenanceMixin._prune_filter_where(
                last_active_before=0.0, archived=False, include_pinned=parsed.include_pinned
            )
    except (Exception, SystemExit):
        return False
    return parsed.include_pinned is False and _PINNED_KEPT in where.split(" AND ")


def _runs_reason(runs: Optional[int]) -> str:
    return "it has an open run" if runs else "its open runs could not be read"


def _prune_and_optimize(
    home: Path, folder: Path, name: str, arguments: list[str], until: float, before: int
) -> tuple[str, bool, Optional[str]]:
    """The prune and then the optimize of one profile, run while no release can start: its report line, whether both
    are done, and the pause that stops the whole step (None: the step goes on). Each check is made again right before
    the command it guards, the check for an open run of the profile last, so that only the command follows it; and each
    command stops by `until` on the step's clock."""
    pause = _pause_reason(home, folder)
    if pause is not None:
        return f"Sessions of {name}: skipped, {pause}.", False, pause
    children = _kept_children(folder, arguments)
    if children != 0:
        return f"Sessions of {name}: not pruned, {_KEPT_CHILD if children else _CHILDREN_UNREAD}.", False, None
    left = until - _monotonic()
    if left <= 0:
        return f"Sessions of {name}: skipped, {_NO_TIME_LEFT}.", False, None
    runs = _open_runs(home, name)
    if runs != 0:
        return f"Sessions of {name}: skipped, {_runs_reason(runs)}.", False, None
    pruned = _hermes_sessions(folder, arguments, left)
    if pruned != "done":
        return f"Sessions of {name}: prune {_NOT_DONE.get(pruned, 'failed')}, so it was not optimized.", False, None
    pause = _pause_reason(home, folder)
    if pause is not None:
        return f"Sessions of {name}: pruned, but not optimized, {pause}.", False, pause
    left = until - _monotonic()
    if left <= 0:
        return f"Sessions of {name}: pruned, but not optimized, {_NO_TIME_LEFT}.", False, None
    runs = _open_runs(home, name)
    if runs != 0:
        return f"Sessions of {name}: pruned, but not optimized, {_runs_reason(runs)}.", False, None
    optimized = _hermes_sessions(folder, ["optimize"], left)
    if optimized != "done":
        return f"Sessions of {name}: pruned, but optimize {_NOT_DONE.get(optimized, 'failed')}.", False, None
    after = _store_bytes(folder)
    after_text = "an unknown size" if after is None else f"{after} bytes"
    return f"Sessions of {name}: {before} bytes before, {after_text} after the weekly prune and optimize.", True, None


def _weekly_sessions(
    home: Path,
    now: datetime,
    started: float,
    record: Optional[dict[str, float]],
    kept: dict[str, float],
    lines: list[str],
) -> None:
    """The weekly step: one line in `lines` for each role profile it is due for, and `kept`, the record to save, marked
    for a profile only once its prune and its optimize are both done, with the time its optimize completed. `started` is
    when the run began, on the step's clock."""
    profiles = _role_profiles(home)
    if profiles is None:
        lines.append(f"{_ALL_PROFILES}: skipped, the role profiles could not be listed.")
        return
    for name in set(kept) - set(profiles):
        del kept[name]
    now_ts = now.timestamp()
    due = [name for name in profiles if name not in kept or now_ts - kept[name] >= SESSIONS_WEEK_SECONDS]
    if not due:
        return
    if record is None:
        lines += [f"Sessions of {name}: skipped, the record of the weekly step could not be read." for name in due]
        return
    arguments = ["prune", "--older-than", (now - SESSIONS_KEPT).astimezone(timezone.utc).isoformat(), "--yes"]
    if not _prune_keeps_pinned(arguments):
        lines += [f"Sessions of {name}: not pruned, the prune could not be confirmed to keep pinned sessions." for name in due]
        return
    step_start = _monotonic()
    allowance = _scheduler_allowance()
    if allowance is None:
        lines += [f"Sessions of {name}: skipped, {_NO_ALLOWANCE}." for name in due]
        return
    # The step ends by its half hour and by what the scheduler allows the whole run, less what the run has spent and the
    # reserve for the report. Each profile gets an equal share of the time left, so that one whose commands run out their
    # time leaves the profiles after it theirs.
    deadline = step_start + min(SESSIONS_SECONDS, allowance - (step_start - started) - SESSIONS_RESERVE_SECONDS)
    for index, name in enumerate(due):
        folder, rest = profiles[name], due[index:]
        if not os.path.lexists(folder / _SESSION_STORE[0]):
            lines.append(f"Sessions of {name}: skipped, {_NO_STORE}.")
            continue
        before = _store_bytes(folder)
        if before is None:
            lines.append(f"Sessions of {name}: skipped, its store size could not be read.")
            continue
        pause = _pause_reason(home, folder)
        if pause is not None:  # a pause or a draining release stops the whole step; each is retried next quiet hour
            lines += [f"Sessions of {other}: skipped, {pause}." for other in rest]
            return
        runs = _open_runs(home, name)
        if runs != 0:
            lines.append(f"Sessions of {name}: skipped, {_runs_reason(runs)}.")
            continue
        left = deadline - _monotonic()
        if left <= 0:  # so does a step whose time in this run is used up
            lines += [f"Sessions of {other}: skipped, {_NO_TIME_LEFT}." for other in rest]
            return
        until = _monotonic() + left / len(rest)
        # No hold of the profile's runs: the owner accepted a brief overlap on 2026-12-18, so a run that opens during the
        # prune or the optimize may wait for the database or start again.
        with _release_locked(home) as refused:
            if refused is not None:  # a release is running: nothing changes until it ends
                lines += [f"Sessions of {other}: skipped, {refused}." for other in rest]
                return
            line, completed, pause = _prune_and_optimize(home, folder, name, arguments, until, before)
        lines.append(line)
        if completed:
            kept[name] = now_ts + (_monotonic() - step_start)
        if pause is not None:
            lines += [f"Sessions of {other}: skipped, {pause}." for other in due[index + 1 :]]
            return


def _sessions_step(home: Path, now: datetime, started: float) -> list[str]:
    """The weekly step apart from every other step (point 7): its report lines. It acts only when `now` in UTC has one of
    SESSIONS_QUIET_HOURS; at any other hour it reads, takes and says nothing, whatever is due. Its record is read and
    saved here, in a file of its own; one that cannot be used is put right once the step has skipped its profiles, so
    that its next run in the quiet hours can act. A failure in the step ends only the step, with a line of its own and
    the marks it has set so far."""
    if now.astimezone(timezone.utc).hour not in SESSIONS_QUIET_HOURS:
        return []
    path = home / "cron" / _SESSIONS_RECORD
    record = _read_record(path, now.timestamp())
    kept = dict(record or {})
    lines: list[str] = []
    try:
        _weekly_sessions(home, now, started, record, kept, lines)
    except Exception:
        lines.append(f"{_ALL_PROFILES}: the weekly step failed.")
    if kept != record and not _write_state(path, kept):
        lines.append(f"{_ALL_PROFILES}: the record of the weekly step could not be saved.")
    return lines


def _sessions_report(now: datetime, lines: list[str]) -> str:
    """The report of a run in which only the weekly step has something to say: its lines alone, in the Server 1 part."""
    if not lines:
        return ""
    return "\n".join([_title(now), "", "Server 1 (platform host)", *lines]) + "\n"


def _title(now: datetime) -> str:
    return f"Server cleanup report, {now.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"


def _decided(now: Optional[datetime]) -> datetime:
    return datetime.now(timezone.utc) if now is None else now


def _run(home: Path, now: Optional[datetime], started: Optional[float] = None) -> str:
    journeys_fd, journeys_lock = _try_lock(home / "journeys" / "run.lock", parents=False)
    try:
        route = _runner_route(home)
        server_run = _server_run(route[0]) if route else None
        reader = _g8_reader_for(home)
        before_g8 = _g8(reader)
        before_docker = _docker(server_run)
        cleanup = _cleanup(home)
        prune = _prune(route, journeys_lock)
    finally:
        if journeys_fd is not None:
            os.close(journeys_fd)
    if reader is None:
        reader = _g8_reader_for(home)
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
    # The weekly step has its own record: its lines never make the rest of the report speak or keep it silent.
    session_lines = _sessions_step(home, decided, _monotonic() if started is None else started)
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
        return _sessions_report(decided, session_lines)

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
    lines += session_lines
    lines += ["", "Server 2 (runner)", _room_line(docker_label, before_docker, after_docker)]
    lines += _prune_lines(prune)
    if state_error:
        lines += ["", STATE_LINE]
    return "\n".join(lines) + "\n"


def _same_home_as_launchers(home: Path) -> bool:
    """`home` is what the platform helper returned. HERMES_HOME must be an absolute path and `home` must be that value
    as written (the helper trims it, the launchers do not). It must also be `.hermes` in the home that the system user
    database gives for this account, compared as pathlib spells both, with nothing resolved: a link, a `..` component, a
    leading `//`, another letter case, a profile, a folder below or beside `.hermes` and a custom root are another path.
    The scheduler may replace HOME for its child and a release computes the root from the operator's own HOME; only the
    database gives the job and the journeys launcher the same home, so HOME, HERMES_REAL_HOME and the default root are
    not read. An account with no entry, or a lookup that raises OSError, gives False. For every False `main` prints the
    fixed line before either lock. A release run with another HERMES_HOME than the job's is not visible here."""
    configured = Path(os.environ.get("HERMES_HOME", ""))
    if not (configured.is_absolute() and configured == home):
        return False
    try:
        return configured == Path(pwd.getpwuid(os.getuid()).pw_dir) / ".hermes"  # windows-footgun: ok - POSIX-only job (fcntl and pwd are imported above), never run on Windows
    except (KeyError, OSError):
        return False


def main(argv: Optional[list[str]] = None, *, now: Optional[datetime] = None) -> int:
    started = _monotonic()  # the time of the run counts from here against what the scheduler allows it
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
        report = _run(home, now, started)
        if report:
            sys.stdout.write(report)
            sys.stdout.flush()
    finally:
        os.close(job_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
