"""``hermes release``: check a release before it runs (release card 4), run it (card 5), and start
its run as its own user service (card 6).

``prepare`` works out PREV and NEW (S-B), builds both live adapters from the ``release`` settings
(S-E) and asks the host every merged guard, printing each result in plain words. It writes
nothing to the release state: config.yaml is read as it is on disk, the release record is opened
read-only, and the guards only read. ``status`` prints the waiting batch and the last
outcome. ``run`` releases the accepted batch after the same preflight, under the pause (S-A), in
the calling process: SIGINT or SIGTERM refuses a release until its runner starts; after that, only
a hard kill ends it, and its recovery belongs to card 7. ``start BATCH`` runs ``release run BATCH``
as the release unit (S-F), the transient user service of release_unit, so the release keeps
running when the gateway stops; the start writes nothing to the release state either. ``recover
BATCH`` brings the platform back from a release that stopped midway, as ``run BATCH`` does for a
batch the record shows releasing or failed. ``settle`` records a release made outside ``run``,
such as the manual emergency release: every waiting change the checkout's head contains is
recorded released at that head. ``run``, ``recover`` and ``settle`` share one host lock: while one
of them is at work, another refuses at once and writes nothing.

A batch whose changes include owner app changes has an owner app part (card 9): ``prepare``,
``run`` and ``recover`` take it through the owner app modules of cards 2 to 8, with no pause of its
own when the batch has no platform part, and after the platform part, under its pause, when it has.

Design rule (K6), as in the runner: everything ``run`` and ``recover`` need, the host lock
included, is imported when this module loads, so nothing is imported once the units stop or the
owner app container moves, and the checkout moves under the running process.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import secrets
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from agent import estop
from hermes_cli import (
    release_guards, release_host_actions, release_job_script, release_ledger, release_owner_app_build,
    release_owner_app_cleanup, release_owner_app_guards, release_owner_app_page_check,
    release_owner_app_runner, release_owner_app_source, release_runner, release_unit,
    release_owner_app_rehearsal, release_owner_app_after, owner_write_watch,
)
from hermes_cli.config import (
    DEFAULT_CONFIG,
    _ENV_REF_RE,
    _deep_merge,
    _expand_env_vars,
    cfg_get,
    get_project_root,
    read_raw_config,
)
from gateway.platforms.base import BasePlatformAdapter, utf16_len
import plugins.platforms.telegram.adapter  # noqa: F401  # the sender's formatter imports it when called (K6)
from hermes_cli.kanban_delivery_github import GitHubTransportError
from hermes_cli.profiles import seed_profile_skills
from hermes_cli.release_guards import GATEWAY_UNIT, GUARDS, SERVE_UNIT, Pins, RecordedMerge
from hermes_cli.release_host import LiveHostReader
from hermes_cli.release_host_actions import SYNC_EXTRAS, ReleaseHostActions
from hermes_cli.release_owner_app_build import BUILD_RESERVE_BYTES, REVISION_LABEL
from hermes_cli.release_owner_app_host import OwnerAppHost
from hermes_cli.release_owner_app_reader import LiveOwnerAppReader
from hermes_cli.release_routes import RoutePlan
from hermes_cli.release_runner import SANDBOX_TUNNEL_UNIT, run_release
from hermes_constants import get_default_hermes_root, get_hermes_home, named_profile_is_deleted
from tools import send_message_senders
from utils import yaml_fault

# The archive check of the owner app fetch (card 2), after the first platform unit stop, opens the
# archive with tarfile, which tries each compression format in turn and imports its module on first
# use, even for a plain tar: they are imported here (K6, card 9 point 43). A format this Python
# lacks is left out, and tarfile refuses it there as it would anyway.
with contextlib.suppress(ImportError):
    import gzip  # noqa: F401
with contextlib.suppress(ImportError):
    import bz2  # noqa: F401
with contextlib.suppress(ImportError):
    import lzma  # noqa: F401

# The host's unit names and readback address are not in the repository, so an empty one refuses
# here, before anything runs, instead of failing a readback after the cutover.
_REQUIRED = {
    f"units.{GATEWAY_UNIT}": "the gateway unit",
    f"units.{SERVE_UNIT}": "the serve unit",
    f"units.{SANDBOX_TUNNEL_UNIT}": "the sandbox tunnel unit",
    "health_url": "the health address",
}
# A required value, snapshot_dir or venv_dir that keeps a reference whose variable is not set
# refuses too: its placeholder would reach the adapters, G9 would look for NEW's state snapshot
# under it, and G5 and G8 would look for the platform environment there.
_RESOLVED = {
    **_REQUIRED,
    "snapshot_dir": "the snapshot directory",
    "venv_dir": "the platform environment",
}
_WAITING = {"open": "waiting for the owner's decision", "deferred": "put off by the owner"}
# The batches start runs: an accepted one, or one whose release began and has not ended (card 7).
_STARTABLE = ("accepted", "releasing", "failed")
# The batches whose release stopped midway, which recovery takes, at most this many times.
_UNFINISHED = ("releasing", "failed")
_RECOVERY_ATTEMPTS = 3
_CAPPED = "Batch {} stays failed after {} recovery attempts: a person must bring the platform back."
_OUTCOMES = {
    "released": "was released",
    "restored": "was rolled back; its changes went back to the waiting decision",
    "refused": "was refused before anything changed; its changes went back to the waiting decision",
    "failed": "failed midway and is kept for recovery",
}
# G9 fails when NEW's state snapshot exists: a release of these very changes took it after the
# stop, and was then rolled back.
_ROLLED_BACK = (
    "These changes were already tried and rolled back: a new change is needed before they can be"
    " released again."
)
_LAST_FINISHED_SQL = (
    "SELECT batch_id FROM release_events WHERE kind = 'release_finished' ORDER BY id DESC LIMIT 1"
)
# How long a read of the release record waits while a writer keeps it out, before it refuses.
_BUSY_TIMEOUT_MS = 1000
# How long one byte-exact git read of a pinned job script file may take, as the live reader's own.
_GIT_READ_TIMEOUT_SECONDS = 60
# The host lock that run and recover share, a file in the root home (see _locked).
_LOCK = ".release.lock"
# The owner journeys, started once after a release (see _start_journeys). Their settings are the
# file journeys/settings in the root home: one NAME=value line per setting, each name once, made
# of _JOURNEYS_PREFIX and capital letters, digits and underscores, in at most this many bytes.
_JOURNEYS_PREFIX = "JOURNEY_"
_JOURNEYS_NAME_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_JOURNEYS_MAX_BYTES = 4000
# The start's time limit, and the longest reason of its refusal that the owner is told.
_JOURNEYS_SECONDS = 60
_JOURNEYS_REASON_MAX = 200
_JOURNEYS_REFUSED = "Refused: "
_JOURNEYS_FAILED = "the start script failed"
_JOURNEYS_NOT_VALID = "Journeys not started: the journeys settings file is not valid."
_ROLE_NAMES = {  # the plain names of the owner app's Settings page
    "default": "Raphael CEO",
    "raphael-planner": "Planning and architecture",
    "raphael-business": "Business operations",
    "raphael-designer": "Product design",
    "raphael-claude-worker": "Software engineering",
    "raphael-builder": "Delivery and infrastructure",
    "raphael-verifier": "Independent verification",
}
_OTHER_ROLE = "Another team role"
_RECORD_NOT_SAVED = "The skill record of this release could not be saved."
_TECHNICAL_SKILL = "a skill with a technical name"
_CARD_ID = re.compile(r"(?<![A-Za-z0-9])t_[0-9a-f]{8}(?![A-Za-z0-9])", re.IGNORECASE)
# The quoted file of a MEDIA: tag, with the closing boundary of the send command (MEDIA_TAG_CLEANUP_RE in gateway/platforms/base.py)
_FILE_DIRECTIVE = re.compile(
    r'''[`"'*_]{0,3}MEDIA:\s*(?P<path>`[^`\n]+?`|"[^"\n]+?"|'[^'\n]+?')'''
    r'''(?=[\s`"'*_,;:)\]}\[''' "（）〈〉《》：，。；！？、\u201c\u201d\u2018\u2019【】" r''']|MEDIA:|\.(?:\s|$)|$)[`"'*_]{0,3}\.?''',
    re.IGNORECASE)
_FORMATTING_MARKS = re.compile(r"[*~`|\[\]]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")  # each _ not between ASCII letters or digits
_TECHNICAL_REASON = "a technical reason"
_PLAIN_REASONS = frozenset({  # the reasons of the refresh that read as plain words; any other is technical
    "changed", "unreadable", "link", "nested", "name", "overlap", "copy write failed", "record write failed",
    "backup present",
})
_TELEGRAM_MESSAGE_LIMIT = 4096  # UTF-16 units: the limit _send_telegram (tools/send_message_senders.py) splits at
# The owner app guards prepare does not ask: the run asks them after its fetch, which alone brings
# APP_NEW into the owner app copy (card 9, decision N1).
_AFTER_FETCH = ("G3", "G4", "G5")
# A step of the owner app part before its cutover that raised, named by its type only: its text
# could name a path or a key file.
_APP_STEP_FAILED = "a step of the owner app part failed before its cutover ({})"


class _UnreadableRecord(Exception):
    """The release record could not be read; the message is the plain reason."""


def cmd_release(args) -> int:
    """``hermes release prepare``, ``status``, ``run [BATCH]``, ``start BATCH``,
    ``recover BATCH`` or ``settle``."""
    if args.release_command == "start":
        return start(args.batch)
    if args.release_command == "recover":
        return recover(args.batch)
    if args.release_command == "settle":
        return settle()
    if args.release_command == "run":
        return run() if args.batch is None else run(args.batch)
    return prepare() if args.release_command == "prepare" else status()


def prepare() -> int:
    """Ask the host every guard for the accepted batch and print each result; write nothing.

    The platform guards are asked for a platform part only, and the owner app guards for an owner
    app part, all but those the run asks after its fetch (card 9, point 41).

    Returns 0 when every guard asked passed, 1 when one failed or the release was refused before
    them.
    """
    inputs = _inputs()
    if isinstance(inputs, int):  # refused before the guards
        return inputs
    batch, merges, pins, reader, _actions, _settings, app = inputs
    failed = _preflight(batch, merges, pins, reader) if merges else []
    if app is None:
        if failed:
            return _refuse(f"{len(failed)} of {len(GUARDS)} release guards failed")
        print(f"All {len(GUARDS)} release guards passed. Nothing in the release state was written.")
        return 0
    app_failed, app_asked = _app_preflight(batch["batch_id"], app)
    asked = (len(GUARDS) if merges else 0) + app_asked
    if failed or app_failed:
        return _refuse(f"{len(failed) + len(app_failed)} of {asked} release guards failed")
    print(
        f"All {asked} release guards asked passed; the run asks owner app"
        f" {', '.join(_AFTER_FETCH[:-1])} and {_AFTER_FETCH[-1]} after its fetch."
        " Nothing in the release state was written."
    )
    return 0


def _root_settings() -> int | tuple[Path, dict[str, Any]]:
    """The root home and its release settings, each required one set and resolved; or, once a
    refusal is printed, its exit code."""
    root, home = get_default_hermes_root(), get_hermes_home()
    if home.resolve() != root.resolve():  # S-A
        return _refuse(f"a release runs only from the root Hermes home {root}, not from {home}")
    settings, config = _settings(), root / "config.yaml"
    reasons = []
    for key, name in _RESOLVED.items():
        value = str(cfg_get(settings, *key.split(".")) or "")
        if key in _REQUIRED and not value.strip():
            reasons.append(f"{name} is not set: set release.{key} in {config}")
        elif _ENV_REF_RE.search(value):
            reasons.append(
                f"{name} refers to a variable that is not set: set the variable, or change"
                f" release.{key} in {config}"
            )
    if reasons:
        return _refuse(*reasons)
    return root, settings


def _inputs(batch_id: int | None = None) -> int | tuple[
    dict[str, Any], list[RecordedMerge], Pins, LiveHostReader, ReleaseHostActions, dict[str, Any],
    _OwnerApp | None,
]:
    """What prepare and run work on: the accepted batch, the changes of its platform part, both
    versions, the live reader and actions, the release settings, and its owner app part, None for
    a platform-only batch; or, once a refusal is printed, its exit code. Given ``batch_id``, a
    batch that is not the accepted batch taken first refuses.

    The parts are the record's own (card 9, point 27). The platform part's changes are in the
    order of main's first-parent chain from PREV, and a platform change off that chain, or a
    platform change last on it that was not recorded last, refuses the release (see
    _chain_order). NEW is the merge commit of the last platform change, or PREV for a batch with
    no platform change, so NEW is never an owner app commit (point 29)."""
    found = _root_settings()
    if isinstance(found, int):
        return found
    root, settings = found

    try:
        batches, live, _finished = _record()
    except _UnreadableRecord as error:
        return _refuse(str(error))
    accepted = [batch for batch in batches if batch["state"] == "accepted"]
    if not accepted:
        return _refuse("no batch is accepted, so there is nothing to release")
    batch = accepted[0]
    if batch_id is not None and batch["batch_id"] != batch_id:
        return _refuse(
            f"batch {batch_id} is not the accepted batch a release run takes first"
            f" (batch {batch['batch_id']} is)"
        )
    # What the guards read from the record is decoded before the adapters are built or anything
    # is printed: the batch's changes, NEW, the last one's merge commit, and PREV, the NEW of the
    # last released batch once one was released (S-B).
    try:
        merges = _merges(batch)
        if any(other["state"] == "released" for other in batches):
            live = _text(live, "the last released batch has no NEW")
        platform, app = _batch_parts(batch)
        if app:
            app_merges = _merges({**batch, "members": app})
            merges = _merges({**batch, "members": platform}) if platform else []
    except _UnreadableRecord as error:
        return _refuse(str(error))
    new = merges[-1].commit if merges else live
    # The guards only read; the actions are built from the same settings, as the release will.
    reader, actions = _adapters(root, settings, new or "")
    try:
        prev = live or reader.checkout_head()
    except Exception as error:
        return _refuse(
            f"the checkout's head could not be read, so PREV is unknown"
            f" ({type(error).__name__}: {error})"
        )
    merges, refusals = _chain_order(reader, prev, merges, platform)
    if refusals:
        return _refuse(*refusals)
    if new is None:  # no platform change, and no batch released yet: NEW is the head just read
        new = prev
        reader, actions = _adapters(root, settings, new)
    pins = Pins(new=new, prev=prev)
    if not app:  # platform-only: no owner app adapter (point 31)
        return batch, merges, pins, reader, actions, settings, None
    container = settings["workspace_container"]
    app_reader = LiveOwnerAppReader(
        container=container, label=REVISION_LABEL, platform=reader,
        recorded=[merge.commit for merge in app_merges],
    )
    # APP_PREV: the APP_NEW of the owner app part released last, read only, or while none was,
    # the running container's revision label. Neither is guessed: nothing is written yet.
    try:
        app_prev = _last_released_app()
    except _UnreadableRecord as error:
        return _refuse(str(error))
    if app_prev is None:
        try:
            app_prev = app_reader.running_revision_label()
        except Exception as error:  # its text could name a path: its type only
            return _refuse(
                "the owner app container's revision label could not be read, so APP_PREV is"
                f" unknown ({type(error).__name__})"
            )
        if not app_prev:
            return _refuse("the owner app container shows no revision label, so APP_PREV is unknown")
    part = _OwnerAppPart(OwnerAppHost(container=container, label=REVISION_LABEL), actions)
    owner_app = _OwnerApp(Pins(new=app_merges[-1].commit, prev=app_prev), app_merges, app_reader, part)
    return batch, merges, pins, reader, actions, settings, owner_app


def _batch_parts(batch: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The batch's platform part and owner app part, by the record's own rule (card 9, point 27).
    A record whose changes name no PR has no owner app change: each is a platform change, as
    every change was before card 9, which read no PR here."""
    members = batch["members"]
    if all("pr_url" in member for member in members):
        return release_ledger._parts(members)
    return members, []


def _last_released_app() -> str | None:
    """The APP_NEW of the batch whose owner app part was released last, read from the release
    record read-only, as _record reads it; None while none was. An error raises _UnreadableRecord."""
    path = release_ledger.ledger_path()
    try:
        conn = sqlite3.connect(
            f"{path.absolute().as_uri()}?mode=ro",
            uri=True,
            isolation_level=None,
            timeout=_BUSY_TIMEOUT_MS / 1000,
        )
        conn.row_factory = sqlite3.Row
        try:
            with release_ledger._read_txn(conn):
                return release_ledger.last_released_app(conn)
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as error:
        raise _unreadable(f"{type(error).__name__}: {error}") from error


class _OwnerAppPart:
    """The owner app part as the owner app runner drives it (point 31 a): the moves and readbacks
    of the owner app container, and R6, ``workspace_reads_ok``, of the actions themselves. R6 is
    never read through _Host, which refuses each action until the release's own pause is in
    place, and an owner-app-only release has no pause."""

    def __init__(self, container: OwnerAppHost, actions: ReleaseHostActions) -> None:
        self._container, self._actions = container, actions

    def __getattr__(self, name: str) -> Any:
        return getattr(self._container, name)

    def workspace_reads_ok(self) -> bool:
        return self._actions.workspace_reads_ok()


class _OwnerApp(NamedTuple):
    """A batch's owner app part: the app pins, the recorded merges of its changes, the live owner
    app reader and the part."""

    pins: Pins
    merges: list[RecordedMerge]
    reader: LiveOwnerAppReader
    part: _OwnerAppPart


def _app_preflight(batch_id: int, app: _OwnerApp) -> tuple[list[str], int]:
    """The owner app guards of prepare (point 41): print both owner app versions, then each owner
    app guard with its rule and result, but for G3, G4 and G5 that the run asks them after its
    fetch, without asking them (decision N1). Returns the guards asked that failed, and how many
    were asked."""
    print(f"Batch {batch_id}: APP_PREV {app.pins.prev}, APP_NEW {app.pins.new}")
    failed, asked = [], 0
    # The merged registry, in its order, and its fail-closed evaluator, as the merged pass asks
    # each guard; G3 to G5 are chosen out before any is asked, so no read of the owner app copy's
    # history is made before the run's fetch.
    for guard, rule, check in release_owner_app_guards.GUARDS:
        if guard in _AFTER_FETCH:
            print(
                f"Owner app {guard} is asked by the run after its fetch, which brings APP_NEW"
                f" into the owner app copy: {rule}"
            )
            continue
        asked += 1
        ok = release_owner_app_guards._holds(check, app.reader, app.pins, app.merges, BUILD_RESERVE_BYTES)
        print(f"Owner app {guard} {'passed' if ok else 'failed'}: {rule}")
        if not ok:
            failed.append(guard)
    return failed, asked


def _preflight(
    batch: dict[str, Any], merges: list[RecordedMerge], pins: Pins, reader: LiveHostReader
) -> list[str]:
    """Card 4's preflight: print both versions, then ask the host every guard and print each
    result in plain words. Returns the guards that failed."""
    print(f"Batch {batch['batch_id']}: PREV {pins.prev}, NEW {pins.new}")
    failed = []
    for guard, rule, check in GUARDS:
        # Every guard is asked, as in release_guards.prepare. A read that raises fails its guard
        # and keeps its cause, as a readback does in the runner.
        try:
            ok, cause = bool(check(reader, pins, merges)), ""
        except Exception as error:
            ok, cause = False, f" (could not check: {type(error).__name__}: {error})"
        print(f"{guard} {'passed' if ok else 'failed'}: {rule}{cause}")
        if guard == "G9" and not ok and not cause:
            print(f"    {_ROLLED_BACK}")
        if guard == "G12" and not ok:
            print(f"    {_not_as_locked(reader)}")
        if not ok:
            failed.append(guard)
    return failed


def _not_as_locked(reader: LiveHostReader) -> str:
    """G12's failure in plain words: the packages the environment does not hold as locked, at most
    as many as a readback names, or why the comparison could not be read."""
    try:
        differences = list(reader.environment_lock_differences())
    except Exception as error:
        return f"The environment could not be compared with the lock ({type(error).__name__}: {error})."
    shown, more = release_runner.DIFFERENCES_SHOWN, len(differences) - release_runner.DIFFERENCES_SHOWN
    return (
        "Not as locked: " + "; ".join(differences[:shown]) + (f"; and {more} more" if more > 0 else "") + "."
    )


def run(batch_id: int | None = None) -> int:
    """Release the accepted batch between a pause and a resume, in card 5's order.

    First, before any other step, remove every HERMES_KANBAN variable from the run's environment,
    so no board context reaches the release or a process it starts. Given ``batch_id``, as the
    release unit gives it, the run releases only that batch, and refuses and writes nothing unless
    it is the accepted batch a run takes first: a restart of the unit never takes another batch.
    A batch the record shows releasing or failed, whose release stopped midway, goes straight to
    ``recover`` instead (card 7). The run holds the host lock from before its first read of the
    record until it ends (see _locked): while another run or recovery holds it, the run refuses
    at once and writes nothing.

    Mark the batch releasing with both versions, fetch NEW and save the named configuration
    snapshot, and run prepare's preflight. A pause already in place, or a failed guard other than
    G10, refuses the release and pauses nothing. Otherwise publish the pause (S-A), whole, with the
    release reason and a release token, wait until the merged G10 holds, and run the merged runner
    for the batch's tier: tier 2 when a change has tier 2 or no recorded tier, forward only
    otherwise. The pause is read back after its publication and again just before the runner,
    which asks every guard again before it stops anything. Then record the outcome and resume,
    except after a failed outcome: the platform stays paused for a person.

    SIGINT and SIGTERM only set a stop flag, read after the pause's publication, at every drain
    poll and just before the runner, where it refuses the release; from then on the runner's own
    outcome stands. The runner's first unit stop reads the pause again and refuses the release
    for good unless it is the release's own. A runner result that never comes back fails it midway.

    G12 only reads, so it is asked first, before the begin commit, the fetch and the
    configuration snapshot: an environment not as locked is refused with nothing written. The
    preflight asks it again, and the runner just before the cutover.

    Returns 0 when the batch was released, 1 otherwise, and 1 when the release's own pause is
    still in place after its removal. A run that returns 0 for a released batch then starts the
    owner journeys once (see _start_journeys), and first, when the batch has an owner app part,
    runs the hourly page check once and tells the owner its line (see _check_pages); neither the
    check nor the start changes the outcome nor the exit status nor the pause. A run whose batch
    was restored returns release_unit's RESTORED_EXIT_STATUS instead, also when its pause could not
    be read or removed, so the release unit does not start it again.
    """
    for name in [name for name in os.environ if name.startswith("HERMES_KANBAN")]:
        del os.environ[name]
    return _locked(_run, batch_id)


def _run(batch_id: int | None) -> int:
    """``run`` under the host lock."""
    if batch_id is not None and _unfinished(batch_id):
        return _recover(batch_id)
    inputs = _inputs(batch_id)
    if isinstance(inputs, int):  # refused before anything was written
        return inputs
    _batch, merges, pins, reader, actions, _settings, _app = inputs
    # G12 only reads: an environment not as locked is refused before anything is written. A batch
    # with no platform part asks no platform guard (card 9, point 35 g).
    [(guard, rule, check)] = [entry for entry in GUARDS if entry[0] == "G12"]
    if merges and not check(reader, pins, merges):
        print(f"{guard} failed: {rule}")
        print(f"    {_not_as_locked(reader)}")
        return _refuse(_guards_failed([guard]))
    token = secrets.token_hex(16)  # the release token: only the release's own pause carries it
    host = _Host(reader, actions, token)
    # The handlers only set the host's stop flag. They are in place before the begin commit, and
    # the caller's are back only once the outcome is recorded and the pause's removal read back.
    previous = {
        signum: signal.signal(signum, host.stop) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        return _release(inputs, host, token)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler or signal.SIG_DFL)


def _release(inputs: tuple[Any, ...], host: _Host, token: str) -> int:
    """``run`` from the begin commit to the readback of the pause's removal, under its handlers,
    and then, for a released batch that returns 0, the page check after its owner app part (card
    12) and the start of the owner journeys.

    A batch with an owner app part runs it after its platform part released, under the same
    pause; with no platform part, after the begin commit and with no pause (card 9, points 35 and
    36). An owner app part refused or restored after it takes the released platform part back to
    PREV before the outcome (card 10). Only a batch with a platform part fetches NEW, pauses, sends
    a route line or delivers skills."""
    batch, merges, pins, _reader, actions, _settings, app = inputs
    batch_id, reason = batch["batch_id"], f"release {batch['batch_id']}"
    try:
        conn = release_ledger.connect()
    except (OSError, sqlite3.Error) as error:
        return _refuse(f"the release record could not be opened ({type(error).__name__}: {error})")
    with contextlib.closing(conn):
        versions = {} if app is None else {"app_prev": app.pins.prev, "app_new": app.pins.new}
        try:
            release_ledger.begin_release(conn, batch_id, prev=pins.prev, new=pins.new, **versions)
        except (ValueError, sqlite3.Error) as error:
            return _refuse(f"batch {batch_id} could not begin its release ({error})")
        if not merges:  # owner-app-only: a pause in place refuses it (decision Q5 b)
            if estop.is_engaged():
                print("Refused: the platform is already paused.")
                outcome = "refused"
            else:
                outcome = _app_part(batch_id, app, host)
        else:
            outcome, job_script, readbacks = _platform_part(inputs, host, token)
            if outcome == "released" and app is not None:  # under the platform part's pause
                part = _app_part(batch_id, app, host)
                if part in ("refused", "restored"):
                    outcome = _take_back(host, pins, job_script, part)
                elif part != "released":  # failed: the recovery reads both parts
                    outcome = "failed"
        release_ledger.finish_release(conn, batch_id, outcome=outcome)
        paused = " The platform stays paused." if outcome == "failed" and merges else ""
        _tell_owner(f"Release {batch_id} {_OUTCOMES[outcome]}.{paused}")
        if merges and outcome == "released" and (line := _route_line(batch_id, actions.planned_routes)):
            _tell_owner(line)
        # Gone back because a route did not prove itself: the route, the role and the verdict
        # word, never a path or a key (plan 2.6).
        if merges and outcome == "restored" and (line := release_runner.route_not_proven(readbacks)):
            _tell_owner(f"{line} Nothing was changed.")
    # S-A: lift only the release's own pause, the one with its token, unless the outcome failed;
    # an owner's pause stays. One written between the token's read and the removal goes with it,
    # by design: the owner page then shows the platform running, and the owner can pause again.
    # The removal is read back, and never tried again.
    state = estop.get_state()
    own = _final_token()
    lift = outcome != "failed" and own == token
    if lift:
        estop.disengage()
    print(f"Batch {batch_id} {_OUTCOMES[outcome]}.")
    after = _final_token() if lift else own
    # A restored batch is final whatever its pause shows: the release unit does not start it again.
    failure = release_unit.RESTORED_EXIT_STATUS if outcome == "restored" else 1
    if after is _UNREADABLE:  # the release cannot know whether its own pause is still in place
        print("The pause could not be read: the platform may still be paused by this release.")
        return failure
    if state is not None and not lift:
        print(f"The platform stays paused ({state['reason'] or 'no reason given'}).")
    elif lift and after == token:  # the removal failed: the release's own pause is in place
        print(
            f"The platform is still paused ({reason}): the release could not remove its pause"
            f" at {estop.sentinel_path()}."
        )
        return failure
    if outcome == "restored":
        return release_unit.RESTORED_EXIT_STATUS
    if outcome != "released":
        return 1
    if merges:
        _deliver_skills(batch_id, actions)
    if app is not None:  # card 12: the page check's browser is done before the journeys start theirs
        _check_pages(batch_id)
    _start_journeys()
    return 0


def _platform_part(
    inputs: tuple[Any, ...], host: _Host, token: str
) -> tuple[str, release_job_script.JobScriptMove | None, Sequence[release_runner.Readback]]:
    """The platform part of a run, the steps of before card 9: from the fetch of NEW to the
    platform runner's result, under the release's own pause once published; returns its outcome,
    the job script move the runner was given, which a take-back is given too (card 10), and the
    runner's readbacks."""
    batch, merges, pins, reader, actions, settings, _app = inputs
    reason = f"release {batch['batch_id']}"
    refusals, result, job_script = [], None, None
    try:
        actions.fetch(pins.new)
        actions.save_config_snapshot(pins.new)
        failed = [guard for guard in _preflight(batch, merges, pins, reader) if guard != "G10"]
        if estop.is_engaged():
            refusals.append("the platform is already paused")
        if failed:
            refusals.append(_guards_failed(failed))
        if not refusals:  # from the snapshot saved above: the bytes the write reads
            actions.planned_routes = _snapshot_plan(
                get_default_hermes_root(), settings, reader, pins
            )
            # The routes readback asks the local listener, at the address the owner write
            # watch's rule reads, here before the units stop: unknown, a plan that adds a route
            # refuses.
            if release_runner.adds_routes(actions.planned_routes):
                actions.listener_base = _listener_base()
            # The batch's job script move, bound to NEW and checked before any pause: an
            # invalid or mismatched one refuses here, with nothing changed.
            job_script = _job_script(get_default_hermes_root(), settings, reader, pins)
        # The publication refuses an owner's pause written since that read, too.
        if not refusals and not _pause(reason, token):
            refusals.append("the platform is already paused")
        if not refusals:
            _hold(token, host.stopped)
            _drain(reader, pins, merges, settings["drain_poll_seconds"], host)
            # Every member's tier, an owner app member's too (decision Q5 a).
            tier = max(m["tier"] if m["tier_recorded"] else 2 for m in batch["members"])
            _hold(token, host.stopped)
            moved = {} if job_script is None else {"job_script": job_script}
            result = run_release(host, pins, tier, merges, **moved)
            if result.outcome != "refused" and not host.cut_over:
                # At its first unit stop the pause was not the release's own: nothing moved.
                result = None
                raise _Stopped("stopped before cutover")
    except _Stopped as stop:
        refusals.append(str(stop))
    except Exception as error:  # an action, or a read in the drain or the fresh guards (F5)
        refusals.append(f"a step before the cutover failed ({type(error).__name__}: {error})")
    if host.cut_over and result is None:
        # From the first unit stop on, a runner result that never came back is never a
        # refusal: the release failed midway and stays paused for its recovery (card 7).
        outcome = "failed"
        print("The release failed after the cutover (stopped midway).")
    else:
        if result is not None and result.outcome == "refused":
            fresh = [check.guard for check in result.guards if not check.ok]
            refusals.append(f"{_guards_failed(fresh)} when asked again before the stop")
        outcome = "refused" if result is None else result.outcome
        for refusal in refusals:
            print(f"Refused: {refusal}.")
        if result is not None:
            _print_readbacks(result.readbacks)  # none when the fresh guards refused
        if result is not None and result.error:
            print(f"The release failed after the cutover ({result.error}).")
            for error in result.restore_errors:
                print(f"    Going back, a step failed too: {error}")
    return outcome, job_script, () if result is None else result.readbacks


def _app_part(batch_id: int, app: _OwnerApp, host: _Host) -> str:
    """The owner app part (card 9, point 32): the fetch of APP_NEW, the build of its image, the
    move of the hourly page check, then the owner app runner; returns its outcome.

    A refusal before the runner, the stop flag's included, moves no container. The build folder
    goes, with the archive and the build log, whatever the fetch, the build and the move gave. A
    refused or restored part puts back the page check its move moved, once; a released part
    removes the old images; a failed part keeps both for its recovery."""
    pins = app.pins
    print(f"Batch {batch_id}: APP_PREV {pins.prev}, APP_NEW {pins.new}")
    refusal, archive, moved = None, None, False
    try:
        archive = release_owner_app_source.fetch_source(pins.new)
        built = release_owner_app_build.build_image(
            archive, pins.new, app.reader, pins, app.merges, log=archive.parent / "build.log"
        )
        print(
            f"Owner app image {built.image} built: Docker's free space was"
            f" {_bytes(built.free_before)} before the build and is {_bytes(built.free_after)} after it."
        )
        release_owner_app_page_check.move(pins.new, archive)
        moved = True
    except GitHubTransportError as error:
        refusal = f"the owner app source could not be fetched ({error.reason})"
    except release_owner_app_build.BuildRefused as error:  # its reason and its detail
        refusal = f"the owner app image could not be built ({error})"
    except release_owner_app_page_check.PageCheckRefused as error:
        refusal = f"the hourly page check could not be moved ({error.reason})"
    except Exception as error:  # its text could name a path or a key file: its type only
        refusal = _APP_STEP_FAILED.format(type(error).__name__)
    finally:
        if archive is not None:
            shutil.rmtree(archive.parent, ignore_errors=True)
    if refusal is None and not host.stopped:  # card 11: the journeys stack rehearses the built image before production
        refusal = release_owner_app_rehearsal.rehearse(
            built.image, pins, release_owner_app_rehearsal.release_settings, _journey_settings
        )
    if refusal is None and host.stopped:  # a stop signal in those steps takes effect here
        refusal = "stopped before cutover"
    if refusal is not None:
        print(f"Refused: {refusal}.")
        outcome = "refused"
    else:
        try:
            result = release_owner_app_runner.run_owner_app(app.part, app.reader, pins, app.merges)
        except Exception:
            # A result that never came back is failed, as the platform runner's is: the recovery
            # reads which version the container runs.
            outcome = "failed"
            print("The release failed after the cutover (stopped midway).")
        else:
            outcome = result.outcome
            if outcome == "refused":
                fresh = [check.guard for check in result.guards if not check.ok]
                print(f"Refused: owner app {_guards_failed(fresh)}.")
            _print_readbacks(result.readbacks)
            if result.error:
                print(f"The release failed after the cutover ({result.error}).")
                for error in result.restore_errors:
                    print(f"    Going back, a step failed too: {error}")
    if outcome == "released":
        try:
            cleaned = release_owner_app_cleanup.remove_old_images(pins.prev, pins.new, app.reader)
        except release_owner_app_cleanup.CleanupRefused as error:
            print(f"Old owner app images were not removed ({error.reason}).")
        except Exception as error:  # its text could name a path: its type only
            print(f"Old owner app images were not removed ({type(error).__name__}).")
        else:
            print(
                f"Old owner app images: {len(cleaned.removed)} removed, {len(cleaned.failed)} failed;"
                f" the prune {'went through' if cleaned.pruned else 'failed'};"
                f" Docker's free space is {_bytes(cleaned.free_after)} after it."
            )
    elif outcome in ("refused", "restored") and moved:
        _move_back(pins.new)
    return outcome


def _move_back(commit: str) -> None:
    """Put back the hourly page check of before ``commit``, once. A refusal or an error prints one
    line and changes no outcome (card 9, point 44 k)."""
    try:
        release_owner_app_page_check.move_back(commit)
    except release_owner_app_page_check.PageCheckRefused as error:
        print(f"The hourly page check was not moved back ({error.reason}).")
    except Exception as error:  # its text could name a path: its type only
        print(f"The hourly page check was not moved back ({type(error).__name__}).")


def _take_back(
    host: _Host, pins: Pins, job_script: release_job_script.JobScriptMove | None, part: str
) -> str:
    """Take the released platform part back to PREV, once, after the owner app part was ``part``,
    refused or restored (card 10): on the host and with the pins and job script move of the
    platform part, or of its recovery. Returns restored or failed. Its readback of PREV prints as
    the runner's do; a restore error prints its type only, or the runner's own reason, as its text
    can name a path or an address."""
    print(f"The owner app part was {part}: the platform goes back to PREV {pins.prev}.")
    result = release_runner.take_back(host, pins, job_script=job_script)
    _print_readbacks(result.readbacks)
    for error in result.restore_errors:
        print(f"    Going back, a step failed too: {error.partition(':')[0]}")
    return result.outcome


def _bytes(value: int | None) -> str:
    """A free space Docker reported, or "unknown" when it was not read."""
    return "unknown" if value is None else f"{value} bytes"


def _tell_owner(line: str) -> None:
    """Send ``line`` to the release root's owner on Telegram, whatever profile is sticky; a send
    that fails or is interrupted prints its cause and no more."""
    try:
        # Pinned: a bare child would follow the sticky active_profile, not the root's owner.
        env = {
            **os.environ,
            "HERMES_HOME": str(get_default_hermes_root()),
            "HERMES_SUPERVISED_CHILD": "1",
        }
        sent = subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "send", "--to", "telegram", "--file", "-"],
            input=line,
            capture_output=True,  # its text could carry the bot token: it is never shown
            text=True,
            timeout=60,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        print(f"The owner was not told: the send timed out after {error.timeout} seconds.")
    except KeyboardInterrupt:
        # The outcome is recorded and a recovery has no signal handler: its last steps must run.
        print("The owner was not told: the send was interrupted.")
    except Exception as error:  # whatever goes wrong here, the release's outcome stands
        print(f"The owner was not told: the send could not start ({type(error).__name__}).")
    else:
        if sent.returncode:
            print(f"The owner was not told: the send exited with status {sent.returncode}.")


def _route_line(batch_id: int, plan: RoutePlan) -> str:
    """The owner's line for the route entries a plan changed; it imports nothing (K6)."""
    if not plan.changes:
        return ""
    parts = []
    for verb, pairs in (
        ("added", [(change.role, entry) for change in plan.changes for entry in change.add]),
        ("removed", [(change.role, entry) for change in plan.changes for entry in change.remove]),
    ):
        roles: dict[str, list[str]] = {}
        for role, entry in pairs:
            roles.setdefault(entry, []).append(role)
        if roles:
            groups = "; ".join(f"{entry} for {', '.join(names)}" for entry, names in roles.items())
            head = "It" if parts else f"Release {batch_id}"
            noun = "entry" if len(roles) == 1 else "entries"
            parts.append(f"{head} {verb} {len(roles)} route {noun}: {groups}.")
    if plan.notes:
        kept = "; ".join(f"{note.entry} for {note.role} ({note.reason})" for note in plan.notes)
        parts.append(f"Left as they are: {kept}.")
    return " ".join(parts)


def _names_a_file(text: str) -> bool:
    """True when the send command takes a quoted file out of ``text``: a ``MEDIA:`` tag whose quoted path, normalized as
    the command does (``_normalize_media_tag_path``) and expanded, is not empty and is followed by a boundary."""
    for match in _FILE_DIRECTIVE.finditer(text):
        path = match.group("path").strip()
        if len(path) >= 2 and path[0] == path[-1] and path[0] in "`\"'":
            path = path[1:-1].strip()
        path = path.lstrip("`\"'").rstrip("`\"',.;:)}]")
        if path:
            try:
                os.path.expanduser(path)
            except (OSError, RuntimeError, ValueError):
                continue
            return True
    return False


def _technical(text: str, identifiers: set[str]) -> bool:
    """True when ``text`` holds, in any case, an internal role name (one of ``identifiers``), a path, a
    card id, a file directive or the word marker; a plain substring match, so a false hit only shows the harmless phrase."""
    folded = text.casefold()
    return (_CARD_ID.search(text) is not None or "marker" in folded or "/" in text or "\\" in text
            or _names_a_file(text)
            or _is_home_path(text) or text in (".", "..") or any(name in folded for name in identifiers))


def _is_home_path(text: str) -> bool:
    """A home reference: a first token (up to the first whitespace) that is ``~user`` with no formatting mark after the
    tilde, whatever words follow, or a name that is exactly ``~``. Any other leading tilde is a mark."""
    if not text.startswith("~"):
        return False
    token = text.split(None, 1)[0]
    if token == "~":
        return text == "~"
    return _FORMATTING_MARKS.search(token, 1) is None


def _plain_skill_name(name: str) -> str:
    """``name`` without its formatting marks, found in the name as it is: what the owner reads, so the
    Telegram sender, which turns marks into formatting or drops them, cannot join the pieces of a name."""
    return _FORMATTING_MARKS.sub("", name)


def _fits_one_telegram_message(text: str) -> bool:
    """Whether the real Telegram sender sends ``text`` as one message: its own formatter, then its own
    splitter at the limit in UTF-16 units. A library that is missing sends nothing, so nothing is split;
    a text the formatter or the counter cannot handle does not fit."""
    try:
        formatted = send_message_senders._telegram_format(text)[0]
        chunks = BasePlatformAdapter.truncate_message(formatted, _TELEGRAM_MESSAGE_LIMIT, len_fn=utf16_len)
    except ImportError:
        return True
    except Exception:
        return False
    return len(chunks) <= 1


def _skills_parts(batch_id: int, roles: list[dict[str, Any]], saved: bool,
                  show_names: bool = True) -> tuple[str, list[str], list[str], list[str]]:
    """The pieces of the owner's skills text, from the entries alone, with plain role names and no
    technical skill name and no formatting mark in a skill name: its first line, the full lines, the count lines of the short form, and the
    last lines. The count the marker holds back is never shown. Without ``show_names`` every skill is the technical-name phrase."""
    identifiers = {name.casefold() for name in (*_ROLE_NAMES, *(entry["role"] for entry in roles)) if name}
    lines, counts = [], []
    unfinished = False
    for entry in roles:
        name = _ROLE_NAMES.get(entry["role"], _OTHER_ROLE)
        if entry["status"] != "refreshed":
            unfinished = True
            line = (f"{name}: this role no longer exists, so it was not refreshed."
                    if entry["reason"] == "unavailable" else
                    f"{name}: the refresh did not finish, so this role keeps its earlier skills until the"
                    " next release.")
            lines.append(line)
            counts.append(line)
            continue
        if entry["updated"]:
            lines.append(f"{name}: {entry['updated']} skill updated." if entry["updated"] == 1
                         else f"{name}: {entry['updated']} skills updated.")
        for key, phrase in (("kept", "kept as it is"), ("refused", "not updated")):
            if entry[key]:
                named = ", ".join(
                    f"{_TECHNICAL_SKILL if not show_names or _technical(item['name'], identifiers) or _technical(plain, identifiers) else plain}"
                    f" ({item['reason'] if item['reason'] in _PLAIN_REASONS else _TECHNICAL_REASON})"
                    for item in entry[key] for plain in [_plain_skill_name(item["name"])])
                lines.append(f"{name}: {phrase}: {named}.")
        if entry["updated"] or entry["kept"] or entry["refused"]:
            counts.append(f"{name}: {entry['updated']} skills updated, {len(entry['kept'])} kept,"
                          f" {len(entry['refused'])} not updated.")
    ending = ["The release itself is done."] * unfinished + ([] if saved else [_RECORD_NOT_SAVED])
    return f"Team skills after release {batch_id}:", lines, counts, ending


def _skills_message(batch_id: int, roles: list[dict[str, Any]], saved: bool) -> str:
    """The full text of the owner's one message about the team's skills, or "" when there is nothing
    to say: no role changed, kept or refused a skill, no refresh failed and the record was saved. With
    nothing but an unsaved record, the one line of the record sentence. Whether it fits in one Telegram
    message is decided later, by ``_skills_to_send``."""
    head, lines, _, ending = _skills_parts(batch_id, roles, saved)
    if not lines:
        return "" if saved else f"{head} {_RECORD_NOT_SAVED}"
    return "\n".join([head, *lines, *ending])


def _text_only_skills_message(batch_id: int, roles: list[dict[str, Any]], saved: bool) -> str:
    """The full text with no skill name: the form the owner gets when the composed text is not safe to send as it is."""
    head, lines, _, ending = _skills_parts(batch_id, roles, saved, show_names=False)
    return "\n".join([head, *lines, *ending])


def _short_skills_message(batch_id: int, roles: list[dict[str, Any]], saved: bool) -> str:
    """The short form of the skills text: a count line for each role that has something to say and no
    skill name; built only when the full text does not fit in one Telegram message."""
    head, _, counts, ending = _skills_parts(batch_id, roles, saved)
    return "\n".join([head, *counts, *ending])


def _extraction_leaves_alone(text: str) -> bool:
    """Whether the send command's own extraction (``BasePlatformAdapter.extract_media``, the one ``send_message_tool``
    runs on the text) finds no file and leaves ``text`` as it is. An extraction that raises is not safe."""
    try:
        media, cleaned = BasePlatformAdapter.extract_media(text)
    except Exception:
        return False
    return not media and cleaned == text


def _skills_to_send(batch_id: int, roles: list[dict[str, Any]], saved: bool, full: str) -> str:
    """Right before the send, the text of the one message: the built ``full`` text when the real
    Telegram formatter and splitter keep it in one message and the send command's extraction leaves it
    as it is; else, when only the extraction objects, the same text with no skill name when that is
    safe too and fits (when it is not safe: the one line); else the short per-role form when that is
    safe and fits; else one line that sends the owner to the release record."""
    if not full:
        return full
    if _extraction_leaves_alone(full):
        if _fits_one_telegram_message(full):
            return full
    else:
        text_only = _text_only_skills_message(batch_id, roles, saved)
        if _extraction_leaves_alone(text_only):
            if _fits_one_telegram_message(text_only):
                return text_only
        else:
            return _one_line_skills_message(batch_id, saved)
    short = _short_skills_message(batch_id, roles, saved)
    if _extraction_leaves_alone(short) and _fits_one_telegram_message(short):
        return short
    return _one_line_skills_message(batch_id, saved)


def _one_line_skills_message(batch_id: int, saved: bool) -> str:
    return " ".join([f"Team skills after release {batch_id}: many roles changed, see the release record.",
                     "The release itself is done.", *([] if saved else [_RECORD_NOT_SAVED])])


def _tell_owner_about_skills(prepare: Callable[[], str]) -> None:
    """Prepare the skills text with ``prepare`` and send it when it is not empty. Whatever goes wrong
    or interrupts it, even a KeyboardInterrupt or a SystemExit, the message is not sent and the
    outcome, the exit status and the pause of the release or the recovery stay as they are; the
    journal shows only the error type."""
    try:
        if text := prepare():
            _tell_owner(text)
    except BaseException as error:
        print(f"The owner was not told about the skills ({type(error).__name__}).")


def _deliver_skills(batch_id: int, actions: ReleaseHostActions) -> None:
    """After a released batch, run the approved skill delivery in every role the gateway serves,
    the root first: the role's seeding with its full result, one role at a time. One
    ``skills_delivered`` row records each role (names, reasons and counts, never a path). The owner
    is told only when a role's skills changed or its refresh failed, in plain role names (see
    ``_skills_message``). A named role deleted since the list was read gets no sync and fails as
    unavailable. An error, a missing result or the time limit fails only that role, and the journal
    shows only the type of an error. Nothing here raises, and nothing changes the outcome, the exit
    status or the pause."""
    try:
        homes = [Path(home) for home in actions._served_homes()]
    except (Exception, KeyboardInterrupt) as error:
        print(f"The skills were not delivered: the role list could not be read ({type(error).__name__}).")
        _tell_owner_about_skills(lambda: f"Team skills after release {batch_id}: the list of roles could not"
                                 " be read, so no role was refreshed. The release itself is done.")
        return
    roles = []
    for index, home in enumerate(homes):
        role = "default" if index == 0 else home.name
        entry = {"role": role, "status": "failed", "updated": 0, "kept": [], "refused": [],
                 "not_seeded_by_marker": 0, "reason": "no result"}
        try:
            if index and (named_profile_is_deleted(home) or not home.is_dir()):
                # Deleted since the role list was read: its sync would create the home again.
                roles.append({**entry, "reason": "unavailable"})
                continue
            result = seed_profile_skills(home, quiet=True, full_result=True)
            if isinstance(result, dict):  # None: a non-zero exit, unreadable output or the time limit
                entry = {
                    "role": role, "status": "refreshed", "updated": len(result["updated"]),
                    "kept": [{"name": str(item["name"]), "reason": str(item["reason"])}
                             for item in result["kept"]],
                    "refused": [{"name": str(item["name"]), "reason": str(item["reason"])}
                                for item in result["refused"]],
                    "not_seeded_by_marker": int(result.get("not_seeded_by_marker", 0)),
                }
        except (Exception, KeyboardInterrupt) as error:
            entry["reason"] = type(error).__name__
            print(f"The skills of role {role} were not refreshed ({type(error).__name__}).")
        roles.append(entry)
    refreshed = sum(entry["status"] == "refreshed" for entry in roles)
    payload = {"roles": roles, "refreshed": refreshed, "failed": len(roles) - refreshed}
    try:
        with contextlib.closing(release_ledger.connect()) as conn:
            release_ledger.record_skill_delivery(conn, batch_id, payload)
        saved = True
    except (Exception, KeyboardInterrupt) as error:
        print(f"The skill record could not be saved ({type(error).__name__}).")
        saved = False
    _tell_owner_about_skills(lambda: _skills_to_send(batch_id, roles, saved, _skills_message(batch_id, roles, saved)))


def _check_pages(batch_id: int) -> None:
    """After a released owner app part, before the journeys start their own browser on Server 1: the
    hourly page check once, and its one line to the owner (card 12). Neither the check nor the send
    changes the outcome, the exit status, the record or the pause."""
    _tell_owner(release_owner_app_after.check_pages(batch_id))


def _start_journeys() -> None:
    """After a release that ended released, with exit 0, start the owner journeys once: run
    scripts/journeys/start.sh of this checkout (the released commit, once the checkout has moved)
    with the entries of journeys/settings in the root home added to its environment. Without that
    file the journeys are not set up: nothing starts and nothing is said. A file that breaks a rule
    starts nothing and tells the owner so in one fixed line. A start that ends with a status, or
    at its time limit, tells the owner why in one line; one that raises prints only the type of
    its error. None of it changes the release, and no value of the file is ever shown."""
    try:
        _run_journeys()
    except Exception as error:  # whatever goes wrong here, the release's outcome stands
        print(f"The journeys were not started: the start failed ({type(error).__name__}).")


def _run_journeys() -> None:
    root = get_default_hermes_root()
    try:
        settings = _journey_settings(root / "journeys" / "settings")
    except ValueError:  # its message names a rule, never a value
        print(_JOURNEYS_NOT_VALID)
        _tell_owner(_JOURNEYS_NOT_VALID)
        return
    if settings is None:
        return
    folder, path = str(Path(sys.executable).parent), os.environ.get("PATH")
    env = {
        **os.environ,
        **settings,
        # Pinned as the owner's send is: a bare child would follow the sticky active_profile.
        "HERMES_HOME": str(root),
        "PATH": f"{folder}{os.pathsep}{path}" if path else folder,
    }
    try:
        done = subprocess.run(
            [str(get_project_root() / "scripts" / "journeys" / "start.sh")],
            capture_output=True,  # only its first line is read; run() ends the wait at the limit
            text=True,
            timeout=_JOURNEYS_SECONDS,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        status, output = None, error.stdout
    else:
        status, output = done.returncode, done.stdout
    if status == 0:
        if line := _first_line(output):
            print(line)
        return
    _tell_owner(f"Journeys not started: {_journeys_reason(output)}")


def _journey_settings(path: Path) -> dict[str, str] | None:
    """The settings file at ``path`` as name to value, or None when there is no file. Raise
    ValueError, with a message that holds no value, for anything else that is not a plain file of
    at most _JOURNEYS_MAX_BYTES whose lines all follow the rules."""
    try:
        # No link is followed and no pipe is waited for: only a plain file is read.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError:
        raise ValueError("the settings file cannot be opened as a plain file") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("the settings file is not a plain file")
        data = b""
        while len(data) <= _JOURNEYS_MAX_BYTES:  # one byte past the limit shows it is passed
            chunk = os.read(fd, _JOURNEYS_MAX_BYTES + 1 - len(data))
            if not chunk:
                break
            data += chunk
    except OSError:
        raise ValueError("the settings file cannot be read") from None
    finally:
        os.close(fd)
    if len(data) > _JOURNEYS_MAX_BYTES:
        raise ValueError("the settings file is too large")
    text = data.decode("utf-8")  # a ValueError too, when it is not UTF-8
    if "\0" in text:
        raise ValueError("the settings file holds a NUL byte")
    lines = text.removesuffix("\n").split("\n") if text else []
    settings: dict[str, str] = {}
    for line in lines:
        name, equals, value = line.partition("=")
        body = name[len(_JOURNEYS_PREFIX) :]
        if (
            not equals
            or not name.startswith(_JOURNEYS_PREFIX)
            or not set(body) <= _JOURNEYS_NAME_CHARS
            or name in settings
        ):
            raise ValueError("a line of the settings file breaks a rule")
        settings[name] = value
    return settings


def _journeys_reason(output: object) -> str:
    """The text after "Refused: " in the first line of the start's output, when it is there and has
    at most _JOURNEYS_REASON_MAX characters; otherwise the fixed text."""
    line = _first_line(output)
    reason = line[len(_JOURNEYS_REFUSED) :] if line.startswith(_JOURNEYS_REFUSED) else ""
    return reason if 0 < len(reason) <= _JOURNEYS_REASON_MAX else _JOURNEYS_FAILED


def _first_line(output: object) -> str:
    """The first line of what a process printed, without its line end or the blanks after it: text,
    the bytes read before a time limit ended it, or nothing."""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    return output.split("\n", 1)[0].rstrip() if isinstance(output, str) else ""


def _print_readbacks(readbacks: Sequence[release_runner.Readback]) -> None:
    """One line for each readback the runner kept, in order: the version it expected, and how
    each check read. A read that raised shows its error's type only, as its message can name a
    path or an address. The release record keeps only the outcome."""
    for number, readback in enumerate(readbacks, 1):
        checks = ", ".join(
            f"{name} held" if held else f"{name} failed" + (
                f" with {readback.errors[name].partition(':')[0]}" if name in readback.errors else ""
            )
            for name, held in readback.checks.items()
        )
        print(
            f"Readback {number} of {len(readbacks)}, expecting {readback.expected}:"
            f" {'held' if readback.ok else 'failed'} ({checks})."
        )


def _guards_failed(guards: list[str]) -> str:
    return f"release guard{'s' * (len(guards) > 1)} {', '.join(guards)} failed"


def _drain(
    reader: LiveHostReader, pins: Pins, merges: list[RecordedMerge], seconds: float, host: _Host
) -> None:
    """Wait until the merged G10 holds, asking it every ``seconds``. The wait has no time limit
    of its own (decision B): the host's stop flag, read at every poll, ends it."""
    [check] = [check for guard, _rule, check in release_guards.GUARDS if guard == "G10"]
    while not check(reader, pins, merges):
        if host.stopped:
            raise _Stopped("stopped before cutover")
        time.sleep(seconds)


class _Host:
    """The live reader and actions as the one release host the runner asks. A name the actions
    have is theirs, so ``checkout`` is the move; every other name is the reader's.

    The host also holds the run's stop flag, which its SIGINT and SIGTERM handler only sets. Until
    the cutover, it hands an action over only while the release's own pause is in place, read each
    time: the runner's first unit stop, after the fresh guards, reads it and marks the cutover. A
    pause that is not the release's own refuses that action, and the refusal is final: every later
    action is refused too, without reading the pause again, so the runner has no unit to stop and
    no move back.
    """

    def __init__(self, reader: LiveHostReader, actions: ReleaseHostActions, token: str) -> None:
        self._reader, self._actions, self._release_token = reader, actions, token
        self.cut_over = self.stopped = self.refused = False

    def __getattr__(self, name: str) -> Any:
        owner = self._actions if hasattr(self._actions, name) else self._reader
        if owner is self._actions and not self.cut_over:
            if self.refused or _token() != self._release_token:
                self.refused = True  # for the rest of the run: the pause is not read again
                raise _Stopped("stopped before cutover")
            self.cut_over = name == "stop_units"
        return getattr(owner, name)

    def stop(self, signum: int, frame: Any) -> None:
        self.stopped = True


class _Stopped(BaseException):
    """A stop signal, or the release's pause gone before the cutover, ended the run. Like an
    interrupt, no ``except Exception`` takes it."""


def _pause(reason: str, token: str) -> bool:
    """Publish the pause sentinel whole: estop's payload and the release token are written to a
    temporary file beside it, which is then linked to the sentinel's name. The link fails when a
    pause is in place, so an owner's pause is never written over: False then. Any other failure
    to publish is left to the readback, which refuses. Once created, the temporary file is
    removed; an error of that removal other than a missing file is raised, so the run refuses
    before the cutover, with its type and errno only: its file name and text carry the token."""
    path = estop.sentinel_path()
    temporary = path.with_name(f".{path.name}.{token}")
    payload = {"engaged_at": datetime.now(timezone.utc).isoformat(), "reason": reason}
    created = False
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        created = True
        with os.fdopen(fd, "w", encoding="utf-8") as sentinel:
            sentinel.write(json.dumps({**payload, "release_token": token}, indent=2) + "\n")
        os.link(temporary, path)
    except FileExistsError:
        return False
    except OSError:
        pass
    finally:
        if created:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            except OSError as error:  # its name and text carry the token: type and errno only
                step = "the temporary pause file could not be removed"
                raise type(error)(error.errno, step) from None
    return True


def _token() -> str | None:
    """The release token in the pause sentinel, or None when there is none."""
    with contextlib.suppress(OSError, ValueError, AttributeError):
        return json.loads(estop.sentinel_path().read_text(encoding="utf-8")).get("release_token")
    return None


_UNREADABLE = object()  # the pause sentinel may exist but cannot be read


def _final_token() -> object:
    """The release token for the final removal, which must tell an unreadable sentinel from an
    absent one: None when there is no sentinel or it carries no token (an owner's pause),
    _UNREADABLE when it cannot be read, otherwise the token."""
    try:
        text = estop.sentinel_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return _UNREADABLE
    with contextlib.suppress(ValueError):
        data = json.loads(text)
        return data.get("release_token") if isinstance(data, dict) else None
    return None  # not the release's own sentinel, which is always written whole


def _hold(token: str, stopped: bool = False) -> None:
    """Stop the release before the cutover when ``stopped``, or unless its own pause, with
    ``token``, is in place."""
    if stopped or _token() != token:
        raise _Stopped("stopped before cutover")


def _unfinished(batch_id: int) -> bool:
    """Whether the record shows ``batch_id`` releasing or failed: its release stopped midway. A
    record that cannot be read is the run's to refuse."""
    with contextlib.suppress(_UnreadableRecord):
        batches, _live, _finished = _record()
        state = next((batch["state"] for batch in batches if batch["batch_id"] == batch_id), None)
        return state in _UNFINISHED
    return False


def recover(batch_id: int) -> int:
    """Bring the platform back from a release of ``batch_id`` that stopped midway (card 7), to
    exactly PREV or exactly NEW with a passing readback, and never forward.

    As the run does, first remove every HERMES_KANBAN variable, then take the host lock: while
    another run or recovery holds it, recovery refuses at once and writes nothing. A batch that is
    not releasing or failed refuses. Past three attempts the host is not asked, nor when the count
    begin_recovery returns is past three: the outcome stays failed and recovery exits cleanly, so
    the release unit is not started again. Otherwise count the attempt, run the runner's recover
    with the stored versions (S-B) and the saved configuration snapshot (S-C), and record the
    outcome. After a passing readback, lift only the release's own pause, the one with its reason
    and a token. An owner's pause stays; a failed recovery keeps any pause.

    Returns 0 when the batch was released, and once its third attempt failed; 1 otherwise, and 1
    when the pause cannot be read or the release's own pause is still in place after its removal.
    A recovery whose batch was restored returns release_unit's RESTORED_EXIT_STATUS instead, also
    when its pause could not be read or removed, so the release unit does not start it again.
    """
    for name in [name for name in os.environ if name.startswith("HERMES_KANBAN")]:
        del os.environ[name]
    return _locked(_recover, batch_id)


def _recover(batch_id: int) -> int:
    """``recover`` under the host lock, which ``run`` holds too when it recovers a batch.

    A batch with an owner app part recovers it with its stored pair: alone, or after the platform
    part's recovery, whatever that gave (card 9, points 39 and 40). A platform part proved at NEW
    goes back to PREV when the owner app part is restored (card 10). Only a batch with a platform
    part keeps the platform paused when it fails, or delivers skills."""
    found = _root_settings()
    if isinstance(found, int):
        return found
    root, settings = found
    try:
        batches, _live, _finished = _record()
        batch = next((batch for batch in batches if batch["batch_id"] == batch_id), None)
        if batch is None:
            return _refuse(f"there is no batch {batch_id} in the release record")
        if batch["state"] not in _UNFINISHED:
            return _refuse(f"batch {batch_id} is {batch['state']}, not releasing or failed")
        pins = Pins(
            new=_text(batch.get("new"), f"batch {batch_id} has no stored NEW"),
            prev=_text(batch.get("prev"), f"batch {batch_id} has no stored PREV"),
        )
        platform_part, owner_app = _batch_parts(batch)
        platform = bool(platform_part) or not owner_app  # no owner app part: today's recovery
        # The owner app pair is checked before an attempt is counted, as PREV and NEW are.
        app_pins = None if not owner_app else Pins(
            new=_text(batch.get("app_new"), f"batch {batch_id} has no stored APP_NEW"),
            prev=_text(batch.get("app_prev"), f"batch {batch_id} has no stored APP_PREV"),
        )
    except _UnreadableRecord as error:
        return _refuse(str(error))
    paused = " The platform stays paused." if platform else ""  # after a failed outcome only
    try:
        conn = release_ledger.connect()
    except (OSError, sqlite3.Error) as error:
        return _refuse(f"the release record could not be opened ({type(error).__name__}: {error})")
    with contextlib.closing(conn):
        if batch["recovery_attempts"] >= _RECOVERY_ATTEMPTS:  # the host is not asked again
            if batch["state"] == "releasing":  # the last attempt ended before its outcome
                release_ledger.finish_release(conn, batch_id, outcome="failed")
                _tell_owner(f"Release {batch_id} {_OUTCOMES['failed']}.{paused}")
            print(_CAPPED.format(batch_id, _RECOVERY_ATTEMPTS))
            return 0
        try:
            attempt = release_ledger.begin_recovery(conn, batch_id)["recovery_attempts"]
        except (ValueError, sqlite3.Error) as error:
            return _refuse(f"batch {batch_id} could not begin its recovery ({error})")
        if attempt > _RECOVERY_ATTEMPTS:  # the count its own write returned: the host is not asked
            release_ledger.finish_release(conn, batch_id, outcome="failed")
            _tell_owner(f"Release {batch_id} {_OUTCOMES['failed']}.{paused}")
            print(_CAPPED.format(batch_id, _RECOVERY_ATTEMPTS))
            return 0
        print(
            f"Batch {batch_id} stopped midway: recovery attempt {attempt} of"
            f" {_RECOVERY_ATTEMPTS}, PREV {pins.prev}, NEW {pins.new}"
        )
        reader, actions = _adapters(root, settings, pins.new)
        outcome, host, job_script = None, None, None
        if platform:
            outcome, host, job_script = _platform_recovery(root, settings, reader, actions, pins)
        if app_pins is not None:
            container = OwnerAppHost(container=settings["workspace_container"], label=REVISION_LABEL)
            app_outcome = _app_recovery(batch_id, _OwnerAppPart(container, actions), app_pins)
            # Both parts released or both restored; each other pair fails (decision Q3), but NEW
            # proved with the owner app restored takes the platform back to PREV (card 10).
            if outcome is None:
                outcome = app_outcome
            elif (outcome, app_outcome) == ("released", "restored"):
                outcome = _take_back(host, pins, job_script, app_outcome)
            elif outcome != app_outcome or outcome not in ("released", "restored"):
                outcome = "failed"
        release_ledger.finish_release(conn, batch_id, outcome=outcome)
        _tell_owner(f"Release {batch_id} {_OUTCOMES[outcome]}.{paused if outcome == 'failed' else ''}")
    # S-A, as in the run: lift only the release's own pause unless the outcome failed. The removal
    # is read back, and never tried again.
    reason = f"release {batch_id}"
    state, own = estop.get_state(), _final_token()
    lift = outcome != "failed" and isinstance(own, str) and (state or {}).get("reason") == reason
    if lift:
        estop.disengage()
    print(f"Batch {batch_id} {_OUTCOMES[outcome]}.")
    after = _final_token() if lift else own
    # As in the run, a restored batch is final whatever its pause shows.
    failure = release_unit.RESTORED_EXIT_STATUS if outcome == "restored" else 1
    if after is _UNREADABLE:  # recovery cannot know whether the release's own pause is in place
        print("The pause could not be read: the platform may still be paused by this release.")
        return failure
    if state is not None and not lift:
        print(f"The platform stays paused ({state['reason'] or 'no reason given'}).")
    elif lift and after == own:  # the removal failed: the release's own pause is in place
        print(
            f"The platform is still paused ({reason}): the recovery could not remove its pause"
            f" at {estop.sentinel_path()}."
        )
        return failure
    if outcome == "failed" and attempt >= _RECOVERY_ATTEMPTS:  # the unit is not started again
        print(_CAPPED.format(batch_id, _RECOVERY_ATTEMPTS))
        return 0
    if outcome == "restored":
        return release_unit.RESTORED_EXIT_STATUS
    if outcome == "released" and platform:
        _deliver_skills(batch_id, actions)
    return 0 if outcome == "released" else 1


def _platform_recovery(
    root: Path, settings: dict[str, Any], reader: LiveHostReader, actions: ReleaseHostActions, pins: Pins
) -> tuple[str, _Host, release_job_script.JobScriptMove | None]:
    """The platform part of a recovery, the steps of before card 9; returns its outcome, with
    the host it read and the job script move it rebuilt, which a take-back is given (card 10)."""
    actions.config_snapshot = pins.new  # the configuration snapshot the release saved (S-C)
    actions.environment_snapshot = pins.new  # and the environment snapshot it took
    host = _Host(reader, actions, "")
    host.cut_over = True  # the release cut over before it stopped: every action goes through
    saved = _saved(root, settings, pins.new)
    try:
        if saved:  # without its snapshot the release wrote no entry: the plan stays empty
            actions.planned_routes = _snapshot_plan(root, settings, reader, pins)
    except (Exception, KeyboardInterrupt) as error:
        # the entries are not guessed: no host step, a person decides
        print(
            "The route plan could not be read from the snapshot"
            f" ({type(error).__name__}: {error})."
        )
        return "failed", host, None
    if saved and release_runner.adds_routes(actions.planned_routes):
        try:  # before any unit stops; unknown, no route proves itself, so NEW is not kept
            actions.listener_base = _listener_base()
        except Exception as error:
            print(f"The local listener's address is unknown ({type(error).__name__}: {error}).")
    # The trees decide the batch's job script move. A move needs the default snapshot root, as its
    # release did, and its own record, where it stopped.
    try:
        job_script = release_job_script.recovery(
            root, pins.new, _job_script_plan(reader, pins), _snapshot_root(root, settings)
        )
    except (Exception, KeyboardInterrupt) as error:
        # its prior or published file is not identified: it is kept, a person decides
        print(f"The job script record could not be read ({type(error).__name__}: {error}).")
        return "failed", host, None
    moved = {} if job_script is None else {"job_script": job_script}
    result = release_runner.recover(host, pins, saved=saved, **moved)
    _print_readbacks(result.readbacks)
    if result.error:
        print(f"The checked-out version did not read back ({result.error}).")
        for error in result.restore_errors:
            print(f"    Going back, a step failed too: {error}")
    return result.outcome, host, job_script


def _app_recovery(batch_id: int, part: _OwnerAppPart, pins: Pins) -> str:
    """The owner app part of a recovery (card 9, points 39 and 40): the version a stopped run left
    stays, or APP_PREV is restored; after restored, the hourly page check moves back, once. No
    image is removed. Returns its outcome."""
    print(f"Batch {batch_id}: APP_PREV {pins.prev}, APP_NEW {pins.new}")
    result = release_owner_app_runner.recover_owner_app(part, pins)
    _print_readbacks(result.readbacks)
    if result.error:
        print(f"The owner app version did not read back ({result.error}).")
        for error in result.restore_errors:
            print(f"    Going back, a step failed too: {error}")
    if result.outcome == "restored":
        _move_back(pins.new)
    return result.outcome


def settle() -> int:
    """Record a release made outside ``run``, such as the manual emergency release, whose wrapper
    runs this as its last step (finding 156): the host runs the checkout's head.

    The head is read through the live reader that prepare and run build, and every waiting change
    it contains, by the guards' ancestry check, is recorded released at that head in one write to
    the release record, so the next decision no longer offers it; the changes it does not contain
    still wait. Like ``run`` and ``recover``, settle holds the host lock from before its first read
    until it ends: while one of them holds it, or a batch is releasing or failed, settle refuses
    and writes nothing.

    Returns 0 once the changes are recorded, and when the head contains none and nothing is
    written; 1 when it refused.
    """
    return _locked(_settle, None)


def _settle(_batch_id: None) -> int:
    """``settle`` under the host lock, which it takes for no batch."""
    found = _root_settings()
    if isinstance(found, int):
        return found
    root, settings = found
    # The reader is built as prepare and run build it; settle reads no configuration snapshot.
    reader, _actions = _adapters(root, settings, "")
    try:
        running = reader.checkout_head()
    except Exception as error:
        return _refuse(
            f"the checkout's head could not be read, so what the host runs is unknown"
            f" ({type(error).__name__}: {error})"
        )
    try:
        conn = release_ledger.connect()
    except (OSError, sqlite3.Error) as error:
        return _refuse(f"the release record could not be opened ({type(error).__name__}: {error})")
    with contextlib.closing(conn):
        try:
            settled = release_ledger.settle_outside_release(
                conn, running=running, contains=reader.is_ancestor
            )
        except Exception as error:  # the ancestry check is a live read of the checkout too
            return _refuse(
                f"the waiting changes could not be settled at {running}"
                f" ({type(error).__name__}: {error})"
            )
    released = 0 if settled["released"] is None else len(settled["released"]["members"])
    waiting = 0 if settled["waiting"] is None else len(settled["waiting"]["members"])
    print(
        f"Settled {released} change{'s' * (released != 1)} as released at {running};"
        f" {waiting} change{'s' * (waiting != 1)} still waiting."
    )
    return 0


def _locked(command: Callable[[Any], int], batch_id: int | None) -> int:
    """``command(batch_id)`` under the host lock that ``run`` and ``recover`` share: an exclusive
    flock on _LOCK in the root home, taken before the command reads or writes the release record
    and held until it returns; the process's exit lets go of it too. While another run or recovery
    holds it, the command refuses at once and writes nothing. The lock file is removed before the
    lock is let go, so the root home keeps no file of it; a command that locked a file removed in
    the meantime refuses too."""
    path = get_default_hermes_root() / _LOCK
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as error:
        return _refuse(
            f"the release lock {path} could not be opened ({type(error).__name__}: {error})"
        )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held = os.path.samestat(os.fstat(fd), os.stat(path))
    except (BlockingIOError, FileNotFoundError):
        held = False
    if not held:
        os.close(fd)
        return _refuse(f"another release run or recovery holds the release lock {path}")
    try:
        return command(batch_id)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)
        os.close(fd)


def start(batch_id: int) -> int:
    """Run ``release run`` for ``batch_id`` as its release unit, the transient user service of
    S-F (card 6). The start writes nothing to the release state: the run in the unit begins the
    release.

    First, before any other step, remove every HERMES_KANBAN variable from the start's
    environment, as the run does, so its reads of the release record, before the launch and after
    a failed launch or readback, read the record of the root home the launch runs the unit from:
    the record the run in the unit reads.

    Every read comes first: systemd-run, the batches in the release record, and the release units
    the user manager has loaded. A missing systemd-run, a batch that is not accepted, releasing or
    failed, an accepted batch behind an older accepted one, which a release run releases first,
    and a release unit at work each refuse. Then one action: systemd-run asks the user manager to
    make the unit named for the batch and start it, in one call that also reserves the name. The
    unit is read back until the user manager answers active, for at most
    release_unit.READBACK_SECONDS; otherwise, or when the launch fails, the release could not
    start: the start reads the record again and prints the user manager's last answer and the
    batch's state as the record now shows it.

    Returns 0 once the unit answers active, 1 otherwise.
    """
    for name in [name for name in os.environ if name.startswith("HERMES_KANBAN")]:
        del os.environ[name]
    systemd_run = release_unit.find_systemd_run()
    if systemd_run is None:  # fails closed, as update_abort_recovery does
        return _refuse("systemd-run is missing, so the release cannot run as its own user service")
    try:
        batches, _live, _finished = _record()
    except _UnreadableRecord as error:
        return _refuse(str(error))
    state = next((batch["state"] for batch in batches if batch["batch_id"] == batch_id), None)
    accepted = [batch["batch_id"] for batch in batches if batch["state"] == "accepted"]
    if state is None:
        return _refuse(f"there is no batch {batch_id} in the release record")
    if state not in _STARTABLE:
        return _refuse(f"batch {batch_id} is {state}, not accepted, releasing or failed")
    if state == "accepted" and accepted[0] != batch_id:
        return _refuse(
            f"batch {batch_id} is accepted after batch {accepted[0]}, which a release run"
            " releases first"
        )
    try:
        busy = release_unit.busy_units()
    except release_unit.UnitError as error:
        return _refuse(f"the release units could not be read ({error})")
    if busy:
        return _refuse(*(f"a release is already at work: {unit} is {now}" for unit, now in busy))
    unit = release_unit.unit_name(batch_id)
    try:
        release_unit.launch(systemd_run, batch_id, get_default_hermes_root())
    except release_unit.UnitError as error:
        return _could_not_start(batch_id, str(error), state)
    answer = release_unit.read_back(batch_id)
    if answer != "active":
        return _could_not_start(
            batch_id,
            f"the user manager did not answer active for {unit} within"
            f" {release_unit.READBACK_SECONDS:g} seconds (its last answer: {answer})",
            state,
        )
    print(
        f"Started the release of batch {batch_id} as the user service {unit}: the user manager"
        " answers active."
    )
    print(f"Follow it with: journalctl --user -u {unit}")
    return 0


def _could_not_start(batch_id: int, reason: str, before: str) -> int:
    """Print why the release could not start, and what became of the batch, which was ``before``
    when the start read the record. The unit's run may have written to the record since: it is
    read again, and the batch was left as it was only when its state is the same."""
    print(f"The release of batch {batch_id} could not start: {reason.rstrip('.')}.")
    try:
        batches, _live, _finished = _record()
    except _UnreadableRecord as error:
        print(f"Batch {batch_id} was {before} before the start; its state now is unknown: {error}.")
        return 1
    now = next((batch["state"] for batch in batches if batch["batch_id"] == batch_id), "missing")
    if now == before:
        print(f"Batch {batch_id} was left as it was: the release record still shows it {now}.")
    else:
        print(
            f"Batch {batch_id} was {before} before the start; the release record now shows it"
            f" {now}."
        )
    return 1


def status() -> int:
    """Print the waiting batch and the last outcome in plain words; write nothing."""
    # What is shown is decoded from the record before anything is printed.
    try:
        batches, _live, finished = _record()
        waiting = next((batch for batch in batches if batch["state"] in _WAITING), None)
        changes = [] if waiting is None else [_change(waiting, m) for m in waiting["members"]]
        last = next((batch for batch in batches if batch["batch_id"] == finished), None)
        if finished is not None and (last is None or last["outcome"] not in _OUTCOMES):
            raise _unreadable(
                f"batch {finished}, whose release finished last, has no known outcome"
            )
    except _UnreadableRecord as error:
        return _refuse(str(error))
    if waiting is None:
        print("No batch is waiting for a decision.")
    else:
        count = len(changes)
        print(
            f"Waiting batch {waiting['batch_id']}, {_WAITING[waiting['state']]}: "
            f"{count} change{'s' * (count != 1)}"
        )
        for change in changes:
            print(f"  - {change}")
    if last is None:
        print("Last outcome: no release has finished yet.")
    else:
        print(f"Last outcome: batch {last['batch_id']} {_OUTCOMES[last['outcome']]}.")
    return 0


def _refuse(*reasons: str) -> int:
    for reason in reasons:
        print(f"Refused: {reason}.")
    print("Nothing in the release state was written.")
    return 1


def _settings() -> dict[str, Any]:
    """The ``release`` settings over their defaults, from config.yaml as it is on disk: loading
    the full configuration would create the home's directories and files. Their ``${VAR}`` and
    ``${env:VAR}`` references are resolved as load_config resolves them; one whose variable is
    not set is kept as written."""
    raw = read_raw_config().get("release")
    return _expand_env_vars(
        _deep_merge(DEFAULT_CONFIG["release"], raw if isinstance(raw, dict) else {})
    )


def _adapters(
    root: Path, settings: dict[str, Any], new: str
) -> tuple[LiveHostReader, ReleaseHostActions]:
    """The live reader and actions, from explicit keyword values only (S-E).

    An empty ``snapshot_dir`` means release-snapshots under the root home, and the reader's
    named snapshot is NEW (S-C). ``venv_dir``, the platform environment's link, is relative to the
    checkout; empty, no environment is set, and G8 refuses. ``sync_extras`` are the extras the
    sync installs (D3), and the ones the reader compares with the lock for G12.
    """
    checkout = get_project_root()
    venv = str(settings.get("venv_dir") or "").strip()
    extras = settings.get("sync_extras") or SYNC_EXTRAS
    shared = {
        "checkout": checkout,
        "root_home": root,
        "units": settings["units"],
        "snapshot_root": _snapshot_root(root, settings),
        "venv_dir": checkout / Path(venv).expanduser() if venv else None,
        "extras": (extras,) if isinstance(extras, str) else tuple(map(str, extras)),
    }
    return (
        LiveHostReader(**shared, snapshot_name=new),
        ReleaseHostActions(
            **shared,
            health_url=settings["health_url"],
            workspace_container=settings["workspace_container"],
        ),
    )


def _snapshot_root(root: Path, settings: dict[str, Any]) -> Path:
    """The snapshot root the adapters share (see _adapters)."""
    snapshot_dir = Path(str(settings.get("snapshot_dir") or "").strip() or "release-snapshots")
    return root / snapshot_dir.expanduser()


def _saved(root: Path, settings: dict[str, Any], new: str) -> bool:
    """Whether NEW's configuration snapshot may exist (S-C). The live reader reads one that is
    empty or cannot be searched as missing, so only lstat finding no such name proves it absent."""
    try:
        os.lstat(_snapshot_root(root, settings) / "config" / new)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):  # no proof: the configuration is compared as before
        pass
    return True


def _listener_base() -> str:
    """The local listener's address by the owner write watch's rule. A settings file that cannot be
    read raises without the reader's own text, which can carry a name from the file."""
    try:
        return owner_write_watch._listener_base()
    except (yaml.YAMLError, ValueError, LookupError, AttributeError) as error:
        fault = yaml_fault(error)
    raise owner_write_watch.ListenerUnknown(f"the settings file: {fault}")


def _snapshot_plan(
    root: Path, settings: dict[str, Any], reader: LiveHostReader, pins: Pins
) -> RoutePlan:
    """NEW's route plan after a strict read of its snapshot: the reader takes a bad save as empty."""
    saved = _snapshot_root(root, settings) / "config" / pins.new
    files = release_host_actions._read_config_save(saved)
    try:
        profiles = sorted((saved / "profiles").iterdir())
    except FileNotFoundError:
        profiles = []
    for profile in profiles:
        config = profile / "config.yaml"
        try:
            os.lstat(config)  # the walk lists nothing for a folder with no file in it
        except FileNotFoundError:
            continue
        if config not in files:
            where = f"profiles/{profile.name}/config.yaml"
            raise OSError(f"the configuration snapshot {saved.name} holds {where}, not a file")
    return reader.route_plan(pins.prev, pins.new, from_snapshot=True)


def _job_script(
    root: Path, settings: dict[str, Any], reader: LiveHostReader, pins: Pins
) -> release_job_script.JobScriptMove | None:
    """The accepted batch's job script move from the pinned PREV and NEW trees, bound to NEW and
    checked against its authority and baseline; None when the trees ask for none."""
    return release_job_script.bind(root, pins.new, _job_script_plan(reader, pins), _snapshot_root(root, settings))


def _job_script_plan(reader: LiveHostReader, pins: Pins) -> release_job_script.JobScriptPlan:
    """What the accepted PREV and NEW trees ask, from their pinned entries in the reader's own
    checkout with no transport (S-H): the same reads for every release and every recovery.

    The two listings go through the reader's git. A blob is read as bytes, exactly as stored, in
    the checkout that git names: the reader's text output turns a carriage return into a line
    feed, which no encoding back can undo."""
    checkout: list[str] = []

    def git(*argv: str) -> bytes:
        if argv[0] != "cat-file":
            return reader._git(*argv).stdout.encode("utf-8", "surrogateescape")
        if not checkout:
            checkout.append(reader._git("rev-parse", "--show-toplevel").stdout.removesuffix("\n"))
        return _git_bytes(checkout[0], *argv)

    return release_job_script.read_plan(git, pins.prev, pins.new)


def _git_bytes(checkout: str, *argv: str) -> bytes:
    """One local git read in ``checkout``, its output as git wrote it. As in the live reader's own
    reads, no transport is allowed and no optional lock is taken; a failure names the command
    only, never an object."""
    try:
        done = subprocess.run(
            ["git", "-C", checkout, "--no-optional-locks", *argv],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_GIT_READ_TIMEOUT_SECONDS,
            check=False,
            env={**os.environ, "GIT_ALLOW_PROTOCOL": ""},
        )
    except subprocess.TimeoutExpired as error:
        raise subprocess.TimeoutExpired(["git", argv[0]], error.timeout) from None
    if done.returncode:
        raise subprocess.CalledProcessError(done.returncode, ["git", argv[0]])
    return done.stdout


def _record() -> tuple[list[dict[str, Any]], str | None, int | None]:
    """Every batch, the NEW of the last released batch and the batch whose release finished last,
    all from one read transaction on the release record.

    The record has two shapes. When none of its four names exists, the database file and its
    -wal, -shm and -journal files, it does not exist yet and reads as empty. When the database
    file is a regular file, not a link, SQLite opens it read-only, with a short busy timeout, and
    reads every row in one read transaction, so only what was committed is read, in the -wal too.
    SQLite keeps the side files as it does for any read-only reader and never writes the database
    file. Any other state, an error while the names are looked at, any SQLite error (a hot
    journal, a lock held past the timeout, a file it cannot read) and a batch the record's own
    snapshot cannot decode raise _UnreadableRecord.
    """
    path = release_ledger.ledger_path()
    try:
        # Each name is looked at with lstat, as os.path.lexists does, so a broken link exists.
        # lexists takes every error for a missing name, a folder that cannot be searched too;
        # here only a missing name is, and any other error refuses.
        found = {}
        for side in ("", "-wal", "-shm", "-journal"):
            with contextlib.suppress(FileNotFoundError):
                found[side] = os.lstat(f"{path}{side}").st_mode
        if not found:
            return [], None, None
        if "" not in found:
            beside = ", ".join(f"{path.name}{side}" for side in found)
            raise _unreadable(f"there is no database file beside {beside}")
        if not stat.S_ISREG(found[""]):
            link = "a symbolic link, " if stat.S_ISLNK(found[""]) else ""
            raise _unreadable(f"it is {link}not a regular file")
        conn = sqlite3.connect(
            f"{path.absolute().as_uri()}?mode=ro",
            uri=True,
            isolation_level=None,
            timeout=_BUSY_TIMEOUT_MS / 1000,
        )
        conn.row_factory = sqlite3.Row
        try:
            with release_ledger._read_txn(conn):
                ids = conn.execute("SELECT id FROM release_batches ORDER BY id").fetchall()
                live = release_ledger.last_released(conn)
                finished = conn.execute(_LAST_FINISHED_SQL).fetchone()
                return (
                    [_batch(conn, row["id"]) for row in ids],
                    live,
                    None if finished is None else finished["batch_id"],
                )
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as error:
        raise _unreadable(f"{type(error).__name__}: {error}") from error


def _batch(conn: sqlite3.Connection, batch_id: int) -> dict[str, Any]:
    """A batch as the record's own snapshot reads it. One it cannot decode, a field missing or a
    commit that is not ASCII, cannot be read."""
    try:
        return release_ledger._snapshot(conn, batch_id)
    except (LookupError, ValueError) as error:
        raise _unreadable(
            f"batch {batch_id} could not be decoded: {type(error).__name__}: {error}"
        ) from error


def _merges(batch: dict[str, Any]) -> list[RecordedMerge]:
    """The accepted batch's changes in the order they were recorded, as the guards read them;
    _chain_order puts the platform part's changes in the order of main's first-parent chain. A
    batch without changes, or a change without one of its four commits, cannot be read."""
    if not batch["members"]:
        raise _unreadable(f"accepted batch {batch['batch_id']} has no changes")
    missing = f"a change in batch {batch['batch_id']} has no"
    names = ("merge_commit", "reviewed_base", "reviewed_head", "reviewed_tree")
    return [
        RecordedMerge(*(_text(member.get(name), f"{missing} {name}") for name in names))
        for member in batch["members"]
    ]


def _chain_order(
    reader: LiveHostReader, prev: str, merges: list[RecordedMerge], members: list[dict[str, Any]],
) -> tuple[list[RecordedMerge], list[str]]:
    """The platform part's recorded ``merges``, those of ``members``, in the order of main's
    first-parent chain from ``prev``, as ``reader`` answers it (first_parent_chain), so the last
    is NEW (member-order facts, point 5); or, when the release must refuse, no merges and its
    reasons: one for each change whose merge is not on that chain, naming its pull request (point
    6), then, when the change last on the chain is not the change recorded last, one naming both,
    since the record begins a release only from the change recorded last (owner decision of
    2026-12-09). The record's positions stay as they are: the order is read again by each
    release, and nothing of it is stored.

    A part of one change reads nothing: its merge is its NEW, the head of its chain. Otherwise the
    chain to the change recorded last is read and, when it does not hold every change, the chain to
    each other change too; the one holding the most changes is the part's chain, the later
    recorded on a tie. A merge reached only through a second parent is never on a chain. A read
    that raises, or answers no list, refuses by its type only: its text could name a path."""
    if len(merges) < 2:
        return merges, []
    commits = [merge.commit for merge in merges]
    chains = []
    for commit in reversed(commits):
        try:
            chains.append((commit, list(reader.first_parent_chain(prev, commit))))
        except Exception as error:
            return [], [
                f"the first-parent chain from PREV {prev} to {_shown(commit)} could not be read"
                f" ({type(error).__name__})"
            ]
        if all(other in chains[-1][1] for other in commits):
            break
    new, chain = max(chains, key=lambda pair: sum(commit in pair[1] for commit in commits))
    refusals = [
        f"{_pull_request(member)} (merge {_shown(merge.commit)}) is not on the first-parent chain"
        f" from PREV {prev} to NEW {_shown(new)}"
        for merge, member in zip(merges, members)
        if merge.commit not in chain
    ]
    on_chain = sorted(
        (pair for pair in zip(merges, members) if pair[0].commit in chain),
        key=lambda pair: chain.index(pair[0].commit), reverse=True,
    )
    if on_chain and on_chain[-1][0].commit != commits[-1]:
        (last, member), recorded = on_chain[-1], members[-1]
        refusals.append(
            f"{_pull_request(member)} (merge {_shown(last.commit)}) is last on the first-parent chain"
            f" from PREV {prev}, but {_pull_request(recorded)} (merge {_shown(commits[-1])}) was"
            " recorded last; a release can begin only from the change recorded last, so the batch"
            " waits for a repair by hand"
        )
    if refusals:
        return [], refusals
    return [merge for merge, _member in on_chain], []


def _pull_request(member: dict[str, Any]) -> str:
    """A change as a refusal names it: by its pull request's number, read from a URL the record
    takes (release_ledger._PR_URL_RE), or, without one, as a change whose pull request cannot be
    read."""
    url = member.get("pr_url")
    if not isinstance(url, str) or not release_ledger._PR_URL_RE.fullmatch(url):
        return "a change whose pull request cannot be read"
    return f"pull request {url.rpartition('/')[2]}"


def _shown(commit: str) -> str:
    """A commit as a refusal prints it: as it is when it is a full commit name, otherwise quoted
    with every character that is not printable escaped."""
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else repr(commit)


def _change(batch: dict[str, Any], member: dict[str, Any]) -> str:
    """A waiting change as status shows it: its title, or its card id when the title is empty,
    and its pull request. A change without one of those it shows cannot be read; a card id that
    is not shown is not needed."""
    missing = f"a change in batch {batch['batch_id']} has no"
    title = _text(member.get("title"), f"{missing} title", empty=True)
    name = title or _text(member.get("card_id"), f"{missing} card_id")
    pr_url = _text(member.get("pr_url"), f"{missing} pr_url")
    return f"{name} ({pr_url})"


def _text(value: Any, reason: str, *, empty: bool = False) -> str:
    """value when it is text, and not empty unless empty is allowed; otherwise the record cannot
    be read, for reason."""
    if not isinstance(value, str) or not (value or empty):
        raise _unreadable(reason)
    return value


def _unreadable(reason: str) -> _UnreadableRecord:
    """The plain refusal of a release record that cannot be read, with its reason."""
    return _UnreadableRecord(
        f"the release record {release_ledger.ledger_path()} could not be read ({reason})"
    )
