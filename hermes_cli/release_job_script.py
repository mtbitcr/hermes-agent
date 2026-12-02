"""The release's one job-script move (M1 row 23): read the pinned descriptor of the accepted PREV
and NEW trees, and install or undo the one reviewed script in one private file transaction, which
the failure rule, the back move and recovery reverse from the same evidence.

The only destination is profiles/raphael-planner/scripts/model-steward-monthly.sh below the root
home. Every file of the transaction, its staging files included, lives below
release-snapshots/job-scripts/model-steward-monthly/, which backups exclude: the attempt marker
(written before anything else), the prior bytes, the record, the identity of the entry the move
published, and the receipt of the last effective move. Whether a batch moves the script at all
comes from the two accepted Git trees alone, for every release and every recovery.
Nothing here runs the script, or touches a schedule, a setting or a backup input. No message
names a digest or the script's bytes: they are private.

Design rule (K6), as in the runner: every import this module needs happens when it loads.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

NAME = "model-steward-monthly"
DESCRIPTOR = f"scripts/release-jobs/{NAME}.release.json"
SOURCE = f"scripts/release-jobs/{NAME}.sh"
DESTINATION = ("profiles", "raphael-planner", "scripts")
FILE = f"{NAME}.sh"
EVIDENCE = ("release-snapshots", "job-scripts", NAME)
AUTHORIZATION = "authorization.json"
RECEIPT = "receipt.json"
MODE = 0o700
# The files of one transaction, each named after its NEW: the attempt marker, the record, the prior
# bytes and the identity of the entry it published.
_MARKER, _RECORD, _PRIOR, _PUBLISHED = ".attempt", ".json", ".prior", ".published"
_FIELDS = ("install_sha256", "undo_sha256")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
# POSIX names, looked up so that the module still loads where a release never runs.
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_RENAME_NOREPLACE = 1
_LIBC = ctypes.CDLL(None, use_errno=True) if os.name == "posix" else None
# Only a filesystem that keeps no extended attributes at all proves a file has none.
_NO_XATTRS = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP})
_INCOMPLETE = "the job script's transaction evidence is incomplete; the file is kept"
_NOT_THIS_MOVE = "the job script transaction record is not this batch's move; the file is kept"


class JobScriptRefused(Exception):
    """The job script move refused or failed; the message is a plain reason with no digest."""


@dataclass(frozen=True)
class JobScriptPlan:
    """What the accepted trees ask: "none", "install" (with the pinned bytes) or "undo"."""

    action: str
    digest: str = ""
    source: bytes = b""


NO_MOVE = JobScriptPlan("none")


@dataclass(frozen=True)
class FileState:
    """The destination as one state: absent, or a regular file's digest, mode and owners."""

    present: bool
    sha256: str = ""
    mode: int = 0
    uid: int = -1
    gid: int = -1


ABSENT = FileState(False)


# The pinned intent.


def read_plan(git: Callable[..., bytes], prev: str, new: str) -> JobScriptPlan:
    """The move the accepted PREV and NEW trees ask for, decided from their pinned Git entries
    alone: never from the host, the working tree or a list of changed files.

    ``git`` runs one git read in the checkout and returns its output as stored. The two pinned
    reads list the entry at the fixed descriptor name in PREV and in NEW, and check its type; only
    an install descriptor in NEW adds the read of its script there. Raises JobScriptRefused for an
    invalid descriptor or entry, a deleted descriptor, and an install whose pinned script is
    missing or does not match.
    """
    old, now = (_read_descriptor(git, commit) for commit in (prev, new))
    if now is None:
        if old is None:
            return NO_MOVE
        raise JobScriptRefused("NEW deletes the job script descriptor; only an undo descriptor may end it")
    field, digest, raw = now
    if old is not None and old[2] == raw:  # unchanged: no work, once an install still matches
        if field == "install_sha256":
            _pinned_source(git, new, digest)
        return NO_MOVE
    if field == "install_sha256":
        return JobScriptPlan("install", digest, _pinned_source(git, new, digest))
    return JobScriptPlan("undo", digest)


def _read_descriptor(git: Callable[..., bytes], commit: str) -> tuple[str, str, bytes] | None:
    entry = _entry(git, commit, DESCRIPTOR)
    if entry is None:
        return None
    mode, kind, oid = entry
    if kind != "blob" or mode not in ("100644", "100755"):
        raise JobScriptRefused("the job script descriptor is not a plain file in the tree")
    raw = _blob(git, oid)
    return (*_descriptor(raw), raw)


def _descriptor(raw: bytes) -> tuple[str, str]:
    def unique(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise JobScriptRefused("the job script descriptor repeats a field")
            fields[key] = value
        return fields

    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeDecodeError, ValueError):
        raise JobScriptRefused("the job script descriptor is not valid JSON") from None
    if not isinstance(data, dict) or len(data) != 1 or next(iter(data)) not in _FIELDS:
        raise JobScriptRefused("the job script descriptor must hold exactly one field, install_sha256 or undo_sha256")
    [(field, value)] = data.items()
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise JobScriptRefused("the job script descriptor's value is not 64 lowercase hexadecimal characters")
    return field, value


def _pinned_source(git: Callable[..., bytes], new: str, digest: str) -> bytes:
    entry = _entry(git, new, SOURCE)
    if entry is None:
        raise JobScriptRefused("NEW holds no job script for its install descriptor")
    mode, kind, oid = entry
    if kind != "blob" or mode not in ("100644", "100755"):
        raise JobScriptRefused("the job script is not a plain file in NEW's tree")
    source = _blob(git, oid)
    if hashlib.sha256(source).hexdigest() != digest:
        raise JobScriptRefused("the job script in NEW does not match its install descriptor")
    return source


def _entry(git: Callable[..., bytes], commit: str, path: str) -> tuple[str, str, str] | None:
    _full_commit(commit)
    listed = [item for item in git("ls-tree", "-z", "--full-tree", "--end-of-options", commit, path).split(b"\0") if item]
    if not listed:
        return None
    meta, _tab, name = listed[0].partition(b"\t")
    if len(listed) != 1 or name != path.encode():
        raise JobScriptRefused("the job script path is not one entry in the tree")
    mode, kind, oid = meta.decode("ascii").split(" ")
    return mode, kind, oid


def _blob(git: Callable[..., bytes], oid: str) -> bytes:
    """The blob ``oid`` names, exactly as the tree stores it: bytes that do not hash to its name,
    as a read that changed a line ending would give, are refused."""
    data = git("cat-file", "blob", oid)
    named = {40: hashlib.sha1, 64: hashlib.sha256}.get(len(oid))
    if named is None or named(b"blob %d\0" % len(data) + data).hexdigest() != oid:
        raise JobScriptRefused("a pinned job script file did not read back exactly as stored")
    return data


def _full_commit(commit: str) -> None:
    if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
        raise JobScriptRefused("a pinned version is not a full commit")


# Binding the move to the accepted batch.


def bind(root: Path, new: str, plan: JobScriptPlan, snapshot_root: Path) -> JobScriptMove | None:
    """The move of an accepted release, checked before the pause: None when the trees ask for
    nothing. Raises JobScriptRefused when the snapshot root is custom, or the authority, the
    baseline or the file's shape does not allow the move; nothing is written."""
    if plan.action == "none":
        return None
    _default_root(root, snapshot_root)
    move = JobScriptMove(Path(root), new, plan)
    move.baseline, move.target, move.receipt = move._checked()
    return move


def recovery(root: Path, new: str, plan: JobScriptPlan, snapshot_root: Path) -> JobScriptMove | None:
    """The move the release of NEW made, for its recovery. ``plan`` is read_plan's answer for the
    batch's accepted PREV and NEW trees, so the trees alone decide whether the batch moved the
    script. A batch with no move is None, and no job evidence is read at all, whatever the
    snapshot root. A batch with a move needs the default snapshot root, as its release did, and
    this move's transaction record: a custom root, or a record that is missing, incomplete,
    unreadable or another move's, refuses before any host step, and the file is kept. Recovery
    only reverses or keeps the move; it never moves forward. Writes nothing."""
    _full_commit(new)
    if plan.action == "none":
        return None
    _default_root(root, snapshot_root)
    with _Dirs(Path(root)) as dirs:
        evidence = dirs.evidence(create=False)
        found = None if evidence is None else _Transaction.load(evidence, new)
    if found is None:  # the trees ask for a move, and nothing proves where it stopped
        raise JobScriptRefused(_INCOMPLETE)
    if (found.action, found.install_sha256) != (plan.action, plan.digest):
        raise JobScriptRefused(_NOT_THIS_MOVE)
    move = JobScriptMove(Path(root), new, plan, recovering=True)
    move.baseline, move.target, move.receipt = found.baseline, found.target, found.previous_receipt
    return move


def _default_root(root: Path, snapshot_root: Path) -> None:
    """A move keeps its evidence below the default snapshot root alone, which backups exclude;
    the configured snapshot root must be that one, in the release and in every recovery."""
    if Path(snapshot_root) != Path(root) / EVIDENCE[0]:
        raise JobScriptRefused("a job script move needs the default snapshot root")


@dataclass(frozen=True)
class _Transaction:
    """One transaction's record, read only with its attempt marker."""

    action: str
    install_sha256: str
    undoes: str | None
    baseline: FileState
    target: FileState
    baseline_entry: tuple[int, int] | None
    previous_receipt: str | None

    @classmethod
    def load(cls, evidence: int, new: str) -> _Transaction | None:
        """None when no file of the transaction exists; refuses when its marker or record is
        missing or cannot be read."""
        _full_commit(new)
        marker, raw = _read_private(evidence, f"{new}{_MARKER}"), _read_private(evidence, f"{new}{_RECORD}")
        if marker is None and raw is None:
            if any(_listed(evidence, f"{new}{suffix}") for suffix in (_PRIOR, _PUBLISHED)):
                raise JobScriptRefused(_INCOMPLETE)
            return None
        if marker is None or raw is None or _json(marker) != {"script": NAME, "new": new}:
            raise JobScriptRefused(_INCOMPLETE)
        record = _json(raw)
        try:
            valid = (
                record["script"] == NAME and record["new"] == new
                and record["action"] in ("install", "undo")
                and isinstance(record["install_sha256"], str)
                and (record["undoes"] is None or _COMMIT_RE.fullmatch(record["undoes"]))
                and (record["previous_receipt"] is None or _COMMIT_RE.fullmatch(record["previous_receipt"]))
            )
            entry = record["baseline_entry"]
            found = cls(
                record["action"], record["install_sha256"], record["undoes"],
                _state_of(record["baseline"]), _state_of(record["target"]),
                None if entry is None else _identity(entry), record["previous_receipt"],
            )
        except (KeyError, TypeError):
            valid = False
        if not valid or (found.baseline.present != (found.baseline_entry is not None)):
            raise JobScriptRefused("the job script transaction record cannot be read")
        return found

    def owns(self, evidence: int, new: str, current: FileState, identity: tuple[int, int] | None) -> bool:
        """Whether the live entry is this transaction's target: the very entry it published, or
        the target it found already in place or left absent. A late entry with the same bytes and
        metadata is not its own."""
        if current != self.target:
            return False
        if not self.target.present or self.target == self.baseline:
            return True
        return identity is not None and identity == _published(evidence, new)


class JobScriptMove:
    """The one private file transaction of a release, applied, reversed and read back.

    The move a release binds begins once its first forward pass has flushed the attempt marker.
    Before that, nothing of it is written, so a back step or a readback needs no evidence of it,
    only a fresh proof that the live entry and the effective receipt are still the ones it was
    bound to. Once it began, and for the move a recovery takes over, every pass and every readback needs
    this move's transaction record: evidence lost after the move began is never read as a move
    that never began, and the transaction is never begun anew.
    """

    def __init__(self, root: Path, new: str, plan: JobScriptPlan, *, recovering: bool = False) -> None:
        self.root, self.new, self.plan, self.recovering = root, new, plan, recovering
        self.baseline: FileState = ABSENT
        self.target: FileState = ABSENT
        self.receipt: str | None = None  # the effective receipt the move began from
        self.began = recovering  # the move a recovery takes over may have begun

    def holds(self, version: str) -> bool:
        """The destination and the evidence are in the state ``version`` needs. For NEW: this
        transaction's own published (or found) target, its rollback data intact and its receipt
        effective. For any other version: the baseline, with the receipt the transaction began
        from. A bound move that never began holds only for another version, with the baseline and
        receipt it was bound to; once it began, evidence that cannot prove either state refuses."""
        with _Dirs(self.root) as dirs:
            if not self.began:  # the bound move never began: nothing of it was written
                return version != self.new and self._as_bound(dirs)
            evidence = dirs.evidence(create=False)
            current, identity, _data = _read_entry(dirs.destination())
            receipt = None if evidence is None else _receipt(evidence)
            found = self._transaction(evidence)
            if version == self.new:
                if found.baseline.present:
                    _prior(evidence, self.new, found.baseline)
                return receipt == self.new and found.owns(evidence, self.new, current, identity)
            return current == found.baseline and receipt == found.previous_receipt

    def install(self) -> None:
        """Write the reviewed file before the units start on NEW. The first forward pass flushes
        the marker, the prior bytes and the record, and every pass the receipt, before the
        publication. A later pass, as the second forward move of tier 2, needs the transaction the
        first one began and its saved prior state, and never begins one anew. The publication
        stages the file in the evidence folder, notes its identity, checks the baseline again and
        renames it into place, never over an entry that appeared after an authorized absence."""
        if self.recovering:
            raise JobScriptRefused("recovery never moves the job script forward")
        with _Dirs(self.root) as dirs:
            # Only the first forward pass may create the evidence folders.
            evidence, destination = dirs.evidence(create=not self.began), dirs.destination()
            if self.began:  # a later forward pass: only the transaction the first one began
                found = self._transaction(evidence)
                _same_filesystem(evidence, destination)
            else:  # the first forward pass begins the move, or takes up this move's own record
                _same_filesystem(evidence, destination)
                found = _Transaction.load(evidence, self.new)
                if found is None:
                    found = self._begin(evidence, destination)
                else:
                    found = self._own(found)
                    self.began = True
            if found.baseline.present:  # every forward pass needs the saved prior file intact first
                _prior(evidence, self.new, found.baseline)
            current, identity, _data = _read_entry(destination)
            if current == found.target:
                if not found.owns(evidence, self.new, current, identity):
                    raise JobScriptRefused("an entry appeared at the job script's name; it is kept")
            elif current != found.baseline:
                raise JobScriptRefused("the job script drifted from its baseline; it is kept")
            _set_receipt(evidence, self.new)  # this transaction is the last effective one
            if current == found.target:  # already present, or published before a restart
                return
            if not found.target.present:  # an undo of an install over an absence: the installed entry,
                _remove(destination, found.baseline, identity)  # or the one a back move put back
                return
            if found.action == "install":
                data = self.plan.source
            else:
                data = _prior(evidence, found.undoes, found.target)
            if hashlib.sha256(data).hexdigest() != found.target.sha256:
                raise JobScriptRefused("the job script to publish does not match its record")
            _publish(evidence, destination, data, found.target, found.baseline, published=f"{self.new}{_PUBLISHED}")

    def restore(self) -> None:
        """Put the baseline back before the units start on PREV: the prior bytes and metadata, or
        the prior absence, and the receipt the transaction began from. A bound move that never
        began wrote nothing and has nothing to put back, but its rollback holds only once a fresh
        read proves the live entry and the effective receipt are still the ones it was bound to:
        a read that fails or finds another state fails the restore, and PREV does not start.
        Once it began, its transaction must prove both states: only the entry it published is
        replaced or removed, and any other entry, or evidence that went missing, is kept and the
        restore fails."""
        with _Dirs(self.root) as dirs:
            if not self.began:  # the bound move never began: nothing of it was written
                if not self._as_bound(dirs):
                    raise JobScriptRefused("the job script is not the state its release was bound to; it is kept")
                return
            evidence = dirs.evidence(create=False)
            found = self._transaction(evidence)
            destination = dirs.destination()
            _same_filesystem(evidence, destination)
            current, identity, _data = _read_entry(destination)
            if current != found.baseline:
                if not found.owns(evidence, self.new, current, identity):
                    raise JobScriptRefused("the job script is neither the prior nor the published file; it is kept")
                if found.baseline.present:
                    prior = _prior(evidence, self.new, found.baseline)
                    _publish(evidence, destination, prior, found.baseline, found.target, entry=identity)
                else:
                    _remove(destination, found.target, identity)
            # Both folders are flushed before the receipt is recorded, also when an earlier
            # attempt left the baseline visible: a flush that fails keeps the restore failed.
            os.fsync(destination)
            os.fsync(evidence)
            _set_receipt(evidence, found.previous_receipt, only_from=self.new)

    def _checked(self) -> tuple[FileState, FileState, str | None]:
        """The baseline, target and effective receipt of the planned move, after every check of
        its authority. Writes nothing."""
        plan = self.plan
        with _Dirs(self.root) as dirs:
            evidence, destination = dirs.evidence(create=False), dirs.destination()
            _same_filesystem(dirs.nearest_evidence(), destination)
            current, _identity, _data = _read_entry(destination)
            _preservable(current)
            receipt = None if evidence is None else _receipt(evidence)
            last = None if receipt is None else _Transaction.load(evidence, receipt)
            if receipt is not None and last is None:
                raise JobScriptRefused("the last job script receipt cannot be read")
            if plan.action == "install":
                target = FileState(True, plan.digest, MODE, *_release_identity())
                if last is None:
                    _authorized(evidence, self.new, plan.digest, current)
                elif current != last.target:
                    raise JobScriptRefused("the job script drifted from its last receipt")
                return current, target, receipt
            if last is None or last.action != "install" or last.install_sha256 != plan.digest:
                raise JobScriptRefused("the undo descriptor does not name the last effective install")
            if current != last.target:
                raise JobScriptRefused("the job script drifted from the install it would undo")
            return current, last.baseline, receipt

    def _begin(self, evidence: int, destination: int) -> _Transaction:
        """The first forward pass: check the move again, then flush its marker, its prior bytes and
        its record, in that order, before anything else changes. Once the marker is flushed, the
        move has begun."""
        if self._checked() != (self.baseline, self.target, self.receipt):
            raise JobScriptRefused("the job script or its receipt changed after its check; it is kept")
        marker = f"{self.new}{_MARKER}"
        self.began = True  # from the marker's write on, only its proven absence means it never began
        try:
            _write_private(evidence, marker, json.dumps({"script": NAME, "new": self.new}).encode())
        except BaseException:
            if not _listed(evidence, marker):  # one renamed into place before a failed flush began it
                self.began = False
            raise
        current, identity, data = _read_entry(destination)
        if current != self.baseline:
            raise JobScriptRefused("the job script changed after its check; it is kept")
        if data is not None:
            _write_private(evidence, f"{self.new}{_PRIOR}", data)
        record = {
            "script": NAME, "new": self.new, "action": self.plan.action,
            "install_sha256": self.plan.digest,
            "undoes": self.receipt if self.plan.action == "undo" else None,
            "baseline": asdict(self.baseline), "target": asdict(self.target),
            "baseline_entry": None if identity is None else list(identity),
            "previous_receipt": self.receipt,
        }
        _write_private(evidence, f"{self.new}{_RECORD}", json.dumps(record, sort_keys=True).encode())
        return self._transaction(evidence)

    def _transaction(self, evidence: int | None) -> _Transaction:
        """The transaction of a move that began: refuses, and the file is kept, when it is missing,
        incomplete or another move's."""
        found = None if evidence is None else _Transaction.load(evidence, self.new)
        if found is None:  # lost after the move began, which is not a move that never began
            raise JobScriptRefused(_INCOMPLETE)
        return self._own(found)

    def _own(self, found: _Transaction) -> _Transaction:
        """``found`` when it records this move: its action and digest, its baseline, its target
        and the receipt it began from. Refuses otherwise."""
        bound = (self.plan.action, self.plan.digest, self.baseline, self.target, self.receipt)
        if (found.action, found.install_sha256, found.baseline, found.target, found.previous_receipt) != bound:
            raise JobScriptRefused(_NOT_THIS_MOVE)
        return found

    def _as_bound(self, dirs: _Dirs) -> bool:
        """Whether the live entry and the effective receipt, read afresh, are the baseline and the
        receipt this move was bound to: the proof of a move that never began, shared by its
        rollback and its readback. A read that fails raises; nothing is written."""
        evidence = dirs.evidence(create=False)
        current, _identity, _data = _read_entry(dirs.destination())
        receipt = None if evidence is None else _receipt(evidence)
        return current == self.baseline and receipt == self.receipt


# The private evidence.


def _authorized(evidence: int | None, new: str, digest: str, current: FileState) -> None:
    raw = None if evidence is None else _read_private(evidence, AUTHORIZATION)
    if raw is None:
        raise JobScriptRefused("the first job script install has no private authorization")
    try:
        granted = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise JobScriptRefused("the job script authorization cannot be read") from None
    prior = current.sha256 if current.present else None
    expected = {"script": NAME, "new": new, "install_sha256": digest, "prior_sha256": prior}
    if granted != expected:
        raise JobScriptRefused("the job script authorization does not match this release and file")


def _receipt(evidence: int) -> str | None:
    raw = _read_private(evidence, RECEIPT)
    if raw is None:
        return None
    try:
        transaction = json.loads(raw.decode("utf-8"))["transaction"]
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        raise JobScriptRefused("the job script receipt cannot be read") from None
    if not isinstance(transaction, str) or not _COMMIT_RE.fullmatch(transaction):
        raise JobScriptRefused("the job script receipt cannot be read")
    return transaction


def _set_receipt(evidence: int, transaction: str | None, *, only_from: str | None = None) -> None:
    """Make ``transaction`` the effective receipt; given ``only_from``, only while the receipt is
    that transaction's or lost, as the record of the one transaction under the lock proves."""
    if only_from is not None and _receipt(evidence) not in (only_from, None):
        return
    if transaction is None:
        try:
            os.unlink(RECEIPT, dir_fd=evidence)
        except FileNotFoundError:
            pass
        os.fsync(evidence)
        return
    _write_private(evidence, RECEIPT, json.dumps({"transaction": transaction}).encode())


def _json(raw: bytes):
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise JobScriptRefused("the job script transaction record cannot be read") from None


def _state_of(fields: dict) -> FileState:
    state = FileState(**fields)
    if state.present and not (_DIGEST_RE.fullmatch(state.sha256) and isinstance(state.mode, int)):
        raise JobScriptRefused("the job script transaction record cannot be read")
    return state


def _identity(value) -> tuple[int, int]:
    if not (isinstance(value, list) and len(value) == 2 and all(type(part) is int for part in value)):
        raise JobScriptRefused("the job script transaction record cannot be read")
    return value[0], value[1]


def _published(evidence: int, new: str) -> tuple[int, int] | None:
    raw = _read_private(evidence, f"{new}{_PUBLISHED}")
    return None if raw is None else _identity(_json(raw))


def _prior(evidence: int, new: str, state: FileState) -> bytes:
    data = _read_private(evidence, f"{new}{_PRIOR}")
    if data is None:
        raise JobScriptRefused("the job script's prior bytes are missing; the file is kept")
    if hashlib.sha256(data).hexdigest() != state.sha256:
        raise JobScriptRefused("the job script's prior bytes do not match their record; the file is kept")
    return data


def _listed(folder: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _read_private(folder: int, name: str) -> bytes | None:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=folder)
    except FileNotFoundError:
        return None
    except OSError:
        raise JobScriptRefused(f"the private job script file {name} is not a plain file") from None
    try:
        found = os.fstat(fd)
        owner, _group = _release_identity()
        if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1 or found.st_uid != owner or found.st_mode & 0o077:
            raise JobScriptRefused(f"the private job script file {name} is not a private plain file")
        return _read_all(fd)
    finally:
        os.close(fd)


def _write_private(folder: int, name: str, data: bytes) -> None:
    staging = _stage(folder, data, FileState(True, "", 0o600, *_release_identity()))
    try:
        os.rename(staging, name, src_dir_fd=folder, dst_dir_fd=folder)
    except BaseException:
        _unlink(folder, staging)
        raise
    os.fsync(folder)


# The destination file.


def _read_entry(folder: int) -> tuple[FileState, tuple[int, int] | None, bytes | None]:
    """The destination's state, the identity of its entry and its bytes. A link, a special file,
    a file with another hard link or extended attributes, or one that changes while it is read
    refuses."""
    try:
        found = os.stat(FILE, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return ABSENT, None, None
    if not stat.S_ISREG(found.st_mode):
        raise JobScriptRefused("the job script is a link or a special file")
    if found.st_nlink != 1:
        raise JobScriptRefused("the job script has another hard link")
    fd = os.open(FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=folder)
    try:
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (found.st_dev, found.st_ino):
            raise JobScriptRefused("the job script changed while it was read")
        if _extended_attributes(fd):
            raise JobScriptRefused("the job script has extended attributes that cannot be preserved")
        data = _read_all(fd)
    finally:
        os.close(fd)
    state = FileState(True, hashlib.sha256(data).hexdigest(), stat.S_IMODE(opened.st_mode), opened.st_uid, opened.st_gid)
    return state, (opened.st_dev, opened.st_ino), data


def _extended_attributes(fd: int) -> list[str]:
    try:
        return os.listxattr(fd)
    except OSError as error:
        if error.errno in _NO_XATTRS:  # a filesystem without extended attributes holds none
            return []
        raise JobScriptRefused("the job script's extended attributes cannot be read") from None


def _release_identity(system=os) -> tuple[int, int]:
    """The effective user and group of the release identity, which owns the move's folders, its
    private files and the file it publishes: the one place they are looked up. ``system`` is the
    os module. A system without them, as Windows, has no such identity, and the move refuses."""
    geteuid, getegid = getattr(system, "geteuid", None), getattr(system, "getegid", None)
    if geteuid is None or getegid is None:
        raise JobScriptRefused("this system has no effective user and group to own the job script")
    return geteuid(), getegid()


def _preservable(state: FileState) -> None:
    if not state.present:
        return
    if state.mode & 0o7000:
        raise JobScriptRefused("the job script's special mode bits cannot be preserved")
    uid, gid = _release_identity()
    if uid != 0 and (state.uid, state.gid) != (uid, gid):
        raise JobScriptRefused("the job script's owner cannot be preserved")


def _same_filesystem(evidence: int, destination: int) -> None:
    if os.fstat(evidence).st_dev != os.fstat(destination).st_dev:
        raise JobScriptRefused("the job script's folder and its rollback data are not on one filesystem")


def _publish(
    evidence: int,
    destination: int,
    data: bytes,
    state: FileState,
    expected: FileState,
    *,
    published: str | None = None,
    entry: tuple[int, int] | None = None,
) -> None:
    """Publish ``data`` with ``state``'s metadata over ``expected``, which is checked again first,
    with its entry when ``entry`` names one. The file is staged in the evidence folder, and the
    identity of the staged entry is flushed under ``published`` before the rename. Over an
    absence the rename never replaces an entry that appeared since; a publication that fails
    forgets the identity it noted."""
    staging = _stage(evidence, data, state)
    renamed = False
    try:
        if published is not None:
            staged = os.stat(staging, dir_fd=evidence, follow_symlinks=False)
            if staged.st_dev != os.fstat(destination).st_dev:
                raise JobScriptRefused("the staging file is not on the job script's filesystem")
            _write_private(evidence, published, json.dumps([staged.st_dev, staged.st_ino]).encode())
        current, identity, _data = _read_entry(destination)
        if current != expected or (entry is not None and identity != entry):
            raise JobScriptRefused("the job script changed before its publication; it is kept")
        if expected.present:
            os.rename(staging, FILE, src_dir_fd=evidence, dst_dir_fd=destination)
        else:
            _rename_noreplace(evidence, staging, destination, FILE)
        renamed = True
    finally:
        if not renamed:
            if published is not None:
                _unlink(evidence, published)
            _unlink(evidence, staging)
    os.fsync(destination)
    os.fsync(evidence)


def _remove(folder: int, expected: FileState, entry: tuple[int, int] | None) -> None:
    current, identity, _data = _read_entry(folder)
    if current != expected or identity != entry:
        raise JobScriptRefused("the job script changed before its removal; it is kept")
    os.unlink(FILE, dir_fd=folder)
    os.fsync(folder)


def _stage(folder: int, data: bytes, state: FileState) -> str:
    """An exclusive, flushed staging file in ``folder`` whose owner, group and mode, read back
    from the open file, are ``state``'s, and which carries no extended attribute."""
    for _attempt in range(16):
        name = f".{NAME}.{secrets.token_hex(8)}.partial"
        try:
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=folder)
            break
        except FileExistsError:
            continue
    else:
        raise JobScriptRefused("no staging name was free")
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        found = os.fstat(fd)
        if (found.st_uid, found.st_gid) != (state.uid, state.gid):
            try:
                os.fchown(fd, state.uid, state.gid)
            except PermissionError:
                raise JobScriptRefused("the job script's owner and group cannot be given to its staging file") from None
        os.fchmod(fd, state.mode)
        found = os.fstat(fd)
        if (found.st_uid, found.st_gid, stat.S_IMODE(found.st_mode)) != (state.uid, state.gid, state.mode):
            raise JobScriptRefused("the staging file's owner, group or mode cannot be set")
        if _extended_attributes(fd):
            raise JobScriptRefused("the staging file carries extended attributes")
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        _unlink(folder, name)
        raise
    os.close(fd)
    return name


def _unlink(folder: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=folder)
    except FileNotFoundError:
        pass


def _rename_noreplace(source_dir: int, source: str, target_dir: int, target: str) -> None:
    if _LIBC.renameat2(source_dir, source.encode(), target_dir, target.encode(), _RENAME_NOREPLACE) != 0:
        number = ctypes.get_errno()
        raise JobScriptRefused(f"the job script could not be published over its absence ({os.strerror(number)})")


def _read_all(fd: int) -> bytes:
    chunks = []
    while chunk := os.read(fd, 1 << 20):
        chunks.append(chunk)
    return b"".join(chunks)


class _Dirs:
    """Validated directory handles below the root home, opened by fixed names without following
    links: each one a directory the release identity owns that no group or other may write."""

    def __init__(self, root: Path) -> None:
        self.root, self.fds = root, []

    def __enter__(self) -> _Dirs:
        # The root home is the one the release validated (S-A), taken as it resolves.
        self.top = self._open(None, os.path.realpath(self.root))
        return self

    def __exit__(self, *exc) -> None:
        for fd in reversed(self.fds):
            os.close(fd)

    def destination(self) -> int:
        fd = self.top
        for name in DESTINATION:
            try:
                fd = self._open(fd, name)
            except FileNotFoundError:
                raise JobScriptRefused("the job script's folder is missing") from None
        return fd

    def evidence(self, *, create: bool) -> int | None:
        fd = self.top
        for depth, name in enumerate(EVIDENCE):
            if create:
                try:
                    os.mkdir(name, 0o700, dir_fd=fd)
                    os.fsync(fd)  # the new folder's entry is flushed too
                except FileExistsError:
                    pass
            try:
                fd = self._open(fd, name, private=depth > 0)
            except FileNotFoundError:
                return None
        return fd

    def nearest_evidence(self) -> int:
        """The deepest evidence folder that exists, where the transaction's files will be."""
        fd = self.top
        for depth, name in enumerate(EVIDENCE):
            try:
                fd = self._open(fd, name, private=depth > 0)
            except FileNotFoundError:
                break
        return fd

    def _open(self, parent: int | None, name: str, *, private: bool = False) -> int:
        try:
            fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
        except FileNotFoundError:
            raise
        except OSError:
            raise JobScriptRefused(f"the folder {name} is not a plain folder") from None
        self.fds.append(fd)
        found = os.fstat(fd)
        uid, gid = _release_identity()
        # Writable by others, or by a group that is not the release identity's own, is refused.
        shared = found.st_mode & 0o002 or (found.st_mode & 0o020 and found.st_gid != gid)
        if found.st_uid != uid or shared or (private and found.st_mode & 0o077):
            raise JobScriptRefused(f"the folder {Path(name).name} is not the release identity's own")
        return fd
