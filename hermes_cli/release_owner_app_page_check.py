"""Move the hourly page check to the copy of a new owner app commit, with its way back (card 7).

Each hour the owner actions check on Server 1 runs ``~/.hermes/scripts/page-check-hourly.sh``.
The one copy path in that script names a folder ``~/page-check/<40 hex>`` that holds the source
of one owner app commit with its installed packages.  ``move`` makes the copy of a new commit
from its release archive (the plain tar of ``fetch_source``) and the packages of the old copy,
keeps the script as it was in a way-back copy, and then names the new copy in the script.
``move_back`` puts that way-back copy in place of the script again.

Each write goes to a new temporary file beside its target and then replaces the target with
``os.replace``, so the hourly check reads the old script or the new one whole.  A refusal raises
``PageCheckRefused`` with one reason of a closed list and never changes the script.  The module
is dormant: nothing imports it before card 9 of the plan.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import tarfile
import tempfile
from pathlib import Path

from hermes_constants import get_default_hermes_root

__all__ = ("HOURLY", "PageCheckRefused", "move", "move_back")

HOURLY = "page-check-hourly.sh"

_COMMIT = re.compile("[0-9a-f]{40}")
_LOCK = Path("tools", "page-check", "package-lock.json")
_PACKAGES = Path("tools", "page-check", "node_modules")


class PageCheckRefused(RuntimeError):
    """A refusal of the move or of its way back; the message is the reason only."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def move(
    commit: str,
    archive: str | os.PathLike,
    *,
    scripts: str | os.PathLike | None = None,
    copies: str | os.PathLike | None = None,
) -> str:
    """Point the hourly script at the copy of ``commit``; return ``"moved"`` or ``"already"``."""
    _check(commit)
    scripts = _scripts(scripts)
    copies = Path.home() / "page-check" if copies is None else Path(copies)
    script = scripts / HOURLY
    try:
        text, mode = _read(script)
    except (OSError, ValueError):
        raise PageCheckRefused("no_script") from None
    prefix = re.escape(os.fsencode(copies) + b"/")
    # The lookahead finds each occurrence, overlapping ones too.
    found = [m.span(1) for m in re.finditer(b"(?=" + prefix + rb"([0-9a-f]{40})(?![0-9a-fA-F]))", text)]
    if len(found) != 1:
        raise PageCheckRefused("copy_unclear")
    start, end = found[0]
    old = text[start:end].decode("ascii")
    if old == commit:
        return "already"
    copy = copies / commit
    try:
        kind = stat.S_IFMT(os.lstat(copy).st_mode)
    except FileNotFoundError:
        kind = None
    except (OSError, ValueError):
        raise PageCheckRefused("copy_failed") from None
    if kind is None:
        _make_copy(archive, copies / old, copies / f".{commit}.tmp", copy)
    elif kind != stat.S_IFDIR:  # a link is not a folder
        raise PageCheckRefused("copy_failed")
    _write(scripts / f"{HOURLY}.before-{commit[:8]}", text, mode)
    _write(script, text[:start] + commit.encode("ascii") + text[end:], mode)
    return "moved"


def move_back(commit: str, *, scripts: str | os.PathLike | None = None) -> None:
    """Put the way-back copy of ``commit`` in place of the hourly script; the way-back copy stays."""
    _check(commit)
    scripts = _scripts(scripts)
    way_back = scripts / f"{HOURLY}.before-{commit[:8]}"
    try:
        if not stat.S_ISREG(os.lstat(way_back).st_mode):  # a link, a folder or a pipe is never opened
            raise PageCheckRefused("no_way_back")
        text, mode = _read(way_back)
    except (OSError, ValueError):
        raise PageCheckRefused("no_way_back") from None
    _write(scripts / HOURLY, text, mode)


def _check(commit: object) -> None:
    if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
        raise PageCheckRefused("bad_commit")


def _scripts(scripts: str | os.PathLike | None) -> Path:
    return get_default_hermes_root() / "scripts" if scripts is None else Path(scripts)


def _read(path: Path) -> tuple[bytes, int]:
    """The bytes and the mode of a file."""
    with open(path, "rb") as handle:
        return handle.read(), stat.S_IMODE(os.fstat(handle.fileno()).st_mode)


def _make_copy(archive: str | os.PathLike, old: Path, temp: Path, copy: Path) -> None:
    """Steps f and g; a refusal removes the temporary folder."""
    try:
        _unpack(archive, temp)
        _settle(old, temp, copy)
    except PageCheckRefused:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def _unpack(archive: str | os.PathLike, temp: Path) -> None:
    """Step f: a new temporary folder with mode 0700 and the archive unpacked by the filter ``data``."""
    try:
        _remove(temp)
        os.mkdir(temp, 0o700)
        with tarfile.open(archive, "r:") as source:  # a plain tar, as fetch_source makes it
            source.extractall(temp, filter="data")
    except Exception:  # each error of the unpacking; a hard link to no member raises KeyError
        raise PageCheckRefused("unpack_refused") from None


def _remove(path: Path) -> None:
    """Remove a stale temporary folder, or a file or link in its place, never what a link names."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(info.st_mode):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def _settle(old: Path, temp: Path, copy: Path) -> None:
    """Step g: the same lock file, the packages of the old copy, then the rename."""
    old_lock = _lock(old)
    if old_lock is None or old_lock != _lock(temp):
        raise PageCheckRefused("lock_changed")
    packages = old / _PACKAGES
    try:
        packages_mode = os.lstat(packages).st_mode
    except FileNotFoundError:
        packages_mode = 0
    except OSError:
        raise PageCheckRefused("copy_failed") from None
    if not stat.S_ISDIR(packages_mode):  # nothing is read through a link
        raise PageCheckRefused("no_packages")
    try:
        shutil.copytree(packages, temp / _PACKAGES, symlinks=True)
        os.rename(temp, copy)
    except OSError:
        raise PageCheckRefused("copy_failed") from None


def _lock(folder: Path) -> bytes | None:
    """The lock file of a copy, or None when it is missing."""
    try:
        with open(folder / _LOCK, "rb") as handle:
            return handle.read()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None
    except OSError:
        raise PageCheckRefused("copy_failed") from None


def _write(target: Path, data: bytes, mode: int) -> None:
    """Write a new temporary file in the folder of ``target``, then put it in place with ``os.replace``."""
    fd, temp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
            os.fchmod(fd, mode)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temp, target)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
