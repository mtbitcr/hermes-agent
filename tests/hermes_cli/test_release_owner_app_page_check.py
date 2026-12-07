"""Focused tests for the dormant page check move (card 7 of the owner app release plan).

Each test builds a temporary home laid out as Server 1 is today (points 3 to 5 of
the owner facts): the hourly script, two copies with a lock file and packages,
the twenty way-back copies of the hand script and the two access files, and an
archive made with ``tarfile``.  Failures are forced with fakes and monkeypatch;
no test runs a command or touches a server.
"""

from __future__ import annotations

import builtins
import errno
import inspect
import io
import json
import os
import shutil
import stat
import sys
import tarfile
from pathlib import Path

import pytest

from hermes_cli import release_owner_app_page_check as page_check
from hermes_cli.release_owner_app_page_check import HOURLY, PageCheckRefused, move, move_back
from hermes_constants import get_default_hermes_root

REPO = Path(__file__).resolve().parents[2]
ENTRY = REPO / "tests" / "fork_freeze" / "dormant_modules.d" / "hermes_cli__release_owner_app_page_check.py.json"

PUBLIC = {"HOURLY", "PageCheckRefused", "move", "move_back"}
REASONS = {
    "bad_commit",
    "no_script",
    "copy_unclear",
    "unpack_refused",
    "lock_changed",
    "no_packages",
    "copy_failed",
    "no_way_back",
}

OLD = "0c4e1d2b9a8f7e6d5c4b3a291807f6e5d4c3b2a1"  # the copy that the hourly script names today
OTHER = "5d0e7c3a1b2f4e6d8c0a9b7e5f3d1c2b4a6e8f0d"  # the second copy of today (point 4)
NEW = "7b1f00c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8"  # the new owner app commit
THIRD = "9e8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a2f1e0d"
HAND = tuple(f"{0x1A2B3C00 + n:08x}" for n in range(20))  # the way-back copies of s1-page-check-move.sh (point 5)
ACCESS = ("owner-pages.env", "owner-actions.env")
LOCK_PATH = Path("tools", "page-check", "package-lock.json")
MODULES = Path("tools", "page-check", "node_modules")
LOCK = b'{"name": "page-check", "lockfileVersion": 3, "packages": {"node_modules/left-pad": {"version": "1.3.0"}}}\n'
README = b"owner app, new commit\n"
RUN_SH = b'#!/bin/sh\nexec node check.js "$@"\n'
CHECK_JS = "// prüft die Seiten ✓\n".encode()
DOC_NAME = "docs/Prüfung-名前.md"
DOC = "mehrbyte ✓\n".encode()

MUTATIONS = {
    "os.mkdir",
    "os.rename",
    "os.remove",
    "os.rmdir",
    "os.symlink",
    "os.link",
    "os.chmod",
    "os.chown",
    "os.utime",
    "os.truncate",
    "os.mkfifo",
    "os.mknod",
    "tempfile.mkstemp",
    "tempfile.mkdtemp",
    "shutil.copyfile",
    "shutil.copymode",
    "shutil.copystat",
    "shutil.copytree",
    "shutil.move",
    "shutil.rmtree",
}
COMMANDS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty"}
_CHANGED_ARGUMENT = {
    "os.mkdir": 0,
    "os.rmdir": 0,
    "os.remove": 0,
    "os.chmod": 0,
    "os.chown": 0,
    "os.utime": 0,
    "os.truncate": 0,
    "os.symlink": 1,
    "os.link": 1,
    "tempfile.mkstemp": 0,
}


# --- a record of the file system calls (point 22 k), by an audit hook ---


class _Record:
    """Audit events of a ``with record:`` block; a read of a path in ``fail`` raises at its open (a fake).

    ``reached`` holds the real path of each file opened for reading and each folder listed by name,
    resolved at the moment of the open or the listing."""

    def __init__(self) -> None:
        self.events: list[tuple[str, tuple]] = []
        self.reached: list[str] = []
        self.fail: dict[str, int] = {}
        self.active = False

    def __enter__(self) -> _Record:
        self.active = True
        return self

    def __exit__(self, *exc_info) -> None:
        self.active = False

    def opens(self) -> list[tuple[str, int]]:
        """Path and flags of each file opened by name, in order."""
        return [args for event, args in self.events if event == "open"]

    def reads(self) -> list[str]:
        return [path for path, flags in self.opens() if flags & os.O_ACCMODE == os.O_RDONLY]

    def changes(self) -> list[tuple[str, tuple]]:
        """Each open for writing and each call that changes the file system."""
        return [
            (event, args)
            for event, args in self.events
            if event in MUTATIONS or (event == "open" and args[1] & os.O_ACCMODE != os.O_RDONLY)
        ]


_RECORDS: list[_Record] = []
_FAMILIES = ("os.", "shutil.", "tempfile.", "subprocess.", "socket.", "urllib.", "http.", "pty.")


def _real(path: str) -> str:
    """The real path of a name now; a name opened beside a folder descriptor stays as it is."""
    return os.path.realpath(path) if os.path.isabs(path) else path


def _audit(event: str, args: tuple) -> None:
    if not _RECORDS or not _RECORDS[-1].active:
        return
    record = _RECORDS[-1]
    if event == "open":
        path, _mode, flags = args
        if isinstance(path, int):
            return  # a file object over a descriptor that is open already
        path = os.fsdecode(path)
        if path in record.fail and flags & os.O_ACCMODE == os.O_RDONLY:
            raise OSError(record.fail[path], os.strerror(record.fail[path]), path)
        record.events.append((event, (path, flags)))
        if flags & os.O_ACCMODE == os.O_RDONLY:
            record.reached.append(_real(path))
    elif event == "import" or event.startswith(_FAMILIES):
        record.events.append((event, args))
        if event in ("os.listdir", "os.scandir") and isinstance(args[0], (str, bytes, os.PathLike)):
            record.reached.append(_real(os.fsdecode(args[0])))


sys.addaudithook(_audit)


@pytest.fixture
def record():
    current = _Record()
    _RECORDS.append(current)
    yield current
    _RECORDS.remove(current)


def _changed_paths(record: _Record) -> list[str]:
    """Absolute paths that the recorded changes touch (names beside a folder descriptor are left out)."""
    paths = []
    for event, args in record.changes():
        if event == "os.rename":
            candidates = args[:2]
        elif event == "open":
            candidates = args[:1]
        elif event in _CHANGED_ARGUMENT:
            candidates = [args[_CHANGED_ARGUMENT[event]]]
        else:
            continue
        for path in candidates:
            if isinstance(path, (str, bytes, os.PathLike)) and os.path.isabs(os.fsdecode(path)):
                paths.append(os.fsdecode(path))
    return paths


# --- a temporary home laid out as Server 1 (points 3 to 5) ---


def _put(path: Path, data: bytes, mode: int) -> Path:
    path.write_bytes(data)
    os.chmod(path, mode)
    return path


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _script(copies: Path, commit: str, secrets: Path) -> bytes:
    """An hourly script of the form of point 3: five lines, the copy path once, on line 4."""
    access = b" ".join(os.fsencode(secrets / name) for name in ACCESS)
    return b"".join(
        [
            b"#!/bin/sh\n",
            b"# owner page check, every hour\n",
            b"set -eu\n",
            b"cd " + os.fsencode(copies) + b"/" + commit.encode() + b" || exit 1\n",
            b"sh tools/page-check/run.sh " + access + b"\n",
        ]
    )


class Site:
    def __init__(self, root: Path, *, copies: Path | None = None, scripts: Path | None = None) -> None:
        self.root = root
        self.home = root / "home"
        self.secrets = self.home / ".hermes" / "secrets"
        self.scripts = scripts or self.home / ".hermes" / "scripts"
        self.copies = copies or self.home / "page-check"
        self.script = self.scripts / HOURLY
        self.archive = root / "archives" / f"{NEW}.tar"

    @property
    def folders(self) -> dict[str, Path]:
        return {"scripts": self.scripts, "copies": self.copies}

    def way_back(self, commit: str) -> Path:
        return self.scripts / f"{HOURLY}.before-{commit[:8]}"

    def temp(self, commit: str) -> Path:
        return self.copies / f".{commit}.tmp"

    def text(self, commit: str) -> bytes:
        return _script(self.copies, commit, self.secrets)


def _make_copy(folder: Path, secrets: Path) -> None:
    """A copy as the hand script leaves it: the source of one commit and its installed packages."""
    tool = folder / "tools" / "page-check"
    tool.mkdir(parents=True)
    _put(folder / "README.md", b"owner app\n", 0o644)
    _put(tool / "run.sh", RUN_SH, 0o755)
    _put(tool / "package-lock.json", LOCK, 0o644)
    modules = tool / "node_modules"
    (modules / "left-pad").mkdir(parents=True)
    _put(modules / "left-pad" / "index.js", b"module.exports = (text) => text;\n", 0o644)
    _put(modules / "left-pad" / "package.json", b'{"name": "left-pad"}\n', 0o644)
    (modules / ".bin").mkdir()
    os.symlink("../left-pad/index.js", modules / ".bin" / "left-pad")
    os.symlink("../absent", modules / "dangling")
    os.symlink(secrets / ACCESS[0], modules / "access")  # copied as a link, never read


def _member(name: str, kind: bytes = tarfile.REGTYPE, *, data: bytes = b"", mode: int = 0o644, link: str = ""):
    info = tarfile.TarInfo(name)
    info.type, info.mode, info.linkname, info.mtime = kind, mode, link, 1_764_547_200
    info.size = len(data) if kind == tarfile.REGTYPE else 0
    return info, data


def _file(name: str, data: bytes, mode: int = 0o644):
    return _member(name, data=data, mode=mode)


def _symlink(name: str, target: str):
    return _member(name, tarfile.SYMTYPE, mode=0o777, link=target)


def _hardlink(name: str, target: str):
    return _member(name, tarfile.LNKTYPE, link=target)


def _source(lock: bytes | None = LOCK) -> list:
    """The tree of the new commit: files, an executable and a symlink (point 6)."""
    members = [
        _file("README.md", README),
        _file("tools/page-check/run.sh", RUN_SH, 0o755),
        _file("tools/page-check/check.js", CHECK_JS),
        _symlink("tools/page-check/current.js", "check.js"),
        _file(DOC_NAME, DOC),
    ]
    if lock is not None:
        members.append(_file(str(LOCK_PATH), lock))
    return members


def _tar(path: Path, members) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:  # a plain tar, as fetch_source returns it
        for info, data in members:
            archive.addfile(info, io.BytesIO(data) if info.isreg() else None)
    return path


def _build_site(root: Path, monkeypatch, *, copies: Path | None = None, scripts: Path | None = None, mode: int = 0o700) -> Site:
    site = Site(root, copies=copies, scripts=scripts)
    monkeypatch.setenv("HOME", str(site.home))
    monkeypatch.setenv("HERMES_HOME", str(site.home / ".hermes"))
    site.secrets.mkdir(parents=True)
    for name in ACCESS:
        _put(site.secrets / name, b"TOKEN=not-a-real-token\n", 0o600)
    site.scripts.mkdir(parents=True, exist_ok=True)
    _put(site.script, site.text(OLD), mode)
    for prefix in HAND:
        _put(site.way_back(prefix), site.text(prefix * 5), 0o700)
    _put(site.scripts / "other-hourly.sh", b"#!/bin/sh\necho other\n", 0o700)
    for commit in (OLD, OTHER):
        _make_copy(site.copies / commit, site.secrets)
    _tar(site.archive, _source())
    return site


@pytest.fixture
def site(tmp_path, monkeypatch) -> Site:
    return _build_site(tmp_path, monkeypatch)


def _snapshot(root: Path) -> dict[str, tuple]:
    """Each entry below root with its kind and mode, and its bytes or link target."""
    state = {}
    for folder, names, files in os.walk(root):
        for name in names + files:
            path = os.path.join(folder, name)
            info = os.lstat(path)
            key = os.path.relpath(path, root)
            if stat.S_ISLNK(info.st_mode):
                state[key] = ("link", os.readlink(path))
            elif stat.S_ISREG(info.st_mode):
                with open(path, "rb") as handle:
                    state[key] = ("file", stat.S_IMODE(info.st_mode), handle.read())
            else:
                state[key] = (stat.S_IFMT(info.st_mode), stat.S_IMODE(info.st_mode))
    return state


def _refused(reason: str, call, *args, **kwargs) -> PageCheckRefused:
    assert reason in REASONS  # each refusal that a call reaches is one of the closed list (point 16)
    with pytest.raises(PageCheckRefused) as caught:
        call(*args, **kwargs)
    error = caught.value
    assert error.reason == reason
    assert str(error) == reason and error.args == (reason,)  # the message names the reason only (point 16)
    assert error.__cause__ is None
    assert error.__context__ is None or error.__suppress_context__
    return error


def _assert_whole_new_copy(site: Site) -> None:
    """The copy of the new commit holds the whole archive (point 18 d) and the old copy's packages."""
    copy = site.copies / NEW
    assert _mode(copy) == 0o700
    assert (copy / "README.md").read_bytes() == README
    assert (copy / "tools/page-check/check.js").read_bytes() == CHECK_JS
    assert (copy / DOC_NAME).read_bytes() == DOC
    assert _mode(copy / "tools/page-check/run.sh") & 0o100
    assert os.readlink(copy / "tools/page-check/current.js") == "check.js"
    assert (copy / LOCK_PATH).read_bytes() == LOCK
    assert _snapshot(copy / MODULES) == _snapshot(site.copies / OLD / MODULES)


# --- fakes that force a read or a write to fail ---


class _BrokenRead:
    """Fake file: its open succeeded, and each read fails (EIO)."""

    def __init__(self, handle) -> None:
        self._handle = handle

    def read(self, *args):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    readall = readinto = readline = readlines = read

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        self._handle.close()

    def __getattr__(self, name):
        return getattr(self._handle, name)


class _FullDisk:
    """Fake file: its open succeeded, and each write fails (ENOSPC)."""

    def __init__(self, handle) -> None:
        self._handle = handle

    def write(self, data):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        self._handle.close()

    def __getattr__(self, name):
        return getattr(self._handle, name)


def _break_reads_of(monkeypatch, path: Path) -> None:
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        handle = real_open(file, *args, **kwargs)
        if not isinstance(file, int) and os.fspath(file) == os.fspath(path):
            return _BrokenRead(handle)
        return handle

    monkeypatch.setattr(builtins, "open", fake_open)


def _fail_new_files_in(monkeypatch, folder: Path, *, after: int = 0) -> None:
    """Fake: the write into a new file of folder fails (ENOSPC) after its open succeeded.

    The first ``after`` new files of the folder are written as usual."""
    real_open, real_write = os.open, os.write
    new_files: dict[int, int] = {}
    created = [0]

    def fake_open(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        new_files.pop(fd, None)
        if flags & os.O_CREAT and Path(os.fsdecode(path)).parent == folder:
            new_files[fd] = created[0]
            created[0] += 1
        return fd

    def fake_write(fd, data):
        if new_files.get(fd, -1) >= after:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real_write(fd, data)

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "write", fake_write)


def _fail_renames_into(monkeypatch, target: Path) -> None:
    """Fake: a rename to target fails (EIO); each other rename works."""

    def failing(real):
        def rename(src, dst, *args, **kwargs):
            if Path(os.fsdecode(dst)) == target:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real(src, dst, *args, **kwargs)

        return rename

    monkeypatch.setattr(os, "rename", failing(os.rename))
    monkeypatch.setattr(os, "replace", failing(os.replace))


def _remove_as_an_account_that_is_not_root(monkeypatch) -> None:
    """Fake: a name is removed from a folder only when its owner may write and search it (EACCES else).

    That is the rule for an account that is not root; root removes the name anyway, so without this
    fake a test run as root would not see what a refusal leaves behind."""
    needed = stat.S_IWUSR | stat.S_IXUSR

    def guarded(real):
        def remove(path, *, dir_fd=None):
            if dir_fd is not None and not os.path.isabs(path):
                folder = os.fstat(dir_fd)
            else:
                folder = os.lstat(os.path.dirname(os.fsdecode(path)) or ".")
            if folder.st_mode & needed != needed:
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
            return real(path, dir_fd=dir_fd)

        return remove

    for name in ("remove", "unlink", "rmdir"):
        monkeypatch.setattr(os, name, guarded(getattr(os, name)))


# --- point 9: the names, the arguments and the two default folders ---


def _imported(name: str, value: object) -> bool:
    """Whether the module binds name by an import: a module, or the object of that name in another module."""
    if inspect.ismodule(value):
        return True
    home = sys.modules.get(getattr(value, "__module__", None) or "")
    return home is not None and home is not page_check and getattr(home, name, None) is value


def test_module_holds_the_names_of_point_9_and_no_other_public_name():
    assert sorted(page_check.__all__) == sorted(PUBLIC)
    bound = {name for name, value in vars(page_check).items() if not name.startswith("_") and not _imported(name, value)}
    assert bound == PUBLIC
    assert HOURLY == "page-check-hourly.sh"


def test_page_check_refused_is_a_runtime_error_with_its_reason():
    error = PageCheckRefused("no_script")
    assert isinstance(error, RuntimeError)
    assert error.reason == "no_script"
    assert str(error) == "no_script" and error.args == ("no_script",)


def test_move_and_move_back_take_the_arguments_of_point_9():
    parameter = inspect.Parameter
    assert [(p.name, p.kind, p.default) for p in inspect.signature(move).parameters.values()] == [
        ("commit", parameter.POSITIONAL_OR_KEYWORD, parameter.empty),
        ("archive", parameter.POSITIONAL_OR_KEYWORD, parameter.empty),
        ("scripts", parameter.KEYWORD_ONLY, None),
        ("copies", parameter.KEYWORD_ONLY, None),
    ]
    assert [(p.name, p.kind, p.default) for p in inspect.signature(move_back).parameters.values()] == [
        ("commit", parameter.POSITIONAL_OR_KEYWORD, parameter.empty),
        ("scripts", parameter.KEYWORD_ONLY, None),
    ]


@pytest.mark.parametrize("root", ["native", "custom root"])
def test_folders_default_to_the_root_scripts_and_the_home_page_check(tmp_path, monkeypatch, root):
    if root == "native":
        scripts = tmp_path / "home" / ".hermes" / "scripts"
        hermes_home = tmp_path / "home" / ".hermes" / "profiles" / "work"
    else:
        scripts = tmp_path / "srv" / "hermes" / "scripts"
        hermes_home = tmp_path / "srv" / "hermes" / "profiles" / "work"
    site = _build_site(tmp_path, monkeypatch, scripts=scripts)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    assert get_default_hermes_root() / "scripts" == scripts
    assert Path.home() / "page-check" == site.copies
    original = site.script.read_bytes()

    assert move(NEW, site.archive) == "moved"
    assert site.script.read_bytes() == site.text(NEW)
    _assert_whole_new_copy(site)

    move_back(NEW)
    assert site.script.read_bytes() == original


# --- points 3 to 6, 10 a to j, 11, 18 a and d, 19 e: the move and its way back (point 22 a) ---


@pytest.mark.parametrize("mode", [0o700, 0o751])
def test_move_names_the_commit_and_move_back_restores_the_script(tmp_path, monkeypatch, mode):
    site = _build_site(tmp_path, monkeypatch, mode=mode)
    original = site.script.read_bytes()
    scripts_before = _snapshot(site.scripts)
    old_copies = {commit: _snapshot(site.copies / commit) for commit in (OLD, OTHER)}

    assert move(NEW, site.archive, **site.folders) == "moved"

    moved = site.script.read_bytes()
    assert moved == site.text(NEW) and _mode(site.script) == mode
    lines_before, lines_after = original.splitlines(keepends=True), moved.splitlines(keepends=True)
    assert len(lines_after) == 5
    assert [n for n, (a, b) in enumerate(zip(lines_before, lines_after)) if a != b] == [3]
    assert moved.count(os.fsencode(site.copies / NEW)) == 1
    way_back = site.way_back(NEW)
    assert way_back.name == f"page-check-hourly.sh.before-{NEW[:8]}"
    assert (way_back.read_bytes(), _mode(way_back)) == (original, mode)
    scripts_after = _snapshot(site.scripts)
    assert set(scripts_after) == set(scripts_before) | {way_back.name}
    assert {k: v for k, v in scripts_after.items() if k not in (HOURLY, way_back.name)} == {
        k: v for k, v in scripts_before.items() if k != HOURLY
    }
    _assert_whole_new_copy(site)
    assert {commit: _snapshot(site.copies / commit) for commit in (OLD, OTHER)} == old_copies
    assert sorted(os.listdir(site.copies)) == sorted([OLD, OTHER, NEW])

    move_back(NEW, scripts=site.scripts)

    assert (site.script.read_bytes(), _mode(site.script)) == (original, mode)
    assert (way_back.read_bytes(), _mode(way_back)) == (original, mode)


def test_move_changes_only_the_one_copy_path_in_multibyte_and_nul_text(site):
    copies = os.fsencode(site.copies)
    script = b"".join(
        [
            b"#!/bin/sh\n",
            "# stündliche Prüfung ✓, zuletzt ".encode() + OLD.encode() + b"\n",
            b"set -eu \x00 \xff\xfe\n",
            b"cd " + copies + b"/" + OLD.encode() + b" || exit 1\n",
            b"sh run.sh " + copies + b"/" + OTHER.encode() + b"0 " + copies + b"/" + OLD.upper().encode(),
            b" " + copies + b"/README\n",
        ]
    )
    _put(site.script, script, 0o700)

    assert move(NEW, site.archive, **site.folders) == "moved"

    line = b"cd " + copies + b"/"
    assert site.script.read_bytes() == script.replace(line + OLD.encode(), line + NEW.encode())
    assert site.way_back(NEW).read_bytes() == script
    move_back(NEW, scripts=site.scripts)
    assert site.script.read_bytes() == script


def test_move_and_move_back_with_multibyte_folders_given_as_text(tmp_path, monkeypatch):
    home = tmp_path / "home"
    site = _build_site(
        tmp_path, monkeypatch, copies=home / "Seiten-Prüfung.v2+ (✓)", scripts=home / ".hermes" / "skripte ü"
    )
    archive = site.archive.rename(site.archive.with_name("Prüfung ✓.tar"))
    original = site.script.read_bytes()

    assert move(NEW, str(archive), scripts=str(site.scripts), copies=f"{site.copies}/") == "moved"
    assert site.script.read_bytes() == site.text(NEW)
    _assert_whole_new_copy(site)

    move_back(NEW, scripts=str(site.scripts))
    assert site.script.read_bytes() == original


def test_zero_commit_is_forty_lowercase_hex_and_moves(site):
    zero = "0" * 40
    original = site.script.read_bytes()
    assert move(zero, site.archive, **site.folders) == "moved"
    assert site.script.read_bytes() == site.text(zero)
    move_back(zero, scripts=site.scripts)
    assert site.script.read_bytes() == original


# --- points 10 a and 11: bad_commit before any read (point 22 i) ---


BAD_COMMITS = [
    pytest.param(NEW[:39], id="short"),
    pytest.param(NEW.upper(), id="upper-case"),
    pytest.param(NEW + "0", id="41 characters"),
    pytest.param("", id="empty"),
    pytest.param(None, id="missing"),
    pytest.param("-" + NEW[1:], id="negative"),
    pytest.param(NEW[:39] + "\x00", id="NUL"),
    pytest.param(NEW[:39] + "ü", id="multibyte"),
    pytest.param("٣" * 40, id="multibyte digits"),
    pytest.param(NEW + "\n", id="trailing newline"),
    pytest.param("g" * 40, id="not hex"),
    pytest.param(NEW.encode(), id="bytes"),
    pytest.param(int(NEW, 16), id="number"),
]


@pytest.mark.parametrize("commit", BAD_COMMITS)
def test_bad_commit_is_refused_before_any_read(tmp_path, record, commit):
    absent = tmp_path / "absent"  # nothing exists here: a read would refuse with another reason
    with record:
        _refused("bad_commit", move, commit, absent / "archive.tar", scripts=absent / "scripts", copies=absent / "copies")
        _refused("bad_commit", move_back, commit, scripts=absent / "scripts")
    assert record.events == []


# --- point 10 b: no_script ---


@pytest.mark.parametrize("case", ["script missing", "scripts folder missing", "script is a folder", "scripts path with NUL"])
def test_script_that_cannot_be_read_refuses_no_script(site, case):
    scripts = site.scripts
    if case == "script missing":
        site.script.unlink()
    elif case == "scripts folder missing":
        scripts = site.root / "absent"
    elif case == "script is a folder":
        site.script.unlink()
        site.script.mkdir()
    else:
        scripts = Path(f"{site.scripts}\x00")
    before = _snapshot(site.root)
    _refused("no_script", move, NEW, site.archive, scripts=scripts, copies=site.copies)
    assert _snapshot(site.root) == before


# --- point 10 c: copy_unclear (point 22 c) ---


def _unclear_script(site: Site, case: str) -> bytes:
    copies = os.fsencode(site.copies)

    def path(commit: str) -> bytes:
        return copies + b"/" + commit.encode()

    return {
        "no copy": b"#!/bin/sh\ncd /srv/elsewhere || exit 1\n",
        "two copies": b"cd " + path(OLD) + b"\ncd " + path(OTHER) + b"\n",
        "the same copy twice": b"cd " + path(OLD) + b" && ls " + path(OLD) + b"\n",
        "the new commit twice": b"cd " + path(NEW) + b" && ls " + path(NEW) + b"\n",
        "41 hex": b"cd " + path(OLD + "a") + b"\n",
        "upper-case hex digit after": b"cd " + path(OLD + "A") + b"\n",
        "upper-case commit": b"cd " + path(OLD.upper()) + b"\n",
        "39 hex": b"cd " + path(OLD[:39]) + b"\n",
        "empty": b"",
    }[case]


@pytest.mark.parametrize(
    "case",
    [
        "no copy",
        "two copies",
        "the same copy twice",
        "the new commit twice",
        "41 hex",
        "upper-case hex digit after",
        "upper-case commit",
        "39 hex",
        "empty",
    ],
)
def test_script_that_names_not_exactly_one_copy_refuses_copy_unclear(site, case):
    _put(site.script, _unclear_script(site, case), 0o700)
    before = _snapshot(site.root)
    _refused("copy_unclear", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


# --- point 10 d: "already" (point 22 d) ---


def test_script_that_names_the_commit_already_returns_already_and_writes_nothing(site, record):
    before = _snapshot(site.root)
    with record:
        assert move(OLD, site.root / "no-archive.tar", **site.folders) == "already"
    assert _snapshot(site.root) == before
    assert [path for path, _ in record.opens()] == [str(site.script)]
    assert record.changes() == []


# --- point 10 e: an existing copy (point 22 g) ---


def test_existing_copy_of_the_commit_is_used_as_it_is_with_no_unpacking(site, record):
    copy = site.copies / NEW
    copy.mkdir()
    _put(copy / "made-by-hand.txt", b"a copy made by the hand script\n", 0o644)
    (site.copies / OLD / LOCK_PATH).write_bytes(b"another lock\n")  # step g is not run for a copy that exists
    shutil.rmtree(site.copies / OLD / MODULES)
    original = site.script.read_bytes()
    copy_before, copy_mode = _snapshot(copy), _mode(copy)
    archive = site.root / "no-archive.tar"

    with record:
        assert move(NEW, archive, **site.folders) == "moved"

    assert _snapshot(copy) == copy_before and _mode(copy) == copy_mode
    assert not os.path.lexists(site.temp(NEW))
    assert str(archive) not in [path for path, _ in record.opens()]
    assert [event for event, _ in record.events if event == "os.mkdir"] == []
    assert site.script.read_bytes() == site.text(NEW)
    assert site.way_back(NEW).read_bytes() == original


@pytest.mark.parametrize("form", ["file", "symlink to a folder", "dangling symlink"])
def test_copy_path_that_is_not_a_folder_refuses_copy_failed(site, record, form):
    copy = site.copies / NEW
    if form == "file":
        copy.write_bytes(b"not a folder\n")
    elif form == "symlink to a folder":
        os.symlink(site.copies / OTHER, copy)
    else:
        os.symlink(site.root / "absent", copy)
    before = _snapshot(site.root)
    with record:
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before
    assert str(site.archive) not in record.reads()


def test_copies_path_with_nul_refuses_copy_failed(site):
    copies = Path(f"{site.copies}\x00x")
    _put(site.script, _script(copies, OLD, site.secrets), 0o700)
    before = _snapshot(site.root)
    _refused("copy_failed", move, NEW, site.archive, scripts=site.scripts, copies=copies)
    assert _snapshot(site.root) == before


# --- point 10 f: the temporary folder and the unpacking (points 22 e and h) ---


@pytest.mark.parametrize("form", ["folder", "file", "symlink"])
def test_stale_temporary_folder_of_an_earlier_try_is_removed_first(site, form):
    temp = site.temp(NEW)
    victim = site.root / "victim"
    victim.mkdir()
    _put(victim / "keep.txt", b"keep\n", 0o644)
    if form == "folder":
        (temp / "deep" / "er").mkdir(parents=True)
        _put(temp / "stale.txt", b"stale\n", 0o644)
        _put(temp / "deep" / "er" / "file", b"stale\n", 0o644)
        os.symlink(victim, temp / "victim")
        (temp / MODULES / "stale-package").mkdir(parents=True)
    elif form == "file":
        temp.write_bytes(b"stale\n")
    else:
        os.symlink(victim, temp)
    victim_before = _snapshot(victim)

    assert move(NEW, site.archive, **site.folders) == "moved"

    copy = site.copies / NEW
    for stale in ("stale.txt", "deep", "victim", MODULES / "stale-package"):
        assert not os.path.lexists(copy / stale)
    assert _snapshot(victim) == victim_before and not victim.is_symlink()
    assert not os.path.lexists(temp)
    _assert_whole_new_copy(site)


def test_stale_temporary_folder_with_package_folders_without_write_permission_is_removed_first(site, monkeypatch):
    """Point 17: a move that stopped while it copied the packages left their folders without write permission."""
    old_modules = site.copies / OLD / MODULES
    os.chmod(old_modules / "left-pad", 0o555)
    stale = site.temp(NEW) / MODULES
    shutil.copytree(old_modules, stale, symlinks=True)  # with the modes, as step g copies them
    os.symlink(old_modules / "left-pad", stale / "old-left-pad")  # a link to a folder of the old copy
    (stale / "no-bits").mkdir()
    _put(stale / "no-bits" / "index.js", b"stale\n", 0o644)
    os.chmod(stale / "no-bits", 0)  # a folder with no mode bits at all
    os.chmod(stale, 0o555)
    os.chmod(site.temp(NEW), 0o500)  # and the temporary folder itself without write permission
    old_before = _snapshot(site.copies / OLD)
    with monkeypatch.context() as patch:
        _remove_as_an_account_that_is_not_root(patch)
        assert move(NEW, site.archive, **site.folders) == "moved"
    assert not os.path.lexists(site.temp(NEW))
    _assert_whole_new_copy(site)
    assert _snapshot(site.copies / OLD) == old_before and _mode(old_modules / "left-pad") == 0o555


def _hostile(site: Site, case: str) -> list:
    return {
        "member above the folder": [_file("../escape.txt", b"x")],
        "member above through a folder": [_file("tools/../../escape.txt", b"x")],
        "symlink to an absolute path": [_symlink("tools/page-check/abs", str(site.root / "outside.txt"))],
        "symlink out of the folder": [_symlink("tools/up", "../../outside")],
        "hard link to an absolute path": [_hardlink("tools/hard", str(site.secrets / ACCESS[0]))],
        "hard link out of the folder": [_hardlink("tools/hard", f"../{OLD}/README.md")],
        "symlink to the parent, then a member through it": [_symlink("up", ".."), _file("up/escape.txt", b"x")],
        "fifo": [_member("tools/page-check/pipe", tarfile.FIFOTYPE)],
    }[case]


@pytest.mark.parametrize(
    "case",
    [
        "member above the folder",
        "member above through a folder",
        "symlink to an absolute path",
        "symlink out of the folder",
        "hard link to an absolute path",
        "hard link out of the folder",
        "symlink to the parent, then a member through it",
        "fifo",
    ],
)
def test_archive_member_that_leaves_its_folder_refuses_unpack_refused(site, record, case):
    _tar(site.archive, _source()[:2] + _hostile(site, case) + _source()[2:])
    before = _snapshot(site.root)
    with record:
        _refused("unpack_refused", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before
    assert [path for path in _changed_paths(record) if not Path(path).is_relative_to(site.temp(NEW))] == []


def test_absolute_member_name_is_unpacked_inside_the_temporary_folder(site):
    outside = site.root / "outside" / "marker.txt"
    _tar(site.archive, _source() + [_file(str(outside), b"marker\n")])
    assert move(NEW, site.archive, **site.folders) == "moved"
    assert not os.path.lexists(outside.parent)
    assert (site.copies / NEW / str(outside).lstrip("/")).read_bytes() == b"marker\n"


@pytest.mark.parametrize("case", ["missing", "empty", "not a tar", "path with NUL"])
def test_archive_that_cannot_be_unpacked_refuses_unpack_refused(site, case):
    archive = site.archive
    if case == "missing":
        archive = site.root / "absent.tar"
    elif case == "empty":
        _put(archive, b"", 0o644)
    elif case == "not a tar":
        _put(archive, "kein Archiv ✓\x00".encode() * 200, 0o644)
    else:
        archive = Path(f"{site.archive}\x00")
    before = _snapshot(site.root)
    _refused("unpack_refused", move, NEW, archive, **site.folders)
    assert _snapshot(site.root) == before


def test_copies_folder_that_is_missing_refuses_unpack_refused(site):
    copies = site.root / "absent"
    _put(site.script, _script(copies, OLD, site.secrets), 0o700)
    before = _snapshot(site.root)
    _refused("unpack_refused", move, NEW, site.archive, scripts=site.scripts, copies=copies)
    assert _snapshot(site.root) == before


@pytest.mark.parametrize("call", ["chmod", "utime"])  # no owner case: tarfile sets the owner only as root
def test_a_mode_or_time_that_cannot_be_set_while_unpacking_refuses_unpack_refused(site, monkeypatch, call):
    executable = site.temp(NEW) / "tools" / "page-check" / "run.sh"  # the member with mode 0755
    real, failed = getattr(os, call), []

    def fake(path, *args, **kwargs):  # fake: tarfile cannot set the mode or the time of the executable (EIO)
        if not isinstance(path, int) and Path(os.fsdecode(path)) == executable:
            failed.append(call)
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real(path, *args, **kwargs)

    script = site.script.read_bytes(), _mode(site.script)
    before = _snapshot(site.root)
    with monkeypatch.context() as patch:
        patch.setattr(os, call, fake)
        _refused("unpack_refused", move, NEW, site.archive, **site.folders)
    assert failed == [call]  # the refusal comes from the executable's mode or time
    assert _snapshot(site.root) == before
    assert not os.path.lexists(site.temp(NEW))
    assert (site.script.read_bytes(), _mode(site.script)) == script


# --- point 10 g: lock files, packages and the rename (points 22 b and f) ---


@pytest.mark.parametrize(
    "case",
    [
        "changed",
        "missing in the archive",
        "missing in the old copy",
        "old copy missing",
        "differs after a NUL byte",
        "empty in the archive",
        "folder in the archive",
        "archive without members",
    ],
)
def test_changed_lock_file_refuses_and_leaves_everything_as_before(site, case):
    old_lock = site.copies / OLD / LOCK_PATH
    if case == "changed":
        _tar(site.archive, _source(LOCK.replace(b"1.3.0", b"1.3.1")))
    elif case == "missing in the archive":
        _tar(site.archive, _source(None))
    elif case == "missing in the old copy":
        old_lock.unlink()
    elif case == "old copy missing":
        shutil.rmtree(site.copies / OLD)
    elif case == "differs after a NUL byte":
        old_lock.write_bytes(b"lock\x00one")
        _tar(site.archive, _source(b"lock\x00two"))
    elif case == "empty in the archive":
        _tar(site.archive, _source(b""))
    elif case == "folder in the archive":
        _tar(site.archive, _source(None) + [_member(str(LOCK_PATH), tarfile.DIRTYPE, mode=0o755)])
    else:
        _tar(site.archive, [])
    before = _snapshot(site.root)
    _refused("lock_changed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


@pytest.mark.parametrize("lock", [pytest.param("ünï ✓\x00\x01".encode(), id="multibyte and NUL"), pytest.param(b"", id="empty")])
def test_lock_files_equal_byte_for_byte_let_the_move_go_on(site, lock):
    (site.copies / OLD / LOCK_PATH).write_bytes(lock)
    _tar(site.archive, _source(lock))
    assert move(NEW, site.archive, **site.folders) == "moved"
    assert (site.copies / NEW / LOCK_PATH).read_bytes() == lock


def test_lock_file_is_compared_before_the_packages_are_copied(site):
    shutil.rmtree(site.copies / OLD / MODULES)
    _tar(site.archive, _source(b"another lock\n"))
    _refused("lock_changed", move, NEW, site.archive, **site.folders)


@pytest.mark.parametrize("form", ["missing", "file", "symlink to a folder"])
def test_old_copy_with_no_packages_refuses_no_packages(site, record, form):
    modules = site.copies / OLD / MODULES
    shutil.rmtree(modules)
    if form == "file":
        modules.write_bytes(b"not a folder\n")
    elif form == "symlink to a folder":
        os.symlink(site.copies / OTHER / MODULES, modules)
    before = _snapshot(site.root)
    with record:
        _refused("no_packages", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before
    assert [path for path in record.reads() if Path(path).is_relative_to(site.copies / OTHER)] == []


def test_empty_packages_folder_is_copied(site):
    shutil.rmtree(site.copies / OLD / MODULES)
    (site.copies / OLD / MODULES).mkdir()
    assert move(NEW, site.archive, **site.folders) == "moved"
    assert os.listdir(site.copies / NEW / MODULES) == []


def test_failed_rename_of_the_temporary_folder_refuses_copy_failed(site, monkeypatch):
    before = _snapshot(site.root)
    with monkeypatch.context() as patch:
        _fail_renames_into(patch, site.copies / NEW)
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


def test_refusal_removes_copied_package_folders_without_write_permission(site, monkeypatch):
    """Points 13 and 19 b: the packages keep their modes in the copy, and a refusal still removes it whole."""
    modules = site.copies / OLD / MODULES
    for folder, mode in ((modules / "left-pad", 0o555), (modules / ".bin", 0o500), (modules, 0o555)):
        os.chmod(folder, mode)
    before = _snapshot(site.root)  # the old copy with the modes of its folders, the script and the copies folder
    with monkeypatch.context() as patch:
        _remove_as_an_account_that_is_not_root(patch)
        _fail_renames_into(patch, site.copies / NEW)  # only the last rename of step g fails
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert not os.path.lexists(site.temp(NEW))
    assert _snapshot(site.root) == before
    assert [_mode(folder) for folder in (modules / "left-pad", modules / ".bin", modules)] == [0o555, 0o500, 0o555]


def test_a_removal_that_fails_after_a_refusal_keeps_its_reason_and_the_next_move_removes_the_rest(site, monkeypatch):
    """Point 17: a second failure follows the first; the caller sees the first reason, and the script stays."""
    temp = site.temp(NEW)
    real_rmdir = os.rmdir

    def rmdir(path, *, dir_fd=None):  # fake: the temporary folder itself is not removed (EIO)
        if Path(os.fsdecode(path)) == temp:
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return real_rmdir(path, dir_fd=dir_fd)

    before = _snapshot(site.scripts)
    with monkeypatch.context() as patch:
        _fail_renames_into(patch, site.copies / NEW)
        patch.setattr(os, "rmdir", rmdir)
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.scripts) == before
    assert move(NEW, site.archive, **site.folders) == "moved"
    assert not os.path.lexists(temp)
    _assert_whole_new_copy(site)


# --- reads that raise ---


def _read_path(site: Site, name: str) -> Path:
    return {
        "hourly script": site.script,
        "archive": site.archive,
        "lock of the old copy": site.copies / OLD / LOCK_PATH,
        "lock of the temporary folder": site.temp(NEW) / LOCK_PATH,
        "file below node_modules": site.copies / OLD / MODULES / "left-pad" / "index.js",
    }[name]


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("hourly script", "no_script"),
        ("archive", "unpack_refused"),
        ("lock of the old copy", "copy_failed"),
        ("lock of the temporary folder", "copy_failed"),
        ("file below node_modules", "copy_failed"),
    ],
)
def test_a_read_that_raises_refuses_and_leaves_everything_as_before(site, record, name, reason):
    record.fail[str(_read_path(site, name))] = errno.EIO
    before = _snapshot(site.root)
    with record:
        _refused(reason, move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("hourly script", "no_script"),
        ("lock of the old copy", "copy_failed"),
        ("lock of the temporary folder", "copy_failed"),
    ],
)
def test_a_read_that_raises_after_a_successful_open_refuses(site, monkeypatch, name, reason):
    before = _snapshot(site.root)
    with monkeypatch.context() as patch:
        _break_reads_of(patch, _read_path(site, name))
        _refused(reason, move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


@pytest.mark.parametrize(
    "inner",
    [
        pytest.param(Path(OLD, "tools", "page-check"), id="folder of the old lock file"),
        pytest.param(Path(f".{NEW}.tmp") / LOCK_PATH, id="lock of the temporary folder"),
        pytest.param(Path(OLD) / MODULES, id="packages of the old copy"),
    ],
)
def test_a_check_by_lstat_that_raises_refuses_copy_failed(site, monkeypatch, inner):
    """Step g: an error other than a missing path refuses copy_failed where the kind of a path is checked, too."""
    target = site.copies / inner
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):  # fake: the module's check of target fails (EIO); tarfile's own lstat works
        if Path(os.fsdecode(path)) == target and sys._getframe(1).f_globals is vars(page_check):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return real_lstat(path, *args, **kwargs)

    before = _snapshot(site.root)
    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


def test_a_read_of_the_way_back_copy_that_raises_refuses_no_way_back(site, record, monkeypatch):
    assert move(NEW, site.archive, **site.folders) == "moved"
    before = _snapshot(site.root)
    record.fail[str(site.way_back(NEW))] = errno.EIO
    with record:
        _refused("no_way_back", move_back, NEW, scripts=site.scripts)
    with monkeypatch.context() as patch:
        _break_reads_of(patch, site.way_back(NEW))
        _refused("no_way_back", move_back, NEW, scripts=site.scripts)
    assert _snapshot(site.root) == before


# --- writes that fail after a successful open; point 10 h before i (card acceptance 2) ---


def test_failed_write_of_the_way_back_copy_leaves_the_script(site, monkeypatch):
    scripts_before = _snapshot(site.scripts)
    with monkeypatch.context() as patch:
        _fail_new_files_in(patch, site.scripts)
        with pytest.raises(OSError) as caught:
            move(NEW, site.archive, **site.folders)
    assert caught.value.errno == errno.ENOSPC
    assert _snapshot(site.scripts) == scripts_before
    assert move(NEW, site.archive, **site.folders) == "moved"  # the copy of step g is used as it is


def test_failed_write_of_the_script_keeps_the_old_check_and_its_way_back(site, monkeypatch):
    original = site.script.read_bytes()
    scripts_before = _snapshot(site.scripts)
    with monkeypatch.context() as patch:
        _fail_new_files_in(patch, site.scripts, after=1)
        with pytest.raises(OSError) as caught:
            move(NEW, site.archive, **site.folders)
    assert caught.value.errno == errno.ENOSPC
    way_back = site.way_back(NEW).name
    scripts_after = _snapshot(site.scripts)
    assert scripts_after[way_back] == ("file", 0o700, original)
    assert {k: v for k, v in scripts_after.items() if k != way_back} == scripts_before
    assert move(NEW, site.archive, **site.folders) == "moved"
    move_back(NEW, scripts=site.scripts)
    assert site.script.read_bytes() == original


def test_failed_write_of_move_back_keeps_the_script_whole(site, monkeypatch):
    assert move(NEW, site.archive, **site.folders) == "moved"
    scripts_before = _snapshot(site.scripts)
    with monkeypatch.context() as patch:
        _fail_new_files_in(patch, site.scripts)
        with pytest.raises(OSError) as caught:
            move_back(NEW, scripts=site.scripts)
    assert caught.value.errno == errno.ENOSPC
    assert _snapshot(site.scripts) == scripts_before


def test_failed_write_while_unpacking_refuses_unpack_refused(site, monkeypatch):
    real_open = tarfile.bltn_open

    def fake_open(name, mode="r", *args, **kwargs):
        handle = real_open(name, mode, *args, **kwargs)
        return _FullDisk(handle) if "w" in mode else handle

    before = _snapshot(site.root)
    with monkeypatch.context() as patch:
        patch.setattr(tarfile, "bltn_open", fake_open)
        _refused("unpack_refused", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


def test_failed_write_while_copying_the_packages_refuses_copy_failed(site, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    before = _snapshot(site.root)
    with monkeypatch.context() as patch:
        patch.setattr(os, "sendfile", full)
        patch.setattr(shutil, "copyfileobj", full)
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before


# --- point 11: move_back (point 22 j) ---


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(None, id="record of the hand script"),
        pytest.param(b"#!/bin/sh\n" + "# Prüfung ✓".encode() + b"\x00\xff\n", id="multibyte and NUL"),
        pytest.param(b"", id="empty"),
    ],
)
@pytest.mark.parametrize("script", ["present", "missing"])
def test_move_back_writes_the_script_with_the_bytes_and_mode_of_the_way_back_copy(site, content, script):
    commit = HAND[3] * 5
    way_back = site.way_back(commit)
    if content is not None:
        _put(way_back, content, 0o750)
    expected = (way_back.read_bytes(), _mode(way_back))
    if script == "missing":
        site.script.unlink()

    move_back(commit, scripts=site.scripts)

    assert (site.script.read_bytes(), _mode(site.script)) == expected
    assert (way_back.read_bytes(), _mode(way_back)) == expected


@pytest.mark.parametrize("form", ["missing", "folder", "symlink to a regular file", "fifo", "scripts path with NUL"])
def test_move_back_with_no_regular_way_back_copy_refuses_no_way_back(site, record, form):
    way_back = site.way_back(NEW)
    scripts = site.scripts
    if form == "folder":
        way_back.mkdir()
    elif form == "symlink to a regular file":
        os.symlink(site.secrets / ACCESS[0], way_back)
    elif form == "fifo":
        os.mkfifo(way_back)
    elif form == "scripts path with NUL":
        scripts = Path(f"{site.scripts}\x00")
    before = _snapshot(site.root)
    with record:
        _refused("no_way_back", move_back, NEW, scripts=scripts)
    assert _snapshot(site.root) == before
    assert record.opens() == []


# --- point 12: each write replaces its target from a new temporary file ---


def test_each_write_replaces_its_target_from_a_new_temporary_file_in_the_same_folder(site, record):
    original = site.script.read_bytes()
    with open(site.script, "rb") as early_reader:
        with record:
            assert move(NEW, site.archive, **site.folders) == "moved"
            move_back(NEW, scripts=site.scripts)
        assert early_reader.read() == original
    created = {path for path, flags in record.opens() if flags & os.O_CREAT and flags & os.O_EXCL}
    renames = [(os.fsdecode(args[0]), os.fsdecode(args[1])) for event, args in record.events if event == "os.rename"]
    into_scripts = [(src, dst) for src, dst in renames if Path(dst).parent == site.scripts]
    assert [dst for _, dst in into_scripts] == [str(site.way_back(NEW)), str(site.script), str(site.script)]
    for src, dst in into_scripts:
        assert Path(src).parent == site.scripts and src != dst and src in created
    targets = {str(site.script), str(site.way_back(NEW))}
    assert [path for path, flags in record.opens() if path in targets and flags & os.O_ACCMODE != os.O_RDONLY] == []
    expected = {HOURLY, "other-hourly.sh", site.way_back(NEW).name} | {site.way_back(prefix).name for prefix in HAND}
    assert set(os.listdir(site.scripts)) == expected


# --- point 17: a move that stopped in the middle ---


def test_a_move_that_stopped_after_its_way_back_copy_does_no_harm(site):
    original = site.script.read_bytes()
    _put(site.way_back(NEW), b"#!/bin/sh\n# the way-back copy of an earlier try\n", 0o600)
    (site.temp(NEW) / "tools").mkdir(parents=True)
    assert move(NEW, site.archive, **site.folders) == "moved"
    assert (site.way_back(NEW).read_bytes(), _mode(site.way_back(NEW))) == (original, 0o700)
    move_back(NEW, scripts=site.scripts)
    assert (site.script.read_bytes(), _mode(site.script)) == (original, 0o700)


# --- points 14 and 19 c: the files read (point 22 k) ---


def test_functions_read_only_the_files_of_point_14(site, record):
    with record:
        assert move(NEW, site.archive, **site.folders) == "moved"
        move_back(NEW, scripts=site.scripts)
    named = {
        str(site.archive),
        str(site.script),
        str(site.way_back(NEW)),
        str(site.copies / OLD / LOCK_PATH),
        str(site.temp(NEW) / LOCK_PATH),
    }
    packages = site.copies / OLD / MODULES
    reads = record.reads()
    assert {str(site.archive), str(site.script), str(site.way_back(NEW))} <= set(reads)
    for path in reads:
        if path not in named:
            assert Path(path).is_relative_to(packages), path
            assert Path(os.path.realpath(path)).is_relative_to(os.path.realpath(packages)), path


def test_record_of_opened_files_shows_no_path_below_the_access_files(site, record):
    changed = _tar(site.root / "archives" / "changed.tar", _source(b"another lock\n"))
    with record:
        assert move(NEW, site.archive, **site.folders) == "moved"
        move_back(NEW, scripts=site.scripts)
        assert move(NEW, site.archive, **site.folders) == "moved"
        assert move(NEW, site.archive, **site.folders) == "already"
        _refused("lock_changed", move, THIRD, changed, **site.folders)
    opened = [path for path, _ in record.opens()]
    listed = [
        os.fsdecode(args[0])
        for event, args in record.events
        if event in ("os.listdir", "os.scandir") and isinstance(args[0], (str, bytes, os.PathLike))
    ]
    assert str(site.script) in opened and str(site.archive) in opened
    secrets = Path(os.path.realpath(site.secrets))
    for path in opened + listed:
        if not os.path.isabs(path):
            assert os.sep not in path, path  # a name opened beside a folder descriptor
            continue
        assert not Path(path).is_relative_to(site.secrets), path
        assert not Path(os.path.realpath(path)).is_relative_to(secrets), path


LINKED = {
    "old copy": Path(OLD),
    "tools folder": Path(OLD, "tools"),
    "folder of the lock file and the packages": Path(OLD, "tools", "page-check"),
    "lock file": Path(OLD) / LOCK_PATH,
    "packages": Path(OLD) / MODULES,
}


@pytest.mark.parametrize(
    ("place", "reason"),
    [
        ("lock file", "lock_changed"),
        ("folder of the lock file and the packages", "lock_changed"),
        ("tools folder", "lock_changed"),
        ("old copy", "lock_changed"),
        ("packages", "no_packages"),
    ],
)
def test_a_link_in_the_old_copy_is_never_followed_to_the_lock_file_or_the_packages(site, record, place, reason):
    """What lies at place moves to a sentinel outside the copy, with the same lock file and packages, and a
    link to the sentinel takes its place.  Point 10 g counts a lock file or packages folder that is not
    reached through real folders below the folder of the copies as missing."""
    inner = site.copies / LINKED[place]
    sentinel = site.root / "sentinel" / inner.name
    sentinel.parent.mkdir()
    inner.rename(sentinel)
    os.symlink(sentinel, inner)
    before = _snapshot(site.root)
    with record:
        _refused(reason, move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before
    real = Path(os.path.realpath(sentinel))
    assert [path for path in record.reached if Path(path).is_relative_to(real)] == []


def test_a_folder_of_the_copies_reached_through_a_link_is_trusted(site, record):
    """The folder of the copies is the trusted root of that walk, used as it is given, as steps e and f use it."""
    volume = site.root / "volume" / site.copies.name
    volume.parent.mkdir()
    site.copies.rename(volume)
    os.symlink(volume, site.copies)
    with record:
        assert move(NEW, site.archive, **site.folders) == "moved"
    assert site.script.read_bytes() == site.text(NEW)
    _assert_whole_new_copy(site)
    real = Path(os.path.realpath(volume))
    assert str(real / OLD / LOCK_PATH) in record.reached and (real / NEW).is_dir()


def _linked_lock(case: str) -> tuple[str, list]:
    """An unlisted file of the archive, and the archive whose lock file is a link to it or lies below a link.

    The filter ``data`` keeps each link inside the temporary folder (point 22 e), so the sentinel lies there."""
    return {
        "lock file": (
            "vendor/package-lock.json",
            _source(None) + [_file("vendor/package-lock.json", LOCK), _symlink(str(LOCK_PATH), "../../vendor/package-lock.json")],
        ),
        "folder of the lock file": (
            "vendor/page-check/package-lock.json",
            [_file("README.md", README), _file("vendor/page-check/package-lock.json", LOCK), _symlink("tools/page-check", "../vendor/page-check")],
        ),
        "tools folder": (
            "vendor/tools/page-check/package-lock.json",
            [_file("README.md", README), _file("vendor/tools/page-check/package-lock.json", LOCK), _symlink("tools", "vendor/tools")],
        ),
    }[case]


@pytest.mark.parametrize("case", ["lock file", "folder of the lock file", "tools folder"])
def test_a_link_in_the_archive_is_never_followed_to_the_lock_file(site, record, case):
    unlisted, members = _linked_lock(case)
    _tar(site.archive, members)
    sentinel = Path(os.path.realpath(site.copies)) / site.temp(NEW).name / unlisted
    before = _snapshot(site.root)
    with record:
        _refused("lock_changed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before
    assert [path for path in record.reached if Path(path).is_relative_to(sentinel)] == []


@pytest.mark.parametrize("form", ["link to a folder of the archive", "folder"])
def test_packages_path_that_the_archive_holds_already_refuses_copy_failed(site, record, form):
    """The packages go into a new folder of their own: nothing is copied into or through what the archive put there."""
    if form == "folder":
        taken = [_file(f"{MODULES}/left-pad/index.js", b"from the archive\n")]
    else:
        taken = [_file("vendor/kept.txt", b"kept\n"), _symlink(str(MODULES), "../../vendor")]
    _tar(site.archive, _source() + taken)
    before = _snapshot(site.root)
    with record:
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert _snapshot(site.root) == before
    events = [event for event, _ in record.events]
    assert "shutil.copytree" in events and "shutil.copyfile" not in events


def test_a_lock_file_that_turns_into_a_link_after_its_check_is_not_followed(site, monkeypatch):
    """The lock file is opened with O_NOFOLLOW, so the open fails (copy_failed) instead of reading the sentinel."""
    lock = site.copies / OLD / LOCK_PATH
    sentinel = site.root / "sentinel" / lock.name
    sentinel.parent.mkdir()
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):  # fake: the lock file turns into a link just after its check
        info = real_lstat(path, *args, **kwargs)
        if Path(os.fsdecode(path)) == lock and not os.path.lexists(sentinel):
            lock.rename(sentinel)
            os.symlink(sentinel, lock)
        return info

    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        _refused("copy_failed", move, NEW, site.archive, **site.folders)
    assert os.readlink(lock) == str(sentinel)
    assert not os.path.lexists(site.temp(NEW)) and not os.path.lexists(site.copies / NEW)
    assert site.script.read_bytes() == site.text(OLD)


# --- points 15 and 25: imports at load, no command ---


def test_a_move_and_its_way_back_load_no_module_and_run_no_command(site, record):
    changed = _tar(site.root / "archives" / "changed.tar", _source(b"another lock\n"))
    with record:
        _refused("lock_changed", move, NEW, changed, **site.folders)  # unpacks, compares and removes its folder
        assert move(NEW, site.archive, **site.folders) == "moved"
        move_back(NEW, scripts=site.scripts)
    events = {event for event, _ in record.events}
    assert "open" in events and "shutil.rmtree" in events
    assert "import" not in events
    assert events & COMMANDS == set()
    assert [event for event in events if event.startswith(("socket.", "urllib.", "http.", "subprocess."))] == []


# --- card 9 imports this module in the release command, so it is live and has no dormant entry ---


def test_module_is_live_and_no_longer_recorded_as_dormant():
    from hermes_cli import release_cmd

    assert release_cmd.release_owner_app_page_check is page_check
    assert not os.path.lexists(ENTRY)
    recorded = json.loads((REPO / "tests" / "fork_freeze" / "dormant_modules.json").read_text(encoding="utf-8"))
    assert "hermes_cli/release_owner_app_page_check.py" not in recorded
