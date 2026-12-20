"""Read-only search for the tests and readers of the paths a proposed card will own.

Owned paths cannot change after a card exists, so the proposer needs to see what pins
or reads them before the card is created. Given a repository root, the owned paths and
optionally the keys the card will change, ``find_hints`` lists the files outside the
owned paths that match one of rules 1 to 7 (rule 7 only for each ``symbols`` name given), by
rules 8 and 9, the owned files that are on a dormant list or have a line ceiling, and, by rule 10, the
check lanes that run each owned or listed test file:

1. a Python file under ``tests/`` that imports a module in the owned paths; one step
   further, a test that imports a module of a test file listed by this rule (it has no
   rule number of its own and is not counted: ``Hint.imports_pinning_test``; it is a
   separate row, placed after the file's own row when it has one, which is never rewritten);
2. any other Python file that imports a name from such a module;
3. a file that names an owned file path;
4. for each key, a file that contains that exact key in single or double quotes;
5. a saved example: ``tests/contracts/owner_payloads/<family>/<record_kind>.json`` for each
   ``owner_payload_example(family, record_kind, ...)`` call in a listed test file (a Python
   file under ``tests/``, a helper row included); the keywords ``family`` and ``record_kind``
   work too. One narrow rule resolves a name, with no scope rule of the language: an argument
   is resolved only when it is a string literal at the call, or a plain name that the whole
   file binds exactly once (see ``_binding_counts``), by a module-level assignment of a string
   literal. A literal must be one safe path component (not empty, ``.`` or ``..``; no ``/``,
   ``\\`` or NUL; not absolute). Both resolved: that one file ("saved example"). Only the
   family resolved: every ``.json`` file of that family folder ("every example of the family").
   Family not resolved: one row for the test file itself, with the line of the call ("saved
   example not resolved"), and no example file. Only a file the main scan would also read is
   listed (it, and where it resolves, are inside the repository, not owned and not in
   ``SKIP_DIRS``; a family folder is checked the same way before it is read), one row per call
   and file, as its own row (rules ``(5,)``, no keys) right after the file's own row when it has one, which is never
   rewritten. The count of rule 5 counts each of these rows.
6. a whole-answer comparison: in each test file that rule 5 reads (each listed test file, a helper
   row included, parsed the same way), each ``ast.Compare`` node, at any depth, that has an ``==`` or ``!=`` beside a dict display,
   a set display, or a call of the plain name ``set`` or ``frozenset``. A closed list: no name is
   resolved, and a comprehension, a list, a tuple, a call of ``dict`` or a call through an attribute
   does not count. One row per node, of the test file itself, with the line of the node, in the form
   of the rule 5 row that holds a line ("whole-answer comparison"), after every other row of the
   file. The count of rule 6 counts these rows.
7. a call of a named function: for each name in ``symbols`` (the repeatable ``--symbol NAME`` option of
   ``scripts/kanban_scope_hints.py``; a plain Python name in NFKC form, else
   ``ValueError`` before any file is read; a repeated name counts once), in each Python file the main
   scan reads (a leading U+FEFF that stops the parse is dropped), each ``ast.Call`` node at any depth
   whose function is the plain name (``ast.Name``) or an attribute (``ast.Attribute``) ending in that
   name, with any expression before the dot. A closed list: no name is resolved, so a call through an
   import alias or a variable is not listed, and a call of another object's method of that name is.
   A name or attribute with no call, a decorator without parentheses, a definition, an import and a
   string or comment do not count. One row per node, of the file itself, with the symbol and the line
   of the node ("calls a named function: NAME"), after every other row of the file, in the order of
   the node (line, then column). A file that only this rule names is not a listed file for rules 5
   and 6. The count of rule 7 counts these rows; with no symbol it is 0.
8. a dormant list: each distinct file the caller owns by name (a folder, and ``.``, gives no row; the
   file need not exist) that is on any list of the checkout, one row per file naming each list that
   matched (``tests/fork_dormant_skips.txt``: stripped lines, blank lines and ``#`` lines ignored, an
   entry matches when its resolved path is the file, the file is under ``tests/`` and its name matches
   ``test_*.py``, as ``scripts/ci/check_dormant_changed.py`` reads it; ``tests/fork_freeze/dormant_modules.json``:
   a JSON object, the file's path is one of its keys, no value is read; the folder
   ``tests/fork_freeze/dormant_modules.d``, as ``tests/test_fork_freeze.py`` reads it: each regular file directly in it
   whose name ends in ``.json`` is read as one JSON object and matched by its keys like the main file, other names
   such as ``README.md`` are ignored). A file on several lists is one row and counts once. A list that is missing,
   and a missing folder, has no entries; a list that is there but cannot be read or parsed
   (also: not a regular file, such as a folder, a pipe or a device, or a link or, on Windows, a reparse point anywhere on its
   path from the checkout root, parent folders included: no link is followed or resolved, even one that stays inside the
   checkout), and a folder that cannot be listed or is a link, or holds a ``.json`` file or link that cannot be read or
   parsed or is not a JSON object, is listed in ``Report.unreadable`` like any unreadable file (the folder under its name
   without a trailing ``/``). The lists are read only when a file is
   owned by name. Nothing is written. The count of rule 8 counts these rows.
9. a line ceiling: each distinct file the caller owns by name (the files of rule 8; a folder, and ``.``, gives no
   row) whose path is a key of ``tests/fork_freeze/line_ratchet.json`` (a JSON object with no ``NaN`` or ``Infinity``
   anywhere; its key ``_reasons`` is not a file; every other value is an integer of 0 or more, ``true`` and ``false``
   excluded). The path is the name the caller wrote, relative to the checkout with ``.`` and ``..`` folded and no link
   resolved: a link on a named key path makes the file unreadable, and a name that is not a key gives no row for the
   file it leads to. The name itself is classified, never where a link
   points: a named link to a folder or to the checkout is a file input here (refused when it is a key, no row otherwise),
   and it does not stop the rows of the other owned files. One row per file with the
   ceiling (the value), the lines of the file (the newline bytes, plus one when the data is not empty and does not
   end with a newline, as ``tests/test_fork_freeze.py`` counts) and the headroom (ceiling minus lines; it can be below
   0), after the rule 8 row of the file when it has one. A missing ratchet gives no row. A ratchet that is there but
   is refused (a link or redirect on its path, not a regular file), cannot be read or is not such an object is listed
   in ``Report.unreadable`` and gives no row; so is an owned key file that is missing, refused or cannot be read. The
   ratchet is read only when a file is owned by name, with the same no-link read as the dormant lists. Nothing is
   written. The count of rule 9 counts these rows.
10. check lanes: each candidate, a distinct existing regular ``test_*.py`` file below ``tests/`` (no link or redirect on its path,
   repository-relative POSIX name) that is an owned file (a folder's files included) or has any other row, gets one row of its
   own, after its older rows, naming the lanes whose file selection includes it, in this order: ``Linux test slices`` (the default
   slice discovery: not on ``tests/fork_dormant_skips.txt`` and no folder named ``integration``, ``e2e`` or ``docker`` on its path),
   ``macOS-only lane`` and ``Windows-only lane`` (``find_marked_files`` of ``scripts/ci/list_os_marked_tests.py``, loaded by path from
   the source tree of this module, never from the checkout, with no interpreter cache file; its results are used as they are, and
   it is called for ``macos_only`` and ``windows_only`` with the ``tests`` folder of the checkout). A candidate with no lane has no
   row. The labels describe file selection only; they do not predict the pytest items that run. A skip list that is refused or cannot
   be read gives no rows and is listed in ``Report.unreadable``; a missing one has no entries. The two OS labels are left out, and the
   Linux label stays, when a test file name below ``tests/`` is a link, a redirect or a special file (the helper would open it), when
   the trusted helper is missing, cannot be loaded or raises. The skip list is read only when there is a candidate. Nothing is
   written. The count of rule 10 counts these rows; whole ownership of the checkout gives 0.

An owned folder owns every file in it, for every rule; ``.`` owns the whole repository
(nothing is listed). The search only reads. It never follows a path outside the repository
(a symlink that resolves outside is skipped; an owned path or root that resolves outside is
refused) and it does not look inside ``SKIP_DIRS``.

There is no size limit. A file with a NUL byte in its first 8 KiB is binary and is not
searched. A text file that cannot be read whole (an OS error, or bytes that are not UTF-8)
is never left out in silence: it is listed in ``Report.unreadable``. So is a folder that
cannot be listed (its files are not searched, and an owned one contributes no files to the
owned inventory): it is listed there with a trailing ``/``.
"""

from __future__ import annotations

import ast
import codecs
import errno
import json
import keyword
import mmap
import os
import re
import stat
import types
import unicodedata
from collections import Counter
from dataclasses import dataclass
from fnmatch import fnmatch, fnmatchcase
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Iterable, Iterator, Sequence

SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "venv", ".worktrees", "__pycache__"})
BINARY_PROBE_BYTES = 8192
READ_CHUNK_BYTES = 1024 * 1024
RULE_NAMES = {
    1: "test imports owned module",
    2: "imports name from owned module",
    3: "names owned path",
    4: "quoted key",
    5: "saved example",
    6: "whole-answer comparison",
    7: "calls a named function",
    8: "dormant list",
    9: "line ceiling",
    10: "check lanes",
}
SKIP_LIST = "tests/fork_dormant_skips.txt"
MODULE_LIST = "tests/fork_freeze/dormant_modules.json"
MODULE_DIR = "tests/fork_freeze/dormant_modules.d"
RATCHET_LIST = "tests/fork_freeze/line_ratchet.json"
EXAMPLES_DIR = "tests/contracts/owner_payloads"
EXAMPLE_CALL = "owner_payload_example"
EVERY_EXAMPLE = "every example of the family"
NOT_RESOLVED = "saved example not resolved"
LANE_LINUX = "Linux test slices"
LANE_MACOS = "macOS-only lane"
LANE_WINDOWS = "Windows-only lane"
LINUX_SKIP_PARTS = frozenset({"integration", "e2e", "docker"})
OS_LANE_MARKERS = (("macos_only", LANE_MACOS), ("windows_only", LANE_WINDOWS))
_OS_HELPER = Path(__file__).resolve().parent.parent / "scripts" / "ci" / "list_os_marked_tests.py"


@dataclass(frozen=True)
class Hint:
    """One file to consider owning: every rule that matched it, and the keys for rule 4
    (``every_example``: a rule 5 row listed because the record kind was not resolved;
    ``unresolved_line``: a rule 5 row for a test file, for the call at that line whose family
    was not resolved; a rule 6 row for a test file, for the comparison at that line; a rule 7 row,
    for the call of ``symbol`` at that line; a rule 8 row, ``lists``: the dormant lists that name the file;
    a rule 9 row, ``ceiling`` and ``line_count``: the ceiling of the file in the line ratchet and its lines;
    a rule 10 row, ``lanes``: the labels of the check lanes that select the file)."""

    path: str
    rules: tuple[int, ...]
    keys: tuple[str, ...] = ()
    imports_pinning_test: bool = False
    every_example: bool = False
    unresolved_line: int = 0
    symbol: str = ""
    lists: tuple[str, ...] = ()
    ceiling: int = 0
    line_count: int = 0
    lanes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Report:
    """The hints (files matching a key first, then by path), the files per rule, and the
    text files that could not be read whole and the folders that could not be listed (a path
    ending in ``/``), sorted by path."""

    hints: tuple[Hint, ...]
    counts: dict[int, int]
    unreadable: tuple[str, ...] = ()


def default_root(start: Path | str | None = None) -> Path:
    """The nearest folder holding ``.git``, going up from *start* (default: the current
    folder); *start* itself when there is none."""
    here = Path(start or Path.cwd()).resolve()
    return next((p for p in (here, *here.parents) if (p / ".git").exists()), here)


def _resolve_root(root: Path | str) -> Path:
    resolved = Path(root).resolve()
    if not resolved.is_dir():
        raise ValueError(f"root {str(root)!r} is not a directory")
    return resolved


def _checkout_name(roots: Sequence[Path], raw: str) -> str | None:
    """The path *raw* as the caller wrote it, relative to the checkout with ``/``: ``.`` and ``..`` folded, no link
    resolved. ``None`` when that name is not below the checkout (or is the checkout itself)."""
    text = str(raw)
    if os.path.isabs(text):
        full = Path(os.path.normpath(text))
        rel = next((full.relative_to(base) for base in roots if full.is_relative_to(base)), None)
    else:
        rel = Path(os.path.normpath(text))
    if rel is None or not rel.parts or rel.parts[0] == "..":
        return None
    return rel.as_posix()


def _written_is_checkout(roots: Sequence[Path], raw: str) -> bool:
    """Whether *raw*, as the caller wrote it with ``.`` and ``..`` folded and no link resolved, is the checkout itself."""
    text = str(raw)
    if os.path.isabs(text):
        full = Path(os.path.normpath(text))
        return any(full == base for base in roots)
    return os.path.normpath(text) == "."


def _ratchet_names(root: Path) -> frozenset[str]:
    """The keys of the line ratchet; none when it is missing or cannot be read."""
    entries, ok = _load_list(root, RATCHET_LIST, _ratchet_ceilings)
    return frozenset(key for key, _ in entries) if ok else frozenset()


def _names_ratchet_file(root: Path, name: str | None) -> bool:
    """Whether the written *name* is the line ratchet or a key of it: rule 9 reads or refuses that path itself."""
    return name is not None and (name == RATCHET_LIST or name in _ratchet_names(root))


def _written_has_link(roots: Sequence[Path], root: Path, raw: str) -> bool:
    """Whether a component of *raw* below the checkout, as written (``..`` not folded), is a link or redirect.
    The walk stops at a component that cannot be examined: the reader of the file decides then."""
    parts = PurePath(str(raw)).parts
    if os.path.isabs(str(raw)):
        base = next((b.parts for b in roots if parts[: len(b.parts)] == b.parts), None)
        if base is None:
            return False
        parts = parts[len(base):]
    path = str(root)
    for part in parts:
        path = os.path.join(path, part)
        if part == "..":
            continue
        try:
            if _is_redirect(os.lstat(path)):
                return True
        except OSError:
            return False
    return False


def _is_folder_as_written(full: Path, raw: str, linked: bool = False) -> bool:
    """Whether rule 9 takes the written path itself for a folder: it ends with ``/`` or is a folder that is not a link.
    A link is never a folder here, whatever it points at, and a path written through a link (*linked*) is not examined:
    ``lstat`` of the whole path would classify the destination. A path that cannot be examined is a file."""
    if str(raw).endswith("/"):
        return True
    if linked:
        return False
    try:
        return stat.S_ISDIR(os.lstat(full).st_mode)
    except (OSError, ValueError):
        return False


def _normalize_owned(root: Path, owned: Iterable[str], roots: Sequence[Path] = ()) -> list[tuple[str | None, bool, str | None, bool, bool, bool]]:
    """Each owned path as (path relative to *root* with ``/`` where links are resolved, is a folder, the name relative
    to the checkout as written with no link resolved or ``None``, whether a component as written is a link, whether the
    written path itself is a folder for rule 9, which never follows a link to classify it, whether the written path is
    the checkout itself with no link below it: the only explicit ownership of the whole checkout). The
    resolved path is ``None`` when the written name is the line ratchet or a key of it and the path cannot be resolved
    or resolves outside the checkout: rule 9 refuses it and rules 1 to 8 have no target. A permission failure while
    telling a file from a folder passes for such a name too: it is a file, and rule 9 reports it."""
    result = []
    for raw in owned:
        full = Path(raw) if Path(raw).is_absolute() else root / raw
        name = _checkout_name((root, *roots), raw)
        linked = name is not None and _written_has_link((root, *roots), root, raw)
        explicit_root = name is None and _written_is_checkout((root, *roots), raw) and not _written_has_link((root, *roots), root, raw)
        try:
            resolved = full.resolve()
        except (OSError, RuntimeError):
            if not _names_ratchet_file(root, name):
                raise
            result.append((None, False, name, linked, False, explicit_root))
            continue
        if not resolved.is_relative_to(root):
            if not _names_ratchet_file(root, name):
                raise ValueError(f"owned path {raw!r} resolves outside the repository")
            result.append((None, False, name, linked, False, explicit_root))
            continue
        try:
            is_dir = str(raw).endswith("/") or resolved.is_dir()
        except PermissionError:
            if not _names_ratchet_file(root, name):
                raise
            is_dir = False
        result.append((resolved.relative_to(root).as_posix(), is_dir, name, linked, _is_folder_as_written(full, raw, linked), explicit_root))
    return result


def _is_redirect(st) -> bool:
    """Whether the ``lstat`` result *st* is a symbolic link or, on Windows, anything with a reparse point (a junction included)."""
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _read_list_file(root: Path, rel: str) -> bytes:
    """The bytes of the list *rel* in the checkout *root*. No link is followed or resolved: each component below *root* is
    checked with ``os.lstat`` and must not be a redirect, and the open refuses a link where the platform can. Raises
    ``FileNotFoundError`` or ``NotADirectoryError`` when a component is not there, and another ``OSError`` for a list
    that is there but is refused (a redirect on the path, not a regular file) or cannot be read."""
    path = root
    for name in PurePosixPath(rel).parts:
        path = path / name
        if _is_redirect(st := os.lstat(path)):
            raise OSError(errno.EMLINK, "a link or redirect on the path of the list", rel)
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "the list is not a regular file", rel)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:  # windows-footgun: ok — binary mode, decoded as utf-8 below
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise OSError(errno.EINVAL, "the list is not a regular file", rel)
        return handle.read()


def _load_list(root: Path, rel: str, parse) -> tuple[frozenset[str], bool]:
    """The entries of the list *rel* in the checkout as ``parse(text)`` gives them, and whether the list could be
    read: a missing list has no entries and counts as read; a list that is there but is refused (a link or redirect
    anywhere on its path, a folder, a pipe or another file that is not a regular one) or cannot be read is not."""
    try:
        data = _read_list_file(root, rel)
    except (FileNotFoundError, NotADirectoryError):
        return frozenset(), True
    except OSError:
        return frozenset(), False
    try:
        return frozenset(parse(data.decode("utf-8"))), True
    except (ValueError, RecursionError):  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return frozenset(), False


def _skip_list_files(root: Path, text: str) -> Iterator[str]:
    """The repository path each entry of the test skip list resolves to, read as ``check_dormant_changed.listed`` does."""
    for line in text.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        try:
            yield (root / entry).resolve().relative_to(root).as_posix()
        except (OSError, RuntimeError, ValueError):  # a NUL, a link loop or a path outside the checkout: no match
            continue


def _module_list_keys(text: str) -> Iterable[str]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("the dormant module list is not a JSON object")
    return data.keys()


def _load_module_folder(root: Path) -> tuple[frozenset[str], bool]:
    """The keys of every ``*.json`` regular file directly in ``MODULE_DIR``, each read with ``_load_list``, and whether the
    folder could be read: a missing folder has no entries and counts as read; a folder that is a link or redirect (or has
    one on its path), is not a folder, cannot be listed, or holds a ``*.json`` link or file that cannot be read or parsed
    (not a JSON object included) is not read. Other names, and ``*.json`` names that are neither a regular file nor a
    link, are ignored. The keys of the files that could be read are kept."""
    path = root
    try:
        for name in PurePosixPath(MODULE_DIR).parts:
            path = path / name
            if _is_redirect(st := os.lstat(path)):
                return frozenset(), False
        if not stat.S_ISDIR(st.st_mode):
            return frozenset(), False
        names = sorted(os.listdir(path))
    except (FileNotFoundError, NotADirectoryError):
        return frozenset(), True
    except OSError:
        return frozenset(), False
    keys, ok = set(), True
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            st = os.lstat(path / name)
        except FileNotFoundError:
            continue
        except OSError:
            ok = False
            continue
        if not _is_redirect(st) and not stat.S_ISREG(st.st_mode):
            continue
        entries, read = _load_list(root, f"{MODULE_DIR}/{name}", _module_list_keys)
        keys |= entries
        ok = ok and read
    return frozenset(keys), ok


def _dormant_hints(root: Path, files: Iterable[str]) -> tuple[list[Hint], list[str]]:
    """The rule 8 rows for the owned *files* (repository paths), and the lists that could not be read."""
    files = list(dict.fromkeys(files))
    if not files:
        return [], []
    skipped, skip_ok = _load_list(root, SKIP_LIST, lambda text: _skip_list_files(root, text))
    modules, modules_ok = _load_list(root, MODULE_LIST, _module_list_keys)
    folder, folder_ok = _load_module_folder(root)
    rows = []
    for rel in files:
        on_skip_list = rel.startswith("tests/") and fnmatchcase(PurePosixPath(rel).name, "test_*.py") and rel in skipped
        lists = tuple(name for name, on in ((SKIP_LIST, on_skip_list), (MODULE_LIST, rel in modules), (MODULE_DIR, rel in folder)) if on)
        if lists:
            rows.append(Hint(rel, (8,), lists=lists))
    return rows, [name for name, ok in ((SKIP_LIST, skip_ok), (MODULE_LIST, modules_ok), (MODULE_DIR, folder_ok)) if not ok]


def _is_plain_test_file(root: Path, rel: str) -> bool:
    """Whether *rel* is an existing regular ``test_*.py`` file below ``tests/`` with no link or redirect on its path."""
    parts = PurePosixPath(rel).parts
    if len(parts) < 2 or parts[0] != "tests" or not fnmatchcase(parts[-1], "test_*.py"):
        return False
    path = root
    try:
        for part in parts:
            path = path / part
            st = os.lstat(path)
            if _is_redirect(st):
                return False
    except (OSError, ValueError):
        return False
    return stat.S_ISREG(st.st_mode)


def _os_scan_is_safe(root: Path) -> bool:
    """Whether the helper can read ``tests/`` of *root*: no ``test_*.py`` name below it is a redirect or a special file
    (the helper opens each), nothing is followed, and every name can be examined."""
    tests = root / "tests"
    try:
        if _is_redirect(os.lstat(tests)):
            return False
        for dirpath, dirnames, filenames in os.walk(tests, followlinks=False):
            for name in (*dirnames, *filenames):
                if fnmatch(name, "test_*.py"):
                    st = os.lstat(os.path.join(dirpath, name))
                    if _is_redirect(st) or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                        return False
    except (OSError, ValueError):
        return False
    return True


def _load_os_helper():
    """``find_marked_files`` from the trusted helper source of this tool, or ``None`` when it is missing or cannot be loaded.
    The source is compiled and run as a module that is not ``__main__``, so its command line entry point stays idle and
    no interpreter cache file is written."""
    try:
        source = _OS_HELPER.read_bytes()
        module = types.ModuleType("_kanban_scope_os_marked")
        module.__file__ = str(_OS_HELPER)
        exec(compile(source, str(_OS_HELPER), "exec", dont_inherit=True), module.__dict__)  # trusted: the tool's own tree
    except (Exception, SystemExit):
        return None
    function = getattr(module, "find_marked_files", None)
    return function if callable(function) else None


def _os_lane_members(root: Path) -> dict[str, frozenset[str]]:
    """For each OS lane label the repository paths the shared selector returns for the ``tests`` folder of *root*; empty when
    the tree cannot be read safely, the helper is missing or cannot be loaded, or it fails."""
    if not _os_scan_is_safe(root):
        return {}
    find = _load_os_helper()
    if find is None:
        return {}
    tests = root / "tests"
    try:
        return {label: frozenset(Path(p).relative_to(root).as_posix() for p in find(marker, tests)) for marker, label in OS_LANE_MARKERS}
    except (OSError, ValueError, RuntimeError):
        return {}


def _lane_hints(root: Path, paths: Iterable[str]) -> tuple[list[Hint], list[str]]:
    """The rule 10 rows for the candidates among *paths*, and the lists that could not be read."""
    candidates = sorted({rel for rel in paths if _is_plain_test_file(root, rel)})
    if not candidates:
        return [], []
    skipped, skip_ok = _load_list(root, SKIP_LIST, lambda text: _skip_list_files(root, text))
    if not skip_ok:
        return [], [SKIP_LIST]
    members = _os_lane_members(root)
    rows = []
    for rel in candidates:
        linux = rel not in skipped and not LINUX_SKIP_PARTS.intersection(rel.split("/")[:-1])
        lanes = tuple(
            label for label, on in (
                (LANE_LINUX, linux),
                (LANE_MACOS, rel in members.get(LANE_MACOS, ())),
                (LANE_WINDOWS, rel in members.get(LANE_WINDOWS, ())),
            ) if on)
        if lanes:
            rows.append(Hint(rel, (10,), lanes=lanes))
    return rows, []


def _line_count(data: bytes) -> int:
    return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


def _reject_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def _ratchet_ceilings(text: str) -> Iterable[tuple[str, int]]:
    data = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise ValueError("the line ratchet is not a JSON object")
    ceilings = [(key, value) for key, value in data.items() if key != "_reasons"]
    if any(type(value) is not int or value < 0 for _, value in ceilings):
        raise ValueError("a ceiling of the line ratchet is not an integer of 0 or more")
    return ceilings


def _ceiling_hints(root: Path, files: Iterable[tuple[str, bool]]) -> tuple[list[Hint], list[str]]:
    """The rule 9 rows for the owned *files* (names relative to the checkout as the caller wrote them, no link resolved,
    each with whether a component as written is a link) that are keys of the line ratchet, and the paths that could
    not be read. A name written through a link is refused, whether it is the ratchet or a key."""
    files = list(files)
    if not files:
        return [], []
    entries, ratchet_ok = _load_list(root, RATCHET_LIST, _ratchet_ceilings)
    if not ratchet_ok:
        return [], [RATCHET_LIST]
    ceilings = dict(entries)
    linked = {name for name, is_linked in files if is_linked}
    rows, unreadable = [], []
    for rel in dict.fromkeys(name for name, _ in files):
        if rel in linked and (rel == RATCHET_LIST or rel in ceilings):
            unreadable.append(rel)
            continue
        if rel not in ceilings:
            continue
        try:
            lines = _line_count(_read_list_file(root, rel))
        except OSError:
            unreadable.append(rel)
            continue
        rows.append(Hint(rel, (9,), ceiling=ceilings[rel], line_count=lines))
    return rows, unreadable


def _module_name(rel: str) -> str | None:
    if not rel.endswith(".py"):
        return None
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or None


def _absolute_module(node: ast.ImportFrom, directory: list[str]) -> str | None:
    """The dotted module a ``from`` import names, relative imports resolved from *directory*."""
    if node.level == 0:
        return node.module
    keep = len(directory) - (node.level - 1)
    if keep < 0:
        return None
    return ".".join([*directory[:keep], *([node.module] if node.module else [])]) or None


def _walk_files(top: Path, root: Path, unlistable: set[str]) -> Iterator[Path]:
    """The files under *top*; each folder that cannot be listed is added to *unlistable* as
    its path relative to *root* with a trailing ``/`` (a folder that does not exist is not)."""

    def failed(error: OSError) -> None:
        if error.filename is not None and not isinstance(error, FileNotFoundError):
            unlistable.add(Path(error.filename).relative_to(root).as_posix() + "/")

    for dirpath, dirnames, filenames in os.walk(top, onerror=failed, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(dirpath, name)


def _examine(path: Path, want_text: bool, path_pattern: re.Pattern | None, key_needles: dict[str, tuple[bytes, bytes]]):
    """Read one file without loading it whole (unless *want_text*, for parsing).

    Returns ``(status, text, names_owned_path, matched_keys)``; *status* is ``"ok"``,
    ``"binary"`` (not searched) or ``"unreadable"`` (an OS error or bytes that are not UTF-8).
    """
    try:
        with path.open("rb") as handle:
            if b"\0" in handle.read(BINARY_PROBE_BYTES):
                return "binary", None, False, ()
            handle.seek(0)
            if want_text:
                text = handle.read().decode("utf-8")
            else:
                text = None
                decoder = codecs.getincrementaldecoder("utf-8")()
                while chunk := handle.read(READ_CHUNK_BYTES):
                    decoder.decode(chunk)
                decoder.decode(b"", final=True)
            if os.fstat(handle.fileno()).st_size == 0:
                return "ok", text, False, ()
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
                names_path = path_pattern is not None and path_pattern.search(view) is not None
                matched = tuple(k for k, pair in key_needles.items() if any(view.find(n) >= 0 for n in pair))
    except (OSError, ValueError):  # UnicodeDecodeError is a ValueError
        return "unreadable", None, False, ()
    return "ok", text, names_path, matched


_NAMING_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar,
                 *(getattr(ast, n) for n in ("TypeVar", "ParamSpec", "TypeVarTuple") if hasattr(ast, n)))


def _call_name(call: ast.Call) -> str | None:
    return call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", None)


def _binding_counts(tree: ast.Module) -> Counter[str]:
    """How many times the whole file binds each name, in every scope, with no scope rule: an
    assignment, annotated assignment, augmented assignment, named expression, parameter, loop,
    ``with`` or comprehension target, ``except`` name, match capture, import, function, class or
    type parameter of that name, a ``global`` or ``nonlocal`` declaration, and a deletion."""
    counts: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                counts[node.id] += 1
        elif isinstance(node, ast.arg):
            counts[node.arg] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            counts.update(a.asname or a.name.split(".")[0] for a in node.names if a.name != "*")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            counts.update(node.names)
        elif isinstance(node, _NAMING_NODES):
            if node.name:
                counts[node.name] += 1
        elif isinstance(node, ast.MatchMapping) and node.rest:
            counts[node.rest] += 1
    return counts


def _module_literals(tree: ast.Module) -> dict[str, str]:
    """The names that the whole file binds once, by a module-level assignment of a string literal.
    A wildcard import makes that unprovable, so then no name is resolved."""
    literals: dict[str, str] = {}
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        return literals
    counts = _binding_counts(tree)
    for node in tree.body:
        targets, value = (node.targets, node.value) if isinstance(node, ast.Assign) else (
            ([node.target], node.value) if isinstance(node, ast.AnnAssign) else ([], None))
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            literals.update({t.id: value.value for t in targets if isinstance(t, ast.Name) and counts[t.id] == 1})
    return literals


def _safe_component(name: str) -> bool:
    """Whether *name* is one path component that stays inside its folder."""
    if name in ("", ".", "..") or any(c in name for c in "/\\\0"):
        return False
    return not (PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive)


def _saved_examples(root: Path, trees: Iterable[tuple[str, ast.Module]], scan_target, scan_folder) -> tuple[list[tuple[str, bool]], list[tuple[str, int]]]:
    """What the ``owner_payload_example`` calls of *trees* (test file path, syntax tree) read: the
    saved example rows, one per call and file, as (path relative to *root*, whether it is listed
    only as "every example of the family"); and, for each call whose family is not resolved, the test file and the line of
    the call. *scan_target(path, follow)* is the scan's own test of a file: the path it really is,
    or ``None`` when the scan would skip it (outside the repository, owned, in a skipped folder).
    *scan_folder(path)* is the same test of a family folder, made before any file is looked up or listed."""
    found: list[tuple[str, bool]] = []
    unresolved: list[tuple[str, int]] = []
    for rel_test, tree in trees:
        literals = _module_literals(tree)

        def resolved(node: ast.expr | None) -> str | None:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            return literals.get(node.id) if isinstance(node, ast.Name) else None

        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _call_name(n) == EXAMPLE_CALL]
        for call in sorted(calls, key=lambda n: (n.lineno, n.col_offset)):
            prefix = call.args[:next((i for i, a in enumerate(call.args) if isinstance(a, ast.Starred)), len(call.args))]

            def slot(name: str, index: int) -> str | None:
                given = prefix[index:index + 1] + [k.value for k in call.keywords if k.arg == name]
                return resolved(given[0]) if len(given) == 1 else None

            family, kind = slot("family", 0), slot("record_kind", 1)
            if family is None:
                unresolved.append((rel_test, call.lineno))
                continue
            if not all(_safe_component(n) for n in (family, kind) if n is not None):
                continue
            folder = root / EXAMPLES_DIR / family
            if not scan_folder(folder):
                continue
            files = [folder / f"{kind}.json"] if kind is not None else sorted(folder.glob("*.json"))
            for file in files:
                if scan_target(file, True) is not None:
                    found.append((file.relative_to(root).as_posix(), kind is None))
    return found, unresolved


_WHOLE_ANSWER_CALLS = frozenset({"set", "frozenset"})


def _is_whole_answer(node: ast.expr) -> bool:
    return isinstance(node, (ast.Dict, ast.Set)) or (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _WHOLE_ANSWER_CALLS
    )


def _whole_answer_lines(tree: ast.Module) -> list[int]:
    """The line of each ``ast.Compare`` node of *tree*, at any depth, with an ``==`` or ``!=`` beside
    a dict display, a set display or a call of the plain name ``set`` or ``frozenset``; one line per
    node, in the order of the node."""
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    lines = []
    for node in sorted(nodes, key=lambda n: (n.lineno, n.col_offset)):
        operands = [node.left, *node.comparators]
        if any(
            isinstance(op, (ast.Eq, ast.NotEq)) and (_is_whole_answer(left) or _is_whole_answer(right))
            for op, left, right in zip(node.ops, operands, operands[1:])
        ):
            lines.append(node.lineno)
    return lines


def _check_symbols(symbols: Iterable[str]) -> tuple[str, ...]:
    """The distinct *symbols* in the order of their first place; ``ValueError`` for one that is not a
    plain name (``str.isidentifier``, not a keyword) equal to its own NFKC form, the form in which
    the parser stores each name."""
    symbols = tuple(symbols)
    for symbol in symbols:
        if not symbol.isidentifier() or keyword.iskeyword(symbol) or unicodedata.normalize("NFKC", symbol) != symbol:
            raise ValueError(f"symbol {symbol!r} is not a plain Python name in NFKC form")
    return tuple(dict.fromkeys(symbols))


def _called_lines(tree: ast.Module, symbols: frozenset[str]) -> list[tuple[int, str]]:
    """The line and symbol of each ``ast.Call`` node of *tree*, at any depth, whose function is the plain
    name or an attribute ending in one of *symbols*; one entry per node, in the order of the node."""
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name in symbols:
                nodes.append((node.lineno, node.col_offset, name))
    nodes.sort(key=lambda n: n[:2])
    return [(line, name) for line, _, name in nodes]


def find_hints(root: Path | str, owned: Sequence[str], keys: Sequence[str] = (), symbols: Sequence[str] = ()) -> Report:
    """Search *root* for the files that pin or read the *owned* paths (see the module doc).

    Raises ``ValueError`` when *root* is not a folder, an owned path resolves outside it, or a
    symbol is not a plain name in NFKC form (before any file is read).
    """
    given_root = Path(os.path.abspath(root))
    root = _resolve_root(root)
    owned_paths = _normalize_owned(root, owned, (given_root,))
    owned_dirs = [rel for rel, is_dir, *_ in owned_paths if is_dir]
    ceiling_inputs = [(name, linked) for _, _, name, linked, folder, _ in owned_paths if not folder and name is not None]
    keys = tuple(dict.fromkeys(keys))
    symbols = _check_symbols(symbols)
    wanted = frozenset(symbols)
    if "." in owned_dirs:
        explicit_root = any(is_dir and rel == "." and explicit for rel, is_dir, _, _, _, explicit in owned_paths)
        ceiling_rows, unreadable_ceilings = ([], []) if explicit_root else _ceiling_hints(root, ceiling_inputs)
        counts = {rule: 0 for rule in RULE_NAMES}
        counts[9] = len(ceiling_rows)
        return Report(tuple(ceiling_rows), counts, tuple(sorted(unreadable_ceilings)))
    owned_files = {rel for rel, is_dir, *_ in owned_paths if not is_dir and rel is not None}
    dormant_rows, unreadable_lists = _dormant_hints(root, owned_files)
    ceiling_rows, unreadable_ceilings = _ceiling_hints(root, ceiling_inputs)
    unlistable: set[str] = set()
    for rel in owned_dirs:
        owned_files.update(p.relative_to(root).as_posix() for p in _walk_files(root / rel, root, unlistable))
    modules = {_module_name(rel) for rel in owned_files} - {None}
    module_prefixes = [rel.replace("/", ".") for rel in owned_dirs]
    path_pattern = (
        re.compile(rb"(?<![\w./-])(?:%s)(?![\w-])" % b"|".join(re.escape(p.encode()) for p in sorted(owned_files)))
        if owned_files else None
    )
    key_needles = {k: (f'"{k}"'.encode(), f"'{k}'".encode()) for k in keys}

    def is_owned_path(rel: str) -> bool:
        return rel in owned_files or any(rel.startswith(d + "/") for d in owned_dirs)

    def is_owned_module(name: str) -> bool:
        return name in modules or any(name == p or name.startswith(p + ".") for p in module_prefixes)

    def scan_target(path: Path, follow: bool = False) -> Path | None:
        """The file *path* really is, or ``None`` when the scan skips it: a symlink (or, with
        *follow*, any path) that does not resolve inside the repository or lands in a skipped
        folder, or a file that is owned (by its path or where it resolves) or not a file."""
        rel = path.relative_to(root).as_posix()
        real = path
        if SKIP_DIRS.intersection(rel.split("/")[:-1]):
            return None
        if follow or path.is_symlink():
            try:
                real = path.resolve(strict=True)
                real_rel = real.relative_to(root).as_posix()
            except (OSError, RuntimeError, ValueError):
                return None
            if SKIP_DIRS.intersection(real_rel.split("/")) or is_owned_path(real_rel):
                return None
        if is_owned_path(rel) or not real.is_file():
            return None
        return real

    def scan_folder(path: Path) -> bool:
        """Whether the scan may look into the folder *path*: it, by its path and where it resolves,
        is inside the repository, under no skipped folder name and not an owned folder or inside one."""
        try:
            rels = (path.relative_to(root).as_posix(), path.resolve(strict=True).relative_to(root).as_posix())
        except (OSError, RuntimeError, ValueError):
            return False
        return not any(
            SKIP_DIRS.intersection(rel.split("/")) or any(rel == d or rel.startswith(d + "/") for d in owned_dirs)
            for rel in rels
        )

    hints: list[Hint] = []
    test_imports: dict[str, set[str]] = {}
    example_trees: dict[str, ast.Module] = {}
    whole_lines: dict[str, list[int]] = {}
    call_hints: list[Hint] = []
    unreadable: list[str] = []
    for path in _walk_files(root, root, unlistable):
        rel = path.relative_to(root).as_posix()
        try:
            real = scan_target(path)
        except PermissionError:  # the folder can be listed but not traversed: the file cannot be examined
            if not is_owned_path(rel):
                unreadable.append(rel)
            continue
        if real is None:
            continue
        is_python = rel.endswith(".py")
        status, text, names_path, matched_keys = _examine(real, is_python, path_pattern, key_needles)
        if status == "unreadable":
            unreadable.append(rel)
        if status != "ok":
            continue

        rules: set[int] = set()
        if is_python:
            try:
                tree = ast.parse(text)
            except (SyntaxError, ValueError, RecursionError):
                tree = None
            is_test = rel.split("/")[0] == "tests"
            directory = rel.split("/")[:-1]
            imports_seen: set[str] = set()
            for node in ast.walk(tree) if tree is not None else ():
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = _absolute_module(node, directory)
                    if base is None:
                        continue
                    imported = [base, *(f"{base}.{a.name}" for a in node.names if a.name != "*")]
                    if not is_test and is_owned_module(base):
                        rules.add(2)
                else:
                    if is_test and isinstance(node, ast.Call) and _call_name(node) == EXAMPLE_CALL:
                        example_trees[rel] = tree
                    continue
                imports_seen.update(imported)
                if is_test and any(is_owned_module(name) for name in imported):
                    rules.add(1)
            if is_test and 1 not in rules:
                test_imports[rel] = imports_seen
            read_tree = tree
            if tree is None and (is_test or wanted) and text.startswith("\ufeff"):
                try:
                    bomless = ast.parse(text[1:])
                except (SyntaxError, ValueError, RecursionError):
                    bomless = None
                if is_test and bomless is not None and any(
                    isinstance(node, ast.Call) and _call_name(node) == EXAMPLE_CALL for node in ast.walk(bomless)
                ):
                    example_trees[rel] = bomless
                read_tree = bomless
            if is_test and read_tree is not None and (lines := _whole_answer_lines(read_tree)):
                whole_lines[rel] = lines
            if wanted and read_tree is not None:
                call_hints.extend(Hint(rel, (7,), (), False, False, line, name) for line, name in _called_lines(read_tree, wanted))
        if names_path:
            rules.add(3)
        if matched_keys:
            rules.add(4)
        if rules:
            hints.append(Hint(rel, tuple(sorted(rules)), matched_keys))

    pinning = {_module_name(h.path) for h in hints if 1 in h.rules}
    helpers = {rel for rel, names in test_imports.items() if pinning & names}
    hints.extend(Hint(rel, (), (), True) for rel in sorted(helpers))
    listed = {h.path for h in hints}
    saved, unresolved = _saved_examples(root, [(rel, tree) for rel, tree in example_trees.items() if rel in listed], scan_target, scan_folder)
    hints.extend(Hint(rel, (5,), (), False, every) for rel, every in saved)
    hints.extend(Hint(rel, (5,), (), False, False, line) for rel, line in unresolved)
    hints.extend(Hint(rel, (6,), (), False, False, line) for rel, lines in whole_lines.items() if rel in listed for line in lines)
    hints.extend(call_hints)
    hints.extend(dormant_rows)
    hints.extend(ceiling_rows)
    lane_rows, unreadable_lane_lists = _lane_hints(root, {*owned_files, *(h.path for h in hints)})
    hints.extend(lane_rows)
    unreadable_lists = [*unreadable_lists, *unreadable_lane_lists]
    keyed = {h.path for h in hints if 4 in h.rules}
    hints.sort(key=lambda h: (
        h.path not in keyed, h.path, h.rules == (10,), h.rules == (7,), h.imports_pinning_test or h.rules == (6,), h.rules in ((5,), (6,))))
    counts = {rule: sum(rule in h.rules for h in hints) for rule in RULE_NAMES}
    return Report(tuple(hints), counts, tuple(sorted({*unreadable, *unlistable, *unreadable_lists, *unreadable_ceilings})))


def format_report(report: Report) -> list[str]:
    """One ``path<TAB>rules`` line per hint, one ``unreadable<TAB>path`` line per file that
    could not be read or folder (``path/``) that could not be listed, then one
    ``# rule N (...): count`` line per rule (1 to 10) and, only when some path was unreadable, a
    ``# unreadable: N`` line."""
    lines = []
    for hint in report.hints:
        labels = ["rule 1 (test imports a pinning test)"] if hint.imports_pinning_test else []
        for rule in hint.rules:
            detail = ": " + ", ".join(f'"{k}"' for k in hint.keys) if rule == 4 else (
                ": " + EVERY_EXAMPLE if rule == 5 and hint.every_example else "")
            if rule == 7:
                labels.append(f"rule 7 ({RULE_NAMES[7]}: {hint.symbol}): line {hint.unresolved_line}")
            elif rule == 8:
                labels.append(f"rule 8 ({RULE_NAMES[8]}: {', '.join(hint.lists)})")
            elif rule == 9:
                labels.append(
                    f"rule 9 ({RULE_NAMES[9]}: ceiling {hint.ceiling}, lines {hint.line_count}, headroom {hint.ceiling - hint.line_count})")
            elif rule == 10:
                labels.append(f"rule 10 ({RULE_NAMES[10]}: {', '.join(hint.lanes)})")
            elif rule in (5, 6) and hint.unresolved_line:
                labels.append(f"rule {rule} ({NOT_RESOLVED if rule == 5 else RULE_NAMES[6]}): line {hint.unresolved_line}")
            else:
                labels.append(f"rule {rule} ({RULE_NAMES[rule]}{detail})")
        lines.append(f"{hint.path}\t{'; '.join(labels)}")
    lines.extend(f"unreadable\t{path}" for path in report.unreadable)
    lines.extend(f"# rule {rule} ({name}): {report.counts[rule]}" for rule, name in RULE_NAMES.items())
    if report.unreadable:
        lines.append(f"# unreadable: {len(report.unreadable)}")
    return lines


_EDIT_PHRASES = (
    ("1 saved example", "{n} saved examples"),
    ("1 test that compares the whole answer", "{n} tests that compare the whole answer"),
    ("1 skip-listed test", "{n} skip-listed tests"),
)
_OTHER_PHRASE = ("1 other test", "{n} other tests")


def _phrase(forms: tuple[str, str], n: int) -> str:
    return forms[0] if n == 1 else forms[1].format(n=n)


def _join_phrases(phrases: list[str]) -> str:
    return phrases[0] if len(phrases) == 1 else " and ".join(phrases) if len(phrases) == 2 else ", ".join(phrases[:-1]) + ", and " + phrases[-1]


def plan_scope(report: Report) -> dict[str, object]:
    """Sort the rows of *report* into the paths to own, the tests that must pass with no edit and the
    paths that stop the card, plus the owner sentence. Pure: *report* is only read."""
    saved, whole, skipped, must, stop = set(), set(), set(), set(), set()
    for hint in report.hints:
        if 1 in hint.rules or hint.imports_pinning_test or (7 in hint.rules and hint.path.startswith("tests/") and hint.path.endswith(".py")):
            must.add(hint.path)
        if 5 in hint.rules and not hint.unresolved_line:
            saved.add(hint.path)
        if 6 in hint.rules:
            whole.add(hint.path)
        if 8 in hint.rules and SKIP_LIST in hint.lists:
            skipped.add(hint.path)
        if (8 in hint.rules and (MODULE_LIST in hint.lists or MODULE_DIR in hint.lists)) or (9 in hint.rules and hint.ceiling - hint.line_count == 0):
            stop.add(hint.path)
    own = saved | whole | skipped
    must -= own
    counts = (len(saved), len(whole - saved), len(skipped - saved - whole))
    edits = [_phrase(forms, n) for forms, n in zip(_EDIT_PHRASES, counts) if n]
    other = _phrase(_OTHER_PHRASE, len(must)) if must else ""
    if edits and other:
        sentence = f"This change updates {_join_phrases(edits)}, and {other} must pass unchanged."
    elif edits:
        sentence = f"This change updates {_join_phrases(edits)}."
    elif other:
        sentence = f"{other} must pass unchanged."
    else:
        sentence = "The scope report adds no edits or test checks."
    return {
        "own": sorted(own),
        "must_pass_with_no_edit": sorted(must),
        "stop_before_the_card": sorted(stop),
        "owner_sentence": sentence,
    }
