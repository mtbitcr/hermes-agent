"""The scope hints search lists the tests and readers of the paths a proposed card will own.

Every test builds a temporary repository tree under ``tmp_path``; nothing reads the
real repository or the network.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_scope_hints as hints

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "kanban_scope_hints.py"

OWNED = "hermes_cli/widget.py"
KEY = "gadget_mode"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    """A small repository: one owned module, its pins and readers, and traps."""
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    _write(root / ".git" / "config", f"[x]\n\tpath = {OWNED}\n\tkey = '{KEY}'\n")
    _write(root / "node_modules" / "dep.py", "from hermes_cli.widget import build\n")
    _write(root / "hermes_cli" / "__init__.py", "")
    _write(root / OWNED, f"def build():\n    return '{KEY}'\n")
    _write(root / "hermes_cli" / "reader.py", "from hermes_cli.widget import build\n")
    _write(root / "hermes_cli" / "unrelated.py", "import os\n")
    _write(root / "tests" / "__init__.py", "")
    _write(root / "tests" / "test_pin_key.py",
           f"import hermes_cli.widget\n\ndef test_it():\n    assert x == \"{KEY}\"\n")
    _write(root / "tests" / "test_pin_plain.py", "from hermes_cli import widget\n")
    _write(root / "tests" / "test_unrelated.py", 'import os\nOTHER = "gadget_mode_extra"\n')
    _write(root / "tests" / "test_unquoted.py", f"# {KEY} is only named in a comment\n")
    _write(root / "scripts" / "tool.py", f"from hermes_cli.widget import build\nP = '{OWNED}'\n")
    _write(root / "docs" / "notes.md", f"See `{OWNED}`; the key is '{KEY}'.\n")
    _write(root / "config" / "settings.json", f'{{"{KEY}": true}}\n')
    # Files outside the repository, reached through symlinks inside it.
    _write(outside / "test_outside.py", f"from hermes_cli.widget import build\nK = '{KEY}'\n")
    _write(outside / "linked_dir" / "deep.py", f"import hermes_cli.widget\nK = '{KEY}'\n")
    (root / "tests" / "test_link.py").symlink_to(outside / "test_outside.py")
    (root / "tests" / "link_dir").symlink_to(outside / "linked_dir", target_is_directory=True)
    return root


def _paths(report) -> list[str]:
    return [h.path for h in report.hints if h.rules != (10,)]


def _rules(report) -> dict[str, tuple[int, ...]]:
    return {h.path: h.rules for h in report.hints if h.rules != (10,)}


def _output_paths(stdout: str) -> list[str]:
    return [line.split("\t")[0] for line in stdout.splitlines() if line and not line.startswith("#") and "\trule 10 (check lanes" not in line]


def _load_script():
    spec = importlib.util.spec_from_file_location("kanban_scope_hints_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = saved
    return module


def _snapshot(root: Path) -> list[tuple[str, str, int]]:
    """Sorted path, sha256 and mtime_ns of every entry, the root and symlinks included."""
    entries = [(".", "dir", root.lstat().st_mtime_ns)]
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath, name)
            if path.is_symlink():
                digest = "link:" + os.readlink(path)
            elif path.is_dir():
                digest = "dir"
            else:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            entries.append((path.relative_to(root).as_posix(), digest, path.lstat().st_mtime_ns))
    return sorted(entries)


def test_test_file_importing_owned_module_is_listed_and_unrelated_one_is_not(repo):
    report = hints.find_hints(repo, [OWNED])
    listed = _paths(report)
    assert "tests/test_pin_key.py" in listed          # import hermes_cli.widget
    assert "tests/test_pin_plain.py" in listed        # from hermes_cli import widget
    assert "tests/test_unrelated.py" not in listed
    assert "tests/test_unquoted.py" not in listed
    assert _rules(report)["tests/test_pin_plain.py"] == (1,)
    # Nothing is read through a symlink that leaves the repository, nor under skipped folders.
    assert "tests/test_link.py" not in listed
    assert not any(p.startswith(("tests/link_dir", "node_modules", ".git")) for p in listed)

    # The same through the script, in a subprocess, with the root found from the current folder.
    env = {"PATH": os.environ.get("PATH", "")}
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--owned", OWNED],
        cwd=repo / "hermes_cli", env=env, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    printed = _output_paths(run.stdout)
    assert "tests/test_pin_key.py" in printed and "tests/test_pin_plain.py" in printed
    assert "tests/test_unrelated.py" not in printed


HELPER_LABEL = "rule 1 (test imports a pinning test)"


@pytest.fixture
def helper_repo(tmp_path):
    """tests/a.py pins the owned module; b imports a; c imports b; d imports both."""
    root = tmp_path / "helper_repo"
    _write(root / ".git" / "config", "")
    _write(root / OWNED, "def build():\n    return 1\n")
    _write(root / "tests" / "__init__.py", "")
    _write(root / "tests" / "a.py", "import hermes_cli.widget\n\ndef helper():\n    return 1\n")
    _write(root / "tests" / "b.py", "from tests.a import helper\n\ndef test_b():\n    helper()\n")
    _write(root / "tests" / "c.py", "from tests import b\n")
    _write(root / "tests" / "d.py", "import hermes_cli.widget\nfrom tests.a import helper\n")
    return root


def _lines(report) -> dict[str, str]:
    return {line.split("\t")[0]: line.split("\t")[1] for line in hints.format_report(report) if "\t" in line and "\trule 10 (" not in line}


def test_test_importing_a_pinning_test_is_listed_with_its_own_label(helper_repo):
    report = hints.find_hints(helper_repo, [OWNED])
    lines = _lines(report)
    assert lines["tests/a.py"] == "rule 1 (test imports owned module)"
    assert lines["tests/b.py"] == HELPER_LABEL


def test_helper_step_is_one_step_only(helper_repo):
    assert "tests/c.py" not in _paths(hints.find_hints(helper_repo, [OWNED]))


def test_file_already_listed_directly_is_not_listed_twice(helper_repo):
    report = hints.find_hints(helper_repo, [OWNED])
    assert _paths(report).count("tests/d.py") == 1
    assert _lines(report)["tests/d.py"] == "rule 1 (test imports owned module)"
    assert _lines(report)["tests/a.py"] == "rule 1 (test imports owned module)"


def test_output_without_a_test_helper_is_unchanged(repo):
    report = hints.find_hints(repo, [OWNED], [KEY])
    assert HELPER_LABEL not in "\n".join(hints.format_report(report))
    assert not any(getattr(h, "imports_pinning_test", False) for h in report.hints)
    assert report.counts == {1: 2, 2: 2, 3: 2, 4: 3, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 2}
    assert _lines(report)["tests/test_pin_plain.py"] == "rule 1 (test imports owned module)"


def test_module_importing_name_from_owned_module_is_listed_as_reader(repo):
    report = hints.find_hints(repo, [OWNED])
    rules = _rules(report)
    assert rules["hermes_cli/reader.py"] == (2,)
    assert 2 in rules["scripts/tool.py"]
    assert "hermes_cli/unrelated.py" not in rules
    # A test file that imports the module is a pin (rule 1), not a reader.
    assert all(2 not in r for p, r in rules.items() if p.startswith("tests/"))

    # A relative import counts too.
    _write(repo / "hermes_cli" / "relative.py", "from .widget import build\n")
    assert _rules(hints.find_hints(repo, [OWNED]))["hermes_cli/relative.py"] == (2,)

    # An owned package __init__.py: the absolute and the relative import of a name from it
    # are both readers, although the relative one never spells the package name.
    _write(repo / "pkg" / "__init__.py", "def build():\n    return 1\n")
    _write(repo / "pkg" / "absolute.py", "from pkg import build\n")
    _write(repo / "pkg" / "reader.py", "from . import build\n")
    _write(repo / "pkg" / "sub" / "deep.py", "from .. import build\n")
    pkg = hints.find_hints(repo, ["pkg/__init__.py"])
    assert _rules(pkg) == {
        "pkg/absolute.py": (2,), "pkg/reader.py": (2,), "pkg/sub/deep.py": (2,),
    }
    assert pkg.counts[2] == 3


def test_already_owned_file_is_never_listed(repo):
    owned = [OWNED, "hermes_cli/reader.py", "tests/test_pin_key.py", "scripts"]
    report = hints.find_hints(repo, owned, [KEY])
    listed = _paths(report)
    for path in (OWNED, "hermes_cli/reader.py", "tests/test_pin_key.py", "scripts/tool.py"):
        assert path not in listed
    assert "tests/test_pin_plain.py" in listed
    assert "docs/notes.md" in listed


def test_key_lists_exactly_the_files_with_that_quoted_key_first_and_prints_counts(repo, capsys):
    # A text file whose quoted key comes after more than 2 MiB of whitespace is still found.
    _write(repo / "data" / "large.json", " " * (2 * 1024 * 1024 + 7) + f'{{"{KEY}": true}}\n')
    report = hints.find_hints(repo, [OWNED], [KEY])
    with_key = [h.path for h in report.hints if 4 in h.rules]
    assert sorted(with_key) == [
        "config/settings.json", "data/large.json", "docs/notes.md", "tests/test_pin_key.py",
    ]
    # Key matches come first, then the rest; each group sorted by path.
    assert _paths(report) == [
        "config/settings.json", "data/large.json", "docs/notes.md", "tests/test_pin_key.py",
        "hermes_cli/reader.py", "scripts/tool.py", "tests/test_pin_plain.py",
    ]
    # Every rule that matched is named, not only the first.
    assert _rules(report) == {
        "config/settings.json": (4,),
        "data/large.json": (4,),
        "docs/notes.md": (3, 4),
        "tests/test_pin_key.py": (1, 4),
        "hermes_cli/reader.py": (2,),
        "scripts/tool.py": (2, 3),
        "tests/test_pin_plain.py": (1,),
    }
    assert report.counts == {1: 2, 2: 2, 3: 2, 4: 4, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 2}

    # Through the script: same order, every rule on the line, one count per rule.
    script = _load_script()
    code = script.main(["--root", str(repo), "--owned", OWNED, "--key", KEY])
    assert code == 0
    out = capsys.readouterr().out.splitlines()
    assert _output_paths("\n".join(out)) == _paths(report)
    by_path = {line.split("\t")[0]: line.split("\t")[1] for line in out if line and not line.startswith("#") and "\trule 10 (check lanes" not in line}
    assert "rule 1" in by_path["tests/test_pin_key.py"] and "rule 4" in by_path["tests/test_pin_key.py"]
    counts = [line for line in out if line.startswith("#")]
    assert len(counts) == 10
    assert [line.split(":")[-1].strip() for line in counts] == ["2", "2", "2", "4", "0", "0", "0", "0", "0", "2"]
    assert all(f"rule {n}" in line for n, line in zip((1, 2, 3, 4, 5, 6, 7, 8, 9, 10), counts))

    # Without a key all ten counts are still printed, rule 4 at zero.
    assert script.main(["--root", str(repo), OWNED]) == 0
    counts = [line for line in capsys.readouterr().out.splitlines() if line.startswith("#")]
    assert len(counts) == 10 and counts[3].endswith(": 0")


def test_search_writes_nothing(repo, capsys):
    before = _snapshot(repo)
    hints.find_hints(repo, [OWNED, "scripts"], [KEY, "absent"])
    script = _load_script()
    assert script.main(["--root", str(repo), "--owned", OWNED, "--key", KEY]) == 0
    capsys.readouterr()
    assert _snapshot(repo) == before

    # Owned paths and roots that leave the repository are refused, still writing nothing.
    for bad in ("../outside/test_outside.py", "tests/test_link.py", "tests/link_dir/deep.py"):
        with pytest.raises(ValueError):
            hints.find_hints(repo, [bad])
        assert script.main(["--root", str(repo), "--owned", bad]) == 2
    with pytest.raises(ValueError):
        hints.find_hints(repo / "missing", [OWNED])
    assert script.main(["--root", str(repo / "missing"), OWNED]) == 2
    capsys.readouterr()
    assert _snapshot(repo) == before


def test_script_started_by_a_person_writes_nothing_into_its_repository(tmp_path):
    source = Path(hints.__file__).resolve().parent
    copy = tmp_path / "copy"
    for rel, original in (
        ("hermes_cli/__init__.py", source / "__init__.py"),
        ("hermes_cli/kanban_scope_hints.py", Path(hints.__file__)),
        ("scripts/kanban_scope_hints.py", SCRIPT),
        ("tests/hermes_cli/test_kanban_scope_hints.py", Path(__file__)),
    ):
        _write(copy / rel, original.read_text(encoding="utf-8"))
    before = _snapshot(copy)
    # No special environment variable: neither bytecode setting may be set in the child.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
    run = subprocess.run(
        [sys.executable, "scripts/kanban_scope_hints.py", "--root", ".", "hermes_cli/kanban_scope_hints.py"],
        cwd=copy, env=env, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert "scripts/kanban_scope_hints.py" in _output_paths(run.stdout)
    assert _snapshot(copy) == before
    assert not list(copy.rglob("__pycache__")) and not list(copy.rglob("*.pyc"))


def test_owned_folder_is_read_like_an_owned_file_by_each_rule(tmp_path, capsys):
    root = tmp_path / "repo"
    _write(root / "pkg" / "__init__.py", "")
    _write(root / "pkg" / "widget.py", "def build():\n    return 1\n")
    _write(root / "tests" / "test_pin.py", "import pkg.widget\n")                    # rule 1
    _write(root / "lib" / "reader.py", "from pkg.widget import build\n")             # rule 2
    _write(root / "docs" / "notes.md", "See 'pkg/widget.py' for details.\n")        # rule 3
    _write(root / "config" / "settings.json", f'{{"{KEY}": 1}}\n')                   # rule 4
    _write(root / "lib" / "unrelated.py", "import os\n")
    expected = {
        "config/settings.json": (4,),
        "docs/notes.md": (3,),
        "lib/reader.py": (2,),
        "tests/test_pin.py": (1,),
    }

    by_file = hints.find_hints(root, ["pkg/widget.py", "pkg/__init__.py"], [KEY])
    assert _rules(by_file) == expected
    assert by_file.counts == {1: 1, 2: 1, 3: 1, 4: 1, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 1}
    for folder in ("pkg", "pkg/", str(root / "pkg")):
        by_folder = hints.find_hints(root, [folder], [KEY])
        assert _paths(by_folder) == _paths(by_file)
        assert _rules(by_folder) == expected
        assert by_folder.counts == by_file.counts

    # The whole repository as the owned scope owns every file: nothing to list, all counts zero.
    for whole in (".", "./", str(root)):
        report = hints.find_hints(root, [whole], [KEY])
        assert report.hints == () and report.counts == {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
    script = _load_script()
    assert script.main(["--root", str(root), "--owned", ".", "--key", KEY]) == 0
    out = capsys.readouterr().out.splitlines()
    assert _output_paths("\n".join(out)) == []
    assert [line.split(":")[-1].strip() for line in out] == ["0"] * 10


def test_file_the_search_cannot_read_is_named_and_counted(repo, capsys):
    (repo / "data").mkdir()
    (repo / "data" / "bad.txt").write_bytes(b'\xff\xfe invalid utf-8 "' + KEY.encode() + b'"\n')
    (repo / "data" / "binary.bin").write_bytes(b'\0\1\2 "' + KEY.encode() + b'"\n')
    report = hints.find_hints(repo, [OWNED], [KEY])
    assert report.unreadable == ("data/bad.txt",)
    assert "data/bad.txt" not in _paths(report)
    assert report.counts[4] == 3

    script = _load_script()
    assert script.main(["--root", str(repo), "--owned", OWNED, "--key", KEY]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line for line in out if "bad.txt" in line] == ["unreadable\tdata/bad.txt"]
    assert [line for line in out if line.startswith("# unreadable")] == ["# unreadable: 1"]
    # The key matches are still first, and the ten rule counts are still printed.
    assert _output_paths("\n".join(out))[:3] == ["config/settings.json", "docs/notes.md", "tests/test_pin_key.py"]
    assert len([line for line in out if line.startswith("# rule")]) == 10


def _run_cli_unprivileged(args: list[str], build, locked: dict[str, int]) -> subprocess.CompletedProcess:
    """Build a repository under /tmp with *build(repo)*, set the modes in *locked* (path
    relative to the repository), and run the real script as a user that obeys them (root
    ignores modes, so drop to uid 65534). The modes are restored before the cleanup."""
    base = Path(tempfile.mkdtemp(dir="/tmp"))
    repo_dir = base / "repo"
    try:
        os.chmod(base, 0o755)
        for rel, original in (
            ("hermes_cli/__init__.py", None),
            ("hermes_cli/kanban_scope_hints.py", Path(hints.__file__)),
            ("scripts/kanban_scope_hints.py", SCRIPT),
        ):
            _write(base / "tool" / rel, "" if original is None else original.read_text(encoding="utf-8"))
        repo_dir.mkdir()
        build(repo_dir)
        for dirpath, dirnames, filenames in os.walk(base):
            for name in dirnames:
                os.chmod(Path(dirpath, name), 0o755)
            for name in filenames:
                os.chmod(Path(dirpath, name), 0o644)
        for rel, mode in locked.items():
            os.chmod(repo_dir / rel, mode)

        def drop() -> None:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)

        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
        return subprocess.run(
            [sys.executable, str(base / "tool" / "scripts" / "kanban_scope_hints.py"), "--root", str(repo_dir), *args],
            cwd=base, env=env, capture_output=True, text=True, timeout=60,
            preexec_fn=drop if os.geteuid() == 0 else None,
        )
    finally:
        for rel in locked:
            os.chmod(repo_dir / rel, 0o755)
        shutil.rmtree(base, ignore_errors=True)


def test_directory_the_search_cannot_list_is_named_and_counted():
    def build(repo: Path) -> None:
        _write(repo / "owned.py", "VALUE = 1\n")
        _write(repo / "open" / "pin.txt", f'"{KEY}"\n')
        _write(repo / "locked" / "pin.txt", f'"{KEY}"\n')

    run = _run_cli_unprivileged(["--owned", "owned.py", "--key", KEY], build, {"locked": 0o000})
    assert run.returncode == 0, run.stderr
    out = run.stdout.splitlines()
    assert [line for line in out if line.startswith("unreadable")] == ["unreadable\tlocked/"]
    assert [line for line in out if line.startswith("# unreadable")] == ["# unreadable: 1"]
    assert [p for p in _output_paths(run.stdout) if p != "unreadable"] == ["open/pin.txt"]
    assert [line.split(":")[0] for line in out if line.startswith("# rule")] == [
        f"# rule {rule} ({name})" for rule, name in hints.RULE_NAMES.items()
    ]


def test_owned_directory_the_search_cannot_list_is_named_and_counted():
    def build(repo: Path) -> None:
        _write(repo / "locked" / "widget.py", "VALUE = 1\n")
        _write(repo / "notes.txt", "See 'locked/widget.py' for details.\n")

    run = _run_cli_unprivileged(["--owned", "locked"], build, {"locked": 0o111})
    assert run.returncode == 0, run.stderr
    out = run.stdout.splitlines()
    assert [line for line in out if line.startswith("unreadable")] == ["unreadable\tlocked/"]
    assert [line for line in out if line.startswith("# unreadable")] == ["# unreadable: 1"]


def test_helper_with_a_key_hit_keeps_its_rule_4_row_and_the_counts(helper_repo):
    _write(helper_repo / "tests" / "b.py", f'from tests.a import helper\nK = "{KEY}"\n')
    report = hints.find_hints(helper_repo, [OWNED], [KEY])
    rows = [line for line in hints.format_report(report) if line.startswith("tests/b.py\t")]
    assert rows == [f'tests/b.py\trule 4 (quoted key: "{KEY}")', f"tests/b.py\t{HELPER_LABEL}"]
    assert [h.rules for h in report.hints if h.path == "tests/b.py"] == [(4,), ()]
    assert report.counts == {1: 2, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}


def test_helper_naming_the_owned_path_keeps_its_rule_3_row_and_the_counts(helper_repo):
    _write(helper_repo / "tests" / "b.py", f'from tests.a import helper\nP = "{OWNED}"\n')
    report = hints.find_hints(helper_repo, [OWNED])
    rows = [line for line in hints.format_report(report) if line.startswith("tests/b.py\t")]
    assert rows == ["tests/b.py\trule 3 (names owned path)", f"tests/b.py\t{HELPER_LABEL}"]
    assert [h.rules for h in report.hints if h.path == "tests/b.py"] == [(3,), ()]
    assert report.counts == {1: 2, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}


SAVED = "tests/contracts/owner_payloads"
SAVED_LABEL = "rule 5 (saved example)"
FAMILY_LABEL = "rule 5 (saved example: every example of the family)"


@pytest.fixture
def saved_repo(tmp_path):
    """An owned module and saved examples in two families; tests are added by each test."""
    root = tmp_path / "saved_repo"
    _write(root / ".git" / "config", "")
    _write(root / OWNED, "def build():\n    return 1\n")
    _write(root / "tests" / "__init__.py", "")
    for name in ("fam/one", "fam/two", "other/three"):
        _write(root / SAVED / f"{name}.json", "{}\n")
    _write(root / SAVED / "fam" / "notes.txt", "not an example\n")
    return root


def _saved_rows(report) -> dict[str, str]:
    return {k: v for k, v in _lines(report).items() if k.startswith(SAVED)}


def test_saved_example_named_by_two_string_literals_is_listed_with_rule_5(saved_repo):
    _write(saved_repo / "tests" / "test_lit.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example):\n"
           "    owner_payload_example('fam', \"one\", {})\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _saved_rows(report) == {f"{SAVED}/fam/one.json": SAVED_LABEL}
    assert _rules(report)[f"{SAVED}/fam/one.json"] == (5,)
    assert [h for h in report.hints if h.path.endswith("one.json")][0].keys == ()


def test_family_bound_to_a_module_level_string_and_keyword_arguments_are_read(saved_repo):
    _write(saved_repo / "tests" / "test_name.py",
           "import hermes_cli.widget\n\nFAMILY = 'fam'\nKIND = 'two'\n\n"
           "def test_a(fx, helpers):\n"
           "    helpers.owner_payload_example(family=FAMILY, record_kind=KIND, payload={})\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _saved_rows(report) == {f"{SAVED}/fam/two.json": SAVED_LABEL}


def test_name_that_is_not_one_string_literal_is_not_read(saved_repo):
    _write(saved_repo / "tests" / "test_names.py",
           "import hermes_cli.widget\n\nFAMILY = 'fam'\nKIND = make()\nOTHER = 'other'\nOTHER = 'fam'\n\n"
           "def test_a(owner_payload_example, family):\n"
           "    owner_payload_example(family, 'one', {})\n"
           "    owner_payload_example(OTHER, 'three', {})\n"
           "    owner_payload_example(FAMILY, KIND, {}) if False else None\n"
           "    for FAMILY in ('other',):\n"
           "        owner_payload_example(FAMILY, 'three', {})\n")
    assert _saved_rows(hints.find_hints(saved_repo, [OWNED])) == {}


def test_record_kind_that_is_not_a_literal_lists_every_json_file_of_that_family(saved_repo):
    _write(saved_repo / "tests" / "test_loop.py",
           "import hermes_cli.widget\n\nFAMILY = 'fam'\n\n"
           "def test_a(owner_payload_example, answers):\n"
           "    return {k: owner_payload_example(FAMILY, k, a) for k, a in answers.items()}\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _saved_rows(report) == {
        f"{SAVED}/fam/one.json": FAMILY_LABEL,
        f"{SAVED}/fam/two.json": FAMILY_LABEL,
    }


def _saved_lines(report) -> list[str]:
    return sorted(line for line in hints.format_report(report) if line.startswith(SAVED))


def test_repeated_exact_calls_give_one_row_per_call(saved_repo):
    _write(saved_repo / "tests" / "test_lit.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example):\n"
           "    owner_payload_example('fam', 'one', {})\n    owner_payload_example('fam', 'one', {})\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _saved_lines(report) == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"] * 2
    assert report.counts[5] == 2


def test_repeated_family_only_calls_give_one_row_per_call_and_file(saved_repo):
    _write(saved_repo / "tests" / "test_loop.py",
           "import hermes_cli.widget\n\nFAMILY = 'fam'\n\n"
           "def test_a(owner_payload_example, answers):\n"
           "    a = {k: owner_payload_example(FAMILY, k, v) for k, v in answers.items()}\n"
           "    b = {k: owner_payload_example(FAMILY, k, v) for k, v in answers.items()}\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _saved_lines(report) == [f"{SAVED}/fam/one.json\t{FAMILY_LABEL}"] * 2 + [
        f"{SAVED}/fam/two.json\t{FAMILY_LABEL}"] * 2
    assert report.counts[5] == 4


def test_an_exact_row_never_replaces_a_family_only_row_of_the_same_path(saved_repo):
    _write(saved_repo / "tests" / "test_loop.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example, answers):\n"
           "    owner_payload_example('fam', 'one', {})\n"
           "    return {k: owner_payload_example('fam', k, a) for k, a in answers.items()}\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _saved_lines(report) == [
        f"{SAVED}/fam/one.json\t{SAVED_LABEL}",
        f"{SAVED}/fam/one.json\t{FAMILY_LABEL}",
        f"{SAVED}/fam/two.json\t{FAMILY_LABEL}",
    ]
    assert report.counts[5] == 3


def test_family_that_is_not_a_literal_lists_nothing(saved_repo):
    _write(saved_repo / "tests" / "test_f.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example, fam, answers):\n"
           "    owner_payload_example(fam, 'one', {})\n"
           "    return {k: owner_payload_example(fam, k, a) for k, a in answers.items()}\n")
    assert _saved_rows(hints.find_hints(saved_repo, [OWNED])) == {}


def test_missing_literal_file_family_folder_and_unsafe_names_are_not_listed(saved_repo):
    _write(saved_repo / "tests" / "test_missing.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example, answers):\n"
           "    owner_payload_example('fam', 'absent', {})\n"
           "    owner_payload_example('nofolder', 'one', {})\n"
           "    owner_payload_example('..', 'one', {})\n"
           "    owner_payload_example('fam/../other', 'three', {})\n"
           "    owner_payload_example('other', '../other/three', {})\n"
           "    return {k: owner_payload_example('nofolder', k, a) for k, a in answers.items()}\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _saved_rows(report) == {}
    assert report.counts[5] == 0


def test_test_file_that_is_not_listed_is_not_read(saved_repo):
    _write(saved_repo / "tests" / "test_unlisted.py",
           "def test_a(owner_payload_example):\n    owner_payload_example('other', 'three', {})\n")
    _write(saved_repo / "lib" / "caller.py", "owner_payload_example('other', 'three', {})\n")
    _write(saved_repo / "tests" / "test_listed.py", "import hermes_cli.widget\n")
    assert _saved_rows(hints.find_hints(saved_repo, [OWNED])) == {}


def test_a_saved_example_the_card_owns_is_not_listed(saved_repo):
    _write(saved_repo / "tests" / "test_lit.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example):\n    owner_payload_example('fam', 'one', {})\n")
    report = hints.find_hints(saved_repo, [OWNED, f"{SAVED}/fam/one.json"])
    assert _saved_rows(report) == {}
    folder = hints.find_hints(saved_repo, [OWNED, f"{SAVED}/fam"])
    assert _saved_rows(folder) == {}


def test_saved_example_with_its_own_rule_4_row_keeps_it_and_gets_a_separate_rule_5_row(saved_repo):
    _write(saved_repo / SAVED / "fam" / "one.json", '{"unit_running": true}\n')
    plain = hints.find_hints(saved_repo, [OWNED], ["unit_running"])
    plain_lines = hints.format_report(plain)
    own = f'{SAVED}/fam/one.json\trule 4 (quoted key: "unit_running")'
    assert plain_lines[0] == own and plain.counts == {1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}

    _write(saved_repo / "tests" / "test_lit.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example):\n    owner_payload_example('fam', 'one', {})\n")
    report = hints.find_hints(saved_repo, [OWNED], ["unit_running"])
    lines = hints.format_report(report)
    assert lines[:2] == [own, f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]
    assert [h.rules for h in report.hints[:2]] == [(4,), (5,)]
    assert [h.keys for h in report.hints[:2]] == [("unit_running",), ()]
    assert report.counts == {1: 1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 0, 7: 0, 8: 0, 9: 0, 10: 1}
    # Besides the rule 5 row and its count line, the new test file's own row is the only change.
    rest = [line for line in lines if SAVED_LABEL not in line and not line.startswith("# rule 5")]
    assert [line for line in rest if "test_lit.py" not in line and not line.startswith("# rule 1")] == [
        line for line in plain_lines if not line.startswith("# rule 5") and not line.startswith("# rule 1")]


def test_helper_row_that_calls_owner_payload_example_is_read_too(helper_repo):
    _write(helper_repo / SAVED / "fam" / "one.json", "{}\n")
    _write(helper_repo / "tests" / "b.py",
           "from tests.a import helper\n\ndef test_b(owner_payload_example):\n"
           "    owner_payload_example('fam', 'one', helper())\n")
    report = hints.find_hints(helper_repo, [OWNED])
    assert _lines(report)["tests/b.py"] == HELPER_LABEL
    assert _lines(report)[f"{SAVED}/fam/one.json"] == SAVED_LABEL
    assert report.counts == {1: 2, 2: 0, 3: 0, 4: 0, 5: 1, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}


def test_rule_5_has_its_own_count_line_after_the_four_of_today(saved_repo):
    _write(saved_repo / "tests" / "test_loop.py",
           "import hermes_cli.widget\n\n"
           "def test_a(owner_payload_example, answers):\n"
           "    owner_payload_example('other', 'three', {})\n"
           "    return {k: owner_payload_example('fam', k, a) for k, a in answers.items()}\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert report.counts == {1: 1, 2: 0, 3: 0, 4: 0, 5: 3, 6: 0, 7: 0, 8: 0, 9: 0, 10: 1}
    assert hints.RULE_NAMES[5] == "saved example"
    counts = [line for line in hints.format_report(report) if line.startswith("#")]
    assert counts == [
        "# rule 1 (test imports owned module): 1",
        "# rule 2 (imports name from owned module): 0",
        "# rule 3 (names owned path): 0",
        "# rule 4 (quoted key): 0",
        "# rule 5 (saved example): 3",
        "# rule 6 (whole-answer comparison): 0",
        "# rule 7 (calls a named function): 0",
        "# rule 8 (dormant list): 0",
        "# rule 9 (line ceiling): 0",
        "# rule 10 (check lanes): 1",
    ]
    assert hints.find_hints(saved_repo, ["."]).counts == {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}


def _one_row(saved_repo, source: str) -> dict[str, str]:
    _write(saved_repo / "tests" / "test_scope.py", "import hermes_cli.widget\n\n" + source)
    return _saved_rows(hints.find_hints(saved_repo, [OWNED]))


def test_production_module_with_an_old_rule_hit_is_not_read_for_saved_examples(saved_repo):
    _write(saved_repo / "lib" / "reader.py",
           "from hermes_cli.widget import build\n\n"
           "def run(owner_payload_example):\n    owner_payload_example('fam', 'one', build())\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert _lines(report)["lib/reader.py"] == "rule 2 (imports name from owned module)"
    assert _saved_rows(report) == {}
    assert report.counts[5] == 0


def test_a_literal_name_that_is_a_safe_single_component_is_read_even_with_a_space(saved_repo):
    _write(saved_repo / SAVED / "fam" / "with space.json", "{}\n")
    _write(saved_repo / SAVED / "my fam" / "one.json", "{}\n")
    rows = _one_row(
        saved_repo,
        "def test_a(owner_payload_example):\n    owner_payload_example('fam', 'with space', {})\n"
        "    owner_payload_example('my fam', 'one', {})\n")
    assert rows == {f"{SAVED}/fam/with space.json": SAVED_LABEL, f"{SAVED}/my fam/one.json": SAVED_LABEL}


def test_empty_dot_separator_nul_and_absolute_names_are_not_read(saved_repo):
    rows = _one_row(
        saved_repo,
        "def test_a(owner_payload_example):\n"
        "    owner_payload_example('fam', '', {})\n"
        "    owner_payload_example('fam', '.', {})\n"
        "    owner_payload_example('.', 'fam', {})\n"
        "    owner_payload_example('', 'one', {})\n"
        "    owner_payload_example('fam', '..\\\\fam\\\\one', {})\n"
        "    owner_payload_example('fam', 'one\\0', {})\n"
        "    owner_payload_example('/tmp', 'one', {})\n"
        "    owner_payload_example('fam', '/one', {})\n")
    assert rows == {}


def test_a_saved_example_alias_whose_resolved_target_is_owned_is_not_listed_or_counted(saved_repo):
    (saved_repo / SAVED / "fam" / "alias.json").symlink_to(saved_repo / SAVED / "fam" / "one.json")
    source = ("def test_a(owner_payload_example):\n    owner_payload_example('fam', 'alias', {})\n"
              "    owner_payload_example('fam', 'two', {})\n")
    _write(saved_repo / "tests" / "test_scope.py", "import hermes_cli.widget\n\n" + source)
    report = hints.find_hints(saved_repo, [OWNED, f"{SAVED}/fam/one.json"])
    assert _saved_rows(report) == {f"{SAVED}/fam/two.json": SAVED_LABEL}
    assert report.counts[5] == 1
    # The alias is listed when its target is not owned.
    assert f"{SAVED}/fam/alias.json" in _saved_rows(hints.find_hints(saved_repo, [OWNED]))


def test_a_family_folder_is_checked_before_it_is_enumerated_and_its_files_are_checked_too(saved_repo, tmp_path):
    outside = tmp_path / "outside"
    _write(outside / "x.json", "{}\n")
    _write(saved_repo / "node_modules" / "skipped" / "y.json", "{}\n")
    (saved_repo / SAVED / "away").symlink_to(outside, target_is_directory=True)
    (saved_repo / SAVED / "skipdir").symlink_to(saved_repo / "node_modules" / "skipped", target_is_directory=True)
    (saved_repo / SAVED / "again").symlink_to(saved_repo / SAVED / "fam", target_is_directory=True)
    _write(saved_repo / SAVED / "node_modules" / "z.json", "{}\n")
    (saved_repo / SAVED / "fam" / "skipfile.json").symlink_to(saved_repo / "node_modules" / "skipped" / "y.json")
    source = ("def test_a(owner_payload_example, answers):\n"
              "    owner_payload_example('away', 'x', {})\n"
              "    owner_payload_example('skipdir', 'y', {})\n"
              "    owner_payload_example('node_modules', 'z', {})\n"
              "    owner_payload_example('fam', 'skipfile', {})\n"
              "    return {k: owner_payload_example(f, k, a) for f in ('away',) for k, a in answers.items()}\n"
              "    return {k: owner_payload_example('away', k, a) for k, a in answers.items()}\n"
              "    return {k: owner_payload_example('skipdir', k, a) for k, a in answers.items()}\n"
              "    return {k: owner_payload_example('node_modules', k, a) for k, a in answers.items()}\n")
    assert _one_row(saved_repo, source) == {}
    # A family folder that is an alias of an owned folder lists no file of it.
    _write(saved_repo / "tests" / "test_scope.py",
           "import hermes_cli.widget\n\ndef test_a(owner_payload_example, answers):\n"
           "    return {k: owner_payload_example('again', k, a) for k, a in answers.items()}\n")
    owned = hints.find_hints(saved_repo, [OWNED, f"{SAVED}/fam"])
    assert _saved_rows(owned) == {}
    shown = hints.find_hints(saved_repo, [OWNED])
    assert set(_saved_rows(shown)) == {f"{SAVED}/again/one.json", f"{SAVED}/again/two.json"}


@pytest.fixture
def listed_folders(monkeypatch):
    """The folders whose files ``Path.glob`` is asked to list."""
    seen: list[Path] = []
    real_glob = Path.glob

    def spy(self, pattern, *args, **kwargs):
        seen.append(self)
        return real_glob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", spy)
    return seen


def _family_call(family: str) -> str:
    return f"def test_a(owner_payload_example, kind):\n    owner_payload_example({family!r}, kind, {{}})\n"


def test_a_family_folder_that_is_owned_skipped_or_leads_out_is_not_enumerated(saved_repo, tmp_path, listed_folders):
    outside = tmp_path / "outside"
    _write(outside / "x.json", "{}\n")
    _write(saved_repo / "node_modules" / "skipped" / "y.json", "{}\n")
    _write(saved_repo / SAVED / "node_modules" / "z.json", "{}\n")
    (saved_repo / SAVED / "away").symlink_to(outside, target_is_directory=True)
    (saved_repo / SAVED / "skipdir").symlink_to(saved_repo / "node_modules" / "skipped", target_is_directory=True)
    (saved_repo / SAVED / "again").symlink_to(saved_repo / SAVED / "fam", target_is_directory=True)
    owned = (OWNED, f"{SAVED}/fam")
    for family in ("fam", "again", "node_modules", "away", "skipdir"):
        _, lines = _rule_5_rows(saved_repo, _family_call(family), owned)
        assert _saved_only(lines) == {}, family
    assert listed_folders == []


def test_an_eligible_family_folder_is_still_enumerated_and_gives_the_same_rows(saved_repo, tmp_path, listed_folders):
    (saved_repo / SAVED / "again").symlink_to(saved_repo / SAVED / "fam", target_is_directory=True)
    _, lines = _rule_5_rows(saved_repo, _family_call("fam"))
    assert _saved_only(lines) == FAMILY_ROWS
    assert listed_folders == [saved_repo / SAVED / "fam"]
    _, lines = _rule_5_rows(saved_repo, _family_call("again"))
    assert _saved_only(lines) == {f"{SAVED}/again/one.json": FAMILY_LABEL, f"{SAVED}/again/two.json": FAMILY_LABEL}
    assert listed_folders == [saved_repo / SAVED / "fam", saved_repo / SAVED / "again"]


# Card 2, one narrow rule: an argument is resolved only by a string literal at the call, or by a
# plain name that the whole file binds once, at module level, to a string literal. No scope rule.
NOT_RESOLVED = "rule 5 (saved example not resolved)"
TEST_SCOPE = "tests/test_scope.py"
ONE_ROW = {f"{SAVED}/fam/one.json": SAVED_LABEL}
FAMILY_ROWS = {f"{SAVED}/fam/one.json": FAMILY_LABEL, f"{SAVED}/fam/two.json": FAMILY_LABEL}


def _rule_5_rows(saved_repo, source: str, owned=(OWNED,)):
    """The report and the rule 5 lines (saved examples and not resolved) for one test file."""
    compile(source, "<case>", "exec")  # every case is valid Python; nothing is run
    _write(saved_repo / "tests" / "test_scope.py", "import hermes_cli.widget\n\n" + source)
    report = hints.find_hints(saved_repo, list(owned))
    lines = [line for line in hints.format_report(report)
             if not line.startswith("#") and (line.startswith(SAVED) or NOT_RESOLVED in line)]
    return report, lines


def _saved_only(lines: list[str]) -> dict[str, str]:
    return dict(line.split("\t") for line in lines if line.startswith(SAVED))


def _not_resolved(lines: list[str]) -> list[str]:
    return [line for line in lines if NOT_RESOLVED in line]


def _at(source: str) -> str:
    """The expected not-resolved row for the one call in *source* (two lines come before it)."""
    number = next(i for i, text in enumerate(source.split("\n"), 3) if "owner_payload_example(" in text)
    return f"{TEST_SCOPE}\t{NOT_RESOLVED}: line {number}"


def test_two_string_literals_give_the_saved_example_row(saved_repo):
    source = "def test_a(owner_payload_example):\n    owner_payload_example('fam', 'one', {})\n"
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]
    assert report.counts[5] == 1


def test_a_module_name_bound_once_to_a_literal_gives_the_same_row(saved_repo):
    source = ("FAMILY = 'fam'\nKIND: str = 'one'\n\ndef test_a(owner_payload_example):\n"
              "    owner_payload_example(FAMILY, KIND, {})\n")
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]
    assert report.counts[5] == 1


# The eight cases of the three review rounds: each binds the name a second time, in another
# place of the file, and the search does not ask which binding the call sees.
EIGHT_CASES = {
    "helper parameter":
        "{n} = '{v}'\n\ndef helper({n}):\n    return {n}\n\ndef test_a(owner_payload_example):\n    {call}\n",
    "loop variable":
        "{n} = '{v}'\n\ndef test_a(owner_payload_example):\n    {call}\n\n"
        "def test_b():\n    for {n} in range(3):\n        print({n})\n",
    "match capture":
        "{n} = '{v}'\n\ndef test_b(x):\n    match x:\n        case {n}:\n            pass\n\n"
        "def test_a(owner_payload_example):\n    {call}\n",
    "global declaration":
        "{n} = '{v}'\n\ndef setup():\n    global {n}\n\ndef test_a(owner_payload_example):\n    {call}\n",
    "class body calling before assigning":
        "{n} = '{v}'\n\nclass T:\n    {call}\n    {n} = 'other'\n",
    "annotation with no value":
        "{n} = '{v}'\n\ndef test_a(owner_payload_example):\n    {n}: str\n    {call}\n",
    "class default":
        "{n} = '{v}'\n\nclass T:\n    {n} = 'other'\n\n"
        "    def test_a(self, owner_payload_example, seen={n}):\n        {call}\n",
    "nonlocal binding":
        "{n} = '{v}'\n\ndef outer(owner_payload_example):\n    {n} = 'other'\n\n"
        "    def inner():\n        nonlocal {n}\n        {call}\n",
}


@pytest.mark.parametrize("case", EIGHT_CASES)
def test_each_of_the_eight_cases_leaves_the_family_not_resolved_and_names_no_example(saved_repo, case):
    source = EIGHT_CASES[case].format(n="FAMILY", v="fam", call="owner_payload_example(FAMILY, 'one', {})")
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]
    assert report.counts[5] == 1
    assert not [h for h in report.hints if h.path.startswith(SAVED)]


@pytest.mark.parametrize("case", EIGHT_CASES)
def test_each_of_the_eight_cases_leaves_the_record_kind_not_resolved_so_the_family_is_listed(saved_repo, case):
    source = EIGHT_CASES[case].format(n="KIND", v="one", call="owner_payload_example('fam', KIND, {})")
    report, lines = _rule_5_rows(saved_repo, source)
    assert _saved_only(lines) == FAMILY_ROWS
    assert _not_resolved(lines) == []
    assert report.counts[5] == 2


# One more binding of any kind, in any scope, takes the name out; the first line is the one
# module-level literal and {n} is the name.
SECOND_BINDINGS = {
    "second assignment": "{n} = 'fam'\n",
    "augmented assignment": "{n} += 'x'\n",
    "annotated assignment": "{n}: str = 'fam'\n",
    "named expression": "def f():\n    return ({n} := 1)\n",
    "parameter": "def f({n}=None):\n    pass\n",
    "keyword-only parameter": "def f(*, {n}):\n    pass\n",
    "variadic parameter": "def f(*{n}):\n    pass\n",
    "lambda parameter": "f = lambda {n}: {n}\n",
    "loop target": "for {n} in 'ab':\n    pass\n",
    "starred target": "*{n}, last = 'ab'\n",
    "with target": "def f(cm):\n    with cm as {n}:\n        pass\n",
    "except name": "try:\n    pass\nexcept OSError as {n}:\n    pass\n",
    "match capture": "def f(x):\n    match x:\n        case [*{n}]:\n            pass\n",
    "match mapping rest": "def f(x):\n    match x:\n        case {{'k': 1, **{n}}}:\n            pass\n",
    "comprehension target": "L = [{n} for {n} in 'ab']\n",
    "import": "import json as {n}\n",
    "import from": "from os import path as {n}\n",
    "function": "def {n}():\n    pass\n",
    "class": "class {n}:\n    pass\n",
    "global declaration": "def f():\n    global {n}\n",
    "nonlocal declaration": "def f():\n    {n} = 1\n    def g():\n        nonlocal {n}\n",
    "deletion": "del {n}\n",
    "type parameter": "def f[{n}](x):\n    pass\n",
}


@pytest.mark.parametrize("binding", [
    pytest.param(name, marks=pytest.mark.skipif(sys.version_info < (3, 12), reason="type parameters need Python 3.12"))
    if name == "type parameter" else name
    for name in SECOND_BINDINGS])
def test_a_second_binding_of_any_kind_leaves_the_name_not_resolved(saved_repo, binding):
    source = ("FAMILY = 'fam'\n" + SECOND_BINDINGS[binding].format(n="FAMILY")
              + "\ndef test_a(owner_payload_example):\n    owner_payload_example(FAMILY, 'one', {})\n")
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]
    assert report.counts[5] == 1


def test_a_name_bound_twice_with_the_same_literal_is_not_resolved(saved_repo):
    source = "FAMILY = 'fam'\nFAMILY = 'fam'\n\ndef t(owner_payload_example):\n    owner_payload_example(FAMILY, 'one', {})\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]


@pytest.mark.parametrize("module_part", [
    "if True:\n    FAMILY = 'fam'\n",
    "try:\n    FAMILY = 'fam'\nexcept OSError:\n    pass\n",
    "def setup():\n    FAMILY = 'fam'\n",
    "class Holder:\n    FAMILY = 'fam'\n",
    "for _ in range(1):\n    FAMILY = 'fam'\n",
])
def test_a_single_binding_that_is_not_at_module_level_does_not_resolve(saved_repo, module_part):
    source = module_part + "\ndef t(owner_payload_example):\n    owner_payload_example(FAMILY, 'one', {})\n"
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]
    assert report.counts[5] == 1


@pytest.mark.parametrize("value", ["5", "None", "b'fam'", "True", "('fam',)", "['fam']", "{'fam'}"])
def test_a_binding_that_is_not_a_text_does_not_resolve(saved_repo, value):
    source = f"FAMILY = {value}\n\ndef t(owner_payload_example):\n    owner_payload_example(FAMILY, 'one', {{}})\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]


@pytest.mark.parametrize("value", ["'f' + 'am'", "f'fam'", "f'{OTHER}'", "make()", "OTHER", "'fam'.upper()",
                                   "names['a']", "'fam' if OTHER else 'other'", "str('fam')"])
def test_a_binding_by_any_other_expression_does_not_resolve(saved_repo, value):
    source = (f"OTHER = 'fam'\nFAMILY = {value}\n\n"
              "def t(owner_payload_example):\n    owner_payload_example(FAMILY, 'one', {})\n")
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]


@pytest.mark.parametrize("argument", [
    "'fam'.upper()", "f'fam'", "names['a']", "self.family", "'f' + 'am'", "make()", "UNBOUND", "*args",
])
def test_an_argument_that_is_neither_a_literal_nor_a_plain_name_is_not_resolved(saved_repo, argument):
    source = f"def t(owner_payload_example):\n    owner_payload_example({argument}, 'one', {{}})\n"
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]
    assert report.counts[5] == 1


def test_a_call_without_a_second_argument_lists_the_family_and_without_a_first_names_no_example(saved_repo):
    source = "def t(owner_payload_example):\n    owner_payload_example('fam')\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert _saved_only(lines) == FAMILY_ROWS
    source = "def t(owner_payload_example):\n    owner_payload_example()\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]


def test_a_name_that_is_only_read_in_other_places_still_resolves(saved_repo):
    source = ("FAMILY = 'fam'\nKIND = 'one'\n\ndef helper():\n    return FAMILY, KIND\n\n"
              "def t(owner_payload_example):\n    print(FAMILY)\n    owner_payload_example(FAMILY, KIND, {})\n")
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]


def test_a_resolved_family_with_a_record_kind_that_is_not_resolved_lists_the_family_rows(saved_repo):
    source = ("FAMILY = 'fam'\n\ndef t(owner_payload_example, kinds):\n"
              "    for kind in kinds:\n        owner_payload_example(FAMILY, kind, {})\n")
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{path}\t{FAMILY_LABEL}" for path in sorted(FAMILY_ROWS)]
    assert report.counts[5] == 2
    # A record kind bound twice is not resolved either; a literal kind wins over the folder rows.
    source = ("KIND = 'one'\nKIND = 'two'\n\ndef t(owner_payload_example):\n"
              "    owner_payload_example('fam', KIND, {})\n    owner_payload_example('other', 'three', {})\n")
    _, lines = _rule_5_rows(saved_repo, source)
    assert _saved_only(lines) == {**FAMILY_ROWS, f"{SAVED}/other/three.json": SAVED_LABEL}


def test_an_unresolved_call_gives_one_row_for_the_test_file_with_the_line_of_the_call(saved_repo):
    source = ("import json\n\ndef t(owner_payload_example, family):\n"
              "    owner_payload_example(family, 'one', {})\n"
              "    owner_payload_example('fam', 'two', {})\n"
              "    owner_payload_example(family, 'three', {})\n")
    report, lines = _rule_5_rows(saved_repo, source)
    assert _not_resolved(lines) == [f"{TEST_SCOPE}\t{NOT_RESOLVED}: line 6", f"{TEST_SCOPE}\t{NOT_RESOLVED}: line 8"]
    assert _saved_only(lines) == {f"{SAVED}/fam/two.json": SAVED_LABEL}
    own = [line for line in hints.format_report(report) if line.startswith(TEST_SCOPE) and "\trule 10 (check lanes" not in line]
    assert own[0] == f"{TEST_SCOPE}\trule 1 (test imports owned module)" and len(own) == 3
    assert [h.rules for h in report.hints if h.path == TEST_SCOPE and h.rules != (10,)] == [(1,), (5,), (5,)]
    assert not [h for h in report.hints if h.path.endswith("one.json") or h.path.endswith("three.json")]


def test_the_rule_5_count_line_equals_the_number_of_its_rows(saved_repo):
    source = ("FAMILY = 'fam'\n\n"
              "def t(owner_payload_example, family, kinds):\n"
              "    owner_payload_example('other', 'three', {})\n"
              "    for kind in kinds:\n        owner_payload_example(FAMILY, kind, {})\n"
              "    owner_payload_example(family, 'one', {})\n")
    report, _ = _rule_5_rows(saved_repo, source)
    out = hints.format_report(report)
    rows = [line for line in out if not line.startswith("#") and "rule 5" in line]
    assert len(rows) == 4 and sum(1 for h in report.hints if 5 in h.rules) == 4
    assert [line for line in out if line.startswith("# rule 5")] == ["# rule 5 (saved example): 4"]
    assert report.counts == {1: 1, 2: 0, 3: 0, 4: 0, 5: 4, 6: 0, 7: 0, 8: 0, 9: 0, 10: 1}


def test_a_test_file_that_is_not_listed_gets_no_not_resolved_row(saved_repo):
    _write(saved_repo / "tests" / "test_unlisted.py", "def t(o, f):\n    o.owner_payload_example(f, 'one', {})\n")
    _write(saved_repo / "lib" / "reader.py", "from hermes_cli.widget import build\nowner_payload_example(f, 'one', {})\n")
    report = hints.find_hints(saved_repo, [OWNED])
    assert not any(NOT_RESOLVED in line for line in hints.format_report(report))
    assert report.counts[5] == 0


def test_a_wildcard_import_makes_a_plain_name_not_resolved_but_not_a_literal(saved_repo):
    source = ("FAMILY = 'fam'\nfrom pkg.extras import *\n\ndef t(owner_payload_example):\n"
              "    owner_payload_example(FAMILY, 'one', {})\n")
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]
    assert report.counts[5] == 1
    assert not [h for h in report.hints if h.path.startswith(SAVED)]
    source = ("FAMILY = 'fam'\nfrom pkg.extras import *\n\ndef t(owner_payload_example):\n"
              "    owner_payload_example('fam', 'one', {})\n")
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]


def test_keywords_resolve_both_inputs_next_to_a_starred_expansion(saved_repo):
    source = ("def t(owner_payload_example):\n"
              "    owner_payload_example(*(), family='fam', record_kind='one', payload={})\n")
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]
    source = ("def t(owner_payload_example):\n"
              "    owner_payload_example('fam', *(), record_kind='one', payload={})\n")
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]
    assert report.counts[5] == 1


def test_a_slot_after_a_starred_expansion_or_in_a_double_star_is_not_resolved(saved_repo):
    source = "def t(owner_payload_example):\n    owner_payload_example(*(), 'fam', 'one', {})\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]
    source = "def t(owner_payload_example):\n    owner_payload_example('fam', *(), 'one', {})\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert _saved_only(lines) == FAMILY_ROWS and _not_resolved(lines) == []
    source = "def t(owner_payload_example):\n    owner_payload_example('fam', **{'record_kind': 'one'})\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert _saved_only(lines) == FAMILY_ROWS and _not_resolved(lines) == []
    source = "def t(owner_payload_example):\n    owner_payload_example(**{'family': 'fam'}, record_kind='one')\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]


def test_a_slot_given_by_a_keyword_and_by_the_positional_prefix_is_not_resolved(saved_repo):
    source = "def t(owner_payload_example):\n    owner_payload_example('fam', family='other', record_kind='one')\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)]
    source = "def t(owner_payload_example):\n    owner_payload_example('fam', 'one', record_kind='two')\n"
    _, lines = _rule_5_rows(saved_repo, source)
    assert _saved_only(lines) == FAMILY_ROWS and _not_resolved(lines) == []


def test_two_unresolved_calls_on_one_line_give_two_rows_and_a_count_of_two(saved_repo):
    source = "def t(owner_payload_example, f):\n    owner_payload_example(f, 'one', {}); owner_payload_example(f, 'two', {})\n"
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [_at(source)] * 2
    assert report.counts[5] == 2
    assert "# rule 5 (saved example): 2" in hints.format_report(report)


def test_a_fixture_name_that_python_normalizes_is_read(saved_repo):
    source = ("def t(ｏwner_payload_example):\n    ｏwner_payload_example('fam', 'one', {})\n")
    assert "owner_payload_example" not in source
    report, lines = _rule_5_rows(saved_repo, source)
    assert lines == [f"{SAVED}/fam/one.json\t{SAVED_LABEL}"]
    assert report.counts[5] == 1


def test_a_listed_test_file_with_a_byte_order_mark_keeps_its_rule_5_row(tmp_path, capsys):
    script = _load_script()
    source = (f"# {OWNED}\n\n"
              "def test_a(owner_payload_example):\n"
              "    owner_payload_example('fam', 'one', {})\n")
    results = {}
    for name, prefix in (("plain", b""), ("bom", b"\xef\xbb\xbf")):
        root = tmp_path / name
        _write(root / ".git" / "config", "")
        _write(root / OWNED, "def build():\n    return 1\n")
        _write(root / SAVED / "fam" / "one.json", "{}\n")
        target = root / "tests" / "test_lit.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(prefix + source.encode("utf-8"))
        assert script.main(["--root", str(root), "--owned", OWNED]) == 0
        results[name] = capsys.readouterr().out.splitlines()
    assert results["bom"] == results["plain"]
    assert "tests/test_lit.py\trule 3 (names owned path)" in results["bom"]
    assert f"{SAVED}/fam/one.json\t{SAVED_LABEL}" in results["bom"]
    assert "# rule 5 (saved example): 1" in results["bom"]


# Card 3, rule 6: each whole-answer comparison (== or != beside a dict display, a set display, or a
# call of the plain name set or frozenset) in the test files that rule 5 reads gives one row.
RULE_6 = "rule 6 (whole-answer comparison)"
WHOLE = "tests/test_whole.py"
WHOLE_HEAD = ("import hermes_cli.widget\n\n"
              "def _pin(owner_payload_example):\n"
              "    owner_payload_example('fam', 'one', {})\n\n")
FORMS = ["{'a': 1}", "{1, 2}", "set(x)", "frozenset(x)"]


def _six(saved_repo, source: str, name: str = "test_whole.py", head: str = WHOLE_HEAD, owned=(OWNED,)):
    """Write one listed test file that rule 5 reads; return the report, its rule 6 lines and the
    rows expected for the source lines that end with ``# hit``."""
    text = head + source
    _write(saved_repo / "tests" / name, text)
    report = hints.find_hints(saved_repo, list(owned))
    rows = [line for line in hints.format_report(report) if RULE_6 in line and not line.startswith("#")]
    expected = [f"tests/{name}\t{RULE_6}: line {n}" for n, t in enumerate(text.split("\n"), 1)
                if t.rstrip().endswith("# hit")]
    return report, rows, expected


def _six_hints(report) -> list:
    return [h for h in report.hints if 6 in h.rules]


def test_rule_6_is_named_in_rule_names_and_has_its_count_line_before_rule_8():
    assert hints.RULE_NAMES[6] == "whole-answer comparison"
    assert list(hints.RULE_NAMES) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    report = hints.Report((), {rule: 0 for rule in hints.RULE_NAMES})
    assert hints.format_report(report)[-5] == "# rule 6 (whole-answer comparison): 0"


@pytest.mark.parametrize("op", ["==", "!="])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("form", FORMS)
def test_each_form_on_either_side_with_either_operator_gives_one_row_with_its_line(saved_repo, form, side, op):
    expr = f"x {op} {form}" if side == "right" else f"{form} {op} x"
    report, rows, expected = _six(saved_repo, f"def test_a(x):\n    assert {expr}  # hit\n")
    assert len(expected) == 1 and rows == expected
    assert report.counts[6] == 1
    assert [h.rules for h in report.hints if h.path == WHOLE and h.rules != (10,)] == [(1,), (6,)]


@pytest.mark.parametrize("expr", [
    "1 < x == {'a': 1}",
    "x == y < 3 != frozenset(z)",
    "{1, 2} == x < y",
    "set(y) != x < 3 < z",
])
def test_a_chained_comparison_with_one_counted_operator_gives_one_row(saved_repo, expr):
    report, rows, expected = _six(saved_repo, f"def test_a(x, y, z):\n    assert {expr}  # hit\n")
    assert len(rows) == 1 and rows == expected
    assert report.counts[6] == 1


def test_a_chained_comparison_with_two_counted_operators_is_still_one_node_and_one_row(saved_repo):
    report, rows, expected = _six(saved_repo, "def test_a(x, y):\n    assert {1} == x != {2}  # hit\n")
    assert rows == expected and len(rows) == 1 and report.counts[6] == 1


NOT_COUNTED = {
    "name bound to a dict": "A = {'a': 1}\n\ndef test_a(x):\n    assert x == A\n",
    "name bound to a set": "A = {1, 2}\n\ndef test_a(x):\n    assert A != x\n",
    "name bound to a frozenset call": "A = frozenset([1])\n\ndef test_a(x):\n    assert x == A\n",
    "dict comprehension": "def test_a(x, y):\n    assert x == {k: 1 for k in y}\n",
    "set comprehension": "def test_a(x, y):\n    assert {k for k in y} != x\n",
    "list comprehension": "def test_a(x, y):\n    assert x == [k for k in y]\n",
    "generator expression": "def test_a(x, y):\n    assert x == (k for k in y)\n",
    "list": "def test_a(x):\n    assert x == [1, 2]\n",
    "empty list": "def test_a(x):\n    assert [] != x\n",
    "tuple": "def test_a(x):\n    assert x == (1, 2)\n",
    "empty tuple": "def test_a(x):\n    assert x != ()\n",
    "call of dict": "def test_a(x):\n    assert x == dict(a=1)\n",
    "call through builtins.set": "import builtins\n\ndef test_a(x, y):\n    assert x == builtins.set(y)\n",
    "call through an attribute frozenset": "def test_a(x, y, b):\n    assert b.frozenset(y) != x\n",
    "call of a call of set": "def test_a(x, y, z):\n    assert x == set(y)(z)\n",
    "call on a dict display": "def test_a(x):\n    assert x == {'a': 1}.get('a')\n",
    "other names": "def test_a(x, y):\n    assert x == Set(y) and x == sorted(y) and x == list(y)\n",
    "subscript and attribute": "def test_a(x, y):\n    assert x == y['a'] and x != y.items\n",
    "a display that is no operand of a comparison": (
        "def test_a(x, f):\n    y = {'a': 1}\n    f(x, {1}, set(x))\n    assert x\n    return {1} | set(x)\n"),
    "comparison of two plain operands": "def test_a(x, y):\n    assert x == y != 3\n",
    "empty file body": "",
}


@pytest.mark.parametrize("case", list(NOT_COUNTED))
def test_a_form_that_the_closed_list_does_not_hold_gives_no_row(saved_repo, case):
    report, rows, _ = _six(saved_repo, NOT_COUNTED[case])
    assert rows == [] and _six_hints(report) == []
    assert report.counts[6] == 0
    assert any(h.path == WHOLE for h in report.hints)


@pytest.mark.parametrize("expr", [
    "{'a': 1} < x", "x < {'a': 1}", "{'a': 1} > x", "x <= {'a': 1}",
    "x in {'a': 1}", "x not in {'a': 1}", "x in {1, 2}", "x in set(y)",
    "x is {}", "x is not {'a': 1}", "{} is x", "x is set(y)", "x is not frozenset(y)",
    "{1} <= x", "x >= frozenset(y)",
    "{'a': 1} < x == y", "x == y in {1}", "x != y is {}", "x == y < set(z)", "y is {} is z",
])
def test_a_display_beside_another_operator_gives_no_row_even_in_a_chain(saved_repo, expr):
    report, rows, _ = _six(saved_repo, f"def test_a(x, y, z):\n    assert {expr}\n")
    assert rows == [] and report.counts[6] == 0


def test_a_comparison_at_any_depth_gives_one_row_each(saved_repo):
    source = (
        "import pytest\n\n"
        "class TestA:\n"
        "    def test_a(self, x, y):\n"
        "        def inner():\n"
        "            return x == {'a': 1}  # hit\n"
        "        assert [v for v in y if v != set(x)]  # hit\n"
        "        assert {k: v == frozenset(y) for k, v in x.items()}  # hit\n"
        "        assert (lambda: x == {1})()  # hit\n"
        "        with pytest.raises(ValueError, match=str(x != {2})):  # hit\n"
        "            pass\n"
        "        assert inner(), x == {3}  # hit\n"
        "\n"
        "@pytest.mark.parametrize('v', [{1} == {1}])  # hit\n"
        "def test_b(v, w=({} == {})):  # hit\n"
        "    assert v\n"
        "\n"
        "async def test_c(x):\n"
        "    async with x as y:\n"
        "        assert y != {4}  # hit\n"
        "\n"
        "assert f'{set() == 1}'  # hit\n"
        "TOP = 3 == set()  # hit\n"
    )
    report, rows, expected = _six(saved_repo, source)
    assert len(expected) == 11 and rows == expected
    assert report.counts[6] == 11


def test_nested_and_same_line_comparisons_give_one_row_per_node(saved_repo):
    head_lines = WHOLE_HEAD.count("\n")
    source = ("def test_a(x, f):\n"
              "    assert f(x == {1}) == {2}\n"
              "    assert x == {1}; assert x != {2}\n")
    report, rows, _ = _six(saved_repo, source)
    first, second = head_lines + 2, head_lines + 3
    assert rows == [f"{WHOLE}\t{RULE_6}: line {first}"] * 2 + [f"{WHOLE}\t{RULE_6}: line {second}"] * 2
    assert report.counts[6] == 4


def test_a_row_of_rule_6_has_the_shape_of_the_rule_5_row_that_holds_a_line(saved_repo):
    source = ("def test_a(x, family, owner_payload_example):\n"
              "    owner_payload_example(family, 'one', {})\n"
              "    assert x == {'a': 1}\n")
    report, _, _ = _six(saved_repo, source)
    base = WHOLE_HEAD.count("\n")
    assert [(h.path, h.rules) for h in report.hints if h.path == WHOLE and h.rules != (10,)] == [(WHOLE, (1,)), (WHOLE, (5,)), (WHOLE, (6,))]
    five, six = [h for h in report.hints if h.path == WHOLE and h.rules != (10,)][1:]
    assert five == hints.Hint(WHOLE, (5,), unresolved_line=base + 2)
    assert six == hints.Hint(WHOLE, (6,), unresolved_line=base + 3)
    assert (six.keys, six.imports_pinning_test, six.every_example) == (five.keys, five.imports_pinning_test, five.every_example)
    lines = [line for line in hints.format_report(report) if line.startswith(WHOLE) and "\trule 10 (" not in line]
    assert lines == [
        f"{WHOLE}\trule 1 (test imports owned module)",
        f"{WHOLE}\t{NOT_RESOLVED}: line {base + 2}",
        f"{WHOLE}\t{RULE_6}: line {base + 3}",
    ]


def test_rules_1_to_5_keep_their_rows_labels_and_counts_when_a_file_also_has_rule_6_rows(saved_repo):
    plain = ("def test_a(x, family, owner_payload_example):\n"
             "    owner_payload_example(family, 'one', {})\n"
             "    owner_payload_example('other', 'three', {})\n")
    before, _, _ = _six(saved_repo, plain)
    lines_before = hints.format_report(before)
    after, rows, expected = _six(saved_repo, plain + "    assert x == {'a': 1}  # hit\n    assert x != set()  # hit\n")
    lines_after = hints.format_report(after)
    assert len(rows) == 2 and rows == expected
    assert [h for h in after.hints if 6 not in h.rules] == list(before.hints)
    assert [line for line in lines_after if RULE_6 not in line and not line.startswith("# rule 6")] == [
        line for line in lines_before if not line.startswith("# rule 6")]
    assert {k: v for k, v in after.counts.items() if k != 6} == {k: v for k, v in before.counts.items() if k != 6}
    assert before.counts[6] == 0 and after.counts[6] == 2
    unresolved = f"{WHOLE}\t{NOT_RESOLVED}: line {WHOLE_HEAD.count(chr(10)) + 2}"
    assert lines_after.index(unresolved) < lines_after.index(rows[0]) < lines_after.index(rows[1])


def test_a_test_file_with_a_syntax_error_gives_no_rule_6_row_and_rules_1_to_5_are_as_before(saved_repo):
    good = ("def test_good(x):\n    assert x == {'a': 1}  # hit\n")
    broken = (f"# {OWNED}\nimport hermes_cli.widget\n\ndef test_bad(x, owner_payload_example):\n"
              "    owner_payload_example('fam', 'one', {})\n    assert x == {'a': 1}\n    assert (\n")
    with pytest.raises(SyntaxError):
        compile(broken, "<case>", "exec")
    _write(saved_repo / "tests" / "test_broken.py", broken)
    report, rows, expected = _six(saved_repo, good)
    assert rows == expected and len(rows) == 1 and report.counts[6] == 1
    assert [h.rules for h in report.hints if h.path == "tests/test_broken.py" and h.rules != (10,)] == [(3,)]
    assert report.counts == {1: 1, 2: 0, 3: 1, 4: 0, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0, 10: 2}
    only_broken = hints.find_hints(saved_repo, [OWNED, WHOLE])
    assert [h for h in only_broken.hints if 6 in h.rules] == []
    assert only_broken.counts == {1: 0, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 2}
    assert "# rule 6 (whole-answer comparison): 0" in hints.format_report(only_broken)


def test_a_file_with_a_nul_byte_gives_no_rule_6_row_and_does_not_stop_the_search(saved_repo):
    body = "def test_a(x):\n    assert x == {'a': 1}\n"
    probe = hints.BINARY_PROBE_BYTES
    late = WHOLE_HEAD + "# " + "x" * probe + "\n" + body + "# nul \0 here\n"
    _write(saved_repo / "tests" / "test_late_nul.py", late)
    early = WHOLE_HEAD + body + "# nul \0 here\n"
    _write(saved_repo / "tests" / "test_early_nul.py", early)
    report, rows, expected = _six(saved_repo, "def test_ok(x):\n    assert x == set()  # hit\n")
    assert rows == expected and len(rows) == 1
    assert report.counts[6] == 1
    assert not [h for h in report.hints if h.path in ("tests/test_late_nul.py", "tests/test_early_nul.py") and 6 in h.rules]


def test_multibyte_text_keeps_the_line_of_the_row(saved_repo):
    source = ("# 日本語のコメント ключ ✓\n"
              "def test_a(x):\n"
              "    label = '値 ключ 🚀'; assert x == {'ключ': '値'}  # hit\n"
              "    assert x != {'🚀'}  # hit\n")
    report, rows, expected = _six(saved_repo, source)
    assert len(expected) == 2 and rows == expected and report.counts[6] == 2


def test_a_listed_test_file_with_no_comparison_has_a_zero_count_and_no_row(saved_repo):
    report, rows, _ = _six(saved_repo, "def test_a(x):\n    assert x\n")
    assert rows == [] and report.counts[6] == 0
    assert "# rule 6 (whole-answer comparison): 0" in hints.format_report(report)
    empty = hints.find_hints(saved_repo, [OWNED, WHOLE])
    assert empty.counts[6] == 0 and not [h for h in empty.hints if 6 in h.rules]


def test_a_listed_test_file_with_a_byte_order_mark_gets_the_same_rule_6_rows(tmp_path):
    source = f"# {OWNED}\n" + WHOLE_HEAD + "def test_a(x):\n    assert x == {'a': 1}\n    assert x != set()\n"
    results = {}
    for name, prefix in (("plain", b""), ("bom", b"\xef\xbb\xbf")):
        root = tmp_path / name
        _write(root / ".git" / "config", "")
        _write(root / OWNED, "def build():\n    return 1\n")
        _write(root / SAVED / "fam" / "one.json", "{}\n")
        target = root / "tests" / "test_whole.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(prefix + source.encode("utf-8"))
        report = hints.find_hints(root, [OWNED])
        results[name] = ([h for h in report.hints if 6 in h.rules], report.counts[6])
    assert results["bom"] == results["plain"]
    assert len(results["bom"][0]) == 2 and results["bom"][1] == 2


def test_rule_6_reads_only_the_test_files_that_rule_5_reads(saved_repo):
    compare = "def test_a(x):\n    assert x == {'a': 1}\n"
    call = "def _pin(o):\n    o.owner_payload_example('fam', 'one', {})\n"
    read = "import hermes_cli.widget\n" + call + compare
    # Read (every listed test file, whether or not it calls owner_payload_example): a listed test
    # file with and without the call, and a helper row.
    _write(saved_repo / "tests" / "test_read.py", read)
    _write(saved_repo / "tests" / "a.py", "import hermes_cli.widget\n")
    _write(saved_repo / "tests" / "test_pin_a.py", "import tests.a\n")
    _write(saved_repo / "tests" / "test_helper.py", "from tests.a import helper\n" + call + compare)
    # Not read: not listed; not under tests/; owned by the card.
    _write(saved_repo / "tests" / "test_no_call.py", "import hermes_cli.widget\n" + compare)
    _write(saved_repo / "tests" / "test_unlisted.py", call + compare)
    _write(saved_repo / "lib" / "reader.py", "from hermes_cli.widget import build\n" + call + compare)
    _write(saved_repo / "tests" / "test_owned.py", read)
    report = hints.find_hints(saved_repo, [OWNED, "tests/test_owned.py"])
    assert sorted({h.path for h in report.hints if 6 in h.rules}) == [
        "tests/test_helper.py", "tests/test_no_call.py", "tests/test_read.py"]
    assert report.counts[6] == 3
    assert not [h for h in report.hints if 5 in h.rules and h.unresolved_line]
    assert _lines(report)[f"{SAVED}/fam/one.json"] == SAVED_LABEL


def test_the_count_line_of_rule_6_equals_the_number_of_its_rows(saved_repo, capsys):
    _write(saved_repo / "tests" / "test_other.py",
           "import hermes_cli.widget\n\ndef t(o, x):\n    o.owner_payload_example('fam', 'one', {})\n"
           "    assert x == frozenset()\n")
    report, rows, expected = _six(saved_repo, (
        "def test_a(x):\n    assert x == {'a': 1}  # hit\n    assert x != {2}  # hit\n    assert x == set(x)  # hit\n"))
    assert rows[1:] == expected and len(rows) == 4
    out = hints.format_report(report)
    all_rows = [line for line in out if RULE_6 in line and not line.startswith("#")]
    assert len(all_rows) == 4 == report.counts[6] == len(_six_hints(report))
    assert [line for line in out if line.startswith("# rule 6")] == ["# rule 6 (whole-answer comparison): 4"]
    assert out[-5] == "# rule 6 (whole-answer comparison): 4"
    assert report.counts == {1: 2, 2: 0, 3: 0, 4: 0, 5: 2, 6: 4, 7: 0, 8: 0, 9: 0, 10: 2}
    # The reader prints the same lines.
    script = _load_script()
    assert script.main(["--root", str(saved_repo), "--owned", OWNED]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == out


def test_the_search_runs_and_imports_no_test_file_that_it_reads_for_rule_6(saved_repo, tmp_path):
    marker = tmp_path / "ran.txt"
    source = (f"open({str(marker)!r}, 'w').write('ran')\nimport no_such_module_for_rule_6\nraise SystemExit(3)\n"
              "def test_a(x):\n    assert x == {'a': 1}  # hit\n")
    _write(saved_repo / "tests" / "test_whole.py", WHOLE_HEAD + source)
    snapshot, before = _snapshot(saved_repo), set(sys.modules)
    report = hints.find_hints(saved_repo, [OWNED])
    assert report.counts[6] == 1
    assert not marker.exists()
    assert not [m for m in set(sys.modules) - before if "test_whole" in m or "no_such_module_for_rule_6" in m]
    assert _snapshot(saved_repo) == snapshot


def test_the_rule_6_rows_of_a_helper_row_come_after_its_helper_row_and_rule_5_rows_stay_put(saved_repo):
    _write(saved_repo / "tests" / "a.py", "import hermes_cli.widget\n")
    _write(saved_repo / "tests" / "test_pin_a.py", "import tests.a\n")
    _write(saved_repo / "tests" / "b.py",
           "from tests.a import helper\n\ndef t(o, f, x):\n    o.owner_payload_example(f, 'one', {})\n"
           "    assert x == {1}\n")
    report = hints.find_hints(saved_repo, [OWNED])
    own = [line for line in hints.format_report(report) if line.startswith("tests/b.py")]
    assert own == [
        f"tests/b.py\t{NOT_RESOLVED}: line 4",
        f"tests/b.py\t{HELPER_LABEL}",
        f"tests/b.py\t{RULE_6}: line 5",
    ]
    assert report.counts[6] == 1


# Card 4, rule 7: each call of a named function (``--symbol NAME``): the plain name ``NAME(...)`` or
# an attribute that ends in ``NAME`` (``x.NAME(...)``). A closed list; no name is resolved.
RULE_7 = "rule 7 (calls a named function"
COUNT_7 = "# rule 7 (calls a named function): "
SYM = "target_fn"


@pytest.fixture
def calls_repo(tmp_path):
    root = tmp_path / "calls_repo"
    _write(root / ".git" / "config", "")
    _write(root / "hermes_cli" / "__init__.py", "")
    _write(root / OWNED, "def build():\n    return 1\n")
    return root


def _src(text: str, symbol: str = SYM) -> str:
    return text.replace("NAME", symbol)


def _row_line(path: str, symbol: str, line: int) -> str:
    return f"{path}\t{RULE_7}: {symbol}): line {line}"


def _expected_rows(path: str, source: str, symbol: str = SYM) -> list[str]:
    """One row per ``# hit`` line, two for ``# hit x2``."""
    rows = []
    for number, line in enumerate(source.splitlines(), 1):
        times = 2 if "# hit x2" in line else 1 if "# hit" in line else 0
        rows.extend([_row_line(path, symbol, number)] * times)
    return rows


def _call_rows(report) -> list[str]:
    return [line for line in hints.format_report(report) if f"{RULE_7}: " in line and not line.startswith("#")]


def _count_7(report) -> str:
    return next(line for line in hints.format_report(report) if line.startswith("# rule 7"))


def _without_rule_7(lines: list[str]) -> list[str]:
    return [line for line in lines if f"{RULE_7}: " not in line and not line.startswith("# rule 7")]


def _calls(root, source: str, *, path: str = "lib/mod.py", symbols=(SYM,), owned=(OWNED,), raw: bytes | None = None):
    target = root / path
    if raw is None:
        _write(target, source)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return hints.find_hints(root, list(owned), symbols=list(symbols))


def test_rule_7_is_named_and_has_its_count_line_before_rule_8():
    assert hints.RULE_NAMES[7] == "calls a named function"
    report = hints.Report((), {rule: 0 for rule in hints.RULE_NAMES})
    assert hints.format_report(report)[-4] == COUNT_7 + "0"


@pytest.mark.parametrize("path", ["tests/test_calls.py", "lib/mod.py"])
def test_a_plain_call_and_two_attribute_calls_give_one_row_each_with_their_line(calls_repo, path):
    source = _src("import os\n\nNAME(1)  # hit\nmod.NAME(2)  # hit\nobj.part.NAME(3)  # hit\n"
                  "other(4)\nmod.other(5)\nNAME_2(6)\nxNAME(7)\nobj.NAME_2(8)\n")
    report = _calls(calls_repo, source, path=path)
    assert _call_rows(report) == _expected_rows(path, source) and len(_call_rows(report)) == 3
    assert report.counts[7] == 3 and _count_7(report) == COUNT_7 + "3"
    assert _paths(report) == [path, path, path]
    assert all(h.rules == (7,) for h in report.hints if h.rules != (10,))


def test_a_call_in_a_nested_function_a_class_a_lambda_and_a_comprehension_gives_a_row(calls_repo):
    source = _src(
        "def outer():\n"
        "    def inner():\n"
        "        NAME(1)  # hit\n"
        "    class K:\n"
        "        attr = mod.NAME(2)  # hit\n"
        "        def m(self):\n"
        "            return self.NAME(3)  # hit\n"
        "    return lambda: NAME(4)  # hit\n"
        "values = [NAME(i) for i in items]  # hit\n"
        "pairs = {k: obj.NAME(v) for k, v in d}  # hit\n"
        "gen = (x for x in NAME(5))  # hit\n"
        "if cond(NAME(6)):  # hit\n"
        "    pass\n"
        "async def coro():\n"
        "    return await NAME(7)  # hit\n"
        "text = f'{NAME(8)}'  # hit\n")
    report = _calls(calls_repo, source)
    assert _call_rows(report) == _expected_rows("lib/mod.py", source) and report.counts[7] == 10


NOT_CALLS = {
    "import alias": "from m import NAME as other\nother(1)\n",
    "variable holding the function": "f = NAME\nf(1)\n",
    "name passed as an argument": "map(NAME, items)\n",
    "decorator without parentheses": "@NAME\ndef f():\n    pass\n",
    "attribute decorator without parentheses": "@mod.NAME\ndef f():\n    pass\n",
    "getattr": "getattr(obj, 'NAME')()\n",
    "definition": "def NAME():\n    pass\n",
    "class definition": "class NAME:\n    pass\n",
    "import": "import NAME\nfrom m import NAME\n",
    "attribute without a call": "x = obj.NAME\ny = obj.part.NAME\n",
    "string": "s = 'NAME(1)'\nt = \"mod.NAME(2)\"\n",
    "docstring": "def f():\n    '''Calls NAME(1) and mod.NAME(2).'''\n",
    "comment": "# NAME(1)\nx = 1  # mod.NAME(2)\n",
    "subscript function": "NAME[0](1)\nobj.NAME[0](2)\n",
    "boolean function": "(NAME or other)(1)\n",
    "attribute of the name": "NAME.attr(1)\n",
    "keyword argument": "f(NAME=1)\n",
    "assignment": "NAME = 1\n",
    "other name": "NAME_2(1)\nxNAME(2)\nobj.NAME_2(3)\n",
}


@pytest.mark.parametrize("source", list(NOT_CALLS.values()), ids=list(NOT_CALLS))
def test_a_form_that_the_closed_list_does_not_hold_gives_no_rule_7_row(calls_repo, source):
    source = _src(source)
    compile(source, "<case>", "exec")
    report = _calls(calls_repo, source)
    assert _call_rows(report) == [] and report.counts[7] == 0 and report.hints == ()
    assert _count_7(report) == COUNT_7 + "0"


@pytest.mark.parametrize("decorator", ["@NAME(1)", "@mod.NAME(1)"])
@pytest.mark.parametrize("target", ["def f():\n    pass\n", "class C:\n    pass\n"])
def test_a_decorator_with_parentheses_is_a_call_and_gives_one_row(calls_repo, decorator, target):
    source = _src("x = 1\n" + decorator + "  # hit\n" + target)
    report = _calls(calls_repo, source)
    assert _call_rows(report) == _expected_rows("lib/mod.py", source) and report.counts[7] == 1


def test_a_call_of_a_call_counts_the_inner_call_only(calls_repo):
    source = _src("NAME(1)(2)  # hit\n")
    report = _calls(calls_repo, source)
    assert _call_rows(report) == _expected_rows("lib/mod.py", source) and report.counts[7] == 1


@pytest.mark.parametrize("line", [
    "NAME(1); NAME(2)  # hit x2",
    "x = NAME(1) + mod.NAME(2)  # hit x2",
    "NAME(NAME(1))  # hit x2",
    "a.NAME(1).NAME(2)  # hit x2",
])
def test_two_calls_on_one_line_give_two_rows(calls_repo, line):
    source = _src("x = 0\n" + line + "\n")
    report = _calls(calls_repo, source)
    assert _call_rows(report) == [_row_line("lib/mod.py", SYM, 2)] * 2 and report.counts[7] == 2


def test_a_call_that_runs_over_several_lines_gives_one_row_with_the_line_of_the_node(calls_repo):
    source = _src("x = 0\nobj.\\\n    NAME(  # hit\n        1,\n        2)\n")
    report = _calls(calls_repo, source)
    assert report.counts[7] == 1
    assert _call_rows(report) == [_row_line("lib/mod.py", SYM, 2)]


def test_a_call_in_an_owned_file_or_owned_folder_gives_no_row(calls_repo):
    _write(calls_repo / "hermes_cli" / "owned_dir" / "inner.py", _src("NAME(1)\nmod.NAME(2)\n"))
    _write(calls_repo / OWNED, _src("def build():\n    return NAME(1)\n"))
    _write(calls_repo / "lib" / "mod.py", _src("NAME(1)  # outside\n"))
    report = hints.find_hints(calls_repo, [OWNED, "hermes_cli/owned_dir"], symbols=[SYM])
    assert _call_rows(report) == [_row_line("lib/mod.py", SYM, 1)] and report.counts[7] == 1
    assert _paths(report) == ["lib/mod.py"]
    whole = hints.find_hints(calls_repo, ["."], symbols=[SYM])
    assert whole.hints == () and whole.counts == {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}


def test_a_file_with_a_syntax_error_gives_no_rule_7_row_and_rules_1_to_6_are_as_before(calls_repo):
    broken = _src(f"# {OWNED}\nimport hermes_cli.widget\nNAME(1)\ndef (:\n")
    with pytest.raises(SyntaxError):
        compile(broken, "<case>", "exec")
    _write(calls_repo / "tests" / "test_broken.py", broken)
    _write(calls_repo / "lib" / "ok.py", _src("NAME(1)  # hit\n"))
    plain = hints.find_hints(calls_repo, [OWNED])
    report = hints.find_hints(calls_repo, [OWNED], symbols=[SYM])
    assert _call_rows(report) == [_row_line("lib/ok.py", SYM, 1)] and report.counts[7] == 1
    assert "tests/test_broken.py" in _paths(plain) and "tests/test_broken.py" in _paths(report)
    assert not [h for h in report.hints if h.path == "tests/test_broken.py" and 7 in h.rules]
    assert _without_rule_7(hints.format_report(report)) == _without_rule_7(hints.format_report(plain))


@pytest.mark.parametrize("path", ["tests/test_bom.py", "lib/mod.py"])
def test_a_file_with_a_leading_byte_order_mark_and_a_call_gives_its_row(calls_repo, path):
    source = _src("x = 0\nNAME(1)  # hit\nmod.NAME(2)  # hit\n")
    with pytest.raises((SyntaxError, ValueError)):
        ast.parse("\ufeff" + source)
    report = _calls(calls_repo, "", path=path, raw=b"\xef\xbb\xbf" + source.encode("utf-8"))
    assert _call_rows(report) == _expected_rows(path, source) and report.counts[7] == 2


def test_a_file_with_a_byte_order_mark_and_a_syntax_error_gives_no_row(calls_repo):
    raw = b"\xef\xbb\xbf" + _src("NAME(1)\ndef (:\n").encode("utf-8")
    report = _calls(calls_repo, "", path="lib/mod.py", raw=raw)
    assert _call_rows(report) == [] and report.counts[7] == 0 and report.hints == ()


def test_a_byte_order_mark_gives_the_same_rule_7_row_and_a_symbol_changes_no_row_of_rules_1_to_6(calls_repo):
    source = f"# {OWNED}\nimport hermes_cli.widget\n\ndef test_a(x):\n    assert x == {{'a': 1}}\n    NAME(1)\n"
    results = {}
    for name, prefix in (("plain", b""), ("bom", b"\xef\xbb\xbf")):
        root = calls_repo.parent / name
        _write(root / ".git" / "config", "")
        _write(root / OWNED, "def build():\n    return 1\n")
        (root / "tests").mkdir()
        (root / "tests" / "test_x.py").write_bytes(prefix + _src(source).encode("utf-8"))
        with_symbol = hints.find_hints(root, [OWNED], symbols=[SYM])
        without = hints.find_hints(root, [OWNED])
        assert _without_rule_7(hints.format_report(with_symbol)) == _without_rule_7(hints.format_report(without))
        results[name] = _call_rows(with_symbol)
    assert results["bom"] == results["plain"] == [_row_line("tests/test_x.py", SYM, 6)]


def test_two_symbols_give_the_rows_of_each_and_a_repeated_symbol_gives_each_row_one_time(calls_repo):
    source = ("alpha_fn(1)  # hit\nbeta_fn(2)\nobj.alpha_fn(3)  # hit\nmod.beta_fn(4)\ngamma_fn(5)\n")
    expected = [_row_line("lib/mod.py", "alpha_fn", 1), _row_line("lib/mod.py", "beta_fn", 2),
                _row_line("lib/mod.py", "alpha_fn", 3), _row_line("lib/mod.py", "beta_fn", 4)]
    once = _calls(calls_repo, source, symbols=["alpha_fn", "beta_fn"])
    assert _call_rows(once) == expected and once.counts[7] == 4
    again = hints.find_hints(calls_repo, [OWNED], symbols=["alpha_fn", "beta_fn", "alpha_fn", "beta_fn"])
    assert _call_rows(again) == expected and again.counts[7] == 4 and again.hints == once.hints
    reverse = hints.find_hints(calls_repo, [OWNED], symbols=["beta_fn", "alpha_fn", "beta_fn"])
    assert _call_rows(reverse) == expected and reverse.counts[7] == 4
    only = hints.find_hints(calls_repo, [OWNED], symbols=["alpha_fn"])
    assert _call_rows(only) == [expected[0], expected[2]] and only.counts[7] == 2


def test_a_symbol_that_is_never_called_gives_no_row_and_the_count_zero(calls_repo):
    report = _calls(calls_repo, _src("NAME(1)\nmod.NAME(2)\n"), symbols=["never_called"])
    assert _call_rows(report) == [] and report.counts[7] == 0 and report.hints == ()
    assert _count_7(report) == COUNT_7 + "0"


def test_an_empty_file_and_an_empty_symbol_list_give_no_row(calls_repo):
    report = _calls(calls_repo, "", symbols=[SYM])
    assert report.hints == () and report.counts[7] == 0
    assert hints.find_hints(calls_repo, [OWNED], symbols=[]).counts[7] == 0
    assert hints.find_hints(calls_repo, [OWNED], symbols=()).counts[7] == 0


REFUSED = ["", "a.b", "1x", "class", "ﬁnd", "None", "a b", " a", "a\n", "a\x00b", "a-b", "a(", "ｆind"]


@pytest.fixture
def no_file_is_read(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a file was read before the symbol was refused")

    monkeypatch.setattr(hints, "_examine", refuse)
    monkeypatch.setattr(hints, "_walk_files", refuse)


@pytest.mark.parametrize("symbol", REFUSED)
@pytest.mark.parametrize("owned", [[OWNED], ["."]])
def test_a_symbol_that_is_not_a_plain_nfkc_name_is_refused_before_a_file_is_read(calls_repo, no_file_is_read, symbol, owned):
    with pytest.raises(ValueError):
        hints.find_hints(calls_repo, owned, symbols=[symbol])
    with pytest.raises(ValueError):
        hints.find_hints(calls_repo, owned, symbols=[SYM, symbol])


@pytest.mark.parametrize("symbol", [s for s in REFUSED if "\x00" not in s])
def test_a_refused_symbol_gives_exit_2_and_nothing_on_standard_output_through_the_script(calls_repo, symbol):
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(calls_repo), "--owned", OWNED, "--symbol", SYM, "--symbol", symbol],
        env={"PATH": os.environ.get("PATH", "")}, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 2 and run.stdout == ""
    assert run.stderr.startswith("kanban-scope-hints:")


def test_the_script_refuses_a_symbol_with_owned_dot_and_prints_nothing(calls_repo, capsys):
    script = _load_script()
    assert script.main(["--root", str(calls_repo), "--owned", ".", "--symbol", "a.b"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "a.b" in captured.err


@pytest.mark.parametrize("symbol", ["größe", "名前", "_", "__x__", "match", "print", "x1"])
def test_a_non_ascii_symbol_in_nfkc_form_and_soft_keywords_are_admitted_and_found(calls_repo, symbol):
    source = f"import os\n{symbol}(1)  # hit\nobj.{symbol}(2)  # hit\n"
    report = _calls(calls_repo, source, symbols=[symbol])
    assert _call_rows(report) == _expected_rows("lib/mod.py", source, symbol) and report.counts[7] == 2


def test_multibyte_text_before_a_call_keeps_the_line_of_the_row(calls_repo):
    source = "# größe 名前 ünï\ns = 'ß名\U0001f600'\n\ngröße(1)  # hit\n"
    report = _calls(calls_repo, source, symbols=["größe"])
    assert _call_rows(report) == [_row_line("lib/mod.py", "größe", 4)]


def test_a_call_written_in_a_compatibility_form_is_found_by_its_nfkc_symbol(calls_repo):
    source = "\ufb01nd(1)\nobj.\ufb01nd(2)\n"
    assert unicodedata.normalize("NFKC", "\ufb01nd") == "find"
    report = _calls(calls_repo, source, symbols=["find"])
    assert _call_rows(report) == [_row_line("lib/mod.py", "find", 1), _row_line("lib/mod.py", "find", 2)]


def test_with_no_symbol_the_output_has_no_rule_7_row_and_the_count_line_zero(calls_repo, capsys):
    _write(calls_repo / "lib" / "mod.py", _src("NAME(1)\nmod.NAME(2)\n"))
    report = hints.find_hints(calls_repo, [OWNED])
    assert report.hints == () and report.counts[7] == 0
    assert hints.format_report(report)[-4] == COUNT_7 + "0"
    assert hints.find_hints(calls_repo, [OWNED], ()).counts[7] == 0
    assert hints.find_hints(calls_repo, [OWNED]) == hints.find_hints(calls_repo, [OWNED], symbols=())
    script = _load_script()
    assert script.main(["--root", str(calls_repo), "--owned", OWNED]) == 0
    out = capsys.readouterr().out.splitlines()
    assert not [line for line in out if f"{RULE_7}: " in line]
    assert out[-4] == COUNT_7 + "0"


def _everything_repo(root: Path) -> None:
    _write(root / ".git" / "config", f"[x]\n\tpath = {OWNED}\n\tkey = '{KEY}'\n")
    _write(root / "hermes_cli" / "__init__.py", "")
    _write(root / OWNED, f"def build():\n    return '{KEY}'\n")
    _write(root / SAVED / "fam" / "one.json", "{}\n")
    _write(root / SAVED / "fam" / "two.json", "{}\n")
    _write(root / "hermes_cli" / "reader.py", _src("from hermes_cli.widget import build\nNAME(1)\n"))
    _write(root / "scripts" / "tool.py", _src(f"from hermes_cli.widget import build\nP = '{OWNED}'\nobj.NAME(2)\n"))
    _write(root / "tests" / "test_pin.py", _src(
        f"import hermes_cli.widget\n\ndef test_a(owner_payload_example, f, x):\n"
        f"    owner_payload_example('fam', 'one', {{}})\n    owner_payload_example(f, 'one', {{}})\n"
        f"    assert x == {{'a': 1}}\n    assert x != set()\n    NAME(3)\n    assert x == '{KEY}'\n"))
    _write(root / "tests" / "a.py", "import hermes_cli.widget\n")
    _write(root / "tests" / "test_pin_a.py", "import tests.a\n")
    _write(root / "tests" / "b.py", _src("from tests.a import helper\nmod.NAME(4)\n"))
    _write(root / "docs" / "notes.md", f"See `{OWNED}`; NAME(5) '{KEY}'.\n")
    _write(root / "lib" / "only_calls.py", _src("def f(o, x):\n    o.owner_payload_example('fam', 'one', {})\n"
                                               "    assert x == {1}\n    return NAME(6)\n"))


def test_rules_1_to_6_keep_their_rows_labels_and_counts_with_a_symbol_and_without(tmp_path):
    root = tmp_path / "all"
    _everything_repo(root)
    plain = hints.find_hints(root, [OWNED], [KEY])
    with_symbol = hints.find_hints(root, [OWNED], [KEY], symbols=[SYM])
    assert plain.counts[7] == 0 and with_symbol.counts[7] == 5
    assert {k: v for k, v in with_symbol.counts.items() if k != 7} == {k: v for k, v in plain.counts.items() if k != 7}
    assert _without_rule_7(hints.format_report(with_symbol)) == _without_rule_7(hints.format_report(plain))
    assert [h for h in with_symbol.hints if h.rules != (7,)] == list(plain.hints)
    assert plain.counts[5] >= 2 and plain.counts[6] >= 2
    with_two = hints.find_hints(root, [OWNED], [KEY], symbols=[SYM, "other_name"])
    assert _without_rule_7(hints.format_report(with_two)) == _without_rule_7(hints.format_report(plain))


CALLER_ONLY = "tests/test_only_calls.py"
CALLER_ONLY_BODY = ("def test_a(owner_payload_example, x):\n"
                    "    owner_payload_example('fam', 'one', {})\n"
                    "    assert x == {1}\n"
                    "    NAME(1)\n")
COUNT_LINES_0 = [f"# rule {n} ({hints.RULE_NAMES[n]}): 0" for n in range(1, 7)]


def _caller_only_repo(root: Path, head: str) -> None:
    _write(root / ".git" / "config", "")
    _write(root / "hermes_cli" / "__init__.py", "")
    _write(root / OWNED, "def build():\n    return 1\n")
    _write(root / SAVED / "fam" / "one.json", "{}\n")
    _write(root / CALLER_ONLY, head + _src(CALLER_ONLY_BODY))


def test_a_file_that_only_rule_7_names_is_not_a_listed_file_for_rules_5_and_6(tmp_path):
    root = tmp_path / "only"
    _caller_only_repo(root, "")
    report = hints.find_hints(root, [OWNED], symbols=[SYM])
    assert hints.format_report(report) == [
        _row_line(CALLER_ONLY, SYM, 4), f"{CALLER_ONLY}\t{LANES_LINUX}",
        *COUNT_LINES_0, COUNT_7 + "1", COUNT_8 + "0", COUNT_9 + "0", COUNT_10 + "1"]
    assert hints.format_report(hints.find_hints(root, [OWNED])) == [
        *COUNT_LINES_0, COUNT_7 + "0", COUNT_8 + "0", COUNT_9 + "0", COUNT_10 + "0"]


def test_the_same_test_file_listed_by_rule_3_gets_its_rule_5_and_6_rows_and_then_its_rule_7_row(tmp_path):
    root = tmp_path / "listed"
    _caller_only_repo(root, f"P = '{OWNED}'\n")
    report = hints.find_hints(root, [OWNED], symbols=[SYM])
    assert hints.format_report(report) == [
        f"{SAVED}/fam/one.json\t{SAVED_LABEL}",
        f"{CALLER_ONLY}\trule 3 (names owned path)",
        f"{CALLER_ONLY}\t{RULE_6}: line 4",
        _row_line(CALLER_ONLY, SYM, 5),
        f"{CALLER_ONLY}\t{LANES_LINUX}",
        *[f"# rule {n} ({hints.RULE_NAMES[n]}): {1 if n in (3, 5, 6) else 0}" for n in range(1, 7)],
        COUNT_7 + "1",
        COUNT_8 + "0",
        COUNT_9 + "0",
        COUNT_10 + "1",
    ]


def test_the_rows_of_rule_7_of_a_file_come_after_each_other_row_of_that_file_in_node_order(tmp_path):
    root = tmp_path / "all"
    _everything_repo(root)
    _write(root / "tests" / "b.py", _src(
        "from tests.a import helper\nNAME(0)\n\ndef t(o, f, x):\n    o.owner_payload_example(f, 'one', {})\n"
        "    assert x == {1}\n    NAME(1); NAME(2)\n    return NAME(3)\n"))
    report = hints.find_hints(root, [OWNED], symbols=[SYM])
    own = [line for line in hints.format_report(report) if line.startswith("tests/b.py")]
    assert own == [
        f"tests/b.py\t{NOT_RESOLVED}: line 5",
        f"tests/b.py\t{HELPER_LABEL}",
        f"tests/b.py\t{RULE_6}: line 6",
        _row_line("tests/b.py", SYM, 2),
        _row_line("tests/b.py", SYM, 7),
        _row_line("tests/b.py", SYM, 7),
        _row_line("tests/b.py", SYM, 8),
    ]
    lines = [line for line in hints.format_report(report) if line.startswith(("tests/test_pin.py", "scripts/tool.py"))]
    pin = [line for line in lines if line.startswith("tests/test_pin.py") and "\trule 10 (check lanes" not in line]
    assert pin[-1].startswith("tests/test_pin.py\trule 7") and all("rule 7" not in line for line in pin[:-1])
    tool = [line for line in lines if line.startswith("scripts/tool.py")]
    assert tool[0] == f"scripts/tool.py\trule 2 (imports name from owned module); rule 3 (names owned path)"
    assert tool[1] == _row_line("scripts/tool.py", SYM, 3) and len(tool) == 2


def test_rows_of_distinct_symbols_on_one_line_come_in_source_column_order_through_the_report_and_the_script(calls_repo, capsys):
    _write(calls_repo / "lib" / "mod.py", "outer(inner()); last()\nlast(outer(inner()))\n")
    expected = [_row_line("lib/mod.py", name, line) for line, name in
                [(1, "outer"), (1, "inner"), (1, "last"), (2, "last"), (2, "outer"), (2, "inner")]]
    report = hints.find_hints(calls_repo, [OWNED], symbols=["last", "inner", "outer"])
    assert _call_rows(report) == expected and report.counts[7] == 6
    script = _load_script()
    args = ["--root", str(calls_repo), "--owned", OWNED, "--symbol", "outer", "--symbol", "inner", "--symbol", "last"]
    assert script.main(args) == 0
    assert capsys.readouterr().out.splitlines()[:6] == expected


def test_a_row_of_rule_7_has_its_symbol_and_line(calls_repo):
    report = _calls(calls_repo, _src("x = 1\nNAME(1)\n"))
    assert report.hints == (hints.Hint("lib/mod.py", (7,), symbol=SYM, unresolved_line=2),)


def test_the_count_line_of_rule_7_equals_the_number_of_its_rows(tmp_path, capsys):
    root = tmp_path / "all"
    _everything_repo(root)
    report = hints.find_hints(root, [OWNED], symbols=[SYM])
    rows = [h for h in report.hints if 7 in h.rules]
    assert len(rows) == report.counts[7] == len(_call_rows(report)) == 5
    assert [line for line in hints.format_report(report) if line.startswith("# rule 7")] == [COUNT_7 + "5"]
    script = _load_script()
    assert script.main(["--root", str(root), "--owned", OWNED, "--symbol", SYM]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == hints.format_report(report) and printed[-4] == COUNT_7 + "5"
    assert script.main(["--root", str(root), "--owned", OWNED, "--symbol", SYM, "--symbol", "other_name", "--symbol", SYM]) == 0
    assert capsys.readouterr().out.splitlines() == printed


def test_rule_7_reads_only_the_python_files_that_the_scan_reads(calls_repo, tmp_path):
    _write(calls_repo / "scripts" / "run.sh", _src("NAME(1)\n"))
    _write(calls_repo / "lib" / "stub.pyi", _src("NAME(1)\n"))
    _write(calls_repo / "docs" / "notes.md", _src("NAME(1)\n"))
    _write(calls_repo / "node_modules" / "dep.py", _src("NAME(1)\n"))
    _write(calls_repo / "venv" / "dep.py", _src("NAME(1)\n"))
    _write(tmp_path / "outside" / "out.py", _src("NAME(1)\n"))
    (calls_repo / "lib" / "link.py").parent.mkdir(exist_ok=True)
    (calls_repo / "lib" / "link.py").symlink_to(tmp_path / "outside" / "out.py")
    (calls_repo / "lib" / "dangling.py").symlink_to(tmp_path / "outside" / "missing.py")
    _write(calls_repo / "lib" / "real.py", _src("NAME(1)\n"))
    report = hints.find_hints(calls_repo, [OWNED], symbols=[SYM])
    assert _call_rows(report) == [_row_line("lib/real.py", SYM, 1)] and report.counts[7] == 1


def test_a_binary_file_with_a_nul_byte_and_a_file_that_is_not_utf_8_give_no_row(calls_repo):
    _write(calls_repo / "lib" / "good.py", _src("NAME(1)\n"))
    (calls_repo / "lib" / "nul.py").write_bytes(b"x = 1\n\x00\n" + _src("NAME(1)\n").encode())
    (calls_repo / "lib" / "latin.py").write_bytes(b"# \xe9\n" + _src("NAME(1)\n").encode())
    report = hints.find_hints(calls_repo, [OWNED], symbols=[SYM])
    assert _call_rows(report) == [_row_line("lib/good.py", SYM, 1)] and report.counts[7] == 1
    assert report.unreadable == ("lib/latin.py",)
    assert hints.format_report(report)[-1] == "# unreadable: 1"
    assert hints.find_hints(calls_repo, [OWNED]).unreadable == ("lib/latin.py",)


def test_a_nul_character_after_the_probe_gives_no_row_and_does_not_stop_the_search(calls_repo):
    _write(calls_repo / "lib" / "good.py", _src("NAME(1)\n"))
    padding = "# " + "x" * 9000 + "\n"
    (calls_repo / "lib" / "late_nul.py").write_bytes((padding + _src("NAME(1)\nNAME(2)\n") + "s = '\x00'\n").encode())
    report = hints.find_hints(calls_repo, [OWNED], symbols=[SYM])
    assert _call_rows(report) == [_row_line("lib/good.py", SYM, 1)] and report.counts[7] == 1


def test_the_search_runs_and_imports_no_file_that_it_reads_for_rule_7(calls_repo, tmp_path):
    marker = tmp_path / "ran.txt"
    source = _src(f"open({str(marker)!r}, 'w').write('ran')\nimport no_such_module_for_rule_7\nraise SystemExit(3)\nNAME(1)\n")
    _write(calls_repo / "lib" / "runs.py", source)
    snapshot, before = _snapshot(calls_repo), set(sys.modules)
    report = hints.find_hints(calls_repo, [OWNED], symbols=[SYM])
    assert report.counts[7] == 1
    assert not marker.exists()
    assert not [m for m in set(sys.modules) - before if "runs" in m or "no_such_module_for_rule_7" in m]
    assert _snapshot(calls_repo) == snapshot


def test_the_script_passes_each_symbol_and_writes_nothing_into_the_repository(calls_repo, capsys):
    _write(calls_repo / "lib" / "mod.py", "alpha_fn(1)\nobj.beta_fn(2)\n")
    snapshot = _snapshot(calls_repo)
    script = _load_script()
    assert script.main(["--root", str(calls_repo), "--owned", OWNED, "--symbol", "alpha_fn", "--symbol", "beta_fn"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[:2] == [_row_line("lib/mod.py", "alpha_fn", 1), _row_line("lib/mod.py", "beta_fn", 2)]
    assert out[-4] == COUNT_7 + "2"
    assert _snapshot(calls_repo) == snapshot


def test_the_command_with_a_symbol_lists_a_synthetic_caller_with_its_line(tmp_path):
    root = tmp_path / "synthetic"
    _write(root / ".git" / "config", "")
    _write(root / "hermes_cli" / "__init__.py", "")
    _write(root / OWNED, "def build():\n    return 1\n")
    _write(root / "scripts" / "caller.py", _src("import sys\n\nresult = NAME(sys.argv)\n"))
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--owned", OWNED, "--symbol", SYM],
        env={"PATH": os.environ.get("PATH", "")}, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert [line for line in run.stdout.splitlines() if not line.startswith("#")] == [_row_line("scripts/caller.py", SYM, 3)]
    assert run.stdout.splitlines()[-4] == COUNT_7 + "1"


# ---------------------------------------------------------------------------
# Rule 8: owned files that are on either dormant list
# ---------------------------------------------------------------------------

SKIPS = "tests/fork_dormant_skips.txt"
MODULES = "tests/fork_freeze/dormant_modules.json"
LABEL_8 = "rule 8 (dormant list: "
COUNT_8 = "# rule 8 (dormant list): "
COUNT_9 = "# rule 9 (line ceiling): "
COUNT_10 = "# rule 10 (check lanes): "
LANES_LINUX = "rule 10 (check lanes: Linux test slices)"
SKIP_ROW = f"{LABEL_8}{SKIPS})"
MODULE_ROW = f"{LABEL_8}{MODULES})"
BOTH_ROW = f"{LABEL_8}{SKIPS}, {MODULES})"

SKIP_TEXT = (
    "# upstream tests that are dormant here\n"
    "\n"
    "   \t  \n"
    "  tests/test_skipped.py  \n"
    "\t# tests/test_commented.py\n"
    "#tests/test_hashed.py\n"
    "tests/test_both.py\n"
    "tests/sub/../test_equiv.py\n"
    "tests/helper_skipped.py\n"
    "tests/notes_skipped.txt\n"
    "tests/test_notes.txt\n"
    "tests/test_never_created.py\n"
    "tests/test_trailing.py # not a comment\n"
    "tests/test_dir.py\n"
    "src/test_not_under_tests.py\n"
    "../elsewhere/tests/test_escape.py\n"
)
MODULE_DATA = {
    "agent/dormant_mod.py": "d1" * 32,
    "agent/null_valued.py": None,
    "agent/list_valued.py": [1, 2],
    "agent/path_valued.py": "agent/string_valued.py",
    "pkg/value_holder.py": {"also": "agent/value_only.py"},
    "./agent/dotted.py": "d4" * 32,
    "tests/test_both.py": "d2" * 32,
    "tests/helper_skipped.py": "d3" * 32,
    "tests/sub": "d5" * 32,
    "docs/gone.py": "d6" * 32,
}
DORMANT_FILES = [
    "tests/test_skipped.py", "tests/test_commented.py", "tests/test_hashed.py", "tests/test_both.py",
    "tests/test_equiv.py", "tests/helper_skipped.py", "tests/notes_skipped.txt", "tests/test_notes.txt",
    "tests/test_trailing.py", "tests/test_clean.py", "src/test_not_under_tests.py",
    "agent/dormant_mod.py", "agent/null_valued.py", "agent/list_valued.py", "agent/path_valued.py",
    "agent/string_valued.py", "agent/value_only.py", "agent/dotted.py", "agent/live.py",
    "pkg/value_holder.py",
]


@pytest.fixture
def dormant_repo(tmp_path):
    """One temporary checkout holding both lists, a match in each, in both, and on neither."""
    root = tmp_path / "checkout"
    _write(root / ".git" / "config", "")
    for rel in DORMANT_FILES:
        _write(root / rel, "x = 1\n")
    (root / "tests" / "sub").mkdir()
    (root / "tests" / "test_dir.py").mkdir()
    _write(root / SKIPS, SKIP_TEXT)
    _write(root / MODULES, json.dumps(MODULE_DATA, indent=2) + "\n")
    return root


def _rows_8(report) -> dict[str, tuple[str, ...]]:
    return {h.path: h.lists for h in report.hints if 8 in h.rules}


def _lines_8(report) -> list[str]:
    return [line for line in hints.format_report(report) if f"\t{LABEL_8}" in line]


def _rule_8(root, *owned: str):
    return hints.find_hints(root, list(owned))


def _raise_on_list_access(monkeypatch, name: str, error: Exception, after_open: bool) -> None:
    """Make the open of the file *name* raise, or (*after_open*) make the read of the opened file raise."""
    real_open, real_fdopen = os.open, os.fdopen
    opened = []

    def opening(path, *args, **kwargs):
        if Path(os.fspath(path)).name != name:
            return real_open(path, *args, **kwargs)
        if not after_open:
            raise error
        fd = real_open(path, *args, **kwargs)
        opened.append(fd)
        return fd

    def fdopen(fd, *args, **kwargs):
        handle = real_fdopen(fd, *args, **kwargs)
        if fd in opened:
            opened.remove(fd)
            handle.close()
            raise error
        return handle

    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(os, "fdopen", fdopen)


def test_rule_8_is_named_and_its_count_line_is_printed_before_rule_9_even_at_zero():
    assert hints.RULE_NAMES[8] == "dormant list"
    assert list(hints.RULE_NAMES)[-3] == 8
    report = hints.Report((), {rule: 0 for rule in hints.RULE_NAMES})
    assert hints.format_report(report)[-3] == COUNT_8 + "0"


def test_a_file_on_the_test_skip_list_only_gives_one_row_naming_that_list(dormant_repo):
    report = _rule_8(dormant_repo, "tests/test_skipped.py")
    assert _rows_8(report) == {"tests/test_skipped.py": (SKIPS,)}
    assert _lines_8(report) == [f"tests/test_skipped.py\t{SKIP_ROW}"]
    assert report.counts[8] == 1 and hints.format_report(report)[-3] == COUNT_8 + "1"


def test_a_file_on_the_dormant_module_list_only_gives_one_row_naming_that_list(dormant_repo):
    report = _rule_8(dormant_repo, "agent/dormant_mod.py")
    assert _rows_8(report) == {"agent/dormant_mod.py": (MODULES,)}
    assert _lines_8(report) == [f"agent/dormant_mod.py\t{MODULE_ROW}"]
    assert report.counts[8] == 1


def test_a_file_on_both_lists_gives_one_row_naming_both_and_counts_once(dormant_repo):
    report = _rule_8(dormant_repo, "tests/test_both.py")
    assert _rows_8(report) == {"tests/test_both.py": (SKIPS, MODULES)}
    assert _lines_8(report) == [f"tests/test_both.py\t{BOTH_ROW}"]
    assert report.counts[8] == 1 and hints.format_report(report)[-3] == COUNT_8 + "1"


def test_a_file_on_neither_list_gives_no_row_and_the_count_line_zero(dormant_repo, capsys):
    report = _rule_8(dormant_repo, "tests/test_clean.py", "agent/live.py")
    assert _rows_8(report) == {} and _lines_8(report) == [] and report.counts[8] == 0
    assert hints.format_report(report)[-3] == COUNT_8 + "0"
    script = _load_script()
    assert script.main(["--root", str(dormant_repo), "--owned", "tests/test_clean.py"]) == 0
    assert capsys.readouterr().out.splitlines()[-3] == COUNT_8 + "0"


def test_each_supplied_file_gets_its_own_row_and_the_count_adds_them(dormant_repo):
    report = _rule_8(dormant_repo, "tests/test_both.py", "agent/dormant_mod.py", "tests/test_skipped.py", "agent/live.py")
    assert _rows_8(report) == {
        "tests/test_both.py": (SKIPS, MODULES), "agent/dormant_mod.py": (MODULES,), "tests/test_skipped.py": (SKIPS,)}
    assert report.counts[8] == 3


@pytest.mark.parametrize("path", ["tests/test_commented.py", "tests/test_hashed.py", "tests/test_trailing.py"])
def test_a_comment_line_and_an_entry_with_trailing_text_do_not_match(dormant_repo, path):
    report = _rule_8(dormant_repo, path)
    assert _rows_8(report) == {} and report.counts[8] == 0


def test_blank_lines_and_padded_entries_are_stripped_before_they_are_read(dormant_repo):
    assert _rows_8(_rule_8(dormant_repo, "tests/test_skipped.py")) == {"tests/test_skipped.py": (SKIPS,)}
    _write(dormant_repo / SKIPS, "\n\n   \n\t\r\n \u3000tests/test_wide.py \r\n\n")
    _write(dormant_repo / "tests" / "test_wide.py", "x = 1\n")
    assert _rows_8(_rule_8(dormant_repo, "tests/test_wide.py")) == {"tests/test_wide.py": (SKIPS,)}


@pytest.mark.parametrize("spelling", [
    "tests/test_equiv.py", "./tests/test_equiv.py", "tests/sub/../test_equiv.py", "tests//test_equiv.py", "ABS"])
def test_a_path_with_an_equivalent_spelling_gives_the_same_row(dormant_repo, spelling):
    owned = str(dormant_repo / "tests" / "test_equiv.py") if spelling == "ABS" else spelling
    report = _rule_8(dormant_repo, owned)
    assert _rows_8(report) == {"tests/test_equiv.py": (SKIPS,)}
    assert _lines_8(report) == [f"tests/test_equiv.py\t{SKIP_ROW}"]


def test_the_same_file_supplied_twice_in_different_spellings_gives_one_row_and_counts_once(dormant_repo):
    report = _rule_8(dormant_repo, "tests/test_both.py", "./tests/sub/../test_both.py", "tests/test_both.py")
    assert _lines_8(report) == [f"tests/test_both.py\t{BOTH_ROW}"] and report.counts[8] == 1


def test_a_skip_list_entry_in_equivalent_or_absolute_spelling_matches_the_resolved_path(dormant_repo):
    _write(dormant_repo / SKIPS, f"tests/./sub/../test_clean.py\n{dormant_repo / 'tests' / 'test_skipped.py'}\n")
    report = _rule_8(dormant_repo, "tests/test_clean.py", "tests/test_skipped.py", "tests/test_both.py")
    assert _rows_8(report) == {
        "tests/test_clean.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,), "tests/test_both.py": (MODULES,)}


def test_the_skip_list_compares_resolved_paths_so_a_link_entry_matches_its_target(dormant_repo):
    (dormant_repo / "tests" / "test_alias.py").symlink_to("test_clean.py")
    _write(dormant_repo / SKIPS, "tests/test_alias.py\n")
    for spelling in ("tests/test_clean.py", "tests/test_alias.py"):
        assert _rows_8(_rule_8(dormant_repo, spelling)) == {"tests/test_clean.py": (SKIPS,)}


def test_a_file_that_does_not_exist_still_reports_its_list_entry(dormant_repo):
    assert not (dormant_repo / "tests" / "test_never_created.py").exists()
    assert not (dormant_repo / "docs" / "gone.py").exists()
    report = _rule_8(dormant_repo, "tests/test_never_created.py", "docs/gone.py", "docs/other_gone.py")
    assert _rows_8(report) == {"tests/test_never_created.py": (SKIPS,), "docs/gone.py": (MODULES,)}


@pytest.mark.parametrize("path", ["tests/helper_skipped.py"])
def test_a_non_test_filename_on_the_skip_list_matches_only_through_the_module_list(dormant_repo, path):
    assert _rows_8(_rule_8(dormant_repo, path)) == {path: (MODULES,)}


@pytest.mark.parametrize("path", ["tests/notes_skipped.txt", "tests/test_notes.txt"])
def test_a_filename_that_is_not_test_star_py_never_matches_the_skip_list(dormant_repo, path):
    assert _rows_8(_rule_8(dormant_repo, path)) == {}


def test_only_a_file_under_tests_can_match_the_skip_list(dormant_repo):
    assert _rows_8(_rule_8(dormant_repo, "src/test_not_under_tests.py")) == {}
    (dormant_repo / "tests" / "linked").symlink_to("../pkg", target_is_directory=True)
    _write(dormant_repo / "pkg" / "test_via_link.py", "x = 1\n")
    _write(dormant_repo / SKIPS, "tests/linked/test_via_link.py\npkg/test_via_link.py\n")
    for spelling in ("tests/linked/test_via_link.py", "pkg/test_via_link.py"):
        assert _rows_8(_rule_8(dormant_repo, spelling)) == {}


def test_a_skip_list_entry_that_resolves_outside_the_worktree_matches_nothing_and_stops_nothing(dormant_repo, tmp_path):
    _write(tmp_path / "elsewhere" / "tests" / "test_escape.py", "x = 1\n")
    (dormant_repo / "tests" / "out").symlink_to(tmp_path / "elsewhere" / "tests", target_is_directory=True)
    _write(dormant_repo / SKIPS, "../elsewhere/tests/test_escape.py\ntests/out/test_escape.py\n"
                                 f"{tmp_path / 'elsewhere' / 'tests' / 'test_escape.py'}\ntests/test_skipped.py\n")
    report = _rule_8(dormant_repo, "tests/test_skipped.py")
    assert _rows_8(report) == {"tests/test_skipped.py": (SKIPS,)} and report.unreadable == ()
    with pytest.raises(ValueError, match="outside the repository"):
        _rule_8(dormant_repo, "../elsewhere/tests/test_escape.py")


@pytest.mark.parametrize("path", [
    "agent/null_valued.py", "agent/list_valued.py", "agent/path_valued.py", "pkg/value_holder.py", "agent/dormant_mod.py"])
def test_the_module_list_is_read_by_its_keys_whatever_the_value(dormant_repo, path):
    assert _rows_8(_rule_8(dormant_repo, path)) == {path: (MODULES,)}


@pytest.mark.parametrize("path", ["agent/string_valued.py", "agent/value_only.py", "agent/dotted.py", "agent/live.py"])
def test_a_path_that_is_only_a_value_or_not_the_exact_key_does_not_match_the_module_list(dormant_repo, path):
    assert _rows_8(_rule_8(dormant_repo, path)) == {}


def test_the_module_list_gives_the_same_rows_with_every_digest_changed_or_cut(dormant_repo):
    before = _rows_8(_rule_8(dormant_repo, "agent/dormant_mod.py", "tests/helper_skipped.py"))
    _write(dormant_repo / MODULES, json.dumps({key: 0 for key in MODULE_DATA}))
    assert _rows_8(_rule_8(dormant_repo, "agent/dormant_mod.py", "tests/helper_skipped.py")) == before


@pytest.mark.parametrize("owned", [["tests"], ["tests/"], ["tests/sub"], ["tests/test_dir.py"], ["agent/"], ["tests/nowhere/"]])
def test_a_supplied_folder_gives_no_rule_8_result_even_when_a_list_names_it(dormant_repo, owned):
    report = hints.find_hints(dormant_repo, owned)
    assert _rows_8(report) == {} and report.counts[8] == 0 and hints.format_report(report)[-3] == COUNT_8 + "0"


def test_a_folder_gives_no_row_for_the_files_in_it_but_a_file_named_beside_it_does(dormant_repo):
    report = _rule_8(dormant_repo, "tests", "tests/test_skipped.py", "agent")
    assert _rows_8(report) == {"tests/test_skipped.py": (SKIPS,)} and report.counts[8] == 1


def test_owned_dot_stays_empty_with_all_eight_counts_zero_and_reads_no_list(dormant_repo, monkeypatch):
    def refuse(self):
        raise AssertionError("a list was read")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    for owned in (["."], [".", "tests/test_skipped.py", "agent/dormant_mod.py"], ["./"]):
        report = hints.find_hints(dormant_repo, owned)
        assert report.hints == () and report.counts == {n: 0 for n in range(1, 11)} and report.unreadable == ()
        assert hints.format_report(report)[-3] == COUNT_8 + "0"


def test_a_call_that_supplies_no_file_reads_no_list(dormant_repo, monkeypatch):
    def refuse(self):
        raise AssertionError("a list was read")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    report = hints.find_hints(dormant_repo, ["tests", "agent"])
    assert _rows_8(report) == {} and report.unreadable == ()


def test_rule_8_rows_come_in_the_report_path_order_and_rules_1_to_7_keep_rows_labels_and_counts(tmp_path):
    root = tmp_path / "ordered"
    _write(root / ".git" / "config", "")
    _write(root / "agent" / "__init__.py", "")
    _write(root / "agent" / "dormant_mod.py", "def f():\n    return 1\n")
    _write(root / "agent" / "reader.py", "from agent.dormant_mod import f\n")
    _write(root / "docs" / "notes.md", "See agent/dormant_mod.py.\n")
    _write(root / "config" / "z.json", f'{{"{KEY}": 1}}\n')
    _write(root / "tests" / "test_skipped.py", "import agent.dormant_mod\n")
    _write(root / SKIPS, "tests/test_skipped.py\n")
    _write(root / MODULES, '{"agent/dormant_mod.py": "d"}\n')
    owned = ["agent/dormant_mod.py"]
    plain = hints.find_hints(root, owned, [KEY])
    assert plain.counts[8] == 1 and _rows_8(plain) == {"agent/dormant_mod.py": (MODULES,)}
    both = hints.find_hints(root, ["agent/dormant_mod.py", "tests/test_skipped.py"], [KEY])
    assert hints.format_report(both) == [
        "config/z.json\trule 4 (quoted key: \"gadget_mode\")",
        f"agent/dormant_mod.py\t{MODULE_ROW}",
        "agent/reader.py\trule 2 (imports name from owned module)",
        "docs/notes.md\trule 3 (names owned path)",
        "tests/fork_dormant_skips.txt\trule 3 (names owned path)",
        "tests/fork_freeze/dormant_modules.json\trule 3 (names owned path)",
        f"tests/test_skipped.py\t{SKIP_ROW}",
        "# rule 1 (test imports owned module): 0",
        "# rule 2 (imports name from owned module): 1",
        "# rule 3 (names owned path): 3",
        "# rule 4 (quoted key): 1",
        "# rule 5 (saved example): 0",
        "# rule 6 (whole-answer comparison): 0",
        "# rule 7 (calls a named function): 0",
        "# rule 8 (dormant list): 2",
        "# rule 9 (line ceiling): 0",
        "# rule 10 (check lanes): 0",
    ]


def test_a_hint_built_without_the_lists_field_prints_as_before():
    old = hints.Hint("lib/a.py", (3,), ("k",), False, False, 0, "")
    assert old.lists == ()
    report = hints.Report((hints.Hint("lib/b.py", (1, 3)), old), {rule: 0 for rule in hints.RULE_NAMES})
    assert hints.format_report(report)[:2] == [
        "lib/b.py\trule 1 (test imports owned module); rule 3 (names owned path)",
        "lib/a.py\trule 3 (names owned path)",
    ]


@pytest.mark.parametrize("missing, expected", [
    ((SKIPS,), {"tests/test_both.py": (MODULES,), "agent/dormant_mod.py": (MODULES,)}),
    ((MODULES,), {"tests/test_skipped.py": (SKIPS,), "tests/test_both.py": (SKIPS,)}),
    (("tests/fork_freeze",), {"tests/test_skipped.py": (SKIPS,), "tests/test_both.py": (SKIPS,)}),
    ((SKIPS, MODULES), {}),
    (("tests",), {}),
])
def test_a_missing_list_has_no_entries_and_is_not_reported_unreadable(dormant_repo, missing, expected):
    for rel in missing:
        target = dormant_repo / rel
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    report = _rule_8(dormant_repo, "tests/test_skipped.py", "agent/dormant_mod.py", "tests/test_both.py")
    assert _rows_8(report) == expected and report.unreadable == ()
    assert hints.format_report(report)[-3] == COUNT_8 + str(len(expected))
    assert not [line for line in hints.format_report(report) if "unreadable" in line]


def test_an_empty_skip_list_and_an_empty_module_object_have_no_entries_and_are_readable(dormant_repo):
    _write(dormant_repo / SKIPS, "")
    _write(dormant_repo / MODULES, "{}")
    report = _rule_8(dormant_repo, "tests/test_both.py", "agent/dormant_mod.py")
    assert _rows_8(report) == {} and report.unreadable == () and report.counts[8] == 0


def _make_list_a_folder(root: Path, rel: str) -> None:
    (root / rel).unlink()
    (root / rel).mkdir()


@pytest.mark.parametrize("broken, survivors", [
    ((SKIPS,), {"tests/test_both.py": (MODULES,), "agent/dormant_mod.py": (MODULES,)}),
    ((MODULES,), {"tests/test_both.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,)}),
    ((SKIPS, MODULES), {}),
])
def test_a_present_list_that_is_not_a_file_is_named_as_unreadable_and_the_other_list_still_matches(dormant_repo, capsys, broken, survivors):
    for rel in broken:
        _make_list_a_folder(dormant_repo, rel)
    owned = ["tests/test_both.py", "agent/dormant_mod.py", "tests/test_skipped.py"]
    report = _rule_8(dormant_repo, *owned)
    assert _rows_8(report) == survivors and report.unreadable == tuple(sorted(broken))
    lines = hints.format_report(report)
    assert [line for line in lines if line.startswith("unreadable\t")] == [f"unreadable\t{rel}" for rel in sorted(broken)]
    assert lines[-1] == f"# unreadable: {len(broken)}" and lines[-4] == COUNT_8 + str(len(survivors))
    script = _load_script()
    assert script.main(["--root", str(dormant_repo), *[a for p in owned for a in ("--owned", p)]]) == 0
    assert capsys.readouterr().out.splitlines() == lines


@pytest.mark.parametrize("name, rel", [("fork_dormant_skips.txt", SKIPS), ("dormant_modules.json", MODULES)])
@pytest.mark.parametrize("error", [PermissionError(13, "denied"), OSError(5, "input/output error")])
@pytest.mark.parametrize("after_open", [False, True], ids=["open raises", "read raises after a successful open"])
def test_a_list_whose_read_raises_is_named_as_unreadable_and_the_other_list_still_matches(dormant_repo, monkeypatch, name, rel, error, after_open):
    _raise_on_list_access(monkeypatch, name, error, after_open)
    report = _rule_8(dormant_repo, "tests/test_both.py", "tests/test_skipped.py", "agent/dormant_mod.py")
    other = MODULES if rel == SKIPS else SKIPS
    assert report.unreadable == (rel,) and all(lists == (other,) for lists in _rows_8(report).values())
    assert _rows_8(report)["tests/test_both.py"] == (other,)
    assert f"unreadable\t{rel}" in hints.format_report(report) and hints.format_report(report)[-1] == "# unreadable: 1"


BAD_MODULE_LISTS = {
    "truncated": b'{"tests/test_both.py": "d"',
    "trailing comma": b'{"tests/test_both.py": "d",}',
    "empty file": b"",
    "blank file": b"  \n\t\n",
    "array": b'["tests/test_both.py"]',
    "string": b'"tests/test_both.py"',
    "null": b"null",
    "number": b"7",
    "not utf-8": b'{"tests/test_both.py": "\xff"}',
    "byte order mark": b'\xef\xbb\xbf{"tests/test_both.py": "d"}',
    "nul byte": b'{"tests/test_both.py": "d"}\x00',
    "nested too deep": b"[" * 200000,
}


@pytest.mark.parametrize("raw", BAD_MODULE_LISTS.values(), ids=BAD_MODULE_LISTS.keys())
def test_a_module_list_that_cannot_be_parsed_is_unreadable_while_the_skip_list_still_gives_its_match(dormant_repo, raw):
    (dormant_repo / MODULES).write_bytes(raw)
    report = _rule_8(dormant_repo, "tests/test_both.py", "agent/dormant_mod.py", "tests/test_skipped.py")
    assert _rows_8(report) == {"tests/test_both.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,)}
    assert report.unreadable == (MODULES,)
    lines = hints.format_report(report)
    assert f"unreadable\t{MODULES}" in lines and lines[-1] == "# unreadable: 1" and lines[-4] == COUNT_8 + "2"


def test_a_skip_list_that_is_not_utf_8_is_unreadable_and_the_module_list_still_gives_its_match(dormant_repo):
    (dormant_repo / SKIPS).write_bytes(b"tests/test_skipped.py\n\xff\xfe\n")
    report = _rule_8(dormant_repo, "tests/test_both.py", "tests/test_skipped.py")
    assert _rows_8(report) == {"tests/test_both.py": (MODULES,)} and report.unreadable == (SKIPS,)


def test_a_nul_in_a_skip_list_line_drops_that_entry_only(dormant_repo):
    (dormant_repo / SKIPS).write_bytes(b"tests/test_skipped.py\ntests/te\x00st_clean.py\ntests/test_both.py\n")
    report = _rule_8(dormant_repo, "tests/test_skipped.py", "tests/test_clean.py", "tests/test_both.py")
    assert _rows_8(report) == {"tests/test_skipped.py": (SKIPS,), "tests/test_both.py": (SKIPS, MODULES)}
    assert report.unreadable == ()


def test_a_nul_in_a_module_key_is_a_key_that_matches_no_file(dormant_repo):
    _write(dormant_repo / MODULES, '{"agent/a\\u0000b.py": "d", "agent/live.py": "d"}')
    report = _rule_8(dormant_repo, "agent/live.py", "agent/dormant_mod.py")
    assert _rows_8(report) == {"agent/live.py": (MODULES,)} and report.unreadable == ()


def test_multibyte_names_match_in_both_lists_whether_written_directly_or_escaped(dormant_repo, capsys):
    names = ["tests/test_café.py", "tests/test_日本語.py", "agent/über.py", "agent/\U0001f600.py", "agent/café.py"]
    for rel in names:
        _write(dormant_repo / rel, "x = 1\n")
    _write(dormant_repo / SKIPS, "tests/test_caf\u00e9.py\n\u3000tests/test_\u65e5\u672c\u8a9e.py\u3000\n")
    (dormant_repo / MODULES).write_text(
        '{"agent/über.py": "d", "agent/\\ud83d\\ude00.py": "d", "agent/caf\\u00e9.py": "d"}', encoding="utf-8")
    report = _rule_8(dormant_repo, *names)
    assert _rows_8(report) == {
        names[0]: (SKIPS,), names[1]: (SKIPS,), names[2]: (MODULES,), names[3]: (MODULES,), names[4]: (MODULES,)}
    script = _load_script()
    assert script.main(["--root", str(dormant_repo), *[a for p in names for a in ("--owned", p)]]) == 0
    assert [line for line in capsys.readouterr().out.splitlines() if "rule 8 (" in line and "\t" in line] == _lines_8(report)


def test_the_skip_list_splits_lines_the_way_the_ci_check_does(dormant_repo):
    _write(dormant_repo / SKIPS, "tests/test_skipped.py\x0btests/test_clean.py\u2028tests/test_both.py\x0c\r\n")
    report = _rule_8(dormant_repo, "tests/test_skipped.py", "tests/test_clean.py", "tests/test_both.py")
    assert set(_rows_8(report)) == {"tests/test_skipped.py", "tests/test_clean.py", "tests/test_both.py"}


LINUX = pytest.mark.linux_only
OWNED_UNIT = ("tests/test_both.py", "agent/dormant_mod.py", "tests/test_skipped.py")
SURVIVORS = {
    SKIPS: {"tests/test_both.py": (MODULES,), "agent/dormant_mod.py": (MODULES,)},
    MODULES: {"tests/test_both.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,)},
}


def _link_list(root: Path, outside: Path, rel: str, form: str) -> None:
    """Replace the list *rel* by a link of the given *form*. The target of the readable forms holds the list's own text."""
    text = (root / rel).read_text(encoding="utf-8")
    (root / rel).unlink()
    if form == "to a file inside the checkout":
        _write(root / "kept" / "list", text)
        (root / rel).symlink_to(root / "kept" / "list")
    elif form == "to a file inside the checkout, relative":
        _write(root / "kept" / "list", text)
        (root / rel).symlink_to("../" * (len(Path(rel).parts) - 1) + "kept/list")
    elif form == "to a file outside the checkout":
        _write(outside / "list", text)
        (root / rel).symlink_to(outside / "list")
    elif form == "to a missing file outside the checkout":
        (root / rel).symlink_to(outside / "nowhere")
    elif form == "to a missing file inside the checkout":
        (root / rel).symlink_to("nowhere_inside.txt")
    elif form == "to itself":
        (root / rel).symlink_to(Path(rel).name)
    elif form == "to a folder":
        (root / rel).symlink_to(root / "agent", target_is_directory=True)
    elif form == "to a link to a file inside the checkout":
        _write(root / "kept" / "list", text)
        (root / "kept" / "step").symlink_to("list")
        (root / rel).symlink_to(root / "kept" / "step")
    else:
        raise AssertionError(form)


LIST_LINK_FORMS = [
    "to a file inside the checkout", "to a file inside the checkout, relative", "to a file outside the checkout",
    "to a missing file outside the checkout", "to a missing file inside the checkout", "to itself", "to a folder",
    "to a link to a file inside the checkout",
]


@LINUX
@pytest.mark.parametrize("broken", [SKIPS, MODULES])
@pytest.mark.parametrize("form", LIST_LINK_FORMS)
def test_a_list_that_is_a_link_is_unreadable_wherever_it_points_and_the_other_list_still_matches(dormant_repo, tmp_path, broken, form):
    _link_list(dormant_repo, tmp_path / "outside", broken, form)
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert _rows_8(report) == SURVIVORS[broken] and report.unreadable == (broken,)
    lines = hints.format_report(report)
    assert f"unreadable\t{broken}" in lines and lines[-4] == COUNT_8 + str(len(SURVIVORS[broken]))


@LINUX
def test_both_lists_that_are_links_are_both_unreadable_and_give_no_row(dormant_repo, tmp_path):
    for rel in (SKIPS, MODULES):
        _link_list(dormant_repo, tmp_path / "outside", rel, "to a file inside the checkout")
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert _rows_8(report) == {} and report.unreadable == (SKIPS, MODULES) and report.counts[8] == 0


def _link_parent(root: Path, outside: Path, folder: str, form: str) -> None:
    """Replace the folder *folder* (which holds its lists) by a link of the given *form*."""
    if form == "to a folder inside the checkout":
        shutil.move(str(root / folder), str(root / "kept_dir"))
        (root / folder).symlink_to(root / "kept_dir", target_is_directory=True)
    elif form == "to a folder inside the checkout, relative":
        shutil.move(str(root / folder), str(root / "kept_dir"))
        (root / folder).symlink_to("../" * (len(Path(folder).parts) - 1) + "kept_dir", target_is_directory=True)
    elif form == "to a folder outside the checkout":
        shutil.move(str(root / folder), str(outside))
        (root / folder).symlink_to(outside, target_is_directory=True)
    elif form == "to a missing folder":
        shutil.rmtree(root / folder)
        (root / folder).symlink_to(outside / "nowhere", target_is_directory=True)
    elif form == "to itself":
        shutil.rmtree(root / folder)
        (root / folder).symlink_to(Path(folder).name, target_is_directory=True)
    else:
        raise AssertionError(form)


PARENT_LINK_FORMS = [
    "to a folder inside the checkout", "to a folder inside the checkout, relative", "to a folder outside the checkout",
    "to a missing folder", "to itself",
]


@LINUX
@pytest.mark.parametrize("form", PARENT_LINK_FORMS)
def test_a_link_as_the_folder_of_the_module_list_makes_that_list_unreadable_and_the_skip_list_still_matches(dormant_repo, tmp_path, form):
    _link_parent(dormant_repo, tmp_path / "outside", "tests/fork_freeze", form)
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert _rows_8(report) == SURVIVORS[MODULES] and report.unreadable == (FOLDER, MODULES, RATCHET)


@LINUX
@pytest.mark.parametrize("form", PARENT_LINK_FORMS)
def test_a_link_as_the_tests_folder_makes_both_lists_unreadable_and_the_other_rules_are_unaffected(dormant_repo, tmp_path, form):
    _link_parent(dormant_repo, tmp_path / "outside", "tests", form)
    report = _rule_8(dormant_repo, "agent/dormant_mod.py", "agent/live.py")
    assert _rows_8(report) == {} and report.unreadable == (SKIPS, FOLDER, MODULES, RATCHET) and report.counts[8] == 0


@LINUX
def test_a_link_in_the_checkout_that_is_not_on_the_path_of_a_list_does_not_matter(dormant_repo, tmp_path):
    (dormant_repo / "agent" / "alias.py").symlink_to("live.py")
    (dormant_repo / "linked_agent").symlink_to("agent", target_is_directory=True)
    (dormant_repo / "tests" / "other_link").symlink_to(tmp_path, target_is_directory=True)
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert _rows_8(report) == {
        "tests/test_both.py": (SKIPS, MODULES), "agent/dormant_mod.py": (MODULES,), "tests/test_skipped.py": (SKIPS,)}
    assert report.unreadable == ()


@LINUX
def test_the_root_may_be_given_through_a_link_because_the_root_is_not_a_component_of_the_list_path(dormant_repo, tmp_path):
    (tmp_path / "root_link").symlink_to(dormant_repo, target_is_directory=True)
    report = _rule_8(tmp_path / "root_link", *OWNED_UNIT)
    assert set(_rows_8(report)) == set(OWNED_UNIT) and report.unreadable == ()


@LINUX
@pytest.mark.parametrize("broken", [SKIPS, MODULES])
def test_a_list_that_is_a_device_is_unreadable_and_the_other_list_still_matches(dormant_repo, broken):
    (dormant_repo / broken).unlink()
    try:
        os.mknod(dormant_repo / broken, stat.S_IFCHR | 0o600, os.makedev(1, 3))
    except PermissionError:
        pytest.skip("creating a device node needs root")
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert _rows_8(report) == SURVIVORS[broken] and report.unreadable == (broken,)


@LINUX
@pytest.mark.parametrize("broken", [SKIPS, MODULES])
def test_a_list_that_is_a_dangling_link_is_unreadable_and_not_a_missing_list(dormant_repo, tmp_path, broken):
    _link_list(dormant_repo, tmp_path / "outside", broken, "to a missing file inside the checkout")
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert report.unreadable == (broken,)
    (dormant_repo / broken).unlink()
    assert _rule_8(dormant_repo, *OWNED_UNIT).unreadable == ()


def _swap_after_lstat(monkeypatch, name: str, swap) -> None:
    """Run *swap(path)* once, right after the check of the list *name* by ``os.lstat`` has returned (a race)."""
    real, done = os.lstat, []

    def lstat(path, *args, **kwargs):
        result = real(path, *args, **kwargs)
        if Path(os.fspath(path)).name == name and not done:
            done.append(name)
            swap(Path(os.fspath(path)))
        return result

    monkeypatch.setattr(os, "lstat", lstat)


@LINUX
@pytest.mark.parametrize("broken", [SKIPS, MODULES])
def test_a_list_swapped_for_a_link_after_the_check_is_not_followed_by_the_open(dormant_repo, monkeypatch, broken):
    _write(dormant_repo / "kept" / "list", (dormant_repo / broken).read_text(encoding="utf-8"))

    def swap(path: Path) -> None:
        path.unlink()
        path.symlink_to(dormant_repo / "kept" / "list")

    _swap_after_lstat(monkeypatch, Path(broken).name, swap)
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert _rows_8(report) == SURVIVORS[broken] and report.unreadable == (broken,)


@LINUX
@pytest.mark.parametrize("broken", [SKIPS, MODULES])
def test_a_list_swapped_for_a_named_pipe_after_the_check_does_not_hang_and_is_unreadable(dormant_repo, monkeypatch, broken):
    def swap(path: Path) -> None:
        path.unlink()
        os.mkfifo(path)

    _swap_after_lstat(monkeypatch, Path(broken).name, swap)
    report = _rule_8(dormant_repo, *OWNED_UNIT)
    assert _rows_8(report) == SURVIVORS[broken] and report.unreadable == (broken,)


@pytest.mark.parametrize("mode, attributes, expected", [
    (stat.S_IFLNK | 0o777, None, True),
    (stat.S_IFLNK | 0o777, 0, True),
    (stat.S_IFREG | 0o644, None, False),
    (stat.S_IFREG | 0o644, 0, False),
    (stat.S_IFREG | 0o644, stat.FILE_ATTRIBUTE_ARCHIVE, False),
    (stat.S_IFREG | 0o644, stat.FILE_ATTRIBUTE_REPARSE_POINT, True),
    (stat.S_IFDIR | 0o755, stat.FILE_ATTRIBUTE_DIRECTORY, False),
    (stat.S_IFDIR | 0o755, stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT, True),
    (stat.S_IFREG | 0o644, 0x400 | 0x20, True),
])
def test_a_windows_reparse_point_or_a_symbolic_link_is_a_redirect(mode, attributes, expected):
    fake = SimpleNamespace(st_mode=mode) if attributes is None else SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
    assert stat.FILE_ATTRIBUTE_REPARSE_POINT == 0x400
    assert hints._is_redirect(fake) is expected


@LINUX
def test_a_real_link_and_a_real_file_and_a_real_folder_are_told_apart_by_the_redirect_check(tmp_path):
    _write(tmp_path / "file", "x")
    (tmp_path / "folder").mkdir()
    (tmp_path / "link").symlink_to("file")
    assert [hints._is_redirect(os.lstat(tmp_path / name)) for name in ("file", "folder", "link")] == [False, False, True]


def test_the_lists_are_read_from_the_given_root_not_from_the_current_folder(dormant_repo, tmp_path, monkeypatch):
    other = tmp_path / "other"
    _write(other / SKIPS, "tests/test_clean.py\n")
    _write(other / MODULES, '{"agent/live.py": "d"}')
    monkeypatch.chdir(other)
    report = _rule_8(dormant_repo, "tests/test_clean.py", "agent/live.py", "agent/dormant_mod.py")
    assert _rows_8(report) == {"agent/dormant_mod.py": (MODULES,)}


def test_the_rule_changes_no_list_and_writes_no_file_even_when_a_list_is_broken(dormant_repo, capsys):
    (dormant_repo / MODULES).write_bytes(b"{")
    snapshot = _snapshot(dormant_repo)
    _rule_8(dormant_repo, "tests/test_both.py", "agent/dormant_mod.py")
    script = _load_script()
    assert script.main(["--root", str(dormant_repo), "--owned", "tests/test_both.py"]) == 0
    capsys.readouterr()
    assert _snapshot(dormant_repo) == snapshot


def test_the_script_prints_the_rule_8_row_and_count_and_the_command_exits_zero(dormant_repo):
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(dormant_repo), "--owned", "tests/test_both.py", "--owned", "agent/live.py"],
        env={"PATH": os.environ.get("PATH", "")}, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert f"tests/test_both.py\t{BOTH_ROW}" in run.stdout.splitlines()
    assert run.stdout.splitlines()[-3] == COUNT_8 + "1"


def test_the_script_help_describes_rule_8_and_the_file_input_and_keeps_its_arguments(capsys):
    script = _load_script()
    with pytest.raises(SystemExit) as stop:
        script.main(["--help"])
    assert stop.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "rule 8" in text and "dormant list" in text and "rules 1 to 10" in text
    assert "tests/fork_dormant_skips.txt" in text and "tests/fork_freeze/dormant_modules.json" in text
    for option in ("--owned PATH", "--key VALUE", "--symbol NAME", "--root ROOT"):
        assert option in text
    with pytest.raises(SystemExit) as no_path:
        script.main([])
    assert no_path.value.code == 2


# ---------------------------------------------------------------------------
# Rule 8 list loader: command-level cases for a list that is not a regular file or has a link anywhere on its path
# ---------------------------------------------------------------------------

OWNED_8 = ["tests/test_both.py", "agent/dormant_mod.py", "tests/test_skipped.py"]
# The list that is broken, and the rows the other list still gives for OWNED_8.
BROKEN_LIST = pytest.mark.parametrize("broken, survivors", [
    (SKIPS, {"tests/test_both.py": (MODULES,), "agent/dormant_mod.py": (MODULES,)}),
    (MODULES, {"tests/test_both.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,)}),
])


def _run_cli(root: Path, *owned: str) -> subprocess.CompletedProcess:
    args = [sys.executable, str(SCRIPT), "--root", str(root)] + [a for p in owned for a in ("--owned", p)]
    try:
        return subprocess.run(args, env={"PATH": os.environ.get("PATH", "")}, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        pytest.fail("the command did not terminate")


def _assert_cli_report(run, rows: dict[str, tuple[str, ...]], unreadable: tuple[str, ...]) -> None:
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    rule_8 = [line for line in lines if f"\t{LABEL_8}" in line]
    assert sorted(rule_8) == sorted(f"{path}\t{LABEL_8}{', '.join(lists)})" for path, lists in rows.items())
    assert [line for line in lines if line.startswith("unreadable\t")] == [f"unreadable\t{rel}" for rel in sorted(unreadable)]
    if unreadable:
        assert lines[-1] == f"# unreadable: {len(unreadable)}" and lines[-4] == COUNT_8 + str(len(rows))
    else:
        assert lines[-3] == COUNT_8 + str(len(rows))


def _replace_with_link(root: Path, rel: str, target) -> None:
    (root / rel).unlink()
    (root / rel).symlink_to(target)


def _move_folder_out_and_link(root: Path, rel: str, away: Path) -> None:
    shutil.move(str(root / rel), str(away))
    (root / rel).symlink_to(away, target_is_directory=True)


@LINUX
@BROKEN_LIST
def test_cli_a_list_that_is_a_named_pipe_is_unreadable_and_the_other_list_still_matches(dormant_repo, broken, survivors):
    (dormant_repo / broken).unlink()
    os.mkfifo(dormant_repo / broken)
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))


@LINUX
@BROKEN_LIST
def test_cli_a_list_link_to_a_named_pipe_inside_the_checkout_is_unreadable(dormant_repo, broken, survivors):
    os.mkfifo(dormant_repo / "pipe")
    _replace_with_link(dormant_repo, broken, "../" * (len(Path(broken).parts) - 1) + "pipe")
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))


@BROKEN_LIST
def test_cli_a_list_that_is_a_folder_is_unreadable_and_the_other_list_still_matches(dormant_repo, broken, survivors):
    _make_list_a_folder(dormant_repo, broken)
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))


@LINUX
@BROKEN_LIST
def test_cli_a_list_that_is_a_link_to_a_list_file_inside_the_checkout_is_unreadable_not_a_match(dormant_repo, broken, survivors):
    text = (dormant_repo / broken).read_text(encoding="utf-8")
    _write(dormant_repo / "kept" / "list", text)
    _replace_with_link(dormant_repo, broken, dormant_repo / "kept" / "list")
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))


@LINUX
@BROKEN_LIST
@pytest.mark.parametrize("outside_name", ["outside.txt", "d\u00f6rmant_\u65e5\u672c.txt"])
def test_cli_a_list_link_to_an_existing_file_outside_the_checkout_is_unreadable(dormant_repo, tmp_path, broken, survivors, outside_name):
    text = (dormant_repo / broken).read_text(encoding="utf-8")
    _write(tmp_path / outside_name, text)
    _replace_with_link(dormant_repo, broken, tmp_path / outside_name)
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))


@LINUX
@BROKEN_LIST
def test_cli_a_list_link_to_a_missing_target_outside_the_checkout_is_unreadable(dormant_repo, tmp_path, broken, survivors):
    _replace_with_link(dormant_repo, broken, tmp_path / "nowhere_outside.txt")
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))


@LINUX
@BROKEN_LIST
def test_cli_a_dangling_list_link_inside_the_checkout_and_a_looping_one_are_unreadable(dormant_repo, broken, survivors):
    _replace_with_link(dormant_repo, broken, "nowhere_inside.txt")
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))
    _replace_with_link(dormant_repo, broken, Path(broken).name)
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, (broken,))


@LINUX
def test_cli_a_link_as_the_folder_of_the_module_list_is_unreadable_wherever_it_points(dormant_repo, tmp_path):
    skips_only = {"tests/test_both.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,)}
    _move_folder_out_and_link(dormant_repo, "tests/fork_freeze", tmp_path / "away")
    assert (tmp_path / "away" / "dormant_modules.json").is_file()
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), skips_only, (FOLDER, MODULES, RATCHET))
    (dormant_repo / "tests" / "fork_freeze").unlink()
    shutil.move(str(tmp_path / "away"), str(dormant_repo / "kept_dir"))
    (dormant_repo / "tests" / "fork_freeze").symlink_to("../kept_dir", target_is_directory=True)
    assert (dormant_repo / MODULES).is_file()
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), skips_only, (FOLDER, MODULES, RATCHET))


@LINUX
def test_cli_a_link_as_the_tests_folder_makes_both_lists_unreadable(dormant_repo, tmp_path):
    _move_folder_out_and_link(dormant_repo, "tests", tmp_path / "away")
    _assert_cli_report(_run_cli(dormant_repo, "agent/dormant_mod.py", "agent/live.py"), {}, (SKIPS, FOLDER, MODULES, RATCHET))
    (dormant_repo / "tests").unlink()
    shutil.move(str(tmp_path / "away"), str(dormant_repo / "kept_tests"))
    (dormant_repo / "tests").symlink_to("kept_tests", target_is_directory=True)
    _assert_cli_report(_run_cli(dormant_repo, "agent/dormant_mod.py", "agent/live.py"), {}, (SKIPS, FOLDER, MODULES, RATCHET))


@BROKEN_LIST
def test_cli_a_missing_list_is_empty_and_not_unreadable(dormant_repo, broken, survivors):
    (dormant_repo / broken).unlink()
    _assert_cli_report(_run_cli(dormant_repo, *OWNED_8), survivors, ())


def test_cli_a_missing_folder_above_a_list_and_a_file_where_the_folder_should_be_leave_that_list_empty(dormant_repo):
    shutil.rmtree(dormant_repo / "tests" / "fork_freeze")
    _assert_cli_report(
        _run_cli(dormant_repo, *OWNED_8), {"tests/test_both.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,)}, ())
    (dormant_repo / "tests" / "fork_freeze").write_text("not a folder", encoding="utf-8")
    _assert_cli_report(
        _run_cli(dormant_repo, *OWNED_8), {"tests/test_both.py": (SKIPS,), "tests/test_skipped.py": (SKIPS,)}, ())


def test_cli_an_empty_list_has_no_entries_and_is_not_unreadable(dormant_repo):
    (dormant_repo / SKIPS).write_bytes(b"")
    _assert_cli_report(
        _run_cli(dormant_repo, *OWNED_8), {"tests/test_both.py": (MODULES,), "agent/dormant_mod.py": (MODULES,)}, ())


@LINUX
def test_cli_refusing_a_list_link_changes_no_file_inside_or_outside_the_checkout(dormant_repo, tmp_path):
    _write(tmp_path / "outside.txt", "tests/test_skipped.py\n")
    _replace_with_link(dormant_repo, SKIPS, tmp_path / "outside.txt")
    snapshot = _snapshot(dormant_repo)
    before = _snapshot(tmp_path)
    _run_cli(dormant_repo, *OWNED_8)
    assert _snapshot(dormant_repo) == snapshot and _snapshot(tmp_path) == before


# ---------------------------------------------------------------------------
# Rule 9: the line ceiling of each owned file that the line ratchet names
# ---------------------------------------------------------------------------

RATCHET = "tests/fork_freeze/line_ratchet.json"
REAL_ROOT = SCRIPT.parent.parent
THREE_LINES = b"x = 1\ny = 2\nz = 3\n"
UNREADABLE_RATCHET = f"unreadable\t{RATCHET}"


def _label_9(ceiling: int, lines: int) -> str:
    return f"rule 9 (line ceiling: ceiling {ceiling}, lines {lines}, headroom {ceiling - lines})"


def _rows_9(report) -> dict[str, tuple[int, int]]:
    return {h.path: (h.ceiling, h.line_count) for h in report.hints if 9 in h.rules}


def _lines_9(report) -> list[str]:
    return [line for line in hints.format_report(report) if "\trule 9 (" in line]


def _put(root: Path, rel: str, data: bytes) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(data)


def _ratchet(root: Path, mapping: dict) -> None:
    _put(root, RATCHET, json.dumps({"_reasons": {k: "why" for k in mapping}, **mapping}, indent=2).encode() + b"\n")


@pytest.fixture
def ceiling_repo(tmp_path):
    """A checkout with a ratchet of two keys and ``_reasons``, two key files and two files that are not keys."""
    root = tmp_path / "checkout"
    _write(root / ".git" / "config", "")
    _put(root, "lib/a.py", THREE_LINES)
    _put(root, "lib/b.py", THREE_LINES)
    _put(root, "lib/plain.py", THREE_LINES)
    _put(root, "_reasons", THREE_LINES)
    _ratchet(root, {"lib/a.py": 10, "lib/b.py": 3})
    return root


def _owned_9(root, *owned: str):
    return hints.find_hints(root, list(owned))


def test_rule_9_is_named_and_its_count_line_is_printed_last_even_at_zero():
    assert hints.RULE_NAMES[9] == "line ceiling"
    assert list(hints.RULE_NAMES)[-2] == 9
    report = hints.Report((), {rule: 0 for rule in hints.RULE_NAMES})
    assert hints.format_report(report)[-2] == COUNT_9 + "0"
    assert hints.format_report(hints.Report((), {**report.counts, 9: 4}, ("x",)))[-3:] == [COUNT_9 + "4", COUNT_10 + "0", "# unreadable: 1"]


def test_a_headroom_above_zero_gives_one_row_with_the_ceiling_the_lines_and_the_headroom(ceiling_repo):
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {"lib/a.py": (10, 3)} and report.counts[9] == 1 and report.unreadable == ()
    assert hints.format_report(report)[0] == f"lib/a.py\t{_label_9(10, 3)}"
    assert _label_9(10, 3) == "rule 9 (line ceiling: ceiling 10, lines 3, headroom 7)"
    assert hints.format_report(report)[-2] == COUNT_9 + "1"


def test_a_headroom_of_zero_gives_the_row_with_headroom_0(ceiling_repo):
    report = _owned_9(ceiling_repo, "lib/b.py")
    assert _rows_9(report) == {"lib/b.py": (3, 3)}
    assert _lines_9(report) == ["lib/b.py\trule 9 (line ceiling: ceiling 3, lines 3, headroom 0)"]


def test_a_headroom_below_zero_gives_the_row_with_a_negative_headroom(ceiling_repo):
    _ratchet(ceiling_repo, {"lib/a.py": 2, "lib/b.py": 0})
    report = _owned_9(ceiling_repo, "lib/a.py", "lib/b.py")
    assert _rows_9(report) == {"lib/a.py": (2, 3), "lib/b.py": (0, 3)}
    assert _lines_9(report) == [
        "lib/a.py\trule 9 (line ceiling: ceiling 2, lines 3, headroom -1)",
        "lib/b.py\trule 9 (line ceiling: ceiling 0, lines 3, headroom -3)",
    ]


@pytest.mark.parametrize("data, lines", [
    (b"", 0),
    (b"\n", 1),
    (b"\n\n", 2),
    (b"x", 1),
    (b"x\n", 1),
    (b"x\ny", 2),
    (b"x\ny\n", 2),
    (b"x\ny\nlast line without a newline", 3),
    (b"a\r\nb\r\n", 2),
    (b"a\rb\r", 1),
    ("é\n日本語\n".encode(), 2),
    ("é\n日本語".encode(), 2),
    (b"a\x00b\n\x00\n\x00", 3),
    (b"\xff\xfe\n\x80\n", 2),
    (b"\xef\xbb\xbfx\n", 1),
    (b"x\n" * 5000, 5000),
])
def test_the_line_count_is_the_newline_bytes_plus_one_for_an_unterminated_last_line(ceiling_repo, data, lines):
    _put(ceiling_repo, "lib/a.py", data)
    _ratchet(ceiling_repo, {"lib/a.py": 4})
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {"lib/a.py": (4, lines)} and report.unreadable == ()
    assert _lines_9(report) == [f"lib/a.py\t{_label_9(4, lines)}"]


def test_an_empty_owned_file_has_zero_lines_and_the_whole_ceiling_as_headroom(ceiling_repo):
    _put(ceiling_repo, "lib/a.py", b"")
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {"lib/a.py": (10, 0)}
    assert _lines_9(report) == ["lib/a.py\trule 9 (line ceiling: ceiling 10, lines 0, headroom 10)"]


def test_a_ceiling_of_zero_is_a_value_and_gives_a_row(ceiling_repo):
    _put(ceiling_repo, "lib/a.py", b"")
    _ratchet(ceiling_repo, {"lib/a.py": 0})
    assert _rows_9(_owned_9(ceiling_repo, "lib/a.py")) == {"lib/a.py": (0, 0)}


def test_a_file_that_is_not_a_key_gives_no_row_and_the_count_line_zero(ceiling_repo, capsys):
    report = _owned_9(ceiling_repo, "lib/plain.py", RATCHET, ".git/config")
    assert _rows_9(report) == {} and report.counts[9] == 0 and report.unreadable == ()
    assert hints.format_report(report)[-2] == COUNT_9 + "0"
    assert _lines_9(report) == []


def test_a_path_only_matches_a_key_when_the_normalized_paths_are_equal(ceiling_repo):
    assert _rows_9(_owned_9(ceiling_repo, "lib/../lib/./a.py")) == {"lib/a.py": (10, 3)}
    assert _rows_9(_owned_9(ceiling_repo, str(ceiling_repo / "lib" / "a.py"))) == {"lib/a.py": (10, 3)}
    _ratchet(ceiling_repo, {"./lib/a.py": 10, "lib/a.py/": 10, "LIB/a.py": 10, "lib/a": 10, "a.py": 10, "lib": 10})
    assert _rows_9(_owned_9(ceiling_repo, "lib/a.py")) == {}


def test_the_same_file_owned_twice_in_different_spellings_gives_one_row_and_counts_once(ceiling_repo):
    report = _owned_9(ceiling_repo, "lib/a.py", "lib/./a.py", "lib/../lib/a.py")
    assert _rows_9(report) == {"lib/a.py": (10, 3)} and len(_lines_9(report)) == 1 and report.counts[9] == 1


def test_each_owned_key_file_gives_its_own_row_and_the_count_adds_them(ceiling_repo):
    report = _owned_9(ceiling_repo, "lib/b.py", "lib/a.py", "lib/plain.py")
    assert _rows_9(report) == {"lib/a.py": (10, 3), "lib/b.py": (3, 3)} and report.counts[9] == 2
    assert _lines_9(report) == [f"lib/a.py\t{_label_9(10, 3)}", f"lib/b.py\t{_label_9(3, 3)}"]
    assert hints.format_report(report)[-2] == COUNT_9 + "2"


def test_an_owned_folder_that_holds_a_key_file_gives_no_row(ceiling_repo):
    for folder in ("lib", "lib/"):
        report = _owned_9(ceiling_repo, folder)
        assert _rows_9(report) == {} and report.counts[9] == 0 and report.unreadable == ()


def test_a_folder_gives_no_row_even_when_the_ratchet_names_it_as_a_key(ceiling_repo):
    _ratchet(ceiling_repo, {"lib": 5, "lib/a.py": 10})
    assert _rows_9(_owned_9(ceiling_repo, "lib")) == {}


def test_a_key_file_named_beside_an_owned_folder_still_gives_its_row_and_the_folder_files_give_none(ceiling_repo):
    report = _owned_9(ceiling_repo, "lib/", "lib/b.py")
    assert _rows_9(report) == {"lib/b.py": (3, 3)}


def test_owned_dot_gives_no_row_all_counts_zero_and_reads_no_ratchet(ceiling_repo):
    (ceiling_repo / RATCHET).write_bytes(b"{")
    for owned in (["."], [".", "lib/a.py"], ["lib/a.py", "./"]):
        report = hints.find_hints(ceiling_repo, owned)
        assert report.hints == () and report.counts == {n: 0 for n in range(1, 11)} and report.unreadable == ()
        assert hints.format_report(report)[-2] == COUNT_9 + "0"


def test_the_reasons_key_owned_by_name_gives_no_row_and_its_value_is_not_read(ceiling_repo):
    report = _owned_9(ceiling_repo, "_reasons")
    assert _rows_9(report) == {} and report.unreadable == ()
    data = json.loads((ceiling_repo / RATCHET).read_text())
    for value in (5, "text", None, [1], True, -3):
        data["_reasons"] = value
        (ceiling_repo / RATCHET).write_text(json.dumps(data))
        report = _owned_9(ceiling_repo, "_reasons", "lib/a.py")
        assert _rows_9(report) == {"lib/a.py": (10, 3)} and report.unreadable == ()


def test_a_ratchet_without_the_reasons_key_and_an_empty_object_are_readable(ceiling_repo):
    (ceiling_repo / RATCHET).write_text('{"lib/a.py": 10}')
    assert _rows_9(_owned_9(ceiling_repo, "lib/a.py", "lib/b.py")) == {"lib/a.py": (10, 3)}
    (ceiling_repo / RATCHET).write_text("{}")
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == ()


def test_a_missing_ratchet_gives_no_row_and_no_unreadable_line(ceiling_repo, capsys):
    (ceiling_repo / RATCHET).unlink()
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == () and report.counts[9] == 0
    assert not [line for line in hints.format_report(report) if "unreadable" in line or "\trule 9" in line]
    assert hints.format_report(report)[-2] == COUNT_9 + "0"


@pytest.mark.parametrize("missing", ["tests/fork_freeze", "tests"])
def test_a_missing_folder_above_the_ratchet_is_a_missing_ratchet(ceiling_repo, missing):
    shutil.rmtree(ceiling_repo / missing)
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == ()


def test_a_file_where_the_folder_of_the_ratchet_should_be_is_a_missing_ratchet(ceiling_repo):
    shutil.rmtree(ceiling_repo / "tests")
    _put(ceiling_repo, "tests", b"not a folder")
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == ()


@pytest.mark.parametrize("raw", [
    pytest.param(b"\xff\xfe{}", id="not-utf-8"),
    pytest.param(b'{"lib/a.py": 10}\xc3', id="cut-multibyte-tail"),
    pytest.param(b'\xef\xbb\xbf{"lib/a.py": 10}', id="bom"),
    pytest.param(b"", id="empty-file"),
    pytest.param(b"{", id="cut-object"),
    pytest.param(b'{"lib/a.py": 10,}', id="trailing-comma"),
    pytest.param(b'{"lib/a.py": 10}\x00', id="nul-after-json"),
    pytest.param(b"not json", id="text"),
    pytest.param(b"[" * 300000, id="nesting-too-deep"),
    pytest.param(b"[]", id="array"),
    pytest.param(b"[10]", id="array-with-number"),
    pytest.param(b"10", id="number"),
    pytest.param(b'"lib/a.py"', id="string"),
    pytest.param(b"null", id="null"),
    pytest.param(b"true", id="true-document"),
    pytest.param(b'{"lib/a.py": "10"}', id="string-value"),
    pytest.param(b'{"lib/a.py": 10.5}', id="float-value"),
    pytest.param(b'{"lib/a.py": 10.0}', id="float-with-integer-value"),
    pytest.param(b'{"lib/a.py": 1e1}', id="exponent-value"),
    pytest.param(b'{"lib/a.py": NaN}', id="nan-value"),
    pytest.param(b'{"lib/a.py": Infinity}', id="infinity-value"),
    pytest.param(b'{"lib/a.py": null}', id="null-value"),
    pytest.param(b'{"lib/a.py": []}', id="array-value"),
    pytest.param(b'{"lib/a.py": {}}', id="object-value"),
    pytest.param(b'{"lib/a.py": true}', id="true-value"),
    pytest.param(b'{"lib/a.py": false}', id="false-value"),
    pytest.param(b'{"lib/a.py": -1}', id="negative-value"),
    pytest.param(b'{"lib/a.py": -0.0}', id="negative-zero-float"),
    pytest.param(b'{"lib/a.py": 10, "lib/b.py": -5}', id="negative-value-of-another-key"),
    pytest.param(b'{"lib/a.py": 10, "lib/other.py": true}', id="true-value-of-a-file-that-is-not-owned"),
    pytest.param(b'{"lib/a.py": 10, "lib/other.py": "x"}', id="string-value-of-a-file-that-is-not-owned"),
    pytest.param(b'{"_reasons": {}, "lib/a.py": 10, "lib/other.py": 1.5}', id="float-value-with-reasons"),
    pytest.param(b'{"lib/a.py": -Infinity}', id="minus-infinity-value"),
    pytest.param(b'{"_reasons": {"lib/a.py": NaN}, "lib/a.py": 10}', id="valid-ceiling-nan-in-reasons"),
    pytest.param(b'{"_reasons": {"lib/a.py": Infinity}, "lib/a.py": 10}', id="valid-ceiling-infinity-in-reasons"),
    pytest.param(b'{"_reasons": {"lib/a.py": -Infinity}, "lib/a.py": 10}', id="valid-ceiling-minus-infinity-in-reasons"),
    pytest.param(b'{"lib/a.py": 10, "_reasons": [NaN]}', id="valid-ceiling-nan-in-a-reasons-array"),
    pytest.param(b'{"lib/a.py": 10, "_reasons": {"x": {"y": [[-Infinity]]}}}', id="valid-ceiling-deeply-nested-constant"),
    pytest.param(b'{"lib/a.py": 10, "_reasons": NaN}', id="valid-ceiling-reasons-is-nan"),
    pytest.param(b'{"lib/a.py": 10, "lib/other.py": NaN}', id="nan-at-top-level-of-another-value"),
    pytest.param(b'{"lib/a.py": 10, "lib/other.py": Infinity}', id="infinity-at-top-level-of-another-value"),
    pytest.param(b'{"lib/a.py": 10, "lib/other.py": -Infinity}', id="minus-infinity-at-top-level-of-another-value"),
    pytest.param(b'{"lib/a.py": 10, "lib/other.py": [NaN]}', id="nan-inside-an-array-value-of-another-key"),
    pytest.param(b'{"lib/a.py": 10, "_reasons": {"k\xc3\xa9": NaN}}', id="multibyte-key-then-nan-in-reasons"),
])
def test_each_unreadable_form_of_the_ratchet_gives_the_unreadable_line_and_no_rule_9_row(ceiling_repo, raw, capsys):
    (ceiling_repo / RATCHET).write_bytes(raw)
    report = _owned_9(ceiling_repo, "lib/a.py", "lib/b.py")
    assert _rows_9(report) == {} and report.counts[9] == 0 and report.unreadable == (RATCHET,)
    lines = hints.format_report(report)
    assert lines[-3:] == [COUNT_9 + "0", COUNT_10 + "0", "# unreadable: 1"]
    assert lines.count(UNREADABLE_RATCHET) == 1 and not _lines_9(report)
    script = _load_script()
    assert script.main(["--root", str(ceiling_repo), "--owned", "lib/a.py"]) == 0
    assert UNREADABLE_RATCHET in capsys.readouterr().out.splitlines()


def test_the_words_nan_and_infinity_as_strings_in_the_reasons_are_text_and_keep_the_row(ceiling_repo):
    (ceiling_repo / RATCHET).write_bytes(
        b'{"_reasons": {"lib/a.py": "NaN", "x": ["Infinity", "-Infinity"], "NaN": 1.5}, "lib/a.py": 10, "NaN": 1}')
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {"lib/a.py": (10, 3)} and report.unreadable == ()


def test_rule_8_still_reads_a_list_with_a_nan_the_way_it_did(ceiling_repo):
    _put(ceiling_repo, "tests/fork_freeze/dormant_modules.json", b'{"lib/a.py": NaN, "other": [Infinity]}')
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert [(h.path, h.rules) for h in report.hints if h.path == "lib/a.py"] == [("lib/a.py", (8,)), ("lib/a.py", (9,))]
    assert report.unreadable == ()


def _can_drop_privileges() -> bool:
    """Whether a child process can run as an ordinary user here (root cannot be refused a mode, so a test of a mode needs this)."""
    if not sys.platform.startswith("linux"):
        return False
    if os.geteuid() != 0:
        return True

    def drop() -> None:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)

    try:
        return subprocess.run([sys.executable, "-c", "pass"], preexec_fn=drop, capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


needs_ordinary_user = pytest.mark.skipif(
    not _can_drop_privileges(), reason="needs Linux and a child process that runs as an ordinary user (root ignores file modes)")


@LINUX
@needs_ordinary_user
def test_a_ratchet_key_below_a_folder_that_cannot_be_traversed_is_unreadable_and_keeps_the_rest_of_the_report():
    def build(repo: Path) -> None:
        _write(repo / "lib" / "b.py", "x = 1\ny = 2\nz = 3\n")
        _write(repo / "sealed" / "a.py", "x = 1\n")
        _write(repo / "sealed" / "deeper" / "c.py", "x = 1\n")
        _write(repo / "tests" / "fork_freeze" / "line_ratchet.json",
               json.dumps({"_reasons": {}, "sealed/a.py": 5, "sealed/deeper/c.py": 5, "lib/b.py": 3}))

    run = _run_cli_unprivileged(
        ["--owned", "sealed/a.py", "--owned", "lib/b.py", "--owned", "sealed/deeper/c.py"], build, {"sealed": 0o000})
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines.count("unreadable\tsealed/a.py") == 1 and lines.count("unreadable\tsealed/deeper/c.py") == 1
    assert f"lib/b.py\t{_label_9(3, 3)}" in lines
    assert not [line for line in lines if line.startswith(("sealed/a.py\t", "sealed/deeper/c.py\t"))]
    unreadable = [line for line in lines if line.startswith("unreadable\t")]
    assert [line for line in lines if line.startswith("# unreadable")] == [f"# unreadable: {len(unreadable)}"]
    assert COUNT_9 + "1" in lines and len([line for line in lines if line.startswith("# rule")]) == 10


@LINUX
@needs_ordinary_user
def test_a_ratchet_key_below_a_folder_that_can_be_listed_but_not_traversed_is_unreadable_and_the_scan_finishes():
    def build(repo: Path) -> None:
        _write(repo / "lib" / "b.py", "x = 1\ny = 2\nz = 3\n")
        _write(repo / "docs" / "n.md", "See lib/b.py here.\n")
        _write(repo / "sealed" / "a.py", "x = 1\n")
        _write(repo / "sealed" / "other.py", "y = 1\n")
        _write(repo / "tests" / "fork_freeze" / "line_ratchet.json",
               json.dumps({"_reasons": {}, "sealed/a.py": 5, "lib/b.py": 3}))

    run = _run_cli_unprivileged(["--owned", "sealed/a.py", "--owned", "lib/b.py"], build, {"sealed": 0o444})
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines.count("unreadable\tsealed/a.py") == 1
    assert f"lib/b.py\t{_label_9(3, 3)}" in lines
    assert not [line for line in lines if line.startswith("sealed/a.py\t")]
    assert [line for line in lines if line.startswith("docs/n.md\t")]
    assert "unreadable\tsealed/other.py" in lines
    unreadable = [line for line in lines if line.startswith("unreadable\t")]
    assert [line for line in lines if line.startswith("# unreadable")] == [f"# unreadable: {len(unreadable)}"]
    assert COUNT_9 + "1" in lines and len([line for line in lines if line.startswith("# rule")]) == 10


@LINUX
@needs_ordinary_user
def test_a_named_ratchet_file_in_a_folder_that_can_be_listed_but_not_traversed_is_unreadable_and_exits_zero():
    def build(repo: Path) -> None:
        _write(repo / "lib" / "b.py", "x = 1\ny = 2\nz = 3\n")
        _write(repo / "tests" / "fork_freeze" / "line_ratchet.json", json.dumps({"lib/b.py": 3}))

    run = _run_cli_unprivileged(["--owned", RATCHET, "--owned", "lib/b.py"], build, {"tests/fork_freeze": 0o444})
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines.count(UNREADABLE_RATCHET) == 1 and not [line for line in lines if "\trule 9 (" in line]
    assert COUNT_9 + "0" in lines and len([line for line in lines if line.startswith("# rule")]) == 10


@LINUX
@needs_ordinary_user
def test_an_owned_folder_that_cannot_be_traversed_is_still_a_folder_and_gives_no_rule_9_row():
    def build(repo: Path) -> None:
        _write(repo / "sealed" / "a.py", "x = 1\n")
        _write(repo / "tests" / "fork_freeze" / "line_ratchet.json", json.dumps({"sealed/a.py": 5}))

    run = _run_cli_unprivileged(["--owned", "sealed/"], build, {"sealed": 0o000})
    assert run.returncode == 0, run.stderr
    assert not [line for line in run.stdout.splitlines() if "rule 9 (" in line.split(":")[0] and line.startswith("sealed")]
    assert COUNT_9 + "0" in run.stdout.splitlines() and "unreadable\ttests/fork_freeze/line_ratchet.json" not in run.stdout


def test_a_permission_failure_while_classifying_a_named_ratchet_path_does_not_abort_and_the_reader_decides(ceiling_repo, monkeypatch):
    real_is_dir = Path.is_dir

    def is_dir(self, *args, **kwargs):
        if self.name == "a.py":
            raise PermissionError(13, "denied")
        return real_is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    report = _owned_9(ceiling_repo, "lib/a.py", "lib/b.py")
    assert _rows_9(report) == {"lib/a.py": (10, 3), "lib/b.py": (3, 3)} and report.unreadable == () and report.counts[9] == 2
    _raise_on_list_access(monkeypatch, "a.py", PermissionError(13, "denied"), False)
    report = _owned_9(ceiling_repo, "lib/a.py", "lib/b.py")
    assert _rows_9(report) == {"lib/b.py": (3, 3)} and report.unreadable == ("lib/a.py",) and report.counts[9] == 1


def test_a_permission_failure_while_classifying_a_path_that_is_not_a_key_is_not_swallowed(ceiling_repo, monkeypatch):
    real_is_dir = Path.is_dir

    def is_dir(self, *args, **kwargs):
        if self.name == "plain.py":
            raise PermissionError(13, "denied")
        return real_is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    with pytest.raises(PermissionError):
        _owned_9(ceiling_repo, "lib/plain.py")


def test_a_ratchet_that_is_unreadable_does_not_hide_the_other_rules(ceiling_repo):
    _put(ceiling_repo, "docs/n.md", b"See lib/a.py here.\n")
    _put(ceiling_repo, "tests/fork_freeze/dormant_modules.json", b'{"lib/a.py": "d"}')
    (ceiling_repo / RATCHET).write_bytes(b"{")
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and _rows_8(report) == {"lib/a.py": (MODULES,)}
    assert "docs/n.md" in _paths(report) and report.unreadable == (RATCHET,)


def test_a_ratchet_that_is_unreadable_but_read_by_no_owned_file_is_not_named(ceiling_repo):
    (ceiling_repo / RATCHET).write_bytes(b"{")
    assert _owned_9(ceiling_repo, "lib/").unreadable == ()


def _link_ratchet(root: Path, target) -> None:
    (root / RATCHET).unlink()
    (root / RATCHET).symlink_to(target)


def test_a_ratchet_that_is_a_link_to_a_good_ratchet_inside_the_checkout_is_unreadable(ceiling_repo):
    _put(ceiling_repo, "copy.json", (ceiling_repo / RATCHET).read_bytes())
    _link_ratchet(ceiling_repo, ceiling_repo / "copy.json")
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == (RATCHET,)


def test_a_ratchet_that_is_a_link_to_a_good_ratchet_outside_the_checkout_is_unreadable(ceiling_repo, tmp_path):
    (tmp_path / "outside.json").write_text('{"lib/a.py": 10}')
    _link_ratchet(ceiling_repo, tmp_path / "outside.json")
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == (RATCHET,)


@pytest.mark.parametrize("target", ["missing.json", "line_ratchet.json"])
def test_a_ratchet_that_is_a_dangling_or_looping_link_is_unreadable_and_not_a_missing_ratchet(ceiling_repo, target):
    _link_ratchet(ceiling_repo, target)
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == (RATCHET,)


def test_a_ratchet_that_is_a_folder_is_unreadable(ceiling_repo):
    (ceiling_repo / RATCHET).unlink()
    (ceiling_repo / RATCHET).mkdir()
    assert _owned_9(ceiling_repo, "lib/a.py").unreadable == (RATCHET,)


@LINUX
def test_a_ratchet_that_is_a_named_pipe_is_unreadable_and_does_not_hang(ceiling_repo):
    (ceiling_repo / RATCHET).unlink()
    os.mkfifo(ceiling_repo / RATCHET)
    run = _run_cli(ceiling_repo, "lib/a.py")
    assert run.returncode == 0, run.stderr
    assert UNREADABLE_RATCHET in run.stdout.splitlines() and "\trule 9" not in run.stdout


@pytest.mark.parametrize("folder", ["tests/fork_freeze", "tests"])
@pytest.mark.parametrize("form", ["valid-target", "dangling"])
def test_a_link_as_a_folder_on_the_path_of_the_ratchet_makes_it_unreadable(ceiling_repo, tmp_path, folder, form):
    if form == "valid-target":
        shutil.move(str(ceiling_repo / folder), str(tmp_path / "away"))
        (ceiling_repo / folder).symlink_to(tmp_path / "away", target_is_directory=True)
    else:
        shutil.rmtree(ceiling_repo / folder)
        (ceiling_repo / folder).symlink_to(tmp_path / "nowhere", target_is_directory=True)
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and RATCHET in report.unreadable and report.counts[9] == 0
    assert hints.format_report(report).count(UNREADABLE_RATCHET) == 1


def test_a_link_elsewhere_in_the_checkout_does_not_matter(ceiling_repo, tmp_path):
    (ceiling_repo / "lib" / "alias.py").symlink_to(tmp_path)
    (ceiling_repo / "docs").symlink_to(ceiling_repo / "lib", target_is_directory=True)
    assert _rows_9(_owned_9(ceiling_repo, "lib/a.py")) == {"lib/a.py": (10, 3)}


@pytest.mark.parametrize("error, after_open", [
    (PermissionError(13, "denied"), False),
    (OSError(5, "input/output error"), False),
    (OSError(5, "input/output error"), True),
    (IsADirectoryError(21, "is a directory"), True),
])
def test_a_ratchet_whose_read_raises_is_unreadable_and_gives_no_row(ceiling_repo, monkeypatch, error, after_open):
    _raise_on_list_access(monkeypatch, "line_ratchet.json", error, after_open)
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {} and report.unreadable == (RATCHET,)


def test_an_owned_key_file_that_is_missing_gives_the_unreadable_line_and_no_row(ceiling_repo):
    (ceiling_repo / "lib" / "a.py").unlink()
    report = _owned_9(ceiling_repo, "lib/a.py", "lib/b.py")
    assert _rows_9(report) == {"lib/b.py": (3, 3)} and report.unreadable == ("lib/a.py",)
    lines = hints.format_report(report)
    assert "unreadable\tlib/a.py" in lines and UNREADABLE_RATCHET not in lines
    assert lines[-3:] == [COUNT_9 + "1", COUNT_10 + "0", "# unreadable: 1"]


def test_an_owned_key_file_below_a_missing_folder_or_a_file_is_unreadable(ceiling_repo):
    _ratchet(ceiling_repo, {"gone/dir/x.py": 5, "lib/a.py/inner.py": 5})
    report = _owned_9(ceiling_repo, "gone/dir/x.py", "lib/a.py/inner.py")
    assert _rows_9(report) == {} and report.unreadable == ("gone/dir/x.py", "lib/a.py/inner.py")


def test_an_owned_missing_file_that_is_not_a_key_is_not_named_unreadable_by_rule_9(ceiling_repo):
    report = _owned_9(ceiling_repo, "lib/never_created.py")
    assert report.unreadable == () and _rows_9(report) == {}


@LINUX
def test_an_owned_key_file_that_is_a_named_pipe_is_unreadable_and_does_not_hang(ceiling_repo):
    _ratchet(ceiling_repo, {"lib/pipe.py": 5, "lib/a.py": 10})
    os.mkfifo(ceiling_repo / "lib" / "pipe.py")
    run = _run_cli(ceiling_repo, "lib/pipe.py", "lib/a.py")
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert "unreadable\tlib/pipe.py" in lines and f"lib/a.py\t{_label_9(10, 3)}" in lines
    assert not [line for line in lines if line.startswith("lib/pipe.py\t")]


@pytest.mark.parametrize("target", ["a.py", "gone.py"])
def test_a_named_ratchet_path_that_is_a_link_is_unreadable_and_gives_no_row(ceiling_repo, target):
    (ceiling_repo / "lib" / "alias.py").symlink_to(target)
    _ratchet(ceiling_repo, {"lib/alias.py": 10, "lib/a.py": 10})
    for named in ("lib/alias.py", str(ceiling_repo / "lib" / "alias.py"), "lib/../lib/alias.py"):
        report = _owned_9(ceiling_repo, named)
        assert _rows_9(report) == {} and report.counts[9] == 0 and report.unreadable == ("lib/alias.py",), named
        assert "unreadable\tlib/alias.py" in hints.format_report(report)
    both = _owned_9(ceiling_repo, "lib/alias.py", "lib/a.py")
    assert _rows_9(both) == {"lib/a.py": (10, 3)} and both.unreadable == ("lib/alias.py",)


def test_a_named_ratchet_path_below_a_linked_folder_is_unreadable_and_gives_no_row(ceiling_repo):
    (ceiling_repo / "linked").symlink_to("lib")
    (ceiling_repo / "dangling").symlink_to("gone")
    _ratchet(ceiling_repo, {"linked/a.py": 10, "dangling/a.py": 10, "lib/a.py": 10})
    report = _owned_9(ceiling_repo, "linked/a.py", "dangling/a.py")
    assert _rows_9(report) == {} and report.counts[9] == 0 and report.unreadable == ("dangling/a.py", "linked/a.py")


def test_a_name_that_is_not_a_key_gives_no_row_for_the_key_file_it_leads_to(ceiling_repo):
    (ceiling_repo / "lib" / "alias.py").symlink_to("a.py")
    (ceiling_repo / "linked").symlink_to("lib")
    (ceiling_repo / "lib" / "dangling.py").symlink_to("gone.py")
    _ratchet(ceiling_repo, {"lib/a.py": 10, "lib/gone.py": 5})
    for named in ("lib/alias.py", "linked/a.py", "lib/dangling.py", str(ceiling_repo / "linked" / "a.py")):
        report = _owned_9(ceiling_repo, named)
        assert _rows_9(report) == {} and report.counts[9] == 0 and report.unreadable == (), named
    assert hints.format_report(_owned_9(ceiling_repo, "lib/alias.py"))[-2] == COUNT_9 + "0"


def test_an_owned_path_that_resolves_outside_the_checkout_still_raises(ceiling_repo, tmp_path):
    (ceiling_repo / "lib" / "out.py").symlink_to(tmp_path / "out.py")
    with pytest.raises(ValueError):
        _owned_9(ceiling_repo, "lib/out.py")


def _assert_cli_refused(run, unreadable: str, rows: dict[str, str] | None = None) -> None:
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines.count(f"unreadable\t{unreadable}") == 1
    assert sorted(line for line in lines if "\trule 9 (" in line) == sorted(f"{p}\t{label}" for p, label in (rows or {}).items())
    assert COUNT_9 + str(len(rows or {})) in lines and len([line for line in lines if line.startswith("# rule")]) == 10


@pytest.mark.parametrize("form", ["leaf-loop", "leaf-outside", "leaf-dangling", "parent-loop", "parent-outside"])
def test_cli_a_named_ratchet_file_that_is_or_sits_below_an_unresolvable_or_outside_link_is_unreadable_and_exits_zero(ceiling_repo, tmp_path, form):
    outside = tmp_path / "outside"
    _put(outside, "line_ratchet.json", json.dumps({"lib/a.py": 10}).encode())
    if form.startswith("leaf"):
        target = {"leaf-loop": "line_ratchet.json", "leaf-outside": outside / "line_ratchet.json", "leaf-dangling": "gone.json"}[form]
        _link_ratchet(ceiling_repo, target)
    else:
        shutil.rmtree(ceiling_repo / "tests" / "fork_freeze")
        (ceiling_repo / "tests" / "fork_freeze").symlink_to("fork_freeze" if form == "parent-loop" else outside)
    for named in (RATCHET, str(ceiling_repo / RATCHET), "tests/./fork_freeze/line_ratchet.json"):
        _assert_cli_refused(_run_cli(ceiling_repo, named), RATCHET)
        _assert_cli_refused(_run_cli(ceiling_repo, named, "lib/b.py"), RATCHET)


@pytest.mark.parametrize("pointing", ["inside", "outside"])
@pytest.mark.parametrize("named", [RATCHET, "lib/a.py"])
def test_cli_a_link_removed_by_dotdot_folding_still_refuses_the_path_as_written(ceiling_repo, tmp_path, pointing, named):
    (tmp_path / "outside").mkdir()
    (ceiling_repo / "lnk").symlink_to("lib" if pointing == "inside" else tmp_path / "outside")
    written = f"lnk/../{named}"
    _assert_cli_refused(_run_cli(ceiling_repo, written), named)
    _assert_cli_refused(_run_cli(ceiling_repo, written, "lib/b.py"), named, {"lib/b.py": _label_9(3, 3)})
    if pointing == "inside":
        absolute = str(ceiling_repo / "lnk" / ".." / named)
        _assert_cli_refused(_run_cli(ceiling_repo, absolute), named)


def test_cli_the_ordinary_dotdot_folding_with_no_link_gives_the_row_and_no_unreadable_line(ceiling_repo):
    for named in ("lib/../lib/a.py", "tests/../lib/a.py", str(ceiling_repo / "lib" / ".." / "lib" / "a.py")):
        run = _run_cli(ceiling_repo, named)
        assert run.returncode == 0, run.stderr
        lines = run.stdout.splitlines()
        assert f"lib/a.py\t{_label_9(10, 3)}" in lines and not [line for line in lines if line.startswith("unreadable")]
    run = _run_cli(ceiling_repo, "tests/../tests/fork_freeze/line_ratchet.json", "lib/b.py")
    assert run.returncode == 0, run.stderr
    assert f"lib/b.py\t{_label_9(3, 3)}" in run.stdout.splitlines() and "unreadable" not in run.stdout


def test_cli_a_link_to_a_key_file_outside_the_checkout_is_unreadable_for_rule_9_and_a_non_key_still_raises(ceiling_repo, tmp_path):
    (tmp_path / "out.py").write_bytes(THREE_LINES)
    (ceiling_repo / "lib" / "a.py").unlink()
    (ceiling_repo / "lib" / "a.py").symlink_to(tmp_path / "out.py")
    _assert_cli_refused(_run_cli(ceiling_repo, "lib/a.py", "lib/b.py"), "lib/a.py", {"lib/b.py": _label_9(3, 3)})
    (ceiling_repo / "lib" / "plain.py").unlink()
    (ceiling_repo / "lib" / "plain.py").symlink_to(tmp_path / "out.py")
    run = _run_cli(ceiling_repo, "lib/plain.py")
    assert run.returncode == 2 and "outside the repository" in run.stderr


def test_a_link_in_the_checkout_does_not_change_the_other_rules_for_the_path_it_leads_to(ceiling_repo):
    (ceiling_repo / "lib" / "alias.py").symlink_to("a.py")
    _put(ceiling_repo, "tests/fork_freeze/dormant_modules.json", b'{"lib/a.py": "d"}')
    report = _owned_9(ceiling_repo, "lib/alias.py")
    assert [(h.path, h.rules) for h in report.hints if h.path == "lib/a.py"] == [("lib/a.py", (8,))]
    assert report.counts[8] == 1 and report.counts[9] == 0


@pytest.mark.parametrize("error, after_open", [
    (PermissionError(13, "denied"), False),
    (OSError(5, "input/output error"), False),
    (OSError(5, "input/output error"), True),
    (IsADirectoryError(21, "is a directory"), True),
])
def test_an_owned_key_file_whose_read_raises_is_unreadable_and_the_other_row_stays(ceiling_repo, monkeypatch, error, after_open):
    _raise_on_list_access(monkeypatch, "a.py", error, after_open)
    report = _owned_9(ceiling_repo, "lib/a.py", "lib/b.py")
    assert _rows_9(report) == {"lib/b.py": (3, 3)} and report.unreadable == ("lib/a.py",)


def test_an_owned_key_file_is_read_whole_with_no_size_limit_and_no_text_decoding(ceiling_repo):
    _put(ceiling_repo, "lib/a.py", b"\xff\x00\n" * 300000 + b"tail")
    _ratchet(ceiling_repo, {"lib/a.py": 300000})
    assert _rows_9(_owned_9(ceiling_repo, "lib/a.py")) == {"lib/a.py": (300000, 300001)}
    assert _lines_9(_owned_9(ceiling_repo, "lib/a.py")) == [f"lib/a.py\t{_label_9(300000, 300001)}"]


@pytest.mark.parametrize("dump", [
    lambda mapping: json.dumps(mapping, ensure_ascii=True).encode(),
    lambda mapping: json.dumps(mapping, ensure_ascii=False).encode("utf-8"),
])
def test_a_multibyte_key_matches_a_multibyte_path_whether_written_directly_or_escaped(ceiling_repo, dump):
    name = "lib/é日本.py"
    _put(ceiling_repo, name, b"a\nb\n")
    (ceiling_repo / RATCHET).write_bytes(dump({"_reasons": {}, name: 7, "lib/é.py": 1}))
    report = _owned_9(ceiling_repo, name)
    assert _rows_9(report) == {name: (7, 2)} and _lines_9(report) == [f"{name}\t{_label_9(7, 2)}"]


def test_a_nul_in_a_key_is_a_key_that_matches_no_file_and_stops_nothing(ceiling_repo):
    (ceiling_repo / RATCHET).write_bytes(b'{"lib/a.py\\u0000": 5, "lib/\\u0000a.py": 5, "lib/a.py": 10}')
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {"lib/a.py": (10, 3)} and report.unreadable == ()


def test_a_duplicate_key_in_the_ratchet_takes_the_last_value_as_json_does(ceiling_repo):
    (ceiling_repo / RATCHET).write_bytes(b'{"lib/a.py": 4, "lib/a.py": 12}')
    assert _rows_9(_owned_9(ceiling_repo, "lib/a.py")) == {"lib/a.py": (12, 3)}


def test_a_very_large_ceiling_is_an_integer_like_any_other(ceiling_repo):
    big = 10 ** 30
    (ceiling_repo / RATCHET).write_text('{"lib/a.py": %d}' % big)
    report = _owned_9(ceiling_repo, "lib/a.py")
    assert _rows_9(report) == {"lib/a.py": (big, 3)}
    assert _lines_9(report) == [f"lib/a.py\t{_label_9(big, 3)}"]


def test_the_rule_9_row_comes_after_the_rule_8_row_of_the_same_file_and_both_count(ceiling_repo):
    _put(ceiling_repo, "tests/fork_freeze/dormant_modules.json", b'{"lib/a.py": "d", "lib/b.py": "d"}')
    _put(ceiling_repo, "tests/fork_dormant_skips.txt", b"")
    report = _owned_9(ceiling_repo, "lib/b.py", "lib/a.py", "lib/plain.py")
    rows = [(h.path, h.rules) for h in report.hints if h.path.startswith("lib/")]
    assert rows == [("lib/a.py", (8,)), ("lib/a.py", (9,)), ("lib/b.py", (8,)), ("lib/b.py", (9,))]
    lines = [line for line in hints.format_report(report) if line.startswith("lib/")]
    assert lines == [
        f"lib/a.py\t{LABEL_8}{MODULES})", f"lib/a.py\t{_label_9(10, 3)}",
        f"lib/b.py\t{LABEL_8}{MODULES})", f"lib/b.py\t{_label_9(3, 3)}",
    ]
    assert report.counts[8] == 2 and report.counts[9] == 2
    assert [line for line in hints.format_report(report) if line.startswith("# rule 8") or line.startswith("# rule 9")] == [
        COUNT_8 + "2", COUNT_9 + "2"]


def test_rule_9_changes_nothing_in_rules_1_to_8_rows_labels_counts_or_order(ceiling_repo):
    _put(ceiling_repo, "docs/n.md", b"See lib/a.py and lib/b.py.\n")
    _put(ceiling_repo, "tests/test_pin.py", b"import lib.a\n")
    _put(ceiling_repo, "tests/fork_freeze/dormant_modules.json", b'{"lib/a.py": "d"}')
    with_ratchet = hints.find_hints(ceiling_repo, ["lib/a.py", "lib/b.py", "lib/plain.py"], ["x"])
    (ceiling_repo / RATCHET).write_text('{"_reasons": {"lib/a.py": "why", "lib/b.py": "why"}}')
    without = hints.find_hints(ceiling_repo, ["lib/a.py", "lib/b.py", "lib/plain.py"], ["x"])
    drop = lambda lines: [line for line in lines if "\trule 9 (" not in line and not line.startswith("# rule 9")]
    assert drop(hints.format_report(with_ratchet)) == drop(hints.format_report(without))
    assert [h for h in with_ratchet.hints if 9 not in h.rules] == list(without.hints)
    assert {r: c for r, c in with_ratchet.counts.items() if r != 9} == {r: c for r, c in without.counts.items() if r != 9}
    assert with_ratchet.counts[9] == 2 and without.counts[9] == 0


def test_the_whole_report_lists_rule_9_rows_in_path_order_with_the_other_rows_and_the_count_lines(ceiling_repo):
    _put(ceiling_repo, "docs/n.md", b"See lib/a.py.\n")
    report = _owned_9(ceiling_repo, "lib/b.py", "lib/a.py")
    assert hints.format_report(report) == [
        "docs/n.md\trule 3 (names owned path)",
        f"lib/a.py\t{_label_9(10, 3)}",
        f"lib/b.py\t{_label_9(3, 3)}",
        f"{RATCHET}\trule 3 (names owned path)",
        "# rule 1 (test imports owned module): 0",
        "# rule 2 (imports name from owned module): 0",
        "# rule 3 (names owned path): 2",
        "# rule 4 (quoted key): 0",
        "# rule 5 (saved example): 0",
        "# rule 6 (whole-answer comparison): 0",
        "# rule 7 (calls a named function): 0",
        "# rule 8 (dormant list): 0",
        "# rule 9 (line ceiling): 2",
        "# rule 10 (check lanes): 0",
    ]


def test_a_hint_stored_by_the_previous_version_has_no_ceiling_or_lines_and_prints_as_before():
    old = hints.Hint("lib/a.py", (8,), (), False, False, 0, "", (MODULES,))
    assert (old.ceiling, old.line_count) == (0, 0)
    report = hints.Report((hints.Hint("lib/b.py", (1, 3)), old), {rule: 0 for rule in hints.RULE_NAMES})
    assert hints.format_report(report)[:2] == [
        "lib/b.py\trule 1 (test imports owned module); rule 3 (names owned path)", f"lib/a.py\t{LABEL_8}{MODULES})"]
    assert hints.Report((old,), {}).unreadable == ()


def test_rule_9_writes_no_file_and_changes_no_list_whatever_the_ratchet_holds(ceiling_repo, tmp_path, capsys):
    script = _load_script()
    for raw in (None, b"{", (ceiling_repo / RATCHET).read_bytes()):
        if raw is None:
            (ceiling_repo / RATCHET).unlink()
        else:
            (ceiling_repo / RATCHET).write_bytes(raw)
        before, outside = _snapshot(ceiling_repo), _snapshot(tmp_path)
        _owned_9(ceiling_repo, "lib/a.py", "lib/gone.py", "_reasons")
        assert script.main(["--root", str(ceiling_repo), "--owned", "lib/a.py", "--owned", "lib/b.py"]) == 0
        capsys.readouterr()
        assert _snapshot(ceiling_repo) == before and _snapshot(tmp_path) == outside


def test_the_script_prints_the_rule_9_row_and_count_and_the_command_exits_zero(ceiling_repo):
    run = _run_cli(ceiling_repo, "lib/a.py", "lib/b.py", "lib/plain.py")
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}", f"lib/b.py\t{_label_9(3, 3)}"]
    assert lines[-2] == COUNT_9 + "2"
    plain = _run_cli(ceiling_repo, "lib/plain.py")
    assert plain.returncode == 0 and plain.stdout.splitlines()[-2] == COUNT_9 + "0"


def test_the_script_exits_zero_and_names_the_ratchet_when_it_is_unreadable(ceiling_repo):
    (ceiling_repo / RATCHET).write_bytes(b"[]")
    run = _run_cli(ceiling_repo, "lib/a.py")
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines()[-4:] == [COUNT_8 + "0", COUNT_9 + "0", COUNT_10 + "0", "# unreadable: 1"]
    assert UNREADABLE_RATCHET in run.stdout.splitlines()


def test_the_script_help_describes_rule_9_for_the_text_path_and_owned_and_keeps_its_arguments(capsys):
    script = _load_script()
    with pytest.raises(SystemExit) as stop:
        script.main(["--help"])
    assert stop.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "rules 1 to 10" in text and "rules 1 to 9" not in text
    assert "line ceiling" in text and RATCHET in text
    assert text.lower().count("rule 9") >= 3
    for option in ("--owned PATH", "--key VALUE", "--symbol NAME", "--root ROOT"):
        assert option in text
    for wrong in (["--ceiling", "1", "x"], ["--ratchet", "r", "x"]):
        with pytest.raises(SystemExit) as refused:
            script.main(wrong)
        assert refused.value.code == 2


def test_the_real_repository_owning_kanban_db_gives_one_rule_9_row_with_the_real_ceiling_and_count():
    ceiling = json.loads((REAL_ROOT / RATCHET).read_text(encoding="utf-8"))["hermes_cli/kanban_db.py"]
    data = (REAL_ROOT / "hermes_cli" / "kanban_db.py").read_bytes()
    expected = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    report = hints.find_hints(REAL_ROOT, ["hermes_cli/kanban_db.py"])
    assert [h for h in report.hints if 9 in h.rules] == [hints.Hint("hermes_cli/kanban_db.py", (9,), ceiling=ceiling, line_count=expected)]
    assert report.counts[9] == 1 and expected > 0 and isinstance(ceiling, int)
    assert f"hermes_cli/kanban_db.py\t{_label_9(ceiling, expected)}" in hints.format_report(report)
    assert hints.format_report(report)[-2] == COUNT_9 + "1"


def test_the_real_repository_owning_the_module_of_this_card_gives_no_rule_9_row():
    report = hints.find_hints(REAL_ROOT, ["hermes_cli/kanban_scope_hints.py"])
    assert _rows_9(report) == {} and report.counts[9] == 0
    assert hints.format_report(report)[-2] == COUNT_9 + "0"


# ---------------------------------------------------------------------------
# Rule 9 classifies an owned input by the path itself, never by where a link points
# ---------------------------------------------------------------------------

READER_9 = "lib/reader_a.py"
SUB_READER_9 = "lib/reader_sub.py"


@pytest.fixture
def link_repo(ceiling_repo):
    """``ceiling_repo`` plus a folder ``lib/sub`` with a module, a reader of ``lib/a.py`` and a reader of ``lib/sub/mod.py``."""
    _put(ceiling_repo, "lib/sub/mod.py", b"def f():\n    return 1\n")
    _put(ceiling_repo, READER_9, b"from lib.a import x\n")
    _put(ceiling_repo, SUB_READER_9, b"from lib.sub.mod import f\n")
    return ceiling_repo


def _link_9(root: Path, rel: str, kind: str) -> None:
    target = {"dir": "sub", "root": os.pardir, "file": "b.py", "dangling": "missing"}[kind] if rel.startswith("lib/") else (
        {"dir": "lib/sub", "root": ".", "file": "lib/b.py", "dangling": "missing"}[kind])
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).symlink_to(target)


def _keys_9(root: Path, *extra: str, **values: int) -> None:
    mapping = {"lib/a.py": 10, "lib/b.py": 3, **{name: 5 for name in extra}, **values}
    _ratchet(root, mapping)


def _cli_9(root: Path, *owned: str) -> list[str]:
    run = _run_cli(root, *owned)
    assert run.returncode == 0, run.stderr
    return run.stdout.splitlines()


def _non_rule_9(lines: list[str]) -> list[str]:
    return [line for line in lines if "\trule 9 (" not in line and not line.startswith(COUNT_9)
            and not line.startswith("unreadable\t") and not line.startswith("# unreadable")]


LINK_KINDS = [("lib/dirlink", "dir"), ("rootlink", "root"), ("lib/rootlink", "root"), ("lib/dirlink", "file"),
              ("lib/dirlink", "dangling")]
REFUSED_LINK_KINDS = [("lib/dirlink", "dir"), ("rootlink", "root"), ("lib/rootlink", "root")]


@pytest.mark.parametrize("name, kind", REFUSED_LINK_KINDS)
def test_an_exact_named_link_that_points_at_a_folder_or_the_checkout_gets_the_refusal_of_any_other_key_input(link_repo, name, kind):
    _link_9(link_repo, name, kind)
    _keys_9(link_repo, name)
    lines = _cli_9(link_repo, name)
    assert f"unreadable\t{name}" in lines
    assert not [line for line in lines if "\trule 9 (" in line]
    assert lines[-1] == "# unreadable: 1" and lines[-3] == COUNT_9 + "0"


@pytest.mark.parametrize("name, kind", LINK_KINDS)
def test_an_exact_named_link_gets_the_same_refusal_whatever_it_points_at(link_repo, name, kind):
    _link_9(link_repo, name, kind)
    _keys_9(link_repo, name)
    lines = _cli_9(link_repo, name)
    assert [line for line in lines if line.startswith("unreadable\t")] == [f"unreadable\t{name}"]
    assert lines[-1] == "# unreadable: 1"


@pytest.mark.parametrize("name, kind", REFUSED_LINK_KINDS)
def test_other_rule_9_inputs_still_give_their_rows_beside_a_named_link_to_a_folder_or_the_checkout(link_repo, name, kind):
    _link_9(link_repo, name, kind)
    _keys_9(link_repo, name)
    for owned in ((name, "lib/a.py", "lib/b.py"), ("lib/a.py", name, "lib/b.py"), ("lib/a.py", "lib/b.py", name)):
        lines = _cli_9(link_repo, *owned)
        assert [line for line in lines if "\trule 9 (" in line] == [
            f"lib/a.py\t{_label_9(10, 3)}", f"lib/b.py\t{_label_9(3, 3)}"]
        assert f"unreadable\t{name}" in lines and lines[-3] == COUNT_9 + "2" and lines[-1] == "# unreadable: 1"


@pytest.mark.parametrize("name, kind", [("lib/dirlink", "dir"), ("rootlink", "root"), ("lib/dirlink", "file"),
                                        ("lib/dirlink", "dangling")])
def test_a_named_link_that_is_not_a_key_gives_no_row_and_no_unreadable_line_and_hides_nothing(link_repo, name, kind):
    _link_9(link_repo, name, kind)
    _keys_9(link_repo)
    lines = _cli_9(link_repo, "lib/a.py", name)
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}"]
    assert not [line for line in lines if line.startswith("unreadable\t")]
    assert lines[-2] == COUNT_9 + "1"


def test_two_links_to_the_checkout_and_a_folder_beside_a_key_file_keep_its_row_and_name_each_refused_link_once(link_repo):
    _link_9(link_repo, "rootlink", "root")
    _link_9(link_repo, "lib/dirlink", "dir")
    _keys_9(link_repo, "rootlink", "lib/dirlink")
    lines = _cli_9(link_repo, "rootlink", "lib/dirlink", "lib/dirlink", "lib/a.py")
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}"]
    assert [line for line in lines if line.startswith("unreadable\t")] == ["unreadable\tlib/dirlink", "unreadable\trootlink"]


def test_a_named_link_with_a_multibyte_name_is_refused_like_any_other(link_repo):
    name = "lib/ünï-链接"
    _link_9(link_repo, name, "dir")
    _keys_9(link_repo, name)
    lines = _cli_9(link_repo, "lib/a.py", name)
    assert f"unreadable\t{name}" in lines and f"lib/a.py\t{_label_9(10, 3)}" in lines


def test_a_real_folder_and_a_name_written_as_a_folder_are_still_folders_that_give_no_row_and_no_refusal(link_repo):
    _link_9(link_repo, "lib/dirlink", "dir")
    _keys_9(link_repo, "lib/sub", "lib/dirlink")
    lines = _cli_9(link_repo, "lib/sub", "lib/dirlink/", "lib/a.py")
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}"]
    assert not [line for line in lines if line.startswith("unreadable\t")]


def test_an_owned_dot_still_owns_the_whole_checkout_and_lists_nothing_beside_a_link(link_repo):
    _link_9(link_repo, "rootlink", "root")
    _keys_9(link_repo, "rootlink")
    lines = _cli_9(link_repo, ".", "rootlink", "lib/a.py")
    assert [line for line in lines if "\t" in line] == []
    assert lines[-2] == COUNT_9 + "0"


def test_rules_1_to_8_for_a_link_to_a_folder_still_own_that_folder(link_repo):
    _link_9(link_repo, "lib/dirlink", "dir")
    _keys_9(link_repo)
    assert _non_rule_9(_cli_9(link_repo, "lib/dirlink")) == _non_rule_9(_cli_9(link_repo, "lib/sub"))
    assert any(line.startswith(SUB_READER_9 + "\t") for line in _cli_9(link_repo, "lib/dirlink"))
    for key in ("lib/dirlink", "lib/sub"):
        _keys_9(link_repo, key)
        assert _non_rule_9(_cli_9(link_repo, "lib/dirlink")) == _non_rule_9(_cli_9(link_repo, "lib/sub"))


def test_rules_1_to_8_for_a_link_to_the_checkout_still_list_nothing_whether_or_not_it_is_a_key(link_repo):
    _link_9(link_repo, "rootlink", "root")
    for keyed in (False, True):
        _keys_9(link_repo, *(["rootlink"] if keyed else []))
        lines = _cli_9(link_repo, "rootlink", "lib/a.py")
        assert not [line for line in _non_rule_9(lines) if "\t" in line]
    assert any(line.startswith(READER_9 + "\t") for line in _cli_9(link_repo, "lib/a.py"))


def test_a_named_key_whose_examination_raises_is_refused_and_keeps_the_other_rows(link_repo, monkeypatch):
    _link_9(link_repo, "lib/dirlink", "dir")
    _keys_9(link_repo, "lib/dirlink")
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        if str(path).endswith("dirlink"):
            raise PermissionError(13, "denied", str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(hints.os, "lstat", lstat)
    report = hints.find_hints(link_repo, ["lib/a.py", "lib/dirlink"])
    assert _rows_9(report) == {"lib/a.py": (10, 3)} and report.unreadable == ("lib/dirlink",)


def test_a_name_with_a_nul_is_refused_as_it_was_and_is_not_taken_for_a_folder(link_repo):
    with pytest.raises(ValueError):
        hints.find_hints(link_repo, ["lib/a.py", "lib/dirlink\x00"])
    assert _rows_9(hints.find_hints(link_repo, ["lib/a.py"])) == {"lib/a.py": (10, 3)}


def test_an_empty_owned_name_is_the_checkout_and_keeps_owning_everything(link_repo):
    _link_9(link_repo, "rootlink", "root")
    _keys_9(link_repo, "rootlink")
    report = hints.find_hints(link_repo, ["", "rootlink", "lib/a.py"])
    assert report.hints == () and report.unreadable == () and set(report.counts.values()) == {0}


# ---------------------------------------------------------------------------
# Rule 9: an exact key below a linked parent, and explicit checkout-root ownership
# ---------------------------------------------------------------------------


def _parent_link_9(root: Path, leaf: str) -> None:
    """``alias`` is a link to the folder ``tgt``; ``tgt/item.py`` is a folder or a 3-line file."""
    (root / "tgt").mkdir()
    (root / "alias").symlink_to("tgt")
    if leaf == "dir":
        (root / "tgt" / "item.py").mkdir()
    else:
        _put(root, "tgt/item.py", THREE_LINES)


@pytest.mark.parametrize("leaf", ["dir", "file"])
def test_an_exact_key_below_a_linked_parent_is_refused_whatever_is_at_its_destination(link_repo, leaf):
    _parent_link_9(link_repo, leaf)
    _keys_9(link_repo, "alias/item.py")
    lines = _cli_9(link_repo, "alias/item.py", "lib/a.py")
    assert [line for line in lines if line.startswith("unreadable\t")] == ["unreadable\talias/item.py"]
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}"]
    assert lines[-3] == COUNT_9 + "1" and lines[-1] == "# unreadable: 1"


def test_an_exact_key_below_a_linked_parent_keeps_the_other_rows_in_any_order(link_repo):
    _parent_link_9(link_repo, "dir")
    _keys_9(link_repo, "alias/item.py")
    for owned in (("alias/item.py", "lib/a.py", "lib/b.py"), ("lib/a.py", "alias/item.py", "lib/b.py"),
                  ("lib/a.py", "lib/b.py", "alias/item.py")):
        lines = _cli_9(link_repo, *owned)
        assert [line for line in lines if "\trule 9 (" in line] == [
            f"lib/a.py\t{_label_9(10, 3)}", f"lib/b.py\t{_label_9(3, 3)}"]
        assert f"unreadable\talias/item.py" in lines and lines[-1] == "# unreadable: 1"


def test_a_name_below_a_linked_parent_that_is_not_a_key_gives_no_row_and_no_refusal(link_repo):
    _parent_link_9(link_repo, "dir")
    _keys_9(link_repo)
    lines = _cli_9(link_repo, "alias/item.py", "lib/a.py")
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}"]
    assert not [line for line in lines if line.startswith("unreadable\t")]


def test_a_name_written_as_a_folder_below_a_linked_parent_is_still_a_folder(link_repo):
    _parent_link_9(link_repo, "dir")
    _keys_9(link_repo, "alias/item.py")
    lines = _cli_9(link_repo, "alias/item.py/", "lib/a.py")
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}"]
    assert not [line for line in lines if line.startswith("unreadable\t")]


def test_a_multibyte_exact_key_below_a_linked_parent_is_refused(link_repo):
    (link_repo / "tgt-链接").mkdir()
    (link_repo / "ünï").symlink_to("tgt-链接")
    (link_repo / "tgt-链接" / "ключ.py").mkdir()
    _keys_9(link_repo, "ünï/ключ.py")
    lines = _cli_9(link_repo, "ünï/ключ.py", "lib/a.py")
    assert "unreadable\tünï/ключ.py" in lines and f"lib/a.py\t{_label_9(10, 3)}" in lines


def test_a_real_folder_key_below_a_real_parent_is_still_a_folder_with_no_refusal(link_repo):
    (link_repo / "real" / "item.py").mkdir(parents=True)
    _keys_9(link_repo, "real/item.py")
    lines = _cli_9(link_repo, "real/item.py", "lib/a.py")
    assert [line for line in lines if "\trule 9 (" in line] == [f"lib/a.py\t{_label_9(10, 3)}"]
    assert not [line for line in lines if line.startswith("unreadable\t")]


def _root_alias_9(root: Path, kind: str) -> str:
    """The written alias of the checkout: an absolute link outside it, or an in-checkout link to a child then ``..``."""
    if kind == "outside":
        (root.parent / "outside-link").symlink_to(root)
        return str(root.parent / "outside-link")
    (root / "childlink").symlink_to("lib")
    return "childlink/.."


@pytest.mark.parametrize("kind", ["outside", "below"])
def test_a_link_that_resolves_to_the_checkout_does_not_hide_a_directly_named_key(link_repo, kind):
    alias = _root_alias_9(link_repo, kind)
    _keys_9(link_repo)
    for owned in ((alias, "lib/a.py"), ("lib/a.py", alias), (alias, "lib/a.py", "lib/b.py")):
        lines = _cli_9(link_repo, *owned)
        rows = [line for line in lines if "\trule 9 (" in line]
        assert rows == [f"lib/a.py\t{_label_9(10, 3)}"] + ([f"lib/b.py\t{_label_9(3, 3)}"] if "lib/b.py" in owned else [])
        assert not [line for line in lines if line.startswith("unreadable\t")]
        assert lines[-2] == COUNT_9 + str(len(rows))


@pytest.mark.parametrize("kind", ["outside", "below"])
def test_a_link_that_resolves_to_the_checkout_still_lists_nothing_for_rules_1_to_8(link_repo, kind):
    alias = _root_alias_9(link_repo, kind)
    _keys_9(link_repo)
    lines = _cli_9(link_repo, alias, "lib/a.py")
    assert [line for line in _non_rule_9(lines) if "\t" in line] == []
    assert hints.find_hints(link_repo, [alias, "lib/a.py"]).counts[8] == 0


@pytest.mark.parametrize("spelling", [".", "", "lib/..", "ABS"])
def test_the_written_checkout_root_still_owns_the_whole_checkout_and_lists_nothing(link_repo, spelling):
    _keys_9(link_repo)
    owned = str(link_repo) if spelling == "ABS" else spelling
    lines = _cli_9(link_repo, owned, "lib/a.py")
    assert [line for line in lines if "\t" in line] == []
    assert lines[-2] == COUNT_9 + "0"


def test_a_written_dot_still_owns_everything_beside_a_link_alias_of_the_checkout(link_repo):
    alias = _root_alias_9(link_repo, "below")
    _keys_9(link_repo)
    lines = _cli_9(link_repo, ".", alias, "lib/a.py")
    assert [line for line in lines if "\t" in line] == [] and lines[-2] == COUNT_9 + "0"


def test_a_written_dot_still_owns_everything_when_the_root_option_is_itself_a_link(link_repo, tmp_path):
    (tmp_path / "rootspelling").symlink_to(link_repo)
    _keys_9(link_repo)
    run = subprocess.run([sys.executable, str(SCRIPT), "--root", str(tmp_path / "rootspelling"), "--owned", ".", "--owned", "lib/a.py"],
                         env={"PATH": os.environ.get("PATH", "")}, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    assert [line for line in run.stdout.splitlines() if "\t" in line] == []


# ---------------------------------------------------------------------------
# Rule 8 folder: tests/fork_freeze/dormant_modules.d, one JSON object per *.json file
# ---------------------------------------------------------------------------

FOLDER = "tests/fork_freeze/dormant_modules.d"
FOLDER_ROW = f"{LABEL_8}{FOLDER})"


def _folder_file(root: Path, name: str, text: str | bytes = None, **entries) -> Path:
    path = root / FOLDER / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if text is None:
        text = json.dumps(entries)
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return path


def test_rule_8_gives_a_row_for_a_module_recorded_only_in_the_folder(dormant_repo, capsys):
    _folder_file(dormant_repo, "agent__only_here.py.json", **{"agent/only_here.py": "d" * 64})
    report = _rule_8(dormant_repo, "agent/only_here.py", "agent/live.py")
    assert _rows_8(report) == {"agent/only_here.py": (FOLDER,)} and report.unreadable == ()
    assert report.counts[8] == 1
    assert f"agent/only_here.py\t{FOLDER_ROW}" in hints.format_report(report)
    script = _load_script()
    assert script.main(["--root", str(dormant_repo), "--owned", "agent/only_here.py", "--owned", "agent/live.py"]) == 0
    assert capsys.readouterr().out.splitlines() == hints.format_report(report)


def test_a_module_recorded_in_the_main_list_and_the_folder_is_one_row_counted_once(dormant_repo):
    _folder_file(dormant_repo, "agent__dormant_mod.py.json", **{"agent/dormant_mod.py": "d" * 64})
    _folder_file(dormant_repo, "tests__test_both.py.json", **{"tests/test_both.py": "d" * 64})
    _folder_file(dormant_repo, "tests__test_skipped.py.json", **{"tests/test_skipped.py": "d" * 64})
    report = _rule_8(dormant_repo, "agent/dormant_mod.py", "tests/test_both.py", "tests/test_skipped.py", "agent/dormant_mod.py")
    assert _rows_8(report) == {
        "agent/dormant_mod.py": (MODULES, FOLDER),
        "tests/test_both.py": (SKIPS, MODULES, FOLDER),
        "tests/test_skipped.py": (SKIPS, FOLDER),
    }
    assert [h.path for h in report.hints if 8 in h.rules].count("agent/dormant_mod.py") == 1
    assert report.counts[8] == 3 and len(_lines_8(report)) == 3


def test_two_folder_files_recording_one_module_are_one_row(dormant_repo):
    _folder_file(dormant_repo, "a.json", **{"agent/twice.py": "d"})
    _folder_file(dormant_repo, "b.json", **{"agent/twice.py": "d"})
    report = _rule_8(dormant_repo, "agent/twice.py")
    assert _rows_8(report) == {"agent/twice.py": (FOLDER,)} and report.counts[8] == 1


def test_other_names_in_the_folder_are_ignored_even_when_they_are_not_valid_json(dormant_repo):
    _folder_file(dormant_repo, "README.md", "# not json {{{\n")
    _folder_file(dormant_repo, "agent__readme_key.py.txt", **{"agent/readme_key.py": "d"})
    _folder_file(dormant_repo, "notes.json.bak", "][")
    _folder_file(dormant_repo, "UPPER.JSON", "][")
    _folder_file(dormant_repo, "agent__real.py.json", **{"agent/real.py": "d"})
    (dormant_repo / FOLDER / "sub.json").mkdir()
    _folder_file(dormant_repo, "agent__in_readme.py.md", **{"agent/in_readme.py": "d"})
    report = _rule_8(dormant_repo, "agent/readme_key.py", "agent/in_readme.py", "agent/real.py")
    assert _rows_8(report) == {"agent/real.py": (FOLDER,)} and report.unreadable == ()


def test_a_missing_folder_has_no_entries_and_is_not_an_error(dormant_repo):
    assert not (dormant_repo / FOLDER).exists()
    report = _rule_8(dormant_repo, "agent/dormant_mod.py", "agent/only_here.py")
    assert _rows_8(report) == {"agent/dormant_mod.py": (MODULES,)} and report.unreadable == ()
    assert FOLDER not in hints.format_report(report)[-1]


def test_a_missing_folder_and_a_missing_main_list_have_no_entries_either(tmp_path):
    root = tmp_path / "checkout"
    _write(root / ".git" / "config", "")
    report = _rule_8(root, "agent/only_here.py")
    assert _rows_8(report) == {} and report.unreadable == () and report.counts[8] == 0


def test_an_empty_folder_and_an_empty_object_have_no_entries(dormant_repo):
    (dormant_repo / FOLDER).mkdir()
    assert _rows_8(_rule_8(dormant_repo, "agent/only_here.py")) == {} and _rule_8(dormant_repo, "agent/only_here.py").unreadable == ()
    _folder_file(dormant_repo, "empty.json", "{}")
    report = _rule_8(dormant_repo, "agent/only_here.py")
    assert _rows_8(report) == {} and report.unreadable == ()


def test_a_folder_file_is_read_as_one_object_whatever_its_entry_count_or_values(dormant_repo):
    _folder_file(dormant_repo, "many.json", '{"agent/a.py": null, "agent/b.py": [1], "agent/c.py": {"x": "agent/d.py"}}')
    report = _rule_8(dormant_repo, "agent/a.py", "agent/b.py", "agent/c.py", "agent/d.py")
    assert _rows_8(report) == {p: (FOLDER,) for p in ("agent/a.py", "agent/b.py", "agent/c.py")}


@pytest.mark.parametrize("raw", BAD_MODULE_LISTS.values(), ids=BAD_MODULE_LISTS.keys())
def test_a_folder_file_that_cannot_be_parsed_names_the_folder_as_unreadable(dormant_repo, raw):
    _folder_file(dormant_repo, "bad.json", raw)
    _folder_file(dormant_repo, "agent__good.py.json", **{"agent/good.py": "d"})
    report = _rule_8(dormant_repo, "tests/test_both.py", "agent/dormant_mod.py", "agent/good.py")
    assert _rows_8(report) == {
        "tests/test_both.py": (SKIPS, MODULES), "agent/dormant_mod.py": (MODULES,), "agent/good.py": (FOLDER,)}
    assert FOLDER in report.unreadable and set(report.unreadable) <= {FOLDER, f"{FOLDER}/bad.json"}
    lines = hints.format_report(report)
    assert f"unreadable\t{FOLDER}" in lines and lines[-1] == f"# unreadable: {len(report.unreadable)}" and lines[-4] == COUNT_8 + "3"


def test_a_folder_file_with_a_nul_in_text_or_in_a_key(dormant_repo):
    _folder_file(dormant_repo, "nul_key.json", '{"agent/a\\u0000b.py": "d", "agent/live.py": "d"}')
    report = _rule_8(dormant_repo, "agent/live.py", "agent/dormant_mod.py")
    assert _rows_8(report) == {"agent/live.py": (FOLDER,), "agent/dormant_mod.py": (MODULES,)} and report.unreadable == ()
    _folder_file(dormant_repo, "nul_text.json", b'{"agent/x.py": "d"}\x00')
    assert _rule_8(dormant_repo, "agent/live.py").unreadable == (FOLDER,)


def test_multibyte_folder_file_names_and_keys_match(dormant_repo):
    _write(dormant_repo / "agent" / "über.py", "x = 1\n")
    _write(dormant_repo / "agent" / "\U0001f600.py", "x = 1\n")
    _folder_file(dormant_repo, "agent__über.py.json", '{"agent/über.py": "d"}')
    _folder_file(dormant_repo, "emoji.json", '{"agent/\\ud83d\\ude00.py": "d"}')
    _folder_file(dormant_repo, "日本語.json", '{"agent/日本語.py": "d"}')
    report = _rule_8(dormant_repo, "agent/über.py", "agent/\U0001f600.py", "agent/日本語.py")
    assert _rows_8(report) == {"agent/über.py": (FOLDER,), "agent/\U0001f600.py": (FOLDER,), "agent/日本語.py": (FOLDER,)}
    assert report.unreadable == ()


@pytest.mark.parametrize("error", [PermissionError(13, "denied"), OSError(5, "input/output error")])
@pytest.mark.parametrize("after_open", [False, True], ids=["open raises", "read raises after a successful open"])
def test_a_folder_file_whose_read_raises_names_the_folder_as_unreadable(dormant_repo, monkeypatch, error, after_open):
    _folder_file(dormant_repo, "agent__only_here.py.json", **{"agent/only_here.py": "d"})
    _folder_file(dormant_repo, "agent__other.py.json", **{"agent/other.py": "d"})
    _raise_on_list_access(monkeypatch, "agent__only_here.py.json", error, after_open)
    report = _rule_8(dormant_repo, "agent/only_here.py", "agent/other.py", "agent/dormant_mod.py")
    assert report.unreadable == (FOLDER,)
    assert _rows_8(report) == {"agent/other.py": (FOLDER,), "agent/dormant_mod.py": (MODULES,)}


def test_a_folder_that_cannot_be_listed_names_the_folder_as_unreadable(dormant_repo, monkeypatch):
    _folder_file(dormant_repo, "agent__only_here.py.json", **{"agent/only_here.py": "d"})
    real = os.listdir

    def listing(path="."):
        if Path(os.fspath(path)).name == "dormant_modules.d":
            raise PermissionError(13, "denied")
        return real(path)

    monkeypatch.setattr(os, "listdir", listing)
    report = _rule_8(dormant_repo, "agent/only_here.py", "agent/dormant_mod.py")
    assert report.unreadable == (FOLDER,) and _rows_8(report) == {"agent/dormant_mod.py": (MODULES,)}


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need privileges on Windows")
@pytest.mark.parametrize("form", ["to a file inside", "to a file outside", "dangling", "to a folder", "to the folder itself"])
def test_a_link_named_like_a_json_file_in_the_folder_names_the_folder_as_unreadable(dormant_repo, tmp_path, form):
    folder = dormant_repo / FOLDER
    _folder_file(dormant_repo, "agent__good.py.json", **{"agent/good.py": "d"})
    _write(dormant_repo / "kept" / "list", '{"agent/linked.py": "d"}')
    _write(tmp_path / "outside" / "list", '{"agent/linked.py": "d"}')
    target = {
        "to a file inside": dormant_repo / "kept" / "list", "to a file outside": tmp_path / "outside" / "list",
        "dangling": tmp_path / "nowhere", "to a folder": tmp_path / "outside", "to the folder itself": folder,
    }[form]
    (folder / "linked.json").symlink_to(target)
    report = _rule_8(dormant_repo, "agent/linked.py", "agent/good.py")
    assert report.unreadable == (FOLDER,) and _rows_8(report) == {"agent/good.py": (FOLDER,)}


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need privileges on Windows")
def test_a_link_with_another_name_in_the_folder_is_ignored(dormant_repo, tmp_path):
    _write(tmp_path / "outside" / "list", '{"agent/linked.py": "d"}')
    (dormant_repo / FOLDER).mkdir()
    (dormant_repo / FOLDER / "README.md").symlink_to(tmp_path / "outside" / "list")
    (dormant_repo / FOLDER / "dangling.txt").symlink_to(tmp_path / "nowhere")
    report = _rule_8(dormant_repo, "agent/linked.py")
    assert _rows_8(report) == {} and report.unreadable == ()


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need privileges on Windows")
@pytest.mark.parametrize("what", ["the folder", "its parent"])
def test_a_link_as_the_folder_or_on_its_path_names_the_folder_as_unreadable(dormant_repo, tmp_path, what):
    _write(tmp_path / "away" / "dormant_modules.d" / "agent__only_here.py.json", '{"agent/only_here.py": "d"}')
    if what == "the folder":
        (dormant_repo / FOLDER).symlink_to(tmp_path / "away" / "dormant_modules.d")
    else:
        (dormant_repo / "tests" / "fork_freeze" / "dormant_modules.json").rename(tmp_path / "away" / "dormant_modules.json")
        shutil.rmtree(dormant_repo / "tests" / "fork_freeze")
        (dormant_repo / "tests" / "fork_freeze").symlink_to(tmp_path / "away")
    report = _rule_8(dormant_repo, "agent/only_here.py")
    assert _rows_8(report) == {} and FOLDER in report.unreadable


def test_a_file_in_place_of_the_folder_names_the_folder_as_unreadable(dormant_repo):
    _write(dormant_repo / FOLDER, '{"agent/only_here.py": "d"}')
    report = _rule_8(dormant_repo, "agent/only_here.py", "agent/dormant_mod.py")
    assert _rows_8(report) == {"agent/dormant_mod.py": (MODULES,)} and report.unreadable == (FOLDER,)


def test_the_folder_is_read_only_when_a_file_is_owned_by_name(dormant_repo, monkeypatch):
    _folder_file(dormant_repo, "bad.json", "][")
    assert _rule_8(dormant_repo, "agent").unreadable == ()
    assert _rule_8(dormant_repo, ".").unreadable == ()
    assert _rule_8(dormant_repo, "agent/live.py").unreadable == (FOLDER,)


def test_the_script_help_names_the_folder(capsys):
    script = _load_script()
    with pytest.raises(SystemExit):
        script.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert FOLDER in text and "tests/fork_freeze/dormant_modules.json" in text


def test_the_module_docstring_names_the_folder():
    assert FOLDER in " ".join(hints.__doc__.split())
