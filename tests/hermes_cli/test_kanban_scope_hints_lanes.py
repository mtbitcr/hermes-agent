"""Rule 10 of the scope hints: the check lanes that run each eligible owned or listed test file.

Every test builds a temporary checkout under ``tmp_path``. Marker names are formed at run time so that
this file is never a marked file itself, and the OS membership is compared with the real shared selector.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest

from hermes_cli import kanban_scope_hints as hints

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "kanban_scope_hints.py"
REAL_HELPER = REPO / "scripts" / "ci" / "list_os_marked_tests.py"

MAC = "mac" + "os_only"
WIN = "windows" + "_only"
LINUX_LABEL = "Linux test slices"
MAC_LABEL = "macOS-only lane"
WIN_LABEL = "Windows-only lane"
SKIP_PARTS = {"integration", "e2e", "docker"}
SKIP_LIST = "tests/fork_dormant_skips.txt"
OWNED = "hermes_cli/widget.py"


def _write(path: Path, text: str | bytes = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def _mark(*words: str) -> str:
    return "".join(f"@pytest.mark.{w}\n" for w in words) + "def test_it():\n    pass\n"


@pytest.fixture
def root(tmp_path):
    base = tmp_path / "repo"
    _write(base / "hermes_cli" / "__init__.py")
    _write(base / OWNED, "def build():\n    return 1\n")
    _write(base / "tests" / "__init__.py")
    return base


def _rule10(report) -> dict[str, tuple[str, ...]]:
    return {h.path: h.lanes for h in report.hints if h.rules == (10,)}


def _owned_rows(root: Path, *names: str) -> dict[str, tuple[str, ...]]:
    return _rule10(hints.find_hints(root, list(names)))


def _real_helper():
    spec = importlib.util.spec_from_file_location("os_marked_oracle", REAL_HELPER)
    module = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = saved
    return module


def _os_members(root: Path) -> dict[str, set[str]]:
    helper = _real_helper()
    return {m: {p.relative_to(root).as_posix() for p in helper.find_marked_files(m, root / "tests")} for m in (MAC, WIN)}


def _linux_ok(root: Path, rel: str) -> bool:
    if SKIP_PARTS.intersection(rel.split("/")[:-1]):
        return False
    listed = root / SKIP_LIST
    if listed.is_file():
        for line in listed.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and (root / line).resolve() == (root / rel).resolve():
                return False
    return True


def _oracle(root: Path) -> dict[str, tuple[str, ...]]:
    """The expected rule 10 rows for every real ``test_*.py`` file below ``tests/``."""
    members = _os_members(root)
    rows = {}
    for dirpath, _dirs, files in os.walk(root / "tests"):
        for name in files:
            full = Path(dirpath, name)
            rel = full.relative_to(root).as_posix()
            if not fnmatch(name, "test_*.py") or full.is_symlink() or not full.is_file():
                continue
            labels = tuple(
                label for label, on in (
                    (LINUX_LABEL, _linux_ok(root, rel)),
                    (MAC_LABEL, rel in members[MAC]),
                    (WIN_LABEL, rel in members[WIN]),
                ) if on)
            if labels:
                rows[rel] = labels
    return rows


def _snapshot(root: Path) -> list[tuple[str, str]]:
    entries = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath, name)
            if path.is_symlink():
                digest = "link:" + os.readlink(path)
            elif path.is_dir():
                digest = "dir"
            elif path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                digest = "special"
            entries.append((path.relative_to(root).as_posix(), digest))
    return sorted(entries)


def _lane_tree(root: Path, outside: Path) -> None:
    t = root / "tests"
    _write(t / "test_plain.py", "def test_a():\n    pass\n")
    _write(t / "test_win.py", _mark(WIN))
    _write(t / "test_mac.py", _mark(MAC))
    _write(t / "test_both.py", _mark(WIN, MAC))
    _write(t / "test_split.py", f"@pytest.mark.{MAC}\ndef test_a():\n    pass\n\n@pytest.mark.{WIN}\ndef test_b():\n    pass\n")
    _write(t / "test_lookalike.py", f"# {MAC}_extra and pre_{WIN} and {MAC}2\n")
    _write(t / "test_comment.py", f"# {MAC} only in a comment\n")
    _write(t / "test_string.py", f'X = "{WIN}"\n')
    _write(t / "sub" / "test_deep.py", _mark(WIN))
    _write(t / "e2e" / "test_e2e_mac.py", _mark(MAC))
    _write(t / "e2e" / "test_e2e_plain.py", "x = 1\n")
    _write(t / "e2e" / "nested" / "test_nested.py", "x = 1\n")
    _write(t / "integration" / "nested" / "test_i_win.py", _mark(WIN))
    _write(t / "docker" / "test_d.py", "x = 1\n")
    _write(t / "test_dormant_win.py", _mark(WIN))
    _write(t / "test_dormant2.py", _mark(MAC))
    _write(t / "test_dormant3.py", "x = 1\n")
    _write(t / "unicode_dir" / "test_日本語.py", f"# 日本語 {MAC}\n")
    _write(t / "helper_mark.py", _mark(MAC))
    _write(t / "conftest.py", _mark(WIN))
    _write(t / "test_nul.py", b"x = 1\x00\n" + f"# {WIN}\n".encode())
    _write(t / "test_badutf.py", b"\xff\xfe\n" + f"# {MAC}\n".encode())
    _write(t / "test_empty.py", "")
    _write(outside / "test_in_link.py", _mark(WIN))
    (t / "linkdir").symlink_to(outside, target_is_directory=True)
    _write(
        t / "fork_dormant_skips.txt",
        "# a comment\n\n  tests/test_dormant_win.py  \ntests/sub/../test_dormant2.py\n./tests/test_dormant3.py\n"
        "../outside_entry.py\ntests/missing_entry.py\n# tests/test_plain.py\n",
    )


@pytest.fixture
def lane_root(root, tmp_path):
    _lane_tree(root, tmp_path / "outside")
    return root


FAKE_HELPER = '''
LOG = {log!r}
def find_marked_files(marker, root):
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"{{__name__}}|{{marker}}|{{root}}\\n")
    return [p for p in sorted(root.rglob("test_*.py")) if marker in p.read_text(encoding="utf-8", errors="replace")]
if __name__ == "__main__":
    raise SystemExit(7)
'''


def _fake_helper(monkeypatch, tmp_path, source: str | None = None) -> Path:
    log = tmp_path / "fake_helper.log"
    text = FAKE_HELPER.format(log=str(log)) if source is None else source
    path = _write(tmp_path / "trusted" / "fake_helper.py", text)
    monkeypatch.setattr(hints, "_OS_HELPER", path)
    return log


# --- the rule and its labels -------------------------------------------------------------------------------------


def test_plain_owned_test_file_gets_only_the_linux_label_in_its_own_row(root):
    _write(root / "tests" / "test_plain.py", "def test_a():\n    pass\n")
    report = hints.find_hints(root, ["tests/test_plain.py"])
    assert [(h.path, h.rules, h.lanes) for h in report.hints] == [("tests/test_plain.py", (10,), (LINUX_LABEL,))]
    lines = hints.format_report(report)
    assert lines[0] == "tests/test_plain.py\trule 10 (check lanes: Linux test slices)"
    assert report.counts[10] == 1


def test_windows_marked_listed_file_gets_a_separate_row_after_its_older_row(root):
    _write(root / "tests" / "test_win_pin.py", "import hermes_cli.widget\n" + _mark(WIN))
    report = hints.find_hints(root, [OWNED])
    rows = [(h.path, h.rules) for h in report.hints]
    assert rows == [("tests/test_win_pin.py", (1,)), ("tests/test_win_pin.py", (10,))]
    lines = hints.format_report(report)
    assert lines[0] == "tests/test_win_pin.py\trule 1 (test imports owned module)"
    assert lines[1] == "tests/test_win_pin.py\trule 10 (check lanes: Linux test slices, Windows-only lane)"


def test_macos_marked_file_and_both_markers_and_stable_label_order(root):
    _write(root / "tests" / "test_mac.py", _mark(MAC))
    _write(root / "tests" / "test_both.py", _mark(WIN, MAC))
    rows = _owned_rows(root, "tests/test_mac.py", "tests/test_both.py")
    assert rows == {
        "tests/test_both.py": (LINUX_LABEL, MAC_LABEL, WIN_LABEL),
        "tests/test_mac.py": (LINUX_LABEL, MAC_LABEL),
    }
    assert list(rows) == sorted(rows)


def test_a_linux_only_marked_file_gets_only_the_linux_label(root):
    _write(root / "tests" / "gateway" / "test_release.py", "import hermes_cli.widget\n" + _mark("linux" + "_only"))
    report = hints.find_hints(root, [OWNED])
    assert [(h.path, h.rules, h.lanes) for h in report.hints] == [
        ("tests/gateway/test_release.py", (1,), ()),
        ("tests/gateway/test_release.py", (10,), (LINUX_LABEL,)),
    ]
    assert hints.format_report(report)[1] == "tests/gateway/test_release.py\trule 10 (check lanes: Linux test slices)"


def test_separate_item_marks_for_the_two_os_lanes_give_both_labels(root):
    _write(root / "tests" / "test_split.py", f"@pytest.mark.{WIN}\ndef test_b():\n    pass\n\n@pytest.mark.{MAC}\ndef test_a():\n    pass\n")
    assert _owned_rows(root, "tests/test_split.py") == {"tests/test_split.py": (LINUX_LABEL, MAC_LABEL, WIN_LABEL)}


def test_whole_word_lookalike_gives_no_os_label_and_text_in_a_comment_or_string_does(root):
    _write(root / "tests" / "test_lookalike.py", f"# {MAC}_extra pre_{WIN} {MAC}2\n")
    _write(root / "tests" / "test_comment.py", f"# {MAC} in a comment\n")
    _write(root / "tests" / "test_string.py", f'X = "{WIN}"\n')
    rows = _owned_rows(root, "tests/")
    assert rows == {
        "tests/test_comment.py": (LINUX_LABEL, MAC_LABEL),
        "tests/test_lookalike.py": (LINUX_LABEL,),
        "tests/test_string.py": (LINUX_LABEL, WIN_LABEL),
    }


def test_rows_match_the_real_selector_and_the_runner_rules_on_a_full_tree(lane_root):
    expected = _oracle(lane_root)
    assert expected["tests/e2e/test_e2e_mac.py"] == (MAC_LABEL,)
    assert expected["tests/test_split.py"] == (LINUX_LABEL, MAC_LABEL, WIN_LABEL)
    assert "tests/test_dormant_win.py" not in expected and "tests/e2e/test_e2e_plain.py" not in expected
    report = hints.find_hints(lane_root, ["tests/"])
    assert _rule10(report) == expected
    assert report.counts[10] == len(expected)
    assert [h.path for h in report.hints] == sorted(expected)
    assert report.unreadable == ()


def test_linux_excluded_subdirectories_keep_an_os_only_file_and_drop_unmarked_ones(lane_root):
    rows = _owned_rows(lane_root, "tests/")
    assert rows["tests/e2e/test_e2e_mac.py"] == (MAC_LABEL,)
    assert rows["tests/integration/nested/test_i_win.py"] == (WIN_LABEL,)
    for rel in ("tests/e2e/test_e2e_plain.py", "tests/e2e/nested/test_nested.py", "tests/docker/test_d.py"):
        assert rel not in rows


def test_dormant_marked_file_has_no_row_and_the_skip_list_spellings_all_match(lane_root):
    rows = _owned_rows(lane_root, "tests/")
    for rel in ("tests/test_dormant_win.py", "tests/test_dormant2.py", "tests/test_dormant3.py"):
        assert rel not in rows
    assert "tests/test_plain.py" in rows  # only named on a comment line of the list


def test_multibyte_nul_and_invalid_utf8_files_and_an_empty_file(lane_root):
    rows = _owned_rows(lane_root, "tests/")
    assert rows["tests/unicode_dir/test_日本語.py"] == (LINUX_LABEL, MAC_LABEL)
    assert rows["tests/test_nul.py"] == (LINUX_LABEL, WIN_LABEL)
    assert rows["tests/test_badutf.py"] == (LINUX_LABEL, MAC_LABEL)
    assert rows["tests/test_empty.py"] == (LINUX_LABEL,)
    formatted = hints.format_report(hints.find_hints(lane_root, ["tests/unicode_dir/"]))
    assert formatted[0] == "tests/unicode_dir/test_日本語.py\trule 10 (check lanes: Linux test slices, macOS-only lane)"


# --- which paths are candidates ------------------------------------------------------------------------------


def test_helper_row_rule_7_row_and_folder_files_are_candidates_and_unlisted_tests_are_not(root):
    _write(root / "tests" / "test_pin.py", "import hermes_cli.widget\n")
    _write(root / "tests" / "test_helper.py", "from tests import test_pin\n")
    _write(root / "tests" / "test_caller.py", "def test_c():\n    build()\n")
    _write(root / "tests" / "test_unlisted.py", "x = 1\n")
    report = hints.find_hints(root, [OWNED], symbols=["build"])
    by_path = {h.path: [x.rules for x in report.hints if x.path == h.path] for h in report.hints}
    assert by_path["tests/test_helper.py"] == [(), (10,)]
    assert by_path["tests/test_caller.py"] == [(7,), (10,)]
    assert by_path["tests/test_pin.py"] == [(1,), (10,)]
    assert "tests/test_unlisted.py" not in by_path
    assert report.counts[10] == 3


def test_a_path_with_several_earlier_rows_gets_its_rule_10_row_last(root):
    _write(
        root / "tests" / "test_multi.py",
        "import hermes_cli.widget\n\ndef test_m():\n    assert x == {1: 2}\n    owner_payload_example(unknown_name, 'k')\n    build()\n",
    )
    report = hints.find_hints(root, [OWNED], symbols=["build"])
    rules = [h.rules for h in report.hints if h.path == "tests/test_multi.py"]
    assert len(rules) >= 4
    assert rules[-1] == (10,) and rules.count((10,)) == 1
    assert (7,) in rules and (6,) in rules and (5,) in rules


def test_folder_ownership_gives_the_files_of_the_folder_one_row_each(root):
    _write(root / "tests" / "pkg" / "test_a.py", "x = 1\n")
    _write(root / "tests" / "pkg" / "deep" / "test_b.py", "x = 1\n")
    _write(root / "tests" / "pkg" / "notes.txt", "x\n")
    assert _owned_rows(root, "tests/pkg") == {
        "tests/pkg/deep/test_b.py": (LINUX_LABEL,),
        "tests/pkg/test_a.py": (LINUX_LABEL,),
    }


def test_one_row_per_distinct_path_however_the_path_is_written(root):
    _write(root / "tests" / "test_p.py", "x = 1\n")
    report = hints.find_hints(root, ["tests/test_p.py", "./tests/test_p.py", "tests/../tests/test_p.py", "tests/"])
    assert [h.path for h in report.hints] == ["tests/test_p.py"]
    assert report.counts[10] == 1


def test_non_candidates_missing_folder_non_test_name_and_outside_tests(root):
    _write(root / "tests" / "helper.py", "x = 1\n")
    _write(root / "tests" / "conftest.py", "x = 1\n")
    _write(root / "tests" / "test_notes.txt", "x\n")
    _write(root / "tests" / "Test_upper.py", "x = 1\n")
    _write(root / "tests" / "test_dir.py" / "inner.txt", "x\n")
    _write(root / "scripts" / "test_tool.py", "x = 1\n")
    _write(root / "hermes_cli" / "tests" / "test_nested.py", "x = 1\n")
    _write(root / "tests-js" / "test_js.py", "x = 1\n")
    names = [
        "tests/helper.py", "tests/conftest.py", "tests/test_notes.txt", "tests/Test_upper.py", "tests/test_missing.py",
        "tests/test_dir.py", "scripts/test_tool.py", "hermes_cli/tests/test_nested.py", "tests-js/test_js.py",
    ]
    report = hints.find_hints(root, names)
    assert _rule10(report) == {}
    assert report.counts[10] == 0
    assert hints.format_report(report)[-1] == "# rule 10 (check lanes): 0"


def test_whole_checkout_early_return_has_a_zero_count_and_no_row(lane_root):
    report = hints.find_hints(lane_root, ["."])
    assert report.hints == ()
    assert report.counts[10] == 0
    assert "# rule 10 (check lanes): 0" in hints.format_report(report)


def test_zero_and_nonzero_count_lines_follow_rule_9_and_precede_unreadable(root):
    _write(root / "tests" / "test_p.py", "x = 1\n")
    zero = hints.format_report(hints.find_hints(root, [OWNED]))
    assert zero[-2:] == ["# rule 9 (line ceiling): 0", "# rule 10 (check lanes): 0"]
    one = hints.format_report(hints.find_hints(root, ["tests/test_p.py"]))
    assert one[-1] == "# rule 10 (check lanes): 1"


def test_a_candidate_whose_lstat_raises_is_not_a_candidate(root, monkeypatch):
    _write(root / "tests" / "test_ok.py", "x = 1\n")
    _write(root / "tests" / "test_boom.py", "x = 1\n")
    real = os.lstat

    def fake(path, *a, **k):
        if str(path).endswith("test_boom.py"):
            raise PermissionError(13, "denied", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(os, "lstat", fake)
    assert _owned_rows(root, "tests/test_ok.py", "tests/test_boom.py") == {"tests/test_ok.py": (LINUX_LABEL,)}


# --- the dormant list ----------------------------------------------------------------------------------------


def test_missing_skip_list_has_no_entries(root):
    _write(root / "tests" / "test_a.py", _mark(WIN))
    report = hints.find_hints(root, ["tests/test_a.py"])
    assert _rule10(report) == {"tests/test_a.py": (LINUX_LABEL, WIN_LABEL)}
    assert report.unreadable == ()


def test_empty_skip_list_has_no_entries(root):
    _write(root / "tests" / "test_a.py", "x = 1\n")
    _write(root / SKIP_LIST, "")
    assert _owned_rows(root, "tests/test_a.py") == {"tests/test_a.py": (LINUX_LABEL,)}


def test_multibyte_and_nul_entries_in_the_skip_list(root):
    _write(root / "tests" / "test_日.py", _mark(MAC))
    _write(root / "tests" / "test_a.py", "x = 1\n")
    _write(root / SKIP_LIST, "tests/test_日.py\n")
    assert _owned_rows(root, "tests/") == {"tests/test_a.py": (LINUX_LABEL,)}
    _write(root / SKIP_LIST, "tests/te\x00st.py\ntests/test_a.py\n")
    # the shared selector cannot read an entry with a NUL, so only the Linux label is claimed
    assert _owned_rows(root, "tests/") == {"tests/test_日.py": (LINUX_LABEL,)}


def _failing_list(root: Path, kind: str, tmp_path: Path) -> None:
    target = root / SKIP_LIST
    if kind == "folder":
        target.mkdir(parents=True)
    elif kind == "symlink":
        _write(tmp_path / "real_list.txt", "")
        target.symlink_to(tmp_path / "real_list.txt")
    elif kind == "not_utf8":
        _write(target, b"\xff\xfe\n")
    elif kind == "pipe" and hasattr(os, "mkfifo"):
        target.parent.mkdir(parents=True, exist_ok=True)
        os.mkfifo(target)
    elif kind == "pipe":
        pytest.skip("no mkfifo")


@pytest.mark.parametrize("kind", ["folder", "symlink", "not_utf8", "pipe"])
def test_refused_or_unreadable_skip_list_gives_no_lane_claims_and_the_unreadable_line(root, tmp_path, kind):
    _write(root / "tests" / "test_a.py", _mark(WIN))
    _write(root / "tests" / "test_pin.py", "import hermes_cli.widget\n")
    _failing_list(root, kind, tmp_path)
    report = hints.find_hints(root, [OWNED, "tests/test_a.py"])
    assert _rule10(report) == {}
    assert report.counts[10] == 0
    assert report.unreadable == (SKIP_LIST,)
    assert ("tests/test_pin.py", (1,)) in [(h.path, h.rules) for h in report.hints]
    assert f"unreadable\t{SKIP_LIST}" in hints.format_report(report)


def test_a_skip_list_read_that_raises_is_unreadable(root, monkeypatch):
    _write(root / "tests" / "test_a.py", "x = 1\n")
    real = hints._read_list_file

    def fake(base, rel):
        if rel == SKIP_LIST:
            raise PermissionError(13, "denied", rel)
        return real(base, rel)

    monkeypatch.setattr(hints, "_read_list_file", fake)
    report = hints.find_hints(root, ["tests/", "tests/test_a.py"])
    assert _rule10(report) == {} and report.unreadable == (SKIP_LIST,)


def test_an_unreadable_skip_list_is_not_read_when_there_is_no_candidate(root, tmp_path):
    _failing_list(root, "folder", tmp_path)
    report = hints.find_hints(root, ["hermes_cli/"])
    assert report.unreadable == () and report.counts[10] == 0


# --- loading the trusted helper ------------------------------------------------------------------------------


def test_this_file_is_in_no_os_file_list_and_the_scope_module_copies_no_marker_matcher():
    helper = _real_helper()
    for marker in (MAC, WIN):
        assert Path(__file__).resolve() not in [p.resolve() for p in helper.find_marked_files(marker, REPO / "tests")]
    source = Path(hints.__file__).read_text(encoding="utf-8")
    assert "find_marked_files" in source and "re.escape(marker)" not in source and 'rglob("test_*.py")' not in source


def test_helper_source_is_in_the_tool_tree_not_the_inspected_checkout():
    assert hints._OS_HELPER == Path(hints.__file__).resolve().parents[1] / "scripts" / "ci" / "list_os_marked_tests.py"
    assert hints._OS_HELPER == REAL_HELPER


def test_a_helper_in_the_inspected_checkout_never_runs_and_nothing_is_written(root, tmp_path):
    sentinel = tmp_path / "evil_ran"
    evil = f"open({str(sentinel)!r}, 'w').write('x')\ndef find_marked_files(marker, root):\n    return list(root.rglob('test_*.py'))\n"
    _write(root / "scripts" / "ci" / "list_os_marked_tests.py", evil)
    _write(root / "tests" / "test_a.py", "x = 1\n")
    _write(root / "tests" / "test_b.py", _mark(WIN))
    before = _snapshot(root)
    ci_dir = REAL_HELPER.parent
    cache_before = sorted(os.listdir(ci_dir))
    rows = _owned_rows(root, "tests/")
    assert not sentinel.exists()
    assert rows == {"tests/test_a.py": (LINUX_LABEL,), "tests/test_b.py": (LINUX_LABEL, WIN_LABEL)}
    assert _snapshot(root) == before
    assert sorted(os.listdir(ci_dir)) == cache_before


def test_the_helper_is_called_as_a_module_with_the_marker_and_the_tests_folder(root, tmp_path, monkeypatch):
    log = _fake_helper(monkeypatch, tmp_path)
    _write(root / "tests" / "test_a.py", _mark(MAC))
    rows = _owned_rows(root, "tests/test_a.py")
    assert rows == {"tests/test_a.py": (LINUX_LABEL, MAC_LABEL)}
    tests = str((root / "tests").resolve())
    assert log.read_text(encoding="utf-8").splitlines() == [
        f"_kanban_scope_os_marked|{MAC}|{tests}",
        f"_kanban_scope_os_marked|{WIN}|{tests}",
    ]
    assert not (tmp_path / "trusted" / "__pycache__").exists()


@pytest.mark.parametrize("source", [
    "def find_marked_files(marker, root:\n",
    "x = 1\n",
    "raise RuntimeError('no')\n",
    "def find_marked_files(marker, root):\n    raise OSError('read')\n",
    "def find_marked_files(marker, root):\n    raise ValueError('nul')\n",
    "find_marked_files = 3\n",
])
def test_an_unloadable_or_failing_helper_falls_back_to_linux_labels(root, tmp_path, monkeypatch, source):
    _fake_helper(monkeypatch, tmp_path, source)
    _write(root / "tests" / "test_a.py", _mark(MAC, WIN))
    report = hints.find_hints(root, ["tests/test_a.py"])
    assert _rule10(report) == {"tests/test_a.py": (LINUX_LABEL,)}
    assert report.unreadable == ()


def test_a_missing_trusted_helper_falls_back_to_linux_labels(root, tmp_path, monkeypatch):
    monkeypatch.setattr(hints, "_OS_HELPER", tmp_path / "absent" / "list_os_marked_tests.py")
    _write(root / "tests" / "test_a.py", _mark(MAC))
    _write(root / "tests" / "e2e" / "test_b.py", _mark(MAC))
    report = hints.find_hints(root, ["tests/"])
    assert _rule10(report) == {"tests/test_a.py": (LINUX_LABEL,)}
    assert report.unreadable == ()


def test_a_distribution_without_the_helper_still_runs_the_cli(root, tmp_path):
    dist = tmp_path / "dist"
    _write(dist / "hermes_cli" / "__init__.py")
    shutil.copy(REPO / "hermes_cli" / "kanban_scope_hints.py", dist / "hermes_cli" / "kanban_scope_hints.py")
    (dist / "scripts").mkdir()
    shutil.copy(SCRIPT, dist / "scripts" / "kanban_scope_hints.py")
    _write(root / "tests" / "test_a.py", _mark(MAC))
    run = subprocess.run(
        [sys.executable, "-B", str(dist / "scripts" / "kanban_scope_hints.py"), "--root", str(root), "--owned", "tests/test_a.py"],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines()[0] == "tests/test_a.py\trule 10 (check lanes: Linux test slices)"
    assert "# rule 10 (check lanes): 1" in run.stdout.splitlines()


# --- a tree the helper must not read ---------------------------------------------------------------------------


def _tree_with_unsafe_entry(root: Path, tmp_path: Path, kind: str) -> None:
    _write(root / "tests" / "test_a.py", _mark(WIN))
    target = root / "tests" / "sub" / "test_unsafe.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    if kind == "file_link":
        _write(tmp_path / "linked_target.py", _mark(MAC))
        target.symlink_to(tmp_path / "linked_target.py")
    elif kind == "dir_link":
        (tmp_path / "linked_dir").mkdir()
        target.symlink_to(tmp_path / "linked_dir", target_is_directory=True)
    elif kind == "broken_link":
        target.symlink_to(tmp_path / "gone.py")
    elif kind == "pipe":
        os.mkfifo(target)


@pytest.mark.parametrize("kind", ["file_link", "dir_link", "broken_link", "pipe"])
def test_a_redirect_or_special_file_on_the_scan_paths_omits_the_os_labels_and_is_not_followed(root, tmp_path, monkeypatch, kind):
    if kind == "pipe" and not hasattr(os, "mkfifo"):
        pytest.skip("no mkfifo")
    log = _fake_helper(monkeypatch, tmp_path)
    _tree_with_unsafe_entry(root, tmp_path, kind)
    before = _snapshot(root)
    report = hints.find_hints(root, ["tests/"])
    assert _rule10(report) == {"tests/test_a.py": (LINUX_LABEL,)}
    assert not log.exists()
    assert report.unreadable == ()
    assert _snapshot(root) == before


def test_a_redirect_with_a_name_the_scan_never_opens_does_not_stop_the_os_labels(root, tmp_path):
    _write(tmp_path / "outside" / "test_in_link.py", _mark(WIN))
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "linkdir").symlink_to(tmp_path / "outside", target_is_directory=True)
    _write(root / "tests" / "test_a.py", _mark(WIN))
    rows = _owned_rows(root, "tests/")
    assert rows == {"tests/test_a.py": (LINUX_LABEL, WIN_LABEL)}
    assert rows == _oracle(root)


def test_a_directory_named_like_a_test_file_is_safe_and_not_a_candidate(root):
    _write(root / "tests" / "test_dir.py" / "test_inner.py", _mark(MAC))
    rows = _owned_rows(root, "tests/")
    assert rows == {"tests/test_dir.py/test_inner.py": (LINUX_LABEL, MAC_LABEL)}


def test_a_listing_failure_while_checking_the_tree_omits_the_os_labels(root, tmp_path, monkeypatch):
    log = _fake_helper(monkeypatch, tmp_path)
    _write(root / "tests" / "test_a.py", _mark(MAC))
    _write(root / "tests" / "sub" / "test_boom.py", "x = 1\n")
    real = os.lstat

    def fake(path, *a, **k):
        if str(path).endswith("sub/test_boom.py"):
            raise PermissionError(13, "denied", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(os, "lstat", fake)
    assert _owned_rows(root, "tests/test_a.py") == {"tests/test_a.py": (LINUX_LABEL,)}
    assert not log.exists()


# --- the earlier rules, the read-only guarantee and the command line ----------------------------------------------


def test_rules_1_to_9_and_their_counts_are_unchanged_by_rule_10(lane_root, monkeypatch):
    _write(lane_root / "tests" / "test_pin.py", "import hermes_cli.widget\n" + _mark(WIN))
    _write(lane_root / "tests" / "test_dormant_pin.py", "import hermes_cli.widget\n")
    _write(lane_root / SKIP_LIST, (lane_root / SKIP_LIST).read_text(encoding="utf-8") + "tests/test_dormant_pin.py\n")
    owned = [OWNED, "tests/test_plain.py", "tests/e2e/"]
    with_rule = hints.find_hints(lane_root, owned, symbols=["test_a"])
    monkeypatch.setattr(hints, "_lane_hints", lambda *a, **k: ([], []))
    without = hints.find_hints(lane_root, owned, symbols=["test_a"])
    older = [h for h in with_rule.hints if h.rules != (10,)]
    assert older == list(without.hints)
    assert {r: c for r, c in with_rule.counts.items() if r != 10} == {r: c for r, c in without.counts.items() if r != 10}
    assert with_rule.unreadable == without.unreadable
    assert with_rule.counts[10] == len(with_rule.hints) - len(without.hints) > 0
    old_lines = [line for line in hints.format_report(without) if not line.startswith("# rule 10")]
    new_lines = [line for line in hints.format_report(with_rule) if "rule 10 (check lanes:" not in line and not line.startswith("# rule 10")]
    assert new_lines == old_lines


def test_the_scope_read_writes_nothing_and_leaves_no_cache_file(lane_root):
    before = _snapshot(lane_root)
    hints.find_hints(lane_root, ["tests/", OWNED])
    assert _snapshot(lane_root) == before
    assert not list(lane_root.rglob("__pycache__"))


def test_a_hint_row_built_the_old_way_still_formats():
    report = hints.Report((hints.Hint("tests/test_x.py", (1,)),), {r: 0 for r in hints.RULE_NAMES})
    assert hints.format_report(report)[0] == "tests/test_x.py\trule 1 (test imports owned module)"


def test_rule_names_gain_only_rule_10():
    assert list(hints.RULE_NAMES)[-2:] == [9, 10]
    assert hints.RULE_NAMES[10] == "check lanes"
    assert hints.RULE_NAMES[9] == "line ceiling" and len(hints.RULE_NAMES) == 10


def _run_cli(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", str(SCRIPT), "--root", str(root), *args], capture_output=True, text=True, check=False)


def test_cli_prints_the_rule_10_row_and_count_line_and_keeps_exit_codes(root):
    _write(root / "tests" / "test_plain.py", "x = 1\n")
    run = _run_cli(root, "--owned", "tests/test_plain.py")
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines[0] == "tests/test_plain.py\trule 10 (check lanes: Linux test slices)"
    assert lines[-1] == "# rule 10 (check lanes): 1"
    zero = _run_cli(root, "--owned", OWNED)
    assert zero.returncode == 0 and zero.stdout.splitlines()[-1] == "# rule 10 (check lanes): 0"
    assert _run_cli(root).returncode == 2
    refused = _run_cli(root, "--owned", "../outside.py")
    assert refused.returncode == 2 and refused.stdout == ""
    assert not list(root.rglob("__pycache__"))


def test_cli_help_describes_rule_10_and_the_rule_range():
    run = subprocess.run([sys.executable, "-B", str(SCRIPT), "--help"], capture_output=True, text=True, check=False)
    assert run.returncode == 0
    text = " ".join(run.stdout.split())
    assert "rules 1 to 10" in text and "rules 1 to 9" not in text
    assert "Rule 10 (check lanes)" in text
    for label in (LINUX_LABEL, MAC_LABEL, WIN_LABEL):
        assert label in text
