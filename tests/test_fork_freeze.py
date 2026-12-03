"""Fork freeze checks: owner decision of 2026-10-04.

Fork code lands only in modules that run, and the large upstream files grow
only for a stated reason. These two checks read source files on purpose; the
owner exempted them from the AGENTS.md rule against source-reading and
change-detector tests. scripts/fork_dormant_modules.py regenerates
fork_freeze/dormant_modules.json during an upstream sync.
"""

import functools
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FREEZE = ROOT / "tests" / "fork_freeze"
DORMANT_MAIN = FREEZE / "dormant_modules.json"
DORMANT_FOLDER = FREEZE / "dormant_modules.d"
RATCHETED = (
    "hermes_cli/kanban_db.py",
    "gateway/platforms/api_server.py",
    "tools/kanban_tools.py",
    "plugins/kanban/dashboard/plugin_api.py",
    "cron/scheduler.py",
)


def _line_count(data: bytes) -> int:
    return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


@functools.lru_cache(maxsize=None)
def _dormant_script():
    spec = importlib.util.spec_from_file_location(
        "fork_dormant_modules", ROOT / "scripts" / "fork_dormant_modules.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dormant_modules():
    """The dormant list that scripts/fork_dormant_modules.py computes on this tree."""
    return _dormant_script().dormant_modules()


class _Members(list):
    """The (name, value) pairs of one JSON object, repeated names kept."""


def _reject_constant(name):
    raise ValueError(f"{name} is not JSON")


def _recorded_list(main_file, folder):
    """The recorded list: the main file united with each *.json file of the folder.

    Returns ({path: SHA-256}, [problems of the folder files and of paths recorded twice]).
    A missing folder counts as an empty folder.
    """
    main = json.loads(main_file.read_text(encoding="utf-8"))
    recorded, homes, problems = dict(main), {path: [main_file.name] for path in main}, []
    for file in sorted(folder.iterdir()) if folder.is_dir() else []:
        if not file.name.endswith(".json") or not file.is_file():
            continue
        label = f"{folder.name}/{file.name}"
        try:
            members = json.loads(file.read_text(encoding="utf-8"), object_pairs_hook=_Members, parse_constant=_reject_constant)
        except (OSError, ValueError, RecursionError):
            problems.append(f"{label} (not valid JSON)")
            continue
        if not isinstance(members, _Members):
            problems.append(f"{label} (not one JSON object with exactly one entry)")
            continue
        entries = dict(members)
        if len(members) != 1:
            problems.append(f"{label} (not one JSON object with exactly one entry)")
        else:
            expected = next(iter(entries)).replace("/", "__") + ".json"
            if file.name != expected:
                problems.append(f"{label} (name should be {expected})")
        for path, sha in entries.items():
            recorded.setdefault(path, sha)
            homes.setdefault(path, []).append(label)
    problems += [f"{path} (recorded twice: {', '.join(where)})" for path, where in sorted(homes.items()) if len(where) > 1]
    return recorded, problems


def test_dormant_modules_match_the_recorded_list():
    recorded, problems = _recorded_list(DORMANT_MAIN, DORMANT_FOLDER)
    current = _dormant_modules()
    problems += (
        [f"{path} (changed)" for path in sorted(recorded.keys() & current.keys()) if recorded[path] != current[path]]
        + [f"{path} (listed, but live or missing)" for path in sorted(recorded.keys() - current.keys())]
        + [f"{path} (dormant, but not listed)" for path in sorted(current.keys() - recorded.keys())]
    )
    if problems:
        pytest.fail(
            "the dormant module list differs from the tree: make the change in the live module, or regenerate the list with scripts/fork_dormant_modules.py and state the reason in the pull request. An entry is recorded in tests/fork_freeze/dormant_modules.json or as one file of its own in tests/fork_freeze/dormant_modules.d/ (see the README there).\n"
            + "\n".join(problems),
            pytrace=False,
        )


def test_large_upstream_files_stay_within_recorded_line_counts():
    recorded = json.loads((FREEZE / "line_ratchet.json").read_text(encoding="utf-8"))
    grown = []
    for path in RATCHETED:
        target = ROOT / path
        if path not in recorded:
            grown.append(f"{path}: not recorded in tests/fork_freeze/line_ratchet.json")
        elif not target.is_file():
            grown.append(f"{path}: missing, recorded {recorded[path]}")
        elif _line_count(target.read_bytes()) > recorded[path]:
            grown.append(f"{path}: {_line_count(target.read_bytes())} lines, recorded {recorded[path]}")
    if grown:
        pytest.fail(
            "put new code in its own module with a thin call here, or raise the number in this pull request and state the reason in its description.\n"
            + "\n".join(grown),
            pytrace=False,
        )


# --- the recorded list is the main file plus the files of dormant_modules.d ---

HASH_A, HASH_B, HASH_C = "a" * 64, "b" * 64, "c" * 64
PATH_A, PATH_B, PATH_C = "hermes_cli/mod_a.py", "tools/mod_b.py", "gateway/mod_c.py"
NAME_A, NAME_B = "hermes_cli__mod_a.py.json", "tools__mod_b.py.json"


def _entry(path, sha):
    return json.dumps({path: sha}).encode("utf-8")


def _check(monkeypatch, tmp_path, current, main, folder_files):
    """Run the real check on a temporary main file and folder (folder_files None: no folder).

    Returns the problem lines of the failure message, or None when it passes.
    """
    main_file = tmp_path / "dormant_modules.json"
    main_file.write_text(json.dumps(main), encoding="utf-8")
    folder = tmp_path / "dormant_modules.d"
    if folder_files is not None:
        folder.mkdir()
        for name, content in folder_files.items():
            if isinstance(content, dict):
                (folder / name).mkdir()
                for inner, inner_content in content.items():
                    (folder / name / inner).write_bytes(inner_content)
            else:
                (folder / name).write_bytes(content)
    monkeypatch.setitem(globals(), "DORMANT_MAIN", main_file)
    monkeypatch.setitem(globals(), "DORMANT_FOLDER", folder)
    monkeypatch.setitem(globals(), "_dormant_modules", lambda: dict(current))
    try:
        test_dormant_modules_match_the_recorded_list()
    except pytest.fail.Exception as exc:
        return str(exc).splitlines()[1:]
    return None


def test_folder_entry_counts_as_recorded(monkeypatch, tmp_path):
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {}, {NAME_A: _entry(PATH_A, HASH_A)}) is None


def test_recorded_list_is_the_union_of_main_file_and_folder(monkeypatch, tmp_path):
    current = {PATH_A: HASH_A, PATH_B: HASH_B}
    assert _check(monkeypatch, tmp_path, current, {PATH_B: HASH_B}, {NAME_A: _entry(PATH_A, HASH_A)}) is None


def test_three_checks_hold_on_the_union(monkeypatch, tmp_path):
    current = {PATH_A: HASH_A, PATH_B: HASH_B, PATH_C: HASH_C, "cron/mod_d.py": HASH_A, "agent/mod_e.py": HASH_B}
    main = {PATH_A: HASH_B, "tools/gone.py": HASH_A}  # changed in main; listed but live or missing in main
    folder = {
        NAME_B: _entry(PATH_B, HASH_C),  # changed in the folder
        "gateway__gone.py.json": _entry("gateway/gone.py", HASH_A),  # listed but live or missing in the folder
        "cron__mod_d.py.json": _entry("cron/mod_d.py", HASH_A),  # fine
    }
    assert _check(monkeypatch, tmp_path, current, main, folder) == [
        f"{PATH_A} (changed)",
        f"{PATH_B} (changed)",
        "gateway/gone.py (listed, but live or missing)",
        "tools/gone.py (listed, but live or missing)",
        "agent/mod_e.py (dormant, but not listed)",
        f"{PATH_C} (dormant, but not listed)",
    ]


def test_path_recorded_in_main_file_and_folder_fails(monkeypatch, tmp_path):
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {PATH_A: HASH_A}, {NAME_A: _entry(PATH_A, HASH_A)}) == [
        f"{PATH_A} (recorded twice: dormant_modules.json, dormant_modules.d/{NAME_A})",
    ]


def test_path_recorded_in_two_folder_files_fails(monkeypatch, tmp_path):
    folder = {NAME_A: _entry(PATH_A, HASH_A), "copy.json": _entry(PATH_A, HASH_A)}
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {}, folder) == [
        f"dormant_modules.d/copy.json (name should be {NAME_A})",
        f"{PATH_A} (recorded twice: dormant_modules.d/copy.json, dormant_modules.d/{NAME_A})",
    ]


INVALID_JSON = {
    "empty file": b"",
    "cut off": b'{"hermes_cli/mod_a.py": ',
    "plain text": b"not json",
    "not utf-8": b"\xff\xfe" + _entry(PATH_A, HASH_A),
    "byte order mark": b"\xef\xbb\xbf" + _entry(PATH_A, HASH_A),
    "NUL byte": b'{"hermes_cli/mod_a.py": "' + b"a" * 63 + b'\x00"}',
    "NUL only": b"\x00",
    "nested too deep": b"[" * 100_000,
    "NaN at top level": b"NaN",
    "Infinity at top level": b"Infinity",
    "-Infinity at top level": b"-Infinity",
    "NaN as the hash": b'{"hermes_cli/mod_a.py": NaN}',
    "Infinity as the hash": b'{"hermes_cli/mod_a.py": Infinity}',
    "-Infinity as the hash": b'{"hermes_cli/mod_a.py": -Infinity}',
    "NaN nested": b'{"hermes_cli/mod_a.py": {"x": [NaN]}}',
    "NaN as the path": b'{NaN: "a"}',
}


@pytest.mark.parametrize("content", INVALID_JSON.values(), ids=INVALID_JSON.keys())
def test_folder_file_with_invalid_json_fails(monkeypatch, tmp_path, content):
    assert _check(monkeypatch, tmp_path, {}, {}, {NAME_A: content}) == [
        f"dormant_modules.d/{NAME_A} (not valid JSON)",
    ]


def test_folder_file_that_cannot_be_read_fails_as_invalid_json(monkeypatch, tmp_path):
    real_read_text = Path.read_text

    def read_text(self, *args, **kwargs):
        if self.name == NAME_A:
            raise OSError("cannot read")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert _check(monkeypatch, tmp_path, {}, {}, {NAME_A: _entry(PATH_A, HASH_A)}) == [
        f"dormant_modules.d/{NAME_A} (not valid JSON)",
    ]


def test_directory_named_like_a_json_file_is_ignored(monkeypatch, tmp_path):
    folder = {NAME_A: _entry(PATH_A, HASH_A), "notes.json": {"README.md": b"notes"}, "empty.json": {}}
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {}, folder) is None


def test_folder_file_with_two_entries_fails(monkeypatch, tmp_path):
    two = json.dumps({PATH_A: HASH_A, PATH_B: HASH_B}).encode("utf-8")
    current = {PATH_A: HASH_A, PATH_B: HASH_B}
    assert _check(monkeypatch, tmp_path, current, {}, {NAME_A: two}) == [
        f"dormant_modules.d/{NAME_A} (not one JSON object with exactly one entry)",
    ]


REPEATED_MEMBERS = {
    "correct hash last": b'{"hermes_cli/mod_a.py": "' + b"b" * 64 + b'", "hermes_cli/mod_a.py": "' + b"a" * 64 + b'"}',
    "correct hash first": b'{"hermes_cli/mod_a.py": "' + b"a" * 64 + b'", "hermes_cli/mod_a.py": "' + b"b" * 64 + b'"}',
    "same hash twice": b'{"hermes_cli/mod_a.py": "' + b"a" * 64 + b'", "hermes_cli/mod_a.py": "' + b"a" * 64 + b'"}',
    "escaped spelling of the same name": b'{"hermes_cli/mod_a.py": "' + b"b" * 64 + b'", "hermes_cli\\/mod_a.py": "' + b"a" * 64 + b'"}',
}


@pytest.mark.parametrize("content", REPEATED_MEMBERS.values(), ids=REPEATED_MEMBERS.keys())
def test_folder_file_with_a_repeated_member_name_fails(monkeypatch, tmp_path, content):
    problems = _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {}, {NAME_A: content})
    assert f"dormant_modules.d/{NAME_A} (not one JSON object with exactly one entry)" in problems


def test_folder_file_with_a_repeated_member_name_and_the_correct_hash_last_fails_with_that_one_problem(monkeypatch, tmp_path):
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {}, {NAME_A: REPEATED_MEMBERS["correct hash last"]}) == [
        f"dormant_modules.d/{NAME_A} (not one JSON object with exactly one entry)",
    ]


@pytest.mark.parametrize("content", [b"{}", b"[]", b"null", b'"x"', b"0", b'[{"hermes_cli/mod_a.py": "a"}]'])
def test_folder_file_with_no_entry_or_no_object_fails(monkeypatch, tmp_path, content):
    assert _check(monkeypatch, tmp_path, {}, {}, {NAME_A: content}) == [
        f"dormant_modules.d/{NAME_A} (not one JSON object with exactly one entry)",
    ]


@pytest.mark.parametrize(
    "name", ["other.json", "hermes_cli_mod_a.py.json", "hermes_cli__mod_a.json", "HERMES_CLI__mod_a.py.json", ".json"],
)
def test_folder_file_with_wrong_name_fails(monkeypatch, tmp_path, name):
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {}, {name: _entry(PATH_A, HASH_A)}) == [
        f"dormant_modules.d/{name} (name should be {NAME_A})",
    ]


def test_folder_files_with_multibyte_paths_are_recorded_by_their_name(monkeypatch, tmp_path):
    path = "hermes_cli/modül_模块.py"
    name = "hermes_cli__modül_模块.py.json"
    assert _check(monkeypatch, tmp_path, {path: HASH_A}, {}, {name: _entry(path, HASH_A)}) is None
    (tmp_path / "wrong").mkdir()
    assert _check(monkeypatch, tmp_path / "wrong", {path: HASH_A}, {}, {"hermes_cli__modul.py.json": _entry(path, HASH_A)}) == [
        f"dormant_modules.d/hermes_cli__modul.py.json (name should be {name})",
    ]


def test_files_of_the_folder_that_are_not_json_files_are_ignored(monkeypatch, tmp_path):
    folder = {"README.md": b"\xff plain words", "notes.txt": b"{", NAME_A + ".bak": b"{", "notes.JSON": b"plain text", "X.Json": b"plain text"}
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {PATH_A: HASH_A}, folder) is None


@pytest.mark.parametrize("folder_files", [None, {}], ids=["missing folder", "empty folder"])
def test_missing_or_empty_folder_leaves_only_the_main_file(monkeypatch, tmp_path, folder_files):
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {PATH_A: HASH_A}, folder_files) is None
    (tmp_path / "unlisted").mkdir()
    assert _check(monkeypatch, tmp_path / "unlisted", {PATH_A: HASH_A, PATH_B: HASH_B}, {PATH_A: HASH_A}, folder_files) == [
        f"{PATH_B} (dormant, but not listed)",
    ]


@pytest.mark.parametrize("sha", ["not-a-sha", "", 5, None, ["a"], HASH_A.upper(), "a" * 63], ids=repr)
def test_folder_value_that_is_not_the_hash_follows_the_changed_check(monkeypatch, tmp_path, sha):
    assert _check(monkeypatch, tmp_path, {PATH_A: HASH_A}, {}, {NAME_A: _entry(PATH_A, sha)}) == [
        f"{PATH_A} (changed)",
    ]


def test_record_stored_by_the_previous_version_still_holds(monkeypatch, tmp_path):
    recorded = json.loads(DORMANT_MAIN.read_text(encoding="utf-8"))
    assert recorded
    assert _check(monkeypatch, tmp_path, recorded, recorded, None) is None


def test_failure_message_names_both_places_where_an_entry_is_recorded(monkeypatch, tmp_path):
    main_file = tmp_path / "dormant_modules.json"
    main_file.write_text("{}", encoding="utf-8")
    monkeypatch.setitem(globals(), "DORMANT_MAIN", main_file)
    monkeypatch.setitem(globals(), "DORMANT_FOLDER", tmp_path / "none")
    monkeypatch.setitem(globals(), "_dormant_modules", lambda: {PATH_A: HASH_A})
    with pytest.raises(pytest.fail.Exception) as raised:
        test_dormant_modules_match_the_recorded_list()
    first = str(raised.value).splitlines()[0]
    assert "tests/fork_freeze/dormant_modules.json" in first
    assert "tests/fork_freeze/dormant_modules.d/" in first


def test_folder_readme_says_how_a_card_records_its_module():
    text = (DORMANT_FOLDER / "README.md").read_text(encoding="utf-8")
    for word in ("dormant_modules.json", "SHA-256", "__", ".json", "upstream sync", "one"):
        assert word in text


# --- scripts/fork_dormant_modules.py writes the main file and empties the folder ---

COMPUTED = {PATH_A: HASH_A, PATH_B: HASH_B, "cron/modül_模块.py": HASH_C}


def _folder_copy(tmp_path):
    folder = tmp_path / "dormant_modules.d"
    folder.mkdir()
    (folder / "README.md").write_text("words\n", encoding="utf-8")
    (folder / "notes.txt").write_text("keep\n", encoding="utf-8")
    (folder / "notes.JSON").write_text("keep\n", encoding="utf-8")
    (folder / "X.Json").write_text("keep\n", encoding="utf-8")
    (folder / NAME_A).write_bytes(_entry(PATH_A, HASH_A))
    (folder / "cron__modül_模块.py.json").write_bytes(b"{}")
    (folder / "broken.json").write_bytes(b"\xff\x00")
    (folder / "dir.json").mkdir()
    return folder


def test_writer_writes_the_whole_list_and_removes_each_json_file_of_the_folder(tmp_path):
    folder, out = _folder_copy(tmp_path), tmp_path / "dormant_modules.json"
    out.write_text('{"old": "entry"}\n', encoding="utf-8")
    _dormant_script().write_recorded_list(COMPUTED, out, folder)
    assert out.read_bytes() == (json.dumps(COMPUTED, indent=2, sort_keys=True) + "\n").encode("utf-8")
    assert sorted(p.name for p in folder.iterdir()) == ["README.md", "X.Json", "dir.json", "notes.JSON", "notes.txt"]
    assert (folder / "README.md").read_text(encoding="utf-8") == "words\n"


def test_writer_with_a_missing_or_empty_folder_writes_the_main_file_only(tmp_path):
    script = _dormant_script()
    missing = tmp_path / "none.d"
    script.write_recorded_list(COMPUTED, tmp_path / "one.json", missing)
    assert not missing.exists()
    empty = tmp_path / "empty.d"
    empty.mkdir()
    script.write_recorded_list({}, tmp_path / "two.json", empty)
    assert (tmp_path / "two.json").read_text(encoding="utf-8") == "{}\n"
    assert list(empty.iterdir()) == []


def test_writer_keeps_the_folder_when_the_write_fails_after_the_file_is_open(monkeypatch, tmp_path):
    script, folder = _dormant_script(), _folder_copy(tmp_path)
    before = sorted(p.name for p in folder.iterdir())

    def broken_dumps(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(script.json, "dumps", broken_dumps)
    with pytest.raises(OSError, match="disk full"):
        script.write_recorded_list(COMPUTED, tmp_path / "dormant_modules.json", folder)
    assert sorted(p.name for p in folder.iterdir()) == before


def test_sync_script_main_writes_the_computed_list_and_folds_the_folder(monkeypatch, tmp_path, capsys):
    script, folder, out = _dormant_script(), _folder_copy(tmp_path), tmp_path / "dormant_modules.json"
    monkeypatch.setattr(script, "OUT", str(out))
    monkeypatch.setattr(script, "FOLDER", str(folder))
    monkeypatch.setattr(sys, "argv", ["fork_dormant_modules.py"])
    script.main()
    capsys.readouterr()
    assert json.loads(out.read_text(encoding="utf-8")) == script.dormant_modules()
    assert sorted(p.name for p in folder.iterdir()) == ["README.md", "X.Json", "dir.json", "notes.JSON", "notes.txt"]
