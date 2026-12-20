"""plan_scope sorts the scope hint report into own / must-pass / stop lists and one owner sentence.

Table rows build ``Hint`` rows directly; the release cases use a local fixture and the real checkout.
"""

from __future__ import annotations

import builtins
import copy
import json
import socket
import subprocess
from pathlib import Path

import pytest

from hermes_cli.kanban_scope_hints import Hint, Report, find_hints, plan_scope

REPO = Path(__file__).resolve().parents[2]
SKIPS = "tests/fork_dormant_skips.txt"
MODULES = "tests/fork_freeze/dormant_modules.json"
KEYS = ["own", "must_pass_with_no_edit", "stop_before_the_card", "owner_sentence"]
T = "tests/test_a.py"


def _report(*hints: Hint) -> Report:
    return Report(tuple(hints), {})


def _plan(*hints: Hint) -> dict:
    return plan_scope(_report(*hints))


def _lists(plan: dict) -> tuple[list, list, list]:
    return plan["own"], plan["must_pass_with_no_edit"], plan["stop_before_the_card"]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# Each row of the closed mapping: (hint, own, must_pass, stop)
MAPPING = [
    pytest.param(Hint(T, (1,)), [], [T], [], id="rule1"),
    pytest.param(Hint(T, (), imports_pinning_test=True), [], [T], [], id="pinning-helper-empty-rules"),
    pytest.param(Hint(T, (1, 3), ("k",)), [], [T], [], id="rule1-with-others"),
    pytest.param(Hint("lib/a.py", (2,)), [], [], [], id="rule2"),
    pytest.param(Hint(T, (3,)), [], [], [], id="rule3"),
    pytest.param(Hint(T, (4,), ("k",)), [], [], [], id="rule4"),
    pytest.param(Hint("tests/ex/a.json", (5,)), ["tests/ex/a.json"], [], [], id="rule5-resolved"),
    pytest.param(Hint("tests/ex/a.json", (5,), every_example=True), ["tests/ex/a.json"], [], [], id="rule5-every-example"),
    pytest.param(Hint(T, (5,), unresolved_line=7), [], [], [], id="rule5-unresolved"),
    pytest.param(Hint(T, (6,), unresolved_line=3), [T], [], [], id="rule6"),
    pytest.param(Hint("lib/x.py", (6,), unresolved_line=3), ["lib/x.py"], [], [], id="rule6-any-path"),
    pytest.param(Hint(T, (7,), symbol="f", unresolved_line=4), [], [T], [], id="rule7-test-path"),
    pytest.param(Hint("lib/caller.py", (7,), symbol="f", unresolved_line=4), [], [], [], id="rule7-other-path"),
    pytest.param(Hint("tests/helpers.txt", (7,), symbol="f", unresolved_line=4), [], [], [], id="rule7-not-python"),
    pytest.param(Hint("scripts/tests/x.py", (7,), symbol="f", unresolved_line=4), [], [], [], id="rule7-not-below-tests"),
    pytest.param(Hint(T, (8,), lists=(SKIPS,)), [T], [], [], id="rule8-skip-list"),
    pytest.param(Hint("lib/m.py", (8,), lists=(MODULES,)), [], [], ["lib/m.py"], id="rule8-module-list"),
    pytest.param(Hint(T, (8,), lists=(SKIPS, MODULES)), [T], [], [T], id="rule8-both-lists"),
    pytest.param(Hint("lib/m.py", (8,), lists=()), [], [], [], id="rule8-neither"),
    pytest.param(Hint("lib/m.py", (9,), ceiling=100, line_count=100), [], [], ["lib/m.py"], id="rule9-zero-headroom"),
    pytest.param(Hint("lib/m.py", (9,), ceiling=100, line_count=99), [], [], [], id="rule9-positive-headroom"),
    pytest.param(Hint("lib/m.py", (9,), ceiling=100, line_count=101), [], [], [], id="rule9-negative-headroom"),
    pytest.param(Hint("lib/m.py", (9,), ceiling=0, line_count=0), [], [], ["lib/m.py"], id="rule9-zero-ceiling-zero-lines"),
    pytest.param(Hint(T, (10,), lanes=("Linux test slices",)), [], [], [], id="rule10"),
]


@pytest.mark.parametrize("hint, own, must, stop", MAPPING)
def test_mapping_row(hint, own, must, stop):
    assert _lists(_plan(hint)) == (own, must, stop)


def test_keys_and_order():
    plan = _plan(Hint(T, (1,)))
    assert list(plan) == KEYS
    assert isinstance(plan["owner_sentence"], str)
    assert all(type(plan[k]) is list for k in KEYS[:3])


def test_empty_report():
    plan = plan_scope(Report((), {n: 0 for n in range(1, 11)}))
    assert plan == {"own": [], "must_pass_with_no_edit": [], "stop_before_the_card": [],
                    "owner_sentence": "The scope report adds no edits or test checks."}


def test_counts_and_unreadable_are_not_read():
    report = Report((Hint(T, (1,)),), {9: 5, 8: 5, 6: 5}, ("tests/zz.py", "dir/"))
    plan = plan_scope(report)
    assert _lists(plan) == ([], [T], [])


def test_sorted_and_deduplicated():
    hints = [Hint(f"tests/ex/{n}.json", (5,)) for n in ("b", "a", "c", "a", "b")]
    hints += [Hint(f"tests/t_{n}.py", (1,)) for n in ("z", "y", "z")]
    plan = _plan(*hints)
    assert plan["own"] == ["tests/ex/a.json", "tests/ex/b.json", "tests/ex/c.json"]
    assert plan["must_pass_with_no_edit"] == ["tests/t_y.py", "tests/t_z.py"]


def test_reversed_input_order_gives_same_plan():
    hints = [Hint("tests/ex/b.json", (5,)), Hint(T, (1,)), Hint("lib/m.py", (9,), ceiling=3, line_count=3),
             Hint("tests/t_b.py", (6,), unresolved_line=1), Hint("tests/t_c.py", (8,), lists=(SKIPS,))]
    assert _plan(*hints) == _plan(*reversed(hints))


def test_own_row_wins_over_must_pass_row_of_same_path():
    plan = _plan(Hint(T, (1,)), Hint(T, (6,), unresolved_line=9), Hint("tests/t_b.py", (1,)))
    assert _lists(plan) == ([T], ["tests/t_b.py"], [])


def test_own_removed_from_must_pass_for_every_own_source():
    hints = [Hint("tests/a.py", (1,)), Hint("tests/a.py", (5,)),
             Hint("tests/b.py", (7,), symbol="f", unresolved_line=1), Hint("tests/b.py", (6,), unresolved_line=2),
             Hint("tests/c.py", (), imports_pinning_test=True), Hint("tests/c.py", (8,), lists=(SKIPS,))]
    assert _lists(_plan(*hints)) == (["tests/a.py", "tests/b.py", "tests/c.py"], [], [])


def test_stop_kept_when_path_also_in_other_lists():
    hints = [Hint(T, (1,)), Hint(T, (6,), unresolved_line=1), Hint(T, (8,), lists=(MODULES,)),
             Hint(T, (9,), ceiling=4, line_count=4)]
    assert _lists(_plan(*hints)) == ([T], [], [T])


def test_conflicting_rows_for_one_path():
    hints = [Hint("lib/m.py", (9,), ceiling=10, line_count=9), Hint("lib/m.py", (9,), ceiling=10, line_count=10)]
    assert _plan(*hints)["stop_before_the_card"] == ["lib/m.py"]
    assert _plan(*reversed(hints))["stop_before_the_card"] == ["lib/m.py"]


def test_stop_list_is_sorted_and_deduplicated():
    hints = [Hint("lib/z.py", (8,), lists=(MODULES,)), Hint("lib/a.py", (9,), ceiling=1, line_count=1),
             Hint("lib/z.py", (9,), ceiling=1, line_count=1)]
    assert _plan(*hints)["stop_before_the_card"] == ["lib/a.py", "lib/z.py"]


def test_stop_does_not_change_sentence():
    assert _plan(Hint("lib/m.py", (8,), lists=(MODULES,)))["owner_sentence"] == (
        "The scope report adds no edits or test checks.")


def test_skip_listed_owned_test_in_own_and_counted_as_skip_listed():
    plan = _plan(Hint(T, (8,), lists=(SKIPS,)))
    assert plan["own"] == [T]
    assert plan["owner_sentence"] == "This change updates 1 skip-listed test."


# ---- owner sentence -------------------------------------------------------------------------

def _saved(n: int) -> list[Hint]:
    return [Hint(f"tests/ex/{i:03}.json", (5,)) for i in range(n)]


def _whole(n: int) -> list[Hint]:
    return [Hint(f"tests/w_{i:03}.py", (6,), unresolved_line=1) for i in range(n)]


def _skip(n: int) -> list[Hint]:
    return [Hint(f"tests/s_{i:03}.py", (8,), lists=(SKIPS,)) for i in range(n)]


def _other(n: int) -> list[Hint]:
    return [Hint(f"tests/o_{i:03}.py", (1,)) for i in range(n)]


SENTENCES = [
    pytest.param([], "The scope report adds no edits or test checks.", id="neither"),
    pytest.param(_other(1), "1 other test must pass unchanged.", id="other-1"),
    pytest.param(_other(2), "2 other tests must pass unchanged.", id="other-2"),
    pytest.param(_saved(1), "This change updates 1 saved example.", id="saved-1"),
    pytest.param(_saved(2), "This change updates 2 saved examples.", id="saved-2"),
    pytest.param(_whole(1), "This change updates 1 test that compares the whole answer.", id="whole-1"),
    pytest.param(_whole(3), "This change updates 3 tests that compare the whole answer.", id="whole-3"),
    pytest.param(_skip(1), "This change updates 1 skip-listed test.", id="skip-1"),
    pytest.param(_skip(2), "This change updates 2 skip-listed tests.", id="skip-2"),
    pytest.param(_saved(1) + _whole(2), "This change updates 1 saved example and 2 tests that compare the whole answer.",
                 id="saved+whole"),
    pytest.param(_saved(2) + _skip(1), "This change updates 2 saved examples and 1 skip-listed test.", id="saved+skip"),
    pytest.param(_whole(1) + _skip(2), "This change updates 1 test that compares the whole answer and 2 skip-listed tests.",
                 id="whole+skip"),
    pytest.param(_saved(2) + _whole(1) + _skip(2),
                 "This change updates 2 saved examples, 1 test that compares the whole answer, and 2 skip-listed tests.",
                 id="three-edits"),
    pytest.param(_saved(1) + _other(1), "This change updates 1 saved example, and 1 other test must pass unchanged.",
                 id="edits-and-other-singular"),
    pytest.param(_saved(2) + _whole(1) + _other(3),
                 "This change updates 2 saved examples and 1 test that compares the whole answer, and 3 other tests must pass unchanged.",
                 id="two-edits-and-other"),
    pytest.param(_saved(1) + _whole(1) + _skip(1) + _other(2),
                 "This change updates 1 saved example, 1 test that compares the whole answer, and 1 skip-listed test, "
                 "and 2 other tests must pass unchanged.", id="three-edits-and-other"),
    pytest.param(_skip(1) + _other(2), "This change updates 1 skip-listed test, and 2 other tests must pass unchanged.",
                 id="skip-and-other"),
]


@pytest.mark.parametrize("hints, sentence", SENTENCES)
def test_owner_sentence(hints, sentence):
    assert _plan(*hints)["owner_sentence"] == sentence


def test_sentence_counts_distinct_paths_once():
    hints = _saved(2) + _saved(2) + _other(1) + _other(1)
    assert _plan(*hints)["owner_sentence"] == "This change updates 2 saved examples, and 1 other test must pass unchanged."


def test_sentence_first_category_wins_for_a_path():
    hints = [Hint(T, (6,), unresolved_line=1), Hint(T, (8,), lists=(SKIPS,)), Hint(T, (5,)),
             Hint("tests/b.py", (6,), unresolved_line=1), Hint("tests/b.py", (8,), lists=(SKIPS,)),
             Hint("tests/c.py", (8,), lists=(SKIPS,))]
    assert _plan(*hints)["owner_sentence"] == (
        "This change updates 1 saved example, 1 test that compares the whole answer, and 1 skip-listed test.")


def test_unresolved_saved_example_is_not_an_edit():
    assert _plan(Hint(T, (5,), unresolved_line=2))["owner_sentence"] == "The scope report adds no edits or test checks."


# ---- input integrity and purity -------------------------------------------------------------

def test_input_report_is_left_intact():
    report = Report((Hint(T, (1,)), Hint("tests/ex/a.json", (5,)), Hint("lib/m.py", (9,), ceiling=1, line_count=1)),
                    {1: 1, 5: 1, 9: 1}, ("x.py",))
    before = copy.deepcopy(report)
    plan = plan_scope(report)
    assert report == before and report.counts is not plan
    plan["own"].append("zzz")
    assert report == before
    assert plan_scope(report)["own"] == ["tests/ex/a.json"]


def test_returned_lists_are_fresh_each_call():
    report = _report(Hint(T, (1,)))
    first = plan_scope(report)
    first["must_pass_with_no_edit"].clear()
    assert plan_scope(report)["must_pass_with_no_edit"] == [T]


def test_no_io_no_network_no_tools(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("side effect")
    monkeypatch.setattr(builtins, "open", boom)
    monkeypatch.setattr(Path, "open", boom)
    monkeypatch.setattr(Path, "write_text", boom)
    monkeypatch.setattr(Path, "read_text", boom)
    monkeypatch.setattr(Path, "stat", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    plan = _plan(Hint(T, (1,)), Hint("tests/ex/a.json", (5,)), Hint("lib/m.py", (9,), ceiling=2, line_count=2))
    assert plan["stop_before_the_card"] == ["lib/m.py"]


def test_tree_is_not_touched(tmp_path, monkeypatch):
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    _plan(Hint(T, (1,)))
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_multibyte_and_nul_paths_pass_through():
    names = ["tests/ünï/測試.py", "tests/emoji_\U0001f600.py", "tests/nul\x00name.py", "tests/a b.py"]
    plan = _plan(*(Hint(n, (1,)) for n in reversed(names)))
    assert plan["must_pass_with_no_edit"] == sorted(names)
    assert plan["owner_sentence"] == "4 other tests must pass unchanged."


def test_rows_with_only_default_fields():
    rows = [Hint("tests/a.py", (1,)), Hint("tests/b.py", (6,)), Hint("lib/c.py", (9,))]
    assert _lists(_plan(*rows)) == (["tests/b.py"], ["tests/a.py"], ["lib/c.py"])


# ---- release cases --------------------------------------------------------------------------

# built from parts so the real scan of the checkout does not list this file as naming the module
OWNED_RELEASE = "/".join(("gateway", "platforms", "api_server_" + "release.py"))


def test_small_release_case_local_fixture(tmp_path):
    root = tmp_path / "repo"
    _write(root / "gateway" / "platforms" / "api_server_release.py", "def release():\n    return 1\n")
    _write(root / "tests" / "gateway" / "test_api_server_release.py",
           "from gateway.platforms import api_server_release\n\ndef test_it():\n    assert api_server_release.release() == 1\n")
    _write(root / "tests" / "contracts" / "helpers_release.py",
           "import tests.gateway.test_api_server_release\n")
    report = find_hints(root, [OWNED_RELEASE])
    assert report.counts[1] == 1 and any(h.imports_pinning_test for h in report.hints)
    plan = plan_scope(report)
    assert plan == {
        "own": [],
        "must_pass_with_no_edit": ["tests/contracts/helpers_release.py", "tests/gateway/test_api_server_release.py"],
        "stop_before_the_card": [],
        "owner_sentence": "2 other tests must pass unchanged.",
    }


def test_small_release_case_stops_on_zero_headroom_and_dormant_module(tmp_path):
    root = tmp_path / "repo"
    _write(root / "gateway" / "platforms" / "api_server_release.py", "a = 1\nb = 2\n")
    _write(root / "tests" / "fork_freeze" / "line_ratchet.json", json.dumps({OWNED_RELEASE: 2}))
    _write(root / "tests" / "fork_freeze" / "dormant_modules.json", json.dumps({OWNED_RELEASE: "why"}))
    plan = plan_scope(find_hints(root, [OWNED_RELEASE]))
    assert plan["stop_before_the_card"] == [OWNED_RELEASE]
    _write(root / "tests" / "fork_freeze" / "line_ratchet.json", json.dumps({OWNED_RELEASE: 3}))
    _write(root / "tests" / "fork_freeze" / "dormant_modules.json", json.dumps({}))
    assert plan_scope(find_hints(root, [OWNED_RELEASE]))["stop_before_the_card"] == []


def test_skip_listed_owned_test_end_to_end(tmp_path):
    root = tmp_path / "repo"
    _write(root / "tests" / "test_skipped.py", "def test_x():\n    pass\n")
    _write(root / "tests" / "fork_dormant_skips.txt", "tests/test_skipped.py\n")
    plan = plan_scope(find_hints(root, ["tests/test_skipped.py"]))
    assert _lists(plan) == (["tests/test_skipped.py"], [], [])
    assert plan["owner_sentence"] == "This change updates 1 skip-listed test."


FACT_15_JSON = [
    "closure_not_waiting", "closure_undone", "decision_accepted", "decision_deferred", "decision_list",
    "decision_list_closed", "decision_list_design_options", "decision_list_not_enabled", "decision_list_owner_answer",
    "decision_list_owner_input_upload", "decision_list_truncated", "decision_list_unavailable", "decision_not_enabled",
    "decision_not_found", "decision_rejected", "decision_unavailable", "decision_unavailable_unexpected",
    "design_choice_not_waiting", "design_choice_recorded", "invalid_argument", "invalid_request",
    "owner_answer_not_waiting", "owner_answer_recorded", "release_decision_released",
]
FACT_15_OWN = [f"tests/contracts/owner_payloads/owner_decisions/{n}.json" for n in FACT_15_JSON] + [
    "tests/contracts/test_owner_decisions_examples.py",
    "tests/gateway/test_api_server_release.py",
    "tests/gateway/test_api_server_release_due_hold.py",
    "tests/gateway/test_api_server_release_parts.py",
]


def _phrase(n: int, one: str, many: str) -> str:
    return one if n == 1 else many.format(n=n)


def _expected_sentence(saved: int, whole: int, skipped: int, other: int) -> str:
    edits = [
        _phrase(n, one, many)
        for n, one, many in (
            (saved, "1 saved example", "{n} saved examples"),
            (whole, "1 test that compares the whole answer", "{n} tests that compare the whole answer"),
            (skipped, "1 skip-listed test", "{n} skip-listed tests"),
        )
        if n
    ]
    rest = _phrase(other, "1 other test", "{n} other tests") if other else ""
    joined = ""
    if edits:
        joined = edits[0] if len(edits) == 1 else " and ".join(edits) if len(edits) == 2 else ", ".join(edits[:-1]) + ", and " + edits[-1]
    if edits and rest:
        return f"This change updates {joined}, and {rest} must pass unchanged."
    if edits:
        return f"This change updates {joined}."
    if rest:
        return f"{rest} must pass unchanged."
    return "The scope report adds no edits or test checks."


def _check_plan_against_rows(plan: dict, hints, owned: str) -> None:
    """Relations between the rows of a report and its plan, from the closed mapping (fact 5)."""
    saved = {h.path for h in hints if 5 in h.rules and not h.unresolved_line}
    whole = {h.path for h in hints if 6 in h.rules}
    skipped = {h.path for h in hints if 8 in h.rules and SKIPS in h.lists}
    stops = {h.path for h in hints if (8 in h.rules and MODULES in h.lists) or (9 in h.rules and h.ceiling == h.line_count)}
    must_rows = {
        h.path for h in hints
        if 1 in h.rules or h.imports_pinning_test or (7 in h.rules and h.path.startswith("tests/") and h.path.endswith(".py"))
    }
    own, must, stop = _lists(plan)
    for part in (own, must, stop):
        assert part == sorted(set(part))
    assert set(own) <= saved | whole | skipped
    assert set(own) >= saved | whole | skipped
    assert not set(own) & set(must)
    assert set(must) <= must_rows
    assert set(must) == must_rows - set(own)
    assert set(stop) == stops
    assert bool(stop) == bool(stops)
    assert owned not in own and owned not in must
    assert (owned in stop) == (owned in stops)
    assert plan["owner_sentence"] == _expected_sentence(
        len(saved), len(whole - saved), len(skipped - saved - whole), len(must)
    )


@pytest.mark.skipif(not (REPO / OWNED_RELEASE).is_file(), reason="release module is not in this checkout")
def test_live_release_report_rows_map_to_the_plan():
    report = find_hints(REPO, [OWNED_RELEASE])
    _check_plan_against_rows(plan_scope(report), report.hints, OWNED_RELEASE)


def _fact_15_report() -> Report:
    gateway = FACT_15_OWN[-3:]
    contracts = FACT_15_OWN[-4]
    json_rows = [Hint(p, (5,), ("closure",)) for p in FACT_15_OWN[:24]]
    json_rows += [Hint(FACT_15_OWN[0], (5,), every_example=True), Hint(FACT_15_OWN[1], (3, 5))]
    json_rows += [Hint(p, (5,)) for p in reversed(FACT_15_OWN[:24])]
    rows = json_rows + [
        Hint(contracts, (), imports_pinning_test=True),
        Hint(contracts, (5,), unresolved_line=40),
        Hint("tests/contracts/test_other_release.py", (5,), unresolved_line=9),
        Hint("gateway/platforms/api_server_release_helpers.py", (2, 3)),
    ]
    rows += [Hint(contracts, (6,), unresolved_line=162 + i) for i in range(8)]
    for path in gateway:
        rows.append(Hint(path, (1,)))
        rows += [Hint(path, (6,), unresolved_line=10 + i) for i in range(7)]
        rows.append(Hint(path, (7,), symbol="release_helper", unresolved_line=3))
        rows.append(Hint(path, (10,), lanes=("Linux test slices",)))
    return Report(tuple(rows), {n: 0 for n in range(1, 11)})


def test_fact_15_plan_from_fixed_report_rows():
    report = _fact_15_report()
    expected = {
        "own": FACT_15_OWN,
        "must_pass_with_no_edit": [],
        "stop_before_the_card": [],
        "owner_sentence": "This change updates 24 saved examples and 4 tests that compare the whole answer.",
    }
    assert plan_scope(report) == expected
    assert plan_scope(Report(tuple(reversed(report.hints)), report.counts)) == expected
    _check_plan_against_rows(expected, report.hints, OWNED_RELEASE)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(own=p["own"][1:]),
        lambda p: p.update(own=p["own"] + ["tests/extra.py"]),
        lambda p: p.update(own=p["own"] + [OWNED_RELEASE]),
        lambda p: p.update(own=sorted(p["own"] + p["own"][:1])),
        lambda p: p.update(must_pass_with_no_edit=[p["own"][0]]),
        lambda p: p.update(stop_before_the_card=[OWNED_RELEASE]),
        lambda p: p.update(owner_sentence="This change updates 24 saved examples and 5 tests that compare the whole answer."),
    ],
    ids=["missing", "extra", "owned-input", "duplicate", "overlap", "stop", "sentence"],
)
def test_row_relations_reject_a_wrong_plan(mutate):
    report = _fact_15_report()
    plan = copy.deepcopy(plan_scope(report))
    mutate(plan)
    with pytest.raises(AssertionError):
        _check_plan_against_rows(plan, report.hints, OWNED_RELEASE)


def test_row_relations_on_a_report_with_a_stop_row():
    hints = [Hint(OWNED_RELEASE, (8,), lists=(MODULES,)), Hint(T, (1,))]
    plan = plan_scope(_report(*hints))
    assert plan["stop_before_the_card"] == [OWNED_RELEASE]
    _check_plan_against_rows(plan, hints, OWNED_RELEASE)
    plan["stop_before_the_card"] = []
    with pytest.raises(AssertionError):
        _check_plan_against_rows(plan, hints, OWNED_RELEASE)


FOLDER = "tests/fork_freeze/dormant_modules.d"


def test_a_module_recorded_only_in_the_folder_stops_the_card(tmp_path):
    root = tmp_path / "repo"
    _write(root / "gateway" / "platforms" / "api_server_release.py", "a = 1\n")
    _write(root / FOLDER / "gateway__platforms__api_server_release.py.json", json.dumps({OWNED_RELEASE: "why"}))
    report = find_hints(root, [OWNED_RELEASE])
    assert [(h.path, h.lists) for h in report.hints if 8 in h.rules] == [(OWNED_RELEASE, (FOLDER,))]
    plan = plan_scope(report)
    assert plan["stop_before_the_card"] == [OWNED_RELEASE] and plan["own"] == []
    (root / FOLDER / "gateway__platforms__api_server_release.py.json").write_text("{}", encoding="utf-8")
    assert plan_scope(find_hints(root, [OWNED_RELEASE]))["stop_before_the_card"] == []


def test_a_module_in_the_main_list_and_the_folder_stops_the_card_once(tmp_path):
    root = tmp_path / "repo"
    _write(root / "tests" / "fork_freeze" / "dormant_modules.json", json.dumps({OWNED_RELEASE: "why"}))
    _write(root / FOLDER / "one.json", json.dumps({OWNED_RELEASE: "why"}))
    assert plan_scope(find_hints(root, [OWNED_RELEASE]))["stop_before_the_card"] == [OWNED_RELEASE]


def test_a_skip_listed_test_also_recorded_in_the_folder_is_owned_and_stops_the_card():
    plan = _plan(Hint(T, (8,), lists=(SKIPS, FOLDER)))
    assert plan["own"] == [T] and plan["stop_before_the_card"] == [T]
