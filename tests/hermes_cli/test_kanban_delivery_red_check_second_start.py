"""The second start of an approved head's red required check. With kanban.delivery.outside_cause act and exact_base on,
the first red one does not go to the builder: after the records of the pass the row becomes base_moved, its event
naming the approved head in red_check_second_start, and the update step's clean update is a new head on which GitHub
starts the checks by itself. The second red one of that approved head goes back to its builder as today.
Real boards, git and update step; GitHub is the red check tests' table under the exact_base tests' one, its git
origin a real bare repository, so every call passes the allowlist."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.hermes_cli.test_kanban_delivery import IMPLEMENTER, _git, board  # noqa: F401  (board is a fixture)
from tests.hermes_cli.test_kanban_delivery_admission import (  # noqa: F401  (host is a fixture)
    _ledger as _slots, _solo, _tick as _host_tick, host,
)
from tests.hermes_cli.test_kanban_delivery_auto_merge import (  # noqa: F401  (armed is a fixture)
    _arms, _done, _lenses, _reviews, armed,
)
from tests.hermes_cli.test_kanban_delivery_exact_base_arm import exact  # noqa: F401  (exact is a fixture)
from tests.hermes_cli.test_kanban_delivery_github import REPO
from tests.hermes_cli.test_kanban_delivery_publish_step import _events, _tick
from tests.hermes_cli.test_kanban_delivery_red_check import (  # noqa: F401  (red is a fixture)
    CHECK, FLAKY, SLICE, _codes, _returned_once, red,
)
from tests.hermes_cli.test_kanban_delivery_review_cards import _cards, _raw, world  # noqa: F401  (world is a fixture)
from tests.hermes_cli.test_kanban_delivery_review_return import CONTINUED, _branch, _ready
from tests.hermes_cli.test_kanban_delivery_update import (
    _approve_card, _fix, _ledger, _main_moves, _on_github, _parents, _publish, _task, _updated,
)

ACT = {"exact_base": True, "outside_cause": "act"}
RED = ["red_check_waiting", "ci_cause"]  # what a pass that reads a red check records before it decides where it goes
REASON = f"failed jobs: {CHECK}, {SLICE}"


def _delivery(root, **settings) -> None:
    """``kanban.delivery`` as a config file holds it: delivery on, unless ``settings`` says otherwise, and them."""
    lines = [f"    {key}: {json.dumps(value)}" for key, value in {"enabled": True, **settings}.items()]
    (root / "config.yaml").write_text("\n".join(["kanban:", "  delivery:", *lines]) + "\n", encoding="utf-8")


@pytest.fixture
def scene(red, exact, monkeypatch):
    """The red check tests' world, where GitHub also answers main and has a git origin. Run 77 is complete and always
    the run of the head pull request 41 is at, which shows its base and its size: the cause reader names a cause.
    Pull request 42, of a builder's fix, shows only that it targets main."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = red
    inner = transport._exchange
    gh["run"] = {"status": "completed", "conclusion": "failure", "run_attempt": 1}

    def exchange(method, target, authorization, payload=None):
        gh["head"] = gh["pull_head"] or gh["head"]
        status, value, *more = inner(method, target, authorization, payload)
        if (method, urlsplit(target).path) == ("GET", f"/repos/{REPO}/pulls/41"):
            value = {**value, "base": {"ref": "main", "sha": gh["main"]}, "changed_files": 1, "mergeable": True}
        if (method, urlsplit(target).path) == ("GET", f"/repos/{REPO}/pulls/42"):
            value = {**value, "base": {"ref": "main"}}
        return status, value, *more

    monkeypatch.setattr(transport, "_exchange", exchange)
    return red


def _red_head(scene, monkeypatch, **settings) -> tuple:
    """An approved head H on the current main, published as pull request 41, its required check red. Returns the card,
    H and main."""
    kb, root, repo, gh = scene
    gh["main"] = _git(repo, "rev-parse", "main")
    tid, head = _ready(scene)
    _on_github(scene, monkeypatch, tid, head)
    _delivery(root, **(settings or ACT))
    return tid, head, gh["main"]


def _second_starts(kb, tid) -> list:
    """The approved head each second start on the source card names."""
    return [payload["red_check_second_start"] for kind, payload in _events(kb, tid)
            if kind == "delivery_base_moved" and "red_check_second_start" in payload]


def _not_sent(scene, tid) -> bool:
    """The work went nowhere: no second start, no update and no card for the builder."""
    kb = scene[0]
    return (_second_starts(kb, tid), _updated(kb, tid), _raw(kb.kanban_db_path(), CONTINUED, tid)) == ([], [], [])


def _while_the_checks_are_read(scene, change) -> None:
    """``change`` happens once, as the pass asks for H's required check."""
    gh = scene[3]

    def during():
        gh["during"] = None
        change()

    gh["during"] = during


def _as_main_is_read_again(scene, tid, change) -> None:
    """``change`` happens once, at the first read of main after the pass recorded its red check: the second start's."""
    kb, root, repo, gh = scene

    def read():
        if _codes(kb, tid):
            return change()
        gh["hooks"]["MAIN"] = read

    gh["hooks"]["MAIN"] = read


def _json(*payloads) -> list:
    return [json.dumps(payload, ensure_ascii=False) for payload in payloads]


def _tree(repo, commit) -> str:
    return _git(repo, "rev-parse", f"{commit}^{{tree}}")


# --- a, b: the first red check ----------------------------------------------------------------------------------------

def test_a_first_red_check_with_main_unmoved_gives_one_new_head_with_the_same_tree(scene, monkeypatch):
    """Behavior 1 to 3: after the records of today the row becomes base_moved with today's event and the one new
    field, and the same pass's update step makes the new head and publishes it on pull request 41."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    before = _events(kb, tid)

    _tick(kb)

    [updated] = _updated(kb, tid)
    update = updated["update_head"]
    assert _ledger(kb, tid) == [(head, 41, head, "updated", None, None), (update, 41, update, "open", None, None)]
    assert update != head and _tree(repo, update) == _tree(repo, head) and _parents(repo, update) == [head, main]
    assert (updated["clean"], updated["head"]) == (True, head)
    assert _git(gh["bare"], "rev-parse", f"refs/heads/delivery/{tid}") == update  # where GitHub starts the checks
    events = _events(kb, tid)[len(before):]
    assert [(kind, payload.get("code")) for kind, payload in events[:4]] == [
        *(("delivery_review_waiting", code) for code in RED), ("delivery_base_moved", None), ("delivery_updated", None)]
    assert events[2][1] == {
        "delivery_id": 1, "head": head, "pull_request_number": 41, "repository": REPO, "reviewed_base": main,
        "observed_main": main, "cards": [], "red_check_second_start": head}
    assert _raw(kb.kanban_db_path(), CONTINUED, tid) == [] and _cards(kb) == []
    assert (gh["writes"], gh["reruns"]) == ([], [])  # nothing is closed, merged or run again


def test_b_first_red_check_with_main_moved_outside_the_owned_paths_gives_the_change_on_the_new_main(
        scene, monkeypatch):
    """Main moves while H's checks are read, so the pass's first read of main saw the reviewed base: the second start
    records the main GitHub shows now, and the new head is H's change on it."""
    kb, root, repo, gh = scene
    tid, head, base = _red_head(scene, monkeypatch)
    _while_the_checks_are_read(scene, lambda: _main_moves(scene, "docs/other.md", "other\n"))

    _tick(kb)

    main = gh["main"]
    [moved] = [payload for kind, payload in _events(kb, tid) if kind == "delivery_base_moved"]
    assert (moved["reviewed_base"], moved["observed_main"], moved["red_check_second_start"]) == (base, main, head)
    update = _updated(kb, tid)[0]["update_head"]
    assert _ledger(kb, tid) == [(head, 41, head, "updated", None, None), (update, 41, update, "open", None, None)]
    assert main != base and _parents(repo, update) == [head, main]
    assert _git(repo, "diff", main, update) == _git(repo, "diff", base, head) != ""  # H's change, all of it and alone
    assert _raw(kb.kanban_db_path(), CONTINUED, tid) == []


def test_a_first_red_check_past_an_ordinary_update_names_the_approved_head_and_the_next_one_returns(
        scene, monkeypatch):
    """A clean update of H for a moved main is no second start: its delivery_base_moved event, like each one the
    previous version stored, has no red_check_second_start. The first red check at that updated head gets one, which
    names H, and the next red one, a head further on, finds H named."""
    kb, root, repo, gh = scene
    tid, head, base = _red_head(scene, monkeypatch)
    main = _main_moves(scene, "docs/other.md", "other\n")
    _tick(kb)
    first = _updated(kb, tid)[0]["update_head"]
    assert (_second_starts(kb, tid), _codes(kb, tid)) == ([], [])

    _tick(kb)

    moved = [payload for kind, payload in _events(kb, tid) if kind == "delivery_base_moved"][-1]
    second = _updated(kb, tid)[-1]["update_head"]
    assert (moved["head"], moved["reviewed_base"], moved["observed_main"], moved["red_check_second_start"]) == (
        first, main, main, head)
    assert _parents(repo, second) == [first, main] and _tree(repo, second) == _tree(repo, first)
    assert _raw(kb.kanban_db_path(), CONTINUED, tid) == []
    for _ in range(2):
        _tick(kb)
    assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, second)
    assert _second_starts(kb, tid) == [head] and len(_updated(kb, tid)) == 2


# --- c, d: the second red check ---------------------------------------------------------------------------------------

def test_c_second_red_check_at_the_new_head_gives_exactly_one_return_card_as_today(scene, monkeypatch):
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    _tick(kb)
    update = _updated(kb, tid)[0]["update_head"]

    for _ in range(3):
        _tick(kb)

    item = _returned_once(kb, tid, REASON, [FLAKY])
    assert (item["assignee"], item["status"], item["branch_name"]) == (IMPLEMENTER, "ready", _branch(tid, update))
    assert _git(repo, "rev-parse", f"refs/heads/{_branch(tid, update)}") == update
    assert f"head {update} of pull request 41" in item["body"] and FLAKY in item["body"]
    assert _codes(kb, tid) == [*RED, *RED, "red_check_returned"]
    assert _ledger(kb, tid) == [(head, 41, head, "updated", None, None), (update, 41, update, "open", None, None)]
    assert _second_starts(kb, tid) == [head]


# A dispatcher process of its own: what the fixtures replace in this process is replaced in it too, GitHub's table
# behind a local server.
_CHILD = """
import http.client, sys
import pytest
from hermes_cli import kanban_db as kb, kanban_delivery_github as transport
from plugins.dashboard_auth.raphael_workspace import model_policy
from tests.hermes_cli.test_kanban_delivery import REVIEWER
from tests.hermes_cli.test_kanban_delivery_publish_step import _tick
from tests.hermes_cli.test_kanban_delivery_review_cards import ROUTE, _policy_route
port, origin, passes = sys.argv[1:]
def token(self):
    self._token = "token"
    return self._token
patch = pytest.MonkeyPatch()
patch.setattr(transport, "_connect", lambda: http.client.HTTPConnection("127.0.0.1", int(port), timeout=20))
patch.setattr(transport, "GIT_ORIGIN", origin)
patch.setattr(transport.GitHubTransport, "_installation_token", token)
patch.setattr(model_policy, "reviewer_profile_ids", lambda: (REVIEWER,))
_policy_route(patch, ROUTE)
for _ in range(int(passes)):
    _tick(kb)
"""


def _passes_after_a_restart(tmp_path, passes) -> None:
    """``passes`` more passes on the board, by a new process that holds nothing but the board's file and GitHub."""
    from hermes_cli import kanban_delivery_github as transport

    class GitHub(BaseHTTPRequestHandler):
        def do_GET(self):
            status, value, *_ = transport._exchange("GET", self.path, "token")
            body = b"" if value is None else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), GitHub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    script = tmp_path / "child.py"
    script.write_text(_CHILD, encoding="utf-8")
    env = dict(os.environ, HOME=str(tmp_path), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    try:
        child = subprocess.run([sys.executable, str(script), str(server.server_address[1]), transport.GIT_ORIGIN,
                                str(passes)], env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    finally:
        server.shutdown()
        server.server_close()
    assert child.returncode == 0, child.stderr


@pytest.mark.parametrize("stopped", ["after_the_record", "after_the_pass"])
def test_d_five_passes_and_a_restart_give_one_second_start_only(scene, monkeypatch, tmp_path, stopped):
    """The process stops right after it recorded the second start, before the update of the same pass, or after that
    whole pass. The next process makes four passes: the update when it is still to make, one return of the second red
    check, and nothing more."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    if stopped == "after_the_record":
        kd.review_step(kb.kanban_db_path())
        assert _ledger(kb, tid) == [(head, 41, head, "base_moved", None, None)]
    else:
        _tick(kb)
    assert _second_starts(kb, tid) == [head]

    _passes_after_a_restart(tmp_path, 4)

    [updated] = _updated(kb, tid)
    update = updated["update_head"]
    assert _second_starts(kb, tid) == [head] and _parents(repo, update) == [head, main]
    assert _ledger(kb, tid) == [(head, 41, head, "updated", None, None), (update, 41, update, "open", None, None)]
    assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, update)


def test_a_main_that_moves_after_the_second_start_gives_no_second_one_at_a_later_head(scene, monkeypatch):
    """Behavior 4 on whichever head of the chain: the ordinary update for the moved main is a head further on, and its
    event, the latest one, names no approved head."""
    kb, root, repo, gh = scene
    tid, head, base = _red_head(scene, monkeypatch)
    _tick(kb)
    main = _main_moves(scene, "docs/other.md", "other\n")
    _tick(kb)
    first, second = (updated["update_head"] for updated in _updated(kb, tid))
    assert _parents(repo, second) == [first, main]

    for _ in range(2):
        _tick(kb)

    assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, second)
    assert _second_starts(kb, tid) == [head] and len(_updated(kb, tid)) == 2


# --- e, exact_base off: today's way -----------------------------------------------------------------------------------

@pytest.mark.parametrize("settings, codes", [
    ({"exact_base": True}, ["red_check_waiting", "red_check_returned"]),
    ({"exact_base": True, "outside_cause": "off"}, ["red_check_waiting", "red_check_returned"]),
    ({"exact_base": True, "outside_cause": "record"}, [*RED, "red_check_returned"]),
    ({"outside_cause": "act"}, [*RED, "red_check_returned"]),
    ({"exact_base": False, "outside_cause": "act"}, [*RED, "red_check_returned"]),
], ids=["no_setting", "off", "record", "act_no_exact_base", "act_exact_base_off"])
def test_e_settings_off_and_record_or_exact_base_off_give_the_event_list_of_today(scene, monkeypatch, settings, codes):
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch, **settings)
    before = _events(kb, tid)

    for _ in range(3):
        _tick(kb)

    assert [(kind, payload.get("code")) for kind, payload in _events(kb, tid)[len(before):]] == [
        ("delivery_review_waiting", code) for code in codes]
    assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, head)
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]


# --- f: the checks pass the second time -------------------------------------------------------------------------------

def test_f_green_check_after_the_second_start_goes_on_to_the_review_cards_at_the_new_head(scene, monkeypatch):
    """And on to the merge of the new head, once each of its cards approves it."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    _tick(kb)
    update = _updated(kb, tid)[0]["update_head"]
    gh["check"] = ("completed", "success")

    _tick(kb)

    cards = _cards(kb)
    assert cards and all(f":{update}:" in card["idempotency_key"] for card in cards)
    assert _ledger(kb, tid)[-1] == (update, 41, update, "review_cards_created", None, None)
    assert _raw(kb.kanban_db_path(), CONTINUED, tid) == [] and _second_starts(kb, tid) == [head]
    _done(kb.kanban_db_path())
    _reviews(gh, *_lenses(kb, update))
    _tick(kb)
    assert [body["sha"] for body in _arms(gh)] == [update]


# --- point 6: no second start -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("when", ["as_the_checks_are_read", "as_main_is_read_again"])
@pytest.mark.parametrize("shown", ["closed", "merged", "moved"])
def test_a_pull_request_that_closed_or_left_h_ends_as_today_with_no_second_start(scene, monkeypatch, shown, when):
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    branch = f"refs/heads/delivery/{tid}"
    change = {"closed": lambda: gh["ended"].update({41: False}), "merged": lambda: gh["ended"].update({41: "c" * 40}),
              "moved": lambda: _git(repo, "push", "-q", "-f", str(gh["bare"]), f"main:{branch}")}[shown]
    if when == "as_main_is_read_again":
        _as_main_is_read_again(scene, tid, change)
    else:
        _while_the_checks_are_read(scene, change)

    for _ in range(2):
        _tick(kb)

    assert _not_sent(scene, tid)
    assert _ledger(kb, tid) == [(head, 41, head, "open" if shown == "moved" else "closed_outside", None, None)]
    assert [payload["merged"] for kind, payload in _events(kb, tid) if kind == "delivery_closed_outside"] == {
        "closed": [False], "merged": [True], "moved": []}[shown]


@pytest.mark.parametrize("answer", [
    (404, None), "timeout", (502, None), (200, None),
    (200, {"ref": "refs/heads/other", "object": {"sha": "a" * 40}}),
    (200, {"ref": "refs/heads/main", "object": {"sha": ""}}), (200, {"ref": "refs/heads/main", "object": {"sha": -1}}),
    (200, {"ref": "refs/heads/main", "object": {"sha": "ā" * 40}}),
    (200, {"ref": "refs/heads/main", "object": {"sha": "a" * 39 + "\0"}}), (200, {"ref": "refs/heads/main"}),
], ids=["missing", "timeout", "error", "no_body", "another_ref", "empty", "negative", "multibyte", "nul", "no_object"])
def test_a_missing_or_unreadable_main_stores_nothing_and_a_later_pass_makes_the_second_start(
        scene, monkeypatch, answer):
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    _as_main_is_read_again(scene, tid, lambda: gh.update(main_answer=answer))

    _tick(kb)

    assert gh["main_answer"] == answer and _not_sent(scene, tid) and _codes(kb, tid) == RED
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]
    gh["main_answer"] = None
    _tick(kb)
    assert _second_starts(kb, tid) == [head] and len(_updated(kb, tid)) == 1


@pytest.mark.parametrize("read", ["pull_request", "records"])
def test_a_read_that_raises_stores_nothing_and_a_later_pass_makes_the_second_start(scene, monkeypatch, read):
    """GitHub gives no answer for the pull request read again after main, or the source card's records do not read."""
    from hermes_cli.kanban_delivery_github import GitHubTransportError

    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    db, damaged = kb.kanban_db_path(), "task_id = ? AND payload = CAST(X'FF' AS TEXT)"

    def no_answer():
        raise GitHubTransportError("network_error")

    if read == "pull_request":
        _as_main_is_read_again(scene, tid, lambda: gh["hooks"].update(PULL=no_answer))
    else:
        _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) "
                 "VALUES (?, 'delivery_base_moved', CAST(X'FF' AS TEXT), 0)", tid)

    _tick(kb)

    _raw(db, f"DELETE FROM task_events WHERE {damaged}", tid)
    assert _not_sent(scene, tid) and _codes(kb, tid) == RED
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]
    _tick(kb)
    assert _second_starts(kb, tid) == [head] and len(_updated(kb, tid)) == 1


def test_a_second_start_another_pass_made_meanwhile_is_the_only_one(scene, monkeypatch):
    """Two dispatchers at H's first red check: while one reads main again, the other records the second start."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    _as_main_is_read_again(scene, tid, lambda: kd.review_step(kb.kanban_db_path()))

    _tick(kb)

    assert _second_starts(kb, tid) == [head] and _codes(kb, tid) == RED
    [updated] = _updated(kb, tid)
    assert [row[:4] for row in _ledger(kb, tid)] == [
        (head, 41, head, "updated"), (updated["update_head"], 41, updated["update_head"], "open")]
    assert _raw(kb.kanban_db_path(), CONTINUED, tid) == []


@pytest.mark.parametrize("changed", ["source_status", "source_event", "risk_tier", "row_lease", "row_state",
                                     "delivery_off"])
def test_evidence_that_changed_while_main_was_read_again_stores_no_second_start(scene, monkeypatch, changed):
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    statement = {
        "source_status": "UPDATE tasks SET status = 'blocked' WHERE id = ?",
        "source_event": "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'commented', '{}', 0)",
        "risk_tier": "UPDATE tasks SET risk_tier = 3 WHERE id = ?",
        "row_lease": "UPDATE kanban_deliveries SET publish_lease = 'another process' WHERE source_task_id = ?",
        "row_state": "UPDATE kanban_deliveries SET pull_request_state = 'closed_outside' WHERE source_task_id = ?",
    }.get(changed)
    happened = []

    def change():
        happened.append(changed)
        if statement is None:
            _delivery(root, **ACT, enabled=False)
        else:
            _raw(kb.kanban_db_path(), statement, tid)

    _as_main_is_read_again(scene, tid, change)

    _tick(kb)

    assert happened == [changed] and _not_sent(scene, tid) and _codes(kb, tid) == RED
    assert [row[:4] for row in _ledger(kb, tid)] == [
        (head, 41, head, "closed_outside" if changed == "row_state" else "open")]


# --- an opt-in withdrawn before the second start is stored ------------------------------------------------------------

WITHDRAWN = {  # what the config file says once one of the three settings no longer opts in
    "record": {**ACT, "outside_cause": "record"}, "off": {**ACT, "outside_cause": "off"},
    "no_outside_cause": {"exact_base": True}, "exact_base_off": {**ACT, "exact_base": False},
    "no_exact_base": {"outside_cause": "act"}, "delivery_off": {**ACT, "enabled": False}}


def _as_the_pull_request_is_read_again(scene, tid, change) -> None:
    """``change`` happens once, at the second start's read of the pull request after main: its last read of GitHub."""
    _as_main_is_read_again(scene, tid, lambda: scene[3]["hooks"].update(PULL=change))


def _stored(scene, tid) -> tuple:
    """All that a second start changes: the card's delivery rows, whole, each event on the board, and the head of the
    card's branch in the bare repository."""
    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    return (_raw(db, "SELECT * FROM kanban_deliveries WHERE source_task_id = ?", tid),
            [(event["task_id"], event["kind"], json.loads(event["payload"] or "{}").get("code"))
             for event in _raw(db, "SELECT task_id, kind, payload FROM task_events ORDER BY id")],
            _git(gh["bare"], "rev-parse", f"refs/heads/delivery/{tid}"))


@pytest.mark.parametrize("read", ["main", "pull_request"])
@pytest.mark.parametrize("withdrawn", WITHDRAWN)
def test_an_opt_in_withdrawn_while_the_second_start_reads_github_stores_none_and_the_next_pass_ends_as_today(
        scene, monkeypatch, withdrawn, read):
    """The settings count as they are when the second start would be stored, not as they were before its reads. The row
    stays as it was, so the next pass acts on the settings of its own time."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    rows, events, branch = _stored(scene, tid)
    kept = (rows, [*events, *((tid, "delivery_review_waiting", code) for code in RED)], branch)
    happened = []

    def withdraw():
        happened.append((_codes(kb, tid), len(gh["calls"])))
        _delivery(root, **WITHDRAWN[withdrawn])

    (_as_main_is_read_again if read == "main" else _as_the_pull_request_is_read_again)(scene, tid, withdraw)

    _tick(kb)

    [(codes, calls)] = happened
    assert codes == RED  # the pass had made its records, so this was no earlier read
    assert _not_sent(scene, tid) and _stored(scene, tid) == kept and branch == head
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]
    assert gh["calls"][calls:] == [("GET", f"/repos/{REPO}/pulls/41")] * (read == "main")  # the pass's last read
    for _ in range(2):  # the work goes back in the next pass, and one time
        _tick(kb)
        if withdrawn == "delivery_off":
            assert _stored(scene, tid) == kept
            continue
        assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, head)
        assert _codes(kb, tid) == [*RED, "red_check_returned"] and _second_starts(kb, tid) == _updated(kb, tid) == []
        assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]


@pytest.mark.parametrize("withdrawn", WITHDRAWN)
def test_an_opt_in_set_again_after_a_withdrawal_gives_the_approved_head_its_one_second_start(
        scene, monkeypatch, withdrawn):
    """A second start that was not stored is not used up; the one made later is, and the next red check goes back."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    _as_the_pull_request_is_read_again(scene, tid, lambda: _delivery(root, **WITHDRAWN[withdrawn]))
    _tick(kb)
    assert _not_sent(scene, tid) and _codes(kb, tid) == RED
    _delivery(root, **ACT)
    os.utime(root / "config.yaml", (0, 0))  # "act" is as long as "off", and the loader compares time and length

    _tick(kb)

    [updated] = _updated(kb, tid)
    update = updated["update_head"]
    assert _second_starts(kb, tid) == [head] and _parents(repo, update) == [head, main]
    assert _ledger(kb, tid) == [(head, 41, head, "updated", None, None), (update, 41, update, "open", None, None)]
    assert _git(gh["bare"], "rev-parse", f"refs/heads/delivery/{tid}") == update
    for _ in range(2):
        _tick(kb)
    assert _second_starts(kb, tid) == [head] and len(_updated(kb, tid)) == 1
    assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, update)


@pytest.mark.parametrize("withdrawn", WITHDRAWN)
def test_an_opt_in_withdrawn_as_the_write_transaction_begins_stores_no_second_start(scene, monkeypatch, withdrawn):
    """The write can wait for the board after the last read of GitHub, so only settings read inside it are current."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    begin, due, happened = kb.write_txn, [], []

    @contextlib.contextmanager
    def write_txn(conn, **options):
        with begin(conn, **options) as begun:
            if due:
                due.clear()
                happened.append(conn.in_transaction)
                _delivery(root, **WITHDRAWN[withdrawn])
            yield begun

    monkeypatch.setattr(kb, "write_txn", write_txn)
    _as_the_pull_request_is_read_again(scene, tid, lambda: due.append(withdrawn))

    _tick(kb)

    assert happened == [True] and _not_sent(scene, tid) and _codes(kb, tid) == RED
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]


def _a_link_to_itself(config) -> None:
    config.unlink()
    config.symlink_to(config)


def _a_folder(config) -> None:
    config.unlink()
    config.mkdir()


@pytest.mark.parametrize("written, stored", [
    *(pytest.param({setting: value}, False, id=f"{setting}_{name}")
      for setting, on in (("enabled", "true"), ("outside_cause", "act"), ("exact_base", "true"))
      for name, value in (("negative", -1), ("zero", 0), ("empty", ""), ("multibyte", f"{on}ā"), ("nul", f"{on}\0"))),
    pytest.param(lambda config: config.unlink(), False, id="no_file"),
    pytest.param(lambda config: config.write_text("", encoding="utf-8"), False, id="empty_file"),
    pytest.param(_a_link_to_itself, False, id="a_read_that_raises"),
    pytest.param(lambda config: config.write_text("kanban: [", encoding="utf-8"), True, id="not_parsed"),
    pytest.param(_a_folder, True, id="not_opened"),
])
def test_the_settings_count_at_the_write_as_their_readers_answer_them(scene, monkeypatch, written, stored):
    """Any other value, no file, or a file the loader cannot look at is a withdrawal. One it cannot open or parse is
    not: the loader keeps the settings it read last, for this read as for every other of the process."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    happened = []

    def change():
        happened.append(_codes(kb, tid))
        if callable(written):
            written(root / "config.yaml")
        else:
            _delivery(root, **{**ACT, **written})

    _as_the_pull_request_is_read_again(scene, tid, change)

    _tick(kb)

    assert happened == [RED]
    if stored:
        assert _second_starts(kb, tid) == [head] and len(_updated(kb, tid)) == 1
    else:
        assert _not_sent(scene, tid) and _ledger(kb, tid) == [(head, 41, head, "open", None, None)]


# --- a pull request that does not target main -------------------------------------------------------------------------

@pytest.mark.parametrize("check", ["failure", "success"], ids=["still_red", "green"])
@pytest.mark.parametrize("shown", [
    {"base": {"ref": "release"}}, {}, {"base": {"sha": "b" * 40}}, {"base": None}, {"base": {"ref": ""}},
    {"base": {"ref": 0}}, {"base": {"ref": "mainā"}}, {"base": {"ref": "main\0"}},
], ids=["another_branch", "missing", "no_name", "null", "empty", "number", "multibyte", "nul"])
def test_a_pull_request_that_does_not_target_main_stores_nothing_and_goes_on_once_it_targets_main_again(
        scene, monkeypatch, shown, check):
    """GitHub shows the pull request with another base, or none, from the second start's read of it on and all through
    the next pass, in the list of open ones too. With main restored, a pass goes on with the check as it then is."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    rows, events, branch = _stored(scene, tid)
    kept = (rows, [*events, *((tid, "delivery_review_waiting", code) for code in RED)], branch)
    inner, asked, off_main = transport._exchange, [], []

    def exchange(method, target, authorization, payload=None):  # over _on_github's, which answers the list itself
        asked.append((method, urlsplit(target).path))
        status, value, *more = inner(method, target, authorization, payload)
        if off_main and asked[-1] in (("GET", f"/repos/{REPO}/pulls"), ("GET", f"/repos/{REPO}/pulls/41")):
            for pull in value if isinstance(value, list) else [value]:
                del pull["base"]
                pull.update(shown)
        return status, value, *more

    monkeypatch.setattr(transport, "_exchange", exchange)
    _as_the_pull_request_is_read_again(scene, tid, lambda: off_main.append(True))

    for _ in range(2):
        _tick(kb)
        assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]
        assert _not_sent(scene, tid) and _stored(scene, tid) == kept and branch == head
        assert asked[-2:] == [  # each pass ends at the second start's two reads: no request follows them
            ("GET", f"/repos/{REPO}/git/ref/heads/main"), ("GET", f"/repos/{REPO}/pulls/41")]
    off_main.clear()
    gh["check"] = ("completed", check)

    _tick(kb)

    if check == "success":
        cards = _cards(kb)
        assert cards and all(f":{head}:" in card["idempotency_key"] for card in cards) and _not_sent(scene, tid)
        assert _ledger(kb, tid) == [(head, 41, head, "review_cards_created", None, None)]
    else:
        [updated] = _updated(kb, tid)
        update = updated["update_head"]
        assert _second_starts(kb, tid) == [head] and _parents(repo, update) == [head, main]
        assert _ledger(kb, tid) == [(head, 41, head, "updated", None, None), (update, 41, update, "open", None, None)]
        assert _git(gh["bare"], "rev-parse", f"refs/heads/delivery/{tid}") == update


# --- the record of a second start -------------------------------------------------------------------------------------

@pytest.mark.parametrize("fault", ["ABORT", "FAIL", "ROLLBACK"])
def test_a_second_start_that_cannot_be_written_changes_nothing_and_the_next_pass_makes_it(scene, monkeypatch, fault):
    """The row and its event are written together or not at all, and a red check with no second start recorded does
    not go to the builder."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    db = kb.kanban_db_path()
    _raw(db, "CREATE TRIGGER no_second_start BEFORE INSERT ON task_events WHEN NEW.kind = 'delivery_base_moved' "
             f"BEGIN SELECT RAISE({fault}, 'disk I/O error'); END")

    _tick(kb)

    assert _not_sent(scene, tid) and _codes(kb, tid) == RED
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]
    _raw(db, "DROP TRIGGER no_second_start")
    _tick(kb)
    assert _second_starts(kb, tid) == [head] and len(_updated(kb, tid)) == 1


@pytest.mark.parametrize("stored", [
    lambda head: _json({}, {"head": head}),
    lambda head: _json(*({"red_check_second_start": value} for value in (None, -1, 0, True, [head]))),
    lambda head: _json(*({"red_check_second_start": value} for value in ("", "a" * 40, "ā" * 40, head + "\0"))),
    lambda head: _json([head], head, None),
    lambda head: ["", "{", None],
], ids=["previous_version", "no_text", "another_text", "no_object", "no_json"])
def test_a_base_moved_record_that_does_not_name_the_approved_head_is_no_second_start(scene, monkeypatch, stored):
    """Whatever such records hold, they neither stand for H's second start nor stop the pass that makes it or the
    one that returns the second red check."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    db = kb.kanban_db_path()
    for payload in stored(head):
        _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) "
                 "VALUES (?, 'delivery_base_moved', ?, 0)", tid, payload)
    [last] = _raw(db, "SELECT MAX(id) AS id FROM task_events")

    for _ in range(4):
        _tick(kb)

    [moved] = _raw(db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'delivery_base_moved' AND id > ?",
                   tid, last["id"])
    assert json.loads(moved["payload"])["red_check_second_start"] == head
    update = _ledger(kb, tid)[-1][0]
    assert _parents(repo, update) == [head, main]
    assert [item["branch_name"] for item in _raw(db, CONTINUED, tid)] == [_branch(tid, update)]


# --- not the first red check, or no head the update step can bring up to date -----------------------------------------

@pytest.mark.parametrize("left", ["ready", "done", "archived"])
def test_a_head_whose_red_check_went_back_before_act_was_set_gets_no_second_start(scene, monkeypatch, left):
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch, exact_base=True, outside_cause="record")
    _tick(kb)
    item = _returned_once(kb, tid, REASON, [FLAKY])
    _raw(kb.kanban_db_path(), "UPDATE tasks SET status = ? WHERE id = ?", left, item["id"])
    _delivery(root, **ACT)
    before = _events(kb, tid), _ledger(kb, tid)

    for _ in range(2):
        _tick(kb)

    assert (_events(kb, tid), _ledger(kb, tid)) == before
    assert [each["id"] for each in _raw(kb.kanban_db_path(), CONTINUED, tid)] == [item["id"]]


def test_a_head_whose_rework_is_in_progress_gets_no_second_start(scene, monkeypatch):
    """The rework of H, made by another return than a red check's, is still the builder's: the red check is recorded
    on that same card, as today."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    _git(repo, "branch", _branch(tid, head), head)
    with kb.connect_closing(db_path=kb.kanban_db_path()) as conn, kb.write_txn(conn):
        card = kd._continuation(conn, kb.kanban_db_path(), {"source_task_id": tid, "pull_request_head": head},
                                "Changes requested.", (repo, _branch(tid, head)))["rework"]

    for _ in range(2):
        _tick(kb)

    assert _returned_once(kb, tid, REASON, [FLAKY])["id"] == card
    assert (_second_starts(kb, tid), _updated(kb, tid)) == ([], [])
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]


def test_a_red_check_past_the_returned_approved_head_is_its_second_one(scene, monkeypatch):
    """H's first red check went back to the builder before act was set, and its card was archived. Main moved, and the
    red check at H's clean update is the second one of H."""
    kb, root, repo, gh = scene
    tid, head, base = _red_head(scene, monkeypatch, exact_base=True, outside_cause="record")
    _tick(kb)
    item = _returned_once(kb, tid, REASON, [FLAKY])
    _raw(kb.kanban_db_path(), "UPDATE tasks SET status = 'archived' WHERE id = ?", item["id"])
    _delivery(root, **ACT)
    _main_moves(scene, "docs/other.md", "other\n")

    for _ in range(3):
        _tick(kb)

    [updated] = _updated(kb, tid)
    assert [each["branch_name"] for each in _raw(kb.kanban_db_path(), CONTINUED, tid)] == [
        _branch(tid, head), _branch(tid, updated["update_head"])]
    assert _second_starts(kb, tid) == []


@pytest.mark.parametrize("main_moves", [False, True], ids=["main_unmoved", "main_moves_meanwhile"])
def test_a_head_with_no_recorded_base_goes_back_as_today(scene, monkeypatch, main_moves):
    """The update step brings no head up to date that it has no reviewed base of: a base_moved row would stay one."""
    kb, root, repo, gh = scene
    tid, head, main = _red_head(scene, monkeypatch)
    _raw(kb.kanban_db_path(), "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_bound'", tid)
    if main_moves:
        _while_the_checks_are_read(scene, lambda: _main_moves(scene, "docs/other.md", "other\n"))

    for _ in range(2):
        _tick(kb)

    assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, head)
    assert (_second_starts(kb, tid), _updated(kb, tid)) == ([], [])


@pytest.mark.parametrize("why", ["no_owned_paths", "read_only", "holds_a_later_main"])
def test_a_head_the_update_step_would_send_back_goes_back_as_today(scene, monkeypatch, why):
    """The update step makes no clean update of a card that owns no paths, nor of a head that holds a main its
    approved change does not start at: it sends the work back as another set of paths, with no failed test named."""
    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    if why == "holds_a_later_main":
        base = _git(repo, "rev-parse", "main")
        _main_moves(scene, "docs/other.md", "other\n", where="local")
    tid, head, main = _red_head(scene, monkeypatch)
    if why == "holds_a_later_main":  # its builder brought main in; the base it was built and reviewed on is older
        _raw(db, "UPDATE task_events SET payload = json_set(payload, '$.base_commit', ?) WHERE task_id = ? "
                 "AND kind = 'delivery_bound'", base, tid)
    else:
        _raw(db, "UPDATE tasks SET owned_paths = ? WHERE id = ?", "[]" if why == "read_only" else None, tid)

    for _ in range(3):
        _tick(kb)

    assert _returned_once(kb, tid, REASON, [FLAKY])["branch_name"] == _branch(tid, head)
    assert (_second_starts(kb, tid), _updated(kb, tid)) == ([], [])
    assert _ledger(kb, tid) == [(head, 41, head, "open", None, None)]


def test_a_main_that_moved_into_the_change_meanwhile_goes_to_the_builder_as_today(scene, monkeypatch):
    """The update step makes no clean update of a conflict: the builder gets its update card alone, which names the
    conflict, as for each moved main that conflicts. H had its second start."""
    kb, root, repo, gh = scene
    tid, head, base = _red_head(scene, monkeypatch)
    _while_the_checks_are_read(scene, lambda: _main_moves(scene, "src/impl/feature.py", "ok = False\n"))

    for _ in range(2):
        _tick(kb)

    [updated] = _updated(kb, tid)
    assert "clean" not in updated and updated["conflicts"] == ["src/impl/feature.py"]
    [item] = _raw(kb.kanban_db_path(), CONTINUED, tid)
    assert (item["id"], item["assignee"]) == (updated["update_task_id"], IMPLEMENTER)
    assert _ledger(kb, tid) == [(head, 41, head, "updated", None, None)] and _second_starts(kb, tid) == [head]


def _fixed_after_the_return(scene, monkeypatch) -> tuple:
    """H's second red check went back and its builder's fix is approved and published as pull request 42, whose
    required check is red. Returns H's card, the builder's card, its head and main."""
    kb, root, repo, gh = scene
    (root / "profiles" / IMPLEMENTER).mkdir(parents=True)
    tid, head, main = _red_head(scene, monkeypatch)
    for _ in range(3):
        _tick(kb)
    card = _returned_once(kb, tid, REASON, [FLAKY])["id"]
    claimed = _task(kb, card)
    assert claimed["status"] == "running" and claimed["base_commit"] == _updated(kb, tid)[0]["update_head"]
    workspace = Path(claimed["workspace_path"])
    _fix(workspace)
    fixed = _git(workspace, "rev-parse", "HEAD")
    with kb.connect_closing(db_path=kb.kanban_db_path()) as conn:
        assert kb.complete_task(conn, card, summary="fixed", expected_run_id=claimed["current_run_id"]) is True
    assert _approve_card(kb, card) is True
    _publish(kb, gh, card, fixed, 42)
    return tid, card, fixed, main


def test_the_builders_new_head_after_a_return_gets_a_second_start_of_its_own(scene, monkeypatch):
    """That card has its own approved head, built on the returned head and not on main."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.kanban_delivery_update import update_step

    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    tid, card, fixed, main = _fixed_after_the_return(scene, monkeypatch)

    kd.review_step(db)
    update_step(db)

    [updated] = _updated(kb, card)
    assert (_second_starts(kb, card), updated["clean"], updated["head"]) == ([fixed], True, fixed)
    assert _parents(repo, updated["update_head"]) == [fixed, main]
    assert _tree(repo, updated["update_head"]) == _tree(repo, fixed)
    assert _raw(db, CONTINUED, card) == [] and len(_second_starts(kb, tid)) == 1


def test_a_builders_new_head_whose_change_has_no_recorded_start_goes_back_as_today(scene, monkeypatch):
    """The records of the delivery it continues are gone, as after the event retention, so the update step could not
    say where the change starts and would send it back."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.kanban_delivery_update import update_step

    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    tid, card, fixed, main = _fixed_after_the_return(scene, monkeypatch)
    _raw(db, "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_bound'", tid)

    kd.review_step(db)
    update_step(db)

    assert (_second_starts(kb, card), _updated(kb, card)) == ([], [])
    assert [item["branch_name"] for item in _raw(db, CONTINUED, card)] == [_branch(card, fixed)]
    assert _codes(kb, card) == [*RED, "red_check_returned"]


# --- card 4471: a governed delivery -----------------------------------------------------------------------------------

def test_a_governed_delivery_keeps_its_slot_and_its_push_alone_starts_the_checks_at_the_new_head(
        exact, host, monkeypatch):
    """On the admission tests' stateful GitHub, which starts a CI run at each push to an open pull request's branch.
    The second red check parks the slot, as each returned one does today."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    _delivery(root, **ACT, admission={REPO: True})

    def exchange(method, target, authorization, payload=None):
        if (method, urlsplit(target).path) == ("GET", f"/repos/{REPO}/actions/runs"):
            return 200, {"total_count": 0, "workflow_runs": []}  # no run is named, so none is read for the reason
        return host.exchange(method, target, authorization, payload)

    def checks_fail_at(expected):
        assert [start["head"] for start in host.of("ci_start")] == expected
        host.runs[-1].update(status="completed", conclusion="failure")

    monkeypatch.setattr(transport, "_exchange", exchange)
    checks_fail_at([head])

    _host_tick(kb, host, db, "default")

    [updated] = _updated(kb, tid)
    update = updated["update_head"]
    assert _second_starts(kb, tid) == [head] and _raw(db, CONTINUED, tid) == []
    assert [(slot["seq"], slot["state"]) for slot in _slots(root)] == [(entry["seq"], "active")]
    checks_fail_at([head, update])
    for _ in range(2):
        _host_tick(kb, host, db, "default")
    assert [item["branch_name"] for item in _raw(db, CONTINUED, tid)] == [_branch(tid, update)]
    assert [(slot["seq"], slot["state"], slot["reason"]) for slot in _slots(root)] == [
        (entry["seq"], "parked", "red_check_returned")]
    assert len(host.of("ci_start")) == 2 and _second_starts(kb, tid) == [head]
