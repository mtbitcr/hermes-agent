"""Archiving the continuation card of a review return restarts the review of its pull request. H's work went back to
its builder because a review requested changes; once that continuation is archived and kanban.delivery.exact_base is
exactly true, the next arm pass reads main: moved on, the row becomes base_moved once, so the update step brings the
same pull request up to date and its new head gets new checks and review cards; not moved on, one waiting record says
why and the row waits. A continuation still open or done, a setting that is not exactly true, a red check's
continuation, a pull request that is closed and every read or write that fails change nothing but what they changed
before, each refusal is reported with one warning, and nothing but reads is ever sent to GitHub.
Real boards and git; GitHub is the real transport with only its exchange and App token replaced by a table, and its
git origin is a local bare repository."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from tests.hermes_cli.test_kanban_delivery import IMPLEMENTER, _git, board  # noqa: F401  (board is a fixture)
from tests.hermes_cli.test_kanban_delivery_auto_merge import (  # noqa: F401  (armed is a fixture)
    _arms, _done, _published_as, _reviews, armed,
)
from tests.hermes_cli.test_kanban_delivery_exact_base_arm import (  # noqa: F401  (exact_scene is a fixture)
    MAIN, _setting, exact as exact_scene,
)
from tests.hermes_cli.test_kanban_delivery_github import REPO
from tests.hermes_cli.test_kanban_delivery_publish_step import _events, _tick
from tests.hermes_cli.test_kanban_delivery_red_check import _waited, red  # noqa: F401  (red is a fixture)
from tests.hermes_cli.test_kanban_delivery_return_hold import _returned_for_red
from tests.hermes_cli.test_kanban_delivery_review_cards import (  # noqa: F401  (world is a fixture)
    _cards, _raw, _state, world,
)
from tests.hermes_cli.test_kanban_delivery_review_return import CONTINUED, KEPT, _ready
from tests.hermes_cli.test_kanban_delivery_update import (
    UPDATES, _approve_card, _closes, _hand_over, _head, _main_moves, _on_github, _parents, _publish, _update, _updated,
)

LOG = "hermes_cli.kanban_delivery"
UPDATE_LOG = "hermes_cli.kanban_delivery_update"
CODE = "review_return_archived"
REFUSAL = re.compile(r"kanban delivery: delivery \d+: (\w+) \(")
UPDATE_REFUSAL = re.compile(r"kanban delivery: delivery \d+ not updated: (\w+) \(")
OPEN = ["todo", "ready", "running", "blocked", "review"]
REFUSED_UPDATES = [
    ("src/impl/feature.py", "ok = True\n"),
    ("src/impl/feature.py/inner.py", "inner = 1\n"),
]
REFUSED_UPDATE_IDS = ["another_set_of_paths", "file_directory_conflict"]
RELEASE = "hermes_cli.kanban_delivery_return_release"


def _arm(kb) -> None:
    """One arm pass alone: it leaves a base_moved row where it is, as the whole pass's update step would not."""
    from hermes_cli.kanban_delivery import arm_step

    arm_step(kb.kanban_db_path())


def _returned_by_review(scene):
    """H published, its one review card done and the reviewer bot's review of it requesting changes, so one pass sent
    H back to its builder through its one continuation, with exact_base still off. Returns the source card, H, H's
    reviewed base, the continuation and the review card that requested the changes."""
    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    tid, head = _ready(scene)
    base = _git(repo, "rev-parse", "main")
    _tick(kb)
    (card,) = _cards(kb)
    _done(db)
    _reviews(gh, ("CHANGES_REQUESTED", head, card["id"]))
    _tick(kb)
    (rework,) = _raw(db, CONTINUED, tid)
    assert [payload["rework"] for payload in _waited(kb, tid, "review_returned")] == [rework["id"]]
    return tid, head, base, rework["id"], card["id"]


def _archive(kb, rework, status="archived") -> None:
    _raw(kb.kanban_db_path(), "UPDATE tasks SET status = ? WHERE id = ?", status, rework)


def _delivery(kb, head) -> int:
    return _raw(kb.kanban_db_path(), "SELECT id FROM kanban_deliveries WHERE source_head = ?", head)[0]["id"]


def _base_moved(kb, tid) -> list:
    return [payload for kind, payload in _events(kb, tid) if kind == "delivery_base_moved"]


def _snapshot(scene, tid) -> tuple:
    """What the board and GitHub show now: the source's delivery events, GitHub's writes and the requests so far."""
    kb, root, repo, gh = scene
    return _events(kb, tid), list(gh["writes"]), len(gh["calls"])


def _main_reads(gh, snapshot) -> list:
    return [call for call in gh["calls"][snapshot[2]:] if call == ("GET", MAIN)]


def _only_reads(gh, snapshot) -> None:
    """Every request since ``snapshot`` was a read: GitHub saw no write, no arm and no close."""
    assert gh["writes"] == snapshot[1] and _arms(gh) == []
    assert {call[0] for call in gh["calls"][snapshot[2]:]} <= {"GET"}


def _unchanged(scene, tid, head, snapshot, state="review_cards_created") -> None:
    """The pass changed nothing: the same events, the row still in ``state``, and GitHub was only read."""
    kb, root, repo, gh = scene
    assert _events(kb, tid) == snapshot[0]
    assert _state(kb, head) == state
    _only_reads(gh, snapshot)


def _refused(caplog) -> list:
    """The codes of the refusals the arm step reported, in order."""
    return [match.group(1) for record in caplog.records
            if record.name == LOG and (match := REFUSAL.match(record.getMessage()))]


def _renamed(db, tid, name) -> None:
    """The source card's record of H's continuation names ``name``, a card no board holds."""
    for event in _raw(db, "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'review_followup_recorded'",
                      tid):
        payload = json.loads(event["payload"])
        payload["followup_task_id"] = name
        _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(payload), event["id"])


def _refused_updates(caplog) -> list:
    """The codes of the refusals the update step reported, in order."""
    return [match.group(1) for record in caplog.records
            if record.name == UPDATE_LOG and (match := UPDATE_REFUSAL.match(record.getMessage()))]


def _published_continuation(scene, rework, head, number=42) -> str:
    """The continuation card has published a pull request of its own in the same repository, as the replacement proof
    reads it: a delivery row of the card at a commit of its own, published as ``number``, open on GitHub."""
    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    work = _git(repo, "commit-tree", f"{head}^{{tree}}", "-p", head, "-m", "the continuation's own work")
    _raw(db, "INSERT INTO kanban_deliveries (source_task_id, source_head, created_at) VALUES (?, ?, 0)", rework, work)
    _published_as(db, gh, rework, work, number)
    return work


def _dispatch_pass(kb, root) -> None:
    """One whole dispatcher pass on the default board with the builder's profile in place: a ready card is claimed and
    its git worktree really made, then the delivery steps run. Only the final launch of the worker is replaced, by one
    that starts nothing and records no process."""
    (root / "profiles" / IMPLEMENTER).mkdir(parents=True, exist_ok=True)
    conn = kb.connect()
    try:
        kb.dispatch_once(conn, spawn_fn=lambda *args, **kwargs: None)
    finally:
        conn.close()


def _archived_by_owner(kb, task) -> None:
    """The board's own archive operation, which also keeps the checkout of a card whose builder left work in it."""
    conn = kb.connect()
    try:
        assert kb.archive_task(conn, task) is True
    finally:
        conn.close()


def _branches(repo) -> dict:
    """The continuation branches of the repository and the commit each one points at."""
    listed = _git(repo, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads/delivery-return")
    return dict(line.split() for line in listed.splitlines())


def _checkout(path: Path):
    """What a card's checkout holds now: its head, its branch, its status and the file its builder works on; None
    where it has none."""
    if not path.is_dir():
        return None
    return (_git(path, "rev-parse", "HEAD"), _git(path, "rev-parse", "--abbrev-ref", "HEAD"),
            _git(path, "status", "--porcelain"), (path / "src" / "impl" / "feature.py").read_text(encoding="utf-8"))


def _new_cards(db, tid, rework) -> list:
    """H's continuation cards other than ``rework``."""
    return [task for task in _raw(db, CONTINUED, tid) if task["id"] != rework]


def _after_the_builder_worked(scene, work, path, text):
    """H sent back by its review to its builder's continuation card; the dispatcher starts that card in its own
    checkout (unless ``work`` is "none", the control: its card never started) and its builder leaves a commit on the
    card's branch ("committed") or an edit nothing commits ("uncommitted"); the repository has fetched the pull
    request's branch at H, so a commit beyond it is unpushed work. The owner archives the card with the board's own
    operation, which keeps the card's branch and keeps its checkout wherever its builder left work in it; main moves on
    with ``path`` and the setting is exactly true, so the update is refused. Returns the facts the checks need, with
    the old branch and old checkout as archive left them."""
    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(scene)
    old = f"delivery-return/{tid}-{head[:12]}"
    assert _raw(db, "SELECT branch_name FROM tasks WHERE id = ?", rework)[0]["branch_name"] == old
    _git(repo, "update-ref", f"refs/remotes/origin/delivery/{tid}", head)
    if work != "none":
        _dispatch_pass(kb, root)
        [task] = _raw(db, "SELECT status, workspace_path FROM tasks WHERE id = ?", rework)
        assert (task["status"], Path(task["workspace_path"])) == ("running", repo / ".worktrees" / rework)
        (repo / ".worktrees" / rework / "src" / "impl" / "feature.py").write_text(
            "ok = True\nmore = 1\n", encoding="utf-8")
        if work == "committed":
            _git(repo / ".worktrees" / rework, "add", "src/impl/feature.py")
            _git(repo / ".worktrees" / rework, "commit", "-m", "the builder's own work")
    _archived_by_owner(kb, rework)
    main = _main_moves(scene, path, text)
    _setting(root, "true")
    checkout = repo / ".worktrees" / rework
    return SimpleNamespace(tid=tid, head=head, base=base, rework=rework, old=old, main=main, checkout=checkout,
                           kept=(_git(repo, "rev-parse", f"refs/heads/{old}"), _checkout(checkout)))


def _started(kb, repo, new, head) -> None:
    """The dispatcher claimed the card ``new`` and made its worktree at H on the card's own branch, and recorded no
    failure of the start."""
    db = kb.kanban_db_path()
    [card] = _raw(db, "SELECT * FROM tasks WHERE id = ?", new)
    checkout = Path(card["workspace_path"])
    assert (card["status"], card["consecutive_failures"], card["last_failure_error"]) == ("running", 0, None)
    assert checkout == repo / ".worktrees" / new and checkout.is_dir()
    assert (_git(checkout, "rev-parse", "HEAD"), _git(checkout, "rev-parse", "--abbrev-ref", "HEAD")) == (
        head, card["branch_name"])
    outcomes = [run["outcome"] for run in _raw(db, "SELECT outcome FROM task_runs WHERE task_id = ?", new)]
    assert "spawn_failed" not in outcomes


def _note(kb, tid) -> None:
    """A normal comment on the source card, committed on a board connection of its own."""
    conn = kb.connect()
    try:
        kb.add_comment(conn, tid, "reviewer", "a note on the source card")
    finally:
        conn.close()


def _notes(kb, tid) -> int:
    return _raw(kb.kanban_db_path(), "SELECT COUNT(*) AS n FROM task_events WHERE task_id = ? AND kind = 'commented'",
                tid)[0]["n"]


def _closure(kb, tid, head) -> tuple:
    """What a board connection finds now: the row's state and the ``merged`` of each closed_outside event."""
    return _state(kb, head), [payload["merged"] for kind, payload in _events(kb, tid)
                              if kind == "delivery_closed_outside"]


def _release_write_window(kb, monkeypatch, before=None, after=None) -> SimpleNamespace:
    """``before`` runs just before the write transaction of ``release_return`` begins and ``after`` just after it ends,
    however it ends; every other write transaction opens as it did. Returns how often each ran."""
    real = kb.write_txn
    ran = SimpleNamespace(before=0, after=0)

    class Window:
        def __init__(self, *args, **kwargs):
            self.transaction = real(*args, **kwargs)

        def __enter__(self):
            ran.before += 1
            if before:
                before()
            return self.transaction.__enter__()

        def __exit__(self, *error):
            try:
                return self.transaction.__exit__(*error)
            finally:
                ran.after += 1
                if after:
                    after()

    def write_txn(*args, **kwargs):
        caller = sys._getframe(1)
        if caller.f_code.co_name == "release_return" and caller.f_globals["__name__"] == RELEASE:
            return Window(*args, **kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(kb, "write_txn", write_txn)
    return ran


def _closed_while_main_is_read(scene, merged) -> tuple:
    """H sent back by its review, its continuation archived, main moved on and the setting exactly true; GitHub shows
    the pull request open when the arm pass first reads it and closed (``merged`` or not) when it reads it again after
    reading main. Returns the source card and H."""
    kb, root, repo, gh = scene
    tid, head, base, rework, card = _returned_by_review(scene)
    _main_moves(scene)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: gh["ended"].__setitem__(41, merged)
    return tid, head


def _records(*events) -> sqlite3.Connection:
    """A board's event table holding only ``events``, ``(task id, kind, payload)`` in the order they were recorded: all
    that :func:`continuation_branch` and :func:`spent` read."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE task_events "
                 "(id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, kind TEXT, payload TEXT)")
    conn.executemany("INSERT INTO task_events (task_id, kind, payload) VALUES (?, ?, ?)",
                     [(tid, kind, payload if isinstance(payload, str) else json.dumps(payload))
                      for tid, kind, payload in events])
    return conn


def _recorded_continuation(source, head, card) -> tuple:
    """The source card's record that ``card`` is H's continuation, as the kernel stores it."""
    from hermes_cli import kanban_db as kb

    identity = kb._review_followup_identity_key(reviewed_task_id=source, candidate=f"{head} continuation")
    return source, "review_followup_recorded", {"identity": identity, "followup_task_id": card}


def _released(source, head, card) -> tuple:
    """The source card's delivery_base_moved of H; ``card`` is the continuation its release spent, none when None."""
    return source, "delivery_base_moved", {"head": head, **({} if card is None else {"released_return": card})}


MISSING = ...  # in a shown answer: the key is not there at all
PULLS = re.compile(rf"/repos/{re.escape(REPO)}/pulls/\d+")  # one pull request's own read, whatever its number


def _shown(pull, key, value):
    """``pull`` with ``key`` holding ``value``, or not there at all for MISSING; where ``key`` is None ``value`` is the
    whole answer."""
    if key is None:
        return value
    return {name: item for name, item in pull.items() if name != key} if value is MISSING else {**pull, key: value}


@pytest.fixture
def exact(exact_scene, monkeypatch):
    """The exact-base scene where GitHub's answer for an open pull request also shows its base, main (the table gives
    a base only for a merged one), and where gh["shown"] = (key, value) makes every read of a pull request from then
    on show ``key`` as ``value`` (see ``_shown``)."""
    kb, root, repo, gh = exact_scene
    from hermes_cli import kanban_delivery_github as transport

    inner = transport._exchange
    gh["shown"] = None

    def exchange(method, target, authorization, payload=None):
        answer = inner(method, target, authorization, payload)
        if method != "GET" or not PULLS.fullmatch(urlsplit(target).path) or answer[0] != 200:
            return answer
        pull = {"base": {"ref": "main"}, **answer[1]} if answer[1]["state"] == "open" else answer[1]
        return 200, (_shown(pull, *gh["shown"]) if gh["shown"] else pull)

    monkeypatch.setattr(transport, "_exchange", exchange)
    return exact_scene


@pytest.mark.parametrize("status", OPEN)
def test_open_return_card_changes_nothing(exact, status):
    """H's continuation is in progress, whatever its open status: main has moved on and the setting is exactly true,
    and two whole passes read nothing of main, record nothing and send nothing, as before."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _archive(kb, rework, status)
    _main_moves(exact)
    _setting(root, "true")
    snapshot = _snapshot(exact, tid)

    _tick(kb)
    _tick(kb)

    _unchanged(exact, tid, head, snapshot)
    assert _main_reads(gh, snapshot) == []


def test_done_return_card_is_left_to_the_replace_close(exact):
    """A done continuation is the card whose published rework closes the old pull request, as before: this change
    reads no main, records nothing and sends nothing for it."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _archive(kb, rework, "done")
    _main_moves(exact)
    _setting(root, "true")
    snapshot = _snapshot(exact, tid)

    _tick(kb)
    _tick(kb)

    _unchanged(exact, tid, head, snapshot)
    assert _main_reads(gh, snapshot) == []


@pytest.mark.parametrize(
    "value", [None, "false", '"true"', '"yes"'], ids=["absent", "false", "quoted_true", "quoted_yes"]
)
def test_exact_base_off_changes_nothing(exact, value):
    """With exact_base absent, false or any text, an archived continuation starts nothing: no main read, no record."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _archive(kb, rework)
    _main_moves(exact)
    _setting(root, value)
    snapshot = _snapshot(exact, tid)

    _tick(kb)
    _tick(kb)

    _unchanged(exact, tid, head, snapshot)
    assert _main_reads(gh, snapshot) == []


def test_archived_review_return_moves_the_row_to_base_moved_when_main_moved(exact):
    """H's continuation is archived and main is neither H's reviewed base nor in H: one arm pass reads main, moves the
    row to base_moved and records one delivery_base_moved naming the reviewed base, the observed main, the cards that
    requested the changes and the archived continuation. Only reads go to GitHub, and no claim is left on the row."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    assert _base_moved(kb, tid) == [{
        "delivery_id": _delivery(kb, head), "head": head, "pull_request_number": 41, "repository": REPO,
        "reviewed_base": base, "observed_main": main, "cards": [card], "released_return": rework}]
    assert _state(kb, head) == "base_moved"
    assert _raw(kb.kanban_db_path(), "SELECT publish_lease FROM kanban_deliveries WHERE source_head = ?",
                head) == [{"publish_lease": None}]
    assert len(_main_reads(gh, snapshot)) == 1
    _only_reads(gh, snapshot)


def test_archived_return_with_main_unmoved_records_waiting_once_and_changes_nothing(exact):
    """Main is still H's reviewed base: the row waits and keeps its state. One waiting record, with the code
    review_return_archived, says so on the source card, however many passes follow; once main moves on, the next pass
    records base_moved, and the waiting record stays the only one."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    gh["main"] = base
    _setting(root, "true")
    _archive(kb, rework)
    snapshot = _snapshot(exact, tid)

    _arm(kb)
    _arm(kb)
    _arm(kb)

    [waited] = _waited(kb, tid, CODE)
    assert {key: waited[key] for key in ("head", "rework", "reviewed_base", "observed_main")} == {
        "head": head, "rework": rework, "reviewed_base": base, "observed_main": base}
    assert [kind for kind, _ in _events(kb, tid)] == [kind for kind, _ in snapshot[0]] + ["delivery_review_waiting"]
    assert (_state(kb, head), _base_moved(kb, tid), len(_main_reads(gh, snapshot))) == ("review_cards_created", [], 3)
    _only_reads(gh, snapshot)

    main = _main_moves(exact)
    _arm(kb)

    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [main]
    assert (_state(kb, head), len(_waited(kb, tid, CODE))) == ("base_moved", 1)


@pytest.mark.parametrize("answer, code", [
    pytest.param("timeout", "transport_failed", id="no_answer"),
    pytest.param((404, {"message": "Not Found"}), "return_main_not_shown", id="not_found"),
    pytest.param((200, {"ref": "refs/heads/main", "object": {"sha": "main"}}), "branch_unreadable", id="malformed"),
    pytest.param((200, {"ref": "refs/heads/other", "object": {"sha": "a" * 40}}), "branch_unreadable", id="other_ref"),
])
def test_main_unreadable_records_nothing(exact, caplog, answer, code):
    """GitHub gives no answer, shows no main, answers what cannot be read or names another ref: nothing is recorded,
    one warning gives the refusal, and the next pass reads again and records base_moved."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["main_answer"] = answer
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, [code])

    gh["main_answer"] = None
    _arm(kb)

    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [main]
    assert _state(kb, head) == "base_moved"


def test_red_check_continuation_archive_still_moves_the_row(red, exact):
    """H's red check returned the work. Its continuation archived, main moved on and the setting exactly true, one pass
    records one delivery_base_moved with no card and no released_return, and makes the one update card, exactly as
    before this change; nothing is recorded as a review return."""
    kb, root, repo, gh = exact
    tid, head, base, rework = _returned_for_red(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)

    _tick(kb)

    [moved] = _base_moved(kb, tid)
    assert (moved["reviewed_base"], moved["observed_main"], moved["cards"], "released_return" in moved) == (
        base, main, [], False)
    card = _update(kb, tid)
    assert (card["base_commit"], _state(kb, head), _waited(kb, tid, CODE)) == (main, "updated", [])
    assert _parents(repo, _head(repo, card)) == [head, main]


def test_archive_during_the_pass_is_seen_on_the_next_pass(exact, monkeypatch):
    """The continuation is archived while a pass is running, after that pass read it: the pass changes nothing, and the
    next pass, which sees it archived, records base_moved once."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    snapshot = _snapshot(exact, tid)
    original, archived = kd._return_review, []

    def archive_then_return(*args):
        if not archived:
            _archive(kb, rework)
            archived.append(True)
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(kd, "_return_review", archive_then_return)
        _arm(kb)
        assert archived
        _unchanged(exact, tid, head, snapshot)
        assert _main_reads(gh, snapshot) == []

        _arm(kb)

    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [main]
    assert _state(kb, head) == "base_moved"


def test_restore_between_read_and_write_records_nothing(exact, caplog):
    """The continuation is archived when the pass reads it, and put back to work while GitHub is read: the write
    finds it not archived, writes nothing and reports one refusal. Archived again, the next pass records base_moved."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: _archive(kb, rework, "ready")
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_changed"])

    _archive(kb, rework)
    _arm(kb)

    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [main]


def test_two_passes_record_base_moved_once(exact, caplog):
    """A second pass runs whole while the first is reading main: it records base_moved, and the first, whose evidence
    changed, writes nothing and reports one refusal. One delivery_base_moved, one released continuation."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: _arm(kb)
    caplog.set_level(logging.WARNING, logger=LOG)

    _arm(kb)

    [moved] = _base_moved(kb, tid)
    assert (moved["released_return"], moved["observed_main"], _state(kb, head)) == (rework, main, "base_moved")
    assert _refused(caplog) == ["return_changed"]
    assert gh["writes"] == [] and _arms(gh) == []


@pytest.mark.parametrize("merged", [False, True], ids=["closed", "merged"])
def test_pull_request_closed_outside_is_marked_closed_outside(exact, caplog, merged):
    """GitHub shows the pull request closed (or merged) when the pass reads it once more: the row is marked closed
    outside with one event that says whether it was merged, no base_moved and no waiting record follow, and nothing
    but reads is sent."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: gh["ended"].__setitem__(41, merged)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    assert _state(kb, head) == "closed_outside"
    assert [payload["merged"] for kind, payload in _events(kb, tid) if kind == "delivery_closed_outside"] == [merged]
    assert (_base_moved(kb, tid), _waited(kb, tid, CODE)) == ([], [])
    _only_reads(gh, snapshot)


@pytest.mark.parametrize("merged", [False, True], ids=["closed", "merged"])
def test_a_pull_request_already_closed_starts_nothing_and_says_why(exact, merged):
    """GitHub already shows the pull request closed (or merged) when the pass begins: the row is marked closed
    outside with the one event that says whether it was merged, main is never read and nothing is started."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["ended"][41] = merged
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    assert _state(kb, head) == "closed_outside"
    assert [payload["merged"] for kind, payload in _events(kb, tid) if kind == "delivery_closed_outside"] == [merged]
    assert (_base_moved(kb, tid), _waited(kb, tid, CODE), _main_reads(gh, snapshot)) == ([], [], [])
    _only_reads(gh, snapshot)


def test_update_uses_main_as_read_at_update_time(exact):
    """Main moves on again after the row became base_moved: the update card is made on the main the update step
    reads, the later one, while the record of the release keeps the main the arm read."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    first = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    _arm(kb)
    assert _state(kb, head) == "base_moved"
    later = _main_moves(exact, "src/impl/later.py", "later = 1\n")

    _tick(kb)

    update = _update(kb, tid)
    assert (update["base_commit"], _state(kb, head)) == (later, "updated")
    assert _parents(repo, _head(repo, update)) == [head, later]
    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [first]


UNLISTED = [
    pytest.param("review_cards_created", status, id=f"status_{name}") for status, name in (
        ("triage", "triage"), ("scheduled", "scheduled"), ("", "empty"), ("ärchived", "multibyte"),
        ("archived\u0000", "nul_after_archived"), ("\u0000", "nul"))
] + [
    pytest.param(state, "archived", id=f"row_{state}") for state in (
        "open", "base_moved", "updated", "returned_for_changes", "replaced", "merged", "closed_outside")
]


@pytest.mark.parametrize("state, status", UNLISTED)
def test_unlisted_row_state_or_card_status_changes_nothing(exact, caplog, state, status):
    """The step reads a row in state review_cards_created whose continuation is todo, ready, running, blocked, review,
    done or archived, and nothing else. Any other card status, empty, multibyte or with a NUL, is refused with one
    warning; a row in any other state is not read at all. Either way nothing is read of main, recorded or sent."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework, status)
    _raw(kb.kanban_db_path(), "UPDATE kanban_deliveries SET pull_request_state = ? WHERE source_head = ?", state, head)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot, state)
    assert (_refused(caplog), _main_reads(gh, snapshot)) == (
        ["return_card_status"] if state == "review_cards_created" else [], [])


@pytest.mark.parametrize("name, codes", [
    pytest.param("t_missing", ["return_card_status"], id="missing_card"),
    pytest.param("t_ünï✓", ["return_card_status"], id="multibyte_name"),
    pytest.param("t_x\u0000y", ["return_card_status"], id="nul_name"),
    pytest.param("", [], id="empty_name"),
])
def test_a_continuation_the_board_cannot_find_changes_nothing(exact, caplog, name, codes):
    """The source card's record names a continuation no board row holds, or names none: nothing is read of main,
    recorded or sent, and a named one that is missing is reported with one warning."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    _renamed(kb.kanban_db_path(), tid, name)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (_refused(caplog), _main_reads(gh, snapshot)) == (codes, [])


def test_a_return_with_no_record_of_its_review_is_left_to_the_return_step(exact):
    """No review_returned record of H, as a store that never wrote one shows: this change starts nothing and records
    no waiting reason of its own; the return step decides, as before."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    _raw(kb.kanban_db_path(), "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_review_waiting'", tid)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    assert (_base_moved(kb, tid), _waited(kb, tid, CODE), _main_reads(gh, snapshot)) == ([], [], [])
    assert _state(kb, head) == "review_cards_created"
    _only_reads(gh, snapshot)


def test_a_row_in_another_state_is_refused_before_any_read_or_write(exact):
    """The row must be in state review_cards_created: handed another, the step refuses before it reads or writes."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_return_release as release

    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    [row] = _raw(db, "SELECT d.*, ? AS repository FROM kanban_deliveries AS d WHERE d.source_head = ?", REPO, head)
    snapshot = _snapshot(exact, tid)

    for state in ("open", "base_moved", "merged", "", None):
        with pytest.raises(kd.PublishRefused) as refused:
            release.release_return(db, {**row, "pull_request_state": state}, None, None, [card])
        assert refused.value.code == "return_row_state"

    _unchanged(exact, tid, head, snapshot)
    assert _main_reads(gh, snapshot) == []


@pytest.mark.parametrize("lost", ["reviewed_base", "head_in_checkout"])
def test_a_reviewed_base_or_head_git_cannot_read_records_nothing(exact, caplog, lost):
    """The publish bound no base to H, or the card's checkout holds neither H nor its base: nothing is recorded and one
    warning reports it; no update could be made from such a record."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    if lost == "reviewed_base":
        _raw(db, "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_bound'", tid)
    else:
        empty = repo.parent / "empty-checkout"
        _git(repo.parent, "init", "-q", str(empty))
        _raw(db, "UPDATE tasks SET workspace_path = ? WHERE id = ?", str(empty), tid)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (_refused(caplog), _base_moved(kb, tid)) == (["no_repository"], [])


def test_evidence_that_changed_while_main_was_read_writes_nothing(exact, caplog):
    """A review card of H is reopened while GitHub is read, so the evidence the pass began with is gone: nothing is
    written and one refusal is reported; once the card is done again, the next pass records base_moved."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: _raw(db, "UPDATE tasks SET status = 'ready' WHERE id = ?", card)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_changed"])

    _done(db)
    _arm(kb)

    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [main]


@pytest.mark.parametrize("when", ["before", "during"])
def test_a_pull_request_another_pass_holds_is_left_alone(exact, caplog, when):
    """Another pass holds the pull request's claim, before this pass begins or while it reads main: nothing is
    written; while it reads, the refusal is reported."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)

    def claim():
        _raw(db, "UPDATE kanban_deliveries SET publish_lease = 'another-pass' WHERE source_head = ?", head)

    if when == "before":
        claim()
    else:
        gh["hooks"]["MAIN"] = claim
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    if when == "before":
        assert _main_reads(gh, snapshot) == []
    else:
        assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_changed"])


@pytest.mark.parametrize("moved", [True, False], ids=["main_moved", "main_unmoved"])
def test_a_write_that_fails_after_the_open_rolls_back_and_is_tried_again(exact, monkeypatch, moved):
    """The write transaction fails after it began: the row keeps its state and no event is recorded; the next pass
    does what the failed one would have."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    gh["main"] = _main_moves(exact) if moved else base
    _setting(root, "true")
    _archive(kb, rework)
    snapshot = _snapshot(exact, tid)

    def failing(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(kd.kb, "_append_event", failing)
        _arm(kb)

    _unchanged(exact, tid, head, snapshot)

    _arm(kb)

    assert (len(_base_moved(kb, tid)), len(_waited(kb, tid, CODE))) == ((1, 0) if moved else (0, 1))
    assert _state(kb, head) == ("base_moved" if moved else "review_cards_created")


def test_a_pull_request_read_that_fails_records_nothing_and_is_tried_again(exact, caplog):
    """GitHub does not answer the pass's second read of the pull request: nothing is recorded, one warning reports
    it, and the next pass records base_moved."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)

    def broken():
        raise transport.GitHubTransportError("network_error")

    gh["hooks"]["MAIN"] = lambda: gh["hooks"].__setitem__("PULL", broken)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert _refused(caplog) == ["transport_failed"]

    _arm(kb)

    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [main]


def test_archiving_again_does_not_start_a_second_review(exact, caplog):
    """After the release, the continuation is put back to work and archived again, in whole passes: still one
    delivery_base_moved, one update and one card. A stale row put back to waiting, with a delivery_base_moved a
    previous version stored (none names a release) beside it, is not released a second time for the same
    continuation: the continuation was spent by its release, so today's return path runs, which records nothing and
    reads no main."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    stored = {"delivery_id": _delivery(kb, head), "head": head, "pull_request_number": 41, "repository": REPO,
              "reviewed_base": base, "observed_main": base, "cards": [card]}
    _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'delivery_base_moved', ?, 0)",
         tid, json.dumps(stored))
    _archive(kb, rework)
    _tick(kb)

    [stored_by_previous, moved] = _base_moved(kb, tid)
    assert (stored_by_previous, moved["released_return"], moved["observed_main"]) == (stored, rework, main)
    cards = _raw(db, UPDATES, tid)
    assert len(cards) == 1 and len(_updated(kb, tid)) == 1

    _archive(kb, rework, "ready")
    _archive(kb, rework)
    _tick(kb)
    _tick(kb)

    assert _base_moved(kb, tid) == [stored, moved]
    assert (_raw(db, UPDATES, tid), len(_updated(kb, tid))) == (cards, 1)

    _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'review_cards_created' WHERE source_head = ?", head)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (_refused(caplog), _base_moved(kb, tid), _main_reads(gh, snapshot)) == ([], [stored, moved], [])


def _released_and_updated(scene, monkeypatch):
    """H's continuation archived, main moved on a file outside the owned paths and GitHub holding the delivery branch:
    one whole pass releases the row and the update step fast-forwards the pull request to the updated head U."""
    kb, root, repo, gh = scene
    tid, head, base, rework, card = _returned_by_review(scene)
    _on_github(scene, monkeypatch, tid, head)
    main = _main_moves(scene, "docs/other.md", "other\n", where="local")
    _setting(root, "true")
    _archive(kb, rework)
    _tick(kb)
    [updated] = _updated(kb, tid)
    return tid, head, base, rework, card, main, updated


def test_release_then_update_publishes_a_new_head_with_new_review_cards(exact, monkeypatch):
    """The whole of the owner's ask: the archived continuation of a review return, one pass records base_moved and the
    update step moves the same pull request on to a new head U on main, with no second pull request and no close; the
    next pass reads U's check and makes U's own review cards."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card, main, updated = _released_and_updated(exact, monkeypatch)

    update = updated["update_head"]
    assert (updated["clean"], updated["head"], updated["observed_main"]) == (True, head, main)
    assert _parents(repo, update) == [head, main]
    assert _git(gh["bare"], "rev-parse", f"refs/heads/delivery/{tid}") == update
    [moved] = _base_moved(kb, tid)
    assert (moved["released_return"], moved["reviewed_base"], moved["observed_main"]) == (rework, base, main)
    assert [tuple(row.values()) for row in _raw(
        db, "SELECT source_head, pull_request_number, pull_request_head, pull_request_state FROM kanban_deliveries "
        "WHERE source_task_id = ? ORDER BY id", tid)] == [(head, 41, head, "updated"), (update, 41, update, "open")]
    assert (_closes(gh), [call for call in gh["calls"] if call[0] == "POST"], _arms(gh)) == ([], [], [])

    _tick(kb)

    reviews = _raw(db, "SELECT idempotency_key FROM tasks WHERE idempotency_key LIKE ?", f"review:{tid}:{update}:%")
    assert [review["idempotency_key"] for review in reviews] == [f"review:{tid}:{update}:R12"]
    assert (_state(kb, update), _state(kb, head)) == ("review_cards_created", "updated")


def test_the_new_head_sent_back_again_gets_its_own_continuation_and_no_loop(exact, monkeypatch):
    """The review of the new head U requests changes again: U gets its own continuation, a new identity beside H's
    archived one, recorded once; further passes make no second one for U and no second delivery_base_moved."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card, main, updated = _released_and_updated(exact, monkeypatch)
    update = updated["update_head"]
    _tick(kb)
    [review] = _raw(db, "SELECT id FROM tasks WHERE idempotency_key = ?", f"review:{tid}:{update}:R12")
    _done(db)
    _reviews(gh, ("CHANGES_REQUESTED", update, review["id"]))

    _tick(kb)
    _tick(kb)
    _tick(kb)

    again = [task["id"] for task in _raw(db, CONTINUED, tid) if task["id"] != rework]
    assert len(again) == 1
    assert [payload["rework"] for payload in _waited(kb, tid, "review_returned")] == [rework, again[0]]
    assert [payload["head"] for payload in _waited(kb, tid, "review_returned")] == [head, update]
    assert (len(_base_moved(kb, tid)), _state(kb, update)) == (1, "review_cards_created")


def _sent_back_by_the_update(scene, tid, head, rework) -> None:
    """Main moved on a file H changed too, the continuation archived: the update step cannot make the update, so the
    row goes back to the builder (returned_for_changes) on the one continuation the head already has, with no update
    card, no update result and nothing sent to GitHub."""
    kb, root, repo, gh = scene
    db = kb.kanban_db_path()
    main = _main_moves(scene, "src/impl/feature.py", "ok = True\n")
    _setting(root, "true")
    _archive(kb, rework)

    _tick(kb)

    assert (_state(kb, head), _raw(db, UPDATES, tid), _updated(kb, tid)) == ("returned_for_changes", [], [])
    assert [moved["observed_main"] for moved in _base_moved(kb, tid)] == [main]
    assert [task["id"] for task in _raw(db, CONTINUED, tid)] == [rework]
    assert (_closes(gh), _arms(gh)) == ([], [])


@pytest.mark.parametrize("path, text", REFUSED_UPDATES, ids=REFUSED_UPDATE_IDS)
def test_an_update_the_builder_must_make_gives_the_builder_one_new_card_after_a_review_return(exact, path, text):
    """Failure 10 for a review return: the update step refuses (the update would change another set of paths than the
    approved one, or git reports a file/directory conflict), and after three passes the row is back with its builder on
    exactly one new continuation card of the same head, recorded after the released one, which stays archived. The
    release was recorded once and GitHub was only read."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact, path, text)
    _setting(root, "true")
    _archive(kb, rework)
    snapshot = _snapshot(exact, tid)

    _tick(kb)
    _tick(kb)
    _tick(kb)

    assert (_state(kb, head), _raw(db, UPDATES, tid), _updated(kb, tid)) == ("returned_for_changes", [], [])
    [moved] = _base_moved(kb, tid)
    assert (moved["released_return"], moved["observed_main"]) == (rework, main)
    [source] = _raw(db, "SELECT * FROM tasks WHERE id = ?", tid)
    [kept] = [task for task in _raw(db, CONTINUED, tid) if task["id"] == rework]
    [new] = [task for task in _raw(db, CONTINUED, tid) if task["id"] != rework]
    assert (kept["status"], new["status"] != "archived") == ("archived", True)
    assert (new["base_commit"], new["assignee"]) == (head, IMPLEMENTER)
    assert {key: new[key] for key in KEPT} == {key: source[key] for key in KEPT}
    assert [json.loads(event["payload"])["followup_task_id"] for event in _raw(
        db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'review_followup_recorded' ORDER BY id",
        tid)] == [rework, new["id"]]
    assert (_closes(gh), _arms(gh)) == ([], [])
    _only_reads(gh, snapshot)


@pytest.mark.parametrize("path, text", REFUSED_UPDATES, ids=REFUSED_UPDATE_IDS)
@pytest.mark.parametrize("work", ["committed", "uncommitted", "none"])
def test_an_update_the_builder_must_make_after_the_owner_archived_a_worked_on_card_gives_one_usable_new_card(
        exact, caplog, work, path, text):
    """Failure 10 after the real archive operation and the real dispatcher start: the builder of H's continuation
    committed on its branch, left an edit uncommitted, or never started (the control); the owner archived the card,
    main moved on and the update is refused. Over three passes the row goes back to its builder on exactly one new card
    that sits on a branch of its own at H, which is not the archived card's; the dispatcher starts it with no failure,
    and the archived card's branch and checkout stay as archive left them. GitHub was only read."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    made = _after_the_builder_worked(exact, work, path, text)
    tid, head, rework, old = made.tid, made.head, made.rework, made.old
    assert (made.kept[0] == head) == (work != "committed")
    assert (made.kept[1] is None) == (work == "none")
    if work != "none":
        assert made.kept[1] == (made.kept[0], old, "M src/impl/feature.py" if work == "uncommitted" else "",
                                "ok = True\nmore = 1\n")
    caplog.set_level(logging.WARNING, logger=UPDATE_LOG)
    snapshot = _snapshot(exact, tid)

    _dispatch_pass(kb, root)

    assert (_state(kb, head), _raw(db, UPDATES, tid), _updated(kb, tid)) == ("returned_for_changes", [], [])
    [moved] = _base_moved(kb, tid)
    assert (moved["released_return"], moved["observed_main"]) == (rework, made.main)
    [new] = _new_cards(db, tid, rework)
    assert (new["branch_name"], new["base_commit"], new["assignee"]) == (f"{old}-{rework}", head, IMPLEMENTER)
    assert _branches(repo) == {old: made.kept[0], new["branch_name"]: head}
    assert _refused_updates(caplog) == []

    _dispatch_pass(kb, root)
    _started(kb, repo, new["id"], head)
    _dispatch_pass(kb, root)

    assert [task["id"] for task in _new_cards(db, tid, rework)] == [new["id"]]
    assert (_state(kb, head), len(_base_moved(kb, tid)), _refused_updates(caplog)) == ("returned_for_changes", 1, [])
    assert [json.loads(event["payload"])["followup_task_id"] for event in _raw(
        db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'review_followup_recorded' ORDER BY id",
        tid)] == [rework, new["id"]]
    assert _branches(repo) == {old: made.kept[0], new["branch_name"]: head}
    assert (_git(repo, "rev-parse", f"refs/heads/{old}"), _checkout(made.checkout)) == made.kept
    assert [task["status"] for task in _raw(db, "SELECT status FROM tasks WHERE id = ?", rework)] == ["archived"]
    assert (_closes(gh), _arms(gh)) == ([], [])
    _only_reads(gh, snapshot)


@pytest.mark.parametrize("path, text", REFUSED_UPDATES, ids=REFUSED_UPDATE_IDS)
def test_a_pass_stopped_before_the_card_was_stored_leaves_only_the_new_branch_which_the_next_pass_reuses(
        exact, monkeypatch, caplog, path, text):
    """The pass that makes the builder's new branch stops before its card is stored, as when the write fails: nothing
    but that branch is left, at H beside the archived card's, which its builder moved off H, and the row stays
    base_moved. The next pass reuses that branch: one card on it, no other branch made."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    made = _after_the_builder_worked(exact, "committed", path, text)
    tid, head, rework, old = made.tid, made.head, made.rework, made.old
    new = f"{old}-{rework}"
    real = kd._continuation

    def stopped(*args, **kwargs):
        raise RuntimeError("the pass stops with its branch made and no card stored")

    monkeypatch.setattr(kd, "_continuation", stopped)
    caplog.set_level(logging.WARNING, logger=UPDATE_LOG)

    _dispatch_pass(kb, root)

    assert [record.levelname for record in caplog.records if record.name == UPDATE_LOG] == ["ERROR"]
    assert (_state(kb, head), _new_cards(db, tid, rework), _raw(db, UPDATES, tid)) == ("base_moved", [], [])
    assert _branches(repo) == {old: made.kept[0], new: head}
    assert [moved["released_return"] for moved in _base_moved(kb, tid)] == [rework]

    monkeypatch.setattr(kd, "_continuation", real)
    _dispatch_pass(kb, root)

    [card] = _new_cards(db, tid, rework)
    assert (_state(kb, head), card["branch_name"], card["base_commit"]) == ("returned_for_changes", new, head)
    assert _branches(repo) == {old: made.kept[0], new: head}
    assert (_git(repo, "rev-parse", f"refs/heads/{old}"), _checkout(made.checkout)) == made.kept


SOURCE, HEAD_SHA, OTHER_HEAD, OTHER_SOURCE = "t_5ea1ed01", "a1b2c3d4e5f6" + "0" * 28, "f" * 40, "t_0ther001"
USUAL = f"delivery-return/{SOURCE}-{HEAD_SHA[:12]}"
FIRST, SECOND = "t_aaaa0001", "t_bbbb0002"
UNSPENT = {
    "no_record_at_all": lambda: [],
    "a_continuation_no_release_spent": lambda: [_recorded_continuation(SOURCE, HEAD_SHA, FIRST)],
    "a_release_the_previous_version_stored_with_no_card": lambda: [
        _recorded_continuation(SOURCE, HEAD_SHA, FIRST), _released(SOURCE, HEAD_SHA, None)],
    "a_release_naming_an_empty_card": lambda: [
        _recorded_continuation(SOURCE, HEAD_SHA, FIRST), _released(SOURCE, HEAD_SHA, "")],
    "a_release_naming_no_string": lambda: [
        _recorded_continuation(SOURCE, HEAD_SHA, FIRST), (SOURCE, "delivery_base_moved", {
            "head": HEAD_SHA, "released_return": None}), (SOURCE, "delivery_base_moved", [HEAD_SHA, FIRST])],
    "a_release_of_another_head": lambda: [
        _recorded_continuation(SOURCE, HEAD_SHA, FIRST), _released(SOURCE, OTHER_HEAD, FIRST)],
    "a_release_of_another_card": lambda: [
        _recorded_continuation(SOURCE, HEAD_SHA, FIRST), _released(SOURCE, HEAD_SHA, SECOND)],
    "a_release_recorded_on_another_source_card": lambda: [
        _recorded_continuation(SOURCE, HEAD_SHA, FIRST), _released(OTHER_SOURCE, HEAD_SHA, FIRST)],
    "a_continuation_of_another_head": lambda: [
        _recorded_continuation(SOURCE, OTHER_HEAD, FIRST), _released(SOURCE, OTHER_HEAD, FIRST)],
    "a_continuation_of_another_source_card": lambda: [
        _recorded_continuation(OTHER_SOURCE, HEAD_SHA, FIRST), _released(OTHER_SOURCE, HEAD_SHA, FIRST)],
    "a_follow_up_of_another_identity": lambda: [
        (SOURCE, "review_followup_recorded", {"identity": "other", "followup_task_id": FIRST}),
        _released(SOURCE, HEAD_SHA, FIRST)],
    "a_continuation_with_an_empty_card_id": lambda: [
        _recorded_continuation(SOURCE, HEAD_SHA, ""), _released(SOURCE, HEAD_SHA, "")],
    "a_continuation_with_no_card_id": lambda: [
        (SOURCE, "review_followup_recorded", {"identity": _recorded_continuation(SOURCE, HEAD_SHA, "")[2]["identity"]}),
        _released(SOURCE, HEAD_SHA, None)],
}


@pytest.mark.parametrize("events", UNSPENT.values(), ids=UNSPENT.keys())
def test_where_no_release_spent_a_continuation_of_h_the_branch_keeps_its_usual_name(events):
    """Today's name, from the source card and the first 12 characters of H, whenever the records show no continuation of
    H that a release of H spent: none at all, one nobody spent, a release a previous version stored with no card (or an
    empty or a non-string one), and records of another head, card, source card or identity."""
    from hermes_cli import kanban_delivery_return_release as release

    conn = _records(*events())

    assert release.continuation_branch(conn, SOURCE, HEAD_SHA) == USUAL
    assert release.continuation_branch(conn, SOURCE, HEAD_SHA) == USUAL


def test_the_card_a_release_spent_names_the_branch_after_the_usual_name_on_every_call():
    """The one continuation of H that a release of H spent adds its id after the usual name; the same records give
    the same name on every call, and the naming writes nothing."""
    from hermes_cli import kanban_delivery_return_release as release

    conn = _records(_recorded_continuation(SOURCE, HEAD_SHA, FIRST), _released(SOURCE, HEAD_SHA, FIRST))
    changes = conn.total_changes

    assert [release.continuation_branch(conn, SOURCE, HEAD_SHA) for _ in range(3)] == [f"{USUAL}-{FIRST}"] * 3
    assert conn.total_changes == changes
    assert release.continuation_branch(conn, SOURCE, OTHER_HEAD) == f"delivery-return/{SOURCE}-{OTHER_HEAD[:12]}"
    assert release.continuation_branch(conn, OTHER_SOURCE, HEAD_SHA) == (
        f"delivery-return/{OTHER_SOURCE}-{HEAD_SHA[:12]}")


def test_the_newest_continuation_of_h_that_a_release_spent_names_the_branch():
    """With two continuations of H recorded the newest one a release spent decides, however the releases were
    recorded: a later continuation nobody spent leaves the earlier spent one the newest spent."""
    from hermes_cli import kanban_delivery_return_release as release

    first, second = _recorded_continuation(SOURCE, HEAD_SHA, FIRST), _recorded_continuation(SOURCE, HEAD_SHA, SECOND)
    spent_first, spent_second = _released(SOURCE, HEAD_SHA, FIRST), _released(SOURCE, HEAD_SHA, SECOND)

    names = [release.continuation_branch(_records(*events), SOURCE, HEAD_SHA) for events in (
        (first, spent_first, second), (first, second, spent_first), (first, spent_first, second, spent_second),
        (first, second, spent_second, spent_first), (first, second, spent_second))]

    assert names == [f"{USUAL}-{FIRST}", f"{USUAL}-{FIRST}", f"{USUAL}-{SECOND}", f"{USUAL}-{SECOND}",
                     f"{USUAL}-{SECOND}"]


@pytest.mark.parametrize("card", ["t_é", "t_日本語", "t_a\x00b", "t_a b", "t_a/b", "..", "t_a\nb", "t_a-b", "-t_ab",
                                  "t_a.lock", 5, True, ["t_a"]], ids=repr)
def test_a_spent_card_whose_id_no_branch_can_be_named_from_is_refused_and_named_in_the_refusal(card):
    """Multibyte or NUL text, a space, a slash, dots, a new line, a dash or a non-string in the id of the card a release
    spent: the naming refuses with branch_not_at_head, which the steps report, and names the id."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_return_release as release

    conn = _records(_recorded_continuation(SOURCE, HEAD_SHA, card), _released(SOURCE, HEAD_SHA, card))

    with pytest.raises(kd.PublishRefused) as refused:
        release.continuation_branch(conn, SOURCE, HEAD_SHA)

    assert (refused.value.code, repr(card) in refused.value.detail) == ("branch_not_at_head", True)


def test_a_read_that_raises_names_no_branch_and_does_not_fall_back_to_the_usual_name():
    """A board that cannot be read, or a record that cannot be read, stops the naming with the error: the usual name,
    which is the archived card's, is never given as a guess."""
    from hermes_cli import kanban_delivery_return_release as release

    class Locked:
        def execute(self, *args, **kwargs):
            raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError):
        release.continuation_branch(Locked(), SOURCE, HEAD_SHA)
    for events in ([(SOURCE, "review_followup_recorded", "{not json")],
                   [_recorded_continuation(SOURCE, HEAD_SHA, FIRST), (SOURCE, "delivery_base_moved", "{not json")]):
        with pytest.raises(ValueError):
            release.continuation_branch(_records(*events), SOURCE, HEAD_SHA)


@pytest.mark.parametrize("path, text", REFUSED_UPDATES, ids=REFUSED_UPDATE_IDS)
def test_a_row_an_earlier_pass_released_gets_its_card_on_the_branch_named_after_the_released_card(exact, path, text):
    """The release of one pass and the update step of a later pass, as when a pass stopped between them (the record
    stored by the previous version): the records on the board alone name the new card's branch. After the release the
    row waits as base_moved, with no new card and no new branch; the next pass makes both."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    made = _after_the_builder_worked(exact, "none", path, text)
    tid, head, rework, old = made.tid, made.head, made.rework, made.old

    _arm(kb)

    assert (_state(kb, head), [moved["released_return"] for moved in _base_moved(kb, tid)]) == ("base_moved", [rework])
    assert (_new_cards(db, tid, rework), _branches(repo)) == ([], {old: head})

    _dispatch_pass(kb, root)

    [new] = _new_cards(db, tid, rework)
    assert (_state(kb, head), new["branch_name"], new["base_commit"]) == (
        "returned_for_changes", f"{old}-{rework}", head)
    assert _branches(repo) == {old: head, new["branch_name"]: head}


def test_a_release_with_no_card_in_its_record_names_no_new_branch_and_makes_no_new_card(exact, caplog):
    """The record of a release stored with no released card spends nothing, so the archived card is still H's
    continuation: the refused update ends where it ended before this change, with no new card and no new branch."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    made = _after_the_builder_worked(exact, "none", *REFUSED_UPDATES[0])
    tid, head, rework, old = made.tid, made.head, made.rework, made.old
    _arm(kb)
    [event] = _raw(db, "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'delivery_base_moved'", tid)
    payload = json.loads(event["payload"])
    del payload["released_return"]
    _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(payload), event["id"])
    caplog.set_level(logging.WARNING, logger=UPDATE_LOG)

    _dispatch_pass(kb, root)
    _dispatch_pass(kb, root)

    assert (_state(kb, head), _new_cards(db, tid, rework), _branches(repo)) == ("returned_for_changes", [], {old: head})
    assert _refused_updates(caplog) == []


@pytest.mark.parametrize("when", ["before_the_branch_is_proven", "in_the_write_transaction"])
def test_the_new_branch_found_off_h_refuses_every_pass_and_makes_no_card_until_it_is_at_h_again(
        exact, monkeypatch, caplog, when):
    """The branch the new card would sit on exists at another commit, from the start or because it moved off H after the
    pass proved it and before the card was stored: every pass is refused with branch_not_at_head, the row stays
    base_moved, no card is made and the archived card's branch stays where it is; once the branch is at H again the
    next pass makes the card on it."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    made = _after_the_builder_worked(exact, "committed", *REFUSED_UPDATES[0])
    tid, head, rework, old = made.tid, made.head, made.rework, made.old
    new, real = f"{old}-{rework}", kd._return_branch
    if when == "before_the_branch_is_proven":
        _git(repo, "branch", new, made.base)
    else:
        def moved_off_h(db_path, row):
            found = real(db_path, row)
            _git(repo, "branch", "-f", new, made.base)
            return found

        monkeypatch.setattr(kd, "_return_branch", moved_off_h)
    caplog.set_level(logging.WARNING, logger=UPDATE_LOG)

    _dispatch_pass(kb, root)
    monkeypatch.setattr(kd, "_return_branch", real)
    _dispatch_pass(kb, root)

    assert _refused_updates(caplog) == ["branch_not_at_head"] * 2
    assert [("write transaction" in record.getMessage()) for record in caplog.records if record.name == UPDATE_LOG] == [
        when == "in_the_write_transaction", False]
    assert (_state(kb, head), _new_cards(db, tid, rework), len(_base_moved(kb, tid))) == ("base_moved", [], 1)
    assert _branches(repo) == {old: made.kept[0], new: made.base}

    _git(repo, "branch", "-f", new, head)
    _dispatch_pass(kb, root)

    [card] = _new_cards(db, tid, rework)
    assert (_state(kb, head), card["branch_name"], card["base_commit"]) == ("returned_for_changes", new, head)
    assert _branches(repo) == {old: made.kept[0], new: head}


@pytest.mark.parametrize("odd", ["t_é", "t_a\x00b"], ids=["multibyte", "nul"])
def test_a_spent_card_with_an_odd_id_makes_no_branch_in_the_continuation_repository(exact, odd):
    """Where the card the release spent has an id no branch can be named from (as a board that was edited by hand),
    the step refuses before any branch is made: the repository holds the archived card's branch only."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    old = f"delivery-return/{tid}-{head[:12]}"
    _main_moves(exact, *REFUSED_UPDATES[0])
    _setting(root, "true")
    _archive(kb, rework)
    _arm(kb)
    assert _state(kb, head) == "base_moved"
    _raw(db, "UPDATE tasks SET id = ? WHERE id = ?", odd, rework)
    _renamed(db, tid, odd)
    for event in _raw(db, "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'delivery_base_moved'",
                      tid):
        payload = json.loads(event["payload"])
        payload["released_return"] = odd
        _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(payload), event["id"])
    [row] = _raw(db, "SELECT * FROM kanban_deliveries WHERE source_head = ?", head)
    before = _branches(repo)

    with pytest.raises(kd.PublishRefused) as refused:
        kd._return_branch(db, row)

    assert (refused.value.code, repr(odd) in refused.value.detail) == ("branch_not_at_head", True)
    assert (_branches(repo), before) == ({old: head}, {old: head})


def test_only_an_archived_continuation_can_be_spent_by_its_release(exact):
    """After the release the card is no longer H's continuation while it stays archived; put back to work or done, it
    counts as H's continuation again, as for any card."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    _tick(kb)
    assert [moved["released_return"] for moved in _base_moved(kb, tid)] == [rework]

    for status in ("archived", "ready", "running", "done", "archived"):
        _archive(kb, rework, status)
        with kb.connect_closing(db_path=db) as conn:
            continued = kd._continued(conn, tid, head)[1:]
        assert continued == ((None, None) if status == "archived" else (rework, status))


def test_spent_names_a_continuation_only_through_a_release_of_this_head(exact):
    """The release record names the card it spent and H: a delivery_base_moved with no released_return (the arm's, or a
    previous version's), one for another head or another card, a source card without one, a record that is not an
    object and a name of other text spend nothing; the record of this release spends exactly its card, whatever text
    the name holds."""
    from hermes_cli import kanban_delivery_return_release as release

    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)

    def record(payload) -> None:
        _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'delivery_base_moved', ?, 0)",
             tid, json.dumps(payload))

    def spent(item, source=tid, at=head) -> bool:
        with kb.connect_closing(db_path=db) as conn:
            return release.spent(conn, source, at, item)

    assert spent(rework) is False
    for payload in ({"head": head, "cards": [card]}, {"head": "f" * 40, "released_return": rework},
                    {"head": head, "released_return": "t_somebody_else"}, {"released_return": rework}, None, [head]):
        record(payload)
    unspent = (spent(rework), spent(""), spent("t_somebody_else", at="f" * 40), spent(rework, source="t_no_such_card"))
    assert unspent == (False, False, False, False)

    record({"head": head, "released_return": rework})
    record({"head": head, "released_return": "t_é世界"})
    assert (spent(rework), spent(rework, at="f" * 40), spent("t_é世界"), spent("t_é世界\x00")) == (
        True, True, True, False)
    assert (spent(rework + "\x00"), spent("t_other")) == (False, False)


def test_an_update_the_builder_must_make_goes_back_as_it_does_after_a_red_check(red, exact):
    """The same refusal after a red check's continuation ends in the same state, as before this change."""
    tid, head, base, rework = _returned_for_red(exact)

    _sent_back_by_the_update(exact, tid, head, rework)


def test_release_with_conflicting_update_makes_the_update_card_and_closes_the_old_pull_request_after_its_publish(exact):
    """H's continuation archived and main moved on inside the owned paths: the update card is made for the builder.
    Its own pull request published, the arm step closes the old pull request once, as for any update card."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    main = _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    _tick(kb)
    update_card = _update(kb, tid)
    update = _head(repo, update_card)
    assert (update_card["base_commit"], update_card["assignee"], _state(kb, head)) == (main, IMPLEMENTER, "updated")
    assert _parents(repo, update) == [head, main]
    _tick(kb)
    assert _closes(gh) == []

    assert _hand_over(exact, update_card["id"]) is True
    assert _approve_card(kb, update_card["id"]) is True
    _publish(kb, gh, update_card["id"], update, 42)
    _tick(kb)

    assert _closes(gh) == [("PATCH", f"/repos/{REPO}/pulls/41", {"state": "closed"})]
    assert _state(kb, head) == "replaced"
    replaced = [payload for kind, payload in _events(kb, tid) if kind == "delivery_replaced"]
    assert [(payload["replaced_by"], payload["closed"]) for payload in replaced] == [(update_card["id"], True)]
    _tick(kb)
    assert len(_closes(gh)) == 1


@pytest.mark.parametrize("clean", [True, False], ids=["clean_update", "update_card"])
def test_a_continuation_that_published_its_own_pull_request_is_left_to_the_replace_close(exact, monkeypatch, clean):
    """H's continuation, done and published as a pull request of its own, is archived with main advanced. One whole
    dispatcher pass, for an update that would be clean (main changed none of the owned paths) and for one that would
    need the update card: the replace-close owns the row, so nothing is released or recorded as waiting, no update card
    is made, the old pull request's branch is not moved, and the existing close closes the old pull request once."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    _on_github(exact, monkeypatch, tid, head)
    _archive(kb, rework, "done")
    _published_continuation(exact, rework, head)
    if clean:
        _main_moves(exact, "docs/other.md", "other\n", where="local")
    else:
        _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)

    _tick(kb)

    assert (_base_moved(kb, tid), _waited(kb, tid, CODE), _raw(db, UPDATES, tid), _updated(kb, tid)) == ([], [], [], [])
    assert _git(gh["bare"], "rev-parse", f"refs/heads/delivery/{tid}") == head
    assert (gh["writes"], _arms(gh)) == ([("PATCH", f"/repos/{REPO}/pulls/41", {"state": "closed"})], [])
    assert _state(kb, head) == "replaced"
    [replaced] = [payload for kind, payload in _events(kb, tid) if kind == "delivery_replaced"]
    assert (replaced["replaced_by"], replaced["closed"]) == (rework, True)

    _tick(kb)

    assert len(_closes(gh)) == 1


def test_a_row_another_card_replaces_reads_no_main_and_records_nothing(exact):
    """The same row through the arm step alone: main is not read, nothing is released or recorded as waiting, and the
    replace-close sends its one close."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _published_continuation(exact, rework, head)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    assert (_base_moved(kb, tid), _waited(kb, tid, CODE), _main_reads(gh, snapshot)) == ([], [], [])
    assert (_state(kb, head), len(_closes(gh))) == ("replaced", 1)


def test_a_continuation_that_publishes_its_own_pull_request_during_the_pass_is_left_to_the_replace_close(
        exact, caplog):
    """The continuation's own pull request appears while main is read, after the entry read found none: the write
    transaction finds the replacement, writes nothing and reports one refusal; the next pass leaves the row to the
    replace-close, which closes the old pull request once."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: _published_continuation(exact, rework, head)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_changed"])
    assert (_base_moved(kb, tid), _waited(kb, tid, CODE)) == ([], [])

    _arm(kb)

    assert (_state(kb, head), _base_moved(kb, tid), len(_closes(gh))) == ("replaced", [], 1)


def test_evidence_that_changed_before_the_pull_request_was_read_again_leaves_its_closure_to_the_next_pass(
        exact, caplog):
    """The source card gets a note while main is read, and GitHub then shows the pull request closed on the second read:
    the evidence the pass began with is gone, so nothing is written, not even the closure, and one refusal is reported;
    the next pass records closed_outside once."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)

    def note_and_close():
        conn = kb.connect()
        try:
            kb.add_comment(conn, tid, "reviewer", "a note on the source card")
        finally:
            conn.close()
        gh["ended"][41] = False

    gh["hooks"]["MAIN"] = note_and_close
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    [noted] = _raw(kb.kanban_db_path(),
                   "SELECT COUNT(*) AS n FROM task_events WHERE task_id = ? AND kind = 'commented'", tid)
    assert (noted["n"], _events(kb, tid)[len(snapshot[0]):]) == (1, [])
    assert (_state(kb, head), _base_moved(kb, tid), _waited(kb, tid, CODE)) == ("review_cards_created", [], [])
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_changed"])
    _only_reads(gh, snapshot)

    _arm(kb)

    assert _state(kb, head) == "closed_outside"
    assert [payload["merged"] for kind, payload in _events(kb, tid) if kind == "delivery_closed_outside"] == [False]


@pytest.mark.parametrize("merged", [False, True], ids=["closed", "merged"])
def test_a_note_committed_just_before_the_release_writes_leaves_the_closure_to_the_next_pass(
        exact, monkeypatch, caplog, merged):
    """Through the dispatcher: GitHub showed the pull request closed (or merged) on the second read, and a normal
    comment on the source card commits on another board connection just before the release's write transaction
    begins. The transaction finds the evidence changed and writes nothing, not even the closure, and one refusal is
    reported; the next pass records closed_outside once, from its own first read."""
    kb, root, repo, gh = exact
    tid, head = _closed_while_main_is_read(exact, merged)
    ran = _release_write_window(kb, monkeypatch, before=lambda: _note(kb, tid))
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _dispatch_pass(kb, root)

    assert (ran.before, ran.after) == (1, 1)
    assert (_notes(kb, tid), _events(kb, tid)[len(snapshot[0]):]) == (1, [])
    assert (_state(kb, head), _base_moved(kb, tid), _waited(kb, tid, CODE)) == ("review_cards_created", [], [])
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_changed"])
    _only_reads(gh, snapshot)

    _dispatch_pass(kb, root)

    assert (ran.before, ran.after) == (1, 1)
    assert _closure(kb, tid, head) == ("closed_outside", [merged])
    assert _refused(caplog) == ["return_changed"]
    _only_reads(gh, snapshot)


@pytest.mark.parametrize("merged", [False, True], ids=["closed", "merged"])
def test_the_closure_is_stored_by_the_transaction_that_rechecked_the_evidence(exact, monkeypatch, caplog, merged):
    """Through the dispatcher: GitHub showed the pull request closed (or merged) on the second read and the evidence
    held. The one transaction that rechecked it stores the closure and its event, so a board connection finds both the
    moment that transaction ends, before a comment committed right after it can change anything; no refusal is
    reported, the event is the one the first read's closure stores, and the next pass records nothing more."""
    kb, root, repo, gh = exact
    tid, head = _closed_while_main_is_read(exact, merged)
    found = []

    def after():
        found.append(_closure(kb, tid, head))
        _note(kb, tid)

    ran = _release_write_window(kb, monkeypatch, after=after)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _dispatch_pass(kb, root)

    assert (ran.before, ran.after, found) == (1, 1, [("closed_outside", [merged])])
    assert (_notes(kb, tid), _base_moved(kb, tid), _waited(kb, tid, CODE), _refused(caplog)) == (1, [], [], [])
    assert _events(kb, tid)[len(snapshot[0]):] == [("delivery_closed_outside", {
        "delivery_id": _delivery(kb, head), "head": head, "pull_request_number": 41, "merged": merged})]
    assert len(_main_reads(gh, snapshot)) == 1
    _only_reads(gh, snapshot)

    _dispatch_pass(kb, root)

    assert _closure(kb, tid, head) == ("closed_outside", [merged])
    assert (_events(kb, tid)[len(snapshot[0]):], _refused(caplog)) == ([("delivery_closed_outside", {
        "delivery_id": _delivery(kb, head), "head": head, "pull_request_number": 41, "merged": merged})], [])


@pytest.mark.parametrize("merged", [False, True], ids=["closed", "merged"])
def test_a_pull_request_closed_before_the_pass_stores_the_same_closure_event(exact, merged):
    """The first read's closure, which this change leaves as it was, stores the event the release's closure stores: the
    same kind, and the same delivery, head, pull request number and merged."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["ended"][41] = merged
    snapshot = _snapshot(exact, tid)

    _dispatch_pass(kb, root)

    assert _events(kb, tid)[len(snapshot[0]):] == [("delivery_closed_outside", {
        "delivery_id": _delivery(kb, head), "head": head, "pull_request_number": 41, "merged": merged})]
    assert _state(kb, head) == "closed_outside"


@pytest.mark.parametrize("changed, value", [
    ("pull_request_state", "base_moved"), ("pull_request_head", "f" * 40), ("pull_request_number", 99),
    ("id", 10 ** 6)], ids=["another_state", "another_head", "another_number", "no_such_row"])
def test_the_closure_of_the_release_changes_only_the_row_that_still_is_as_it_was_read(exact, changed, value):
    """The release's closure is ``kd._closed_outside``'s conditional update: zero rows match a row read with another
    state, head or pull request number than the stored one, or one that is gone, and then nothing is stored (no
    state, no event); the row as it is stored is closed with its one event, naming whether GitHub shows it merged."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_return_release as release

    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head, base, rework, card = _returned_by_review(exact)
    [row] = _raw(db, "SELECT * FROM kanban_deliveries WHERE source_head = ?", head)
    events = _events(kb, tid)

    with kb.connect_closing(db_path=db) as conn, kb.write_txn(conn):
        assert release._close_outside(conn, {**row, changed: value}, True) is None

    assert (_state(kb, head), _events(kb, tid)) == ("review_cards_created", events)

    with kb.connect_closing(db_path=db) as conn, kb.write_txn(conn):
        assert release._close_outside(conn, row, False) == "closed_outside"

    assert (_state(kb, head), _events(kb, tid)[len(events):]) == (
        "closed_outside", [("delivery_closed_outside", kd._outcome(row, merged=False))])


@pytest.mark.parametrize("failing", ["the_state_update", "the_event"])
def test_a_closure_that_fails_after_the_transaction_began_rolls_back_as_one_unit_and_is_tried_again(
        exact, monkeypatch, caplog, failing):
    """The release's closure fails inside its own write transaction, on the state update or on the event, after the
    transaction began: nothing stays written (the row keeps its state, no event is recorded), the failure is reported,
    and the next pass records the closure once the failure is gone."""
    kb, root, repo, gh = exact
    db = kb.kanban_db_path()
    tid, head = _closed_while_main_is_read(exact, False)
    real = kb._append_event

    def failing_event(conn, task, kind, *args, **kwargs):
        if kind == "delivery_closed_outside":
            raise sqlite3.OperationalError("disk I/O error")
        return real(conn, task, kind, *args, **kwargs)

    if failing == "the_state_update":
        _raw(db, "CREATE TRIGGER no_closure BEFORE UPDATE OF pull_request_state ON kanban_deliveries "
                 "WHEN NEW.pull_request_state = 'closed_outside' BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END")
    else:
        monkeypatch.setattr(kb, "_append_event", failing_event)
    ran = _release_write_window(kb, monkeypatch)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _dispatch_pass(kb, root)

    assert (ran.before, ran.after) == (1, 1)
    _unchanged(exact, tid, head, snapshot)
    assert [(record.levelname, record.exc_info is not None) for record in caplog.records if record.name == LOG] == [
        ("ERROR", True)]
    assert (_closure(kb, tid, head), _base_moved(kb, tid), _waited(kb, tid, CODE)) == (
        ("review_cards_created", []), [], [])

    if failing == "the_state_update":
        _raw(db, "DROP TRIGGER no_closure")
    else:
        monkeypatch.setattr(kb, "_append_event", real)
    _dispatch_pass(kb, root)

    assert _closure(kb, tid, head) == ("closed_outside", [False])
    assert len([1 for kind, payload in _events(kb, tid) if kind == "delivery_closed_outside"]) == 1


def test_a_pull_request_that_left_h_while_main_was_read_records_nothing(exact, caplog):
    """The pull request is open but no longer at H on the second read, as another push moved its head while main was
    read: nothing is written and one refusal is reported."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: gh.update(pull_head="e" * 40)
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_pull_request"])


def test_the_setting_turned_off_while_main_was_read_records_nothing(exact, caplog):
    """kanban.delivery.exact_base stops being exactly true while main is read: the write transaction finds it off,
    writes nothing and reports one refusal."""
    kb, root, repo, gh = exact
    tid, head, base, rework, card = _returned_by_review(exact)
    _main_moves(exact)
    _setting(root, "true")
    _archive(kb, rework)
    gh["hooks"]["MAIN"] = lambda: _setting(root, "false")
    caplog.set_level(logging.WARNING, logger=LOG)
    snapshot = _snapshot(exact, tid)

    _arm(kb)

    _unchanged(exact, tid, head, snapshot)
    assert (len(_main_reads(gh, snapshot)), _refused(caplog)) == (1, ["return_changed"])


NUMBERS = [("number", shown) for shown in (MISSING, None, "41", 41.0, True, False, -41, 0, 42, 10 ** 12)]
OPEN_STATES = [("state", shown) for shown in (  # multibyte (U+00F6), look-alike (Cyrillic U+043E), upper case, NUL
    MISSING, None, 1, "Open", "OPEN", "öpen", "оpen", "open\x00", "op\x00en")]
CLOSED_STATES = [("state", shown) for shown in (  # the same kinds, the look-alike being Cyrillic U+0441
    MISSING, None, 1, "Closed", "CLOSED", "clösed", "сlosed", "closed\x00", "clo\x00sed")]
MERGED = [("merged", shown) for shown in (MISSING, None, 0, 1, "true")]
BASES = [("base", shown) for shown in (MISSING, None, "main", ["main"], {}, {"ref": None}, {"ref": 5})] + [
    ("base", {"ref": text}) for text in (  # the same kinds, the look-alike being Cyrillic U+0430
        "master", "refs/heads/main", " main", "Main", "MAIN", "mäin", "mаin", "日本語",
        "main\x00", "ma\x00in")]
HEADS = [("head", shown) for shown in (MISSING, None, "main", [], {}, {"sha": None}, {"sha": "e" * 40}, {"sha": 5})]
ANSWERS = [(None, shown) for shown in ({}, [], "open", None, 41, True)]
OPEN_FAMILIES = {"number": NUMBERS, "state": OPEN_STATES, "base": BASES, "head": HEADS, "answer": ANSWERS}
REFUSED = {
    "release": OPEN_FAMILIES, "waiting": OPEN_FAMILIES,
    "closed": {"number": NUMBERS, "state": CLOSED_STATES, "merged": MERGED, "answer": ANSWERS},
}
CASES = [(path, family) for path, families in REFUSED.items() for family in families]
CLOSURES = {"closed": False, "merged": True}  # the paths where GitHub shows the pull request closed, and its merged
RESULTS = {  # per path: delivery_base_moved records, waiting records, the merged of each closure, row still waiting
    "release": (1, 0, [], False), "waiting": (0, 1, [], True), "closed": (0, 0, [False], False),
    "merged": (0, 0, [True], False),
}


def _board(kb) -> dict:
    """Every table of the board and every row in it: the same before and after a pass means the pass wrote nothing."""
    db = kb.kanban_db_path()
    tables = [row["name"] for row in _raw(db, "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    return {table: _raw(db, f"SELECT * FROM {table}") for table in tables}


def _scene(scene, path) -> tuple:
    """H sent back by its review, its continuation archived and the setting exactly true, with no waiting record yet:
    main moved on (paths release, closed and merged) or still H's reviewed base (waiting). Returns the source card
    and H."""
    kb, root, repo, gh = scene
    tid, head, base, rework, card = _returned_by_review(scene)
    if path == "waiting":
        gh["main"] = base
    else:
        _main_moves(scene)
    _setting(root, "true")
    _archive(kb, rework)
    return tid, head


def _shows(gh, path, variant, number=41):
    """The hook that runs while main is read: from then on GitHub shows pull request ``number`` as ``variant`` says (the
    exact pull request for None) and, on the closure paths, closed (or merged)."""
    def show():
        gh["shown"] = variant
        if path in CLOSURES:
            gh["ended"][number] = CLOSURES[path]
    return show


def _refused_pass(scene, caplog, path, tid, variant, number=41) -> None:
    """One whole dispatcher pass in which GitHub shows pull request ``number`` as the exact one until main is read and
    then as ``variant`` says (closed, or merged, too on the closure paths) changes nothing: the board is as it was,
    one return_pull_request refusal is reported, main is read once, the pull request's read right after it is the
    pass's last request, and GitHub is only read."""
    kb, root, repo, gh = scene
    before, snapshot = _board(kb), _snapshot(scene, tid)
    gh["hooks"]["MAIN"] = _shows(gh, path, variant, number)
    caplog.clear()

    _dispatch_pass(kb, root)

    gh.update(shown=None)
    gh["ended"].clear()
    assert _board(kb) == before, ascii(variant)
    assert (_refused(caplog), len(_main_reads(gh, snapshot))) == (["return_pull_request"], 1), ascii(variant)
    assert gh["calls"][-2:] == [("GET", MAIN), ("GET", f"/repos/{REPO}/pulls/{number}")], ascii(variant)
    _only_reads(gh, snapshot)


def _outcome(kb, tid, head) -> tuple:
    """What the board holds of the return: its delivery_base_moved and waiting records, the merged of each closure, and
    whether the row still waits on its review."""
    return (len(_base_moved(kb, tid)), len(_waited(kb, tid, CODE)), _closure(kb, tid, head)[1],
            _state(kb, head) == "review_cards_created")


@pytest.mark.parametrize("path, family", CASES, ids=[f"{path}-{family}" for path, family in CASES])
def test_an_answer_that_is_not_the_exact_pull_request_is_refused_and_read_again(exact, caplog, path, family):
    """Whole dispatcher passes on the release path (main moved on), the waiting path (main did not) and the closure
    path: GitHub shows the exact pull request when it is first read and, once main was read, an answer of the family
    (a number, state, merged, base or head that is not the recorded one, an empty answer, an answer that is not an
    object). Each pass leaves the board exactly as it was, reports one return_pull_request refusal and only reads
    GitHub; once GitHub shows the exact pull request again, the next pass does what that pull request gets."""
    kb, root, repo, gh = exact
    tid, head = _scene(exact, path)
    caplog.set_level(logging.WARNING, logger=LOG)

    for variant in REFUSED[path][family]:
        _refused_pass(exact, caplog, path, tid, variant)

    gh["hooks"]["MAIN"] = _shows(gh, path, None)
    _dispatch_pass(kb, root)

    assert _outcome(kb, tid, head) == RESULTS[path]


@pytest.mark.parametrize("path", RESULTS)
def test_the_exact_pull_request_still_releases_waits_or_closes_through_the_dispatcher(exact, path):
    """Controls: GitHub shows the exact pull request once main was read (number 41, open at H against main; closed or
    merged on the closure paths). One whole pass records the release, the one waiting record or the closure, reads
    main once and only reads GitHub, and a second pass records nothing more."""
    kb, root, repo, gh = exact
    tid, head = _scene(exact, path)
    gh["hooks"]["MAIN"] = _shows(gh, path, None)
    snapshot = _snapshot(exact, tid)

    _dispatch_pass(kb, root)

    assert _outcome(kb, tid, head) == RESULTS[path]
    assert len(_main_reads(gh, snapshot)) == 1
    _only_reads(gh, snapshot)

    _dispatch_pass(kb, root)

    assert _outcome(kb, tid, head) == RESULTS[path]


@pytest.mark.parametrize("path", ["release", "closed"])
def test_a_bool_is_not_the_number_of_pull_request_1(exact, caplog, path):
    """``true`` equals 1, so for a pull request recorded as number 1 only the type of the number shown holds it back:
    ``true`` is refused on both outcomes, and the int 1 still releases or closes."""
    kb, root, repo, gh = exact
    tid, head = _scene(exact, path)
    db = kb.kanban_db_path()  # the row's repository is read from the receipt that names its number: renumber both
    _raw(db, "UPDATE kanban_deliveries SET pull_request_number = 1 WHERE source_head = ?", head)
    _raw(db, "UPDATE task_events SET payload = json_set(payload, '$.pull_request_number', 1) "
             "WHERE kind = 'delivery_published' AND json_extract(payload, '$.pull_request_number') = 41")
    gh["pulls"][1], gh["reviews"][1] = gh["head"], gh["reviews"][41]
    caplog.set_level(logging.WARNING, logger=LOG)

    _refused_pass(exact, caplog, path, tid, ("number", True), number=1)

    gh["hooks"]["MAIN"] = _shows(gh, path, None, 1)
    _dispatch_pass(kb, root)

    assert _outcome(kb, tid, head) == RESULTS[path]
