"""Step 21 M4.8 baseline: the PR 582-shaped replay on the current code, before any admission change.

Two deliveries on two different boards, one repository, approved on one base with disjoint paths. Delivery A
merges after delivery B's first security review has started, so B's checks and review of its first candidate head
are spent on a base that is gone: the existing clean update prepares a replacement head on the new base, and that
head needs a CI run and a security review of its own. The baseline is one repeat of each, counted from a stateful
stand-in of the code host's own log (CI runs it started, reviews it was told began, merge requests it received),
never from the dispatcher's reads. Real boards, real git and a bare remote that logs every push through a
post-receive hook; the host's reads and writes go through the real transport, whose exchange is replaced."""

from __future__ import annotations

import re
import stat
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.hermes_cli.test_kanban_delivery import (  # noqa: F401  (board is a fixture)
    IMPLEMENTER, REVIEWER, _approve, _become, _git, _spawned_worker_env, board,
)
from tests.hermes_cli.test_kanban_delivery_auto_merge import BOT, armed  # noqa: F401  (armed is a fixture)
from tests.hermes_cli.test_kanban_delivery_exact_base_arm import _setting, exact  # noqa: F401  (exact is a fixture)
from tests.hermes_cli.test_kanban_delivery_github import REPO, _remote_head
from tests.hermes_cli.test_kanban_delivery_publish_step import _approved, _events
from tests.hermes_cli.test_kanban_delivery_review_cards import (  # noqa: F401  (world is a fixture)
    CHECK, _cards, _raw, _state, world,
)
from tests.hermes_cli.test_kanban_delivery_review_return import _registered

WAIT = 120  # seconds a barrier may take before the test fails; no test waits on a clock for synchronisation
ZEROS = "0" * 40
PULLS = f"/repos/{REPO}/pulls"
NUMBERED = re.compile(rf"{re.escape(PULLS)}/(\d+)(/reviews|/merge)?")
BRANCH = re.compile(rf"/repos/{re.escape(REPO)}/git/ref/heads/(.+)")
CHECKS = re.compile(rf"/repos/{re.escape(REPO)}/commits/([0-9a-f]{{40}})/check-runs")


class Host:
    """The code host for one repository. It keeps the pull requests, starts a CI run when a pull request is opened
    or its branch receives a push (the push seen by the bare remote's own post-receive hook), lists check runs and
    reviews, and merges a pull request at exactly the head named in the request. Every start and request is one
    entry of ``log``, in order, each with a sequence number; ``when`` gives an event that is set when an entry of
    that kind for that head is logged, the barrier the tests wait on. The reviewer is independent of the kernel:
    the dispatcher's launch of a reviewer (the spawn stub) calls ``begin_review`` with the run it claimed, and the
    tests call ``submit_review`` for it, as a reviewer on another machine would."""

    def __init__(self, bare: Path, work: Path):
        work.mkdir(parents=True, exist_ok=True)
        self.bare, self.work = bare, work
        self.log, self.pulls, self.runs, self.reviews, self.unhandled, self.polls = [], {}, [], {}, [], []
        self._lock, self._flags, self._pushes, self._seen = threading.RLock(), {}, work / "pushes.log", 0
        hook = bare / "hooks" / "post-receive"
        hook.write_text(f'#!/bin/sh\ncat >> "{self._pushes}"\n', encoding="utf-8")
        hook.chmod(0o755)

    def when(self, kind: str, head: str) -> threading.Event:
        with self._lock:
            return self._flags.setdefault((kind, head), threading.Event())

    def record(self, kind: str, **fields) -> dict:
        with self._lock:
            entry = {"seq": len(self.log) + 1, "kind": kind, **fields}
            self.log.append(entry)
            self.when(kind, fields.get("head")).set()
            return entry

    def of(self, kind: str, number: int | None = None) -> list:
        with self._lock:
            self.sync()
            return [e for e in self.log if e["kind"] == kind and number in (None, e.get("number"))]

    def sync(self) -> None:
        """Take the pushes the remote's hook has logged since the last look: each one to the branch of an open pull
        request starts one CI run at the pushed head."""
        lines = self._pushes.read_text(encoding="utf-8").splitlines() if self._pushes.exists() else []
        fresh, self._seen = lines[self._seen:], len(lines)
        for line in fresh:
            _, new, ref = line.split()
            for number, pull in self.pulls.items():
                if pull["state"] == "open" and ref == f"refs/heads/{pull['ref']}" and new != ZEROS:
                    self._start_ci(number, new)

    def _start_ci(self, number: int, head: str) -> None:
        run = {"id": 9000 + len(self.runs), "number": number, "head": head, "status": "in_progress",
               "conclusion": None, "attempt": 1}
        self.runs.append(run)
        self.record("ci_start", number=number, head=head, run_id=run["id"], attempt=1)

    def pass_ci(self, head: str) -> None:
        with self._lock:
            self.sync()
            [run] = [run for run in self.runs if run["head"] == head and run["status"] == "in_progress"]
            run.update(status="completed", conclusion="success")
            self.record("ci_pass", number=run["number"], head=head, run_id=run["id"])

    def begin_review(self, number: int, head: str, base: str, card: str, run_id: int) -> None:
        self.record("review_start", number=number, head=head, base=base, card=card, run_id=run_id)

    def submit_review(self, number: int, head: str, card: str) -> None:
        with self._lock:
            listed = self.reviews.setdefault(number, [])
            listed.append({"id": 700 + len(listed), "state": "APPROVED", "commit_id": head,
                           "user": {"login": BOT, "type": "Bot"}, "body": f"Review card {card} \r\nlooks right"})
            self.record("review_approve", number=number, head=head, card=card)

    def exchange(self, method, target, authorization, payload=None):
        with self._lock:
            self.sync()
            path, query = urlsplit(target).path, parse_qs(urlsplit(target).query)
            numbered, branch, checked = NUMBERED.fullmatch(path), BRANCH.fullmatch(path), CHECKS.fullmatch(path)
            if (method, path) == ("GET", PULLS):
                wanted = query.get("head", [""])[0].partition(":")[2]
                return 200, [self._pull(n) for n, p in self.pulls.items()
                             if p["state"] == "open" and wanted in ("", p["ref"])]
            if (method, path) == ("POST", PULLS):
                return self._open(payload)
            if numbered and numbered.group(1).isdigit() and int(numbered.group(1)) in self.pulls:
                number, tail = int(numbered.group(1)), numbered.group(2)
                if (method, tail) == ("GET", None):
                    return 200, self._pull(number)
                if (method, tail) == ("GET", "/reviews"):
                    self.polls.append(path)
                    return 200, self.reviews.get(number, []), False
                if (method, tail) == ("PUT", "/merge"):
                    return self._merge(number, payload["sha"])
            if method == "GET" and branch:
                sha = _remote_head(self.bare, branch.group(1))
                if not sha:
                    return 404, None
                return 200, {"ref": f"refs/heads/{branch.group(1)}", "object": {"type": "commit", "sha": sha}}
            if method == "GET" and checked:
                self.polls.append(path)
                runs = [{"id": run["id"], "name": CHECK, "head_sha": run["head"], "status": run["status"],
                         "conclusion": run["conclusion"], "run_id": run["id"], "run_attempt": run["attempt"],
                         "check_suite": {"id": 5000 + run["id"]}}
                        for run in self.runs if run["head"] == checked.group(1)]
                return 200, {"total_count": len(runs), "check_runs": runs}
            self.unhandled.append((method, path))
            return 404, None

    def _pull(self, number: int) -> dict:
        pull = self.pulls[number]
        shown = {"number": number, "node_id": f"PR_node{number}", "state": pull["state"], "merged": pull["merged"],
                 "head": {"sha": _remote_head(self.bare, pull["ref"]), "ref": pull["ref"]}, "base": {"ref": "main"}}
        return shown | ({"merge_commit_sha": pull["merge_commit"]} if pull["merged"] else {})

    def _open(self, body: dict):
        head = _remote_head(self.bare, body["head"])
        if not head or any(p["state"] == "open" and p["ref"] == body["head"] for p in self.pulls.values()):
            return 422, None
        number = 41 + len(self.pulls)
        self.pulls[number] = {"ref": body["head"], "state": "open", "merged": False, "merge_commit": None}
        self._start_ci(number, head)
        return 201, self._pull(number)

    def _merge(self, number: int, sha: str):
        pull = self.pulls[number]
        self.record("merge_request", number=number, head=sha)
        if pull["state"] != "open":
            return 405, None
        if sha != _remote_head(self.bare, pull["ref"]):
            return 409, None
        clone = self.work / "merger"
        if not clone.exists():
            _git(self.work, "clone", "-q", "-b", "main", str(self.bare), str(clone))
        _git(clone, "fetch", "-q", "origin")
        _git(clone, "checkout", "-q", "-B", "main", "origin/main")
        _git(clone, "merge", "-q", "--no-ff", "--no-edit", sha)
        _git(clone, "push", "-q", "origin", "main")
        merged = _git(clone, "rev-parse", "HEAD")
        pull.update(state="closed", merged=True, merge_commit=merged)
        self.record("merged", number=number, head=sha, merge_commit=merged)
        return 200, {"sha": merged, "merged": True, "message": "Pull Request successfully merged"}


@pytest.fixture
def host(exact, monkeypatch, tmp_path):
    """The exact-base world with its GitHub stand-in replaced by the stateful Host over the same bare remote."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = exact
    stand_in = Host(gh["bare"], tmp_path / "host")
    monkeypatch.setattr(transport, "_exchange", stand_in.exchange)
    (root / "profiles" / REVIEWER).mkdir(parents=True)  # the reviewer's profile, so its cards are spawnable
    return stand_in


def _approved_under(kb, repo: Path, name: str, folder: str, board: str) -> tuple:
    """_approved of the shared fixtures, for a change under ``folder`` (a file named for ``name``) that the card
    owns, instead of src/impl: the approved head of a card on ``board`` whose paths no other card owns."""
    conn = kb.connect(board=board)
    try:
        tid = kb.create_task(conn, title=f"build {name}", assignee=IMPLEMENTER, requires_review=True,
                             owned_paths=[folder], workspace_kind="worktree", workspace_path=str(repo),
                             branch_name=f"feature/{name}")
        run = kb.claim_task(conn, tid, claimer=f"{IMPLEMENTER}:1")
        workspace, branch = kb._resolve_worktree_workspace(run)
        kb.set_workspace_path(conn, tid, workspace)
        kb.set_branch_name(conn, tid, branch)
        kb.record_worktree_base(conn, tid, workspace)
        (workspace / folder).mkdir(parents=True, exist_ok=True)
        (workspace / folder / f"{name}.md").write_text("ok\n", encoding="utf-8")
        _git(workspace, "add", f"{folder}/{name}.md")
        _git(workspace, "commit", "-m", f"feat: {name}")
        head = _git(workspace, "rev-parse", "HEAD")
        assert kb.complete_task(conn, tid, summary="implemented the slice", expected_run_id=run.current_run_id)
        assert (kb.get_task(conn, tid).status, kb.get_task(conn, tid).assignee) == ("review", REVIEWER)
        assert _approve(kb, conn, tid) is True
    finally:
        conn.close()
    return tid, head


def _reviewer_launch(host: Host):
    """The spawn stub of the dispatcher: the launch of a fake reviewer. Each review card (R12) the dispatcher
    claims and launches is one review start on the host, with the run the claim made and the head and base commit
    the card names. It starts no process (no pid is reported); anything else launched is logged as unhandled."""
    def launch(task, workspace, board=None):
        shown = re.search(r"^Head: ([0-9a-f]{40})\nBase commit: ([0-9a-f]{40})\n", task.body or "", re.MULTILINE)
        pull = re.search(r"^Pull request: (\d+)$", task.body or "", re.MULTILINE)
        if not (task.idempotency_key or "").endswith(":R12") or not shown or not pull:
            host.unhandled.append(("launch", task.id))
            return None
        host.begin_review(int(pull.group(1)), shown.group(1), shown.group(2), task.id, task.current_run_id)
        return None
    return launch


def _tick(kb, host: Host, db: Path, name: str) -> None:
    """One dispatcher pass on the board ``name`` whose file is ``db``: the delivery steps work, and a review card
    that is ready is claimed and launched through the spawn stub."""
    conn = kb.connect(db_path=db)
    try:
        kb.dispatch_once(conn, board=name, spawn_fn=_reviewer_launch(host))
    finally:
        conn.close()


def _review_cards(kb, db: Path, head: str) -> list:
    return [card for card in _cards(kb, db) if f":{head}:" in card["idempotency_key"]]


def _runs(db: Path, card: str) -> list:
    return _raw(db, "SELECT id, status, outcome, ended_at FROM task_runs WHERE task_id = ? ORDER BY id", card)


def _launch_reviews(kb, host: Host, db: Path, name: str, number: int, head: str) -> list:
    """The dispatcher pass after a review card of ``head`` exists launches the fake reviewer. Each launch is one
    review start on the host that names the card, the head, the card's base commit and the one run that claimed
    it. Returns those start entries."""
    cards = _review_cards(kb, db, head)
    assert cards, f"no review card for {head}"
    assert not [e for e in host.of("review_start", number) if e["head"] == head], "started before the launch"
    _tick(kb, host, db, name)
    started = [e for e in host.of("review_start", number) if e["head"] == head]
    assert sorted(e["card"] for e in started) == sorted(card["id"] for card in cards), "a card was not launched"
    for entry in started:
        assert [run["id"] for run in _runs(db, entry["card"])] == [entry["run_id"]]  # one run, the claimed one
    return started


def _finish_reviews(kb, host: Host, db: Path, number: int, head: str, started: list) -> None:
    """The reviewer posts its approval on the host, then finishes each card's own run."""
    for entry in started:
        host.submit_review(number, head, entry["card"])
        conn = kb.connect(db_path=db)
        try:
            assert kb.complete_task(conn, entry["card"], summary="approved", expected_run_id=entry["run_id"])
        finally:
            conn.close()


def _changed(git_dir: Path, base: str, head: str) -> set:
    return set(_git(git_dir, "diff", "--name-only", base, head).split())


def _worker_environment(kb, root, repo, monkeypatch, tmp_path) -> dict:
    """Carry on as a worker of the board proj-a, as the dispatcher launches it: its own board and file pinned, its
    card set, a profile home under the root whose configuration has the setting on."""
    kb.create_board("proj-a")
    profile_home = root / "profiles" / IMPLEMENTER
    profile_home.mkdir(parents=True)
    _setting(profile_home, "true")
    conn = kb.connect(board="proj-a")
    try:
        work = kb.create_task(conn, title="other work", assignee=IMPLEMENTER)
        claimed = kb.claim_task(conn, work, claimer=f"{IMPLEMENTER}:1")
        env = _spawned_worker_env(kb, claimed, tmp_path / "work", "proj-a", monkeypatch)
    finally:
        conn.close()
    own_db = root / "kanban" / "boards" / "proj-a" / "kanban.db"
    assert (env["HERMES_KANBAN_DB"], env["HERMES_KANBAN_BOARD"], env["HERMES_KANBAN_TASK"], env["HERMES_HOME"]) == (
        str(own_db), "proj-a", work, str(profile_home))
    _become(env, monkeypatch)
    return {"own_db": own_db, "work": work, "profile_home": profile_home}


def _observed(kb, host: Host, facts: dict, update: str) -> dict:
    """What the host and the repository show of B's replacement head and of the merge now."""
    number = facts["b_number"]
    return {"ci_starts": [e["head"] for e in host.of("ci_start", number) if e["head"] == update],
            "ci_passes": [e["head"] for e in host.of("ci_pass", number) if e["head"] == update],
            "review_starts": [e["run_id"] for e in host.of("review_start", number) if e["head"] == update],
            "review_cards": len(_review_cards(kb, facts["dbs"]["beta"], update)),
            "merge_requests": [e["head"] for e in host.of("merge_request", number)],
            "main": _remote_head(facts["bare"], "main")}


def _replay(exact, host: Host, monkeypatch, tmp_path, worker=None) -> dict:
    """PR 582's shape on the current code. A and B, on boards alpha and beta, are approved on one main with
    disjoint paths and published, each pull request starting its CI. B's CI passes and its security review of its
    first head starts; only then, on that event, A's dispatcher pass merges A, so main moves on without touching
    B's paths. B's review of its first head finishes; B's next pass finds main moved, sends no merge, and the
    existing clean update moves B's pull request to a replacement head on the new main. That head gets its own CI
    and security review, and only then is merged. Returns the facts the tests read."""
    kb, root, repo, gh = exact
    bare = gh["bare"]
    facts = {"host": host, "bare": bare, "repo": repo, "root": root}
    _setting(root, "true")
    names = ("alpha", "beta")
    dbs = {}
    for name in names:
        kb.create_board(name)
        dbs[name] = root / "kanban" / "boards" / name / "kanban.db"
    base = _git(repo, "rev-parse", "main")
    cards = {}
    for name in names:  # A under docs/alpha, B under src/impl: neither owns what the other changes
        tid, head = (_approved_under(kb, repo, name, "docs/alpha", name) if name == "alpha"
                     else _approved(kb, repo, name, board=name))
        _raw(dbs[name], "UPDATE tasks SET risk_tier = 2 WHERE id = ?", tid)  # the tier of one security review
        cards[name] = (tid, head)
    (a_tid, a_head), (b_tid, b_head) = cards["alpha"], cards["beta"]
    facts.update(base=base, dbs=dbs, a=(a_tid, a_head), b=(b_tid, b_head), kb=kb)
    if worker:
        facts["worker"] = _worker_environment(kb, root, repo, monkeypatch, tmp_path)
    for name, (tid, _) in cards.items():  # the update step reads the repository from the source's project
        _registered(dbs[name], tid, repo, home=facts["worker"]["profile_home"] if worker else None)

    for name in names:  # both boards publish on the same base; each pull request starts its own CI
        _tick(kb, host, dbs[name], name)
    a_number, b_number = (next(n for n, p in host.pulls.items() if p["ref"] == f"delivery/{tid}")
                          for tid, _ in (cards["alpha"], cards["beta"]))
    facts.update(a_number=a_number, b_number=b_number)
    host.pass_ci(a_head)
    host.pass_ci(b_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card
    _finish_reviews(kb, host, dbs["alpha"], a_number, a_head,
                    _launch_reviews(kb, host, dbs["alpha"], "alpha", a_number, a_head))

    failures, merged_by_a = [], {}

    def deliver_a():
        """A's dispatcher, held until B's first security review has started, then arming and recording A."""
        try:
            assert host.when("review_start", b_head).wait(WAIT), "B's first review never started"
            facts["main_when_a_woke"] = _remote_head(bare, "main")
            [launched] = [e for e in host.of("review_start", b_number) if e["head"] == b_head]
            facts["b_first_run_when_a_woke"] = _runs(dbs["beta"], launched["card"])
            _tick(kb, host, dbs["alpha"], "alpha")  # the arm: main is still A's reviewed base
            _tick(kb, host, dbs["alpha"], "alpha")  # the merge pass records it
            merged_by_a["done"] = True
        except BaseException as failure:  # re-raised by the test thread below
            failures.append(failure)

    deliverer = threading.Thread(target=deliver_a, daemon=True)
    deliverer.start()
    _tick(kb, host, dbs["beta"], "beta")  # CI is green: B's review card
    b_started = _launch_reviews(kb, host, dbs["beta"], "beta", b_number, b_head)  # the launch A waits on
    deliverer.join(WAIT)
    assert not deliverer.is_alive()
    if failures:
        raise failures[0]
    assert merged_by_a == {"done": True}
    facts["main_after_a"] = _remote_head(bare, "main")

    _finish_reviews(kb, host, dbs["beta"], b_number, b_head, b_started)  # B's first review ends, approved
    _tick(kb, host, dbs["beta"], "beta")  # B's arm: main moved, no merge; the clean update
    [updated] = [payload for kind, payload in _events(kb, b_tid, dbs["beta"]) if kind == "delivery_updated"]
    b_update = updated["update_head"]
    facts.update(b_update=b_update, updated=updated)
    for _ in range(2):  # the replacement's CI is still in progress: B's passes wait
        _tick(kb, host, dbs["beta"], "beta")
    facts["ci_pending"] = _observed(kb, host, facts, b_update)
    host.pass_ci(b_update)
    _tick(kb, host, dbs["beta"], "beta")  # CI on the replacement head is green: its review card
    b_started_again = _launch_reviews(kb, host, dbs["beta"], "beta", b_number, b_update)
    for _ in range(2):  # the replacement review is under way, its approval withheld: the arm and merge passes wait
        _tick(kb, host, dbs["beta"], "beta")
    facts["review_pending"] = _observed(kb, host, facts, b_update)
    _finish_reviews(kb, host, dbs["beta"], b_number, b_update, b_started_again)  # the new approval is released
    _tick(kb, host, dbs["beta"], "beta")  # the arm, on the head and base the new review saw
    _tick(kb, host, dbs["beta"], "beta")  # the merge pass records it
    return facts


@pytest.fixture
def replay(exact, host, monkeypatch, tmp_path):
    return _replay(exact, host, monkeypatch, tmp_path)


def test_the_two_deliveries_are_approved_on_one_base_with_disjoint_paths(replay):
    facts = replay
    kb, bare = facts["kb"], facts["bare"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    paths = {"a": _changed(bare, facts["base"], a_head), "b": _changed(bare, facts["base"], b_head)}
    assert paths == {"a": {"docs/alpha/alpha.md"}, "b": {"src/impl/beta.py"}}
    assert not paths["a"] & paths["b"]
    bound = {name: [payload["base_commit"] for kind, payload in _events(kb, tid, facts["dbs"][name])
                    if kind == "delivery_bound" and payload["head"] == head]
             for name, (tid, head) in (("alpha", facts["a"]), ("beta", facts["b"]))}
    assert bound == {"alpha": [facts["base"]], "beta": [facts["base"]]}
    assert facts["dbs"]["alpha"] != facts["dbs"]["beta"]
    assert _raw(facts["dbs"]["alpha"], "SELECT id FROM tasks WHERE id = ?", b_tid) == []
    assert _raw(facts["dbs"]["beta"], "SELECT id FROM tasks WHERE id = ?", a_tid) == []


def test_a_merges_after_bs_first_review_starts_and_main_moves_without_bs_paths(replay):
    facts, host = replay, replay["host"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    [first_review] = [e for e in host.of("review_start", facts["b_number"]) if e["head"] == b_head]
    [a_merge] = host.of("merged", facts["a_number"])
    [a_request] = host.of("merge_request", facts["a_number"])
    assert first_review["seq"] < a_request["seq"] < a_merge["seq"]  # A's merge came after B's review started
    assert facts["main_when_a_woke"] == facts["base"]  # until then main was the base both were approved on
    assert facts["main_after_a"] == a_merge["merge_commit"] != facts["base"]
    assert _changed(facts["bare"], facts["base"], facts["main_after_a"]) == {"docs/alpha/alpha.md"}
    assert not _changed(facts["bare"], facts["base"], facts["main_after_a"]) & _changed(
        facts["bare"], facts["base"], b_head)
    assert first_review["base"] == facts["base"]  # B's first review judged B on the base that A then replaced
    # A was released by the dispatcher's launch of B's reviewer: its one run was claimed and still running then.
    [woke_on] = facts["b_first_run_when_a_woke"]
    assert (woke_on["id"], woke_on["status"], woke_on["ended_at"]) == (first_review["run_id"], "running", None)


def test_b_repeats_exactly_one_ci_run_and_one_security_review_on_the_replacement_head(replay):
    facts, host, kb = replay, replay["host"], replay["kb"]
    (b_tid, b_head), b_update, number = facts["b"], facts["b_update"], facts["b_number"]
    assert b_update != b_head
    ci = [(e["head"], e["attempt"]) for e in host.of("ci_start", number)]
    reviews = [(e["head"], e["base"]) for e in host.of("review_start", number)]
    assert ci == [(b_head, 1), (b_update, 1)]  # two CI starts in all: one per head, so one repeat, on head 2
    assert reviews == [(b_head, facts["base"]), (b_update, facts["main_after_a"])]  # likewise for the review
    assert [len(host.of("ci_start", number)), len(host.of("review_start", number))] == [2, 2]
    assert len({e["run_id"] for e in host.of("ci_start", number)}) == 2
    # The replacement head is the existing clean update: the old head and the new main are its two parents.
    assert _git(facts["bare"], "rev-list", "--parents", "-n", "1", b_update).split()[1:] == [
        b_head, facts["main_after_a"]]
    # The board's own cards agree, one security card per head, apart from the host's log.
    assert [len(_review_cards(kb, facts["dbs"]["beta"], head)) for head in (b_head, b_update)] == [1, 1]
    # A, merged first and never rebased, has no repeat.
    a_number = facts["a_number"]
    assert [len(host.of("ci_start", a_number)), len(host.of("review_start", a_number))] == [1, 1]


def test_b_merges_only_after_its_replacement_head_passes_ci_and_review_on_the_new_base(replay):
    facts, host, kb = replay, replay["host"], replay["kb"]
    (b_tid, b_head), b_update, number = facts["b"], facts["b_update"], facts["b_number"]
    story = [(e["kind"], e["head"]) for e in host.log if e.get("number") == number]
    assert story == [
        ("ci_start", b_head), ("ci_pass", b_head), ("review_start", b_head),
        ("review_approve", b_head),  # the first review ends after A's merge, and nothing follows from it
        ("ci_start", b_update), ("ci_pass", b_update), ("review_start", b_update), ("review_approve", b_update),
        ("merge_request", b_update), ("merged", b_update)]
    assert [e["head"] for e in host.of("merge_request", number)] == [b_update]  # none ever names the first head
    [update_review] = [e for e in host.of("review_start", number) if e["head"] == b_update]
    [a_merge] = host.of("merged", facts["a_number"])
    assert update_review["base"] == a_merge["merge_commit"]
    assert a_merge["seq"] < host.of("ci_start", number)[1]["seq"]  # the replacement head's CI began on the new base
    [merged] = host.of("merged", number)
    assert _git(facts["bare"], "rev-list", "--parents", "-n", "1", merged["merge_commit"]).split()[1:] == [
        a_merge["merge_commit"], b_update]
    assert (_state(kb, b_update, facts["dbs"]["beta"]), _state(kb, b_head, facts["dbs"]["beta"])) == (
        "merged", "updated")


def test_starts_are_counted_by_the_host_not_by_the_status_reads_that_watch_them(replay):
    facts, host = replay, replay["host"]
    number, heads = facts["b_number"], (facts["b"][1], facts["b_update"])
    counted = [len(host.of("ci_start", number)), len(host.of("review_start", number))]
    watched = len(host.polls)
    assert counted == [2, 2] and watched > sum(counted)  # the dispatcher read statuses more often than work started
    for _ in range(5):  # more reads of the same checks and reviews start nothing and change no count
        for head in heads:
            assert host.exchange("GET", f"/repos/{REPO}/commits/{head}/check-runs", "", None)[0] == 200
        assert host.exchange("GET", f"{PULLS}/{number}/reviews", "", None)[0] == 200
    assert len(host.polls) == watched + 15
    assert [len(host.of("ci_start", number)), len(host.of("review_start", number))] == counted


def test_each_delivery_merges_exactly_once(replay):
    facts, host, kb = replay, replay["host"], replay["kb"]
    for key, name in (("a_number", "alpha"), ("b_number", "beta")):
        assert [len(host.of("merge_request", facts[key])), len(host.of("merged", facts[key]))] == [1, 1]
        assert host.pulls[facts[key]]["state"] == "closed"
    assert len(host.of("merge_request")) == 2 and len(host.of("merged")) == 2
    assert _state(kb, facts["a"][1], facts["dbs"]["alpha"]) == "merged"
    assert not host.unhandled  # the dispatcher used only the routes the stand-in implements


def test_the_replay_holds_under_the_workers_environment_and_still_reaches_the_other_board(
        exact, host, monkeypatch, tmp_path):
    """The same replay with this process carrying exactly the environment the dispatcher gives a worker of the
    board proj-a: its own board file and name pinned, its card set, a profile home under the root. The dispatcher
    passes still reach boards alpha and beta and the root's register, count the same starts, and write nothing to
    the worker's own board or profile home."""
    import sqlite3

    from hermes_cli import kanban_db as kb

    facts = _replay(exact, host, monkeypatch, tmp_path, worker=True)
    worker, number = facts["worker"], facts["b_number"]
    assert [len(host.of("ci_start", number)), len(host.of("review_start", number))] == [2, 2]
    assert [e["head"] for e in host.of("merge_request", number)] == [facts["b_update"]]
    assert [len(host.of("merged", facts["a_number"])), len(host.of("merged", number))] == [1, 1]
    assert kb.kanban_home() == facts["root"] and kb.get_register_entry("alpha") is not None
    own = sqlite3.connect(str(worker["own_db"]))
    try:
        assert own.execute("SELECT id FROM tasks").fetchall() == [(worker["work"],)]
        assert own.execute("SELECT COUNT(*) FROM task_events WHERE kind LIKE 'delivery%'").fetchone() == (0,)
    finally:
        own.close()
    assert not (worker["profile_home"] / "kanban.db").exists() and not (worker["profile_home"] / "kanban").exists()


def test_each_review_start_is_a_dispatcher_launch_that_claimed_its_own_run(replay):
    facts, host, kb = replay, replay["host"], replay["kb"]
    db, number = facts["dbs"]["beta"], facts["b_number"]
    heads = (facts["b"][1], facts["b_update"])
    starts = host.of("review_start", number)
    assert [e["head"] for e in starts] == list(heads)  # two in all for B: the first head and the replacement
    assert len({e["run_id"] for e in starts}) == 2 and len({e["card"] for e in starts}) == 2
    for entry, head in zip(starts, heads):
        [card] = _review_cards(kb, db, head)
        assert card["idempotency_key"] == f"review:{facts['b'][0]}:{head}:R12" and entry["card"] == card["id"]
        assert re.search(rf"^Base commit: {entry['base']}$", card["body"], re.MULTILINE)
        [run] = _runs(db, card["id"])  # a task-run record, the one the launch claimed, ended by the reviewer
        assert run["id"] == entry["run_id"] and (run["status"], run["outcome"]) == ("done", "completed")
    a_db = facts["dbs"]["alpha"]
    [a_start] = host.of("review_start", facts["a_number"])
    assert [run["id"] for run in _runs(a_db, a_start["card"])] == [a_start["run_id"]]
    assert not host.unhandled


def test_only_a_review_card_with_its_head_base_and_pull_request_is_a_review_start(host):
    from types import SimpleNamespace

    launch = _reviewer_launch(host)
    body = f"Head: {'a' * 40}\nBase commit: {'b' * 40}\nPull request: 7\n"
    for task in (SimpleNamespace(id="t_1", idempotency_key=None, body=body, current_run_id=3),
                 SimpleNamespace(id="t_2", idempotency_key="review:x:y:R12", body="", current_run_id=3),
                 SimpleNamespace(id="t_3", idempotency_key="review:x:y:R12", body=None, current_run_id=3),
                 SimpleNamespace(id="t_4", idempotency_key="review:x:y:R12", body="Head: nope\n", current_run_id=3),
                 SimpleNamespace(id="t_5", idempotency_key="work", body=body, current_run_id=3)):
        assert launch(task, "/nowhere", board="x") is None
    assert host.of("review_start") == [] and [t for _, t in host.unhandled] == ["t_1", "t_2", "t_3", "t_4", "t_5"]
    review = SimpleNamespace(id="t_6", idempotency_key="review:x:y:R12", body=body, current_run_id=3)
    assert launch(review, "/nowhere") is None
    [entry] = host.of("review_start")
    assert (entry["number"], entry["head"], entry["base"], entry["card"], entry["run_id"]) == (
        7, "a" * 40, "b" * 40, "t_6", 3)


def test_b_waits_while_the_replacement_ci_and_then_the_replacement_review_are_pending(replay):
    facts, host = replay, replay["host"]
    update, number = facts["b_update"], facts["b_number"]
    [a_merge] = host.of("merged", facts["a_number"])
    in_ci, in_review = facts["ci_pending"], facts["review_pending"]
    # The replacement is published and its CI is running; B's passes started no review and sent no merge request.
    assert in_ci == {"ci_starts": [update], "ci_passes": [], "review_starts": [], "review_cards": 0,
                     "merge_requests": [], "main": a_merge["merge_commit"]}
    # Its CI passed and the dispatcher launched its review; B's passes, approval withheld, sent no merge request.
    assert [in_review[k] for k in ("ci_passes", "review_cards", "merge_requests", "main")] == [
        [update], 1, [], a_merge["merge_commit"]]
    assert len(in_review["review_starts"]) == 1
    # Only the new approval released the merge, which asked for the replacement head and no other.
    [ci_pass] = [e for e in host.of("ci_pass", number) if e["head"] == update]
    [started] = [e for e in host.of("review_start", number) if e["head"] == update]
    [approved] = [e for e in host.of("review_approve", number) if e["head"] == update]
    [request] = host.of("merge_request", number)
    assert ci_pass["seq"] < started["seq"] < approved["seq"] < request["seq"] and request["head"] == update
    assert started["run_id"] == in_review["review_starts"][0]


# --- card 4471: admit one delivery of a repository to CI at a time --------------------------------------------------
# The setting is off by default and names no repository; each test below switches it on in its own temporary home.

import contextlib  # noqa: E402
import os  # noqa: E402
import sqlite3  # noqa: E402


def _admission(home: Path, *repositories) -> None:
    """``kanban.delivery`` as a config file spells it, delivery and exact base on, ``admission`` on for
    ``repositories`` (no key at all for none)."""
    lines = ["kanban:", "  delivery:", "    enabled: true", "    exact_base: true"]
    if repositories:
        lines += ["    admission:"] + [f'      "{name}": true' for name in repositories]
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ledger(root: Path) -> list:
    """The ledger's entries of the repository in FIFO order, read on an independent connection."""
    conn = sqlite3.connect(root / "kanban" / "delivery-admission.db")
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM admission WHERE repository = ? ORDER BY seq",
                                                  (REPO.lower(),))]
    finally:
        conn.close()


def _queue(root: Path) -> list:
    return [(entry["board"], entry["state"]) for entry in _ledger(root)]


def _pull_of(host: Host, tid: str):
    found = [number for number, pull in host.pulls.items() if pull["ref"] == f"delivery/{tid}"]
    return found[0] if found else None


def _approved_overlapping(kb, repo: Path) -> tuple:
    """A on alpha making B's own change, src/impl/beta.py as _approved writes it for B: after A merges, B's
    update has nothing left of its approved paths, so it is no clean update and B's work goes back to its builder."""
    conn = kb.connect(board="alpha")
    try:
        tid = kb.create_task(conn, title="build alpha", assignee=IMPLEMENTER, requires_review=True,
                             owned_paths=["src/impl"], workspace_kind="worktree", workspace_path=str(repo),
                             branch_name="feature/alpha")
        run = kb.claim_task(conn, tid, claimer=f"{IMPLEMENTER}:1")
        workspace, branch = kb._resolve_worktree_workspace(run)
        kb.set_workspace_path(conn, tid, workspace)
        kb.set_branch_name(conn, tid, branch)
        kb.record_worktree_base(conn, tid, workspace)
        (workspace / "src" / "impl").mkdir(parents=True, exist_ok=True)
        (workspace / "src" / "impl" / "beta.py").write_text("ok = True\n", encoding="utf-8")
        _git(workspace, "add", "src/impl/beta.py")
        _git(workspace, "commit", "-m", "feat: alpha")
        head = _git(workspace, "rev-parse", "HEAD")
        assert kb.complete_task(conn, tid, summary="implemented the slice", expected_run_id=run.current_run_id)
        assert _approve(kb, conn, tid) is True
    finally:
        conn.close()
    return tid, head


def _two_deliveries(exact, monkeypatch, tmp_path, *, overlap=False, worker=False) -> dict:
    """A on alpha and B on beta, approved in that order on one main, of risk tier 2, with admission on for the
    repository. A changes docs/alpha (src/impl too with ``overlap``), B changes src/impl."""
    kb, root, repo, gh = exact
    _admission(root, REPO)
    dbs = {}
    for name in ("alpha", "beta"):
        kb.create_board(name)
        dbs[name] = root / "kanban" / "boards" / name / "kanban.db"
    base = _git(repo, "rev-parse", "main")
    a = (_approved_overlapping(kb, repo) if overlap else _approved_under(kb, repo, "alpha", "docs/alpha", "alpha"))
    b = _approved(kb, repo, "beta", board="beta")
    for name, (tid, _) in (("alpha", a), ("beta", b)):
        _raw(dbs[name], "UPDATE tasks SET risk_tier = 2 WHERE id = ?", tid)
    facts = {"kb": kb, "root": root, "repo": repo, "bare": gh["bare"], "dbs": dbs, "a": a, "b": b, "base": base}
    if worker:
        facts["worker"] = _worker_environment(kb, root, repo, monkeypatch, tmp_path)
        _admission(facts["worker"]["profile_home"], REPO)
    for name, (tid, _) in (("alpha", a), ("beta", b)):
        _registered(dbs[name], tid, repo, home=facts["worker"]["profile_home"] if worker else None)
    return facts


def _green_and_reviewed(kb, host: Host, db: Path, name: str, tid: str, head: str) -> int:
    """The admitted delivery's CI passes, its review card is launched and approved; returns its pull request."""
    number = _pull_of(host, tid)
    host.pass_ci(head)
    _tick(kb, host, db, name)  # CI is green: its review card
    _finish_reviews(kb, host, db, number, head, _launch_reviews(kb, host, db, name, number, head))
    return number


def _merged_through(kb, host: Host, db: Path, name: str, tid: str, head: str) -> int:
    number = _green_and_reviewed(kb, host, db, name, tid, head)
    _tick(kb, host, db, name)  # the arm
    _tick(kb, host, db, name)  # the merge pass records it
    return number


def _until_updated(kb, host: Host, facts: dict, tid: str) -> str:
    for _ in range(3):
        _tick(kb, host, facts["dbs"]["beta"], "beta")
        updated = [payload for kind, payload in _events(kb, tid, facts["dbs"]["beta"]) if kind == "delivery_updated"]
        if updated:
            _tick(kb, host, facts["dbs"]["beta"], "beta")  # the clean update is published in its slot
            return updated[0]["update_head"]
    raise AssertionError("no clean update")


@pytest.mark.parametrize("first", ["alpha", "beta"])
def test_disjoint_boards_share_one_repo_slot(exact, host, monkeypatch, tmp_path, first):
    """PR 582's shape with admission on: one slot for the repository across both boards, A (the older approval)
    first whichever board ticks first; B gets no pull request and no CI until A's merge is recorded, then its one
    security review is of its replacement head on the new main. Each merges once."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    for name in (first, "beta" if first == "alpha" else "alpha"):
        _tick(kb, host, dbs[name], name)
    assert _queue(root) == [("alpha", "active"), ("beta", "queued")]
    assert _pull_of(host, b_tid) is None and [e["head"] for e in host.of("ci_start")] == [a_head]
    a_number = _green_and_reviewed(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    for _ in range(2):  # B's board passes while A holds the slot: nothing of B starts
        _tick(kb, host, dbs["beta"], "beta")
    assert _pull_of(host, b_tid) is None and _queue(root) == [("alpha", "active"), ("beta", "queued")]
    _tick(kb, host, dbs["alpha"], "alpha")  # the arm
    _tick(kb, host, dbs["alpha"], "alpha")  # the merge pass records it
    assert [e["head"] for e in host.of("merged", a_number)] == [a_head]
    assert _pull_of(host, b_tid) is None  # the slot is released only by the recorded merge, on the next pass
    b_update = _until_updated(kb, host, facts, b_tid)
    assert _queue(root) == [("alpha", "done"), ("beta", "active")]
    b_number = _pull_of(host, b_tid)
    [a_merged] = host.of("merged", a_number)
    assert all(host.log.index(e) > host.log.index(a_merged) for e in host.of("ci_start", b_number))
    _merged_through(kb, host, dbs["beta"], "beta", b_tid, b_update)
    assert [e["head"] for e in host.of("review_start", b_number)] == [b_update]  # one security review, on main
    # Every CI start of B, unfiltered (dbec6712): B's first publication is prepared on the main A's merge made, the
    # clean update of its approved head onto that main, and that candidate is the only head of B pushed or run.
    assert [e["head"] for e in host.of("ci_start", b_number)] == [b_update]
    assert _git(facts["bare"], "rev-list", "--parents", "-n", "1", b_update).split() == [
        b_update, b_head, a_merged["merge_commit"]]
    assert _pushes(host, f"delivery/{b_tid}") == [b_update]
    assert [e["head"] for e in host.of("merge_request", a_number)] == [a_head]
    assert [e["head"] for e in host.of("merge_request", b_number)] == [b_update]
    assert _queue(root) == [("alpha", "done"), ("beta", "done")]
    assert not host.unhandled


def test_two_repos_progress_independently(exact, monkeypatch):
    """Each repository has its own slot and FIFO: the holder of one never holds back the other's oldest entry, and a
    second grant keeps the holder (no second slot)."""
    from hermes_cli import kanban_delivery_admission as admission

    monkeypatch.setattr(admission, "_runs", lambda repository, entry_id: True)  # no board rows here: each can run
    monkeypatch.setattr(admission, "paused", lambda board, row: None)  # 4877: nor is one paused at its grant

    def row(n):
        return {"id": n, "source_task_id": f"t_{n}", "source_head": f"{n:x}" * 40, "approval_run_id": n,
                "created_at": 100 - n}
    admission._register("one/repo", "alpha", [("alpha", row(1)), ("beta", row(2))])
    admission._register("two/repo", "beta", [("beta", row(3))])
    assert admission._grant("one/repo", [])["delivery_id"] == 2  # the older approval first, across boards
    assert admission._grant("two/repo", [])["delivery_id"] == 3
    assert admission._grant("one/repo", [])["delivery_id"] == 2
    assert [(e["delivery_id"], e["state"]) for e in admission.slots("one/repo")] == [(2, "active"), (1, "queued")]
    assert [(e["delivery_id"], e["state"]) for e in admission.slots("two/repo")] == [(3, "active")]


def test_restart_preserves_slot_fifo_and_effects(exact, host, monkeypatch, tmp_path):
    """Under the worker's exact environment (its own board and file pinned, its card set, a profile home under the
    root): the passes reach both other boards through the root registry and the shared ledger; after a restart (new
    connections, passes again on both boards) the owner, generation and FIFO are the same and no effect repeats, as
    the host counts them independently of the ledger; the worker's pins and board set are unchanged."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    pins = {key: os.environ[key] for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                             "HERMES_HOME")}
    boards = sorted(path.name for path in (root / "kanban" / "boards").iterdir())
    _tick(kb, host, dbs["beta"], "beta")
    _tick(kb, host, dbs["alpha"], "alpha")
    assert admission.ledger_path() == root / "kanban" / "delivery-admission.db"
    before = _ledger(root)
    assert [(e["board"], e["source_task_id"], e["state"], e["seq"]) for e in before] == [
        ("alpha", a_tid, "active", 1), ("beta", b_tid, "queued", 2)]
    for _ in range(2):
        for name in ("beta", "alpha"):
            _tick(kb, host, dbs[name], name)
    assert _ledger(root) == before
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{a_tid}"]
    assert [e["head"] for e in host.of("ci_start")] == [a_head]
    assert {key: os.environ[key] for key in pins} == pins
    assert Path(kb.kanban_db_path()) == facts["worker"]["own_db"]
    assert sorted(path.name for path in (root / "kanban" / "boards").iterdir()) == boards
    assert admission.board_store("not-registered") is None and admission.board_store("../alpha") is None


def _insert(ledger: Path, **fields) -> None:
    entry = dict(repository=REPO.lower(), board="alpha", source_task_id="t_1", delivery_id=1, approval_run_id=1,
                 head="a" * 40, generation=0, seq=1, state="queued", enqueued_at=1, updated_at=1) | fields
    conn = sqlite3.connect(ledger)
    try:
        conn.execute(f"INSERT INTO admission ({', '.join(entry)}) VALUES ({', '.join('?' * len(entry))})",
                     tuple(entry.values()))
        conn.commit()
    finally:
        conn.close()


def test_unrecognized_admission_or_interleaving_is_refused(exact, host, monkeypatch):
    """A ledger that is not one, of an unknown version or with tables and no version, and an entry the ledger cannot
    prove (NUL, multibyte, negative, zero, empty, unknown state) are refused, never read as empty; two holders are
    refused by the ledger itself; a stale compare and swap changes nothing; a write that fails after its open
    leases nothing and leaves no partial entry; concurrent registrations make one entry each and one holder."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root, REPO)
    ledger = admission.ledger_path()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    for made in ("garbage", "version", "unversioned"):
        if made == "garbage":
            ledger.write_bytes(b"not a ledger\x00\xff" * 64)
        else:
            conn = sqlite3.connect(ledger)
            conn.execute("PRAGMA user_version = 2" if made == "version" else "CREATE TABLE admission (x)")
            conn.commit()
            conn.close()
        with pytest.raises(admission.Unresolved):
            admission.slots()
        ledger.unlink()
    assert admission.slots() == []  # a missing ledger is a new one
    for bad in ({"source_task_id": "t_\x00"}, {"board": "bøard"}, {"generation": -1}, {"delivery_id": 0},
                {"head": ""}, {"state": "unknown"}, {"source_task_id": ""}):
        _insert(ledger, **bad)
        with pytest.raises(admission.Unresolved):
            admission.slots(REPO.lower())
        conn = sqlite3.connect(ledger)
        conn.execute("DELETE FROM admission")
        conn.commit()
        conn.close()
    _insert(ledger, state="active", granted_at=1, progress_until=2)
    with pytest.raises(sqlite3.IntegrityError):
        _insert(ledger, source_task_id="t_2", delivery_id=2, seq=2, state="reconciling", granted_at=1,
                progress_until=2)
    [held] = admission.slots(REPO.lower())
    with admission._ledger() as conn, admission._txn(conn):
        assert not admission._swap(conn, dict(held, generation=held["generation"] + 1), state="parked")
    assert admission.slots(REPO.lower()) == [held]
    conn = sqlite3.connect(ledger)
    conn.execute("DELETE FROM admission")
    conn.commit()
    conn.close()

    db = root / "kanban.db"  # the default board
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)

    def failing(conn, repository):
        raise sqlite3.OperationalError("disk I/O error")
    with pytest.MonkeyPatch.context() as patch:  # the registration's write fails after the ledger opened
        patch.setattr(admission, "_tail", failing)
        _tick(kb, host, db, "default")
    assert host.pulls == {} and admission.slots(REPO.lower()) == []

    threads = [threading.Thread(target=admission.waiting_rows, args=(db,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)
    assert [(e["source_task_id"], e["state"]) for e in admission.slots(REPO.lower())] == [(tid, "active")]
    _tick(kb, host, db, "default")
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{tid}"]


def test_overlap_yields_and_preserves_return(exact, host, monkeypatch, tmp_path):
    """B overlaps A's paths: after A's merge, B's update is not clean, so B's work returns to its builder (the
    return is kept: its continuation card exists) and B's slot is parked with that typed reason, leaving the
    repository's slot free; B never gets a review."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path, overlap=True)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    _merged_through(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    for _ in range(4):
        _tick(kb, host, dbs["beta"], "beta")
    states = [row["pull_request_state"] for row in _raw(dbs["beta"], "SELECT pull_request_state FROM kanban_deliveries")]
    assert "returned_for_changes" in states
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "done", "merged"), ("beta", "parked", "returned_for_changes")]
    # dbec6712 (facts point 11): B is prepared on A's merge before any publication, so its return leaves it with no
    # pull request at all, and no review of any kind ran on its head.
    assert _pull_of(host, b_tid) is None and [e for e in host.of("review_start") if e["head"] == b_head] == []
    assert _raw(dbs["beta"], "SELECT task_id FROM task_events WHERE kind = 'review_followup_recorded'")  # the return


def test_external_main_move_requires_fresh_evidence(exact, host, monkeypatch, tmp_path):
    """Main moves outside the kernel after the review pass read it and before the admitted delivery's review is
    created: the fresh read right before the review sees it, so no review card is made on the old evidence; the
    row goes to the update step as base_moved."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    number = _pull_of(host, tid)
    host.pass_ci(head)
    outside = tmp_path / "outside"
    _git(tmp_path, "clone", "-q", "-b", "main", str(gh["bare"]), str(outside))
    moved = {}

    def exchange(method, target, authorization, payload=None):
        answer = host.exchange(method, target, authorization, payload)
        if method == "GET" and urlsplit(target).path == f"/repos/{REPO}/git/ref/heads/main" and not moved:
            (outside / "outside.md").write_text("outside\n", encoding="utf-8")
            _git(outside, "add", "outside.md")
            _git(outside, "-c", "user.name=outside", "-c", "user.email=outside@example.invalid",
                 "commit", "-q", "-m", "outside writer")
            _git(outside, "push", "-q", "origin", "HEAD:main")
            moved["main"] = _git(outside, "rev-parse", "HEAD")
        return answer
    monkeypatch.setattr(transport, "_exchange", exchange)
    _tick(kb, host, db, "default")
    assert moved and _remote_head(gh["bare"], "main") == moved["main"]
    assert _review_cards(kb, db, head) == [] and host.of("review_start", number) == []
    assert [kind for kind, payload in _events(kb, tid, db) if kind == "delivery_base_moved"
            and payload.get("observed_main") == moved["main"]]


@pytest.mark.parametrize("boundary", ["push", "pull_request", "review", "merge"])
def test_pause_before_each_write(exact, host, monkeypatch, tmp_path, boundary):
    """A pause of the admitted delivery's board detected right before the next write: no branch push, no pull
    request, no review and no merge follows it."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_github as transport

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs = facts["kb"], facts["dbs"]
    a_tid, a_head = facts["a"]

    def pause():
        kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    if boundary == "push":
        admit = admission.admit

        def admitted(*args, **kwargs):
            slot = admit(*args, **kwargs)
            pause()
            return slot
        monkeypatch.setattr(admission, "admit", admitted)
        _tick(kb, host, dbs["alpha"], "alpha")
        assert _remote_head(facts["bare"], f"delivery/{a_tid}") in (None, "") and host.pulls == {}
        return
    if boundary == "pull_request":
        push = transport.GitHubTransport.push

        def pushed(self, *args, **kwargs):
            answer = push(self, *args, **kwargs)
            pause()
            return answer
        monkeypatch.setattr(transport.GitHubTransport, "push", pushed)
        _tick(kb, host, dbs["alpha"], "alpha")
        assert host.pulls == {} and host.of("ci_start") == []
        return
    _tick(kb, host, dbs["alpha"], "alpha")
    number = _pull_of(host, a_tid)
    if boundary == "review":
        host.pass_ci(a_head)
        pause()
        kd.publish_step(dbs["alpha"])
        assert _review_cards(kb, dbs["alpha"], a_head) == []
        return
    _green_and_reviewed(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    pause()
    kd.publish_step(dbs["alpha"])
    kd.publish_step(dbs["alpha"])
    assert host.of("merge_request", number) == []


def test_admission_is_off_by_default_and_changes_nothing(exact, host, monkeypatch):
    """The setting names no repository unless it maps the repository to exactly true: with it off, no ledger is
    made and the delivery publishes as today; a value that is not exactly true, a name with NUL or multibyte
    text, an empty or missing section and a configuration read that raises leave it off."""
    from hermes_cli import config
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _setting(root, "true")
    assert admission.admission_repositories() == frozenset() and not admission.applies(REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    assert admission.waiting_rows(db) == []
    _tick(kb, host, db, "default")
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{tid}"]
    assert not admission.ledger_path().exists()
    for value in ('"true"', "1", "null", "[]", "{}", '"\u00e4"', '"\0"'):
        (root / "config.yaml").write_text(
            f'kanban:\n  delivery:\n    enabled: true\n    exact_base: true\n    admission:\n      "{REPO}": {value}\n',
            encoding="utf-8")
        assert admission.admission_repositories() == frozenset()
    (root / "config.yaml").write_text("kanban:\n  delivery:\n    enabled: true\n    exact_base: true\n    admission: []\n",
                                      encoding="utf-8")
    assert admission.admission_repositories() == frozenset()
    _admission(root, REPO.upper())
    assert admission.admission_repositories() == frozenset({REPO.lower()}) and admission.applies(REPO)
    _setting(root, "false")
    (root / "config.yaml").write_text((root / "config.yaml").read_text() + f'    admission:\n      "{REPO}": true\n')
    assert not admission.applies(REPO)  # exact base off: admission does not apply
    for name in ("", None, 7, "a/b\x00", "ä/b", "no-slash", "-1/x/y"):
        assert admission.canonical(name) is None
    _admission(root, REPO)

    def unreadable():
        raise OSError("unreadable")
    monkeypatch.setattr(config, "load_config", unreadable)  # a profile's own configuration is not the source
    assert admission.admission_repositories() == frozenset({REPO.lower()})
    (root / "config.yaml").write_bytes(b"kanban:\n  delivery:\n    admission: {\xff\xfe: true}\n")
    assert admission.admission_repositories() == frozenset()  # the read raises (not UTF-8), also for a root run
    (root / "config.yaml").unlink()
    (root / "config.yaml").mkdir()  # no file there at all
    assert admission.admission_repositories() == frozenset() and not admission.applies(REPO)


@pytest.mark.parametrize("named, listed, expected", [
    ("true", True, True),
    ("true", False, False),
    (None, True, False),
    (None, False, False),
    ("false", True, False),
    ("'true'", True, False),
], ids=["named_and_listed", "named_not_listed", "listed_not_named", "neither", "named_false", "named_as_text"])
def test_admission_applies_only_where_the_setting_names_and_the_policy_lists_the_repository(
        exact, monkeypatch, named, listed, expected):
    """A1, under the module's own progress deadline (never patched here) with delivery and exact base on: admission
    applies to a repository only when kanban.delivery.admission names it with the YAML boolean true and the delivery
    policy lists it. A repository that is listed but not named (another one is), one that is named but not listed,
    and one named with false or with the text 'true' stay off."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    entry = f'"{REPO}": {named}' if named else '"other/named": true'
    (root / "config.yaml").write_text(
        f"kanban:\n  delivery:\n    enabled: true\n    exact_base: true\n    admission:\n      {entry}\n",
        encoding="utf-8")
    if not listed:
        monkeypatch.setattr(kd, "_policy_repositories", lambda: frozenset({"other/listed"}))
    assert (REPO.lower() in kd._policy_repositories()) is listed
    assert admission.applies(REPO) is expected


@pytest.mark.parametrize("spelled", ["", "    admission: {}\n", "    admission:\n", "    admission: []\n"],
                         ids=["no_key", "empty_mapping", "null", "empty_list"])
def test_admission_stays_off_when_the_setting_names_no_repository(exact, host, spelled):
    """A2, under the module's own progress deadline (never patched here): the root configuration has no admission key,
    or one with no repository under it, and the delivery policy lists the repository. The setting names none,
    admission neither applies nor governs, the delivery publishes as it does today and no ledger file is made."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    (root / "config.yaml").write_text(
        f"kanban:\n  delivery:\n    enabled: true\n    exact_base: true\n{spelled}", encoding="utf-8")
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    assert REPO.lower() in kd._policy_repositories()
    assert admission.admission_repositories() == frozenset()
    assert not admission.applies(REPO) and not admission.governs(REPO)
    _tick(kb, host, db, "default")
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{tid}"]
    assert _pushes(host, f"delivery/{tid}") == [head]
    assert not admission.governs(REPO) and not admission.ledger_path().is_file()


def test_progress_deadline_parks_and_supplies_no_retry(exact, host, monkeypatch):
    """The bounded CI/review progress deadline: a holder past it may do nothing more (no review, no merge) and the
    next pass parks it with its typed reason, its generation advanced; the next queued entry gets the slot."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    [entry] = admission.slots(REPO.lower())
    _return_used(root)
    conn = sqlite3.connect(admission.ledger_path())
    conn.execute("UPDATE admission SET progress_until = 0 WHERE id = ?", (entry["id"],))
    conn.commit()
    conn.close()
    host.pass_ci(head)
    [row] = _raw(db, "SELECT * FROM kanban_deliveries WHERE source_task_id = ?", tid)
    with pytest.raises(admission.Waiting, match="progress deadline"):  # an expired claim issues nothing more
        with admission.guard(db, admission.holder_of(db, dict(row), REPO), "review", head):
            pass
    _tick(kb, host, db, "default")
    assert _review_cards(kb, db, head) == []
    tid2, head2 = _approved(kb, repo, "second")
    _registered(db, tid2, repo)
    _tick(kb, host, db, "default")
    [first, second] = admission.slots(REPO.lower())
    assert (first["state"], first["reason"], first["generation"]) == ("parked", "progress_deadline",
                                                                      entry["generation"] + 1)
    assert second["state"] == "active"
    assert kd  # the live module imports the admission module


def test_a_granted_holder_has_its_progress_deadline_three_hours_after_its_grant(exact, host):
    """A3, the owner's decision of 2026-12-18, under the module's own progress deadline (never patched here): the entry
    the grant makes active has its progress deadline 10800 seconds (3 hours) after its grant time, read from the
    ledger on an independent connection. The number is written out so that a changed value fails here."""
    kb, root, repo, gh = exact
    _solo(kb, host, root, repo)
    [held] = _ledger(root)
    assert (held["state"], held["reason"]) == ("active", "granted")
    assert held["progress_until"] - held["granted_at"] == 10800


def _slots_of(admission) -> list:
    return [(e["source_task_id"], e["state"], e["reason"]) for e in admission.slots(REPO.lower())]


def test_possibly_sent_merge_stays_reconciling_and_keeps_the_slot(exact, host):
    """A merge that may have been sent keeps its repository's slot in reconciliation, never released on doubt and
    never sent again; only the kernel's record of the merge ends it, and only then is the next delivery admitted."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    first, _ = _approved(kb, repo, "first")
    _registered(db, first, repo)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    _tick(kb, host, db, "default")
    assert _slots_of(admission) == [(first, "active", "granted"), (second, "queued", None)]
    _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'auto_merge_unknown' WHERE source_task_id = ?", first)
    for _ in range(2):
        _tick(kb, host, db, "default")
    assert _slots_of(admission) == [(first, "reconciling", "merge_possibly_sent"), (second, "queued", None)]
    assert [p["ref"] for p in host.pulls.values()] == [f"delivery/{first}"] and host.of("merge_request") == []
    _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'merged' WHERE source_task_id = ?", first)
    _tick(kb, host, db, "default")
    assert _slots_of(admission) == [(first, "done", "merged"), (second, "active", "granted")]
    assert f"delivery/{second}" in [p["ref"] for p in host.pulls.values()]


def test_delivery_in_flight_from_before_admission_settles_first(exact, host):
    """The pilot's cutover: a delivery published while admission was off (a record of the previous version) is never
    adopted into the ledger, and no slot is granted while it is in flight; its recorded outcome frees the repository."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _setting(root, "true")
    db = root / "kanban.db"
    first, _ = _approved(kb, repo, "first")
    _registered(db, first, repo)
    _tick(kb, host, db, "default")
    assert [p["ref"] for p in host.pulls.values()] == [f"delivery/{first}"]
    _admission(root, REPO)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    for _ in range(2):
        _tick(kb, host, db, "default")
    assert _slots_of(admission) == [(second, "queued", None)]
    assert [p["ref"] for p in host.pulls.values()] == [f"delivery/{first}"]
    _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'merged' WHERE source_task_id = ?", first)
    _tick(kb, host, db, "default")
    assert _slots_of(admission) == [(second, "active", "granted")]
    assert f"delivery/{second}" in [p["ref"] for p in host.pulls.values()]


@pytest.mark.parametrize("fate, granted", [("archived", True), ("replaced", True), ("sent", False)],
                         ids=["archived", "replaced", "sent"])
def test_finished_delivery_in_flight_does_not_block_admission(exact, host, fate, granted):
    """A delivery published before admission was on, that nothing settles any more, is not in flight and does not hold
    the next one back: its source card is archived (its pull request is never read again), or it is a clean update with
    no pull request, parked with head_moved, whose delivery moved to a replacement card (the owner decision of
    2026-11-04). The next delivery gets the slot and its pull request. One whose merge may have been sent still
    settles first, though its card is archived."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _setting(root, "true")
    db = root / "kanban.db"
    first, _ = _approved(kb, repo, "first")
    _registered(db, first, repo)
    _tick(kb, host, db, "default")
    assert [p["ref"] for p in host.pulls.values()] == [f"delivery/{first}"]
    if fate in ("archived", "sent"):
        _raw(db, "UPDATE tasks SET status = 'archived' WHERE id = ?", first)
    if fate == "sent":
        _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'auto_merge_unknown' WHERE source_task_id = ?",
             first)
    if fate == "replaced":
        [published] = _raw(db, "SELECT * FROM kanban_deliveries WHERE source_task_id = ?", first)
        moved = "e" * 40  # the head the clean update names; its row never published
        _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'replaced' WHERE id = ?", published["id"])
        _raw(db, "INSERT INTO kanban_deliveries (source_task_id, source_head, approval_run_id, created_at, "
             "publish_refusal) SELECT source_task_id, ?, approval_run_id, created_at, 'head_moved' "
             "FROM kanban_deliveries WHERE id = ?", moved, published["id"])
        conn = kb.connect(db_path=db)
        try:
            with kb.write_txn(conn):
                kb._append_event(conn, first, "delivery_updated", {
                    "delivery_id": published["id"], "head": published["pull_request_head"],
                    "pull_request_number": published["pull_request_number"], "update_head": moved, "clean": True})
        finally:
            conn.close()
    _admission(root, REPO)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    _tick(kb, host, db, "default")
    if granted:
        assert _slots_of(admission) == [(second, "active", "granted")]
        assert f"delivery/{second}" in [p["ref"] for p in host.pulls.values()]
    else:
        assert _slots_of(admission) == [(second, "queued", None)]
        assert [p["ref"] for p in host.pulls.values()] == [f"delivery/{first}"]


def test_blocked_source_card_keeps_its_delivery_in_flight(exact, host):
    """Only an archived source card frees a delivery published before admission was on: one whose card is on an owner
    hold settles once the card is done again, and until then it holds the next delivery back."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _setting(root, "true")
    db = root / "kanban.db"
    first, _ = _approved(kb, repo, "first")
    _registered(db, first, repo)
    _tick(kb, host, db, "default")
    _raw(db, "UPDATE tasks SET status = 'blocked' WHERE id = ?", first)
    _admission(root, REPO)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    _tick(kb, host, db, "default")
    assert _slots_of(admission) == [(second, "queued", None)]
    assert [p["ref"] for p in host.pulls.values()] == [f"delivery/{first}"]


def test_unreadable_unfinished_delivery_read_leaves_the_repository_unresolved(exact, host, monkeypatch):
    """Whether an unpublished row's source card has an unfinished delivery is read for that card on the board's open
    connection; a read that fails leaves the repository unresolved, as the scan's other reads do, so nothing is
    registered or granted. Read again, the row takes its slot, and the scan wrote nothing to the board."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    real, asked = kd.unfinished_delivery_task_ids, []

    def unreadable(conn, task_ids):
        asked.append((conn.execute("SELECT 1").fetchone()[0], set(task_ids)))  # asked on a connection that is open
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(kd, "unfinished_delivery_task_ids", unreadable)
    with pytest.raises(admission.Unresolved):
        admission._scan(REPO.lower())
    assert asked == [(1, {tid})]
    _tick(kb, host, db, "default")
    assert _ledger(root) == [] and _pull_of(host, tid) is None
    monkeypatch.setattr(kd, "unfinished_delivery_task_ids", real)
    tables = [row["name"] for row in _raw(db, "SELECT name FROM sqlite_master WHERE type = 'table'")]
    before = [_raw(db, f"SELECT * FROM {name}") for name in tables]
    eligible, flying = admission._scan(REPO.lower())
    assert [row["source_task_id"] for _, row in eligible] == [tid] and flying == []
    assert [_raw(db, f"SELECT * FROM {name}") for name in tables] == before
    _tick(kb, host, db, "default")
    assert _pull_of(host, tid) is not None


def test_paused_board_parks_and_resumes_at_the_tail(exact, host, monkeypatch, tmp_path):
    """A pause of the holder's board parks it (typed, its generation advanced, so its old generation cannot pass a
    guard) and lets the next delivery run; once the pause is cleared, the parked delivery re-enters at the tail."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, _), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    [held, _] = _ledger(root)
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    _tick(kb, host, dbs["beta"], "beta")
    entries = _ledger(root)
    assert [(e["board"], e["state"], e["reason"]) for e in entries] == [
        ("alpha", "parked", "board_paused"), ("beta", "active", "granted")]
    assert entries[0]["generation"] == held["generation"] + 1 and _pull_of(host, b_tid) is not None
    with pytest.raises(admission.Waiting):
        with admission.guard(dbs["alpha"], dict(held, repository=REPO.lower())):
            pass
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=False)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("beta", "active", "granted"), ("alpha", "queued", "resumed")]


# --- the second build: one test per review finding of 4482, keyed by its fingerprint ------------------------------

@contextlib.contextmanager
def _guard_held_elsewhere(repository: str):
    """The repository's operation guard held by another thread, as an effect in flight elsewhere holds it."""
    from hermes_cli import kanban_delivery_admission as admission

    taken, done = threading.Event(), threading.Event()

    def hold():
        with admission.operation_guard(repository):
            taken.set()
            done.wait(WAIT)
    worker = threading.Thread(target=hold)
    worker.start()
    assert taken.wait(WAIT)
    try:
        yield
    finally:
        done.set()
        worker.join(WAIT)


def _solo(kb, host, root: Path, repo: Path) -> tuple:
    """One admitted delivery on the default board, published in its slot."""
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    [entry] = _ledger(root)
    assert entry["state"] == "active" and _pull_of(host, tid) is not None
    return db, tid, head, entry


def _set_ledger(sql: str, *args) -> None:
    from hermes_cli import kanban_delivery_admission as admission

    conn = sqlite3.connect(admission.ledger_path())
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def _return_used(root: Path) -> None:
    """Each change in the queue has had its one return after a time-out (:mod:`hermes_cli.kanban_delivery_deadline`), so
    the next time-out parks it and no pass brings it back."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_deadline as deadline

    conn = sqlite3.connect(admission.ledger_path())
    try:
        for entry in _ledger(root):
            deadline.record(conn, entry, entry["approval_run_id"], 1)
        conn.commit()
    finally:
        conn.close()


def test_settlement_waits_for_the_operation_guard(exact, host, monkeypatch):
    """665f5857: settlement reads the board rows and swaps under the operation guard every effect is issued under:
    while an effect holds it nothing is parked or granted; once it is free, the proved hold parks the holder."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    _raw(db, "UPDATE tasks SET status = 'blocked' WHERE id = ?", tid)  # an owner hold of the source card
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    with _guard_held_elsewhere(REPO.lower()):
        with pytest.raises(admission.Waiting):
            admission.settle(REPO.lower())
        assert [e["state"] for e in _ledger(root)] == ["active"]
    real, seen = admission._row, []

    def probe(board, delivery_id):  # another process tries the guard while settlement reads the board row
        def take():
            try:
                with admission.operation_guard(REPO.lower()):
                    seen.append("free")
            except admission.Waiting:
                seen.append("held")
        other = threading.Thread(target=take)
        other.start()
        other.join(WAIT)
        return real(board, delivery_id)
    monkeypatch.setattr(admission, "_row", probe)
    admission.settle(REPO.lower())
    assert seen == ["held"]
    assert [(e["state"], e["reason"], e["generation"]) for e in _ledger(root)] == [
        ("parked", "delivery_paused", entry["generation"] + 1)]


def test_guard_requires_generation_approval_token_and_a_set_policy(exact, host, monkeypatch):
    """3104452d: an effect's guard passes only for the entry's own generation and approval, within its deadline, and
    when the caller's execution-token check passes inside it; nothing is recorded otherwise. With no progress policy
    set by the owner admission does not apply: the active owner is retained and drains, nothing new is granted."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    slot = dict(entry)

    def lost():
        raise admission.Waiting("lease_lost", "another holder took the publish lease")
    for stale, check in ((dict(slot, generation=slot["generation"] - 1), None),
                         (dict(slot, approval_run_id=-1), None), (slot, lost)):
        with pytest.raises(admission.Waiting):
            with admission.guard(db, stale, "review", head, check=check):
                raise AssertionError("an effect ran")
    assert _ledger(root)[0]["operation"] == entry["operation"] and entry["operation"].endswith(f":{head}::answered")
    with admission.guard(db, slot, "review", head):
        assert _ledger(root)[0]["operation"] == f"review:{slot['generation']}:{head}::sent"
    assert _ledger(root)[0]["operation"] == f"review:{slot['generation']}:{head}::answered"

    def failing(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")
    with monkeypatch.context() as patched:
        patched.setattr(admission, "_swap", failing)  # the intent's write fails after the ledger is open
        with pytest.raises(sqlite3.OperationalError):
            with admission.guard(db, slot, "review", head):
                raise AssertionError("an effect ran")
    assert _ledger(root)[0]["operation"] == f"review:{slot['generation']}:{head}::answered"
    for value in (0, -1, True, "3600", 1.5):  # zero, negative, a flag, text, a fraction: no policy
        monkeypatch.setattr(admission, "PROGRESS_SECONDS", value)
        assert not admission.applies(REPO)
    monkeypatch.setattr(admission, "PROGRESS_SECONDS", None)
    assert not admission.applies(REPO) and admission.governs(REPO)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    _tick(kb, host, db, "default")
    assert [e["state"] for e in _ledger(root)] == ["active"] and _pull_of(host, second) is None


def test_setting_is_shared_and_switching_off_drains_the_owner(exact, host, monkeypatch):
    """683ee0a3: the setting is the shared root's own file, not a profile's configuration; switched off while a
    delivery holds the slot, that owner is retained and drains, and nothing else of the repository publishes until it
    is settled; drained, the repository takes today's path."""
    from hermes_cli import config
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, first, head, entry = _solo(kb, host, root, repo)
    real = config.load_config
    monkeypatch.setattr(config, "load_config", lambda *a, **k: {
        key: value for key, value in real(*a, **k).items() if key != "kanban"} | {
        "kanban": {"delivery": {"enabled": True, "exact_base": True}}})  # a profile without the setting
    assert admission.applies(REPO)
    monkeypatch.setattr(config, "load_config", real)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    _admission(root)  # switched off: the setting names no repository
    assert not admission.applies(REPO) and admission.governs(REPO)
    for _ in range(2):
        _tick(kb, host, db, "default")
    assert _pull_of(host, second) is None and [e["state"] for e in _ledger(root)] == ["active"]
    _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'merged' WHERE source_task_id = ?", first)
    _tick(kb, host, db, "default")
    assert not admission.governs(REPO) and _pull_of(host, second) is not None  # drained: today's path
    assert [e["state"] for e in _ledger(root)] == ["done"]


def test_unreadable_registered_board_or_unproved_approval_grants_nothing(exact, host, monkeypatch):
    """10f65204: the boards come from the root registry; a registered board whose store cannot be resolved leaves the
    repository unresolved (nothing registered or granted), and a done row the kernel cannot prove approved is never
    registered."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    kb.create_board("gamma")
    real = admission.board_store
    monkeypatch.setattr(admission, "board_store", lambda board: None if board == "gamma" else real(board))
    _tick(kb, host, db, "default")
    assert _ledger(root) == [] and _pull_of(host, tid) is None
    monkeypatch.setattr(admission, "board_store", real)

    def unproved(*args, **kwargs):
        raise ValueError("no approval proof")
    monkeypatch.setattr(kd, "approval_facts", unproved)
    _tick(kb, host, db, "default")
    assert _ledger(root) == [] and _pull_of(host, tid) is None


def test_strict_activation_grants_only_a_board_that_may_run(exact, host, monkeypatch, tmp_path):
    """cb6d8047: with the dispatcher's strict activation on, the inactive board's older delivery is neither
    registered nor granted; the active board's delivery gets the slot and publishes."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, _), (b_tid, _) = facts["a"], facts["b"]
    monkeypatch.setattr(admission, "_activation_required", lambda: True)
    kb.write_board_metadata("beta", dispatch_enabled=True)
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"]) for e in _ledger(root)] == [("beta", "active")]
    assert _pull_of(host, b_tid) is not None and _pull_of(host, a_tid) is None


def test_builder_continuation_yields_and_a_fresh_approval_reenters(exact, monkeypatch):
    """3493e034: a recorded builder continuation parks the holder (its slot yields); a clean successor keeps it; a
    fresh approval of the same row re-enters at the tail, keyed on the approval and not on the row id alone."""
    from hermes_cli import kanban_delivery_admission as admission

    entry = {"state": "active", "progress_until": 2 ** 40, "operation": None, "board": "alpha"}
    assert admission._disposition(entry, {"pull_request_state": "updated", "builder_continuation": True}, 0) == (
        "parked", "builder_continuation")
    monkeypatch.setattr(admission, "paused", lambda board, row: None)
    assert admission._disposition(entry, {"pull_request_state": "updated", "builder_continuation": False}, 0) is None

    def row(approval):
        return {"id": 1, "source_task_id": "t_1", "source_head": "a" * 40, "approval_run_id": approval,
                "created_at": 1}
    admission._register("one/repo", "alpha", [("alpha", row(1))])
    [first] = admission.slots("one/repo")
    with admission._ledger() as conn, admission._txn(conn):
        assert admission._swap(conn, first, state="parked", reason="publish_refused", generation=1)
    admission._register("one/repo", "alpha", [("alpha", row(1))])  # the same approval: it stays parked
    assert [(e["state"], e["approval_run_id"]) for e in admission.slots("one/repo")] == [("parked", 1)]
    admission._register("one/repo", "alpha", [("alpha", row(2))])  # approved again: a new episode at the tail
    assert [(e["state"], e["approval_run_id"], e["reason"]) for e in admission.slots("one/repo")] == [
        ("queued", 2, "reentered")]


def test_operation_intent_is_recorded_first_and_holds_until_accounted(exact, host, monkeypatch):
    """d1f6525d: each effect's operation reference is committed before it runs; one that may have been issued and that
    no board record accounts for keeps the entry as it is (not parked, not advanced) until a record accounts for it.
    c5f91ead: or until its read-back settles it: a review intent with no card of its head is recorded not issued."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    with pytest.raises(RuntimeError):
        with admission.guard(db, dict(entry), "review", head):
            raise RuntimeError("the process stops after the cards may have been made")
    assert _ledger(root)[0]["operation"] == f"review:{entry['generation']}:{head}::sent"
    for bad in ("", f"merge:-1:{head}::sent", f"push:0:{head}::sent\x00", f"r\u00e9view:1:{head}::sent",
                f"push:1:{head.upper()}::sent", f"merge:1:{head}:{'b' * 40}"):
        _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", bad, entry["id"])
        with admission._ledger() as conn:
            with pytest.raises(admission.Unresolved):
                admission._entries(conn, REPO.lower())
    _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", f"review:{entry['generation']}:{head}::sent",
                entry["id"])
    admission.settle(REPO.lower())  # c5f91ead: read back, no card of H exists: recorded not issued, nothing parks it
    assert [(e["state"], e["operation"]) for e in _ledger(root)] == [
        ("active", f"review:{entry['generation']}:{head}::unissued")]
    _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", f"push:{entry['generation']}:{head}::sent",
                entry["id"])
    _raw(db, "UPDATE tasks SET status = 'blocked' WHERE id = ?", tid)
    admission.settle(REPO.lower())  # the pull request at H accounts for a push of H
    assert [(e["state"], e["reason"]) for e in _ledger(root)] == [("parked", "delivery_paused")]


def test_review_is_not_started_once_its_slot_moved_after_the_reads(exact, host, monkeypatch):
    """1dc65a75: the review cards are created under the guard after the last remote read, by the slot and generation
    the reads were made under: a slot that moved on after main's read starts no review."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    host.pass_ci(head)
    real = kd._review_base

    def moved(*args, **kwargs):  # another process advances the slot right after main is read
        answer = real(*args, **kwargs)
        _set_ledger("UPDATE admission SET generation = generation + 1")
        return answer
    monkeypatch.setattr(kd, "_review_base", moved)
    _tick(kb, host, db, "default")
    assert _review_cards(kb, db, head) == []


def test_merge_is_sent_only_for_the_generation_read_with_its_intent_first(exact, host, monkeypatch):
    """c2e61397: under the merge lock, after main's read, the merge is sent only while the entry is at the generation
    the arm's reads were made under and a fresh read shows the pull request open at H; its send intent, with the main
    it checked, is recorded first."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number = _green_and_reviewed(kb, host, db, "default", tid, head)
    real = kd._branch_head

    def moved(*args, **kwargs):  # the slot moves on while the merge lock's main is read
        _set_ledger("UPDATE admission SET generation = generation + 1")
        return real(*args, **kwargs)
    monkeypatch.setattr(kd, "_branch_head", moved)
    _tick(kb, host, db, "default")
    assert host.of("merge_request", number) == []
    monkeypatch.setattr(kd, "_branch_head", real)
    _tick(kb, host, db, "default")
    assert [e["head"] for e in host.of("merge_request", number)] == [head]
    [now] = _ledger(root)
    assert re.fullmatch(rf"merge:{now['generation']}:{head}:[0-9a-f]{{40}}:answered", now["operation"])


def test_orphaned_pending_merge_is_reconciled_and_never_sent_again(exact, host, monkeypatch):
    """d14fce5f: a sender gone after its merge send intent (sent, with the main it checked) and the row's pending arm:
    the merge step makes the row unknown under the same attempt with that main, read as any unknown arm, and the merge
    is never sent again; while the sender holds the guard, the pending arm stays as it is."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    _raw(db, "UPDATE kanban_deliveries SET pull_request_state = 'auto_merge_pending', publish_lease = 'feedc0de' "
             "WHERE source_task_id = ?", tid)
    _set_ledger("UPDATE admission SET operation = ? WHERE id = ?",
                f"merge:{entry['generation']}:{head}:{'b' * 40}:sent", entry["id"])
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    with _guard_held_elsewhere(REPO.lower()):
        kd.merge_step(db)
    assert _raw(db, "SELECT pull_request_state, publish_lease FROM kanban_deliveries WHERE source_task_id = ?",
                tid) == [{"pull_request_state": "auto_merge_pending", "publish_lease": "feedc0de"}]
    kd.merge_step(db)
    assert _raw(db, "SELECT pull_request_state, publish_lease FROM kanban_deliveries WHERE source_task_id = ?",
                tid) == [{"pull_request_state": "auto_merge_unknown", "publish_lease": None}]
    [unknown] = [payload for kind, payload in _events(kb, tid, db) if kind == "delivery_auto_merge_unknown"]
    assert (unknown["attempt"], unknown["observed_main"], unknown["reason"]) == ("feedc0de", "b" * 40, "sender_lost")
    assert host.of("merge_request") == []


# --- the third build: one test per review finding of 4493, keyed by its fingerprint -------------------------------
# Real dispatcher passes on reopened stores, the host's own log as the independent count; explicit barriers for races.

import math  # noqa: E402
import statistics  # noqa: E402

MAIN = f"/repos/{REPO}/git/ref/heads/main"


class _Stop(BaseException):
    """The process stops right there: nothing after it runs and no handler of Exception sees it."""


def _outside(tmp_path: Path, bare: Path) -> Path:
    """A clone of the remote's main by someone outside the kernel."""
    outside = tmp_path / "outside-clone"
    _git(tmp_path, "clone", "-q", "-b", "main", str(bare), str(outside))
    return outside


def _move_main(outside: Path, name: str = "outside") -> str:
    """Someone outside the kernel moves the remote's main by one commit of a file no card owns; returns that commit."""
    _git(outside, "pull", "-q", "--ff-only", "origin", "main")
    (outside / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")
    _git(outside, "add", f"{name}.md")
    _git(outside, "commit", "-q", "-m", f"chore: {name}")
    _git(outside, "push", "-q", "origin", "HEAD:main")
    return _git(outside, "rev-parse", "HEAD")


def _contains(bare: Path, ancestor: str, head: str) -> bool:
    return _git(bare, "merge-base", ancestor, head) == ancestor


def _pushes(host: Host, branch: str) -> list:
    """Every head the remote received for ``branch``, in order, from its own post-receive log (a deletion is none)."""
    lines = host._pushes.read_text(encoding="utf-8").splitlines() if host._pushes.exists() else []
    return [new for _, new, ref in (line.split() for line in lines) if ref == f"refs/heads/{branch}" and new != ZEROS]


def _rows_of(db: Path, tid: str) -> list:
    return _raw(db, "SELECT * FROM kanban_deliveries WHERE source_task_id = ? ORDER BY id", tid)


def _admitted(monkeypatch, armed: list) -> None:
    """Notes each admission of a publication: whether it continues an open pull request with a clean update."""
    from hermes_cli import kanban_delivery_admission as admission

    real = admission.admit

    def admit(*args, **kwargs):
        armed.append(bool(kwargs.get("continues")))
        return real(*args, **kwargs)
    monkeypatch.setattr(admission, "admit", admit)


def _after_main_read(monkeypatch, outside: Path, moved: list, armed, name: str = "outside") -> None:
    """Main moves once, right after the first read of it made while ``armed()`` holds: a read by the API, or a fetch
    of it as the update module makes."""
    from hermes_cli import kanban_delivery_github as transport

    exchanged, fetched = transport._exchange, transport.GitHubTransport.fetch_main

    def read():
        if armed() and not moved:
            moved.append(_move_main(outside, name))

    def exchange(method, target, authorization, payload=None):
        answer = exchanged(method, target, authorization, payload)
        if (method, urlsplit(target).path) == ("GET", MAIN):
            read()
        return answer

    def fetch_main(self, checkout):
        main = fetched(self, checkout)
        read()
        return main
    monkeypatch.setattr(transport, "_exchange", exchange)
    monkeypatch.setattr(transport.GitHubTransport, "fetch_main", fetch_main)


@pytest.mark.parametrize("moment", ["after_first_read", "after_push"])
def test_first_publication_rechecks_main_before_push_and_before_creation(exact, host, monkeypatch, tmp_path, moment):
    """dbec6712: the admitted delivery's first candidate is prepared on the main read after its grant, and main is read
    again, separately, right before the push and right before the pull request is created. Main moves right after the
    first read of it, or between the push and the creation: no pull request is created and no CI starts on that pass;
    a later pass prepares the delivery on the new main, and its one CI start is of a head that contains both."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    outside, moved, admitted = _outside(tmp_path, gh["bare"]), [], []
    if moment == "after_first_read":
        _admitted(monkeypatch, admitted)
        _after_main_read(monkeypatch, outside, moved, lambda: bool(admitted))
    else:
        real = transport.GitHubTransport.push

        def push(self, *args, **kwargs):
            answer = real(self, *args, **kwargs)
            if not moved:
                moved.append(_move_main(outside))
            return answer
        monkeypatch.setattr(transport.GitHubTransport, "push", push)
    _tick(kb, host, db, "default")
    assert moved, "main was not read after the grant"
    assert host.pulls == {} and host.of("ci_start") == []
    for _ in range(3):
        if _pull_of(host, tid) is None:
            _tick(kb, host, db, "default")
    [start] = host.of("ci_start", _pull_of(host, tid))
    assert _contains(gh["bare"], moved[0], start["head"]) and _contains(gh["bare"], head, start["head"])
    assert all(pushed == head or _contains(gh["bare"], moved[0], pushed) for pushed in _pushes(host, f"delivery/{tid}"))
    assert not host.unhandled


def test_fast_forward_of_an_open_pull_request_rechecks_main(exact, host, monkeypatch, tmp_path):
    """dbec6712: an open pull request's clean update, made on main M1, is admitted for its fast-forward, and main moves
    right after the first read of it from there. Main is read again right before the push, so the stale update is not
    pushed and no CI starts on it; a later pass prepares the delivery on the new main, and its one new CI start is of
    a head that contains that main."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number = _pull_of(host, tid)
    host.pass_ci(head)
    outside, armed, moved = _outside(tmp_path, gh["bare"]), [], []
    _move_main(outside)
    _admitted(monkeypatch, armed)
    _after_main_read(monkeypatch, outside, moved, lambda: any(armed), "again")
    for _ in range(3):
        if not any(armed):
            _tick(kb, host, db, "default")
    assert any(armed), "the clean update was not admitted"
    assert moved, "main was not read after the clean update was admitted"
    assert [e["head"] for e in host.of("ci_start", number)] == [head]
    for _ in range(3):
        _tick(kb, host, db, "default")
    starts = [e["head"] for e in host.of("ci_start", number)]
    assert len(starts) == 2 and starts[0] == head
    assert _contains(gh["bare"], moved[0], starts[1]) and _contains(gh["bare"], head, starts[1])
    assert _pushes(host, f"delivery/{tid}") == starts and not host.unhandled


@pytest.mark.parametrize(("reply", "then"), [
    pytest.param("empty_body", "pause", id="empty_body-pause"),
    pytest.param("empty_body", "disable", id="empty_body-disable"),
    pytest.param("unreadable_follow_up", "pause", id="unreadable_follow_up-pause"),
    pytest.param("unreadable_follow_up", "disable", id="unreadable_follow_up-disable"),
])
def test_unacknowledged_publication_keeps_the_slot(exact, host, monkeypatch, tmp_path, reply, then):
    """94862fd3: the host created A's pull request and started its CI, but its answer was lost: an empty 201, or every
    read of the pull request after it unreadable. No receipt of A's publication exists, so neither the creation's
    return nor its refusal settles A's intent. c5f91ead: B's board reads it back, finds A's own pull request at A's
    head and adopts it (A's next admission writes its receipt); then the pause, or A's row parked by its refusal, parks
    A and B is published. With admission switched off and A's row still to adopt it, A keeps the slot as it drains and
    nothing of B is published or run."""
    from hermes_cli import kanban_delivery_github as transport

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    spoiled = [True]

    def exchange(method, target, authorization, payload=None):
        answer, path = host.exchange(method, target, authorization, payload), urlsplit(target).path
        numbered = NUMBERED.fullmatch(path)
        if spoiled[0] and reply == "empty_body" and (method, path) == ("POST", PULLS) and answer[0] == 201:
            return 201, None
        if spoiled[0] and reply == "unreadable_follow_up" and method == "GET" and numbered and not numbered.group(2):
            return 502, None
        return answer
    monkeypatch.setattr(transport, "_exchange", exchange)
    _tick(kb, host, dbs["alpha"], "alpha")
    spoiled[0] = False
    assert _pull_of(host, a_tid) is not None and [e["head"] for e in host.of("ci_start")] == [a_head]
    assert [row["pull_request_number"] for row in _rows_of(dbs["alpha"], a_tid)] == [None]  # no receipt
    if then == "pause":
        kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    else:
        _admission(root)  # switched off: the setting names no repository
    for _ in range(2):
        _tick(kb, host, dbs["beta"], "beta")
    [a_entry] = [e for e in _ledger(root) if e["board"] == "alpha"]
    assert a_entry["operation"].endswith(f":{a_head}::adopted") and _pull_of(host, a_tid) == min(host.pulls)
    if (reply, then) == ("unreadable_follow_up", "disable"):  # A's row still to adopt it: A keeps the slot, draining
        assert _pull_of(host, b_tid) is None and [e["head"] for e in host.of("ci_start")] == [a_head]
        assert a_entry["state"] == "active"
    else:  # c5f91ead: the pause, or A's row parked by its refusal, parks A; B goes on
        assert a_entry["state"] == "parked" and _pull_of(host, b_tid) is not None and len(host.pulls) == 2
        assert [e["head"] for e in host.of("ci_start")] == [a_head, b_head]


def test_expired_claim_is_not_taken_over_while_its_effect_is_issued(exact, host, monkeypatch, tmp_path):
    """910cd15a: two dispatcher passes of A's board, each on its own connections. The other pass has made its
    selection and stands before its claim; the first, inside the repository guard, has checked its claim and is
    issuing its push when its lease runs out. The other pass's takeover is serialized with the issuance under the same
    guard, so it takes nothing while the push is in flight: the row still names the issuer when the push runs, the head
    is pushed once and at most one pull request exists."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_github as transport

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs = facts["kb"], facts["dbs"]
    a_tid, a_head = facts["a"]
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    listed, issuing, seen = threading.Event(), threading.Event(), {}
    real_rows, real_push = admission.waiting_rows, transport.GitHubTransport.push

    def waiting_rows(db_path):  # the other pass stops between its selection and its claim
        skipped = real_rows(db_path)
        if threading.current_thread() is other:
            listed.set()
            assert issuing.wait(WAIT)
        return skipped

    def push(self, *args, **kwargs):
        if threading.current_thread() is not other and not seen:
            [row] = _rows_of(dbs["alpha"], a_tid)
            seen["issuer"] = row["publish_lease"]
            _raw(dbs["alpha"], "UPDATE kanban_deliveries SET publish_lease_until = 0 WHERE id = ?", row["id"])
            issuing.set()
            other.join(WAIT)
            seen["at_push"] = _rows_of(dbs["alpha"], a_tid)[0]["publish_lease"]
        return real_push(self, *args, **kwargs)
    monkeypatch.setattr(admission, "waiting_rows", waiting_rows)
    monkeypatch.setattr(transport.GitHubTransport, "push", push)
    other = threading.Thread(target=kd.publish_step, args=(dbs["alpha"],))
    other.start()
    assert listed.wait(WAIT)
    _tick(kb, host, dbs["alpha"], "alpha")
    other.join(WAIT)
    assert seen["issuer"] is not None and seen["at_push"] == seen["issuer"]
    assert _pushes(host, f"delivery/{a_tid}") == [a_head] and len(host.pulls) <= 1


@pytest.mark.parametrize("during", ["pause", "deadline"])
def test_last_pull_request_read_does_not_spend_a_pause_or_an_expired_generation(exact, host, monkeypatch, during):
    """5b6391f0: the merge guard's last authoritative checks (pause, approval, activation, deadline) run after its
    caller's last read of the pull request, right before the intent: a pause or an expiry during that read sends no
    merge, on that pass or the next."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number = _green_and_reviewed(kb, host, db, "default", tid, head)
    real, fired = admission.guard, []

    def guard(*args, check=None, **kwargs):
        if (args[2] if len(args) > 2 else kwargs.get("kind")) != "merge" or check is None:
            return real(*args, check=check, **kwargs)

        def last_read():  # the caller's last read; the pause or the expiry lands while it runs
            check()
            fired.append(during)
            if during == "pause":
                kb.write_board_metadata("default", dispatch_paused_by_owner=True)
            else:
                _set_ledger("UPDATE admission SET progress_until = 0")
        return real(*args, check=last_read, **kwargs)
    monkeypatch.setattr(admission, "guard", guard)
    for _ in range(2):
        _tick(kb, host, db, "default")
    assert fired and host.of("merge_request", number) == []


def test_no_clean_successor_write_after_the_deadline(exact, host, monkeypatch, tmp_path):
    """5b6391f0: the holder's generation runs out after its clean successor was selected. The original generation's
    deadline and claim are checked under the guard before it is advanced for the successor, so it is not renewed:
    nothing of the successor is pushed, no CI starts on it, and the holder is parked for its deadline."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    _return_used(root)
    host.pass_ci(head)
    _move_main(_outside(tmp_path, gh["bare"]))
    real, fired = admission.admit, []

    def admit(*args, **kwargs):
        if kwargs.get("continues") and not fired:
            fired.append(True)
            _set_ledger("UPDATE admission SET progress_until = 0")  # the generation runs out after the selection
        return real(*args, **kwargs)
    monkeypatch.setattr(admission, "admit", admit)
    for _ in range(3):
        _tick(kb, host, db, "default")
    assert fired
    assert [e["head"] for e in host.of("ci_start")] == [head] and _pushes(host, f"delivery/{tid}") == [head]
    assert [(e["state"], e["reason"]) for e in _ledger(root)] == [("parked", "progress_deadline")]


def test_park_holds_a_ready_review_of_the_parked_generation(exact, host, monkeypatch, tmp_path):
    """51ec9950: A has green CI and one review card, ready and not yet launched, when B's board's pass parks A for its
    deadline and publishes B. A's next pass launches no review of the parked generation."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card, ready and not yet launched
    assert _review_cards(kb, dbs["alpha"], a_head) and host.of("review_start") == []
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE board = 'alpha'")
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "progress_deadline"), ("beta", "active", "granted")]
    assert _pull_of(host, b_tid) is not None
    _tick(kb, host, dbs["alpha"], "alpha")
    assert host.of("review_start", a_number) == []


def test_request_for_changes_parks_without_waiting_for_the_deadline(exact, host, monkeypatch, tmp_path):
    """08550e72: A's independent review requests changes and A's board records the return (its receipt and the
    builder's continuation). The next pass of B's board parks A at once with the typed reason review_returned, without
    waiting for the deadline, and B gets the slot."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card
    for started in _launch_reviews(kb, host, dbs["alpha"], "alpha", a_number, a_head):
        with host._lock:  # the reviewer requests changes on the host, then finishes its card's run
            listed = host.reviews.setdefault(a_number, [])
            listed.append({"id": 700 + len(listed), "state": "CHANGES_REQUESTED", "commit_id": a_head,
                           "user": {"login": BOT, "type": "Bot"}, "body": f"Review card {started['card']} \r\nnot yet"})
        conn = kb.connect(db_path=dbs["alpha"])
        try:
            assert kb.complete_task(conn, started["card"], summary="changes requested",
                                    expected_run_id=started["run_id"])
        finally:
            conn.close()
    _tick(kb, host, dbs["alpha"], "alpha")  # the return is recorded
    assert [payload["code"] for kind, payload in _events(kb, a_tid, dbs["alpha"])
            if kind == "delivery_review_waiting"] == ["review_returned"]
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "review_returned"), ("beta", "active", "granted")]
    assert _pull_of(host, b_tid) is not None


@pytest.mark.parametrize("holder", ["ticking", "stopped"])
def test_accepted_merge_after_a_sender_stop_settles_read_only(exact, host, monkeypatch, tmp_path, holder):
    """75af8d50: the host accepted A's merge and the sender stopped before it read the answer. Whether A's board passes
    again (the control) or cannot dispatch at all (strict activation, its owner paused it), B's board's passes settle A
    read-only from the host's exact outcome: one merge request and one recorded merge of A's head, A done, B granted
    and published; nothing is sent again."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_github as transport

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _green_and_reviewed(kb, host, dbs["alpha"], "alpha", a_tid, a_head)

    def exchange(method, target, authorization, payload=None):
        answer = host.exchange(method, target, authorization, payload)
        if (method, urlsplit(target).path) == ("PUT", f"{PULLS}/{a_number}/merge"):
            raise _Stop()  # the host merged; the sender stops before it reads the answer
        return answer
    monkeypatch.setattr(transport, "_exchange", exchange)
    with pytest.raises(_Stop):
        _tick(kb, host, dbs["alpha"], "alpha")
    monkeypatch.setattr(transport, "_exchange", host.exchange)
    assert [e["head"] for e in host.of("merged", a_number)] == [a_head]
    if holder == "stopped":
        monkeypatch.setattr(admission, "_activation_required", lambda: True)
        kb.write_board_metadata("beta", dispatch_enabled=True)
        kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    else:
        for _ in range(2):
            _tick(kb, host, dbs["alpha"], "alpha")
    for _ in range(3):
        _tick(kb, host, dbs["beta"], "beta")
    assert [e["head"] for e in host.of("merge_request", a_number)] == [a_head]
    assert _rows_of(dbs["alpha"], a_tid)[-1]["pull_request_state"] == "merged"
    assert [kind for kind, _ in _events(kb, a_tid, dbs["alpha"])].count("delivery_merged") == 1
    held, granted = _ledger(root)
    assert (held["board"], held["state"], held["reason"]) == ("alpha", "done", "merged")
    assert (granted["board"], granted["state"]) == ("beta", "active")  # granted, then on to its own work
    assert _pull_of(host, b_tid) is not None


def test_rollback_never_records_a_merge_of_another_head(exact, host, monkeypatch, tmp_path):
    """1aa62854: the admitted merge of H was possibly sent (no answer) and the row is unknown; then the setting is
    switched off and the host shows the pull request merged at another head. The attempt's exact-head proof is sticky
    across the switch: no merge is recorded, the row stays unknown and the slot stays in reconciliation."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number = _green_and_reviewed(kb, host, db, "default", tid, head)

    def exchange(method, target, authorization, payload=None):
        if (method, urlsplit(target).path) == ("PUT", f"{PULLS}/{number}/merge"):
            host.record("merge_request", number=number, head=payload["sha"])
            raise transport.GitHubTransportError("network_error")  # sent, never answered
        return host.exchange(method, target, authorization, payload)
    monkeypatch.setattr(transport, "_exchange", exchange)
    for _ in range(2):
        _tick(kb, host, db, "default")
    assert _rows_of(db, tid)[-1]["pull_request_state"] == "auto_merge_unknown"
    assert [e["state"] for e in _ledger(root)] == ["reconciling"]
    monkeypatch.setattr(transport, "_exchange", host.exchange)
    _setting(root, "false")  # rolled back: delivery on, exact base and admission off
    other = tmp_path / "other-head"
    _git(tmp_path, "clone", "-q", "-b", f"delivery/{tid}", str(gh["bare"]), str(other))
    (other / "other.md").write_text("another head\n", encoding="utf-8")
    _git(other, "add", "other.md")
    _git(other, "commit", "-q", "-m", "chore: another head")
    _git(other, "push", "-q", "origin", f"HEAD:delivery/{tid}")
    moved = _git(other, "rev-parse", "HEAD")
    assert host._merge(number, moved)[0] == 200
    for _ in range(2):
        _tick(kb, host, db, "default")
    assert "delivery_merged" not in [kind for kind, _ in _events(kb, tid, db)]
    assert _rows_of(db, tid)[-1]["pull_request_state"] == "auto_merge_unknown"
    assert [e["state"] for e in _ledger(root)] == ["reconciling"]
    assert [e["head"] for e in host.of("merge_request", number)] == [head, moved]


def test_cutover_keeps_a_pre_pilot_pull_request_through_its_clean_update(exact, host, monkeypatch, tmp_path):
    """c8c7c371: a delivery published before admission was switched on is in flight when main moves; its row becomes
    the clean update's predecessor (updated) while its pull request stays open. The cutover tracks it by its logical
    delivery and pull request across that row change: nothing of the second delivery is granted, pushed or run."""
    kb, root, repo, gh = exact
    _setting(root, "true")
    db = root / "kanban.db"
    first, first_head = _approved(kb, repo, "first")
    _registered(db, first, repo)
    _tick(kb, host, db, "default")
    number = _pull_of(host, first)
    assert number is not None
    _admission(root, REPO)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    _move_main(_outside(tmp_path, gh["bare"]))
    host.pass_ci(first_head)
    for _ in range(3):
        _tick(kb, host, db, "default")
    assert "updated" in [row["pull_request_state"] for row in _rows_of(db, first)]
    assert host.pulls[number]["state"] == "open" and _pull_of(host, second) is None
    assert {e["number"] for e in host.of("ci_start")} == {number}
    assert [e["state"] for e in _ledger(root)] in ([], ["queued"])


def test_reactivated_board_resumes_at_the_tail(exact, host, monkeypatch, tmp_path):
    """b6af0b88: under strict activation the holder's board is made inactive: the holder parks (board_inactive) and B
    runs; once the board is active again, the parked delivery re-enters at the tail."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, _), (b_tid, _) = facts["a"], facts["b"]
    monkeypatch.setattr(admission, "_activation_required", lambda: True)
    for name in ("alpha", "beta"):
        kb.write_board_metadata(name, dispatch_enabled=True)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _pull_of(host, a_tid) is not None
    kb.write_board_metadata("alpha", dispatch_enabled=False)
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "board_inactive"), ("beta", "active", "granted")]
    assert _pull_of(host, b_tid) is not None
    kb.write_board_metadata("alpha", dispatch_enabled=True)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("beta", "active", "granted"), ("alpha", "queued", "resumed")]


def test_fresh_approval_of_the_unpublished_holder_reenters_at_the_tail(exact, host, monkeypatch, tmp_path):
    """b6af0b88: A holds the slot unpublished (granted on B's board's pass); its owner reopens it and it is approved
    again, before any pass of A's board. The new approval supersedes the old episode: the old generation is fenced,
    the new episode is appended at the tail, and B gets the slot."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, _), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["beta"], "beta")
    [held, _] = _ledger(root)
    assert (held["board"], held["state"]) == ("alpha", "active") and _pull_of(host, a_tid) is None
    conn = kb.connect(board="alpha")
    try:  # the owner sends A back, its builder hands it in again without a new commit, its reviewer approves again
        assert kb.cas_transition_task(
            conn, a_tid, expected_status="done", expected_revision=kb.task_event_revision(conn, a_tid),
            to_status="ready", event_kind="owner_move", event_payload={"to": "ready"})["moved"] is True
        assert kb.assign_task(conn, a_tid, IMPLEMENTER)
        run = kb.claim_task(conn, a_tid, claimer=f"{IMPLEMENTER}:1")
        assert kb.complete_task(conn, a_tid, summary="reworked", expected_run_id=run.current_run_id)
        assert _approve(kb, conn, a_tid) is True
    finally:
        conn.close()
    _tick(kb, host, dbs["beta"], "beta")
    entries = [e for e in _ledger(root) if e["state"] != "done"]
    assert [(e["board"], e["state"]) for e in entries] == [("beta", "active"), ("alpha", "queued")]
    assert entries[1]["approval_run_id"] != held["approval_run_id"]
    assert _pull_of(host, b_tid) is not None and _pull_of(host, a_tid) is None
    with pytest.raises(admission.Waiting):
        with admission.guard(dbs["alpha"], dict(held, repository=REPO.lower())):
            pass


def test_a_failed_pilot_ledger_does_not_stop_a_repository_that_never_enrolled(exact, host):
    """6eeb5134: the setting enrolls only another repository, and the ledger cannot be read (invalid bytes in place of
    the file: the tests run as root, so a file without read permission cannot be made). This repository never took
    part, so its delivery publishes on today's path."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root, "other/pilot")
    admission.ledger_path().parent.mkdir(parents=True, exist_ok=True)
    admission.ledger_path().write_bytes(b"not a ledger\x00\xff" * 64)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    assert _pull_of(host, tid) is not None and [e["head"] for e in host.of("ci_start")] == [head]


def test_a_broken_ledger_still_refuses_a_repository_that_took_part(exact, host):
    """6eeb5134, the other side: a repository that took part (its first delivery was admitted), switched off since,
    with its ledger unreadable (invalid bytes in place of the file): its retained or unknown work is not given up, so
    nothing more of it publishes."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, first, head, entry = _solo(kb, host, root, repo)
    _admission(root)
    admission.ledger_path().write_bytes(b"not a ledger\x00\xff" * 64)
    second, _ = _approved(kb, repo, "second")
    _registered(db, second, repo)
    _tick(kb, host, db, "default")
    assert _pull_of(host, second) is None and [e["head"] for e in host.of("ci_start")] == [head]


def _preparation_alone(monkeypatch) -> None:
    """Preparation alone, the mode the facts replay beside today's and admission's and that no setting provides (an
    owner decision): with the setting on, nothing is settled, registered, granted or skipped; each publication is
    admitted to a slot of its own, so it is prepared on main, and each guard only runs its caller's check."""
    from hermes_cli import kanban_delivery_admission as admission

    @contextlib.contextmanager
    def guard(db_path, slot, kind=None, candidate=None, base=None, check=None):
        if check is not None:
            check()
        yield

    def admit(db_path, record, repository, continues):
        return {"id": None, "repository": admission.canonical(repository), "board": None, "generation": 0,
                "delivery_id": record["id"], "approval_run_id": None, "state": "active"}
    for name, value in (("waiting_rows", lambda db_path: []), ("settle", lambda repository: None),
                        ("holder_of", lambda *args, **kwargs: None), ("admit", admit), ("guard", guard)):
        monkeypatch.setattr(admission, name, value)


def _rounds(kb, host: Host, facts: dict, order: tuple) -> dict:
    """The schedule, the same in every mode: rounds of dispatcher passes on both boards in ``order``. After each round
    the host passes every CI run in progress and the reviewer answers each review it was told began: A's at once, B's
    only once A's merge is on the host, so in the baseline A merges after B's first review started. Returns the round
    each milestone of each delivery was first seen in (both were approved before round 1)."""
    dbs, root = facts["dbs"], facts["root"]
    deliveries = {"A": (facts["a"][0], "alpha"), "B": (facts["b"][0], "beta")}
    marks, answered = {key: {} for key in deliveries}, set()
    for round_ in range(1, 41):
        for name in order:
            _tick(kb, host, dbs[name], name)
        with host._lock:
            host.sync()
            for run in [run for run in host.runs if run["status"] == "in_progress"]:
                host.pass_ci(run["head"])
        numbers = {key: _pull_of(host, tid) for key, (tid, _) in deliveries.items()}
        a_merged = numbers["A"] is not None and bool(host.of("merged", numbers["A"]))
        for start in host.of("review_start"):
            key = "A" if start["number"] == numbers["A"] else "B"
            if start["card"] in answered or key == "B" and not a_merged:
                continue
            answered.add(start["card"])
            _finish_reviews(kb, host, dbs[deliveries[key][1]], start["number"], start["head"], [start])
        ledger = root / "kanban" / "delivery-admission.db"
        entries = {e["board"]: e for e in _ledger(root)} if ledger.is_file() else {}
        for key, (tid, board) in deliveries.items():
            if numbers[key] is not None:
                marks[key].setdefault("published", round_)
            if board in entries:
                marks[key].setdefault("enqueued", round_)
                if entries[board]["state"] in ("active", "reconciling", "done"):
                    marks[key].setdefault("granted", round_)
                if entries[board]["state"] == "parked":  # parked time stays out of the merged sample (facts 23)
                    marks[key].setdefault("parked", round_)
            if "delivery_merged" in [kind for kind, _ in _events(kb, tid, dbs[board])]:
                marks[key].setdefault("merged", round_)
        if all("merged" in mark for mark in marks.values()):
            return marks
    raise AssertionError(f"not both merged within the horizon: {marks}")


def _latency(marks: dict, admitted: bool) -> dict:
    """Count, median and p95 (nearest rank), in rounds, over the merged deliveries of one replay: original approval to
    confirmed merge, eligible enqueue to grant (today's path and preparation alone have no queue: a delivery is
    granted when it is first published) and first admission to confirmed merge."""
    samples = {"approval_to_merge": [], "enqueue_to_grant": [], "admission_to_merge": []}
    for mark in marks.values():
        enqueued, granted = (mark["enqueued"], mark["granted"]) if admitted else (1, mark["published"])
        samples["approval_to_merge"].append(mark["merged"])
        samples["enqueue_to_grant"].append(granted - enqueued)
        samples["admission_to_merge"].append(mark["merged"] - granted)
    return {name: (len(values), statistics.median(values), sorted(values)[math.ceil(0.95 * len(values)) - 1])
            for name, values in samples.items()}


# (mode, first board) -> {metric: (count, median, p95)}, in rounds of the schedule above, as measured on this tree:
# today's path and preparation alone: A merges in round 5 and B in round 9, both first published in round 1, in either
# order (preparation alone prepares B's first publication on the main it finds, which A's merge has not moved yet).
# Admission (7df271f5): A is enqueued, granted and published in round 1 and merges in round 5, in either order; B is
# enqueued in round 1 and granted in round 5, when A's merge is confirmed, then published in round 6 and merged in
# round 10 with alpha ticking first, or published in round 7 and merged in round 11 with beta first (beta's pass of
# each round then runs before the alpha pass that confirmed A's merge).
_TODAY = {"approval_to_merge": (2, 7, 9), "enqueue_to_grant": (2, 0, 0), "admission_to_merge": (2, 6, 8)}
_LATENCY = {(mode, first): _TODAY for mode in ("current", "preparation") for first in ("alpha", "beta")}
_LATENCY["admission", "alpha"] = {"approval_to_merge": (2, 7.5, 10), "enqueue_to_grant": (2, 2, 4),
                                  "admission_to_merge": (2, 4.5, 5)}
_LATENCY["admission", "beta"] = {"approval_to_merge": (2, 8, 11), "enqueue_to_grant": (2, 2, 4),
                                 "admission_to_merge": (2, 5, 6)}


@pytest.mark.parametrize("order", [("alpha", "beta"), ("beta", "alpha")], ids=["alpha_first", "beta_first"])
@pytest.mark.parametrize("mode", ["current", "preparation", "admission"])
def test_one_schedule_in_three_modes_counts_starts_and_latency(exact, host, monkeypatch, tmp_path, mode, order):
    """7df271f5: the same schedule replayed under today's behaviour, preparation alone and admission with preparation,
    in both tick orders, counted from the host's own log: CI starts by run ID and attempt, security review starts by
    card and run on their candidate, merge requests and merges by head; then count, median and p95 of the latencies.
    Today's path and preparation alone repeat B's CI run and review once, on B's clean update after A's merge;
    admission with preparation starts each once, B's on its candidate prepared on A's merge."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    if mode == "current":
        _admission(facts["root"])  # today's behaviour: the setting names no repository
    elif mode == "preparation":
        _preparation_alone(monkeypatch)
    marks = _rounds(facts["kb"], host, facts, order)
    a_number, b_number = _pull_of(host, a_tid), _pull_of(host, b_tid)
    [a_merged], [b_merged] = host.of("merged", a_number), host.of("merged", b_number)
    b_final = b_merged["head"]
    assert _git(facts["bare"], "rev-list", "--parents", "-n", "1", b_final).split() == [
        b_final, b_head, a_merged["merge_commit"]]
    runs = {number: [(e["run_id"], e["attempt"], e["head"]) for e in host.of("ci_start", number)]
            for number in (a_number, b_number)}
    reviews = {number: [(e["card"], e["run_id"], e["head"]) for e in host.of("review_start", number)]
               for number in (a_number, b_number)}
    b_heads = [b_final] if mode == "admission" else [b_head, b_final]
    assert [head for _, _, head in runs[a_number]] == [a_head] and [head for _, _, head in runs[b_number]] == b_heads
    assert {attempt for _, attempt, _ in runs[a_number] + runs[b_number]} == {1}
    assert len({run for run, _, _ in runs[a_number] + runs[b_number]}) == len(runs[a_number] + runs[b_number])
    assert [head for _, _, head in reviews[a_number]] == [a_head]
    assert [head for _, _, head in reviews[b_number]] == b_heads
    assert len({(card, run) for card, run, _ in reviews[a_number] + reviews[b_number]}) == 1 + len(b_heads)
    assert [e["head"] for e in host.of("merge_request", a_number)] == [a_head]
    assert [e["head"] for e in host.of("merge_request", b_number)] == [b_final]
    if mode == "admission":  # nothing of B starts before A's merge
        assert all(host.log.index(e) > host.log.index(a_merged) for e in host.of("ci_start", b_number))
    else:  # the baseline: A merges after B's first review started
        assert host.log.index(host.of("review_start", b_number)[0]) < host.log.index(a_merged)
    if mode == "admission":
        # Parking, stop and recovery receipts (facts 14, 15, 23): no delivery parked in the replay, so the merged
        # sample holds no parked time; each slot was released once, as done on its own confirmed merge, in FIFO order;
        # each entry's last operation is the answered merge of its generation at the merged head, so no possibly sent
        # merge is left for a restart to reconcile; each board took in its merge once.
        assert all("parked" not in mark for mark in marks.values())
        ledger = _ledger(facts["root"])
        assert [(e["board"], e["state"], e["reason"]) for e in ledger] == [
            ("alpha", "done", "merged"), ("beta", "done", "merged")]
        for entry, merged in zip(ledger, (a_merged, b_merged)):
            kind, generation, candidate, _, answer = entry["operation"].split(":")
            assert (kind, int(generation), candidate, answer) == ("merge", entry["generation"], merged["head"],
                                                                  "answered")
        for tid, board in ((a_tid, "alpha"), (b_tid, "beta")):
            assert [kind for kind, _ in _events(facts["kb"], tid, facts["dbs"][board])].count("delivery_merged") == 1
        # Measured relationships to today's path on the same schedule: every delivery is in the merged sample; B
        # waits for exactly A's slot time and is granted in the round A's merge is confirmed; from its grant, each
        # delivery merges sooner than from its first publication today (no repeated CI or review); the serialization
        # adds at most two rounds to the p95 time from approval to merge here (the tolerated value is the Founder's).
        latency = _latency(marks, True)
        assert {count for count, _, _ in latency.values()} == {_TODAY["approval_to_merge"][0]}
        assert marks["B"]["granted"] == marks["A"]["merged"]
        assert latency["enqueue_to_grant"][2] == marks["A"]["merged"] - marks["A"]["granted"]
        assert all(mine < today for mine, today in zip(latency["admission_to_merge"][1:],
                                                       _TODAY["admission_to_merge"][1:]))
        assert latency["approval_to_merge"][2] <= _TODAY["approval_to_merge"][2] + 2
    assert _latency(marks, mode == "admission") == _LATENCY[mode, order[0]]
    assert not host.unhandled


# --- the fifth build: the reads it adds, under the worker's environment, and their boundary cases ---------------

def test_the_new_reads_hold_under_the_workers_environment(exact, host, monkeypatch, tmp_path):
    """Under the worker's exact environment (its own board and file pinned, its card set, a profile home under the
    root), the reads this build adds reach the root's registry, ledger and guard files: a lease is not taken over while
    the repository's guard is held elsewhere (910cd15a); the holder whose board is made inactive under strict
    activation is parked from the other board's pass with its ready review held (b6af0b88, 51ec9950); a pause landing
    during the next holder's last read before its push spends nothing (5b6391f0); the reactivated delivery re-enters
    at the tail. The worker's pins and board set are unchanged and nothing of admission is made under its profile."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    pins = {key: os.environ[key] for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                             "HERMES_HOME")}
    boards = sorted(path.name for path in (root / "kanban" / "boards").iterdir())
    monkeypatch.setattr(admission, "_activation_required", lambda: True)
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    for name in ("alpha", "beta"):
        kb.write_board_metadata(name, dispatch_enabled=True)
    with _guard_held_elsewhere(REPO.lower()):  # an effect of the repository is issued elsewhere
        assert kd._take_lease(dbs["alpha"]) is None
    assert [row["publish_lease"] for row in _rows_of(dbs["alpha"], a_tid)] == [None]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card, ready and not yet launched
    cards = [card["id"] for card in _review_cards(kb, dbs["alpha"], a_head)]
    assert a_number is not None and cards and host.of("review_start") == []
    real, fired = admission.guard, []

    def guard(*args, check=None, **kwargs):
        slot, kind = args[1], (args[2] if len(args) > 2 else kwargs.get("kind"))
        if kind != "push" or slot is None or slot["board"] != "beta" or check is None or fired:
            return real(*args, check=check, **kwargs)

        def last_read():  # B's board is paused while its last read before the push runs
            check()
            fired.append(True)
            kb.write_board_metadata("beta", dispatch_paused_by_owner=True)
        return real(*args, check=last_read, **kwargs)
    monkeypatch.setattr(admission, "guard", guard)
    kb.write_board_metadata("alpha", dispatch_enabled=False)
    _tick(kb, host, dbs["beta"], "beta")
    entries = _ledger(root)
    assert [(e["board"], e["state"], e["reason"]) for e in entries] == [
        ("alpha", "parked", "board_inactive"), ("beta", "active", "granted")]
    assert fired and entries[1]["operation"] is None and _pushes(host, f"delivery/{b_tid}") == []
    assert [card["status"] for card in _review_cards(kb, dbs["alpha"], a_head)] == ["blocked"] * len(cards)
    kb.write_board_metadata("beta", dispatch_paused_by_owner=False)
    _tick(kb, host, dbs["beta"], "beta")
    assert _pushes(host, f"delivery/{b_tid}") == [b_head] and _pull_of(host, b_tid) is not None
    kb.write_board_metadata("alpha", dispatch_enabled=True)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("beta", "active", "granted"), ("alpha", "queued", "resumed")]
    assert host.of("review_start", a_number) == [] and [e["head"] for e in host.of("ci_start")] == [a_head, b_head]
    # c5f91ead: from the worker's environment, beta's pass reads back B's review intent, its cards through the root's
    # registry (no card of its head: not issued); the host's own log shows the read-back issued nothing.
    [b_entry] = [e for e in _ledger(root) if e["board"] == "beta"]
    _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", f"review:{b_entry['generation']}:{b_head}::sent",
                b_entry["id"])
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["operation"]) for e in _ledger(root) if e["board"] == "beta"] == [
        ("beta", "active", f"review:{b_entry['generation']}:{b_head}::unissued")]
    assert [e["head"] for e in host.of("ci_start")] == [a_head, b_head] and host.of("review_start") == []
    assert _pushes(host, f"delivery/{b_tid}") == [b_head] and len(host.pulls) == 2 and not host.unhandled
    assert {key: os.environ[key] for key in pins} == pins
    assert Path(kb.kanban_db_path()) == facts["worker"]["own_db"]
    assert admission.ledger_path() == root / "kanban" / "delivery-admission.db"
    assert admission._guard_path(REPO.lower()).parent == root / "kanban" / "admission-locks"
    assert not (facts["worker"]["profile_home"] / "kanban").exists()
    assert sorted(path.name for path in (root / "kanban" / "boards").iterdir()) == boards


# --- review 4553: one test per finding, named after the reviewer's dispatcher probe --------------------------------
# Real dispatcher passes on the temporary boards, local Git and the bare remote; the host's own log is the count.

import time  # noqa: E402


def test_audit_expired_claim_cannot_issue_push(exact, host, monkeypatch, tmp_path):
    """a8216492: the admitted delivery's publish lease runs out while its last read of main before the push runs (the
    read after its lease check, under the repository operation guard), its progress deadline still ahead. The lease is
    checked again after that read, right before the intent: nothing is pushed or created and no CI starts on that pass,
    no intent is recorded, and the next pass's own claim publishes the head once."""
    from hermes_cli import kanban_delivery_github as transport

    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    admitted, expired = [], []
    _admitted(monkeypatch, admitted)
    exchanged = transport._exchange

    def exchange(method, target, authorization, payload=None):
        answer = exchanged(method, target, authorization, payload)
        if (method, urlsplit(target).path) == ("GET", MAIN) and admitted and not expired:
            _raw(db, "UPDATE kanban_deliveries SET publish_lease_until = 0 WHERE source_task_id = ?", tid)
            expired.append(_ledger(root)[0]["progress_until"])
        return answer
    monkeypatch.setattr(transport, "_exchange", exchange)
    _tick(kb, host, db, "default")
    assert expired and expired[0] > time.time()  # the claim ran out; the generation's deadline had not
    [entry] = _ledger(root)
    assert (entry["state"], entry["operation"]) == ("active", None)
    assert _pushes(host, f"delivery/{tid}") == [] and host.pulls == {} and host.of("ci_start") == []
    _tick(kb, host, db, "default")
    assert _pushes(host, f"delivery/{tid}") == [head] and [e["head"] for e in host.of("ci_start")] == [head]
    assert len(host.pulls) == 1 and not host.unhandled


@pytest.mark.parametrize("during", ["pause", "deadline"])
def test_audit_no_merge_after_pause_or_deadline_in_final_git_proof(exact, host, monkeypatch, during):
    """9d22969a: under the merge lock, the owner pause or the progress deadline takes effect while the locked Git
    ancestry proof runs, after main's read and before the reservation. The final admission checks run after that proof,
    right before the reservation and the send: no merge request reaches the host, no merge is reserved on the board and
    no send intent is recorded, on that pass or the next."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number = _green_and_reviewed(kb, host, db, "default", tid, head)
    locked, fired = [], []
    real_lock, real_proof = kd._merge_lock_path, kd.base_allows_merge

    def lock_path(repository):  # the arm takes the repository's merge lock
        locked.append(repository)
        return real_lock(repository)

    def proof(workdir, reviewed_base, main, candidate):  # the locked Git proof; the pause or expiry lands in it
        answer = real_proof(workdir, reviewed_base, main, candidate)
        if locked and not fired:
            fired.append(during)
            if during == "pause":
                kb.write_board_metadata("default", dispatch_paused_by_owner=True)
            else:
                _return_used(root)
                _set_ledger("UPDATE admission SET progress_until = 0")
        return answer
    monkeypatch.setattr(kd, "_merge_lock_path", lock_path)
    monkeypatch.setattr(kd, "base_allows_merge", proof)
    for _ in range(2):
        _tick(kb, host, db, "default")
    assert fired and host.of("merge_request", number) == [] and host.of("merged") == []
    [row] = _rows_of(db, tid)
    assert row["pull_request_state"] not in ("auto_merge_pending", "auto_merge_armed", "auto_merge_unknown", "merged")
    assert not [kind for kind, _ in _events(kb, tid, db) if kind.startswith("delivery_auto_merge")]
    [now] = _ledger(root)
    assert not (now["operation"] or "").startswith("merge:")
    if during == "deadline":  # the next pass parks the expired generation; nothing of it is sent
        assert (now["state"], now["reason"]) == ("parked", "progress_deadline")


def test_audit_successor_cannot_renew_while_read_crosses_deadline(exact, host, monkeypatch, tmp_path):
    """022662338f: the holder's generation is still inside its deadline when its clean successor's admission starts,
    and the read of the predecessor's board row crosses that deadline. The clock, the generation, the approval and the
    original deadline are read again after that read, at the compare-and-swap: the expired generation is neither
    advanced nor renewed, nothing of the successor is pushed, no CI starts on it, and the holder parks for its
    deadline."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    _return_used(root)
    host.pass_ci(head)
    _move_main(_outside(tmp_path, gh["bare"]))
    real_admit, real_row, crossed, inside = admission.admit, admission._row, [], []

    def admit(*args, **kwargs):
        if not kwargs.get("continues") or crossed:
            return real_admit(*args, **kwargs)
        crossed.append(int(time.time()) + 2)  # still ahead when the successor's admission starts
        _set_ledger("UPDATE admission SET progress_until = ?", crossed[0])
        inside.append(True)
        try:
            return real_admit(*args, **kwargs)
        finally:
            inside.clear()

    def row(board, delivery_id):  # the predecessor read: it returns only after the original deadline has passed
        found = real_row(board, delivery_id)
        while inside and time.time() < crossed[0] + 0.2:
            time.sleep(0.05)
        return found
    monkeypatch.setattr(admission, "admit", admit)
    monkeypatch.setattr(admission, "_row", row)
    for _ in range(3):
        _tick(kb, host, db, "default")
    assert crossed and time.time() > crossed[0]
    assert [e["head"] for e in host.of("ci_start")] == [head] and _pushes(host, f"delivery/{tid}") == [head]
    # not advanced to the successor: the same delivery, its generation fenced once, by the park
    assert [(e["state"], e["reason"], e["generation"], e["delivery_id"]) for e in _ledger(root)] == [
        ("parked", "progress_deadline", entry["generation"] + 1, entry["delivery_id"])]


@pytest.mark.parametrize("switch", ["exact_base_off", "admission_off"])
def test_audit_paused_sender_settles_exact_merge_after_switch(exact, host, monkeypatch, tmp_path, switch):
    """8bf16964: the host accepted A's exact merge, the sender stopped before it read the answer, and A's board is
    paused by its owner, so it does not tick again. Then exact base alone is switched off, delivery still on (the
    control: admission alone is switched off, exact base still on). Whether A's board can tick is read apart from
    whether new writes are enabled: B's board's passes settle A read-only from the host's exact outcome at A's head:
    one merge request, one recorded merge, A done and the repository no longer held; nothing is sent again."""
    from hermes_cli import kanban_delivery_github as transport

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _green_and_reviewed(kb, host, dbs["alpha"], "alpha", a_tid, a_head)

    def exchange(method, target, authorization, payload=None):
        answer = host.exchange(method, target, authorization, payload)
        if (method, urlsplit(target).path) == ("PUT", f"{PULLS}/{a_number}/merge"):
            raise _Stop()  # the host merged; the sender stops before it reads the answer
        return answer
    monkeypatch.setattr(transport, "_exchange", exchange)
    with pytest.raises(_Stop):
        _tick(kb, host, dbs["alpha"], "alpha")
    monkeypatch.setattr(transport, "_exchange", host.exchange)
    assert [e["head"] for e in host.of("merged", a_number)] == [a_head]
    assert _rows_of(dbs["alpha"], a_tid)[-1]["pull_request_state"] == "auto_merge_pending"
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)  # the sender's board does not tick again
    if switch == "exact_base_off":  # delivery on and the admission setting as it was; exact base off
        (root / "config.yaml").write_text("kanban:\n  delivery:\n    enabled: true\n    exact_base: false\n"
                                          f'    admission:\n      "{REPO}": true\n', encoding="utf-8")
    else:
        _admission(root)  # admission alone off; exact base still on
    for _ in range(3):
        _tick(kb, host, dbs["beta"], "beta")
    assert [e["head"] for e in host.of("merge_request", a_number)] == [a_head]
    assert _rows_of(dbs["alpha"], a_tid)[-1]["pull_request_state"] == "merged"
    assert [kind for kind, _ in _events(kb, a_tid, dbs["alpha"])].count("delivery_merged") == 1
    held = _ledger(root)[0]
    assert (held["board"], held["state"], held["reason"]) == ("alpha", "done", "merged")
    assert _pull_of(host, b_tid) is not None  # drained: B takes today's path


def test_audit_regranted_review_rechecks_main_before_launch(exact, host, monkeypatch, tmp_path):
    """d699a4ed (b): A has green CI and one review card, ready and not yet launched, when its owner pauses A's board.
    B's pass parks A (board_paused), holds the card and grants B, which merges, so main moves past A's checked main.
    Once the pause is cleared A is granted again; its held card is not released on its old head: A takes the existing
    fresh-evidence path (base_moved on the main read now), no review of A's old head starts, and the card stays held."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card, ready and not yet launched
    [card] = _review_cards(kb, dbs["alpha"], a_head)
    assert host.of("review_start") == []
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    _tick(kb, host, dbs["beta"], "beta")  # parks A, holds its card, grants and publishes B
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "board_paused"), ("beta", "active", "granted")]
    _merged_through(kb, host, dbs["beta"], "beta", b_tid, b_head)
    assert [(e["board"], e["state"]) for e in _ledger(root)] == [("alpha", "parked"), ("beta", "done")]
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=False)
    for _ in range(3):
        _tick(kb, host, dbs["alpha"], "alpha")
    assert [e for e in host.of("review_start", a_number) if e["head"] == a_head] == []
    moved = [payload for kind, payload in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_base_moved"]
    assert moved and moved[0]["head"] == a_head and moved[0]["observed_main"] != facts["base"]
    assert _raw(dbs["alpha"], "SELECT status FROM tasks WHERE id = ?", card["id"])[0]["status"] == "blocked"


def test_audit_regranted_review_is_released_when_its_evidence_holds(exact, host, monkeypatch, tmp_path):
    """d699a4ed, the control: A's card is held while A is parked by its board's pause; B is granted and published, then
    paused before it merges, so main stays A's checked main and A's CI stays green. Once A's pause is cleared A is
    granted again, its held card is released after the reads, and its review starts on A's head."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card, ready and not yet launched
    [card] = _review_cards(kb, dbs["alpha"], a_head)
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    _tick(kb, host, dbs["beta"], "beta")  # parks A, holds its card, grants and publishes B
    assert _pull_of(host, b_tid) is not None and host.of("review_start") == []
    kb.write_board_metadata("beta", dispatch_paused_by_owner=True)
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=False)
    _tick(kb, host, dbs["alpha"], "alpha")  # parks B, resumes A at the tail and grants it: the card is released
    assert [(e["board"], e["state"]) for e in _ledger(root)] == [("beta", "parked"), ("alpha", "active")]
    _tick(kb, host, dbs["alpha"], "alpha")
    assert [(e["head"], e["card"]) for e in host.of("review_start", a_number)] == [(a_head, card["id"])]
    assert not [kind for kind, _ in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_base_moved"]


def _returned_for_changes(kb, host: Host, facts: dict) -> tuple:
    """A is admitted, its CI passes and its independent review requests changes; A's board records the return (its
    receipt and the builder's continuation) and B's board's pass parks A (review_returned) and grants B. Returns A's
    pull request and the continuation card."""
    dbs, (a_tid, a_head) = facts["dbs"], facts["a"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card
    for started in _launch_reviews(kb, host, dbs["alpha"], "alpha", a_number, a_head):
        with host._lock:  # the reviewer requests changes on the host, then finishes its card's run
            listed = host.reviews.setdefault(a_number, [])
            listed.append({"id": 700 + len(listed), "state": "CHANGES_REQUESTED", "commit_id": a_head,
                           "user": {"login": BOT, "type": "Bot"}, "body": f"Review card {started['card']} \r\nnot yet"})
        conn = kb.connect(db_path=dbs["alpha"])
        try:
            assert kb.complete_task(conn, started["card"], summary="changes requested",
                                    expected_run_id=started["run_id"])
        finally:
            conn.close()
    _tick(kb, host, dbs["alpha"], "alpha")  # the return is recorded
    [returned] = [payload for kind, payload in _events(kb, a_tid, dbs["alpha"])
                  if kind == "delivery_review_waiting" and payload["code"] == "review_returned"]
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(facts["root"])] == [
        ("alpha", "parked", "review_returned"), ("beta", "active", "granted")]
    return a_number, returned["rework"]


def test_audit_archived_review_return_uses_existing_release_path(exact, host, monkeypatch, tmp_path):
    """cae211fe (facts 11 and 13): A's review requests changes and A parks (review_returned); A's owner archives the
    continuation and B, a disjoint sibling, merges. A's next passes run the existing return-release proof read-only: A's
    row records the release (base_moved, naming the continuation it spent), and the logical delivery re-enters at the
    tail and is granted again. Nothing is merged at A's old head; A moves on only through its clean update on the
    current main, whose CI starts under the new grant, and no review of it starts before that CI passes."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    a_number, rework = _returned_for_changes(kb, host, facts)
    conn = kb.connect(db_path=dbs["alpha"])
    try:
        assert kb.archive_task(conn, rework) is True  # the owner archives the continuation
    finally:
        conn.close()
    _merged_through(kb, host, dbs["beta"], "beta", b_tid, b_head)
    for _ in range(3):
        _tick(kb, host, dbs["alpha"], "alpha")
    moved = [payload for kind, payload in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_base_moved"]
    assert [(payload["head"], payload.get("released_return")) for payload in moved] == [(a_head, rework)]
    assert {e["board"]: e["state"] for e in _ledger(root)} == {"alpha": "active", "beta": "done"}
    assert [e["board"] for e in _ledger(root)] == ["beta", "alpha"]  # A re-entered at the tail
    [update] = [payload["update_head"] for kind, payload in _events(kb, a_tid, dbs["alpha"])
                if kind == "delivery_updated" and payload.get("clean") is True]
    assert [e["head"] for e in host.of("ci_start", a_number)] == [a_head, update]
    assert host.of("merge_request", a_number) == []
    assert [e["head"] for e in host.of("review_start", a_number)] == [a_head]


import json  # noqa: E402


def test_audit_parked_return_is_released_only_by_its_release_proof(exact, host, monkeypatch, tmp_path):
    """cae211fe, the new reads' negative cases. While A's continuation is open, A's passes run no release proof: no
    release record, A stays parked, nothing is merged. Once it is archived, base_moved records of A's row at H that are
    not the release of that continuation (the arm's own with no released_return, null, another card's id, multibyte and
    NUL text, a payload that is no object, as a previous version or a bad write may store) release nothing, and the
    gate of the read-only proof answers no when the ledger read raises."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    a_number, rework = _returned_for_changes(kb, host, facts)
    _merged_through(kb, host, dbs["beta"], "beta", b_tid, b_head)
    for _ in range(2):
        _tick(kb, host, dbs["alpha"], "alpha")  # the continuation is open: its builder may still work on it
    assert [kind for kind, _ in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_base_moved"] == []
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "review_returned"), ("beta", "done", "merged")]
    assert host.of("merge_request", a_number) == []
    [a_row] = [row for row in _rows_of(dbs["alpha"], a_tid) if row["pull_request_number"] == a_number]
    conn = kb.connect(db_path=dbs["alpha"])
    try:
        assert kb.archive_task(conn, rework) is True
        with kb.write_txn(conn):
            for released in ({}, {"released_return": None}, {"released_return": "t_other"},
                             {"released_return": f"{rework}é\x00"}):
                kb._append_event(conn, a_tid, "delivery_base_moved", {
                    "delivery_id": a_row["id"], "head": a_head, "pull_request_number": a_number, "cards": [],
                    **released})
            conn.execute("INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                         (a_tid, "delivery_base_moved", json.dumps([a_row["id"], a_head, rework]), int(time.time())))
    finally:
        conn.close()
    row = admission._row("alpha", a_row["id"])
    assert (row["review_returned"], row["review_released"]) == (True, False)
    assert admission._released(REPO) == []
    published = dict(a_row, repository=REPO)
    assert admission.parked_return(dbs["alpha"], published, REPO) is True  # the gate opens on the archived episode

    def unreadable(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(admission, "_entries", unreadable)
    assert admission.parked_return(dbs["alpha"], published, REPO) is False


def _prepared_then_paused(kb, host: Host, facts: dict, tmp_path) -> dict:
    """Main moves outside the kernel before A's grant, so A's first pass prepares A's clean update on that main (a row
    of its own, unpublished, its record naming A's slot entry) and leaves A's row updated; then A's owner pauses A's
    board and B's pass parks A (board_paused) and grants B. Returns A's entry and A's prepared update record."""
    dbs, root, a_tid = facts["dbs"], facts["root"], facts["a"][0]
    _move_main(_outside(tmp_path, facts["bare"]))
    _tick(kb, host, dbs["alpha"], "alpha")
    [prepared] = [payload for kind, payload in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_updated"]
    [entry] = [e for e in _ledger(root) if e["board"] == "alpha"]
    assert prepared["clean"] is True and prepared["admission"]["entry"] == entry["id"]
    assert host.pulls == {} and host.of("ci_start") == []
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "board_paused"), ("beta", "active", "granted")]
    return {"entry": _ledger(root)[0], "record": prepared}


def _bindings(kb, db: Path, tid: str, head: str) -> list:
    """The slot binding of each kernel record of ``head`` as a clean update, oldest first."""
    return [payload.get("admission") for kind, payload in _events(kb, tid, db)
            if kind == "delivery_updated" and payload.get("update_head") == head]


@pytest.mark.parametrize("environment", ["dispatcher", "worker"])
def test_audit_prepared_unpublished_delivery_resumes_after_pause(exact, host, monkeypatch, tmp_path, environment):
    """c9680ee3: A's clean update was prepared in A's slot on a main moved outside the kernel and never published when
    A's owner paused A's board; B's pass parked A and granted B, a disjoint sibling, which merged, so main moved again.
    Once the pause is cleared, A's passes recognize the prepared, unpublished delivery: the logical delivery re-enters
    at the tail and is granted again, and A is prepared again on the current main under its new generation before
    anything is published; its one pull request and CI start are of that head. Also under the worker's environment,
    whose pins stay as they were and under whose profile nothing of admission is made."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=environment == "worker")
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    pins = {key: os.environ.get(key) for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                                 "HERMES_HOME")}
    prepared = _prepared_then_paused(kb, host, facts, tmp_path)["record"]
    _tick(kb, host, dbs["beta"], "beta")  # B, prepared on the moved main in its slot, is published
    b_number = _pull_of(host, b_tid)
    [b_start] = host.of("ci_start", b_number)
    _merged_through(kb, host, dbs["beta"], "beta", b_tid, b_start["head"])
    assert [(e["board"], e["state"]) for e in _ledger(root)] == [("alpha", "parked"), ("beta", "done")]
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=False)
    for _ in range(3):
        _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    assert a_number is not None, "A stayed parked after its pause was cleared"
    [start] = [e["head"] for e in host.of("ci_start", a_number)]
    assert start not in (a_head, prepared["update_head"])
    assert _contains(facts["bare"], _remote_head(facts["bare"], "main"), start)  # on the main B's merge made
    assert [(e["board"], e["state"]) for e in _ledger(root)] == [("beta", "done"), ("alpha", "active")]
    held = _ledger(root)[1]
    assert _bindings(kb, dbs["alpha"], a_tid, start)[-1] == {"entry": held["id"], "generation": held["generation"]}
    assert host.of("merge_request", a_number) == [] and not host.unhandled
    assert {key: os.environ.get(key) for key in pins} == pins
    if environment == "worker":
        assert not (facts["worker"]["profile_home"] / "kanban").exists()


def test_audit_prepared_delivery_is_proved_again_under_its_new_generation(exact, host, monkeypatch, tmp_path):
    """c9680ee3, main unchanged: A's clean update was prepared in A's slot and is parked unpublished twice by its board's
    pause, once still at A's own row and once after its slot moved on to the update; B, granted meanwhile, is paused
    before it publishes. Each time A's pause is cleared, A re-enters at the tail and is granted again, and its update is
    proved again on the main read now and recorded under the generation A then holds before anything is published: no
    binding of an earlier generation is published under, and nothing is refused. A's one pull request and CI start are
    of that update."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, _), (b_tid, _) = facts["a"], facts["b"]
    update = _prepared_then_paused(kb, host, facts, tmp_path)["record"]["update_head"]

    def switch(stopped, resumed):  # the owner pauses one board and clears the other's pause; that board ticks
        kb.write_board_metadata(stopped, dispatch_paused_by_owner=True)
        kb.write_board_metadata(resumed, dispatch_paused_by_owner=False)
        _tick(kb, host, dbs[resumed], resumed)

    switch("beta", "alpha")  # parks B; A resumes at its own row and moves on to its update in its slot
    assert host.pulls == {} and [(e["board"], e["state"]) for e in _ledger(root)] == [
        ("beta", "parked"), ("alpha", "active")]
    switch("alpha", "beta")  # parks A at its update, unpublished
    assert host.pulls == {} and ("alpha", "parked", "board_paused") in [
        (e["board"], e["state"], e["reason"]) for e in _ledger(root)]
    switch("beta", "alpha")  # parks B; A resumes at its update
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    assert a_number is not None and [e["head"] for e in host.of("ci_start", a_number)] == [update]
    [held] = [e for e in _ledger(root) if e["board"] == "alpha"]
    generations = [binding["generation"] for binding in _bindings(kb, dbs["alpha"], a_tid, update)]
    assert len(generations) == len(set(generations)) == 3 and generations[-1] == held["generation"]
    assert not [kind for kind, _ in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_refused"]
    assert _pull_of(host, b_tid) is None and not host.unhandled


def test_audit_paused_delivery_resumes_only_on_its_prepared_update(exact, host, monkeypatch, tmp_path):
    """c9680ee3, the new reads' cases. A's prepared update lets A's pause-parked entry re-enter only once the pause is
    cleared, never for a deadline park, and only as the newest kernel record of the head of an unpublished, unrefused row
    of A's source card at A's approval, clean and naming A's row or being it: not for a row refused, published, of
    another approval or moved on, a record not clean (as a previous version's with no clean flag) or naming another row
    (another id, zero, negative, multibyte and NUL text, null). A payload that is no object hides nothing; a board that
    cannot be read or that the registry does not name resumes nothing. The grant proves the update's own row on the
    approval of the head it updates only through that clean record."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs = facts["kb"], facts["dbs"]
    a_tid = facts["a"][0]
    found = _prepared_then_paused(kb, host, facts, tmp_path)
    entry, record = found["entry"], found["record"]

    def resumed():
        return [(parked["id"], reason) for parked, reason in admission._released(REPO.lower())]

    def append(payload):
        conn = kb.connect(db_path=dbs["alpha"])
        try:
            with kb.write_txn(conn):
                kb._append_event(conn, a_tid, "delivery_updated", payload)
        finally:
            conn.close()

    assert resumed() == []  # the pause holds
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=False)
    control = [(entry["id"], "resumed")]
    assert resumed() == control
    [a1, a2] = _rows_of(dbs["alpha"], a_tid)
    for change in ("publish_refusal = 'not_clean_update'", "pull_request_number = 4242", "approval_run_id = -1",
                   "pull_request_state = 'updated'"):
        _raw(dbs["alpha"], f"UPDATE kanban_deliveries SET {change} WHERE id = ?", a2["id"])
        assert resumed() == [], change
        _raw(dbs["alpha"], "UPDATE kanban_deliveries SET publish_refusal = ?, pull_request_number = ?, "
             "approval_run_id = ?, pull_request_state = ? WHERE id = ?", a2["publish_refusal"],
             a2["pull_request_number"], a2["approval_run_id"], a2["pull_request_state"], a2["id"])
    _set_ledger("UPDATE admission SET reason = 'progress_deadline' WHERE id = ?", entry["id"])
    assert resumed() == []  # its clearance waives no expiry
    _set_ledger("UPDATE admission SET reason = 'board_paused' WHERE id = ?", entry["id"])
    assert resumed() == control
    for later in ({**record, "clean": False}, {key: value for key, value in record.items() if key != "clean"},
                  {**record, "delivery_id": a2["id"] + 7}, {**record, "delivery_id": 0},
                  {**record, "delivery_id": -1}, {**record, "delivery_id": f"{a1['id']}é\x00"},
                  {**record, "delivery_id": None}):
        append(later)
        assert resumed() == [], later
        append(record)
        assert resumed() == control
    for junk in ([a1["id"], record["update_head"]], f"{record['update_head']}é\x00", 7):
        _raw(dbs["alpha"], "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
             a_tid, "delivery_updated", json.dumps(junk), int(time.time()))
    assert resumed() == control  # a payload that is no object hides nothing
    row = admission._row("alpha", entry["delivery_id"])
    assert admission._prepared(entry, row) is True

    def unreadable(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patched:
        patched.setattr(admission.kb, "connect_closing", unreadable)
        assert admission._prepared(entry, row) is False
    with monkeypatch.context() as patched:
        patched.setattr(admission, "board_store", lambda board: None)
        assert admission._prepared(entry, row) is False
    _set_ledger("UPDATE admission SET delivery_id = ? WHERE id = ?", a2["id"], entry["id"])
    assert resumed() == control  # the slot moved on to the update before the park: the update is its own row
    assert admission._runs(REPO.lower(), entry["id"]) is True
    append({**record, "clean": False})
    assert resumed() == [] and admission._runs(REPO.lower(), entry["id"]) is False


def test_audit_prepared_update_is_bound_again_only_on_its_proof(exact, host, monkeypatch, tmp_path):
    """c9680ee3, the new write's cases, on A's update prepared in A's slot (its record naming the entry and the
    generation its publication was to hold) under A's own publish lease: an update bound to the generation the slot
    holds, or recorded by a previous version with no admission, is not recorded again (the fence judges it as before);
    a write that fails after the store opened stores nothing; a lease that no longer holds stores nothing; once H no
    longer passes its approval proof nothing is recorded again; otherwise it is recorded again naming the entry and the
    generation it holds now, and the pass ends without a publication."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_update as update

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid = facts["a"][0]
    _move_main(_outside(tmp_path, facts["bare"]))
    _tick(kb, host, dbs["alpha"], "alpha")  # A is granted and prepared on the moved main
    [entry] = [e for e in _ledger(root) if e["board"] == "alpha"]
    [_, a2] = _rows_of(dbs["alpha"], a_tid)
    head = a2["source_head"]
    _raw(dbs["alpha"], "UPDATE kanban_deliveries SET publish_lease = 'mine', publish_lease_until = ? WHERE id = ?",
         int(time.time()) + 600, a2["id"])
    first = {"entry": entry["id"], "generation": entry["generation"] + 1}
    assert _bindings(kb, dbs["alpha"], a_tid, head) == [first]
    later = dict(entry, generation=entry["generation"] + 4)
    assert update._rebind(dbs["alpha"], a2, "mine", dict(entry, generation=first["generation"]), head) is None

    def failing(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patched:
        patched.setattr(update.kb, "_append_event", failing)
        with pytest.raises(sqlite3.OperationalError):
            update._rebind(dbs["alpha"], a2, "mine", later, head)
    assert _bindings(kb, dbs["alpha"], a_tid, head) == [first]
    with pytest.raises(kd.PublishRefused) as lost:
        update._rebind(dbs["alpha"], a2, "another holder", later, head)
    assert lost.value.code == "lease_lost" and _bindings(kb, dbs["alpha"], a_tid, head) == [first]
    _raw(dbs["alpha"], "UPDATE tasks SET status = 'blocked' WHERE id = ?", a_tid)  # H's approval proof fails now
    assert update._rebind(dbs["alpha"], a2, "mine", later, head) is None
    assert _bindings(kb, dbs["alpha"], a_tid, head) == [first]
    _raw(dbs["alpha"], "UPDATE tasks SET status = 'done' WHERE id = ?", a_tid)
    with pytest.raises(kd.PublishRefused) as waiting:
        update._rebind(dbs["alpha"], a2, "mine", later, head)
    now = {"entry": entry["id"], "generation": later["generation"]}
    assert waiting.value.code == "admission_wait" and _bindings(kb, dbs["alpha"], a_tid, head) == [first, now]
    [record] = [payload for kind, payload in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_updated"][-1:]
    conn = kb.connect(db_path=dbs["alpha"])
    try:
        with kb.write_txn(conn):  # a previous version's record of the head names no admission
            kb._append_event(conn, a_tid, "delivery_updated",
                             {key: value for key, value in record.items() if key != "admission"})
    finally:
        conn.close()
    assert update._rebind(dbs["alpha"], a2, "mine", dict(later, generation=later["generation"] + 1), head) is None
    assert _bindings(kb, dbs["alpha"], a_tid, head) == [first, now, None]
    assert host.pulls == {} and host.of("ci_start") == []


def _rolled_back_after_send(kb, host: Host, facts: dict, monkeypatch) -> dict:
    """2290a6d6: A, admitted, green and reviewed, has its exact merge sent in its slot; the host merged it and the
    sender stopped before it read the answer. Then exact base alone is switched off, delivery and the admission setting
    as they were. Returns the host's merge."""
    from hermes_cli import kanban_delivery_github as transport

    (a_tid, a_head), db = facts["a"], facts["dbs"]["alpha"]
    _tick(kb, host, db, "alpha")
    a_number = _green_and_reviewed(kb, host, db, "alpha", a_tid, a_head)

    def exchange(method, target, authorization, payload=None):
        answer = host.exchange(method, target, authorization, payload)
        if (method, urlsplit(target).path) == ("PUT", f"{PULLS}/{a_number}/merge"):
            raise _Stop()  # the host merged; the sender stops before it reads the answer
        return answer
    monkeypatch.setattr(transport, "_exchange", exchange)
    with pytest.raises(_Stop):
        _tick(kb, host, db, "alpha")
    monkeypatch.setattr(transport, "_exchange", host.exchange)
    (facts["root"] / "config.yaml").write_text("kanban:\n  delivery:\n    enabled: true\n    exact_base: false\n"
                                               f'    admission:\n      "{REPO}": true\n', encoding="utf-8")
    [merged] = host.of("merged", a_number)
    assert merged["head"] == a_head
    return merged


def _parent_reads(monkeypatch, merge: str) -> dict:
    """git's reads of the first parent of ``merge`` from now on (``made``); while ``failing``, git cannot say."""
    from hermes_cli import kanban_delivery as kd

    reads, run_git = {"failing": True, "made": []}, kd._run_git

    def git(workdir, *args):
        if f"{merge}^1" in args:
            reads["made"].append(args)
            if reads["failing"]:
                return None
        return run_git(workdir, *args)
    monkeypatch.setattr(kd, "_run_git", git)
    return reads


def _first_parent_events(kb, tid: str, db: Path) -> dict:
    events = _events(kb, tid, db)
    return {kind: [payload for found, payload in events if found == kind] for kind in (
        "delivery_merged", "delivery_merged_off_base_unknown", "delivery_merged_on_base", "delivery_merged_off_base")}


def _opened_unread(kb, host: Host, facts: dict, monkeypatch) -> tuple:
    """A's merge recorded after the rollback, by the passes of A's own board, with its exact first-parent check left
    open: git could not read the first parent that once. Returns the host's merge and the reads."""
    (a_tid, _), db = facts["a"], facts["dbs"]["alpha"]
    merged = _rolled_back_after_send(kb, host, facts, monkeypatch)
    reads = _parent_reads(monkeypatch, merged["merge_commit"])
    for _ in range(4):  # the sender is gone: its arm is read back as unknown, then the merge is recorded
        if _first_parent_events(kb, a_tid, db)["delivery_merged_off_base_unknown"]:
            break
        _tick(kb, host, db, "alpha")
    found = _first_parent_events(kb, a_tid, db)
    assert [len(found[kind]) for kind in found] == [1, 1, 0, 0] and reads["made"]
    return merged, reads


@pytest.mark.parametrize("exact_base", ["off", "on_again"])
def test_audit_first_parent_read_retries_after_rollback(exact, host, monkeypatch, tmp_path, exact_base):
    """2290a6d6: A's exact merge was sent in its slot and its sender stopped before the answer; exact base alone is
    then switched off. The pass that records A's merge opens A's exact first-parent check (the ledger holds the merge
    at H), and git cannot read the first parent that once. While exact base stays off ([off]), as once it is on again
    ([on_again], the control), a later pass reads it again, read-only: one event closes the check, on the main the arm
    checked. After that, no read and no event; one merge request, one recorded merge, A's entry done."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid, a_head = facts["a"]
    merged, reads = _opened_unread(kb, host, facts, monkeypatch)
    reads["failing"] = False  # git can read it from now on
    if exact_base == "on_again":
        _admission(root, REPO)
    for _ in range(2):
        _tick(kb, host, dbs["alpha"], "alpha")
    found = _first_parent_events(kb, a_tid, dbs["alpha"])
    [unknown] = found["delivery_merged_off_base_unknown"]
    assert [(p["merge_commit"], p["first_parent"], p["observed_main"]) for p in found["delivery_merged_on_base"]] == [
        (merged["merge_commit"], unknown["observed_main"], unknown["observed_main"])], "the open check was not read"
    assert found["delivery_merged_off_base"] == [] and len(found["delivery_merged"]) == 1
    events, made = _events(kb, a_tid, dbs["alpha"]), len(reads["made"])
    for _ in range(2):
        _tick(kb, host, dbs["alpha"], "alpha")
    assert _events(kb, a_tid, dbs["alpha"]) == events and len(reads["made"]) == made  # closed: not read again
    assert [e["head"] for e in host.of("merge_request", merged["number"])] == [a_head]
    assert (_ledger(root)[0]["board"], _ledger(root)[0]["state"], _ledger(root)[0]["reason"]) == (
        "alpha", "done", "merged")


def test_audit_rolled_back_check_is_read_only_on_the_ledgers_proof(exact, host, monkeypatch, tmp_path):
    """2290a6d6, the new read's cases: with exact base off, an open first-parent check is read again only while the
    ledger, read now, holds an admitted merge of that row at its head H. Not when the entry names another head, another
    kind, another or an invalid row, no operation, text this version does not write (multibyte and NUL, an earlier
    form), or another repository, nor when the ledger is gone or its read raises; for the merge record each of the
    last ones still holds the row to H, as before (:func:`exact_attempt`). A merge step then reads no first parent
    and records nothing. Restored, the next pass closes the check once."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid, a_head = facts["a"]
    merged, reads = _opened_unread(kb, host, facts, monkeypatch)
    reads["failing"] = False
    [check] = kd._open_checks(dbs["alpha"])
    [entry] = [e for e in _ledger(root) if e["board"] == "alpha"]
    assert admission.exact_attempt(dbs["alpha"], check, proved=True) is True  # the control: the ledger's merge at H
    operation = entry["operation"]
    assert operation.startswith("merge:") and f":{a_head}:" in operation
    for column, value in [("operation", operation.replace(a_head, "0" * 40)),
                          ("operation", operation.replace("merge:", "pull_request:", 1)),
                          ("operation", None), ("operation", operation + "é\x00"),
                          ("operation", f"merge:{a_head}"), ("delivery_id", entry["delivery_id"] + 7),
                          ("delivery_id", 0), ("delivery_id", -1), ("repository", "someone/else")]:
        _set_ledger(f"UPDATE admission SET {column} = ? WHERE id = ?", value, entry["id"])
        assert admission.exact_attempt(dbs["alpha"], check, proved=True) is False, (column, value)
        _set_ledger(f"UPDATE admission SET {column} = ? WHERE id = ?", entry[column], entry["id"])
    assert admission.exact_attempt(dbs["alpha"], dict(check, repository="someone/else"), proved=True) is False
    with monkeypatch.context() as patched:  # the ledger gone: no proof, while the merge record holds the row to H
        patched.setattr(admission, "ledger_path", lambda: tmp_path / "gone" / "delivery-admission.db")
        assert (admission.exact_attempt(dbs["alpha"], check, proved=True),
                admission.exact_attempt(dbs["alpha"], check)) == (False, True)
    with monkeypatch.context() as patched:  # the ledger's read raises: likewise

        def unreadable():
            raise sqlite3.OperationalError("disk I/O error")
        patched.setattr(admission, "_ledger", unreadable)
        assert (admission.exact_attempt(dbs["alpha"], check, proved=True),
                admission.exact_attempt(dbs["alpha"], check)) == (False, True)
    # a merge step reads no first parent of a check the ledger does not prove
    _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", operation.replace(a_head, "0" * 40), entry["id"])
    events, made = _events(kb, a_tid, dbs["alpha"]), len(reads["made"])
    kd.merge_step(dbs["alpha"])
    assert _events(kb, a_tid, dbs["alpha"]) == events and len(reads["made"]) == made
    _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", operation, entry["id"])
    kd.merge_step(dbs["alpha"])
    found = _first_parent_events(kb, a_tid, dbs["alpha"])
    assert [len(found[kind]) for kind in found] == [1, 1, 1, 0] and kd._open_checks(dbs["alpha"]) == []
    assert [e["head"] for e in host.of("merge_request", merged["number"])] == [a_head]


class _CheckRuns:
    """A transport whose answer to each read is ``answer``, or raises it; ``reads`` lists the reads."""

    def __init__(self, answer):
        self.answer, self.reads = answer, []

    def request(self, method, path, query=None):
        self.reads.append((method, path, dict(query or {})))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def test_audit_regranted_review_reads_its_checks_as_the_review_step_does(exact):
    """d699a4ed (b), the release's new read of the host's check runs (``_green``): only one run of each required check,
    in its newest suite, completed green at the candidate, on one whole page, releases; an empty, partial, pending,
    red, doubled, stale or misnamed (multibyte and NUL) answer does not, a repository with no required check does not
    read at all, and a failed read or a refused answer raises, which the release's caller logs, keeping the cards held."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    head = "a" * 40

    def run(number, *, suite=5001, name=CHECK, status="completed", conclusion="success", sha=head):
        return {"id": number, "name": name, "head_sha": sha, "status": status, "conclusion": conclusion,
                "run_id": number, "run_attempt": 1, "check_suite": {"id": suite}}

    def green(runs, count=None):
        github = _CheckRuns({"status": 200, "data": {"total_count": len(runs) if count is None else count,
                                                     "check_runs": runs}})
        return admission._green(github, REPO, head), github.reads

    released, reads = green([run(1)])
    assert released is True and reads == [("GET", f"/repos/{REPO}/commits/{head}/check-runs",
                                           {"filter": "latest", "check_name": CHECK, "per_page": 100})]
    assert green([run(1, suite=5001, conclusion="failure"), run(2, suite=5002)])[0] is True  # the newest suite only
    for runs, count in [([], None), ([], 0), ([run(1)], 2), ([run(1)], -1), ([run(1)], 101),
                        ([run(1, status="in_progress", conclusion=None)], None), ([run(1, conclusion="failure")], None),
                        ([run(1, conclusion="cancelled")], None), ([run(1), run(2)], None),
                        ([run(1, sha="b" * 40)], None), ([run(1, name=f"{CHECK}é\x00")], None),
                        ([run(1, suite=5001), run(2, suite=5002, conclusion="failure")], None)]:
        assert green(runs, count)[0] is False, (runs, count)
    unread = _CheckRuns({"status": 200, "data": {"total_count": 1, "check_runs": [run(1)]}})
    assert admission._green(unread, "someone/else", head) is False and unread.reads == []
    for answer in [OSError("the read failed"), {"status": 500, "data": None}, {"status": 404, "data": None},
                   {"status": 200, "data": {"total_count": 1, "check_runs": [dict(run(1), id="1")]}},
                   {"status": 200, "data": {"total_count": 2, "check_runs": [run(1), run(1)]}},
                   {"status": 200, "data": ["not", "an", "object"]}]:
        with pytest.raises((OSError, kd.PublishRefused)):
            admission._green(_CheckRuns(answer), REPO, head)


@pytest.mark.parametrize("fails", ["check_read", "unblock_write"])
def test_audit_regranted_review_stays_held_when_its_release_fails(exact, host, monkeypatch, tmp_path, fails):
    """d699a4ed (b), the release's read that raises and its write that fails after its store opened: A is granted
    again with its evidence unchanged (the control's schedule), and on that pass the check read raises, or the card's
    unblock fails inside the board's transaction. The card stays held and no review starts; the next pass reads
    again, releases it, and the review starts once on A's head."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card, ready and not yet launched
    [card] = _review_cards(kb, dbs["alpha"], a_head)
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    _tick(kb, host, dbs["beta"], "beta")  # parks A, holds its card, grants and publishes B
    kb.write_board_metadata("beta", dispatch_paused_by_owner=True)
    kb.write_board_metadata("alpha", dispatch_paused_by_owner=False)
    failed = []
    if fails == "check_read":
        real_green = admission._green

        def green(github, repository, head):
            if not failed:
                failed.append(head)
                raise OSError("the check read failed")
            return real_green(github, repository, head)
        monkeypatch.setattr(admission, "_green", green)
    else:
        real_unblock = admission.kb.unblock_task

        def unblock(conn, task_id, *args, **kwargs):  # the board's store is open; the write fails
            if task_id == card["id"] and not failed:
                failed.append(task_id)
                raise sqlite3.OperationalError("disk I/O error")
            return real_unblock(conn, task_id, *args, **kwargs)
        monkeypatch.setattr(admission.kb, "unblock_task", unblock)
    _tick(kb, host, dbs["alpha"], "alpha")  # parks B, grants A again; its release fails: the card stays held
    assert failed and [(e["board"], e["state"]) for e in _ledger(root)] == [("beta", "parked"), ("alpha", "active")]
    assert _raw(dbs["alpha"], "SELECT status FROM tasks WHERE id = ?", card["id"])[0]["status"] == "blocked"
    assert host.of("review_start") == []
    for _ in range(2):
        _tick(kb, host, dbs["alpha"], "alpha")
    assert [(e["head"], e["card"]) for e in host.of("review_start", a_number)] == [(a_head, card["id"])]
    assert not [kind for kind, _ in _events(kb, a_tid, dbs["alpha"]) if kind == "delivery_base_moved"]


def test_audit_successor_is_advanced_only_on_its_selected_generation(exact, host, monkeypatch):
    """022662338f, the new reads of a successor's admission after the predecessor read: a predecessor row that cannot be
    read waits; a predecessor row or a successor record of another approval (also missing, or as multibyte and NUL
    text, as a previous version may store it) is refused; none of them advances or renews the generation. The control:
    the record with the row's own approval advances it once, in the same slot."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, _ = _solo(kb, host, root, repo)
    _set_ledger("UPDATE admission SET operation = NULL")  # its publication accounted for: only the new reads decide
    [entry] = _ledger(root)
    [row] = _rows_of(db, tid)
    successor, approval, real_row = dict(row, id=row["id"] + 1), row["approval_run_id"], admission._row
    for predecessor, record, code in [
            (None, successor, "admission_wait"),
            ({"approval_run_id": approval + 1}, successor, "admission_lost"),
            ({"approval_run_id": None}, successor, "admission_lost"),
            ({"approval_run_id": f"{approval}é\x00"}, successor, "admission_lost"),
            ({}, dict(successor, approval_run_id=approval + 1), "admission_lost"),
            ({}, dict(successor, approval_run_id=None), "admission_lost"),
            ({}, dict(successor, approval_run_id=f"{approval}é\x00"), "admission_lost")]:

        def read(board, delivery_id, changed=predecessor):
            found = real_row(board, delivery_id)
            return None if changed is None or found is None else {**found, **changed}
        monkeypatch.setattr(admission, "_row", read)
        with pytest.raises(admission.Waiting) as refused:
            admission.admit(db, record, REPO, continues=True)
        assert refused.value.code == code, (predecessor, record["approval_run_id"])
        assert _ledger(root) == [entry]  # neither advanced nor renewed
    monkeypatch.setattr(admission, "_row", real_row)
    advanced = admission.admit(db, successor, REPO, continues=True)
    assert (advanced["delivery_id"], advanced["generation"]) == (successor["id"], entry["generation"] + 1)
    assert [(e["id"], e["delivery_id"], e["generation"]) for e in _ledger(root)] == [
        (entry["id"], successor["id"], entry["generation"] + 1)]


def _seen_by_post_tick(monkeypatch, db: Path, card: str) -> list:
    """The card as each pass's post-tick delivery step finds it, read past the kernel right before that step runs:
    (status, claim, run). The ready loop has run by then."""
    from hermes_cli import kanban_delivery as kd

    seen, step = [], kd.publish_step

    def observed(db_path):
        seen.extend((row["status"], row["claim_lock"], row["current_run_id"]) for row in _raw(
            db, "SELECT status, claim_lock, current_run_id FROM tasks WHERE id = ?", card))
        return step(db_path)
    monkeypatch.setattr(kd, "publish_step", observed)
    return seen


def _held(kb, db: Path, card: str) -> bool:
    """The card is blocked, last by the admission's hold (51ec9950)."""
    from hermes_cli import kanban_delivery_admission as admission

    conn = kb.connect(db_path=db)
    try:
        return admission._on_hold(conn, card)
    finally:
        conn.close()


def test_audit_holder_first_does_not_launch_review_after_deadline(exact, host, monkeypatch, tmp_path):
    """The review fence: A has green CI and one review card, ready and not yet launched, when its progress deadline
    passes, and A's own board (the slot holder's) passes first, before any other board's pass parks A. Its ready loop
    claims no review of A past the deadline: the host's own log shows no review start of A and the card has no run; it
    is still ready and unclaimed when the same pass's post-tick step runs, which parks A for its deadline and holds it."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid, a_head = facts["a"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    host.pass_ci(a_head)
    _tick(kb, host, dbs["alpha"], "alpha")  # CI is green: A's review card, ready and not yet launched
    [card] = _review_cards(kb, dbs["alpha"], a_head)
    assert card["status"] == "ready" and host.of("review_start") == []
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE board = 'alpha'")
    seen = _seen_by_post_tick(monkeypatch, dbs["alpha"], card["id"])
    _tick(kb, host, dbs["alpha"], "alpha")  # the holder's own board passes first
    assert host.of("review_start", a_number) == [] and _runs(dbs["alpha"], card["id"]) == []
    assert seen == [("ready", None, None)]
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root) if e["board"] == "alpha"] == [
        ("alpha", "parked", "progress_deadline")]
    assert _held(kb, dbs["alpha"], card["id"]) and not host.unhandled


# --- review 4646: finding c5f91ead, one test per reproduced case ------------------------------------------------------
# Real dispatcher passes on both boards; the host's own logs (pushes, pull requests, CI and review starts) are the count.


def _c5_failing_push(monkeypatch, mode: str) -> list:
    """The transport's next push fails once with push_failed: after it landed (``landed``) or before (``not_landed``);
    or the process stops right after it landed (``stopped``)."""
    from hermes_cli import kanban_delivery_github as transport

    real, failed = transport.GitHubTransport.push, []

    def push(self, *args, **kwargs):
        if failed:
            return real(self, *args, **kwargs)
        failed.append(mode)
        if mode != "not_landed":
            real(self, *args, **kwargs)
        if mode == "stopped":
            raise _Stop()
        raise transport.GitHubTransportError("push_failed")
    monkeypatch.setattr(transport.GitHubTransport, "push", push)
    return failed


def _c5_lapse(dbs: dict, tid: str, deadline: bool = False) -> None:
    """A's publish lease runs out; with ``deadline`` its progress deadline passes too."""
    _raw(dbs["alpha"], "UPDATE kanban_deliveries SET publish_lease_until = 0 WHERE source_task_id = ?", tid)
    if deadline:
        _set_ledger("UPDATE admission SET progress_until = 1 WHERE board = 'alpha' AND state IN ('active', 'reconciling')")


def _c5_rounds(kb, host: Host, dbs: dict, until=None, rounds: int = 2) -> None:
    for _ in range(rounds):
        for name in ("alpha", "beta"):
            if until is None or not until():
                _tick(kb, host, dbs[name], name)


def _c5_once(host: Host, *tids) -> None:
    """No head pushed twice to a delivery branch, no second pull request of one, no CI run started twice."""
    for tid in tids:
        pushed = _pushes(host, f"delivery/{tid}")
        assert len(pushed) == len(set(pushed))
        assert len([n for n, pull in host.pulls.items() if pull["ref"] == f"delivery/{tid}"]) <= 1
    starts = [(e["number"], e["head"]) for e in host.of("ci_start")]
    assert len(starts) == len(set(starts)) and not host.unhandled


@pytest.mark.parametrize("mode", ["landed", "not_landed", "stopped"])
def test_c5f91ead_failed_first_push_is_read_back_then_prepared_or_parked(exact, host, monkeypatch, tmp_path, mode):
    """c5f91ead case 1: A's first push fails with push_failed after it landed or before, or the process stops right
    after it; main moves and A's lease runs out. The push intent is read back from another board's pass (adopted where
    it landed, not issued where not); A is prepared on the moved main and publishes once; once its deadline passes A
    parks and B publishes. No head is pushed twice and no pull request or CI run is made twice."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, bare = facts["kb"], facts["dbs"], facts["root"], facts["bare"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    outside = _outside(tmp_path, bare)
    _c5_failing_push(monkeypatch, mode)
    with pytest.raises(_Stop) if mode == "stopped" else contextlib.nullcontext():
        _tick(kb, host, dbs["alpha"], "alpha")
    generation = _ledger(root)[0]["generation"]
    assert _ledger(root)[0]["operation"] == f"push:{generation}:{a_head}::sent" and host.pulls == {}
    moved = _move_main(outside)
    _c5_lapse(dbs, a_tid)
    _tick(kb, host, dbs["beta"], "beta")  # B's board reads A's intent back
    outcome = "unissued" if mode == "not_landed" else "adopted"
    assert [(e["board"], e["state"], e["operation"]) for e in _ledger(root)] == [
        ("alpha", "active", f"push:{generation}:{a_head}::{outcome}"), ("beta", "queued", None)]
    _c5_rounds(kb, host, dbs, until=lambda: _pull_of(host, a_tid) is not None)
    [a_start] = host.of("ci_start", _pull_of(host, a_tid))
    assert _contains(bare, moved, a_start["head"]) and _contains(bare, a_head, a_start["head"])
    assert _pull_of(host, b_tid) is None and _queue(root) == [("alpha", "active"), ("beta", "queued")]
    _return_used(root)
    _c5_lapse(dbs, a_tid, deadline=True)
    _c5_rounds(kb, host, dbs, until=lambda: _pull_of(host, b_tid) is not None, rounds=3)
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "progress_deadline"), ("beta", "active", "clean_update")]
    [b_start] = host.of("ci_start", _pull_of(host, b_tid))
    assert _contains(bare, moved, b_start["head"]) and _contains(bare, b_head, b_start["head"])
    assert _pushes(host, f"delivery/{a_tid}") == ([] if mode == "not_landed" else [a_head]) + [a_start["head"]]
    _c5_once(host, a_tid, b_tid)


@pytest.mark.parametrize("then", ["main_moves", "deadline", "pause", "write_fails"])
def test_c5f91ead_failed_pull_request_creation_is_read_back(exact, host, monkeypatch, tmp_path, then):
    """c5f91ead case 2: GitHub answers A's pull request creation with 502 and creates nothing. The intent is read back
    and recorded not issued (a failed write of that record leaves the intent as it was, for the next pass); then A is
    prepared on the moved main and publishes, or parks at its deadline, or parks on an owner pause that outlasts the
    deadline, and B publishes wherever A parks."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_github as transport

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, bare = facts["kb"], facts["dbs"], facts["root"], facts["bare"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    failed, spoiled = [], []

    def exchange(method, target, authorization, payload=None):
        if (method, urlsplit(target).path) == ("POST", PULLS) and not failed:
            failed.append(True)
            return 502, None
        return host.exchange(method, target, authorization, payload)
    monkeypatch.setattr(transport, "_exchange", exchange)
    _tick(kb, host, dbs["alpha"], "alpha")
    generation = _ledger(root)[0]["generation"]
    assert failed and host.pulls == {} and _pushes(host, f"delivery/{a_tid}") == [a_head]
    assert _ledger(root)[0]["operation"] == f"pull_request:{generation}:{a_head}::sent"
    moved = _move_main(_outside(tmp_path, bare)) if then == "main_moves" else None
    if then == "pause":
        kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    if then == "write_fails":  # the ledger opens, and its write of the read-back's record fails once
        real = admission._swap

        def swap(conn, entry, **fields):
            if str(fields.get("operation")).endswith("::unissued") and not spoiled:
                spoiled.append(True)
                raise sqlite3.OperationalError("disk I/O error")
            return real(conn, entry, **fields)
        monkeypatch.setattr(admission, "_swap", swap)
        _tick(kb, host, dbs["beta"], "beta")
        assert spoiled and _ledger(root)[0]["operation"] == f"pull_request:{generation}:{a_head}::sent"
    if then in ("deadline", "write_fails"):
        _return_used(root)
    _c5_lapse(dbs, a_tid, deadline=then in ("deadline", "write_fails"))
    _tick(kb, host, dbs["beta"], "beta")
    assert _ledger(root)[0]["operation"] == f"pull_request:{generation}:{a_head}::unissued"
    if then == "main_moves":
        _c5_rounds(kb, host, dbs, until=lambda: _pull_of(host, a_tid) is not None)
        [a_start] = host.of("ci_start", _pull_of(host, a_tid))
        assert _contains(bare, moved, a_start["head"]) and _contains(bare, a_head, a_start["head"])
        assert _pull_of(host, b_tid) is None and _queue(root) == [("alpha", "active"), ("beta", "queued")]
    else:
        reason = "board_paused" if then == "pause" else "progress_deadline"
        if then == "pause":  # the pause outlasts A's deadline
            _set_ledger("UPDATE admission SET progress_until = 1 WHERE board = 'alpha'")
        _c5_rounds(kb, host, dbs, until=lambda: _pull_of(host, b_tid) is not None)
        assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
            ("alpha", "parked", reason), ("beta", "active", "granted")]
        assert _pull_of(host, a_tid) is None and [e["head"] for e in host.of("ci_start")] == [b_head]
    _c5_once(host, a_tid, b_tid)


def test_c5f91ead_failed_fast_forward_is_read_back_and_prepared_on_the_new_main(exact, host, monkeypatch, tmp_path):
    """c5f91ead case 3: a clean update's fast-forward push fails once (it did not land), then main moves again. The
    intent is read back and recorded not issued, the delivery is prepared on the new main and its pull request moves
    there once; no fast-forward intent holds the slot past the deadline."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number = _pull_of(host, tid)
    host.pass_ci(head)
    outside = _outside(tmp_path, gh["bare"])
    _move_main(outside)
    failed = _c5_failing_push(monkeypatch, "not_landed")
    for _ in range(3):
        if not failed:
            _tick(kb, host, db, "default")
    [now] = _ledger(root)
    found = re.fullmatch(rf"fast_forward:{now['generation']}:([0-9a-f]{{40}})::sent", now["operation"] or "")
    assert failed and found and [e["head"] for e in host.of("ci_start", number)] == [head]
    second = _move_main(outside, "again")
    _raw(db, "UPDATE kanban_deliveries SET publish_lease_until = 0 WHERE source_task_id = ?", tid)
    _tick(kb, host, db, "default")
    [after] = _ledger(root)  # read back and recorded not issued; or, on the same pass, already advanced past it
    assert after["operation"] == f"fast_forward:{now['generation']}:{found.group(1)}::unissued" or (
        after["generation"] > now["generation"])
    for _ in range(2):
        if len(host.of("ci_start", number)) < 2:
            _tick(kb, host, db, "default")
    starts = [e["head"] for e in host.of("ci_start", number)]
    assert len(starts) == 2 and starts[0] == head and _contains(gh["bare"], second, starts[1])
    assert _pushes(host, f"delivery/{tid}") == starts and found.group(1) not in starts
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = 1")
    _tick(kb, host, db, "default")
    [last] = _ledger(root)
    assert (last["state"], last["reason"]) == ("parked", "progress_deadline")
    assert last["operation"].endswith(f":{starts[1]}::answered")
    _c5_once(host, tid)


def test_c5f91ead_review_intent_stopped_before_its_cards_is_read_back(exact, host, monkeypatch, tmp_path):
    """c5f91ead case 4: the process stops after the review intent and before the cards are made, then main moves. The
    intent is read back (no card of its head: not issued) and the delivery is prepared on the moved main; no review
    starts on the old head."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number = _pull_of(host, tid)
    host.pass_ci(head)
    real = kd._create_review_cards

    def create(*args, **kwargs):
        raise _Stop()  # the process stops after the review intent, before its cards are made
    monkeypatch.setattr(kd, "_create_review_cards", create)
    with pytest.raises(_Stop):
        _tick(kb, host, db, "default")
    monkeypatch.setattr(kd, "_create_review_cards", real)
    [now] = _ledger(root)
    assert now["operation"] == f"review:{now['generation']}:{head}::sent" and _review_cards(kb, db, head) == []
    moved = _move_main(_outside(tmp_path, gh["bare"]))
    _raw(db, "UPDATE kanban_deliveries SET publish_lease_until = 0 WHERE source_task_id = ?", tid)
    _tick(kb, host, db, "default")
    [after] = _ledger(root)  # read back and recorded not issued; or, on the same pass, already advanced past it
    assert after["operation"] == f"review:{now['generation']}:{head}::unissued" or (
        after["generation"] > now["generation"])
    for _ in range(3):
        if len(host.of("ci_start", number)) < 2:
            _tick(kb, host, db, "default")
    starts = [e["head"] for e in host.of("ci_start", number)]
    assert len(starts) == 2 and starts[0] == head and _contains(gh["bare"], moved, starts[1])
    assert host.of("review_start") == [] and _review_cards(kb, db, head) == []
    _c5_once(host, tid)


def test_c5f91ead_switched_off_after_a_failed_push_drains(exact, host, monkeypatch, tmp_path):
    """c5f91ead case 5: admission is switched off after case 1. The retained holder's push intent is read back the same
    way, its entry follows its board row: A is prepared on the moved main and publishes, parks at its deadline, and B
    then publishes on today's path. Nothing clears the ledger."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, bare = facts["kb"], facts["dbs"], facts["root"], facts["bare"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    outside = _outside(tmp_path, bare)
    _c5_failing_push(monkeypatch, "landed")
    _tick(kb, host, dbs["alpha"], "alpha")
    generation = _ledger(root)[0]["generation"]
    moved = _move_main(outside)
    _admission(root)  # switched off: the setting names no repository
    _c5_lapse(dbs, a_tid)
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["operation"]) for e in _ledger(root)] == [
        ("alpha", "active", f"push:{generation}:{a_head}::adopted"), ("beta", "queued", None)]
    _c5_rounds(kb, host, dbs, until=lambda: _pull_of(host, a_tid) is not None)
    [a_start] = host.of("ci_start", _pull_of(host, a_tid))
    assert _contains(bare, moved, a_start["head"]) and _pull_of(host, b_tid) is None
    _c5_lapse(dbs, a_tid, deadline=True)
    _c5_rounds(kb, host, dbs, until=lambda: _pull_of(host, b_tid) is not None)
    assert [(e["board"], e["state"]) for e in _ledger(root)] == [("alpha", "parked"), ("beta", "queued")]
    assert [e["head"] for e in host.of("ci_start", _pull_of(host, b_tid))] == [b_head]
    _c5_once(host, a_tid, b_tid)


@pytest.mark.parametrize("read", ["fails", "branch_elsewhere", "pull_elsewhere"])
def test_c5f91ead_unreadable_or_contradicting_read_back_keeps_the_slot(exact, host, monkeypatch, tmp_path, read):
    """c5f91ead case 6: after a 502 on A's pull request creation, the read-back fails (A's branch unreadable) or
    contradicts the intent (the branch at another head, or with an open pull request at another head). A's entry is
    reconciling with a typed reason, keeps the slot past its deadline, and no new effect is issued. Once a failed read
    reads again, the intent is recorded not issued and A parks from reconciling at its deadline; B publishes."""
    from hermes_cli import kanban_delivery_github as transport

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, bare = facts["kb"], facts["dbs"], facts["root"], facts["bare"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    branch, failed, healed = f"delivery/{a_tid}", [], []

    def exchange(method, target, authorization, payload=None):
        path = urlsplit(target).path
        if (method, path) == ("POST", PULLS) and not failed:
            failed.append(True)
            return 502, None
        if read == "fails" and failed and not healed and (method, path) == (
                "GET", f"/repos/{REPO}/git/ref/heads/{branch}"):
            return 502, None
        return host.exchange(method, target, authorization, payload)
    monkeypatch.setattr(transport, "_exchange", exchange)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert failed and _ledger(root)[0]["operation"].endswith(f":{a_head}::sent")
    if read != "fails":  # someone else moves A's delivery branch to another head, and opens a pull request of it
        outside = _outside(tmp_path, bare)
        (outside / "elsewhere.md").write_text("elsewhere\n", encoding="utf-8")
        _git(outside, "add", "elsewhere.md")
        _git(outside, "commit", "-q", "-m", "chore: elsewhere")
        _git(outside, "push", "-q", "-f", "origin", f"HEAD:refs/heads/{branch}")
        if read == "pull_elsewhere":
            assert host._open({"head": branch})[0] == 201
    pushed, pulls, starts = _pushes(host, branch), dict(host.pulls), host.of("ci_start")
    _c5_lapse(dbs, a_tid, deadline=True)
    _c5_rounds(kb, host, dbs)
    reason = "read_back_failed" if read == "fails" else "read_back_contradicts"
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "reconciling", reason), ("beta", "queued", None)]
    assert _ledger(root)[0]["operation"].endswith(f":{a_head}::sent")
    assert _pushes(host, branch) == pushed and _pushes(host, f"delivery/{b_tid}") == []
    assert host.pulls == pulls and host.of("ci_start") == starts and not host.unhandled
    if read == "fails":  # the branch reads again: reconciling -> parked once the intent is settled
        _return_used(root)
        healed.append(True)
        _c5_rounds(kb, host, dbs, until=lambda: _pull_of(host, b_tid) is not None)
        assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
            ("alpha", "parked", "progress_deadline"), ("beta", "active", "granted")]
        assert _ledger(root)[0]["operation"].endswith(f":{a_head}::unissued") and _pull_of(host, a_tid) is None
        assert [e["head"] for e in host.of("ci_start")] == [b_head] and _pushes(host, branch) == pushed
        _c5_once(host, a_tid, b_tid)


@pytest.mark.parametrize("mode", ["landed", "not_landed"])
def test_c5f91ead_control_failed_push_recovers_on_the_next_pass(exact, host, monkeypatch, tmp_path, mode):
    """Control: the same failed push with no main move and no expiry: the next pass after the lease runs out
    publishes A's approved head once; B waits."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    _c5_failing_push(monkeypatch, mode)
    _tick(kb, host, dbs["alpha"], "alpha")
    _c5_lapse(dbs, a_tid)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert [e["head"] for e in host.of("ci_start", _pull_of(host, a_tid))] == [a_head]
    assert _pushes(host, f"delivery/{a_tid}") == [a_head] and _pull_of(host, b_tid) is None
    assert _queue(root) == [("alpha", "active"), ("beta", "queued")]
    _c5_once(host, a_tid)


def test_c5f91ead_control_admission_off_publishes_both(exact, host, monkeypatch, tmp_path):
    """Control: with admission off, A's failed push plus a main move publishes both deliveries, on today's path."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    _admission(root)
    _c5_failing_push(monkeypatch, "landed")
    _tick(kb, host, dbs["alpha"], "alpha")
    _move_main(_outside(tmp_path, facts["bare"]))
    _c5_lapse(dbs, a_tid)
    _c5_rounds(kb, host, dbs)
    a_starts = [e["head"] for e in host.of("ci_start", _pull_of(host, a_tid))]
    b_starts = [e["head"] for e in host.of("ci_start", _pull_of(host, b_tid))]
    assert a_starts[:1] == [a_head] and b_starts[:1] == [b_head]  # today's clean update may follow on the moved main
    assert not (root / "kanban" / "delivery-admission.db").exists()
    _c5_once(host, a_tid, b_tid)


def test_c5f91ead_read_back_records_are_typed(exact, host):
    """Input cases of the read-back's record: a record of the previous version (sent, answered) and the read-back's
    own (adopted, unissued) are read; a negative or empty generation, another case, a NUL, multibyte or trailing text
    and an empty suffix are an unresolved ledger."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    for good in ("sent", "answered", "adopted", "unissued"):
        _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", f"push:1:{head}::{good}", entry["id"])
        with admission._ledger() as conn:
            assert admission._entries(conn, REPO.lower())[0]["operation"].endswith(f"::{good}")
    for bad in (f"push:-1:{head}::adopted", f"push::{head}::unissued", f"push:1:{head}::ADOPTED",
                f"push:1:{head}::adopted\x00", f"push:1:{head}::unissuéd", f"push:1:{head}::adopted ",
                f"push:1:{head}::", f"push:1:{head}::adopted:sent"):
        _set_ledger("UPDATE admission SET operation = ? WHERE id = ?", bad, entry["id"])
        with admission._ledger() as conn:
            with pytest.raises(admission.Unresolved):
                admission._entries(conn, REPO.lower())


def test_setting_is_read_from_the_shared_root_under_the_workers_environment(exact, monkeypatch, tmp_path):
    """The setting's one source is the shared root's own config.yaml, read through the canonical raw primitive, also
    under the worker's exact environment (its own board and file pinned, its card set, a profile home under the root
    with its own config.yaml): the root naming the repository gives it while the profile names nothing; the profile
    naming it gives none while the root names nothing, has no file, an empty file, invalid YAML or a list at its top,
    maps it to 0 or -1, or the primitive raises. The root's file, read here on its own, gives the same answer; the
    worker's pins are unchanged."""
    import yaml

    from hermes_cli import config
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, root, profile_home = facts["kb"], facts["root"], facts["worker"]["profile_home"]
    pins = {key: os.environ[key] for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                             "HERMES_HOME")}
    assert kb.kanban_home() == root and pins["HERMES_HOME"] == str(profile_home)

    def named(home: Path) -> frozenset:
        """The names ``home``'s own config.yaml maps to exactly true, read here without the module."""
        delivery = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["kanban"]["delivery"]
        return frozenset(name.lower() for name, on in (delivery.get("admission") or {}).items() if on is True)

    _admission(profile_home)  # the profile names nothing; the root, as _two_deliveries wrote it, names the repository
    assert named(root) == {REPO.lower()} and named(profile_home) == frozenset()
    assert admission.admission_repositories() == named(root)
    _admission(root)
    _admission(profile_home, REPO)  # from here on only the profile names it
    assert named(root) == frozenset() and named(profile_home) == {REPO.lower()}
    assert admission.admission_repositories() == named(root) == frozenset()
    (root / "config.yaml").unlink()  # missing
    assert admission.admission_repositories() == frozenset()
    for text in ("", "kanban: [\n", f'- kanban:\n    delivery:\n      admission:\n        "{REPO}": true\n'):
        (root / "config.yaml").write_text(text, encoding="utf-8")  # empty, invalid YAML, a list at the top
        assert admission.admission_repositories() == frozenset()
    for value in ("0", "-1"):
        (root / "config.yaml").write_text(
            f'kanban:\n  delivery:\n    enabled: true\n    exact_base: true\n    admission:\n      "{REPO}": {value}\n',
            encoding="utf-8")
        assert admission.admission_repositories() == named(root) == frozenset()
    _admission(root, REPO)

    def unreadable(*args, **kwargs):
        raise OSError("unreadable")
    with monkeypatch.context() as patch:
        patch.setattr(config, "read_user_config_raw", unreadable)  # where the module reads the root's file
        assert admission.admission_repositories() == frozenset()
    assert admission.admission_repositories() == named(root) == {REPO.lower()}
    assert {key: os.environ[key] for key in pins} == pins


# --- the review fence: the dispatcher asks the admission module before it claims a review card ------------------------


def _asked(monkeypatch) -> list:
    """Each question the dispatcher's ready loop asks the admission module, with the module's answer: (card, yes).
    Before the fence existed nothing was asked, and the list stays empty."""
    from hermes_cli import kanban_delivery_admission as admission

    asked, question = [], getattr(admission, "review_may_start", None)

    def spy(conn, card):
        answer = question(conn, card)
        asked.append((card, answer))
        return answer
    monkeypatch.setattr(admission, "review_may_start", spy, raising=False)
    return asked


def _ready_review(kb, host: Host, db: Path, name: str, tid: str, head: str) -> tuple:
    """The admitted delivery's CI passes: its one review card, ready and not yet launched. Returns (pull, card)."""
    number = _pull_of(host, tid)
    host.pass_ci(head)
    _tick(kb, host, db, name)  # CI is green: the review card
    [card] = _review_cards(kb, db, head)
    assert card["status"] == "ready" and host.of("review_start", number) == []
    return number, card


def _card_row(db: Path, card: str) -> list:
    return [(row["status"], row["claim_lock"], row["current_run_id"]) for row in _raw(
        db, "SELECT status, claim_lock, current_run_id FROM tasks WHERE id = ?", card)]


def test_review_fence_refuses_while_another_delivery_holds_the_slot(exact, host, monkeypatch, tmp_path):
    """B holds the slot: B's board passed first after A's deadline, parked A and held A's review card, and an operator
    made that card ready again. On each pass of A's board the dispatcher asks, the module says no, and the card is not
    claimed or launched: it stays ready and unclaimed, with no event written on it, and the host's log shows no review
    start of A."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid, a_head = facts["a"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number, card = _ready_review(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE board = 'alpha'")
    _tick(kb, host, dbs["beta"], "beta")  # B's board first: A parked for its deadline, its card held, B granted
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "progress_deadline"), ("beta", "active", "granted")]
    assert _held(kb, dbs["alpha"], card["id"])
    conn = kb.connect(db_path=dbs["alpha"])
    try:
        kb.unblock_task(conn, card["id"])
    finally:
        conn.close()
    assert _card_row(dbs["alpha"], card["id"]) == [("ready", None, None)]
    events = _raw(dbs["alpha"], "SELECT id, kind FROM task_events WHERE task_id = ? ORDER BY id", card["id"])
    asked, seen = _asked(monkeypatch), _seen_by_post_tick(monkeypatch, dbs["alpha"], card["id"])
    for _ in range(2):
        _tick(kb, host, dbs["alpha"], "alpha")
    assert host.of("review_start", a_number) == [] and _runs(dbs["alpha"], card["id"]) == []
    assert asked == [(card["id"], False)] * 2 and seen == [("ready", None, None)] * 2
    assert _card_row(dbs["alpha"], card["id"]) == [("ready", None, None)]
    assert _raw(dbs["alpha"], "SELECT id, kind FROM task_events WHERE task_id = ? ORDER BY id", card["id"]) == events
    assert [(e["board"], e["state"]) for e in _ledger(root)] == [("alpha", "parked"), ("beta", "active")]
    assert not host.unhandled


def test_review_fence_refuses_past_the_progress_deadline(exact, host, monkeypatch, caplog):
    """The holder's review card is ready when its progress deadline is reached, read at the second: the module says
    no and names the deadline, the card is not claimed or launched, and the same pass's post-tick step finds it ready
    and unclaimed, parks the holder for its deadline and holds the card."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = ? WHERE id = ?", int(time.time()), entry["id"])
    asked, seen = _asked(monkeypatch), _seen_by_post_tick(monkeypatch, db, card["id"])
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _tick(kb, host, db, "default")
    assert host.of("review_start", number) == [] and _runs(db, card["id"]) == []
    assert asked == [(card["id"], False)] and seen == [("ready", None, None)]
    assert [record.getMessage() for record in caplog.records if card["id"] in record.getMessage()] == [
        f"kanban delivery admission: review card {card['id']} is not launched now: "
        f"admission_lost: delivery {entry['delivery_id']} is past its progress deadline"]
    assert [(e["state"], e["reason"]) for e in _ledger(root)] == [("parked", "progress_deadline")]
    assert _held(kb, db, card["id"]) and not host.unhandled


@pytest.mark.parametrize("pause", ["board_paused", "board_inactive"])
def test_review_fence_refuses_while_the_delivery_is_paused(exact, host, monkeypatch, tmp_path, pause):
    """A holds the slot within its deadline and its review card is ready when its board is paused by its owner, or
    made inactive under strict activation: the module says no, the card is not claimed or launched, and the same
    pass's post-tick step finds it ready and unclaimed, parks A for that pause and holds the card."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid, a_head = facts["a"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number, card = _ready_review(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    if pause == "board_paused":
        kb.write_board_metadata("alpha", dispatch_paused_by_owner=True)
    else:
        monkeypatch.setattr(admission, "_activation_required", lambda: True)
        kb.write_board_metadata("alpha", dispatch_enabled=False)
    asked, seen = _asked(monkeypatch), _seen_by_post_tick(monkeypatch, dbs["alpha"], card["id"])
    _tick(kb, host, dbs["alpha"], "alpha")
    assert host.of("review_start", a_number) == [] and _runs(dbs["alpha"], card["id"]) == []
    assert asked == [(card["id"], False)] and seen == [("ready", None, None)]
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root) if e["board"] == "alpha"] == [
        ("alpha", "parked", pause)]
    assert _held(kb, dbs["alpha"], card["id"]) and not host.unhandled


def test_review_fence_launches_the_holders_review_within_its_deadline(exact, host, monkeypatch, tmp_path):
    """A holds the slot within its deadline and nothing is paused: the module says yes, and the dispatcher claims and
    launches A's review card once, as today; the host's log shows the one review start, naming the card and its run."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid, a_head = facts["a"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number, card = _ready_review(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    asked = _asked(monkeypatch)
    [start] = _launch_reviews(kb, host, dbs["alpha"], "alpha", a_number, a_head)
    assert start["card"] == card["id"] and asked == [(card["id"], True)]
    assert [(e["board"], e["state"]) for e in _ledger(root) if e["board"] == "alpha"] == [("alpha", "active")]
    assert not host.unhandled


def test_review_fence_with_admission_off_dispatches_as_today(exact, host, monkeypatch):
    """F5 (0df2f9d3): with admission off (the default: no repository named, no ledger), a pass claims and launches the
    same ready cards in the same order as today. Ordinary cards, with no idempotency key, another key, or a review key
    of a creator other than the kernel's, never reach the admission module: while the ready loop handles them no
    question is asked and no admission path is resolved. Round 4 (facts point 9 a): with the setting naming no
    repository, the review card made by the kernel's own creation path is claimed as main claims it too, with no
    question and no read of the setting's file, and no admission file or directory is made."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    number, card = _ready_review(kb, host, db, "default", tid, head)
    conn = kb.connect(db_path=db)
    try:  # ordinary cards above and below the review card's priority: the order is the claim order
        high, keyed, alike, low = (
            kb.create_task(conn, title=f"plain {name}", assignee=REVIEWER, priority=card["priority"] + step, **extra)
            for name, step, extra in (
                ("high", 2, {}), ("keyed", 1, {"idempotency_key": "plain:keyed"}),
                ("alike", -1, {"idempotency_key": f"review:{tid}:{head}:R99", "created_by": "someone"}),
                ("low", -2, {"idempotency_key": "plain:low", "created_by": "kanban-delivery"})))
    finally:
        conn.close()
    question, trace, ran = admission.review_may_start, [], []

    def asking(conn, card_id):
        trace.append(("ask", card_id))
        conn.set_trace_callback(ran.append)
        try:
            answer = question(conn, card_id)
        finally:
            conn.set_trace_callback(None)
        trace.append(("answer", card_id, answer))
        return answer
    monkeypatch.setattr(admission, "review_may_start", asking)
    for name in ("ledger_path", "_guard_path", "_open", "_took_part", "admission_repositories", "applies", "retained",
                 "governs", "holder_of", "_standing", "_published_row", "board_store", "paused"):
        def tripped(*args, _real=getattr(admission, name), _name=name, **kwargs):
            trace.append(("touch", _name))
            return _real(*args, **kwargs)
        monkeypatch.setattr(admission, name, tripped)
    launch = _reviewer_launch(host)

    def recorded(task, workspace, board=None):
        trace.append(("launch", task.id))
        return launch(task, workspace, board)
    conn = kb.connect(db_path=db)
    try:
        kb.dispatch_once(conn, board="default", spawn_fn=recorded)
    finally:
        conn.close()
    last = max(index for index, step in enumerate(trace) if step[0] == "launch")
    assert trace[:last + 1] == [
        ("launch", high), ("launch", keyed), ("launch", card["id"]), ("launch", alike), ("launch", low)]
    assert ran == [] and [e["card"] for e in host.of("review_start", number)] == [card["id"]]
    assert host.unhandled == [("launch", high), ("launch", keyed), ("launch", alike), ("launch", low)]
    assert not admission.ledger_path().exists() and not admission._guard_path(REPO.lower()).parent.exists()


def test_review_fence_launches_a_review_from_before_admission(exact, host, monkeypatch):
    """A delivery published before admission was switched on, whose review card is ready once a ledger exists that
    does not know it: it is no delivery the ledger governs (as for its review and merge), so the module says yes and
    its review is launched as today."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _admission(root, REPO)
    with admission._ledger():
        pass  # made by another delivery's pass: the ledger exists and holds nothing of this one
    assert admission.ledger_path().is_file() and _ledger(root) == []
    asked = _asked(monkeypatch)
    [start] = _launch_reviews(kb, host, db, "default", number, head)
    assert start["card"] == card["id"] and asked == [(card["id"], True)] and not host.unhandled


def test_review_fence_fails_closed_for_that_card_only(exact, host, monkeypatch):
    """The ledger cannot be read safely (its file is no SQLite database) while the holder's review card and a plain
    card are ready: the pass does not crash, the review card is not claimed or launched and stays ready and
    unclaimed, and the plain card is claimed and launched as today without reaching the module (F5)."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    conn = kb.connect(db_path=db)
    try:
        plain = kb.create_task(conn, title="plain work", assignee=REVIEWER)
    finally:
        conn.close()
    admission.ledger_path().write_bytes(b"\0not a ledger\0" * 64)
    asked = _asked(monkeypatch)
    _tick(kb, host, db, "default")
    assert host.of("review_start", number) == [] and _runs(db, card["id"]) == []
    assert _card_row(db, card["id"]) == [("ready", None, None)]
    assert asked == [(card["id"], False)]
    assert host.unhandled == [("launch", plain)] and len(_runs(db, plain)) == 1


def test_review_fence_holds_under_the_workers_environment(exact, host, monkeypatch, tmp_path, caplog):
    """Under the worker's exact environment (its own board and file pinned, its card set, a profile home under the
    root): on A's own board's pass after A's deadline, the module reads the root's ledger and A's board through the
    root's registry and says no, so the host's log shows no review start of A; the same pass parks A, holds its card
    and grants B on the other board. Once B is published in its slot and its CI passes, the module says yes for B's
    review card, launched once as the host's log shows. The worker's pins and board set are unchanged and nothing of
    admission is made under its profile."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    pins = {key: os.environ[key] for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                             "HERMES_HOME")}
    boards = sorted(path.name for path in (root / "kanban" / "boards").iterdir())
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number, a_card = _ready_review(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE board = 'alpha'")
    asked = _asked(monkeypatch)
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _tick(kb, host, dbs["alpha"], "alpha")  # the holder's own board passes first
    assert host.of("review_start", a_number) == [] and asked == [(a_card["id"], False)]
    assert any(a_card["id"] in record.getMessage() and "past its progress deadline" in record.getMessage()
               for record in caplog.records)
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "progress_deadline"), ("beta", "active", "granted")]
    assert _held(kb, dbs["alpha"], a_card["id"])
    _tick(kb, host, dbs["beta"], "beta")  # B published in its slot
    b_number, b_card = _ready_review(kb, host, dbs["beta"], "beta", b_tid, b_head)
    [start] = _launch_reviews(kb, host, dbs["beta"], "beta", b_number, b_head)
    assert start["card"] == b_card["id"] and asked == [(a_card["id"], False), (b_card["id"], True)]
    assert host.of("review_start", a_number) == [] and not host.unhandled
    assert {key: os.environ[key] for key in pins} == pins
    assert Path(kb.kanban_db_path()) == facts["worker"]["own_db"]
    assert admission.ledger_path() == root / "kanban" / "delivery-admission.db"
    assert not (facts["worker"]["profile_home"] / "kanban").exists()
    assert sorted(path.name for path in (root / "kanban" / "boards").iterdir()) == boards
    # F3 (round 2): the root's participation marker and one enrollment marker per delivery the ledger recorded, read
    # against names computed here from the ledger's own entries
    locks = root / "kanban" / "admission-locks"
    enrolled = {"enrolled-" + hashlib.sha256(f"{e['board']}\0{e['delivery_id']}".encode()).hexdigest()
                for e in _ledger(root)}
    assert len(enrolled) == 2 and (locks / (hashlib.sha256(REPO.lower().encode()).hexdigest() + ".init.lock")).exists()
    assert {path.name for path in locks.iterdir() if path.name.startswith("enrolled-")} == enrolled


def test_review_fence_question_input_cases(exact, host, monkeypatch):
    """The module's one question, asked directly, for each input it reads. Yes for a card that is no delivery review
    card (a missing, empty, NUL or multibyte id, a plain card), with no ledger (nothing read or made), and for the
    holder's own review within its deadline as the unchanged delivery code stored the card, its event and the entry,
    also (round 2) with no publish receipt, the ledger's record naming its repository. No for every doubt: (facts
    point 9 e) a creation receipt of its published row's delivery, head and pull request whose cards leave the card
    out (none, or only its id with a NUL or multibyte tail); an event payload that is empty, null, malformed, NUL, no object or
    names no list of cards; a receipt naming the card with a delivery that is not its published row's (negative,
    zero, text, true, unknown, missing, two of them) or (F3) another head or pull request; a key whose source is
    empty, NUL or multibyte; a deadline at zero, at the second
    or negative (an entry this version never writes); a paused board (but yes, as on main, with exact base off and no
    admission setting: facts point 9 a); a ledger of another
    version or (F2) naming two holders, a ledger read or path that raises, a closed connection; (F2) a ledger moved
    away or of zero bytes while the participation marker is on disk, which the question neither makes nor
    initializes. Nothing is written: the card stays ready and unclaimed and the entry as it was."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    conn = kb.connect(db_path=db)
    try:
        plain = kb.create_task(conn, title="plain work", assignee=REVIEWER)
        [event] = _raw(db, "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = "
                           "'delivery_review_cards_created'", tid)
        stored, key = json.loads(event["payload"]), card["idempotency_key"]

        def ask(card_id=card["id"], on=conn):
            return admission.review_may_start(on, card_id)

        def payload(text) -> None:
            _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?", text, event["id"])
        assert ask() is True
        for other in ("t_00000000", "", "t_\0", "t_ä€", plain):
            assert ask(other) is True, other
        for other in ({**stored, "cards": []}, {**stored, "cards": [card["id"] + "\0"]},
                      {**stored, "cards": [card["id"] + "ä"]}):  # 9 e: its row's own receipt leaves the card out
            payload(json.dumps(other))
            assert ask() is False, other
        for broken in ({**stored, "cards": card["id"]}, {**stored, "cards": None},
                       {key_: value for key_, value in stored.items() if key_ != "cards"}, [stored],
                       {**stored, "head": ZEROS}, {**stored, "pull_request_number": stored["pull_request_number"] + 1},
                       {**stored, "delivery_id": -1}, {**stored, "delivery_id": 0},
                       {**stored, "delivery_id": str(stored["delivery_id"])}, {**stored, "delivery_id": True},
                       {**stored, "delivery_id": 10 ** 6},
                       {key_: value for key_, value in stored.items() if key_ != "delivery_id"}):
            payload(json.dumps(broken))
            assert ask() is False, broken
        for text in ("", None, "{not json", event["payload"] + "\0", "ä€"):
            payload(text)
            assert ask() is False, text
        payload(json.dumps({**stored, "cards": ["t_ä€", "t_\0", *stored["cards"]]}))
        assert ask() is True  # other text in the list does not hide the card
        payload(event["payload"])
        _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)", tid,
             "delivery_review_cards_created", json.dumps({**stored, "delivery_id": stored["delivery_id"] + 1}), 0)
        assert ask() is False  # two deliveries name the card
        _raw(db, "DELETE FROM task_events WHERE id > ? AND task_id = ? AND kind = 'delivery_review_cards_created'",
             event["id"], tid)
        assert ask() is True
        for broken in (kd.REVIEW_KEY_PREFIX, key.replace(tid, tid + "\0"), key.replace(tid, "t_ä€")):
            _raw(db, "UPDATE tasks SET idempotency_key = ? WHERE id = ?", broken, card["id"])
            assert ask() is False, broken
        _raw(db, "UPDATE tasks SET idempotency_key = ? WHERE id = ?", key, card["id"])
        receipts = _raw(db, "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'delivery_published'", tid)
        _raw(db, "UPDATE task_events SET payload = json_set(payload, '$.repository', NULL) WHERE task_id = ? "
                 "AND kind = 'delivery_published'", tid)
        assert ask() is True  # F4 (round 2): no receipt; the ledger's record of the delivery names its repository
        for receipt in receipts:
            _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?", receipt["payload"], receipt["id"])
        assert ask() is True
        for until in (0, int(time.time()), -1):
            _set_ledger("UPDATE admission SET progress_until = ? WHERE id = ?", until, entry["id"])
            assert ask() is False, until
        _set_ledger("UPDATE admission SET progress_until = ? WHERE id = ?", entry["progress_until"], entry["id"])
        kb.write_board_metadata("default", dispatch_paused_by_owner=True)
        assert ask() is False
        kb.write_board_metadata("default", dispatch_paused_by_owner=False)
        _setting(root, "false")  # exact base off and no admission setting: admission off for it (facts point 9 a)
        assert ask() is True
        _admission(root, REPO)
        assert ask() is True
        _set_ledger("PRAGMA user_version = 2")
        assert ask() is False
        _set_ledger(f"PRAGMA user_version = {admission.SCHEMA_VERSION}")
        _set_ledger("DROP INDEX admission_holder")  # F2: a ledger naming two holders of the repository
        _set_ledger("INSERT INTO admission (repository, board, source_task_id, delivery_id, approval_run_id, head, "
                    "candidate, generation, seq, state, reason, enqueued_at, granted_at, progress_until, updated_at, "
                    "operation) SELECT repository, board, source_task_id || 'x', delivery_id + 1, approval_run_id, "
                    "head, candidate, generation, seq + 1, state, reason, enqueued_at, granted_at, progress_until, "
                    "updated_at, operation FROM admission WHERE id = ?", entry["id"])
        assert ask() is False
        _set_ledger("DELETE FROM admission WHERE id != ?", entry["id"])
        _set_ledger("CREATE UNIQUE INDEX admission_holder ON admission(repository) "
                    "WHERE state IN ('active', 'reconciling')")
        assert ask() is True

        def unreadable(*args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")
        with monkeypatch.context() as patch:
            patch.setattr(admission, "_entries", unreadable)
            assert ask() is False and ask(plain) is True
        with monkeypatch.context() as patch:
            patch.setattr(admission, "ledger_path", unreadable)
            assert ask() is False and ask(plain) is True
        closed = kb.connect(db_path=db)
        closed.close()
        assert ask(on=closed) is False
        ledger, moved = admission.ledger_path(), admission.ledger_path().with_name("moved-away.db")
        ledger.rename(moved)
        assert admission._took_part(REPO.lower())  # F2: the participation marker is on disk
        assert ask() is False and ask(plain) is True and not ledger.exists()  # nothing made
        ledger.write_bytes(b"")
        assert ask() is False and ask(plain) is True and ledger.stat().st_size == 0  # nothing initialized
        ledger.unlink()
        moved.rename(ledger)
        assert ask() is True
    finally:
        conn.close()
    assert _card_row(db, card["id"]) == [("ready", None, None)] and _runs(db, card["id"]) == []
    assert [(e["state"], e["progress_until"]) for e in _ledger(root)] == [("active", entry["progress_until"])]
    assert host.of("review_start", number) == []


def test_review_fence_delivery_reads_that_fail(exact, host, monkeypatch):
    """The delivery row the question reads on the tick's own connection (F3: the board-local records of the card's
    own board): a delivery row with no pull request number, a publish receipt naming an empty, NUL or multibyte
    repository, a read of the row that raises, and a connection that names no board file (an in-memory copy, for
    which the kernel's connect would open the pinned board instead) are each a no for the review card, and no other
    connection is opened; a plain card stays yes. Nothing is written: the card stays ready and unclaimed."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    conn, copy = kb.connect(db_path=db), sqlite3.connect(":memory:")
    try:
        plain = kb.create_task(conn, title="plain work", assignee=REVIEWER)
        [delivery] = _raw(db, "SELECT id, pull_request_number FROM kanban_deliveries WHERE source_task_id = ?", tid)
        assert admission.review_may_start(conn, card["id"]) is True
        _raw(db, "UPDATE kanban_deliveries SET pull_request_number = NULL WHERE id = ?", delivery["id"])
        assert admission.review_may_start(conn, card["id"]) is False  # no published row
        _raw(db, "UPDATE kanban_deliveries SET pull_request_number = ? WHERE id = ?", delivery["pull_request_number"],
             delivery["id"])
        assert admission.review_may_start(conn, card["id"]) is True
        receipts = _raw(db, "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'delivery_published'", tid)
        for repository in ("", REPO + "\0", "ä€/" + REPO.split("/")[1]):  # the receipt's name: empty, NUL, multibyte
            for receipt in receipts:
                _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?",
                     json.dumps({**json.loads(receipt["payload"]), "repository": repository}), receipt["id"])
            assert admission.review_may_start(conn, card["id"]) is False, repository
        for receipt in receipts:
            _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?", receipt["payload"], receipt["id"])
        assert admission.review_may_start(conn, card["id"]) is True

        def unreadable(*args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")
        conn.set_authorizer(lambda action, table, *rest: sqlite3.SQLITE_DENY if table == "kanban_deliveries"
                            else sqlite3.SQLITE_OK)  # the read of the delivery row raises
        assert admission.review_may_start(conn, card["id"]) is False
        assert admission.review_may_start(conn, plain) is True
        conn.set_authorizer(None)
        assert admission.review_may_start(conn, card["id"]) is True
        conn.backup(copy)
        copy.row_factory = sqlite3.Row
        assert kb._conn_main_db_path(copy) is None
        opened = []
        with monkeypatch.context() as patch:
            patch.setattr(admission.kb, "connect_closing", lambda *args, **kwargs: opened.append(kwargs) or unreadable())
            assert admission.review_may_start(copy, card["id"]) is False
            assert admission.review_may_start(copy, plain) is True
        assert opened == []  # the pinned board is never read in place of the tick's own
    finally:
        copy.close()
        conn.close()
    assert _card_row(db, card["id"]) == [("ready", None, None)] and _runs(db, card["id"]) == []
    assert [(e["state"], e["progress_until"]) for e in _ledger(root)] == [("active", entry["progress_until"])]
    assert host.of("review_start", number) == []


@pytest.mark.linux_only
def test_review_fence_unreadable_ledger_fails_closed(exact, host, monkeypatch):
    """The ledger file cannot be read (no permission): the holder's review card is not launched; a plain card is.
    F6 (359e72e9): Linux only, and the root check runs inside the test, so importing this file calls no POSIX API."""
    from hermes_cli import kanban_delivery_admission as admission

    if os.geteuid() == 0:  # windows-footgun: ok — linux_only test, never run on Windows
        pytest.skip("root reads any file: an unreadable ledger cannot be made here")
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    conn = kb.connect(db_path=db)
    try:
        plain = kb.create_task(conn, title="plain work", assignee=REVIEWER)
        admission.ledger_path().chmod(0)
        try:
            assert admission.review_may_start(conn, card["id"]) is False
            assert admission.review_may_start(conn, plain) is True
        finally:
            admission.ledger_path().chmod(0o600)
    finally:
        conn.close()


@pytest.mark.parametrize(("case", "expected"), [
    ("own_entry", "entry"), ("retained", None), ("unknown_delivery", "waiting"), ("not_applying", None),
    ("never_took_part", None), ("missing", "waiting"), ("directory", "waiting"), ("empty", "waiting"),
    ("other_version", "waiting"), ("negative_deadline", "waiting"), ("two_holders", "waiting"), ("parked", "waiting"),
    ("open_entry_of_its_source", "waiting"), ("read_raises", "waiting"), ("repository_empty", "waiting"),
    ("repository_nul", "waiting"), ("repository_multibyte", "waiting"), ("no_repository_unknown", "waiting"),
    ("no_repository_known", "entry"), ("no_repository_open_entry_of_its_source", "waiting"),
    ("no_repository_drained", None), ("no_repository_two_repositories", "waiting"), ("record_lost", "waiting"),
    ("no_repository_record_lost", "waiting"), ("record_lost_never_marked", "waiting"), ("default_mode", None)])
def test_review_fence_holder_of_read_only_cases(exact, host, monkeypatch, case, expected):
    """The owner's decision: holder_of(..., read_only=True), the slot decision the review fence takes, asked directly
    about the admitted delivery of the default board. It returns that delivery's own active entry as the unchanged
    delivery code wrote it (a record of the previous version); None for a repository admission is off for, with or
    without a holder (facts point 9 a), and so with no ledger read for one that never took part; Waiting for a
    missing ledger, a directory or a zero-byte file, a ledger of another version, an entry this version never writes
    (a negative deadline), two holders, its own entry parked, an open entry of its source that is not its own, a read
    that raises and a repository text that is empty or has a NUL or multibyte characters. F4 (round 2), no repository
    (its publish receipt pruned): the delivery's own record, or its source's open one, names the repository (its own
    entry; Waiting for an open entry of its source; None once drained with admission off), records of two
    repositories are Waiting. Facts point 7: a delivery the ledger holds no record of is Waiting while its enrollment
    marker or its repository's participation marker (an admitted repository's, with no repository) is on disk, so
    also when the previous version, which made no enrollment marker, enrolled it. No read-only answer calls an opener, writer or slot reader of the ledger, or creates, removes or changes an
    admission path (the ledger, its -journal, -wal and -shm siblings, the admission-locks directory and its files).
    Without the keyword the default mode is today's: governs, then the opener, which creates and initializes a missing
    ledger while admission is on."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    [row] = _raw(db, "SELECT * FROM kanban_deliveries WHERE id = ?", entry["delivery_id"])
    ledger, locks = admission.ledger_path(), admission._guard_path("").parent
    repository = None if case.startswith("no_repository") else {
        "never_took_part": "other/never", "repository_empty": "", "repository_nul": REPO + "\0",
        "repository_multibyte": "ä€/" + REPO.split("/")[1]}.get(case, REPO)
    if case in ("unknown_delivery", "no_repository_unknown"):
        row = {**row, "id": row["id"] + 1, "source_task_id": "t_unknown"}
    elif case.endswith("open_entry_of_its_source"):
        row = {**row, "id": row["id"] + 1}  # a later delivery of the source whose entry still holds the slot
    if case in ("missing", "directory", "never_took_part", "default_mode"):
        ledger.unlink()
    if case == "directory":
        ledger.mkdir()
    elif case == "empty":
        ledger.write_bytes(b"")
    elif case == "other_version":
        _set_ledger("PRAGMA user_version = 2")
    elif case == "negative_deadline":
        _set_ledger("UPDATE admission SET progress_until = -1 WHERE id = ?", entry["id"])
    elif case in ("parked", "not_applying", "no_repository_drained"):
        _set_ledger("UPDATE admission SET state = 'parked', reason = 'progress_deadline' WHERE id = ?", entry["id"])
    elif case == "no_repository_two_repositories":
        _set_ledger("INSERT INTO admission (repository, board, source_task_id, delivery_id, approval_run_id, head, "
                    "candidate, generation, seq, state, reason, enqueued_at, granted_at, progress_until, updated_at, "
                    "operation) SELECT 'other/repository', board, source_task_id || 'x', delivery_id, approval_run_id, head, "
                    "candidate, generation, seq, state, reason, enqueued_at, granted_at, progress_until, updated_at, "
                    "operation FROM admission WHERE id = ?", entry["id"])
    elif case.endswith("record_lost") or case == "record_lost_never_marked":
        _set_ledger("DELETE FROM admission WHERE id = ?", entry["id"])
        if case == "record_lost_never_marked":
            admission._enrollment_marker("default", entry["delivery_id"]).unlink()
    elif case == "two_holders":
        _set_ledger("DROP INDEX admission_holder")
        _set_ledger("INSERT INTO admission (repository, board, source_task_id, delivery_id, approval_run_id, head, "
                    "candidate, generation, seq, state, reason, enqueued_at, granted_at, progress_until, updated_at, "
                    "operation) SELECT repository, board, source_task_id || 'x', delivery_id + 1, approval_run_id, "
                    "head, candidate, generation, seq + 1, state, reason, enqueued_at, granted_at, progress_until, "
                    "updated_at, operation FROM admission WHERE id = ?", entry["id"])
    elif case == "read_raises":
        def unreadable(*args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")
        monkeypatch.setattr(admission, "_entries", unreadable)
    if case in ("retained", "not_applying", "no_repository_drained"):
        _admission(root)  # admission switched off
    assert admission._took_part(REPO.lower()) and not admission._took_part("other/never")

    def files() -> dict:
        paths = [ledger.with_name(ledger.name + end) for end in ("", "-journal", "-wal", "-shm")] + [locks]
        paths += sorted(locks.iterdir()) if locks.is_dir() else []
        return {str(path): (info.st_mode, info.st_size, info.st_mtime_ns)
                for path in paths if os.path.lexists(path) for info in [path.lstat()]}
    called, before = [], files()
    for name in ("_open", "_ledger", "slots", "_standing", "retained", "governs", "operation_guard"):
        def tripped(*args, _real=getattr(admission, name), _name=name, **kwargs):
            called.append(_name)
            return _real(*args, **kwargs)
        monkeypatch.setattr(admission, name, tripped)
    try:
        if case == "default_mode":
            found = admission.holder_of(db, row, repository)
        else:
            found = admission.holder_of(db, row, repository, read_only=True)
    except admission.Waiting:
        found = "waiting"
    assert found == (entry if expected == "entry" else expected)
    if case == "default_mode":  # as today: governs, then its opener made and initialized the missing ledger
        assert called == ["governs", "_ledger", "_open"] and str(ledger) not in before and ledger.is_file()
        assert _ledger(root) == []
    else:
        assert called == [] and files() == before


# --- review round 1 of the fence (findings F1 to F5): each through a real dispatcher pass ----------------------------


def test_review_fence_deadline_reached_during_its_reads_launches_nothing(exact, host, monkeypatch):
    """F1 (1982256b): the clock is one second inside the holder's progress deadline when the ready loop asks about its
    review card, and reaches the deadline during a read the question makes (its board's pause and metadata). The
    clock is compared last, so the answer is no: the spawn callback is never called, and the card is ready and
    unclaimed when the same pass's post-tick step runs, which parks the holder for its deadline and holds the card."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    until = int(time.time()) + 600
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = ? WHERE id = ?", until, entry["id"])
    clock, stopped, spawned = [until - 1], admission._stopped, []

    class Clock:
        @staticmethod
        def time():
            return clock[0]

    def read_while_the_clock_moves(board):
        found = stopped(board)
        clock[0] = until  # the deadline is reached during this read
        return found
    monkeypatch.setattr(admission, "time", Clock)
    monkeypatch.setattr(admission, "_stopped", read_while_the_clock_moves)
    asked, seen = _asked(monkeypatch), _seen_by_post_tick(monkeypatch, db, card["id"])
    touched = _untouched(monkeypatch)
    conn = kb.connect(db_path=db)
    try:
        kb.dispatch_once(conn, board="default", spawn_fn=lambda *args, **kwargs: spawned.append(args))
    finally:
        conn.close()
    assert spawned == [] and asked == [(card["id"], False)] and seen == [("ready", None, None)] and touched == []
    assert host.of("review_start", number) == [] and _runs(db, card["id"]) == [] and clock == [until]
    assert [(e["state"], e["reason"]) for e in _ledger(root)] == [("parked", "progress_deadline")]
    assert _held(kb, db, card["id"])


def _untouched(monkeypatch) -> list:
    """F2 and the owner's decision: what the dispatcher's question touches while it runs (nothing may be): each call
    of the ledger's openers, writers and slot readers, each call of holder_of without read_only=True, and each
    admission path the question creates, removes or changes: the ledger, its -journal, -wal and -shm siblings, and the
    admission-locks directory with its files (existence, mode, size and mtime_ns before and after each question). The
    post-tick step's own calls are not recorded."""
    from hermes_cli import kanban_delivery_admission as admission

    inside, touched, question, holder = [], [], admission.review_may_start, admission.holder_of

    def files() -> dict:
        ledger, locks = admission.ledger_path(), admission._guard_path("").parent
        paths = [ledger.with_name(ledger.name + end) for end in ("", "-journal", "-wal", "-shm")] + [locks]
        paths += sorted(locks.iterdir()) if locks.is_dir() else []
        return {str(path): (info.st_mode, info.st_size, info.st_mtime_ns)
                for path in paths if os.path.lexists(path) for info in [path.lstat()]}

    def asking(conn, card):
        before = files()
        inside.append(card)
        try:
            return question(conn, card)
        finally:
            inside.pop()
            after = files()
            touched.extend(path for path in sorted(before.keys() | after.keys()) if before.get(path) != after.get(path))
    for name in ("_open", "_ledger", "slots", "_standing", "retained", "governs", "operation_guard"):
        def tripped(*args, _real=getattr(admission, name), _name=name, **kwargs):
            if inside:
                touched.append(_name)
            return _real(*args, **kwargs)
        monkeypatch.setattr(admission, name, tripped)

    def holder_of(*args, **kwargs):
        if inside and kwargs.get("read_only") is not True:
            touched.append("holder_of")
        return holder(*args, **kwargs)
    monkeypatch.setattr(admission, "holder_of", holder_of)
    monkeypatch.setattr(admission, "review_may_start", asking)
    return touched


def _ledger_state() -> str:
    from hermes_cli import kanban_delivery_admission as admission

    path = admission.ledger_path()
    if not os.path.lexists(path):
        return "missing"
    return "directory" if path.is_dir() else f"{path.stat().st_size} bytes"


@pytest.mark.parametrize("state", ["missing", "directory", "empty"])
def test_review_fence_without_a_readable_ledger_after_participation(exact, host, monkeypatch, state):
    """F2 (65cce5aa): the holder took part (its participation marker is on disk) and then its ledger is missing, a
    directory or of zero bytes: through dispatch its review card is not claimed or launched. When the same pass's
    post-tick step starts, the card is ready and unclaimed and the ledger path is as it was: the question created,
    opened for writing or initialized nothing."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    assert admission._took_part(REPO.lower())
    ledger = admission.ledger_path()
    ledger.rename(ledger.with_name("moved-away.db"))
    if state == "directory":
        ledger.mkdir()
    elif state == "empty":
        ledger.write_bytes(b"")
    before, asked, seen, step = _ledger_state(), _asked(monkeypatch), [], kd.publish_step
    touched = _untouched(monkeypatch)

    def observed(db_path):
        seen.append((_card_row(db, card["id"]), _ledger_state()))
        return step(db_path)
    monkeypatch.setattr(kd, "publish_step", observed)
    _tick(kb, host, db, "default")
    assert asked == [(card["id"], False)] and seen[0] == ([("ready", None, None)], before) and touched == []
    assert before == {"missing": "missing", "directory": "directory", "empty": "0 bytes"}[state]
    assert host.of("review_start", number) == [] and _runs(db, card["id"]) == []


def test_review_fence_refuses_a_review_whose_receipt_names_another_head(exact, host, monkeypatch):
    """F3 (a71db5ce): the creation receipt that names the holder's review card carries another head than the card's
    key and its published row: through dispatch the card is not claimed or launched, and it is ready and unclaimed
    when the post-tick step starts."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    [event] = _raw(db, "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = "
                       "'delivery_review_cards_created'", tid)
    assert card["id"] in json.loads(event["payload"])["cards"]
    _raw(db, "UPDATE task_events SET payload = ? WHERE id = ?",
         json.dumps({**json.loads(event["payload"]), "head": ZEROS}), event["id"])
    asked, seen = _asked(monkeypatch), _seen_by_post_tick(monkeypatch, db, card["id"])
    _tick(kb, host, db, "default")
    assert asked == [(card["id"], False)] and seen == [("ready", None, None)]
    assert host.of("review_start", number) == [] and _runs(db, card["id"]) == []


def _pruned(kb, db: Path, tid: str) -> None:
    """Event retention as the previous version ran it, once the done source card's events are 31 days old: the real
    gc_events with its default age (which, F1 of round 3, keeps the publish receipt), then the publish receipt deleted
    as that version's retention deleted it: its publish and creation receipts are gone (a record of that version)."""
    _raw(db, "UPDATE task_events SET created_at = created_at - ? WHERE task_id = ?", 31 * 24 * 3600, tid)
    conn = kb.connect(db_path=db)
    try:
        assert kb.gc_events(conn) > 0
    finally:
        conn.close()
    _raw(db, "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_published'", tid)
    assert [kind for kind, _ in _events(kb, tid, db) if kind in (
        "delivery_published", "delivery_review_cards_created")] == []


def test_review_fence_launches_a_pruned_review_the_ledger_never_knew(exact, host, monkeypatch):
    """F4 (232b49cb): a delivery that never took part (published with admission off) has its review card ready while a
    valid ledger left from past use (initialized, no entry of it) exists, and event retention has pruned its source
    card's receipts: through dispatch the review is launched, as on main (round 4, facts point 9 a: with no repository
    named, claimed with no question)."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    number, card = _ready_review(kb, host, db, "default", tid, head)
    with admission._ledger():
        pass  # the valid, inactive ledger
    _pruned(kb, db, tid)
    asked, touched = _asked(monkeypatch), _untouched(monkeypatch)
    [start] = _launch_reviews(kb, host, db, "default", number, head)
    assert start["card"] == card["id"] and asked == [] and _ledger(root) == [] and touched == []
    assert not host.unhandled


def test_review_fence_refuses_a_governed_review_whose_delivery_is_unresolved(exact, host, monkeypatch):
    """F4 (232b49cb; round 2, 8ae372fc): the holder's slot parked for its deadline while admission still applies, its
    held review card made ready again by its owner, and event retention prunes its source card's receipts, so its
    publish receipt no longer names the repository: the delivery's own ledger record names it, governed, and that
    entry holds no slot. Through dispatch the card is not claimed or launched, and it is ready and unclaimed when the
    post-tick step starts."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE id = ?", entry["id"])
    _tick(kb, host, db, "default")
    assert [(e["state"], e["reason"]) for e in _ledger(root)] == [("parked", "progress_deadline")]
    conn = kb.connect(db_path=db)
    try:
        kb.unblock_task(conn, card["id"])
    finally:
        conn.close()
    _pruned(kb, db, tid)
    asked, seen = _asked(monkeypatch), _seen_by_post_tick(monkeypatch, db, card["id"])
    touched = _untouched(monkeypatch)
    _tick(kb, host, db, "default")
    assert asked == [(card["id"], False)] and seen == [("ready", None, None)] and touched == []
    assert host.of("review_start", number) == [] and _runs(db, card["id"]) == []


# --- review round 2: the decision under the claim's own lock, the launch boundary, lost records, drained repositories --

import hashlib  # noqa: E402


class _Clock:
    """The admission module's clock, moved by a test: ``now[0]``."""

    def __init__(self, now: int) -> None:
        self.now = [now]

    def time(self) -> int:
        return self.now[0]


def _deadline_soon(monkeypatch, entry: dict) -> tuple:
    """The holder's progress deadline 600 s away and the admission clock one second inside it. Returns (until, clock)."""
    from hermes_cli import kanban_delivery_admission as admission

    until = int(time.time()) + 600
    _set_ledger("UPDATE admission SET progress_until = ? WHERE id = ?", until, entry["id"])
    clock = _Clock(until - 1)
    monkeypatch.setattr(admission, "time", clock)
    return until, clock


def _dispatch(kb, db: Path, spawned: list, conn=None, **limits) -> None:
    """One dispatcher pass of the default board whose spawn callback only records what it is called with. ``limits``
    are the dispatcher's own limits on running workers (``max_in_progress``); none unless a test gives one."""
    own = conn is None
    conn = kb.connect(db_path=db) if own else conn
    try:
        kb.dispatch_once(conn, board="default", spawn_fn=lambda *args, **kwargs: spawned.append(args), **limits)
    finally:
        if own:
            conn.close()


def test_review_fence_ledger_contention_refuses_at_once(exact, host, monkeypatch):
    """F5 (round 2, 0d2c33c3): the ledger is held in the exclusive phase of a write by another connection while the
    holder's review card and a plain card behind it are ready: the review is refused at once (its read does not wait),
    it is ready and unclaimed, and the plain card is launched in the same pass, all well before the old ten-second
    wait. The lock is released when the post-tick step starts."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    conn = kb.connect(db_path=db)
    try:
        plain = kb.create_task(conn, title="plain work", assignee=REVIEWER, priority=card["priority"] - 1)
    finally:
        conn.close()
    lock = sqlite3.connect(str(admission.ledger_path()), isolation_level=None)
    lock.execute("BEGIN EXCLUSIVE")
    seen, step, started = [], kd.publish_step, time.monotonic()

    def observed(db_path):
        if not seen:
            seen.append((time.monotonic() - started, _card_row(db, card["id"]), list(host.unhandled)))
            lock.execute("ROLLBACK")
        return step(db_path)
    monkeypatch.setattr(kd, "publish_step", observed)
    asked = _asked(monkeypatch)
    try:
        _tick(kb, host, db, "default")
    finally:
        lock.close()
    [(elapsed, row, launched)] = seen
    assert elapsed < 2 and row == [("ready", None, None)] and launched == [("launch", plain)]
    assert asked == [(card["id"], False)] and host.of("review_start", number) == [] and _runs(db, card["id"]) == []


@pytest.mark.parametrize("receipts", ["present", "pruned"])
def test_review_fence_launches_a_drained_review_with_or_without_its_receipts(exact, host, monkeypatch, receipts):
    """F4 (round 2, 8ae372fc): the holder's slot parked for its deadline (its card held), admission was switched off,
    and the owner made the card ready again: the repository has drained. With its source card's receipts present, and
    with them pruned by event retention, the review is launched as on main (round 4, facts point 9 a: with no
    repository named, claimed with no question)."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _return_used(root)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE id = ?", entry["id"])
    _tick(kb, host, db, "default")
    assert [(e["state"], e["reason"]) for e in _ledger(root)] == [("parked", "progress_deadline")]
    assert _held(kb, db, card["id"])
    _admission(root)
    conn = kb.connect(db_path=db)
    try:
        kb.unblock_task(conn, card["id"])
    finally:
        conn.close()
    if receipts == "pruned":
        _pruned(kb, db, tid)
    asked = _asked(monkeypatch)
    [start] = _launch_reviews(kb, host, db, "default", number, head)
    assert start["card"] == card["id"] and asked == []


def test_review_fence_deadline_reached_while_the_claim_waits_for_the_board_lock(exact, host, monkeypatch):
    """F1 (round 2, 84351356): an ordinary writer holds the board's write lock when the ready loop claims the holder's
    review card, and the progress clock reaches the deadline before it lets go. The question is asked under the
    claim's own lock, so the answer is no: no claim, no run, no event, no spawn, and the card's row is as it was when
    the post-tick step starts."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    until, clock = _deadline_soon(monkeypatch, entry)
    claim, step, spawned, seen = kb.claim_task, kd.publish_step, [], []

    def board_state():
        return (_raw(db, "SELECT * FROM tasks WHERE id = ?", card["id"]),
                _raw(db, "SELECT * FROM task_events WHERE task_id = ?", card["id"]), _runs(db, card["id"]))
    before = board_state()

    def writer(locked):
        other = sqlite3.connect(str(db), timeout=30, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            locked.set()
            time.sleep(0.5)
            clock.now[0] = until
            other.execute("ROLLBACK")
        finally:
            other.close()

    def contended(conn, task_id, **kwargs):
        if task_id != card["id"]:
            return claim(conn, task_id, **kwargs)
        locked = threading.Event()
        thread = threading.Thread(target=writer, args=(locked,))
        thread.start()
        try:
            assert locked.wait(10)
            return claim(conn, task_id, **kwargs)
        finally:
            thread.join(WAIT)

    def observed(db_path):
        seen.append(board_state())
        return step(db_path)
    monkeypatch.setattr(kb, "claim_task", contended)
    monkeypatch.setattr(kd, "publish_step", observed)
    asked = _asked(monkeypatch)
    _dispatch(kb, db, spawned)
    assert spawned == [] and asked == [(card["id"], False)] and clock.now == [until]
    assert seen == [before] and before[0][0]["status"] == "ready" and before[2] == []
    assert host.of("review_start", number) == []


@pytest.mark.parametrize("status", ["archived", "blocked"])
def test_review_fence_source_paused_while_the_ledger_is_read(exact, host, monkeypatch, status):
    """F1 (round 2, 84351356): the source card is archived, or leaves done, while the question reads the ledger: every
    board read the answer depends on comes after the ledger's, so the answer is no: no claim, no spawn, and the card is
    ready and unclaimed when the post-tick step starts."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    read, spawned, changed = admission._read_ledger, [], []
    conn = kb.connect(db_path=db)

    def read_while_the_source_pauses(repository):
        found = read(repository)
        if not changed:
            changed.append(conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid)).rowcount)
        return found
    monkeypatch.setattr(admission, "_read_ledger", read_while_the_source_pauses)
    asked, seen = _asked(monkeypatch), _seen_by_post_tick(monkeypatch, db, card["id"])
    try:
        _dispatch(kb, db, spawned, conn)
    finally:
        conn.close()
    assert changed == [1] and spawned == [] and asked == [(card["id"], False)] and seen == [("ready", None, None)]
    assert _runs(db, card["id"]) == [] and host.of("review_start", number) == []


def test_review_fence_deadline_reached_during_the_worktree_preparation(exact, host, monkeypatch):
    """F2 (round 2, 05d12300), facts points 8 and 10: the claim is admitted one second inside the deadline, and the
    deadline is reached while the real worktree is prepared, after the claim committed. Nothing asks again: the review
    is spawned and runs on, its one run open, no failure counted and no reclaimed event, and the post-tick step parks
    the holder for its deadline and does not hold the started card."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _return_used(root)
    until, clock = _deadline_soon(monkeypatch, entry)
    prepare, spawned, prepared = kb._resolve_worktree_workspace, [], []

    def preparing(task, **kwargs):
        found = prepare(task, **kwargs)
        prepared.append(task.id)
        clock.now[0] = until
        return found
    monkeypatch.setattr(kb, "_resolve_worktree_workspace", preparing)
    failures = _raw(db, "SELECT consecutive_failures, last_failure_error FROM tasks WHERE id = ?", card["id"])
    asked = _asked(monkeypatch)
    _dispatch(kb, db, spawned)
    assert prepared == [card["id"]] and [task.id for task, *_ in spawned] == [card["id"]]
    assert asked == [(card["id"], True)] and clock.now == [until]
    [run] = _runs(db, card["id"])
    assert run["ended_at"] is None and _card_row(db, card["id"])[0][0] == "running"
    assert _raw(db, "SELECT consecutive_failures, last_failure_error FROM tasks WHERE id = ?", card["id"]) == failures
    assert _raw(db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'reclaimed'", card["id"]) == []
    assert [(e["state"], e["reason"]) for e in _ledger(root)] == [("parked", "progress_deadline")]
    assert not _held(kb, db, card["id"])


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_review_fence_lost_ledger_record_stays_refused_across_ticks(exact, host, monkeypatch, tmp_path, state):
    """F3 (round 2, f210eae5): the expired holder took part and was enrolled; its ledger is missing, or of zero bytes:
    on its board's tick its review is refused. A normal pass of the other board then makes a current-version ledger
    with the other board's delivery and none of the holder's; on the holder's next tick its still-ready review is
    refused again: its enrollment marker proves its record was lost."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    a_tid, a_head = facts["a"]
    _tick(kb, host, dbs["alpha"], "alpha")
    a_number, card = _ready_review(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE board = 'alpha'")
    assert admission._took_part(REPO.lower())
    ledger = admission.ledger_path()
    ledger.rename(ledger.with_name("moved-away.db"))
    if state == "empty":
        ledger.write_bytes(b"")
    step, asked = kd.publish_step, _asked(monkeypatch)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the holder's board: its dispatcher alone
    _tick(kb, host, dbs["alpha"], "alpha")
    monkeypatch.setattr(kd, "publish_step", step)
    _tick(kb, host, dbs["beta"], "beta")  # a normal pass of the other board
    probe = sqlite3.connect(ledger)
    try:
        assert probe.execute("PRAGMA user_version").fetchone()[0] == admission.SCHEMA_VERSION
    finally:
        probe.close()
    assert [entry["board"] for entry in _ledger(root)] == ["beta"]
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)
    _tick(kb, host, dbs["alpha"], "alpha")  # the holder's next tick
    assert asked == [(card["id"], False)] * 2 and _card_row(dbs["alpha"], card["id"]) == [("ready", None, None)]
    assert host.of("review_start", a_number) == [] and _runs(dbs["alpha"], card["id"]) == []


def test_review_fence_enrollment_marker_cases(exact, host, monkeypatch):
    """F3 (round 2): the enrollment marker of a delivery, named from its board and its id only, made when the ledger
    records the delivery and never removed. Names: distinct, ASCII and with no NUL for multibyte and NUL boards and
    zero and negative ids, next to the participation markers. A delivery whose ledger record is gone is refused while
    its marker is on disk (also when the marker's stat raises) and launched as today when it never had one; a
    registration whose marker cannot be made records nothing. Facts point 7: without its marker it is refused all
    the same while its repository's participation marker is on disk (a record of the previous version)."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    names = {admission._enrollment_marker(board, delivery).name for board, delivery in (
        ("alpha", 1), ("alpha", 2), ("beta", 1), ("älpha", 1), ("al\0pha", 1), ("alpha", 0), ("alpha", -1))}
    assert len(names) == 7 and all(name.startswith("enrolled-") and name.isascii() and "\0" not in name
                                   for name in names)
    assert admission._enrollment_marker("alpha", 1).parent == root / "kanban" / "admission-locks"
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    touch, failed = Path.touch, []

    def failing(path, *args, **kwargs):
        if path.name.startswith("enrolled-"):
            failed.append(path.name)
            raise OSError(5, "the marker cannot be made")
        return touch(path, *args, **kwargs)
    monkeypatch.setattr(Path, "touch", failing)
    _tick(kb, host, db, "default")  # the marker cannot be made: the ledger records nothing
    assert failed and _ledger(root) == [] and _pull_of(host, tid) is None
    monkeypatch.setattr(Path, "touch", touch)
    _tick(kb, host, db, "default")
    [entry] = _ledger(root)
    marker = admission._enrollment_marker("default", entry["delivery_id"])
    assert entry["state"] == "active" and marker.is_file() and marker.stat().st_size == 0
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _set_ledger("DELETE FROM admission")
    conn = kb.connect(db_path=db)
    try:
        assert admission.review_may_start(conn, card["id"]) is False  # its record lost, its marker on disk

        class Raising:
            def exists(self):
                raise PermissionError("the marker cannot be read")
        real = admission._enrollment_marker
        monkeypatch.setattr(admission, "_enrollment_marker", lambda board, delivery_id: Raising())
        assert admission.review_may_start(conn, card["id"]) is False
        monkeypatch.setattr(admission, "_enrollment_marker", real)
        marker.unlink()  # enrolled by the previous version, which made none: its repository took part
        assert admission._took_part(REPO.lower()) and admission.review_may_start(conn, card["id"]) is False
    finally:
        conn.close()


@pytest.mark.parametrize("answer", ["yes", "no", "none", "one", "raises"])
def test_review_fence_claim_admit_cases(exact, answer):
    """F1 (round 2): claim_task's ``admit``, asked once with the claim's own connection and card, inside the claim's
    write transaction (another connection cannot take the board's write lock) right before its compare-and-swap.
    Only True claims; False, None, 1 and a question that raises claim nothing and write nothing on the board (the
    card, its events and its runs as they were), and the claim returns None without raising."""
    kb, root, repo, gh = exact
    db = root / "kanban.db"
    conn = kb.connect(db_path=db)
    try:
        card = kb.create_task(conn, title="plain work", assignee=REVIEWER)
    finally:
        conn.close()

    def board_state():
        return (_raw(db, "SELECT * FROM tasks WHERE id = ?", card), _raw(db, "SELECT * FROM task_events WHERE "
                "task_id = ?", card), _raw(db, "SELECT * FROM task_runs WHERE task_id = ?", card))
    before, seen = board_state(), []

    def admit(on, task_id):
        other = sqlite3.connect(str(db), timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
            locked = False
        except sqlite3.OperationalError:
            locked = True
        finally:
            other.close()
        seen.append((on is conn, task_id, on.in_transaction, locked))
        if answer == "raises":
            raise sqlite3.OperationalError("disk I/O error")
        return {"yes": True, "no": False, "none": None, "one": 1}[answer]
    conn = kb.connect(db_path=db)
    try:
        claimed = kb.claim_task(conn, card, admit=admit)
    finally:
        conn.close()
    assert seen == [(True, card, True, True)]
    if answer == "yes":
        assert claimed.id == card and _card_row(db, card)[0][0] == "running" and len(_runs(db, card)) == 1
    else:
        assert claimed is None and board_state() == before


@pytest.mark.parametrize("failure", ["raises", "moved"])
def test_review_fence_claimed_review_is_not_given_back_after_its_claim(exact, host, monkeypatch, caplog, failure):
    """Was F2 (round 2), the launch boundary's give-back that fails; facts points 8 and 10 remove that boundary. The
    deadline is reached while the claimed review's worktree is prepared, and closing a run of the card would raise or
    the claim moved (another lock on the card): nothing of admission asks again or touches the card after its claim,
    so the review is spawned, no run of it is closed, no warning names it, and when the post-tick step starts the
    board holds what the claim wrote (the card running under a claim, its one run open, no reclaimed event)."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    until, clock = _deadline_soon(monkeypatch, entry)
    prepare, end_run, step, spawned, raised, seen = (kb._resolve_worktree_workspace, kb._end_run, kd.publish_step,
                                                     [], [], [])

    def preparing(task, **kwargs):
        found = prepare(task, **kwargs)
        clock.now[0] = until
        if failure == "moved":
            _raw(db, "UPDATE tasks SET claim_lock = 'elsewhere' WHERE id = ?", task.id)
        return found

    def unclosable(conn, task_id, **kwargs):
        if failure == "raises" and task_id == card["id"] and not raised:
            raised.append(task_id)
            raise sqlite3.OperationalError("disk I/O error")
        return end_run(conn, task_id, **kwargs)

    def observed(db_path):
        seen.append((_card_row(db, card["id"]), [run["ended_at"] for run in _runs(db, card["id"])], _raw(
            db, "SELECT kind FROM task_events WHERE task_id = ? AND kind = 'reclaimed'", card["id"])))
        return step(db_path)
    monkeypatch.setattr(kb, "_resolve_worktree_workspace", preparing)
    monkeypatch.setattr(kb, "_end_run", unclosable)
    monkeypatch.setattr(kd, "publish_step", observed)
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _dispatch(kb, db, spawned)
    [([(status, lock, run)], ended, reclaimed)] = seen
    assert [task.id for task, *_ in spawned] == [card["id"]] and raised == [] and clock.now == [until]
    assert status == "running" and lock == ("elsewhere" if failure == "moved" else lock) and lock is not None
    assert run is not None and ended == [None] and reclaimed == []
    assert not any(card["id"] in record.getMessage() for record in caplog.records)


# --- replacement card: the closed defect list (facts point 9), each through dispatch_once with disposable boards ----

def _plain(kb, db: Path, card: dict, step: int) -> str:
    """A plain card of the reviewer, ``step`` above (or below) the review card's priority."""
    conn = kb.connect(db_path=db)
    try:
        return kb.create_task(conn, title=f"plain {step}", assignee=REVIEWER, priority=card["priority"] + step)
    finally:
        conn.close()


def _card_state(db: Path, card: str) -> tuple:
    """Everything of the card on its board: its whole row, its events and its runs."""
    return (_raw(db, "SELECT * FROM tasks WHERE id = ?", card), _raw(db, "SELECT * FROM task_events WHERE task_id = ?",
            card), _raw(db, "SELECT * FROM task_runs WHERE task_id = ?", card))


_MAIN_READY = ("SELECT id, assignee FROM tasks WHERE status = 'ready' AND claim_lock IS NULL AND task_kind = 'work' "
               "ORDER BY priority DESC, created_at ASC")


@pytest.mark.parametrize("off", ["progress_none", "no_setting", "other_repository"])
def test_review_fence_admission_off_claims_spawns_and_reads_as_main(exact, host, monkeypatch, off):
    """Point 9 a, over the whole dispatcher pass: the holder's review card is ready while the ledger still holds its
    entry active and past its progress deadline, and admission is then off for its repository: PROGRESS_SECONDS None,
    no repository in the setting, or only another one, the configuration loaded as the dispatcher's last tick left
    it. One pass claims and spawns the plain card above it, the review card and the plain card below it, in that
    order, each claim as main's (no admission question, so no savepoint). The pass runs main's ready query, opens no
    config file, and reaches no ledger, admission-locks directory or marker. It runs no statement main does not, but,
    with only another repository named, the one listing of the board's ready review cards that finds that
    repository's reviews (POINT_TABLE Conflicts)."""
    import builtins
    import io
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli.config import load_config

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE id = ?", entry["id"])
    high, low = _plain(kb, db, card, 1), _plain(kb, db, card, -1)
    if off == "progress_none":
        monkeypatch.setattr(admission, "PROGRESS_SECONDS", None)
    else:
        _admission(root, *(["other/repo"] if off == "other_repository" else []))
    load_config()  # the configuration as the dispatcher's last tick left it loaded
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    passing, opened, touched, claims, ran, spawned = [], [], [], [], [], []
    real_open, claim, config = builtins.open, kb.claim_task, os.path.realpath(root / "config.yaml")

    def opening(file, *args, **kwargs):
        if passing and isinstance(file, (str, os.PathLike)) and os.path.realpath(file) == config:
            opened.append(file)
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", opening)
    monkeypatch.setattr(io, "open", opening)
    for name in ("ledger_path", "_guard_path", "_took_part", "_enrollment_marker", "_read_ledger", "_open", "_ledger",
                 "holder_of", "retained", "governs", "applies", "paused", "admission_repositories", "_reviewed_row",
                 "review_may_start"):
        def tripped(*args, _real=getattr(admission, name), _name=name, **kwargs):
            if passing:
                touched.append(_name)
            return _real(*args, **kwargs)
        monkeypatch.setattr(admission, name, tripped)

    def claiming(conn, task_id, **kwargs):
        claims.append((task_id, "admit" in kwargs))
        return claim(conn, task_id, **kwargs)
    monkeypatch.setattr(kb, "claim_task", claiming)
    conn = kb.connect(db_path=db)
    try:
        conn.set_trace_callback(ran.append)
        passing.append(True)
        _dispatch(kb, db, spawned, conn=conn)
    finally:
        passing.clear()
        conn.set_trace_callback(None)
        conn.close()
    assert [task.id for task, *_ in spawned] == [high, card["id"], low]
    assert claims == [(high, False), (card["id"], False), (low, False)]
    assert opened == [] and touched == []
    assert ran.count(_MAIN_READY) == 1 and [statement for statement in ran if any(word in statement for word in (
        "claim_admission", "created_by", "idempotency_key", "kanban_deliveries AS d", "delivery_review_cards_created"))
                                           ] == ([admission._FENCE_LISTING.replace("?", "'" + json.dumps(
                                               [high, card["id"], low]) + "'")] if off == "other_repository" else [])
    assert [run["ended_at"] for run in _runs(db, card["id"])] == [None]


def test_review_fence_launches_a_pruned_review_of_a_repository_never_named(exact, host, monkeypatch):
    """Points 9 a and 9 c: a delivery of a repository that never enrolled (published with no admission setting) has
    its genuine review card ready, the board's own event retention has removed its source card's receipts, another
    repository is then named in the setting with PROGRESS_SECONDS set, and there is no shared ledger yet. One
    dispatcher pass launches main's order, the review between the two plain cards, and reads no ledger, admission-
    locks directory or marker: its publish receipt, which retention keeps (F1, round 3), keeps it on main's path."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _retained(kb, db, tid)
    _admission(root, "other/repo")
    assert admission._bounded() and not os.path.lexists(admission.ledger_path())
    high, low = _plain(kb, db, card, 1), _plain(kb, db, card, -1)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    passing, touched, spawned = [], [], []
    for name in ("ledger_path", "_guard_path", "_took_part", "_enrollment_marker", "_read_ledger", "_open", "_ledger",
                 "holder_of", "retained", "governs"):
        def tripped(*args, _real=getattr(admission, name), _name=name, **kwargs):
            if passing:
                touched.append(_name)
            return _real(*args, **kwargs)
        monkeypatch.setattr(admission, name, tripped)
    passing.append(True)
    _dispatch(kb, db, spawned)
    passing.clear()
    assert [task.id for task, *_ in spawned] == [high, card["id"], low] and touched == []
    assert [run["ended_at"] for run in _runs(db, card["id"])] == [None]
    assert not os.path.lexists(admission.ledger_path())


@pytest.mark.parametrize("pause", ["delivery_off", "exact_base_off"])
def test_review_fence_refuses_a_rebuilt_ledger_review_while_admission_is_paused(exact, host, monkeypatch, pause):
    """Points 6 and 9 c: the holder's repository is still named in the setting, its ledger was made again with no
    entry of the delivery while its participation marker is on disk (the delivery's record stored by the previous
    version, so no enrollment marker), and the owner then switched delivery or exact base off, so admission does not
    apply and the ledger holds no owner. The drained shortcut does not decide: one dispatcher pass refuses the review
    and leaves it exactly as it was (no run, no failure count, no event), and claims and spawns the plain card below
    it in the same pass."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    admission._enrollment_marker("default", entry["delivery_id"]).unlink()  # the previous version made none
    ledger = admission.ledger_path()
    ledger.rename(ledger.with_name("moved-away.db"))
    with admission._ledger():
        pass  # made again: valid, with no entry of the delivery
    (root / "config.yaml").write_text("\n".join([
        "kanban:", "  delivery:", f"    enabled: {'false' if pause == 'delivery_off' else 'true'}",
        f"    exact_base: {'false' if pause == 'exact_base_off' else 'true'}", "    admission:",
        f'      "{REPO}": true']) + "\n", encoding="utf-8")
    assert admission._took_part(REPO.lower()) and _ledger(root) == [] and not admission.applies(REPO)
    plain = _plain(kb, db, card, -1)
    before = _card_state(db, card["id"])
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [plain] and asked == [(card["id"], False)]
    assert _card_state(db, card["id"]) == before and host.of("review_start", number) == []


@pytest.mark.parametrize("state", ["never_used", "made_again"])
def test_review_fence_refuses_a_review_whose_enrollment_cannot_be_proved(exact, host, monkeypatch, state):
    """Point 9 c: admission applies to the repository and the review card's enrollment cannot be proved: there is no
    ledger and no admission directory at all (switched on after the delivery was published), or the ledger was made
    again with no entry of the delivery while its repository's participation marker is on disk and the delivery has
    no enrollment marker (its record stored by the previous version). One dispatcher pass refuses that review alone:
    it is left exactly as it was, and the plain card below it is claimed and spawned in the same pass; no admission
    file is made or changed."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    if state == "never_used":
        _admission(root)
        db = root / "kanban.db"
        tid, head = _approved(kb, repo, "solo")
        _registered(db, tid, repo)
        _tick(kb, host, db, "default")
        number, card = _ready_review(kb, host, db, "default", tid, head)
        _admission(root, REPO)
        assert not os.path.lexists(admission.ledger_path()) and not admission._guard_path("").parent.exists()
    else:
        db, tid, head, entry = _solo(kb, host, root, repo)
        number, card = _ready_review(kb, host, db, "default", tid, head)
        admission._enrollment_marker("default", entry["delivery_id"]).unlink()  # the previous version made none
        ledger = admission.ledger_path()
        ledger.rename(ledger.with_name("moved-away.db"))
        with admission._ledger():
            pass  # made again: valid, with no entry of the delivery
        assert admission._took_part(REPO.lower()) and _ledger(root) == []
    plain = _plain(kb, db, card, -1)
    before = _card_state(db, card["id"])
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, touched, spawned = _asked(monkeypatch), _untouched(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [plain] and asked == [(card["id"], False)] and touched == []
    assert _card_state(db, card["id"]) == before and host.of("review_start", number) == []
    if state == "never_used":
        assert not os.path.lexists(admission.ledger_path()) and not admission._guard_path("").parent.exists()


def test_review_fence_refused_review_is_left_as_it_was_and_a_claimed_one_runs_on(exact, host, monkeypatch):
    """Point 9 d (and point 10): the holder's review card and a plain card below it are ready, the holder one second
    inside its progress deadline. The deadline is first reached before the claim: the one pass refuses the review
    inside its claim and leaves the card exactly as it was (its whole row, so no failure counted, its events, no
    run), and the plain card is claimed and spawned in that pass. Back inside the deadline, it is then reached while
    the claimed review's worktree is prepared: nothing refuses the review after its claim committed, so no refused
    review leaves a run or an event; it is spawned and its one run stays open."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    plain = _plain(kb, db, card, -1)
    until, clock = _deadline_soon(monkeypatch, entry)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    before, asked, spawned = _card_state(db, card["id"]), _asked(monkeypatch), []
    clock.now[0] = until
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [plain] and asked == [(card["id"], False)]
    assert _card_state(db, card["id"]) == before
    prepare = kb._resolve_worktree_workspace

    def preparing(task, **kwargs):
        found = prepare(task, **kwargs)
        clock.now[0] = until
        return found
    monkeypatch.setattr(kb, "_resolve_worktree_workspace", preparing)
    clock.now[0] = until - 1
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [plain, card["id"]] and asked[1:] == [(card["id"], True)]
    [run] = _runs(db, card["id"])
    assert run["ended_at"] is None and _card_row(db, card["id"])[0][0] == "running" and clock.now == [until]
    assert _raw(db, "SELECT kind FROM task_events WHERE task_id = ? AND kind = 'reclaimed'", card["id"]) == []


def _receipt(kb, db: Path, task: str, payload: dict) -> None:
    """A creation receipt appended to ``task``'s events as the delivery step appends one."""
    conn = kb.connect(db_path=db)
    try:
        with kb.write_txn(conn):
            kb._append_event(conn, task, "delivery_review_cards_created", payload)
    finally:
        conn.close()


@pytest.mark.parametrize("receipt", ["names_it_elsewhere", "omits_it", "unreadable_elsewhere", "masked",
                                     "other_number", "unexplained_head"])
def test_review_fence_refuses_a_review_its_receipts_disagree_with(exact, host, monkeypatch, receipt):
    """Point 9 e: the holder's review card is ready within its deadline and its key and published row agree, but a
    creation receipt disagrees: one on another card's events names the review card (its key names another source),
    the delivery's own receipt at that head and pull request lists other cards only, one on another card's events
    names the review card and cannot be read, a second receipt of the delivery at the row's head and pull request
    leaves the card out beside the one that names it (masked), a receipt of the delivery at the row's head names
    another pull request and leaves the card out, or (F5, round 3, 78da010b) a receipt of the delivery at another head
    leaves the card out while no publication of that head before the row's current one explains it. One dispatcher
    pass refuses the review and leaves it exactly as it was; the plain card below it is claimed and spawned in the
    same pass."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    plain = _plain(kb, db, card, -1)
    if receipt == "omits_it":
        _raw(db, "UPDATE task_events SET payload = json_set(payload, '$.cards', json('[]')) WHERE task_id = ? AND "
             "kind = 'delivery_review_cards_created'", tid)
    elif receipt == "unreadable_elsewhere":
        _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)", plain,
             "delivery_review_cards_created", '{"cards": [' + json.dumps(card["id"]) + "]", 0)  # cut short
    elif receipt in ("masked", "other_number"):
        _receipt(kb, db, tid, {"delivery_id": entry["delivery_id"], "head": head, "pull_request_number": number + (
            receipt == "other_number"), "cards": [plain]})
    elif receipt == "unexplained_head":
        _receipt(kb, db, tid, {"delivery_id": entry["delivery_id"], "head": "e" * 40, "pull_request_number": number,
                               "cards": [plain]})
    else:
        _receipt(kb, db, plain, {"delivery_id": entry["delivery_id"], "head": head, "pull_request_number": number,
                                 "cards": [card["id"]]})
    before = _card_state(db, card["id"])
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [plain] and asked == [(card["id"], False)]
    assert _card_state(db, card["id"]) == before and host.of("review_start", number) == []


@pytest.mark.parametrize("receipts", ["earlier_head", "pruned"])
def test_review_fence_launches_the_holders_review_beside_its_earlier_or_pruned_receipts(exact, host, monkeypatch,
                                                                                       receipts):
    """Point 9 e, what the published row proves: the holder's review card is ready within its deadline. The delivery
    keeps a creation receipt of an earlier head, as the delivery step leaves one when it publishes the same row at a
    new head, which lists that head's card only, and (F5, round 3) its source's publish receipt of that head comes
    before the row's current publication (here re-recorded after it, as the delivery step records each publication);
    or event retention has pruned its source card's receipts as the previous version did. Neither disagrees with the
    row at its head: one dispatcher pass launches the review."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    if receipts == "earlier_head":
        [published] = [payload for kind, payload in _events(kb, tid, db) if kind == "delivery_published"]
        conn = kb.connect(db_path=db)
        try:
            with kb.write_txn(conn):
                kb._append_event(conn, tid, "delivery_published", dict(published, head="e" * 40))
                kb._append_event(conn, tid, "delivery_published", published)
        finally:
            conn.close()
        _receipt(kb, db, tid, {"delivery_id": entry["delivery_id"], "head": "e" * 40, "pull_request_number": number,
                               "cards": ["t_earlier"]})
    else:
        _pruned(kb, db, tid)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [card["id"]] and asked == [(card["id"], True)]
    assert [run["ended_at"] for run in _runs(db, card["id"])] == [None]


@pytest.mark.parametrize("body", ["earlier_layout", "nul", "multibyte", "empty", "missing"])
def test_review_fence_launches_a_review_of_another_repository_whatever_its_body(exact, host, monkeypatch, body):
    """F1 (round 3) input cases of a review card's description, which is no authority: only another repository is
    named, and the holder's review card's body is of an earlier layout with no repository line (a record of a
    previous version), has a NUL or a multibyte character in that line, is empty, or is missing. Its publish receipt
    proves its repository is not named: one dispatcher pass claims it with no question and launches it as on main."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    [task] = _raw(db, "SELECT body FROM tasks WHERE id = ?", card["id"])
    text, line = task["body"], f"Repository: {REPO}\n"
    assert line in text
    changed = {"earlier_layout": text.replace(line, ""), "nul": text.replace(line, f"Repository: {REPO}\0\n"),
               "multibyte": text.replace(line, f"Repository: {REPO}é\n"), "empty": "", "missing": None}[body]
    _raw(db, "UPDATE tasks SET body = ? WHERE id = ?", changed, card["id"])
    _admission(root, "other/repo")
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [card["id"]] and asked == []
    assert [run["ended_at"] for run in _runs(db, card["id"])] == [None]


def test_review_fence_receipt_classification_input_cases(monkeypatch):
    """F1 and F2 (round 3) input cases of the classifying read: the publish receipts' repositories prove a review
    outside admission only when at least one is there and each is a canonical repository the setting does not name;
    a pruned (NULL), empty, NUL, multibyte, malformed or named value, no published row, or text that is no JSON proves
    nothing. No ready card reads nothing; a read that raises asks about every ready card."""
    from hermes_cli import kanban_delivery_admission as admission

    setting = frozenset({"acme/named"})
    assert admission._outside(json.dumps(["acme/other"]), setting)
    assert admission._outside(json.dumps(["Acme/Other", "acme/third"]), setting)
    for value in (json.dumps([]), json.dumps([None]), json.dumps(["acme/other", None]), json.dumps([""]),
                  json.dumps(["acme/other\0"]), json.dumps(["acme/othé"]), json.dumps(["acme/named"]),
                  json.dumps(["ACME/NAMED"]), json.dumps(["acme/other", "acme/named"]), json.dumps([7]),
                  json.dumps([-1]), json.dumps({"acme/other": True}), "[", "", None, b"[]", 0, -1):
        assert not admission._outside(value, setting), value
    monkeypatch.setattr(admission, "_dispatch_setting", lambda: setting)

    class Failing:
        def execute(self, *args):
            raise sqlite3.OperationalError("the board cannot be read")
    assert admission.fenced_reviews(Failing(), []) == frozenset()  # no ready card: no statement
    assert admission.fenced_reviews(Failing(), [{"id": "t_a"}, {"id": "t_b"}]) == {"t_a", "t_b"}


@pytest.mark.parametrize("case", ["missing", "empty", "no_key", "not_a_mapping", "not_true", "nul", "multibyte",
                                  "named", "raises", "overlay", "invalid_yaml"])
def test_review_fence_dispatch_setting_input_cases(exact, monkeypatch, tmp_path, case):
    """F1 (round 4) input cases of the setting as the dispatch tick holds it (the loaded configuration, which is the
    shared root's own file here): the names admission_repositories reads from that file, never fewer. A loaded
    configuration that raises, or a managed overlay that sets the key, reads the root file itself; an unparseable file
    may keep the last loaded names (more cards asked, each answered from the file)."""
    from hermes_cli import config
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    path = root / "config.yaml"
    assert config.get_config_path() == kb.kanban_home() / "config.yaml" == path
    head = "kanban:\n  delivery:\n    enabled: true\n    exact_base: true\n"
    _admission(root, REPO)
    os.utime(path, ns=(path.stat().st_mtime_ns + 10**9,) * 2)  # a new signature for the loaded configuration
    config.load_config()  # F4 (round 3): the tick loads it before the fence, which reads load_config's own entry
    assert admission._dispatch_setting() == {REPO.lower()}
    if case == "missing":
        path.unlink()
    elif case == "empty":
        path.write_text("", encoding="utf-8")
    elif case == "no_key":
        _admission(root)
    elif case == "not_a_mapping":
        path.write_text(head + f'    admission: ["{REPO}"]\n', encoding="utf-8")
    elif case == "not_true":
        path.write_text(head + f'    admission:\n      "{REPO}": "true"\n      "a/b": 1\n      "c/d": 0\n'
                        '      "e/f": -1\n', encoding="utf-8")
    elif case == "nul":
        path.write_text(head + f'    admission:\n      "{REPO}\\0": true\n', encoding="utf-8")
    elif case == "multibyte":
        path.write_text(head + f'    admission:\n      "{REPO}é": true\n', encoding="utf-8")
    elif case == "raises":
        def failing(*args, **kwargs):
            raise OSError("the loaded configuration fails")
        monkeypatch.setattr(config, "get_config_path", failing)
    elif case == "overlay":
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / "config.yaml").write_text(f'kanban:\n  delivery:\n    admission:\n      "{REPO}": false\n',
                                             encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        assert config.load_config()["kanban"]["delivery"]["admission"] == {REPO: False}
    elif case == "invalid_yaml":
        path.write_text("kanban: [\n", encoding="utf-8")
    if path.exists():
        os.utime(path, ns=(path.stat().st_mtime_ns + 10**9,) * 2)  # a new signature for the loaded configuration
    expected = {REPO.lower()} if case in ("named", "raises", "overlay") else frozenset()
    if case != "raises":
        config.load_config()  # as the tick loads it
    assert admission.admission_repositories() == expected
    if case == "invalid_yaml":
        assert admission._dispatch_setting() >= expected
    else:
        assert admission._dispatch_setting() == expected


def test_review_fence_dispatch_setting_holds_under_the_workers_environment(exact, monkeypatch, tmp_path):
    """F1 (round 4) under the worker's exact environment (its own board and file pinned, its card set, a profile home
    under the root with its own config.yaml): the loaded configuration is the profile's, so the dispatch tick's setting
    is the shared root's file, read as admission reads it: the root naming the repository gives it while the profile
    names nothing, and the profile naming it gives none while the root names nothing. The pins are unchanged."""
    from hermes_cli import config
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, root, profile_home = facts["kb"], facts["root"], facts["worker"]["profile_home"]
    pins = {key: os.environ[key] for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                             "HERMES_HOME")}
    assert pins["HERMES_HOME"] == str(profile_home) and config.get_config_path() == profile_home / "config.yaml"
    _admission(profile_home)
    config.load_config()  # F4 (round 3): as the tick loads it, the profile's file
    assert admission._dispatch_setting() == admission.admission_repositories() == {REPO.lower()}
    assert admission.ledger_path().is_relative_to(root) and not admission.ledger_path().is_relative_to(profile_home)
    conn = kb.connect(db_path=facts["worker"]["own_db"])
    try:
        ready = conn.execute("SELECT id, assignee FROM tasks WHERE status = 'ready'").fetchall()
        reviews = _raw(facts["worker"]["own_db"], "SELECT id FROM tasks WHERE status = 'ready' AND created_by = "
                       "'kanban-delivery' AND idempotency_key LIKE 'review:%'")  # the independent count
        assert admission.fenced_reviews(conn, ready) == {row["id"] for row in reviews}
        _admission(root)
        _admission(profile_home, REPO)
        config.load_config()
        assert admission._dispatch_setting() == admission.admission_repositories() == frozenset()
        assert admission.fenced_reviews(conn, ready) == frozenset()
    finally:
        conn.close()
    assert {key: os.environ[key] for key in pins} == pins


# --- review round 3 of the replacement card (findings 4836: F1 to F5) -------------------------------------------------


def _paused_config(root: Path, pause: str) -> None:
    """The root's setting still names the repository while the owner has switched delivery or exact base off."""
    (root / "config.yaml").write_text("\n".join([
        "kanban:", "  delivery:", f"    enabled: {'false' if pause == 'delivery_off' else 'true'}",
        f"    exact_base: {'false' if pause == 'exact_base_off' else 'true'}", "    admission:",
        f'      "{REPO}": true']) + "\n", encoding="utf-8")


@pytest.mark.parametrize("pause", ["delivery_off", "exact_base_off"])
@pytest.mark.parametrize("state", ["queued", "parked"])
def test_review_fence_refuses_a_non_holding_entry_review_while_admission_is_paused(exact, host, monkeypatch, state,
                                                                                    pause):
    """F3 (round 3, 3169271d), points 6 and 9 b: the repository is still named in the setting, the delivery's own
    ledger entry is present but holds no slot (queued, or parked), no entry holds the slot, and the owner has switched
    delivery or exact base off, so admission does not apply. A known entry is no proof that the delivery drained: one
    dispatcher pass asks about the review, refuses it and leaves it exactly as it was, and claims and spawns the plain
    card below it."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _set_ledger("UPDATE admission SET state = ?, reason = ? WHERE id = ?", state,
                "progress_deadline" if state == "parked" else None, entry["id"])
    _paused_config(root, pause)
    assert [e["state"] for e in _ledger(root)] == [state] and not admission.applies(REPO)
    plain = _plain(kb, db, card, -1)
    before = _card_state(db, card["id"])
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [plain] and asked == [(card["id"], False)]
    assert _card_state(db, card["id"]) == before and host.of("review_start", number) == []


def _past_deadline(entry: dict) -> None:
    """The holder's slot past its progress deadline, before any tick parks it."""
    _set_ledger("UPDATE admission SET progress_until = ? WHERE id = ?", int(time.time()) - 5, entry["id"])


def test_review_fence_asks_a_review_that_left_ready_and_returned_before_its_claim(exact, host, monkeypatch):
    """F2 (round 3, b2fa44d0), point 9 b: the holder is past its progress deadline. After the tick read its ready
    cards, its review card leaves ready by the ordinary hold (block_task) and comes back (unblock_task) around the
    tick's classifying read, before its claim. The classification is by what no edit changes (the card's creator and
    key), so the review is still asked inside its claim: refused and not launched; the plain card below it is claimed
    and spawned."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _past_deadline(entry)
    plain = _plain(kb, db, card, -1)
    real, moved = admission.fenced_reviews, []

    def classifying(conn, *args):
        kb.block_task(conn, card["id"], reason="held by its owner")
        try:
            return real(conn, *args)
        finally:
            kb.unblock_task(conn, card["id"])
            moved.append(_raw(db, "SELECT status FROM tasks WHERE id = ?", card["id"])[0]["status"])
    monkeypatch.setattr(admission, "fenced_reviews", classifying)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert moved == ["ready"] and [task.id for task, *_ in spawned] == [plain] and asked == [(card["id"], False)]
    assert host.of("review_start", number) == [] and [run["outcome"] for run in _runs(db, card["id"])] == ["blocked"]
    assert _card_row(db, card["id"]) == [("ready", None, None)]  # only the hold's own run: no claim


@pytest.mark.parametrize("section", ["kanban", "delivery"])
def test_review_fence_holds_when_a_managed_overlay_replaces_a_parent_section(exact, host, monkeypatch, tmp_path,
                                                                            section):
    """F2 (round 3, b2fa44d0): the shared root's file names the holder's repository, and a managed overlay replaces
    the parent section (``kanban``, or ``kanban.delivery``) so the merged configuration holds no admission setting at
    all. The fence still reads the root's own setting: one dispatcher pass asks about the holder's review (past its
    progress deadline), refuses it, and claims and spawns the plain card below it."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli.config import load_config

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _past_deadline(entry)
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(
        "kanban: managed\n" if section == "kanban" else "kanban:\n  delivery: managed\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert admission._setting_in(load_config()) is None and admission.admission_repositories() == {REPO.lower()}
    plain = _plain(kb, db, card, -1)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [plain] and asked == [(card["id"], False)]
    assert host.of("review_start", number) == [] and _runs(db, card["id"]) == []


def _edited(kb, db: Path, card: str, title: str, body) -> None:
    """The dashboard's ordinary edit of a card's title and description (plugin_api.update_task): its statement and its
    'edited' event, in one write transaction; the card's delivery and receipts unchanged."""
    conn = kb.connect(db_path=db)
    try:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET title = ?, body = ? WHERE id = ? AND task_kind = 'work'",
                         (title, body, card))
            conn.execute("INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'edited', NULL, ?)",
                         (card, int(time.time())))
    finally:
        conn.close()


def _retained(kb, db: Path, tid: str) -> None:
    """Event retention, the real gc_events with its default age, once the source card's events are 31 days old: its
    creation receipts are gone and its publish receipt, the kernel's record of the delivery's repository, is kept."""
    _raw(db, "UPDATE task_events SET created_at = created_at - ? WHERE task_id = ?", 31 * 24 * 3600, tid)
    conn = kb.connect(db_path=db)
    try:
        assert kb.gc_events(conn) > 0
    finally:
        conn.close()
    assert [kind for kind, _ in _events(kb, tid, db) if kind in (
        "delivery_published", "delivery_review_cards_created")] == ["delivery_published"]


@pytest.mark.parametrize("direction", ["governed", "exempt"])
def test_review_fence_body_or_title_edit_does_not_change_admission(exact, host, monkeypatch, direction):
    """F1 (round 3, 365677e8), points 6, 9 b and 9 c: a review card's title and description are presentation; its
    repository comes only from the kernel's records (its publish receipt, which event retention keeps). Governed: the
    holder past its progress deadline, refused on one pass, has its description edited to name a repository the
    setting does not name and its title changed: the next pass still asks and refuses it. Exempt: the review of a
    repository never named, its source's receipts through retention, has its description edited to name the one
    repository the setting names (no ledger exists): one pass claims and launches it with the plain cards, in main's
    order, with no question and no ledger read."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    if direction == "governed":
        db, tid, head, entry = _solo(kb, host, root, repo)
        number, card = _ready_review(kb, host, db, "default", tid, head)
        _past_deadline(entry)
    else:
        _admission(root)
        db = root / "kanban.db"
        tid, head = _approved(kb, repo, "solo")
        _registered(db, tid, repo)
        _tick(kb, host, db, "default")
        number, card = _ready_review(kb, host, db, "default", tid, head)
    _retained(kb, db, tid)
    high, low = _plain(kb, db, card, 1), _plain(kb, db, card, -1)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    [task] = _raw(db, "SELECT title, body FROM tasks WHERE id = ?", card["id"])
    assert f"Repository: {REPO}\n" in task["body"]
    if direction == "governed":
        _dispatch(kb, db, spawned)
        assert asked == [(card["id"], False)]
        _edited(kb, db, card["id"], "edited: " + task["title"], task["body"].replace(
            f"Repository: {REPO}\n", "Repository: other/repo\n"))
        _dispatch(kb, db, spawned)
        assert asked == [(card["id"], False)] * 2 and [t.id for t, *_ in spawned] == [high, low]
        assert host.of("review_start", number) == [] and _runs(db, card["id"]) == []
        return
    _admission(root, "other/repo")
    _edited(kb, db, card["id"], "edited: " + task["title"], task["body"].replace(
        f"Repository: {REPO}\n", "Repository: other/repo\n"))
    assert admission._bounded() and not os.path.lexists(admission.ledger_path())
    touched = _untouched(monkeypatch)
    _dispatch(kb, db, spawned)
    assert [t.id for t, *_ in spawned] == [high, card["id"], low] and asked == [] and touched == []
    assert [run["ended_at"] for run in _runs(db, card["id"])] == [None]
    assert not os.path.lexists(admission.ledger_path())


def _traced_pass(kb, db: Path, root: Path) -> dict:
    """One dispatcher pass of the default board, recorded whole: the cards spawned, each claim (card, asked inside
    it), every statement run (its shape: each literal as ?), and each open and stat of a path under the root."""
    import builtins
    import io
    import re

    files, spawned, claims, ran = [], [], [], []
    real = {"open": builtins.open, "stat": os.stat, "lstat": os.lstat}
    under = str(root)

    def noting(kind):
        def call(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)) and os.fspath(file).startswith(under):
                files.append((kind, os.path.relpath(os.fspath(file), under)))
            return real[kind](file, *args, **kwargs)
        return call
    claim = kb.claim_task

    def claiming(conn, task_id, **kwargs):
        claims.append((task_id, "admit" in kwargs))
        return claim(conn, task_id, **kwargs)
    conn = kb.connect(db_path=db)
    try:
        conn.set_trace_callback(ran.append)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(builtins, "open", noting("open"))
            patch.setattr(io, "open", noting("open"))
            patch.setattr(os, "stat", noting("stat"))
            patch.setattr(os, "lstat", noting("lstat"))
            patch.setattr(kb, "claim_task", claiming)
            kb.dispatch_once(conn, board="default", spawn_fn=lambda *args, **kwargs: spawned.append(args[0].id))
        conn.set_trace_callback(None)
    finally:
        conn.close()
    return {"spawned": spawned, "claims": claims, "files": files,
            "statements": [re.sub(r"'(?:[^']|'')*'|\b\d+(?:\.\d+)?\b", "?", statement) for statement in ran]}


@pytest.mark.parametrize("off", ["progress_none", "no_setting", "no_setting_profile_home", "mixed"])
def test_review_fence_admission_off_passes_as_main(exact, host, monkeypatch, off):
    """F4 (round 3, 374e14dc), point 9 a as clarified, over whole dispatcher passes compared with main's pass of the
    same board (the fence reads nothing while PROGRESS_SECONDS is None: main's pass, taken after a first pass warmed
    every cache and restored the board before each pass). The holder's review card is ready between two plain cards,
    its slot past its deadline. Admission off for all repositories (PROGRESS_SECONDS None, or no repository named with
    the shared root's dispatcher): the same claims, spawns, statements, opens and stats as main. No repository named
    with a profile-home dispatcher: the same, but the one residual read of the root's own file (POINT_TABLE
    Conflicts). Mixed, only another repository named: the same claims in the same order with no question, the same
    file reads, and one statement more, the bounded classifying read."""
    import collections
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import config

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _set_ledger("UPDATE admission SET progress_until = 0 WHERE id = ?", entry["id"])
    high, low = _plain(kb, db, card, 1), _plain(kb, db, card, -1)
    _admission(root, *(["other/repo"] if off == "mixed" else []))
    if off == "no_setting_profile_home":
        profile_home = root / "profiles" / "dispatcher"
        profile_home.mkdir(parents=True)
        _admission(profile_home)
        monkeypatch.setenv("HERMES_HOME", str(profile_home))
        assert kb.kanban_home() == root and config.get_config_path() == profile_home / "config.yaml"
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    saved = sqlite3.connect(":memory:")
    board = sqlite3.connect(db)
    board.backup(saved)
    board.close()

    def restored():
        target = sqlite3.connect(db)
        saved.backup(target)
        target.close()
    passes = []
    for bounded in (False, False, off != "progress_none"):
        with pytest.MonkeyPatch.context() as patch:
            if not bounded:
                patch.setattr(admission, "PROGRESS_SECONDS", None)
            passes.append(_traced_pass(kb, db, root))
        if len(passes) < 3:
            restored()
    saved.close()
    main, this = passes[1], passes[2]
    assert main["spawned"] == this["spawned"] == [high, card["id"], low]
    assert main["claims"] == this["claims"] == [(high, False), (card["id"], False), (low, False)]
    extra_files = sorted((collections.Counter(this["files"]) - collections.Counter(main["files"])).elements())
    assert collections.Counter(main["files"]) - collections.Counter(this["files"]) == collections.Counter()
    assert extra_files == ([("open", "config.yaml"), ("stat", "config.yaml")] if off == "no_setting_profile_home"
                           else [])
    extra = collections.Counter(this["statements"]) - collections.Counter(main["statements"])
    assert collections.Counter(main["statements"]) - collections.Counter(this["statements"]) == collections.Counter()
    assert [statement.startswith(admission._FENCE_LISTING[:40]) for statement in extra.elements()] == (
        [True] if off == "mixed" else [])
    assert [run["ended_at"] for run in _runs(db, card["id"])] == [None]


def test_review_fence_refuses_a_review_whose_publish_receipt_the_previous_version_pruned(exact, host, monkeypatch):
    """F1 (round 3), the residual of POINT_TABLE Conflicts: a delivery of a repository never named has its genuine
    review card ready, the previous version's retention removed its source card's publish receipt (no durable record
    of its repository is left), another repository is then named and no shared ledger exists. Its repository cannot be
    proved from kernel records, and no description is evidence: one dispatcher pass asks about it and refuses it
    (fail closed, facts point 7), and claims and spawns the two plain cards in main's order."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    number, card = _ready_review(kb, host, db, "default", tid, head)
    _pruned(kb, db, tid)
    _admission(root, "other/repo")
    high, low = _plain(kb, db, card, 1), _plain(kb, db, card, -1)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [high, low] and asked == [(card["id"], False)]
    assert _runs(db, card["id"]) == [] and not os.path.lexists(admission.ledger_path())


# --- round 5 (F1, security review): a surviving review card keeps its repository when its source card is removed ----

_REMOVALS = ("delete_task", "delete_archived_task")
_LEDGER_READS = ("ledger_path", "_guard_path", "_took_part", "_enrollment_marker", "_read_ledger", "_open", "_ledger",
                 "holder_of", "retained", "governs")
_SOURCE_ROWS = (("tasks", "id"), ("task_events", "task_id"), ("task_comments", "task_id"), ("task_runs", "task_id"),
                ("task_links", "parent_id"), ("task_links", "child_id"), ("kanban_notify_subs", "task_id"))


def _unenrolled(kb, host, root: Path, repo: Path) -> tuple:
    """A delivery of a repository that never enrolled (published with no admission setting), its review card ready.
    Returns (db, source, head, pull, card, delivery row id)."""
    _admission(root)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    number, card = _ready_review(kb, host, db, "default", tid, head)
    [delivery] = _raw(db, "SELECT id FROM kanban_deliveries WHERE source_task_id = ?", tid)
    return db, tid, head, number, card, delivery["id"]


def _removed(kb, db: Path, tid: str, path: str) -> None:
    """The owner removes the completed source card: delete_task, or archive_task and then delete_archived_task. Its
    row and every event of it, its publish receipt with them, are gone."""
    conn = kb.connect(db_path=db)
    try:
        if path == "delete_archived_task":
            assert kb.archive_task(conn, tid)
        assert getattr(kb, path)(conn, tid) is True
    finally:
        conn.close()
    assert _raw(db, "SELECT id FROM tasks WHERE id = ?", tid) == []
    assert _raw(db, "SELECT id FROM task_events WHERE task_id = ?", tid) == []


def _card_bindings(db: Path, card: str) -> list:
    return [json.loads(row["payload"]) for row in _raw(
        db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'delivery_review_repository' ORDER BY id", card)]


def _bind(db: Path, task: str, payload) -> None:
    """A ``delivery_review_repository`` event on ``task`` as stored: a dict as JSON, a text verbatim, None as NULL."""
    _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'delivery_review_repository', ?, "
         "?)", task, json.dumps(payload) if isinstance(payload, dict) else payload, int(time.time()))


def _claims(kb, monkeypatch) -> list:
    """Each claim of the dispatcher's ready loop: (card, whether the admission module is asked inside it)."""
    claims, claim = [], kb.claim_task

    def claiming(conn, task_id, **kwargs):
        claims.append((task_id, "admit" in kwargs))
        return claim(conn, task_id, **kwargs)
    monkeypatch.setattr(kb, "claim_task", claiming)
    return claims


def _ledger_reads(monkeypatch) -> list:
    """Each read of the ledger, the admission-locks directory or a marker from now on, by the function's name."""
    from hermes_cli import kanban_delivery_admission as admission

    touched = []
    for name in _LEDGER_READS:
        def tripped(*args, _real=getattr(admission, name), _name=name, **kwargs):
            touched.append(_name)
            return _real(*args, **kwargs)
        monkeypatch.setattr(admission, name, tripped)
    return touched


@pytest.mark.parametrize("path", _REMOVALS)
def test_review_fence_launches_the_review_of_a_removed_source_of_a_repository_never_named(exact, host, monkeypatch,
                                                                                          path):
    """F1 (round 5, security review), points 9 a and 9 c: a delivery of a repository that never enrolled has its
    review card ready, the owner removes its completed source card (``path``), which strips its publish receipt,
    another repository is then named in the setting and there is no ledger. One dispatcher pass claims and launches
    the review as main does, between the two plain cards, with no question and no ledger, admission-locks directory
    or marker read: the removal bound the review card to its repository as the receipt named it."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, number, card, delivery = _unenrolled(kb, host, root, repo)
    _removed(kb, db, tid, path)
    _admission(root, "other/repo")
    ledger = admission.ledger_path()
    assert admission._bounded() and not os.path.lexists(ledger)
    high, low = _plain(kb, db, card, 1), _plain(kb, db, card, -1)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, claims, spawned = _asked(monkeypatch), _claims(kb, monkeypatch), []
    touched = _ledger_reads(monkeypatch)
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [high, card["id"], low] and asked == [] and touched == []
    assert claims == [(high, False), (card["id"], False), (low, False)]
    assert [run["ended_at"] for run in _runs(db, card["id"])] == [None]
    assert _card_bindings(db, card["id"]) == [{"delivery_id": delivery, "head": head, "pull_request_number": number,
                                          "repository": REPO}] and not os.path.lexists(ledger)


@pytest.mark.parametrize("path", _REMOVALS)
@pytest.mark.parametrize("deadline", ["before", "past"])
def test_review_fence_asks_the_holders_review_whose_source_card_is_removed(exact, host, monkeypatch, caplog, deadline,
                                                                           path):
    """F1 (round 5, security review), points 6 and 9 b, the governed control: the holder's review card is ready, the
    owner removes its completed source card (``path``) and its slot is active, before or past its progress deadline.
    The card's repository, which the setting names, still governs it: the dispatcher asks inside the claim, and the
    answer is no, as a delivery whose source card is not done is paused (checked before the deadline). The card is
    not launched and is unchanged; the plain card below it is claimed."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    [delivery] = _raw(db, "SELECT id FROM kanban_deliveries WHERE source_task_id = ?", tid)
    _removed(kb, db, tid, path)
    if deadline == "past":
        _past_deadline(entry)
    low = _plain(kb, db, card, -1)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    before, asked, claims, spawned = _card_state(db, card["id"]), _asked(monkeypatch), _claims(kb, monkeypatch), []
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [low] and asked == [(card["id"], False)]
    assert claims == [(card["id"], True), (low, False)]
    assert _card_state(db, card["id"]) == before and host.of("review_start", number) == []
    assert f"admission_wait: delivery {delivery['id']} is paused: delivery_paused" in caplog.text
    assert [(e["state"], e["id"]) for e in _ledger(root)] == [("active", entry["id"])]


@pytest.mark.parametrize("path", _REMOVALS)
@pytest.mark.parametrize("record", ["previous_version", "pruned_receipt", "empty", "nul", "multibyte"])
def test_review_fence_refuses_the_review_of_a_removed_source_it_cannot_bind(exact, host, monkeypatch, caplog, record,
                                                                            path):
    """F1 (round 5, security review), points 7 and 9 c: a review card of a repository that never enrolled, its
    source card removed (``path``) while admission is on for another repository and there is no ledger, when the
    removal could bind no trusted repository: the previous version removed it (no binding), the previous version's
    retention had pruned the publish receipt (nothing to bind), or the receipt names an empty, NUL or multibyte text
    (bound as stored, no canonical repository). The card cannot be proved outside admission, so it is asked and
    refused, unchanged; nothing is launched."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, number, card, delivery = _unenrolled(kb, host, root, repo)
    named = {"empty": "", "nul": REPO + "\0", "multibyte": "mtbitcr/hermes-agënt"}.get(record)
    if record == "pruned_receipt":
        _pruned(kb, db, tid)
    elif named is not None:
        _raw(db, "UPDATE task_events SET payload = json_set(payload, '$.repository', ?) WHERE task_id = ? "
             "AND kind = 'delivery_published'", named, tid)
    with monkeypatch.context() as patch:
        if record == "previous_version":
            patch.setattr(admission, "bind_review_repositories", lambda conn, source_task_id: None, raising=False)
        _removed(kb, db, tid, path)
    _admission(root, "other/repo")
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    before, asked, claims, spawned = _card_state(db, card["id"]), _asked(monkeypatch), _claims(kb, monkeypatch), []
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _dispatch(kb, db, spawned)
    assert spawned == [] and asked == [(card["id"], False)] and claims == [(card["id"], True)]
    assert _card_state(db, card["id"]) == before and host.of("review_start", number) == []
    reason = "the ledger cannot be read" if named is None else (
        f"delivery {delivery} has no publish receipt of a known repository")
    assert f"review card {card['id']} is not launched now: admission_wait: {reason}" in caplog.text
    assert [binding["repository"] for binding in _card_bindings(db, card["id"])] == ([] if named is None else [named])


_UNPROVED = {"other_delivery": "lost", "other_head": "lost", "zero_number": "lost", "negative_number": "lost",
             "other_card": "lost", "edited_text": "lost", "missing": "malformed", "empty": "malformed",
             "not_json": "malformed", "not_object": "malformed", "repository_number": "malformed",
             "two_repositories": "the repository bindings of the card disagree",
             "disagrees": "a repository binding of the card disagrees with its publish receipt"}


@pytest.mark.parametrize("binding", list(_UNPROVED))
def test_review_fence_refuses_a_review_its_binding_does_not_prove(exact, host, monkeypatch, caplog, binding):
    """F1 (round 5, security review), points 6, 9 b and 9 e: the holder's review card is ready and its slot past
    its progress deadline, its source's publish receipt pruned by the previous version's retention (present for
    ``disagrees``), and a repository binding that would exempt it (another repository, which the setting does not
    name) is not proved: of another delivery, head or pull request (zero, negative), on another card, in the card's
    editable text, malformed (missing, empty, no JSON, no object, no text), one of two that disagree, or one that
    disagrees with the present receipt. The card is asked and refused as without that binding, unchanged; the
    plain card below it is claimed. A malformed or disagreeing binding is the refusal's reason."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    [delivery] = _raw(db, "SELECT id FROM kanban_deliveries WHERE source_task_id = ?", tid)
    _past_deadline(entry)
    if binding != "disagrees":
        _pruned(kb, db, tid)
    low = _plain(kb, db, card, -1)
    own = {"delivery_id": delivery["id"], "head": head, "pull_request_number": number, "repository": "other/repo"}
    stored = {"other_delivery": [dict(own, delivery_id=delivery["id"] + 1)], "other_head": [dict(own, head="0" * 40)],
              "zero_number": [dict(own, pull_request_number=0)], "negative_number": [
                  dict(own, pull_request_number=-number)], "missing": [None], "empty": ["{}"], "not_json": ["{"],
              "not_object": [json.dumps([own])], "repository_number": [dict(own, repository=5)],
              "two_repositories": [dict(own, repository=REPO), own], "disagrees": [own]}.get(binding, [])
    for payload in stored:
        _bind(db, card["id"], payload)
    if binding == "other_card":
        _bind(db, low, own)
    elif binding == "edited_text":
        _edited(kb, db, card["id"], "other/repo", json.dumps(own))
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    before, asked, claims, spawned = _card_state(db, card["id"]), _asked(monkeypatch), _claims(kb, monkeypatch), []
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [low] and asked == [(card["id"], False)]
    assert claims == [(card["id"], True), (low, False)]
    assert _card_state(db, card["id"]) == before and host.of("review_start", number) == []
    reason = {"lost": f"admission_lost: delivery {delivery['id']} is past its progress deadline",
              "malformed": "Unresolved: a repository binding of the card is malformed"}.get(
                  _UNPROVED[binding], f"Unresolved: {_UNPROVED[binding]}")
    assert f"review card {card['id']} is not launched now: {reason}" in caplog.text


def test_review_fence_retention_keeps_the_repository_binding_of_a_done_review(exact, host, monkeypatch):
    """F1 (round 5, security review), point 9 c: the review card of a repository that never enrolled, bound to its
    repository when its source card was removed, is done, and the board's event retention runs once its events are
    31 days old: every other event of the card is gone and the binding is kept, as a publish receipt is. Made ready
    again while admission is on for another repository, one dispatcher pass launches it with no question."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, number, card, delivery = _unenrolled(kb, host, root, repo)
    _removed(kb, db, tid, "delete_task")
    bound = _card_bindings(db, card["id"])
    assert [binding["repository"] for binding in bound] == [REPO]
    _raw(db, "UPDATE tasks SET status = 'done' WHERE id = ?", card["id"])
    _raw(db, "UPDATE task_events SET created_at = created_at - ? WHERE task_id = ?", 31 * 24 * 3600, card["id"])
    conn = kb.connect(db_path=db)
    try:
        assert kb.gc_events(conn) > 0
    finally:
        conn.close()
    assert [row["kind"] for row in _raw(db, "SELECT kind FROM task_events WHERE task_id = ?", card["id"])] == [
        "delivery_review_repository"] and _card_bindings(db, card["id"]) == bound
    _raw(db, "UPDATE tasks SET status = 'ready' WHERE id = ?", card["id"])
    _admission(root, "other/repo")
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [card["id"]] and asked == []


@pytest.mark.parametrize("path", _REMOVALS)
@pytest.mark.parametrize("failure", ["read", "write"])
def test_review_fence_source_removal_rolls_back_when_its_binding_fails(exact, host, monkeypatch, failure, path):
    """F1 (round 5, security review): the binding is written in the removal's own write transaction, so when its read
    raises (the delivery rows cannot be read) or its write fails after the transaction opened, the removal raises
    and removes nothing: the source card's row, events, comments, runs, links and subscriptions are as before and
    no binding is written. Its publish receipt still names the repository, so with admission on for another
    repository one dispatcher pass launches the review with no question."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, number, card, delivery = _unenrolled(kb, host, root, repo)
    append = kb._append_event

    def appending(conn, task_id, kind, payload=None, **kwargs):
        if kind == "delivery_review_repository":
            raise sqlite3.OperationalError("disk I/O error")
        return append(conn, task_id, kind, payload, **kwargs)
    conn = kb.connect(db_path=db)
    try:
        if path == "delete_archived_task":
            assert kb.archive_task(conn, tid)
        before = [_raw(db, f"SELECT * FROM {table} WHERE {column} = ?", tid) for table, column in _SOURCE_ROWS]
        assert before[0] and before[1]
        with monkeypatch.context() as patch:
            if failure == "write":
                patch.setattr(kb, "_append_event", appending)
            else:
                conn.set_authorizer(lambda action, table, *rest: sqlite3.SQLITE_DENY if table == "kanban_deliveries"
                                    else sqlite3.SQLITE_OK)
            with pytest.raises(sqlite3.DatabaseError):
                getattr(kb, path)(conn, tid)
    finally:
        conn.set_authorizer(None)
        conn.close()
    assert [_raw(db, f"SELECT * FROM {table} WHERE {column} = ?", tid) for table, column in _SOURCE_ROWS] == before
    assert _card_bindings(db, card["id"]) == []
    _admission(root, "other/repo")
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert [task.id for task, *_ in spawned] == [card["id"]] and asked == []


# --- the review of the change that holds the merge place starts first ------------------------------------------------


def _older(kb, db: Path, card: dict, step: int, seconds: int) -> str:
    """A plain card (``_plain``) created ``seconds`` before the review card."""
    plain = _plain(kb, db, card, step)
    _raw(db, "UPDATE tasks SET created_at = ? WHERE id = ?", card["created_at"] - seconds, plain)
    return plain


def _started(spawned: list, names: dict) -> list:
    """The launched cards in the order of their launch, by the names the test gives them."""
    return [names[task.id] for task, *_ in spawned]


def test_review_fence_starts_the_holders_review_before_an_older_card(exact, host, monkeypatch):
    """2026-12-23: the review of the change that held the merge place waited 95 minutes behind older cards, and the
    place ended 17 minutes before the approval. The holder's review card is ready, a plain card of the same priority
    is older, so it stands first in the ready read, and one worker may run on the host. The first pass starts the
    review, on admission's own yes, and the older card stays ready with no run. The review ends, and the next pass,
    with that place free again, starts the older card."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    older = _older(kb, db, card, 0, 60)
    assert [row["id"] for row in _raw(db, _MAIN_READY)] == [older, card["id"]]
    names, asked, spawned = {card["id"]: "review", older: "older"}, _asked(monkeypatch), []
    _dispatch(kb, db, spawned, max_in_progress=1)
    assert _started(spawned, names) == ["review"]
    assert asked == [(card["id"], True)]
    assert _card_row(db, older) == [("ready", None, None)] and _runs(db, older) == []
    _finish_reviews(kb, host, db, number, head, [{"card": card["id"], "run_id": spawned[0][0].current_run_id}])
    _dispatch(kb, db, spawned, max_in_progress=1)
    assert _started(spawned, names) == ["review", "older"]
    assert _card_row(db, older)[0][0] == "running" and [run["ended_at"] for run in _runs(db, older)] == [None]


def test_review_fence_keeps_the_order_of_the_cards_behind_the_holders_review(exact, host, monkeypatch):
    """Only the review moves. Four plain cards are ready with it: one above its priority and the newest of them, two
    of its priority, the younger one made first, and one below it and the oldest. One pass starts the review and
    then these cards in the order the ready read lists them: priority first, then age."""
    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    names = {card["id"]: "review"}
    for name, step, seconds in (("low", -1, 300), ("younger", 0, 60), ("older", 0, 120), ("high", 1, 10)):
        names[_older(kb, db, card, step, seconds)] = name
    assert [names[row["id"]] for row in _raw(db, _MAIN_READY)] == ["high", "older", "younger", "review", "low"]
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert _started(spawned, names) == ["review", "high", "older", "younger", "low"]
    assert asked == [(card["id"], True)]  # the plain cards are outside the fence


def test_review_fence_refused_review_leaves_the_free_place_to_an_older_card(exact, host, monkeypatch):
    """The first in the pass has no right to start: the holder is past its progress deadline, so the queue refuses
    its review. With one free place the review stays ready with no run and is left as it was, and the older plain
    card starts in the same pass. The one question shows that the review came first: the pass ends with the start of
    the older card, so a review behind it is not asked."""
    from hermes_cli import kanban_delivery as kd

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    older = _older(kb, db, card, 0, 60)
    _past_deadline(entry)
    monkeypatch.setattr(kd, "publish_step", lambda db_path: None)  # the dispatcher alone
    names, before = {card["id"]: "review", older: "older"}, _card_state(db, card["id"])
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned, max_in_progress=1)
    assert _started(spawned, names) == ["older"]
    assert _card_row(db, card["id"]) == [("ready", None, None)] and _runs(db, card["id"]) == []
    assert _card_state(db, card["id"]) == before
    assert asked == [(card["id"], False)]


def test_review_fence_unread_review_cards_start_in_the_order_of_the_ready_read(exact, host, monkeypatch):
    """The read that tells the review cards apart raises: the fence then names every ready card, so no card moves
    before another. The review starts between the plain card above it and the one below it, as the ready read lists
    them, and each card is asked inside its own claim."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    db, tid, head, entry = _solo(kb, host, root, repo)
    number, card = _ready_review(kb, host, db, "default", tid, head)
    high, low = _plain(kb, db, card, 1), _plain(kb, db, card, -1)
    fenced = admission.fenced_reviews

    class Failing:
        def execute(self, *args):
            raise sqlite3.OperationalError("the board cannot be read")
    monkeypatch.setattr(admission, "fenced_reviews", lambda conn, ready_rows=(): fenced(Failing(), ready_rows))
    asked, spawned = _asked(monkeypatch), []
    _dispatch(kb, db, spawned)
    assert _started(spawned, {high: "high", card["id"]: "review", low: "low"}) == ["high", "review", "low"]
    assert asked == [(high, True), (card["id"], True), (low, True)]


# --- card 4877: the pause race at the grant --------------------------------------------------------------------------
# A pause committed after the grant's run reads proved the oldest queued entry can run, and before the grant's own
# transaction, is read again at the grant. The seam commits it in exactly that gap: no production hook, no sleep.


def _pause_in_the_gap(monkeypatch, root: Path, pause) -> list:
    """The grant's run read wrapped as the evidence's hook wraps it: right after it proves that the entry the grant
    takes next (the oldest queued) can run, ``pause`` is committed, once. Returns the ledger as it was in the gap,
    read on an independent connection."""
    from hermes_cli import kanban_delivery_admission as admission

    real, seen = admission._runs, []

    def runs(repository, entry_id):
        ready = real(repository, entry_id)
        ledger = _ledger(root)
        if ready and not seen and entry_id == next((e["id"] for e in ledger if e["state"] == "queued"), None):
            seen.extend(ledger)
            pause()
        return ready
    monkeypatch.setattr(admission, "_runs", runs)
    return seen


def _both_queued(facts: dict) -> list:
    """A and B registered in approval order, both queued, as a pass registers them; returns the deliveries in flight."""
    from hermes_cli import kanban_delivery_admission as admission

    eligible, flying = admission._scan(REPO.lower())
    admission._register(REPO.lower(), "alpha", eligible, flying)
    assert _queue(facts["root"]) == [("alpha", "queued"), ("beta", "queued")]
    return flying


def _free(admission) -> None:
    """Nothing is left held: the operation guard and the ledger's write lock are each taken at once."""
    with admission.operation_guard(REPO.lower()):
        pass
    conn = sqlite3.connect(admission.ledger_path(), timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
    finally:
        conn.close()


_GAP = {  # what is paused in the gap: its typed pause and the scope the refusal names ({} is A's delivery id)
    "board": ("board_paused", "board alpha"), "inactive": ("board_inactive", "board alpha"),
    "delivery": ("delivery_paused", "delivery {}"), "exact_base": ("delivery_disabled", "exact base"),
    "delivery_off": ("delivery_disabled", "delivery {}")}


@pytest.mark.parametrize("scope", list(_GAP))
def test_4877_a_pause_after_the_run_reads_grants_no_slot(exact, host, monkeypatch, tmp_path, caplog, scope):
    """The evidence's pause-grant case: A's board (paused by its owner, or deactivated under strict activation), A
    itself (its source card blocked) or the exact base (delivery as a whole too) is paused after the grant's run
    reads proved A can run and before the grant's transaction. The grant reads the pause again there and refuses as
    the existing pause refusals do, naming the scope: no ledger grant, no slot held, nothing of A on the host. The
    next pass parks A with its typed pause and grants B, as today; with exact base or delivery off the ledger does
    not decide for the repository, and once it is on again A is granted."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, _), (b_tid, _) = facts["a"], facts["b"]
    if scope == "inactive":  # the dispatcher's strict activation, both boards activated
        monkeypatch.setattr(admission, "_activation_required", lambda: True)
        for name in ("alpha", "beta"):
            kb.write_board_metadata(name, dispatch_enabled=True)
    pause = {"board": lambda: kb.write_board_metadata("alpha", dispatch_paused_by_owner=True),
             "inactive": lambda: kb.write_board_metadata("alpha", dispatch_enabled=False),
             "delivery": lambda: _raw(dbs["alpha"], "UPDATE tasks SET status = 'blocked' WHERE id = ?", a_tid),
             "exact_base": lambda: _paused_config(root, "exact_base_off"),
             "delivery_off": lambda: _paused_config(root, "delivery_off")}[scope]
    seen = _pause_in_the_gap(monkeypatch, root, pause)
    real, refused = admission._grant, []

    def grant(repository, flying):
        try:
            return real(repository, flying)
        except admission.Waiting as error:
            refused.append((error.code, error.detail))
            raise
    monkeypatch.setattr(admission, "_grant", grant)
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _tick(kb, host, dbs["alpha"], "alpha")
    assert [(e["board"], e["state"], e["reason"]) for e in seen] == [
        ("alpha", "queued", None), ("beta", "queued", None)]
    a_id, (typed, named) = seen[0]["delivery_id"], _GAP[scope]
    detail = f"delivery {a_id} is paused at its grant: {typed} ({named.format(a_id)})"
    assert refused == [("admission_wait", detail)]
    assert f"{REPO.lower()} grants no slot: admission_wait: {detail}" in caplog.text
    assert _ledger(root) == seen  # no grant written and no slot held: A and B queued as in the gap
    assert host.pulls == {} and host.of("ci_start") == [] and _pushes(host, f"delivery/{a_tid}") == []
    if scope in ("exact_base", "delivery_off"):
        assert not admission.governs(REPO.lower())  # off, with no holder: the ledger does not decide, nothing parks
        _admission(root, REPO)
        _tick(kb, host, dbs["alpha"], "alpha")
        assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
            ("alpha", "active", "granted"), ("beta", "queued", None)]
        assert _pull_of(host, a_tid) is not None and _pull_of(host, b_tid) is None
        return
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", typed), ("beta", "active", "granted")]
    assert _pull_of(host, b_tid) is not None and _pull_of(host, a_tid) is None


def test_4877_no_pause_in_the_gap_grants_as_before(exact, host, monkeypatch, tmp_path, caplog):
    """The control: nothing is paused in the gap, so the grant is as before: A, the older approval, gets the slot at
    its first generation with the progress deadline, B stays queued, and A publishes and starts its CI in that pass."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    seen = _pause_in_the_gap(monkeypatch, root, lambda: None)
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _tick(kb, host, dbs["alpha"], "alpha")
    assert [(e["board"], e["state"]) for e in seen] == [("alpha", "queued"), ("beta", "queued")]
    entries = _ledger(root)
    assert [(e["board"], e["state"], e["reason"], e["generation"]) for e in entries] == [
        ("alpha", "active", "granted", 1), ("beta", "queued", None, 0)]
    assert entries[0]["progress_until"] - entries[0]["granted_at"] == 10800
    assert _pull_of(host, a_tid) is not None and _pull_of(host, b_tid) is None
    assert [e["head"] for e in host.of("ci_start")] == [a_head] and _pushes(host, f"delivery/{a_tid}") == [a_head]
    assert "grants no slot" not in caplog.text


def test_4877_worker_pass_refuses_a_board_paused_at_the_grant(exact, host, monkeypatch, tmp_path, caplog):
    """Under the worker's exact environment (its own board and file pinned, its card set, a profile home under the
    root): beta's pass reaches alpha's board through the root registry and the shared ledger, and alpha's board is
    paused in the gap, so the grant refuses and writes nothing; the next pass parks A with its typed pause and grants
    B. The host's own log and the board rows, counted apart from the ledger, show B's effects only; the pins and the
    board set are unchanged and nothing of admission is made under the profile home."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, dbs, root, profile_home = facts["kb"], facts["dbs"], facts["root"], facts["worker"]["profile_home"]
    (a_tid, _), (b_tid, b_head) = facts["a"], facts["b"]
    pins = {key: os.environ[key] for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                             "HERMES_HOME")}
    boards = sorted(path.name for path in (root / "kanban" / "boards").iterdir())
    assert (admission.board_store("alpha"), admission.board_store("beta")) == (dbs["alpha"], dbs["beta"])
    assert kb.board_metadata_path("alpha") == root / "kanban" / "boards" / "alpha" / "board.json"
    seen = _pause_in_the_gap(monkeypatch, root, lambda: kb.write_board_metadata("alpha", dispatch_paused_by_owner=True))
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"]) for e in seen] == [("alpha", "queued"), ("beta", "queued")]
    assert _ledger(root) == seen
    assert (f"grants no slot: admission_wait: delivery {seen[0]['delivery_id']} is paused at its grant: board_paused "
            "(board alpha)") in caplog.text
    assert host.pulls == {} and host.of("ci_start") == [] and _pushes(host, f"delivery/{a_tid}") == []
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", "board_paused"), ("beta", "active", "granted")]
    # the independent count: the host's own log and the board rows, never the ledger
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{b_tid}"]
    assert [e["head"] for e in host.of("ci_start")] == [b_head]
    assert (_pushes(host, f"delivery/{a_tid}"), _pushes(host, f"delivery/{b_tid}")) == ([], [b_head])
    assert [row["pull_request_number"] for row in _rows_of(dbs["alpha"], a_tid)] == [None]
    assert [row["pull_request_number"] for row in _rows_of(dbs["beta"], b_tid)] == [_pull_of(host, b_tid)]
    assert {key: os.environ[key] for key in pins} == pins
    assert Path(kb.kanban_db_path()) == facts["worker"]["own_db"]
    assert admission.ledger_path() == root / "kanban" / "delivery-admission.db"
    assert admission._guard_path(REPO.lower()).parent == root / "kanban" / "admission-locks"
    assert not any((profile_home / "kanban" / name).exists() for name in ("delivery-admission.db", "admission-locks"))
    assert sorted(path.name for path in (root / "kanban" / "boards").iterdir()) == boards


def test_4877_the_pause_is_read_at_the_grant_under_the_guard_inside_its_transaction(exact, host, monkeypatch,
                                                                                     tmp_path):
    """Required points 1 and 5: the grant reads the pause of the entry it grants under the repository operation guard
    (another taker finds it held) and inside the ledger transaction that grants it (another writer finds the ledger
    locked); the run reads before it hold neither. The guard is the existing one, taken once, by the grant."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    flying = _both_queued(facts)
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    real_paused, real_guard, reads, guards = admission.paused, admission.operation_guard, [], []

    def probe(board, row):
        found = []

        def take():  # another process's effect tries the guard
            try:
                with real_guard(REPO.lower()):
                    found.append("free")
            except admission.Waiting:
                found.append("held")
        other = threading.Thread(target=take)
        other.start()
        other.join(WAIT)
        writer = sqlite3.connect(admission.ledger_path(), timeout=0, isolation_level=None)
        try:
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("ROLLBACK")
            found.append("free")
        except sqlite3.OperationalError:
            found.append("locked")
        finally:
            writer.close()
        reads.append((board, *found))
        return real_paused(board, row)

    def guard(repository):
        guards.append(repository)
        return real_guard(repository)
    monkeypatch.setattr(admission, "paused", probe)
    monkeypatch.setattr(admission, "operation_guard", guard)
    assert admission._grant(REPO.lower(), flying)["board"] == "alpha"
    assert sorted(reads[:-1]) == [("alpha", "free", "free"), ("beta", "free", "free")]  # the run reads
    assert reads[-1] == ("alpha", "held", "locked") and guards == [REPO.lower()]
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(facts["root"])] == [
        ("alpha", "active", "granted"), ("beta", "queued", None)]


def test_4877_the_grant_waits_for_the_operation_guard(exact, host, monkeypatch, tmp_path):
    """Required point 5: while an effect elsewhere holds the repository's operation guard the grant waits as every
    other taker of the guard does (admission_wait) and writes nothing; once it is free, A is granted as before."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    root = facts["root"]
    flying = _both_queued(facts)
    before = _ledger(root)
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    with _guard_held_elsewhere(REPO.lower()):
        with pytest.raises(admission.Waiting) as waited:
            admission._grant(REPO.lower(), flying)
        assert (waited.value.code, waited.value.detail) == (
            "admission_wait", f"the operation guard of {REPO.lower()} is held elsewhere")
        assert _ledger(root) == before
    assert admission._grant(REPO.lower(), flying)["board"] == "alpha"
    assert _queue(root) == [("alpha", "active"), ("beta", "queued")]


@pytest.mark.parametrize("gone", ["missing", "unreadable"])
def test_4877_a_row_missing_or_unreadable_at_the_grant_fails_closed(exact, host, monkeypatch, tmp_path, gone):
    """The grant's own read of A's row finds the board's store gone, or a record of the row it cannot parse (NUL and
    multibyte text that is no JSON): an unread row counts as paused, so the grant refuses, naming the delivery, and
    writes nothing. Once the row reads again, A is granted as before."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    dbs, root, a_tid = facts["dbs"], facts["root"], facts["a"][0]
    flying = _both_queued(facts)
    store, away = dbs["alpha"].parent, tmp_path / "away"
    away.mkdir()

    def lose():
        if gone == "missing":
            for path in store.glob("kanban.db*"):
                os.replace(path, away / path.name)
        else:
            _raw(dbs["alpha"], "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                 a_tid, "delivery_updated", "{\x00ä", int(time.time()))
    seen = _pause_in_the_gap(monkeypatch, root, lose)
    with pytest.raises(admission.Waiting) as refused:
        admission._grant(REPO.lower(), flying)
    a_id = seen[0]["delivery_id"]
    assert (refused.value.code, refused.value.detail) == (
        "admission_wait", f"delivery {a_id} is paused at its grant: delivery_paused (delivery {a_id})")
    assert _ledger(root) == seen
    if gone == "missing":
        for path in away.iterdir():
            os.replace(path, store / path.name)
    else:
        _raw(dbs["alpha"], "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_updated'", a_tid)
    assert admission._grant(REPO.lower(), flying)["board"] == "alpha"
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "active", "granted"), ("beta", "queued", None)]


@pytest.mark.parametrize("text", ["empty", "nul", "multibyte"])
def test_4877_board_metadata_as_the_grant_reads_it(exact, host, monkeypatch, tmp_path, text):
    """The grant's own read of A's board metadata: a board.json rewritten in the gap empty, or with a raw NUL, is
    ownership it cannot read, so A's board counts as paused and nothing is granted or written until it reads again;
    a readable one with multibyte text and an escaped NUL is no pause, and A is granted as before."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, root = facts["kb"], facts["root"]
    flying = _both_queued(facts)
    path = kb.board_metadata_path("alpha")
    kept = path.read_bytes()
    written = {"empty": b"", "nul": b'{"name": "al\x00pha"}', "multibyte": json.dumps(
        {**json.loads(kept), "name": "äl\x00phä"}, ensure_ascii=False).encode("utf-8")}[text]
    seen = _pause_in_the_gap(monkeypatch, root, lambda: path.write_bytes(written))
    if text == "multibyte":
        assert admission._grant(REPO.lower(), flying)["board"] == "alpha"
        assert kb.read_board_metadata("alpha")["name"] == "äl\x00phä"
    else:
        with pytest.raises(admission.Waiting) as refused:
            admission._grant(REPO.lower(), flying)
        assert refused.value.detail == (
            f"delivery {seen[0]['delivery_id']} is paused at its grant: board_paused (board alpha)")
        assert _ledger(root) == seen
        path.write_bytes(kept)
        assert admission._grant(REPO.lower(), flying)["board"] == "alpha"
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "active", "granted"), ("beta", "queued", None)]


def test_4877_a_pause_read_that_raises_at_the_grant_grants_nothing(exact, host, monkeypatch, tmp_path):
    """The grant's own pause read raises (A's board.json, rewritten in the gap, is no UTF-8 text): the error leaves the
    grant with nothing written, its transaction rolled back and the operation guard free; once it reads again, A is
    granted as before."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, root = facts["kb"], facts["root"]
    flying = _both_queued(facts)
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    path = kb.board_metadata_path("alpha")
    kept = path.read_bytes()
    seen = _pause_in_the_gap(monkeypatch, root, lambda: path.write_bytes(b'{"name": "\xc3"}'))
    with pytest.raises(UnicodeDecodeError):
        admission._grant(REPO.lower(), flying)
    assert seen and _ledger(root) == seen
    _free(admission)
    path.write_bytes(kept)
    assert admission._grant(REPO.lower(), flying)["board"] == "alpha"
    assert _queue(root) == [("alpha", "active"), ("beta", "queued")]


def test_4877_a_grant_write_that_fails_after_its_open_leaves_nothing(exact, host, monkeypatch, tmp_path):
    """The grant's write fails after its transaction opened and its pause read passed (a disk I/O error at the compare
    and swap): no grant is written, nothing is held, the guard and the ledger are free; the next grant is as before."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    root = facts["root"]
    flying = _both_queued(facts)
    before = _ledger(root)
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0.2)
    real = admission._swap

    def swap(conn, entry, **changes):
        assert conn.in_transaction  # opened: the failure comes after the open
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(admission, "_swap", swap)
    with pytest.raises(sqlite3.OperationalError):
        admission._grant(REPO.lower(), flying)
    assert _ledger(root) == before
    _free(admission)
    monkeypatch.setattr(admission, "_swap", real)
    assert admission._grant(REPO.lower(), flying)["board"] == "alpha"
    assert _queue(root) == [("alpha", "active"), ("beta", "queued")]


def test_4877_admission_off_by_default_never_reaches_the_grant(exact, host, monkeypatch):
    """Admission at its default (no ``admission`` key): no grant, no run read, no operation guard and no ledger; the
    delivery publishes as today."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root)
    called = []

    def recorded(name, real):
        def call(*args, **kwargs):
            called.append(name)
            return real(*args, **kwargs)
        return call
    for name in ("_grant", "_runs", "operation_guard"):
        monkeypatch.setattr(admission, name, recorded(name, getattr(admission, name)))
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{tid}"]
    assert [e["head"] for e in host.of("ci_start")] == [head] and _pushes(host, f"delivery/{tid}") == [head]
    assert called == [] and admission.admission_repositories() == frozenset()
    assert not admission.ledger_path().exists() and not (root / "kanban" / "admission-locks").exists()


# --- card 4877 (rework): one serialization boundary for the grant and the pause writers --------------------------------
# Each supported pause writer, through its real function, either takes effect before the grant reads the pause inside
# the boundary (the pause wins: refused, nothing written) or cannot take effect until the grant's ledger COMMIT (the
# grant wins: a zero-wait attempt of its real lock fails inside, the same writer succeeds after). Seams and zero waits.
_WRITERS = {"board": ("board_paused", "board alpha"), "inactive": ("board_inactive", "board alpha"),
            "delivery": ("delivery_paused", "delivery {}"), "exact_base": ("delivery_disabled", "exact base"),
            "delivery_off": ("delivery_disabled", "delivery {}")}


def _writer(facts: dict, monkeypatch, scope: str):
    """The real writer of ``scope``'s pause: the owner's pause or (under strict activation, both boards activated)
    deactivation of alpha, the kernel's archive of A's source card, or the guarded setting writer the CLI uses."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission

    kb = facts["kb"]
    if scope == "inactive":
        monkeypatch.setattr(admission, "_activation_required", lambda: True)
        for name in ("alpha", "beta"):
            kb.write_board_dispatch_state(name, dispatch_enabled=True)
    if scope in ("board", "inactive"):
        state = {"dispatch_paused_by_owner": True} if scope == "board" else {"dispatch_enabled": False}
        return lambda **wait: kb.write_board_dispatch_state("alpha", **state, **wait)
    if scope == "delivery":
        def archive():
            conn = kb.connect(db_path=facts["dbs"]["alpha"])
            try:
                assert kb.archive_task(conn, facts["a"][0])
            finally:
                conn.close()
        return archive
    key = "kanban.delivery.exact_base" if scope == "exact_base" else "kanban.delivery.enabled"
    return lambda: cfg.save_shared_config_key(cfg.get_config_path(), key, False)


def _route_lock_path(root: Path, profile: str = "default") -> Path:
    return root / "kanban" / "locks" / f"profile-route-{profile}.lock"


def _guard_lock_path(root: Path, board: str) -> Path:
    """The board's global ownership guard at the root, as its owner's lifecycle actions and the grant lock it."""
    return root / "kanban" / "locks" / f"board-{board}.lock"


def _lock_free(path: Path) -> bool:
    """A zero-wait attempt of the kernel lock of ``path`` through the repository's native lock helper (flock on POSIX,
    the guard's byte on Windows): True when taken at once."""
    from hermes_cli.kanban_db_connect import _try_lock_nb, _unlock

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as handle:
        try:
            taken = _try_lock_nb(handle)
        except OSError:  # Windows: the byte is locked elsewhere
            return False
        if taken:
            _unlock(handle)
        return taken


def _parts(facts: dict, store: Path = None, board: str = "alpha") -> dict:
    """Each part of ``board``'s boundary (alpha's by default) as a zero-wait attempt of its real lock finds it now: True
    when taken at once. ``file`` is the lock of the effective configuration file, ``owner`` the board's ownership
    guard at the root."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli.sqlite_util import InitLockUnavailable, cross_process_init_lock

    kb, root = facts["kb"], facts["root"]
    store = store or facts["dbs"][board]
    found = {}

    def config():  # another thread of this process, as a setting writer here would take it
        if cfg._CONFIG_LOCK.acquire(blocking=False):
            cfg._CONFIG_LOCK.release()
            found["config"] = True
        else:
            found["config"] = False
    other = threading.Thread(target=config)
    other.start()
    other.join(WAIT)
    found["owner"] = _lock_free(_guard_lock_path(root, board))
    found["file"] = _lock_free(_config_lock_path(cfg.get_config_path().parent))
    with kb._dispatch_tick_lock(store, wait_seconds=0, fail_open=False) as held:
        found["dispatch"] = held
    for name, path in (("board", store), ("ledger", admission.ledger_path())):
        conn = sqlite3.connect(path, timeout=0, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("ROLLBACK")
            found[name] = True
        except sqlite3.OperationalError:
            found[name] = False
        finally:
            conn.close()
    try:  # the repository operation guard, attempted once with no wait
        with cross_process_init_lock(admission._guard_path(REPO.lower()), timeout_seconds=0, required=True):
            found["guard"] = True
    except InitLockUnavailable:
        found["guard"] = False
    return found


_ALL_FREE = {"config": True, "owner": True, "file": True, "dispatch": True, "board": True, "ledger": True,
             "guard": True}


@pytest.mark.parametrize("scope", list(_WRITERS))
def test_4877_boundary_the_pause_wins(exact, host, monkeypatch, tmp_path, caplog, scope):
    """Test 1 (a): the real writer commits its pause after the run reads and before the grant enters its boundary.
    The grant reads it there and refuses: on an independent connection no entry is active, A and B are queued and
    nothing is granted; nothing of A reaches the host. The next pass parks A with its typed pause and grants B (for the
    settings, the ledger does not decide while it is off; once it is on again, A is granted)."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, _), (b_tid, _) = facts["a"], facts["b"]
    seen = _pause_in_the_gap(monkeypatch, root, _writer(facts, monkeypatch, scope))
    with caplog.at_level("WARNING", logger="hermes_cli.kanban_delivery_admission"):
        _tick(kb, host, dbs["alpha"], "alpha")
    a_id, (typed, named) = seen[0]["delivery_id"], _WRITERS[scope]
    detail = f"delivery {a_id} is paused at its grant: {typed} ({named.format(a_id)})"
    assert f"{REPO.lower()} grants no slot: admission_wait: {detail}" in caplog.text
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "queued", None), ("beta", "queued", None)]
    assert _ledger(root) == seen and _parts(facts) == _ALL_FREE
    assert host.pulls == {} and host.of("ci_start") == [] and _pushes(host, f"delivery/{a_tid}") == []
    if scope in ("exact_base", "delivery_off"):
        _admission(root, REPO)
        _tick(kb, host, dbs["alpha"], "alpha")
        assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
            ("alpha", "active", "granted"), ("beta", "queued", None)]
        assert _pull_of(host, a_tid) is not None and _pull_of(host, b_tid) is None
        return
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", typed), ("beta", "active", "granted")]
    assert _pull_of(host, b_tid) is not None and _pull_of(host, a_tid) is None


@pytest.mark.parametrize("scope", list(_WRITERS))
def test_4877_boundary_the_grant_wins(exact, host, monkeypatch, tmp_path, scope):
    """Test 1 (b): inside the boundary, after the grant's pause read and before its ledger COMMIT, every part is held:
    the writer's own lock refuses a zero-wait attempt (the owner's state writer raises TimeoutError, the board store's
    BEGIN IMMEDIATE fails; the ownership guard, the configuration lock and the configuration file's lock are taken),
    and its pause is not written. After
    the COMMIT the same writer succeeds; the durable ledger shows A active, granted, generation 1; A's effect refuses
    on the pause under its guard and runs nothing; the next settlement parks A with its typed pause, and B is granted."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, _) = facts["a"], facts["b"]
    write = _writer(facts, monkeypatch, scope)
    flying = _both_queued(facts)
    real, inside = admission._swap, []

    def swap(conn, entry, **changes):  # the grant's write: after its pause read, before its COMMIT
        if changes.get("state") == "active" and not inside:
            refused = None
            if scope in ("board", "inactive"):  # the owner's own state writer, with no wait
                with pytest.raises(TimeoutError) as busy:
                    write(wait_seconds=0)
                refused = type(busy.value).__name__
            row = admission._row("alpha", entry["delivery_id"])  # an independent read: the pause is not written
            inside.append((_parts(facts), refused, admission.paused("alpha", row)))
        return real(conn, entry, **changes)
    monkeypatch.setattr(admission, "_swap", swap)
    granted = admission._grant(REPO.lower(), flying)
    assert granted["board"] == "alpha"
    [(parts, refused, pause)] = inside
    assert parts == {"config": False, "owner": False, "file": False, "dispatch": False, "board": False,
                     "ledger": False, "guard": False}
    assert pause is None and refused == ("TimeoutError" if scope in ("board", "inactive") else None)
    assert _parts(facts) == _ALL_FREE
    write()  # after the COMMIT the same writer takes effect
    typed = _WRITERS[scope][0]
    a_id = granted["delivery_id"]
    assert admission.paused("alpha", admission._row("alpha", a_id)) == typed
    entries = _ledger(root)
    assert [(e["board"], e["state"], e["reason"], e["generation"]) for e in entries] == [
        ("alpha", "active", "granted", 1), ("beta", "queued", None, 0)]
    ran = []
    with pytest.raises(admission.Waiting) as refused:
        with admission.guard(dbs["alpha"], granted, "push", a_head, None):
            ran.append("push")
    assert ran == [] and (refused.value.code, refused.value.detail) == (
        "admission_wait", f"delivery {a_id} is paused: {typed}")
    if scope in ("exact_base", "delivery_off"):  # off for the repository: settlement parks A, and B with it
        admission.settle(REPO.lower())
        assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
            ("alpha", "parked", typed), ("beta", "parked", typed)]
        assert host.pulls == {} and host.of("ci_start") == []
        _admission(root, REPO)  # on again: the next pass grants as before
        _tick(kb, host, dbs["beta"], "beta")
        assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
            ("alpha", "active", "granted"), ("beta", "queued", "resumed")]  # A, the older, takes the slot again
        return
    _tick(kb, host, dbs["beta"], "beta")
    assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
        ("alpha", "parked", typed), ("beta", "active", "granted")]
    assert _pull_of(host, b_tid) is not None and _pull_of(host, a_tid) is None
    assert _pushes(host, f"delivery/{a_tid}") == [] and a_head not in [e["head"] for e in host.of("ci_start")]


class _TimedLock:
    """``_CONFIG_LOCK`` with the boundary's own use recorded: its timed acquire and its release. ``with`` passes through."""

    def __init__(self, lock, events: list):
        self._lock, self._events = lock, events

    def acquire(self, blocking=True, timeout=-1):
        got = self._lock.acquire(blocking, timeout)
        if got and timeout != -1:
            self._events.append("config")
        return got

    def release(self):
        self._lock.release()
        self._events.append("-config")

    def __enter__(self):
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def _record(monkeypatch, facts: dict) -> list:
    """Every part of the grant recorded as it is taken (``x``) and freed (``-x``), in order: the operation guard, the
    board's ownership guard (``owner``), the configuration lock, the configuration file's lock (``file``), alpha's
    dispatch lock (with what it yields), the BEGIN IMMEDIATE and ROLLBACK on alpha's store, and the ledger
    transaction."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission

    kb, store, events = facts["kb"], facts["dbs"]["alpha"], []

    def recorded(name, real, show=False):
        @contextlib.contextmanager
        def part(*args, **kwargs):
            with real(*args, **kwargs) as value:
                events.append(f"{name}:{value}" if show else name)
                try:
                    yield value
                finally:
                    events.append(f"-{name}")
        return part
    monkeypatch.setattr(admission, "operation_guard", recorded("guard", admission.operation_guard))
    monkeypatch.setattr(admission, "_ownership_guard", recorded("owner", admission._ownership_guard))
    monkeypatch.setattr(cfg, "_CONFIG_LOCK", _TimedLock(cfg._CONFIG_LOCK, events))
    monkeypatch.setattr(cfg, "_config_file_lock", recorded("file", cfg._config_file_lock))
    tick = recorded("dispatch", kb._dispatch_tick_lock, show=True)
    real_tick = kb._dispatch_tick_lock
    monkeypatch.setattr(kb, "_dispatch_tick_lock",
                        lambda path, **kw: tick(path, **kw) if Path(path) == Path(store) else real_tick(path, **kw))
    monkeypatch.setattr(admission, "_txn", recorded("ledger", admission._txn))
    real_connect = kb.connect

    def connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        if kwargs.get("db_path") is not None and Path(kwargs["db_path"]) == Path(store):
            conn.set_trace_callback(lambda sql: events.append({"BEGIN IMMEDIATE": "board", "ROLLBACK": "-board"}[sql])
                                    if sql in ("BEGIN IMMEDIATE", "ROLLBACK") else None)
        return conn
    monkeypatch.setattr(kb, "connect", connect)
    return events


_ORDER = ["guard", "owner", "config", "file", "dispatch:True", "board", "ledger", "-ledger", "-board", "-dispatch",
          "-file", "-config", "-owner", "-guard"]


@pytest.mark.parametrize("case", ["grant", "refusal", "row_raises", "write_fails"])
def test_4877_boundary_lock_order_and_release(exact, host, monkeypatch, tmp_path, case):
    """Test 2: the grant takes the guard once and first, then alpha's ownership guard, the configuration lock, the
    configuration file's lock, alpha's dispatch lock, alpha's store write lock and the ledger, and frees them in
    reverse, the guard last, on every exit: a grant, a refusal on a pause, a row read that raises at the grant and a
    ledger write that fails after its open. Every part is free afterwards; only the grant leaves a written entry."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, root = facts["kb"], facts["root"]
    flying = _both_queued(facts)
    before = _ledger(root)
    if case == "refusal":
        kb.write_board_dispatch_state("alpha", dispatch_paused_by_owner=True)
    real_row, real_swap = admission._row, admission._swap
    if case == "row_raises":
        monkeypatch.setattr(admission, "_row", lambda board, delivery_id, conn=None: (
            real_row(board, delivery_id) if conn is None else (_ for _ in ()).throw(RuntimeError("row read"))))
    if case == "write_fails":
        def swap(conn, entry, **changes):
            real_swap(conn, entry, **changes)
            raise sqlite3.OperationalError("disk I/O error")
        monkeypatch.setattr(admission, "_swap", swap)
    if case == "refusal":  # the run reads see the board as it was; the pause is read at the grant
        monkeypatch.setattr(admission, "_runs", lambda repository, entry_id: True)
    events = _record(monkeypatch, facts)
    raised = {"grant": None, "refusal": admission.Waiting, "row_raises": RuntimeError,
              "write_fails": sqlite3.OperationalError}[case]
    if raised is None:
        granted = admission._grant(REPO.lower(), flying)
        assert (granted["board"], granted["state"], granted["generation"]) == ("alpha", "active", 1)
    else:
        with pytest.raises(raised):
            admission._grant(REPO.lower(), flying)
    assert events == _ORDER
    assert _parts(facts) == _ALL_FREE
    if raised is None:
        assert [(e["board"], e["state"], e["reason"]) for e in _ledger(root)] == [
            ("alpha", "active", "granted"), ("beta", "queued", None)]
    else:
        assert _ledger(root) == before


@contextlib.contextmanager
def _held_elsewhere(part: str, facts: dict, tick):
    """``part`` held by someone else for the duration: the configuration lock by another thread (taken only once the
    grant is past its run reads, which read the configuration), alpha's dispatch lock or its store's write lock on a
    handle of their own."""
    from hermes_cli import config as cfg

    store = facts["dbs"]["alpha"]
    if part == "dispatch":  # ``tick``: the kernel's own dispatch lock, unrecorded
        with tick(store, wait_seconds=0, fail_open=False) as held:
            assert held
            yield
        return
    if part == "board":
        conn = sqlite3.connect(store, isolation_level=None)
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        finally:
            conn.execute("ROLLBACK")
            conn.close()
        return
    taken, done = threading.Event(), threading.Event()

    def hold():
        with cfg._CONFIG_LOCK:
            taken.set()
            done.wait(WAIT)
    other = threading.Thread(target=hold)
    other.start()
    assert taken.wait(WAIT)
    try:
        yield
    finally:
        done.set()
        other.join(WAIT)


@pytest.mark.parametrize("part", ["owner", "config", "file", "dispatch", "board", "store"])
def test_4877_boundary_a_busy_part_refuses_and_writes_nothing(exact, host, monkeypatch, tmp_path, part):
    """Test 2: each part of the boundary busy when the grant comes to it (the configuration lock, alpha's dispatch lock
    and its store's write lock held elsewhere for longer than the grant waits; alpha's ownership guard and the
    configuration file's lock refused, each lock file a directory; the store not openable): the grant refuses with
    admission_wait naming the part and the board, writes nothing, and frees what it took, in reverse order, the guard
    last."""
    import types

    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, root = facts["kb"], facts["root"]
    flying = _both_queued(facts)
    before = _ledger(root)
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 2)  # each wait is two seconds, not five
    tick, armed = kb._dispatch_tick_lock, []
    events = _record(monkeypatch, facts)
    unlockable = {"owner": _guard_lock_path(root, "alpha"), "file": _config_lock_path(cfg.get_config_path().parent)}
    if part in unlockable:  # a lock file that cannot be opened: refused, never skipped
        unlockable[part].unlink(missing_ok=True)
        unlockable[part].mkdir(parents=True)
    if part == "store":
        def unopenable(*args, **kwargs):
            raise kb.BoardFenceClosedError(types.SimpleNamespace(message="the board's removal fence is closed"))
        real_connect = kb.connect
        monkeypatch.setattr(kb, "connect", lambda *args, **kwargs: (
            unopenable() if armed and Path(kwargs.get("db_path") or "") == Path(facts["dbs"]["alpha"])
            else real_connect(*args, **kwargs)))
    real_first, busy = admission._first, contextlib.ExitStack()

    def first(*args):  # right before the boundary: the run reads are done, the guard is held
        if not armed:
            armed.append(True)
            if part in ("dispatch", "board"):
                busy.enter_context(_held_elsewhere(part, facts, tick))
        return real_first(*args)
    monkeypatch.setattr(admission, "_first", first)
    if part == "config":  # fa45b373: taken once alpha's store is open, before the lock (the open reads the configuration)
        opened = kb.connect

        def connect(*args, **kwargs):
            conn = opened(*args, **kwargs)
            if armed and len(armed) == 1 and Path(kwargs.get("db_path") or "") == Path(facts["dbs"]["alpha"]):
                armed.append(True)
                busy.enter_context(_held_elsewhere(part, facts, tick))
            return conn
        monkeypatch.setattr(kb, "connect", connect)
    with busy, pytest.raises(admission.Waiting) as waiting:
        admission._grant(REPO.lower(), flying)
    detail = {"owner": "the ownership guard of board alpha cannot be locked: IsADirectoryError",
              "config": "the configuration lock is busy at the grant on board alpha",
              "file": "the configuration file lock is refused at the grant on board alpha",
              "dispatch": "the dispatch lock of board alpha is busy",
              "board": "the store of board alpha cannot be locked: OperationalError",
              "store": "the store of board alpha cannot be locked: BoardFenceClosedError"}[part]
    said = waiting.value.detail.replace(": PermissionError", ": IsADirectoryError")  # Windows' error for a directory
    assert (waiting.value.code, said) == ("admission_wait", detail)
    assert events == {"owner": ["guard", "-guard"], "config": ["guard", "owner", "-owner", "-guard"],
                      "file": ["guard", "owner", "config", "-config", "-owner", "-guard"],
                      "dispatch": ["guard", "owner", "config", "file", "dispatch:False", "-dispatch", "-file",
                                   "-config", "-owner", "-guard"],
                      "board": ["guard", "owner", "config", "file", "dispatch:True", "board", "-dispatch", "-file",
                                "-config", "-owner", "-guard"],
                      "store": ["guard", "-guard"]}[part]  # fa45b373: the store is opened before the locks
    if part in unlockable:
        unlockable[part].rmdir()
    assert _parts(facts) == _ALL_FREE and _ledger(root) == before


def _zero_wait(kb, store: Path) -> dict:
    """``store``'s dispatch lock and write lock as a zero-wait attempt of each finds them: True when taken at once."""
    found = {}
    with kb._dispatch_tick_lock(store, wait_seconds=0, fail_open=False) as held:
        found["dispatch"] = held
    conn = sqlite3.connect(store, timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
        found["store"] = True
    except sqlite3.OperationalError:
        found["store"] = False
    finally:
        conn.close()
    return found


def test_4877_boundary_a_worker_pass_locks_the_other_boards_own_locks(exact, host, monkeypatch, tmp_path):
    """Test 3: under the worker's exact environment (its own board and file pinned, its card set, a profile home under
    the root), beta's pass grants A of the other board, alpha: inside the boundary alpha's own dispatch lock and store
    are held, and so are alpha's ownership guard at the root and the lock of the effective configuration file (the
    worker profile's); the worker's pinned board and its ownership guard are not, nor the route lock file the previous
    version left for the worker's profile, which stays as it was. Once alpha's owner pauses it after the grant, the
    next pass parks A and grants B. The proof is counted apart from the ledger: the host's own log and
    the board rows show B's effects only, and nothing of A."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, dbs, root, own = facts["kb"], facts["dbs"], facts["root"], facts["worker"]["own_db"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    assert os.environ["HERMES_KANBAN_DB"] == str(own) and os.environ.get("HERMES_KANBAN_TASK")
    assert Path(os.environ["HERMES_HOME"]).is_relative_to(root / "profiles")
    real, inside = admission._swap, []
    old = _route_lock_path(root, Path(os.environ["HERMES_HOME"]).name)  # left by the previous version
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b"previous version\n")
    locks = {"owner": _guard_lock_path(root, "alpha"), "pinned owner": _guard_lock_path(root, "proj-a"),
             "file": _config_lock_path(Path(os.environ["HERMES_HOME"])), "old route": old}
    assert cfg.get_config_path().parent == Path(os.environ["HERMES_HOME"])

    def swap(conn, entry, **changes):
        if changes.get("state") == "active" and not inside:
            inside.append((entry["board"], _zero_wait(kb, dbs["alpha"]), _zero_wait(kb, Path(own)),
                           {name: _lock_free(path) for name, path in locks.items()}))
        return real(conn, entry, **changes)
    monkeypatch.setattr(admission, "_swap", swap)
    _tick(kb, host, dbs["beta"], "beta")
    assert inside == [("alpha", {"dispatch": False, "store": False}, {"dispatch": True, "store": True},
                       {"owner": False, "pinned owner": True, "file": False, "old route": True})]
    assert _zero_wait(kb, dbs["alpha"]) == {"dispatch": True, "store": True}
    assert all(_lock_free(path) for path in locks.values()) and old.read_bytes() == b"previous version\n"
    kb.write_board_dispatch_state("alpha", dispatch_paused_by_owner=True)  # after the grant: the owner pauses alpha
    _tick(kb, host, dbs["alpha"], "alpha")  # alpha paused: A's effects do not run
    _tick(kb, host, dbs["beta"], "beta")
    # the independent count: the host's own log and the board rows, never the ledger
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{b_tid}"]
    assert [e["head"] for e in host.of("ci_start")] == [b_head] and a_head != b_head
    assert (_pushes(host, f"delivery/{a_tid}"), _pushes(host, f"delivery/{b_tid}")) == ([], [b_head])
    assert [row["pull_request_number"] for row in _rows_of(dbs["alpha"], a_tid)] == [None]
    assert [row["pull_request_number"] for row in _rows_of(dbs["beta"], b_tid)] == [_pull_of(host, b_tid)]


@pytest.mark.parametrize("part", ["file", "owner"])
def test_4877_boundary_a_held_writer_lock_refuses_within_its_bound(exact, host, monkeypatch, tmp_path, part):
    """Test 2, the two locks the grant shares with the pause writers, each waited for at most OPERATION_LOCK_SECONDS:
    while another thread holds the configuration file's lock (as a setting writer takes it) or alpha's ownership guard
    (through the owner's own guard), the grant refuses with admission_wait naming that part and the board, writes
    nothing and has freed every other part, after its bound and long before the holder is done; once the holder is
    done every part is free."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import owner_workspace as ow

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    root = facts["root"]
    flying = _both_queued(facts)
    before = _ledger(root)
    monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 1)
    taken, done = threading.Event(), threading.Event()

    def hold():
        with cfg._config_file_lock(cfg.get_config_path()) if part == "file" else ow._global_board_guard("alpha"):
            taken.set()
            done.wait(WAIT)
    other = threading.Thread(target=hold, daemon=True)
    other.start()
    try:
        assert taken.wait(WAIT)
        started = time.monotonic()
        with pytest.raises(admission.Waiting) as waiting:
            admission._grant(REPO.lower(), flying)
        waited = time.monotonic() - started
        during = _parts(facts)
    finally:
        done.set()
        other.join(WAIT)
    detail = {"file": "the configuration file lock is busy at the grant on board alpha",
              "owner": "the ownership guard of board alpha is busy at the grant"}[part]
    assert (waiting.value.code, waiting.value.detail) == ("admission_wait", detail)
    assert during == dict(_ALL_FREE, **{part: False}) and _ledger(root) == before
    assert 1 <= waited < WAIT / 4  # its bound, not the holder's
    assert not other.is_alive() and _parts(facts) == _ALL_FREE


@pytest.mark.linux_only
def test_4877_boundary_a_link_at_the_configuration_lock_refuses_the_grant(exact, host, monkeypatch, tmp_path):
    """Finding e516b8d6, the grant's path: a symbolic link at the effective configuration file's lock, to a placeholder
    with content. The grant waits as refused (admission_wait naming the configuration file lock and the board), writes
    nothing and has freed every part; the placeholder keeps its inode, owner, group, mode and bytes."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    root = facts["root"]
    flying = _both_queued(facts)
    before = _ledger(root)
    placeholder = tmp_path / "elsewhere" / "placeholder"
    placeholder.parent.mkdir()
    placeholder.write_bytes(b"placeholder\n")
    os.chmod(placeholder, 0o604)
    lock = _config_lock_path(cfg.get_config_path().parent)
    lock.unlink(missing_ok=True)
    lock.symlink_to(placeholder)
    left = _identity(placeholder)
    with pytest.raises(admission.Waiting) as waiting:
        admission._grant(REPO.lower(), flying)
    assert (waiting.value.code, waiting.value.detail) == (
        "admission_wait", "the configuration file lock is refused at the grant on board alpha")
    assert _ledger(root) == before and _identity(placeholder) == left and placeholder.read_bytes() == b"placeholder\n"
    assert os.readlink(lock) == str(placeholder) and _parts(facts) == _ALL_FREE


def test_4877_boundary_admission_off_by_default_is_never_entered(exact, host, monkeypatch):
    """Test 4: admission at its default: the boundary is never entered (no ownership guard, configuration, configuration
    file, dispatch or store lock taken for it) and no lock or ledger file of admission is made; the delivery publishes
    as today."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission

    kb, root, repo, gh = exact
    _admission(root)
    entered = []
    real_boundary, real_owner, real_file = admission._boundary, admission._ownership_guard, cfg._config_file_lock
    monkeypatch.setattr(admission, "_boundary",
                        lambda board: entered.append(("boundary", board)) or real_boundary(board))
    monkeypatch.setattr(admission, "_ownership_guard",
                        lambda board: entered.append(("owner", board)) or real_owner(board))
    monkeypatch.setattr(cfg, "_config_file_lock",
                        lambda path, **kw: entered.append(("file", path)) or real_file(path, **kw))
    monkeypatch.setattr(cfg, "_CONFIG_LOCK", _TimedLock(cfg._CONFIG_LOCK, entered))
    locks = sorted((root / "kanban" / "locks").glob("*")) if (root / "kanban" / "locks").exists() else []
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _tick(kb, host, db, "default")
    assert [pull["ref"] for pull in host.pulls.values()] == [f"delivery/{tid}"] and _pushes(host, f"delivery/{tid}") == [head]
    assert entered == [] and admission.admission_repositories() == frozenset()
    assert not admission.ledger_path().exists() and not (root / "kanban" / "admission-locks").exists()
    after = sorted((root / "kanban" / "locks").glob("*")) if (root / "kanban" / "locks").exists() else []
    assert after == locks


@pytest.mark.parametrize("edge", ["no_store", "zero_wait", "holder_of_the_previous_version", "empty"])
def test_4877_boundary_edges(exact, host, monkeypatch, tmp_path, edge):
    """Test 5, the boundary's own inputs and reads: a board whose store is gone at the grant fails closed (the row is
    unread, so the delivery is paused: refused, nothing written, no ownership guard, dispatch or store lock); a wait of
    zero takes each free part at once (one attempt each) and grants; an entry already holding the slot, stored by the
    previous version, is returned as it is and the boundary is not entered; an empty ledger grants nothing and enters
    nothing."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    root = facts["root"]
    flying = _both_queued(facts)
    if edge == "empty":  # a ledger with no entries for the repository
        _raw(admission.ledger_path(), "DELETE FROM admission")
    if edge == "holder_of_the_previous_version":  # as the previous version stored a grant
        now = int(time.time())
        _raw(admission.ledger_path(), "UPDATE admission SET state = 'active', reason = 'granted', generation = 1, "
             "granted_at = ?, progress_until = ? WHERE board = 'alpha'", now, now + 3600)
    if edge == "zero_wait":
        monkeypatch.setattr(admission, "OPERATION_LOCK_SECONDS", 0)
    before = _ledger(root)
    if edge == "no_store":
        real_store, armed = admission.board_store, []
        real_first = admission._first

        def first(*args):  # the run reads are done: the store goes now
            armed.append(True)
            return real_first(*args)
        monkeypatch.setattr(admission, "_first", first)
        monkeypatch.setattr(admission, "board_store", lambda board: None if armed else real_store(board))
    events = _record(monkeypatch, facts)
    if edge == "no_store":
        with pytest.raises(admission.Waiting) as waiting:
            admission._grant(REPO.lower(), flying)
        a_id = before[0]["delivery_id"]
        assert waiting.value.detail == f"delivery {a_id} is paused at its grant: delivery_paused (delivery {a_id})"
        assert events == ["guard", "config", "file", "ledger", "-ledger", "-file", "-config", "-guard"]  # no "owner"
        assert _ledger(root) == before
    elif edge == "zero_wait":
        assert admission._grant(REPO.lower(), flying)["board"] == "alpha" and events == _ORDER
    else:
        held = admission._grant(REPO.lower(), flying)
        assert events == ["guard", "-guard"] and _ledger(root) == before
        if edge == "empty":
            assert held is None and before == []
        else:
            assert (held["id"], held["board"], held["state"], held["generation"]) == (
                before[0]["id"], "alpha", "active", 1)
    assert _parts(facts) == _ALL_FREE


# --- card 4877 (rework 2): the ordinary profile's settings CLI, a concurrent board open, the ordinary writer ---------
# The profile whose configuration the grant reads is an ordinary named one (neither admitted nor enrolled). Its
# supported writer of the three settings, the settings CLI in a process of its own, takes the configuration lock and the
# configuration file's lock as the grant does (rework 3: never the route lock, so it needs nothing of the board storage,
# and from any kanban root): it lands before the grant's boundary (the pause wins) or after its ledger
# COMMIT (the grant wins). The grant opens its board's store before the configuration lock, so an ordinary open of
# another board in the same process (the store-init mutex, then the configuration) never waits on it in a cycle.
_SETTINGS = {"kanban.delivery.enabled": ("false", False, "delivery_disabled", "delivery {}"),
             "kanban.delivery.exact_base": ("false", False, "delivery_disabled", "exact base"),
             "kanban.dispatch_require_board_activation": ("true", True, "board_inactive", "board alpha")}


def _ordinary(facts: dict, monkeypatch) -> Path:
    """The deliveries' profile made an ordinary named one: its home under the root's profiles, its configuration with
    admission on, the deliveries' project in its registry, and alpha not activated (strict activation on pauses it)."""
    from hermes_cli import config as cfg
    from hermes_cli.profiles import profile_name_for_home

    kb, root = facts["kb"], facts["root"]
    home = root / "profiles" / "ordinary"
    home.mkdir(parents=True)
    _admission(home, REPO)
    for name, (tid, _) in (("alpha", facts["a"]), ("beta", facts["b"])):
        _registered(facts["dbs"][name], tid, facts["repo"], home=home)
    kb.write_board_dispatch_state("alpha", dispatch_enabled=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert root == Path.home() / ".hermes" and kb.kanban_home() == root
    assert cfg.get_config_path() == home / "config.yaml" and profile_name_for_home(home) == "ordinary"
    assert not cfg._profile_is_admitted("ordinary") and not cfg._profile_under_policy("ordinary")
    return home


def _settings_cli(root: Path, home: Path, key: str, value: str, kanban_home: Path = None, user: int = None,
                  group: int = None):
    """``hermes config set <key> <value>`` in a process of its own, as the owner runs it for ``home``'s profile: an
    explicit environment naming its home, its Hermes home and its kanban home (the root's unless ``kanban_home``); as
    the account ``user`` and ``group``, with no other group, when given (POSIX only)."""
    import subprocess
    import sys

    env = dict(os.environ, HOME=str(root.parent), USERPROFILE=str(root.parent), HERMES_HOME=str(home),
               HERMES_KANBAN_HOME=str(kanban_home or root))
    env.pop("HERMES_PROFILE", None)
    account = {} if user is None else {"user": user, "group": group, "extra_groups": []}
    return subprocess.Popen([sys.executable, "-m", "hermes_cli.main", "config", "set", key, value],
                            cwd=Path(__file__).resolve().parents[2], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **account)


def _setting_of(home: Path, key: str):
    """``key`` as ``home``'s configuration file holds it now, read apart from the process's configuration cache."""
    import yaml

    value = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _waits_on(pid: int, path: Path):
    """Whether process ``pid`` now waits on the kernel lock of ``path`` (a blocked request in /proc/locks); None where
    the kernel's lock table cannot be read."""
    try:
        lines, inode = Path("/proc/locks").read_text(encoding="utf-8").splitlines(), path.stat().st_ino
    except OSError:
        return None
    return any(len(fields) > 6 and fields[1] == "->" and fields[5] == str(pid)
               and fields[6].rsplit(":", 1)[-1] == str(inode) for fields in (line.split() for line in lines))


def _blocked(cli, path: Path):
    """Waits, bounded, until ``cli`` waits on ``path``'s kernel lock (True) or exits (False). Where the lock table
    cannot be read, a bounded wait in which a CLI that takes no lock lands and exits (None)."""
    import subprocess

    deadline = time.monotonic() + WAIT
    while cli.poll() is None and time.monotonic() < deadline:
        waits = _waits_on(cli.pid, path)
        if waits is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                cli.wait(WAIT)
            return None
        if waits:
            return True
        time.sleep(0.05)
    return False


def _config_lock_path(home: Path) -> Path:
    """The lock file beside the profile's real configuration file, as every configuration writer and the grant take
    it."""
    return Path(os.path.realpath(home / "config.yaml") + ".lock")


@pytest.mark.parametrize("roots", ["same", "split"])
@pytest.mark.parametrize("order", ["pause_wins", "grant_wins"])
@pytest.mark.parametrize("key", list(_SETTINGS))
def test_4877_cli_setting_of_an_ordinary_profile_against_the_grant(exact, host, monkeypatch, tmp_path, key, order,
                                                                    roots):
    """Findings 2a692661 and F-A: the settings CLI of an ordinary named profile, run for real in a process of its own,
    writes each setting to its pausing value (delivery off, exact base off, strict activation on) in either order
    against the grant of A (alpha), queued before B (beta); with the grant's kanban root (``same``) or another one of
    its own (``split``: the same Hermes home, so the same profile and configuration file). The pause wins: run to
    completion (exit 0) after the grant's run reads and before its boundary, the grant reads the pause there and
    refuses; an independent read of the ledger shows A and B queued, generation 0. The grant wins: started after the
    grant's pause read inside the boundary and before its ledger COMMIT, the CLI waits on the configuration file's
    lock, has not exited and the file holds the old value; once the grant commits it exits 0 with the new value
    saved, and the ledger shows A active, generation 1, and B queued."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    root = facts["root"]
    home = _ordinary(facts, monkeypatch)
    kanban_home = root if roots == "same" else tmp_path / "split" / ".hermes"
    kanban_home.mkdir(parents=True, exist_ok=True)
    value, saved, typed, named = _SETTINGS[key]
    old = _setting_of(home, key)
    flying = _both_queued(facts)
    clis, seen = [], []
    real_first, real_swap = admission._first, admission._swap

    def first(*args):  # the run reads are done and the guard is held; the boundary is not taken yet
        if not clis:
            clis.append(_settings_cli(root, home, key, value, kanban_home))
            seen.append(clis[0].communicate(timeout=WAIT)[0])
        return real_first(*args)

    def swap(conn, entry, **changes):  # after the grant's pause read, before its ledger COMMIT
        if changes.get("state") == "active" and not clis:
            clis.append(_settings_cli(root, home, key, value, kanban_home))
            seen.append((_blocked(clis[0], _config_lock_path(home)), clis[0].poll(), _setting_of(home, key)))
        return real_swap(conn, entry, **changes)
    monkeypatch.setattr(admission, "_first" if order == "pause_wins" else "_swap",
                        first if order == "pause_wins" else swap)
    try:
        if order == "pause_wins":
            with pytest.raises(admission.Waiting) as waiting:
                admission._grant(REPO.lower(), flying)
        else:
            granted = admission._grant(REPO.lower(), flying)
        out = clis[0].communicate(timeout=WAIT)[0] if order == "grant_wins" else seen[0]
    finally:
        for cli in clis:
            if cli.poll() is None:
                cli.kill()
                cli.wait(WAIT)
    assert clis[0].returncode == 0, out
    assert _setting_of(home, key) == saved != old
    entries = _ledger(root)
    a_id = entries[0]["delivery_id"]
    if order == "pause_wins":
        assert (waiting.value.code, waiting.value.detail) == (
            "admission_wait", f"delivery {a_id} is paused at its grant: {typed} ({named.format(a_id)})")
        assert [(e["board"], e["state"], e["generation"]) for e in entries] == [("alpha", "queued", 0),
                                                                                  ("beta", "queued", 0)]
        return
    [(blocked, running, during)] = seen
    assert blocked is not False and running is None and during == old  # waiting on the file's lock, nothing saved
    assert (granted["board"], granted["state"], granted["generation"]) == ("alpha", "active", 1)
    assert [(e["board"], e["state"], e["reason"], e["generation"]) for e in entries] == [
        ("alpha", "active", "granted", 1), ("beta", "queued", None, 0)]


def test_4877_boundary_a_concurrent_board_open_does_not_deadlock_the_grant(exact, host, monkeypatch, tmp_path):
    """Finding fa45b373: in one process, while the grant is inside its boundary (the configuration lock held, the
    configuration file's lock next), another thread opens beta's store by the ordinary open path and is inside the
    store-init mutex, about to read its journal settings under the configuration lock. The grant prepared alpha's store
    before the configuration lock, so it waits on nothing the open holds: both finish (daemon threads, each joined
    within ``WAIT``), A is granted (active, generation 1) and B stays queued."""
    import hermes_state_wal
    from hermes_cli import config as cfg
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    flying = _both_queued(facts)
    in_boundary, in_open, opener, result, opened = threading.Event(), threading.Event(), [], [], []
    real_file, real_mode = cfg._config_file_lock, hermes_state_wal.resolve_journal_mode

    def file_lock(path, **kwargs):  # the grant holds the configuration lock: the other open is let into the mutex
        if kwargs.get("wait_seconds") is not None:  # the grant's bounded take, never a writer's
            in_boundary.set()
            in_open.wait(WAIT)
        return real_file(path, **kwargs)

    def mode(*args, **kwargs):  # the other open holds the store-init mutex; its journal read takes the configuration
        if threading.get_ident() in opener:
            in_open.set()
        return real_mode(*args, **kwargs)
    monkeypatch.setattr(cfg, "_config_file_lock", file_lock)
    monkeypatch.setattr(hermes_state_wal, "resolve_journal_mode", mode)

    def other():
        opener.append(threading.get_ident())
        conn = kb.connect(db_path=dbs["beta"])
        try:
            opened.append(conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
        finally:
            conn.close()
    grant = threading.Thread(target=lambda: result.append(admission._grant(REPO.lower(), flying)), daemon=True)
    grant.start()
    assert in_boundary.wait(WAIT)
    reader = threading.Thread(target=other, daemon=True)
    reader.start()
    grant.join(WAIT)
    reader.join(WAIT)
    assert (grant.is_alive(), reader.is_alive(), in_open.is_set()) == (False, False, True)
    assert (result[0]["board"], result[0]["state"], result[0]["generation"]) == ("alpha", "active", 1)
    assert len(opened) == 1
    assert [(e["board"], e["state"], e["generation"]) for e in _ledger(root)] == [("alpha", "active", 1),
                                                                                  ("beta", "queued", 0)]


def _ordinary_home(tmp_path, monkeypatch) -> tuple:
    """A root of its own whose Hermes home is an ordinary named profile under it: ``(root, profile home)``."""
    from hermes_cli import config as cfg
    from hermes_cli import kanban_db as kb
    from hermes_cli.profiles import profile_name_for_home

    root = tmp_path / ".hermes"
    home = root / "profiles" / "ordinary"
    home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    _admission(home, REPO)
    assert kb.kanban_home() == root and profile_name_for_home(home) == "ordinary"
    assert not cfg._profile_is_admitted("ordinary") and not cfg._profile_under_policy("ordinary")
    return root, home


def _config_free() -> bool:
    """A zero-wait attempt of the configuration lock from another thread: True when taken at once."""
    from hermes_cli import config as cfg

    found = []

    def attempt():
        found.append(cfg._CONFIG_LOCK.acquire(blocking=False))
        if found[0]:
            cfg._CONFIG_LOCK.release()
    other = threading.Thread(target=attempt, daemon=True)
    other.start()
    other.join(WAIT)
    return found == [True]


_ORDINARY_WRITERS = {
    "save_shared_config_key": lambda cfg, path: cfg.save_shared_config_key(path, "kanban.delivery.enabled", False),
    "config_set_unset": lambda cfg, path: cfg._write_user_config_guarded(
        path, {"kanban": {"delivery": {"enabled": False}}}),
    "save_config": lambda cfg, path: cfg.save_config({"kanban": {"delivery": {"enabled": False}}}),
}


@pytest.mark.parametrize("writer", list(_ORDINARY_WRITERS))
def test_4877_ordinary_writer_fails_closed_without_its_configuration_file_lock(tmp_path, monkeypatch, writer):
    """Findings 2a692661 and F-C: each supported writer of the settings for an ordinary profile takes its configuration
    file's lock; when that lock cannot be taken (``config.yaml.lock`` is a directory), the write is refused with an
    error naming the lock file and the configuration is unchanged."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    _config_lock_path(home).mkdir()
    before = (home / "config.yaml").read_bytes()
    with pytest.raises(RuntimeError) as refused:
        _ORDINARY_WRITERS[writer](cfg, home / "config.yaml")
    assert str(refused.value).startswith(f"the configuration lock {_config_lock_path(home)} cannot be taken: ")
    assert (home / "config.yaml").read_bytes() == before


def test_4877_ordinary_writer_takes_the_locks_and_nothing_else(tmp_path, monkeypatch):
    """Findings 2a692661 and F-C, the ordinary path: it answers False and runs no fence, validation or compare-and-swap
    (the route decision is never entered), while it holds the configuration lock (another thread cannot take it) and
    its configuration file's lock (a zero-wait attempt fails), and neither the profile's route lock (a zero-wait
    attempt succeeds, and the file the previous version left is unchanged) nor a route registration; a nested write
    of the same path re-enters instead of blocking; all of it freed after. Run in a daemon thread joined within
    ``WAIT``."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, seen = home / "config.yaml", {}
    _route_lock_path(root, "ordinary").parent.mkdir(parents=True, exist_ok=True)
    _route_lock_path(root, "ordinary").write_bytes(b"previous version\n")  # left by the previous version

    def decision(*args, **kwargs):
        raise AssertionError("the ordinary path runs no validation or compare-and-swap")
    monkeypatch.setattr(cfg, "_route_write_decision", decision)

    def write():
        with cfg.profile_route_write(path) as answer:
            seen.update(answer=answer, registered=str(path) in cfg._ROUTE_LOCKS_HELD.get(),
                        route=_lock_free(_route_lock_path(root, "ordinary")), file=_lock_free(_config_lock_path(home)),
                        config=_config_free())
            with cfg.profile_route_write(path) as nested:
                seen["nested"] = nested
        seen["after"] = _lock_free(_config_lock_path(home))
    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    writer.join(WAIT)
    assert not writer.is_alive()
    assert seen == {"answer": False, "registered": False, "route": True, "file": False, "config": False,
                    "nested": False, "after": True}
    assert _config_free() and _lock_free(_config_lock_path(home))
    assert _route_lock_path(root, "ordinary").read_bytes() == b"previous version\n"


@pytest.mark.parametrize("change", ["moved", "replaced", "unreadable"])
def test_4877_boundary_a_store_changed_after_its_open_refuses(exact, host, monkeypatch, tmp_path, change):
    """Finding fa45b373, the canonical store: alpha's store is prepared before the locks, so once they are held it is
    checked again. The registry no longer names that path, the path names another file than the one opened (its
    identity differs) or the path cannot be read: each refuses with admission_wait, writes nothing and frees every
    part in reverse, the guard last."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, root, store = facts["kb"], facts["root"], facts["dbs"]["alpha"]
    flying = _both_queued(facts)
    before = _ledger(root)
    events = _record(monkeypatch, facts)
    real_first, real_store, real_identity = admission._first, admission.board_store, admission._identity
    recorded, armed, opened = kb.connect, [], []

    def first(*args):  # the run reads are done: the next open of alpha's store is the boundary's own
        armed.append(True)
        return real_first(*args)

    def connect(*args, **kwargs):
        conn = recorded(*args, **kwargs)
        if armed and Path(kwargs.get("db_path") or "") == Path(store):
            opened.append(True)
        return conn

    def identity(path):  # after the open: another file at the path, or a path that cannot be read
        if not opened:
            return real_identity(path)
        if change == "unreadable":
            raise PermissionError(13, "the store's path cannot be read")
        dev, ino = real_identity(path)
        return dev, ino + 1
    monkeypatch.setattr(admission, "_first", first)
    monkeypatch.setattr(kb, "connect", connect)
    if change == "moved":
        monkeypatch.setattr(admission, "board_store", lambda board: None if opened else real_store(board))
    else:
        monkeypatch.setattr(admission, "_identity", identity)
    with pytest.raises(admission.Waiting) as waiting:
        admission._grant(REPO.lower(), flying)
    assert (waiting.value.code, waiting.value.detail) == ("admission_wait",
                                                          "the store of board alpha changed at the grant")
    assert opened == [True] and events == ["guard", "owner", "config", "file", "dispatch:True", "board", "-board",
                                           "-dispatch", "-file", "-config", "-owner", "-guard"]
    assert _ledger(root) == before and _parts(facts) == _ALL_FREE


# --- card 4877 (rework 3): one lock of the canonical configuration file; the board's ownership guard at the grant -----
# The grant and every supported configuration writer share the lock file beside the real configuration file
# (``<config>.lock``), whatever kanban root or pin each process has (F-A); an ordinary write takes that lock and
# ``_CONFIG_LOCK`` only, so it needs nothing of the board storage (F-C); the grant also holds its board's ownership
# guard at the root, the lock the owner's Project lifecycle action holds through its write of the board's metadata
# (F-B).
_DISPLAY_WRITERS = {
    "save_shared_config_key": lambda cfg, path: cfg.save_shared_config_key(path, "display.compact", True),
    "config_set_unset": lambda cfg, path: cfg._write_user_config_guarded(
        path, dict(cfg.read_user_config_raw(path), display={"compact": True})),
    "save_config": lambda cfg, path: cfg.save_config(dict(cfg.read_user_config_raw(path), display={"compact": True})),
}


@pytest.mark.parametrize("writer", [*_DISPLAY_WRITERS, "cli"])
def test_4877_ordinary_write_with_admission_off_needs_no_board_storage(tmp_path, monkeypatch, writer):
    """Finding F-C: with admission off and a writable profile, a routine display setting is saved by each supported
    writer (and by the real ``config set`` in a process of its own, exit 0) while the board storage cannot hold any
    lock: the kanban root's ``kanban`` is a regular file, which refuses a lock directory even to root."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    _admission(home)  # admission off
    (root / "kanban").write_text("not a directory\n", encoding="utf-8")
    path = home / "config.yaml"
    if writer == "cli":
        cli = _settings_cli(root, home, "display.compact", "true")
        try:
            out = cli.communicate(timeout=WAIT)[0]
        finally:
            if cli.poll() is None:
                cli.kill()
                cli.wait(WAIT)
        assert cli.returncode == 0, out
    else:
        _DISPLAY_WRITERS[writer](cfg, path)
    assert _setting_of(home, "display.compact") is True
    assert (root / "kanban").is_file() and _config_lock_path(home).is_file()


class _Running:
    """A thread of this process as :func:`_blocked` reads a process: the pid the kernel's lock table names, whether it
    has ended, and a bounded wait."""

    def __init__(self, thread):
        self.pid, self._thread = os.getpid(), thread

    def poll(self):
        return None if self._thread.is_alive() else 0

    def wait(self, timeout):
        import subprocess

        self._thread.join(timeout)
        if self._thread.is_alive():
            raise subprocess.TimeoutExpired("owner action", timeout)
        return 0


def _project_delivery(exact, monkeypatch) -> dict:
    """A Project committed through the owner kernel (its board created and activated by it), A approved on that board
    and B on zulu (a board ordered after it), both queued; then HERMES_KANBAN_DB and HERMES_KANBAN_BOARD pinned to
    zulu's store, a pin that is not the Project board's canonical store."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import owner_workspace as ow
    from plugins.dashboard_auth.raphael_workspace import model_policy
    from tests.hermes_cli.test_owner_workspace import _commit_task_graph, _task_graph_args, _with_approver
    from tools import approval

    kb, root, repo, gh = exact
    _admission(root, REPO)
    monkeypatch.setattr(model_policy, "configured_assignment_for",
                        lambda profile: model_policy.assignment_for(profile, "anthropic"))
    ctx = ow.OwnerContext(actor="default", profile="default", session="run_owt_4877")
    approver = _with_approver(ctx.session)
    try:
        created = _commit_task_graph(ctx, **_task_graph_args(idempotency_key="graph-4877", project_name="Pause Race"))
    finally:
        approver.join(WAIT)
        approval.unregister_gateway_notify(ctx.session)
    board = created["board"]
    assert created["ok"] is True and kb.board_dispatch_allowed(kb.read_board_metadata(board)) is True
    kb.create_board("zulu")
    dbs = {board: admission.board_store(board), "zulu": admission.board_store("zulu")}
    a = _approved_under(kb, repo, "alpha", "docs/alpha", board)
    b = _approved(kb, repo, "zulu", board="zulu")
    for name, (tid, _) in ((board, a), ("zulu", b)):
        _raw(dbs[name], "UPDATE tasks SET risk_tier = 2 WHERE id = ?", tid)
        _registered(dbs[name], tid, repo)
    eligible, flying = admission._scan(REPO.lower())
    admission._register(REPO.lower(), board, eligible, flying)
    assert _queue(root) == [(board, "queued"), ("zulu", "queued")]
    monkeypatch.setenv("HERMES_KANBAN_DB", str(dbs["zulu"]))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "zulu")
    assert Path(kb.kanban_db_path(board=board)) == Path(dbs["zulu"]) != Path(dbs[board])  # the mismatched pin
    return {"kb": kb, "root": root, "board": board, "dbs": dbs, "flying": flying, "ctx": ctx,
            "project_id": created["project_id"]}


@pytest.mark.parametrize("order", ["pause_wins", "grant_wins"])
@pytest.mark.parametrize("action", ["pause", "archive"])
def test_4877_owner_lifecycle_action_under_a_mismatched_pin_against_the_grant(exact, host, monkeypatch, action, order):
    """Finding F-B, at the supported owner entry point: the real ``set_project_archived`` pauses or archives the
    Project whose board holds A, in a process whose HERMES_KANBAN_DB and HERMES_KANBAN_BOARD pin another board's store,
    so its dispatch lock is not the grant's. The pause wins: the action completes after the grant's run reads and
    before its boundary; the grant refuses with board_paused and the ledger is unchanged. The grant wins: the action
    (approved before the boundary: in one process its approval reads the configuration under the process's
    configuration lock, which the grant holds) attempts the board's ownership guard inside the boundary and waits on
    it; at the grant's commit the board's metadata is still unpaused. After the commit the action finishes ok, the
    board is paused, and an independent read of the ledger shows A active, generation 1."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import owner_workspace as ow
    from tests.hermes_cli.test_owner_workspace import _set_project_archived, _with_approver
    from tools import approval

    facts = _project_delivery(exact, monkeypatch)
    kb, root, board, ctx = facts["kb"], facts["root"], facts["board"], facts["ctx"]
    before = _ledger(root)
    guard_path = root / "kanban" / "locks" / f"board-{board}.lock"
    real_guard, real_first, real_swap = ow._global_board_guard, admission._first, admission._swap
    arrived, go, results, threads, seen = threading.Event(), threading.Event(), [], [], []

    def guard(slug):  # the action's own guard: its arrival signalled; under grant_wins it waits for the boundary
        arrived.set()
        assert go.wait(WAIT)
        return real_guard(slug)
    monkeypatch.setattr(ow, "_global_board_guard", guard)

    def owner():
        approver = _with_approver(ctx.session)
        try:
            results.append(_set_project_archived(ctx, idempotency_key=f"4877-{action}", project_id=facts["project_id"],
                                                 expected_revision=0, action=action))
        finally:
            approver.join(WAIT)

    def first(*args):  # the run reads are done and the guard is held; the boundary is not taken yet
        if not threads:
            threads.append(threading.Thread(target=owner, daemon=True))
            if order == "pause_wins":
                go.set()
            threads[0].start()
            if order == "pause_wins":
                threads[0].join(WAIT)
            else:
                assert arrived.wait(WAIT)
        return real_first(*args)

    def swap(conn, entry, **changes):  # after the grant's pause read, before its ledger COMMIT
        if changes.get("state") == "active" and not seen:
            go.set()
            seen.append((_blocked(_Running(threads[0]), guard_path), threads[0].is_alive(),
                         admission._stopped(board)))
        return real_swap(conn, entry, **changes)
    monkeypatch.setattr(admission, "_first", first)
    monkeypatch.setattr(admission, "_swap", swap)
    try:
        if order == "pause_wins":
            with pytest.raises(admission.Waiting) as waiting:
                admission._grant(REPO.lower(), facts["flying"])
        else:
            granted = admission._grant(REPO.lower(), facts["flying"])
    finally:
        go.set()
        for thread in threads:
            thread.join(WAIT)
        approval.unregister_gateway_notify(ctx.session)
    assert not threads[0].is_alive() and [result["ok"] for result in results] == [True]
    assert admission._stopped(board) == "board_paused"
    entries = _ledger(root)
    if order == "pause_wins":
        a_id = before[0]["delivery_id"]
        assert (waiting.value.code, waiting.value.detail) == (
            "admission_wait", f"delivery {a_id} is paused at its grant: board_paused (board {board})")
        assert entries == before
        return
    [(blocked, running, during)] = seen
    assert blocked is not False and running is True and during is None  # waiting on the guard, nothing written
    assert (granted["board"], granted["state"], granted["generation"]) == (board, "active", 1)
    assert [(e["board"], e["state"], e["reason"], e["generation"]) for e in entries] == [
        (board, "active", "granted", 1), ("zulu", "queued", None, 0)]


def test_4877_governed_writer_takes_its_configuration_file_lock_before_its_route_lock(tmp_path, monkeypatch):
    """Finding F-A, the governed path: a write for a profile under policy takes ``_CONFIG_LOCK``, then its configuration
    file's lock, then the profile's route lock, and makes its route decision under all three; a nested write of the
    same file re-enters the two configuration locks and still decides; all of it is freed after. Run in a daemon thread
    joined within ``WAIT``."""
    from hermes_cli import config as cfg
    from hermes_cli import owner_workspace as ow

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, seen = home / "config.yaml", []
    real_file, real_route = cfg._config_file_lock, ow.profile_route_lock

    def free():  # (configuration lock, configuration file's lock, route lock), each True when taken at once
        return (_config_free(), _lock_free(_config_lock_path(home)), _lock_free(_route_lock_path(root, "ordinary")))

    @contextlib.contextmanager
    def file_lock(config_path, **kwargs):
        seen.append(("file", free()))
        with real_file(config_path, **kwargs):
            yield

    @contextlib.contextmanager
    def route_lock(profile):
        seen.append(("route", profile, free()))
        with real_route(profile):
            yield

    @contextlib.contextmanager
    def decision(config_path, profile, expected_revision):
        seen.append(("decision", profile, free()))
        yield True
    monkeypatch.setattr(cfg, "_profile_under_policy", lambda profile: True)
    monkeypatch.setattr(cfg, "_config_file_lock", file_lock)
    monkeypatch.setattr(ow, "profile_route_lock", route_lock)
    monkeypatch.setattr(cfg, "_route_write_decision", decision)

    def write():
        with cfg.profile_route_write(path) as answer:
            seen.append(("answer", answer))
            with cfg.profile_route_write(path) as nested:
                seen.append(("nested", nested))
    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    writer.join(WAIT)
    assert not writer.is_alive()
    assert seen == [("file", (False, True, True)), ("route", "ordinary", (False, False, True)),
                    ("decision", "ordinary", (False, False, False)), ("answer", True),
                    ("file", (False, False, False)), ("decision", "ordinary", (False, False, False)), ("nested", True)]
    assert free() == (True, True, True) and cfg._CONFIG_FILE_LOCKS_HELD.get() == frozenset()


def test_4877_configuration_file_lock_is_one_lock_of_the_real_file(tmp_path, monkeypatch):
    """Finding F-A, the lock itself: it is ``<real configuration file>.lock``. The profile's ``config.yaml`` and
    another home's link to one file not made yet, under a directory with a non-ASCII name: while a writer holds the
    lock through the profile's link, a zero-wait probe of the target's lock file fails; the lock file and its directory
    were made, the configuration file was not, and no lock was made beside the link; a bounded attempt through the
    other home from another thread, at zero wait and below zero, fails with TimeoutError naming the lock; the writer's
    context re-enters it by the other link and by the target; on release it is free and the context holds no
    configuration file's lock."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    shared, other = tmp_path / "réglages-設定", tmp_path / "home-b"
    other.mkdir()
    for link in (home / "config.yaml", other / "config.yaml"):
        link.unlink(missing_ok=True)
        try:
            link.symlink_to(shared / "réel.yaml")
        except (OSError, NotImplementedError) as error:  # a system that cannot link files
            pytest.skip(f"symbolic links are unavailable: {error}")
    lock, found = Path(os.path.realpath(shared / "réel.yaml") + ".lock"), []
    assert not shared.exists()

    def attempt(wait):
        try:
            with cfg._config_file_lock(other / "config.yaml", wait_seconds=wait):
                found.append("taken")
        except TimeoutError as error:
            found.append(str(error))
    with cfg.profile_route_write(home / "config.yaml") as answer:  # a writer through the link
        assert answer is False and lock.is_file() and not (shared / "réel.yaml").exists()
        assert not (home / "config.yaml.lock").exists() and not _lock_free(lock)
        for wait in (0, -1):
            thread = threading.Thread(target=attempt, args=(wait,), daemon=True)
            thread.start()
            thread.join(WAIT)
            assert not thread.is_alive()
        with cfg._config_file_lock(other / "config.yaml", wait_seconds=0):  # the same file: re-entered
            with cfg._config_file_lock(shared / "réel.yaml", wait_seconds=0):
                found.append("re-entered")
        assert not _lock_free(lock)
    assert found == [f"the configuration lock {lock} is busy"] * 2 + ["re-entered"]
    assert _lock_free(lock) and cfg._CONFIG_FILE_LOCKS_HELD.get() == frozenset()


def test_4877_batch_takes_every_configuration_file_lock_before_its_route_locks(tmp_path, monkeypatch):
    """Finding F-A, the multi-role batch: under ``_CONFIG_LOCK`` it takes each file's configuration lock, sorted, before
    any route lock, and holds all of them while each role is written; the write of a role's file inside the batch
    re-enters them instead of blocking; all of it is freed after. Run in a daemon thread joined within ``WAIT``."""
    from hermes_cli import config as cfg
    from hermes_cli import owner_workspace as ow
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root, _ = _ordinary_home(tmp_path, monkeypatch)
    homes = {profile: get_profile_dir(profile) for profile in ("first", "second")}
    for home in homes.values():
        home.mkdir(parents=True)
    events, seen, result = [], {}, []
    real_file, real_route = cfg._config_file_lock, ow.profile_route_lock

    @contextlib.contextmanager
    def file_lock(config_path, **kwargs):
        events.append(("file", Path(config_path).parent.name))
        with real_file(config_path, **kwargs):
            yield

    @contextlib.contextmanager
    def route_lock(profile):
        events.append(("route", profile))
        with real_route(profile):
            yield
    monkeypatch.setattr(cfg, "_config_file_lock", file_lock)
    monkeypatch.setattr(ow, "profile_route_lock", route_lock)

    def free():
        return {**{f"file {name}": _lock_free(_config_lock_path(home)) for name, home in homes.items()},
                **{f"route {name}": _lock_free(_route_lock_path(root, name)) for name in homes},
                "config": _config_free()}

    def apply_one(profile, payload):
        seen[profile] = free()
        token = set_hermes_home_override(str(homes[profile]))
        try:
            cfg.save_config(dict(payload))
        finally:
            reset_hermes_home_override(token)
        return f"{profile} written"
    changes = [("second", {"display": {"compact": True}}), ("first", {"display": {"compact": True}})]
    batch = threading.Thread(target=lambda: result.append(cfg.apply_profile_route_batch(changes, apply_one=apply_one)),
                             daemon=True)
    batch.start()
    batch.join(WAIT)
    assert not batch.is_alive()
    assert result == [{"first": "first written", "second": "second written"}]
    assert events == [("file", "first"), ("file", "second"), ("route", "first"), ("route", "second"),
                      ("file", "first"), ("file", "second")]  # the last two: each role's own write, re-entered
    held = dict.fromkeys(free(), False)
    assert seen == {"first": held, "second": held}
    assert all(free().values()) and cfg._CONFIG_FILE_LOCKS_HELD.get() == frozenset()
    assert [_setting_of(homes[name], "display.compact") for name in ("first", "second")] == [True, True]


# --- card 4877 (rework 4): the configuration lock follows the configuration's authorized writers (finding ad01fdbc) --
# Whichever process writes first creates ``<config>.lock``, yet every later writer must open it for writing: so the
# process that creates it gives it, through its open descriptor and as far as it may, the owner, group and read and
# write bits of the real configuration file (of its directory while there is no file yet).


@contextlib.contextmanager
def _service_profile(roots: str = "shared"):
    """An existing installation an unprivileged account owns, ``nobody`` (65534 where it has no entry), under a fresh
    0755 directory (pytest's base temp is root's and 0700: the owner could not pass it): its root, its named profile
    ``service`` (config.yaml 0600, admission off) and its kanban home, the root's (shared) or one of its own
    (separate). Existing: what the owner's earlier runs left is there, the profile's directories and the route
    journal's lock, and no configuration lock yet. Yields ``(root, home, kanban home, (uid, gid))``. Nothing depends
    on the account's own home; the tree is removed after."""
    import pwd
    import shutil
    import tempfile

    from hermes_cli import config as cfg
    from hermes_cli.config_home import initialize_home

    try:
        entry = pwd.getpwnam("nobody")
        owner = (entry.pw_uid, entry.pw_gid)
    except KeyError:
        owner = (65534, 65534)
    base = Path(tempfile.mkdtemp())
    try:
        root, kanban_home = base / ".hermes", base / ("kanban-separate" if roots == "separate" else ".hermes")
        home = root / "profiles" / "service"
        home.mkdir(parents=True)
        kanban_home.mkdir(exist_ok=True)
        initialize_home(home, cfg._HERMES_HOME_SUBDIRS, set())  # as the owner's earlier runs made it
        (root / f"{cfg._ROUTE_BATCH_JOURNAL_NAME}.lock").write_bytes(b"")  # left by those runs too
        _admission(home)  # admission off
        os.chmod(home / "config.yaml", 0o600)
        os.chmod(base, 0o755)
        for top in {root, kanban_home}:
            for directory, _, names in os.walk(top):
                for path in (directory, *(os.path.join(directory, name) for name in names)):
                    os.chown(path, *owner)
        yield root, home, kanban_home, owner
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _saved(root: Path, home: Path, value: str, kanban_home: Path, account: tuple = ()) -> tuple:
    """The real ``config set display.compact <value>`` run to its end in a process of its own, as ``account`` (uid,
    gid) when given: ``(exit code, output)``. Bounded by ``WAIT``."""
    cli = _settings_cli(root, home, "display.compact", value, kanban_home, *account)
    try:
        out = cli.communicate(timeout=WAIT)[0]
    finally:
        if cli.poll() is None:
            cli.kill()
            cli.wait(WAIT)
    return cli.returncode, out


def _identity(path: Path) -> tuple:
    """``path``'s inode, owner, group and permission bits."""
    found = path.stat()
    return found.st_ino, found.st_uid, found.st_gid, stat.S_IMODE(found.st_mode)


def _other_group():
    """A group other than its own that this process may give a file it owns (any group for root); None when it has
    none."""
    if os.geteuid() == 0:  # windows-footgun: ok — used only by linux_only tests, never run on Windows
        return 65534 if os.getegid() != 65534 else 0  # windows-footgun: ok — used only by linux_only tests, never run on Windows
    return next((gid for gid in os.getgroups() if gid != os.getegid()), None)  # windows-footgun: ok — used only by linux_only tests, never run on Windows


@pytest.mark.linux_only
@pytest.mark.parametrize("roots", ["shared", "separate"])
def test_4877_an_elevated_save_then_the_profile_owners_save(roots):
    """Finding ad01fdbc, the reviewer's case: in a named profile an unprivileged account owns, admission off, the real
    ``config set`` run first as root and then as the profile's owner, each in a process of its own, with the root's
    kanban home or one of its own. Both exit 0 and the owner's value persists: the root save leaves the lock as the
    configuration file is (the owner's, 0600), not as root and its umask would make it; the configuration file keeps
    its owner and mode; and the lock keeps one inode through both saves."""
    if os.geteuid() != 0:  # windows-footgun: ok — linux_only test, never run on Windows
        pytest.skip("an elevated save needs root, and this run is unprivileged")
    with _service_profile(roots) as (root, home, kanban_home, owner):
        lock = _config_lock_path(home)
        code, out = _saved(root, home, "true", kanban_home)
        assert code == 0, out
        inode = _identity(lock)[0]
        assert _setting_of(home, "display.compact") is True and _identity(lock) == (inode, *owner, 0o600)
        code, out = _saved(root, home, "false", kanban_home, owner)
        assert code == 0, out
        assert _setting_of(home, "display.compact") is False and _identity(lock) == (inode, *owner, 0o600)
        assert _identity(home / "config.yaml")[1:] == (*owner, 0o600)


@pytest.mark.linux_only
def test_4877_a_lock_left_by_the_previous_version_is_never_changed_until_it_is_removed():
    """Findings ad01fdbc and e516b8d6, a lock as the previous version's elevated save left it (root's, 0644): an
    existing lock is never changed. The owner's save fails closed (exit 1 naming the lock, nothing written, the lock as
    it was: it is not skipped); the next elevated save succeeds and leaves the lock exactly as it was (one inode,
    root's, 0644), so the owner's save still fails closed. Once the lock file is removed, the owner's save succeeds and
    creates a fresh lock, the owner's, 0600."""
    if os.geteuid() != 0:  # windows-footgun: ok — linux_only test, never run on Windows
        pytest.skip("a lock left by an elevated save needs root, and this run is unprivileged")
    with _service_profile() as (root, home, kanban_home, owner):
        lock = _config_lock_path(home)
        lock.write_bytes(b"")
        os.chown(lock, 0, 0)
        os.chmod(lock, 0o644)
        left = _identity(lock)
        code, out = _saved(root, home, "true", kanban_home, owner)
        assert code == 1 and str(lock) in out, out
        assert _setting_of(home, "display.compact") is None and _identity(lock) == left
        code, out = _saved(root, home, "true", kanban_home)
        assert code == 0, out
        assert _setting_of(home, "display.compact") is True and _identity(lock) == left == (left[0], 0, 0, 0o644)
        code, out = _saved(root, home, "false", kanban_home, owner)
        assert code == 1 and str(lock) in out, out
        assert _setting_of(home, "display.compact") is True and _identity(lock) == left
        lock.unlink()  # as an administrator removes it
        code, out = _saved(root, home, "false", kanban_home, owner)
        assert code == 0, out
        assert _setting_of(home, "display.compact") is False and _identity(lock)[1:] == (*owner, 0o600)


@pytest.mark.linux_only
@pytest.mark.parametrize("umask", [0o022, 0o077, 0o000], ids=["umask_022", "umask_077", "umask_000"])
@pytest.mark.parametrize("case, bits", [("config_0600", 0o600), ("config_0660", 0o660), ("no_config_dir_0700", 0o600),
                                        ("left_0666_with_bytes", 0o666), ("multibyte_symlink_0640", 0o640)])
def test_4877_the_configuration_lock_follows_its_reference(tmp_path, monkeypatch, umask, case, bits):
    """Findings ad01fdbc and e516b8d6, real files (unprivileged too): the lock this process creates takes the read and
    write bits and the group of the real configuration file, of its directory while there is no file yet, whatever the
    umask, plus the owner's read and write; never more than that. A lock left 0666 with bytes by the previous version
    is never changed: it keeps its owner, group, mode, bytes and inode. Behind a symlink the real file, with a
    multibyte name, is the reference. It is taken each time and stays one inode."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path = reference = home / "config.yaml"
    if case == "no_config_dir_0700":
        path.unlink()
        reference = home
    elif case == "multibyte_symlink_0640":
        reference = home / "réglages-設定" / "réel.yaml"
        reference.parent.mkdir()
        path.rename(reference)
        path.symlink_to(reference)
    os.chmod(reference, {"config_0660": 0o660, "no_config_dir_0700": 0o700, "multibyte_symlink_0640": 0o640}.get(
        case, 0o600))
    if _other_group() is not None:
        os.chown(reference, -1, _other_group())
    lock = _config_lock_path(home)
    if case == "left_0666_with_bytes":
        lock.write_bytes(b"previous version\n")
        os.chmod(lock, 0o666)
    left = _identity(lock) if lock.exists() else None
    previous = os.umask(umask)
    try:
        with cfg._config_file_lock(path):
            first = (_identity(lock), _lock_free(lock))
        with cfg._config_file_lock(path):
            second = (_identity(lock), _lock_free(lock))
    finally:
        os.umask(previous)
    assert first == second == (left or (first[0][0], os.geteuid(), os.stat(reference).st_gid, bits), False)  # windows-footgun: ok — linux_only test, never run on Windows
    assert first[0][3] == bits
    assert lock.read_bytes() == (b"previous version\n" if case == "left_0666_with_bytes" else b"")


@pytest.mark.linux_only
def test_4877_a_failed_lock_alignment_still_takes_the_lock(tmp_path, monkeypatch, caplog):
    """Findings ad01fdbc and e516b8d6, a write that fails after a successful open: the kernel refuses each change of
    the owner and mode of the lock this save creates, on its descriptor (EPERM). Nothing is raised; the change of mode
    is still tried after a refused change of group; each refusal is logged at debug level; the setting is written while
    the lock is held; the lock keeps the inode and bits it was created with (0600)."""
    import errno
    import logging

    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, group = home / "config.yaml", _config_lock_path(home), _other_group()
    os.chmod(path, 0o644)  # the lock is created 0600: a change of mode is due, whatever its group
    if group is not None:
        os.chown(path, -1, group)  # the lock's group differs: a change of group is due
    assert not lock.exists()  # only a lock this save creates is aligned
    created, refused, written = [], [], []

    def refusing(name, real):
        def call(fd, *args):
            if os.readlink(f"/proc/self/fd/{fd}") == str(lock):
                created.append(_identity(lock))
                refused.append(name)
                raise OSError(errno.EPERM, "refused by the test", str(lock))
            return real(fd, *args)
        return call
    monkeypatch.setattr(os, "fchown", refusing("fchown", os.fchown))
    monkeypatch.setattr(os, "fchmod", refusing("fchmod", os.fchmod))
    update = cfg.atomic_config_write

    def writing(*args, **kwargs):
        written.append(_lock_free(lock))
        return update(*args, **kwargs)
    monkeypatch.setattr(cfg, "atomic_config_write", writing)
    caplog.set_level(logging.DEBUG, logger="hermes_cli.config")
    cfg.save_shared_config_key(path, "display.compact", True)
    assert refused == (["fchown", "fchmod"] if group is not None else ["fchmod"])
    assert written == [False] and _setting_of(home, "display.compact") is True  # written under the lock
    assert _identity(lock) == created[0] == created[-1] and created[0][3] == 0o600 and _lock_free(lock)
    assert len([record for record in caplog.records if record.levelno == logging.DEBUG
                and "configuration lock" in record.getMessage()]) == len(refused)


@pytest.mark.linux_only
@pytest.mark.parametrize("unread", [False, True], ids=["read_again", "read_again_raises"])
def test_4877_a_refused_lock_alignment_of_the_group_gives_its_group_no_access(tmp_path, monkeypatch, unread):
    """Findings ad01fdbc and e516b8d6, the change of the group of the lock this save creates (0600) refused
    (PermissionError) under a 0660 configuration of another group, where the change of group and then of mode were
    due: the lock's own group is not the reference's, so it gets none of the reference's group bits and the lock
    ends 0600, its group and inode as created; a lock that cannot be read again after the refusal counts as not
    aligned. The setting is still written under the lock."""
    import errno

    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, group = home / "config.yaml", _config_lock_path(home), _other_group()
    if group is None:
        pytest.skip("this account is in no group but its own: the configuration cannot have another group")
    os.chmod(path, 0o660)
    os.chown(path, -1, group)
    assert not lock.exists()  # only a lock this save creates is aligned
    created, refused, raised, written = [], [], [], []
    fchown, fstat, update = os.fchown, os.fstat, cfg.atomic_config_write

    def refusing(fd, *args):
        if os.readlink(f"/proc/self/fd/{fd}") == str(lock):
            created.append(_identity(lock))
            refused.append(fd)
            raise PermissionError(errno.EPERM, "refused by the test", str(lock))
        return fchown(fd, *args)

    def reading(fd):
        if unread and refused and not raised and os.readlink(f"/proc/self/fd/{fd}") == str(lock):
            raised.append(fd)
            raise OSError(errno.EIO, "not read again by the test", str(lock))
        return fstat(fd)

    def writing(*args, **kwargs):
        written.append(_lock_free(lock))
        return update(*args, **kwargs)
    monkeypatch.setattr(os, "fchown", refusing)
    monkeypatch.setattr(os, "fstat", reading)
    monkeypatch.setattr(cfg, "atomic_config_write", writing)
    cfg.save_shared_config_key(path, "display.compact", True)
    assert len(refused) == 1 and len(raised) == int(unread)
    assert written == [False] and _setting_of(home, "display.compact") is True  # written under the lock
    assert _identity(lock) == created[0] and created[0][3] == 0o600 and lock.stat().st_gid != group and _lock_free(lock)


@pytest.mark.linux_only
def test_4877_lock_alignment_reads_that_raise_change_nothing(tmp_path, caplog):
    """Findings ad01fdbc and e516b8d6, the alignment's reads: a descriptor that cannot be read and a directory handle
    that cannot be read (each negative). Nothing is raised or changed, and each is logged at debug level."""
    import logging

    from hermes_cli import config as cfg

    lock = tmp_path / "config.yaml.lock"
    lock.write_bytes(b"")
    os.chmod(lock, 0o666)
    caplog.set_level(logging.DEBUG, logger="hermes_cli.config")
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        cfg._align_config_lock(-1, directory, "config.yaml")
    finally:
        os.close(directory)
    with open(lock, "a+b") as handle:
        cfg._align_config_lock(handle.fileno(), -1, "config.yaml")
    assert stat.S_IMODE(lock.stat().st_mode) == 0o666 and lock.read_bytes() == b""
    assert len([record for record in caplog.records if record.levelno == logging.DEBUG
                and "configuration lock" in record.getMessage()]) == 2


_REG, _DIR = stat.S_IFREG, stat.S_IFDIR


@pytest.mark.parametrize("lock, reference, euid, expected", [
    # (uid, gid, st_mode) of the lock and of its reference, the effective uid: (fchown arguments, fchmod mode)
    ((0, 0, _REG | 0o644), (1000, 1000, _REG | 0o600), 0, ((1000, 1000), 0o600)),  # root: all differ
    ((1000, 0, _REG | 0o600), (1000, 1000, _REG | 0o600), 0, ((1000, 1000), None)),  # root: the group differs
    ((1000, 1000, _REG | 0o666), (1000, 1000, _REG | 0o600), 0, (None, 0o600)),  # root: the mode differs
    ((1000, 1000, _REG | 0o600), (1000, 1000, _REG | 0o600), 0, (None, None)),  # root: all equal
    # its owner: the group, and while the lock's group is not the reference's (the change refused) its group and others
    # get only what the reference gives both its group and its others
    ((1000, 1000, _REG | 0o644), (1000, 2000, _REG | 0o660), 1000, ((-1, 2000), 0o600)),
    ((1000, 1000, _REG | 0o600), (1000, 2000, _REG | 0o666), 1000, ((-1, 2000), 0o666)),
    ((1000, 1000, _REG | 0o644), (1000, 2000, _REG | 0o606), 1000, ((-1, 2000), 0o600)),
    ((1000, 1000, _REG | 0o600), (1000, 2000, _REG | 0o644), 1000, ((-1, 2000), 0o644)),
    ((1000, 2000, _REG | 0o644), (1000, 2000, _REG | 0o660), 1000, (None, 0o660)),  # after the change: all its bits
    ((1000, 1000, _REG | 0o600), (2000, 1000, _REG | 0o600), 1000, (None, None)),  # its owner gives no file away
    ((1000, 1000, _REG | 0o666), (1000, 1000, _REG | 0o600), 1000, (None, 0o600)),  # its owner: the mode
    ((1000, 1000, _REG | 0o600), (1000, 1000, _REG | 0o600), 1000, (None, None)),  # its owner: all equal
    ((0, 0, _REG | 0o644), (1000, 1000, _REG | 0o600), 1000, (None, None)),  # another user changes nothing
    ((2000, 2000, _REG | 0o666), (1000, 2000, _REG | 0o600), 1000, (None, None)),  # … not even the mode
    ((0, 0, _REG | 0o644), (0, 0, _REG | 0o644), 1000, (None, None)),  # another user: all equal
    ((1000, 1000, _REG | 0o644), (1000, 1000, _REG | 0o000), 1000, (None, 0o600)),  # zero bits: the owner's own
    ((1000, 1000, _REG | 0o644), (1000, 1000, _DIR | 0o2775), 1000, (None, 0o664)),  # a directory: no x, no setgid
    ((1000, 1000, _REG | 0o600), (1000, 1000, _DIR | 0o1777), 1000, (None, 0o666)),  # sticky, open to all: as it is
    ((1000, 1000, _REG | 0o4644), (1000, 1000, _REG | 0o644), 1000, (None, 0o644)),  # a stray setuid bit goes
])
def test_4877_lock_alignment_decision(lock, reference, euid, expected):
    """Finding ad01fdbc, the decision alone: root gives the lock its reference's owner and group, the lock's owner only
    the group, anyone else nothing; root or the owner sets the reference's read and write bits plus the owner's, and
    never more than those. While the lock's group is not the reference's, its group and its others may each hold
    users of either class of the reference: both get only the bits the reference gives both."""
    from hermes_cli import config as cfg

    chown, mode = cfg._config_lock_alignment(*lock, *reference, euid)
    assert (chown, mode) == expected
    assert mode is None or mode & ~(stat.S_IMODE(reference[2]) & 0o666 | 0o600) == 0
    if mode is not None and lock[1] != reference[1]:
        common = (reference[2] >> 3) & reference[2] & 0o7
        assert (mode >> 3) & 0o7 & ~common == 0 and mode & 0o7 & ~common == 0


# --- card 4877 (rework 5): only the process that creates the configuration lock aligns it (finding e516b8d6) ---------
# The lock is opened, and the reference it follows is read, through one handle of the real configuration file's
# directory. A link at the lock's name, or a lock that is not a regular file with exactly one link, is refused and the
# write fails closed naming the lock; an existing lock is never changed, whoever owns it.


@pytest.mark.linux_only
@pytest.mark.parametrize("link", ["symlink", "dangling_symlink", "hardlink"])
def test_4877_an_elevated_save_refuses_a_link_at_the_configuration_lock(tmp_path, link):
    """Finding e516b8d6, the reviewer's cases through the real CLI: in a named profile an unprivileged account owns,
    ``<config>.lock`` is a symbolic link the owner made, to a root:root 0640 placeholder with content in a root-only
    0700 directory outside the profile, or into that directory at a name that does not exist; or a hard link to the
    placeholder (root makes it, a stand-in: this machine protects hard links). Root's ``config set display.compact
    true`` exits 1 naming the lock and writes nothing; the placeholder keeps its inode, owner, group, mode, links and
    bytes, the link stays as it was, and nothing is created in that directory."""
    if os.geteuid() != 0:  # windows-footgun: ok — linux_only test, never run on Windows
        pytest.skip("an elevated save needs root, and this run is unprivileged")
    secret = tmp_path / "root-only"
    secret.mkdir(mode=0o700)
    placeholder = secret / "placeholder"
    placeholder.write_bytes(b"root's placeholder\n")
    os.chown(placeholder, 0, 0)
    os.chmod(placeholder, 0o640)
    with _service_profile() as (root, home, kanban_home, owner):
        lock = _config_lock_path(home)
        if link == "hardlink":
            os.link(placeholder, lock)
        else:
            lock.symlink_to(secret / "made-by-root" if link == "dangling_symlink" else placeholder)
            os.lchown(lock, *owner)  # the profile's owner made it
        left = (_identity(placeholder), placeholder.stat().st_nlink, os.lstat(lock).st_ino)
        assert left[1] == (2 if link == "hardlink" else 1)
        code, out = _saved(root, home, "true", kanban_home)
        assert code == 1 and str(lock) in out, out
        assert _setting_of(home, "display.compact") is None
        assert (_identity(placeholder), placeholder.stat().st_nlink, os.lstat(lock).st_ino) == left
        assert placeholder.read_bytes() == b"root's placeholder\n" and os.listdir(secret) == ["placeholder"]


@pytest.mark.linux_only
@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_4877_a_group_writers_save_refuses_a_link_at_the_lock_to_its_own_private_file(tmp_path, monkeypatch, link):
    """Finding e516b8d6, between authorized group writers (unprivileged too): under a 0660 configuration of another
    group, the account's own private 0600 file with content is reached at the lock's name by a symbolic link or by a
    hard link. The account's save is refused naming the lock and writes nothing; the private file keeps its inode,
    owner, group, mode and bytes."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, group = home / "config.yaml", _config_lock_path(home), _other_group()
    if group is None:
        pytest.skip("this account is in no group but its own: the configuration cannot have another group")
    os.chmod(path, 0o660)
    os.chown(path, -1, group)
    private = tmp_path / "private.env"  # the account's own, as a profile's .env
    private.write_bytes(b"SECRET=one\n")
    os.chmod(private, 0o600)
    (os.link if link == "hardlink" else os.symlink)(private, lock)
    left, before = _identity(private), path.read_bytes()
    with pytest.raises(RuntimeError) as refused:
        cfg.save_shared_config_key(path, "display.compact", True)
    assert str(refused.value).startswith(f"the configuration lock {lock} cannot be taken: ")
    assert path.read_bytes() == before and _setting_of(home, "display.compact") is None
    assert _identity(private) == left and left[3] == 0o600 and private.read_bytes() == b"SECRET=one\n"


@pytest.mark.linux_only
def test_4877_a_private_file_renamed_to_the_lock_is_taken_and_never_changed(tmp_path, monkeypatch):
    """Finding e516b8d6, a rename into place (unprivileged too): another writer of the directory renames the account's
    own private 0600 file with content to the lock's name, under a 0660 configuration of another group. It is a
    regular file with one link, so the save takes it as the lock and is written while it is held; an existing lock is
    never changed, so the file keeps its inode, owner, group, mode 0600 and bytes."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, group = home / "config.yaml", _config_lock_path(home), _other_group()
    if group is None:
        pytest.skip("this account is in no group but its own: the configuration cannot have another group")
    os.chmod(path, 0o660)
    os.chown(path, -1, group)
    private = home / ".env"
    private.write_bytes(b"SECRET=one\n")
    os.chmod(private, 0o600)
    private.rename(lock)
    left, written, update = _identity(lock), [], cfg.atomic_config_write

    def writing(*args, **kwargs):
        written.append(_lock_free(lock))
        return update(*args, **kwargs)
    monkeypatch.setattr(cfg, "atomic_config_write", writing)
    cfg.save_shared_config_key(path, "display.compact", True)
    assert written == [False] and _setting_of(home, "display.compact") is True  # written under the lock
    assert _identity(lock) == left and left[3] == 0o600 and lock.read_bytes() == b"SECRET=one\n" and _lock_free(lock)


@pytest.mark.linux_only
def test_4877_a_fifo_at_the_configuration_lock_is_refused_without_blocking(tmp_path, monkeypatch):
    """Finding e516b8d6, not a regular file (unprivileged too): a FIFO at the lock's name. The save, run in a thread
    joined within ``WAIT``, is refused naming the lock without waiting for a peer of the FIFO and writes nothing; the
    FIFO stays a FIFO with its inode, owner, group and mode."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, raised = home / "config.yaml", _config_lock_path(home), []
    os.mkfifo(lock, 0o600)
    left, before = _identity(lock), path.read_bytes()

    def save():
        try:
            cfg.save_shared_config_key(path, "display.compact", True)
        except RuntimeError as error:
            raised.append(str(error))
    saver = threading.Thread(target=save, daemon=True)
    saver.start()
    saver.join(WAIT)
    if saver.is_alive():  # an open waiting for a peer: be that peer, so it ends, and fail
        os.close(os.open(lock, os.O_RDWR | os.O_NONBLOCK))
        saver.join(WAIT)
        pytest.fail("the save waited on the FIFO at the configuration lock")
    assert len(raised) == 1 and raised[0].startswith(f"the configuration lock {lock} cannot be taken: ")
    assert path.read_bytes() == before and stat.S_ISFIFO(os.lstat(lock).st_mode) and _identity(lock) == left


@pytest.mark.linux_only
def test_4877_the_lock_and_its_reference_are_read_in_one_directory(tmp_path, monkeypatch):
    """Finding e516b8d6, one directory (unprivileged too): right after the real open of the configuration's directory,
    that directory is renamed away and a symbolic link to another directory takes its name; the other directory holds
    a config.yaml of its own with another mode (and, as root, another owner). Taking the lock creates it in the
    renamed directory, with the mode and owner of the configuration file it was opened beside, and holds it; nothing
    is created or changed in the other directory."""
    from hermes_cli import config as cfg

    directory, moved, other = tmp_path / "profile", tmp_path / "profile-moved", tmp_path / "other"
    for each in (directory, other):
        each.mkdir()
        (each / "config.yaml").write_text("display:\n  compact: false\n", encoding="utf-8")
    os.chmod(directory / "config.yaml", 0o640)
    os.chmod(other / "config.yaml", 0o666)
    if os.geteuid() == 0:  # windows-footgun: ok — linux_only test, never run on Windows
        os.chown(other / "config.yaml", 65534, 65534)
    path, head, real_open, swapped = directory / "config.yaml", os.path.realpath(directory), os.open, []

    def opening(target, flags, *args, **kwargs):
        fd = real_open(target, flags, *args, **kwargs)
        if flags & os.O_DIRECTORY and not swapped and os.fspath(target) == head:
            directory.rename(moved)
            directory.symlink_to(other, target_is_directory=True)
            swapped.append(fd)
        return fd
    monkeypatch.setattr(os, "open", opening)
    left = _identity(other / "config.yaml")
    with cfg._config_file_lock(path):
        held = _lock_free(moved / "config.yaml.lock")
    assert swapped and held is False and _lock_free(moved / "config.yaml.lock")
    assert _identity(moved / "config.yaml.lock")[1:] == (*_identity(moved / "config.yaml")[1:3], 0o640)
    assert os.listdir(other) == ["config.yaml"] and _identity(other / "config.yaml") == left


@pytest.mark.linux_only
@pytest.mark.parametrize("fails", ["fstat", "fdopen"])
def test_4877_a_lock_read_that_fails_after_its_open_refuses_and_leaks_nothing(tmp_path, monkeypatch, fails):
    """Finding e516b8d6, a read that raises after a successful open of the lock (unprivileged too): its read at the
    regular-file check (fstat), or the wrapping of its descriptor (fdopen). The save is refused naming the lock,
    writes nothing, and leaves no descriptor open."""
    import errno

    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, raised, real = home / "config.yaml", _config_lock_path(home), [], getattr(os, fails)

    def failing(fd, *args, **kwargs):
        if not raised and os.readlink(f"/proc/self/fd/{fd}") == str(lock):
            raised.append(fd)
            raise OSError(errno.EIO, "failed by the test", str(lock))
        return real(fd, *args, **kwargs)
    monkeypatch.setattr(os, fails, failing)
    before, opened = path.read_bytes(), len(os.listdir("/proc/self/fd"))
    with pytest.raises(RuntimeError) as refused:
        cfg.save_shared_config_key(path, "display.compact", True)
    assert str(refused.value).startswith(f"the configuration lock {lock} cannot be taken: ") and len(raised) == 1
    assert len(os.listdir("/proc/self/fd")) == opened and path.read_bytes() == before


@pytest.mark.linux_only
@pytest.mark.parametrize("vanishes", ["once", "at_every_attempt", "after_its_open"])
def test_4877_a_configuration_lock_that_vanishes_at_its_open(tmp_path, monkeypatch, vanishes):
    """Finding e516b8d6, an existing lock removed by another process (unprivileged too). Between the refused creation
    (it exists) and the open of the existing lock, once: the next attempt creates a fresh lock (another inode, the old
    one kept elsewhere unchanged), aligns it with the 0640 configuration, and the save is written under it. At every
    attempt: after three the save is refused naming the lock and writes nothing. Right after its open, so that its
    inode has no link left (zero links): refused the same way. No descriptor is left open."""
    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, group = home / "config.yaml", _config_lock_path(home), _other_group()
    os.chmod(path, 0o640)
    if group is not None:
        os.chown(path, -1, group)
    lock.write_bytes(b"")  # left by an earlier save
    real_open, removed, written, update = os.open, [], [], cfg.atomic_config_write

    def opening(target, flags, *args, **kwargs):
        if os.fspath(target) != lock.name:
            return real_open(target, flags, *args, **kwargs)
        if vanishes == "after_its_open":
            fd = real_open(target, flags, *args, **kwargs)
            lock.unlink()
            removed.append(fd)
            return fd
        if not flags & os.O_EXCL or (removed and vanishes == "once"):
            return real_open(target, flags, *args, **kwargs)
        if removed:  # at every attempt: another process makes it again ...
            os.close(real_open(lock, os.O_WRONLY | os.O_CREAT, 0o644))
        try:
            return real_open(target, flags, *args, **kwargs)
        except FileExistsError:
            lock.rename(tmp_path / f"removed-{len(removed)}")  # ... and removes it before the open of the existing one
            removed.append(flags)
            raise

    def writing(*args, **kwargs):
        written.append(_lock_free(lock))
        return update(*args, **kwargs)
    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(cfg, "atomic_config_write", writing)
    left, before, gid, opened = _identity(lock), path.read_bytes(), path.stat().st_gid, len(os.listdir("/proc/self/fd"))
    if vanishes == "once":
        cfg.save_shared_config_key(path, "display.compact", True)
        fresh = _identity(lock)
        assert len(removed) == 1 and written == [False] and _setting_of(home, "display.compact") is True
        assert fresh[0] != left[0] and fresh[1:] == (os.geteuid(), gid, 0o640)  # windows-footgun: ok — linux_only test, never run on Windows
        assert _identity(tmp_path / "removed-0") == left
    else:
        with pytest.raises(RuntimeError) as refused:
            cfg.save_shared_config_key(path, "display.compact", True)
        assert str(refused.value).startswith(f"the configuration lock {lock} cannot be taken: ")
        assert len(removed) == {"at_every_attempt": 3, "after_its_open": 1}[vanishes]
        assert written == [] and path.read_bytes() == before and not lock.exists()
    assert len(os.listdir("/proc/self/fd")) == opened


@pytest.mark.linux_only
@pytest.mark.parametrize("error", ["missing", "refused"])
def test_4877_a_configuration_directory_that_cannot_be_opened_refuses_the_save(tmp_path, monkeypatch, error):
    """Finding e516b8d6, the read of the directory handle (unprivileged too): the open of the configuration's directory
    raises, as when that directory is gone right after it was made (missing) or cannot be reached (refused). The save
    is refused naming the lock, writes nothing, creates no lock and leaves no descriptor open."""
    import errno

    from hermes_cli import config as cfg

    root, home = _ordinary_home(tmp_path, monkeypatch)
    path, lock, real_open, raised = home / "config.yaml", _config_lock_path(home), os.open, []
    code = {"missing": errno.ENOENT, "refused": errno.EACCES}[error]

    def opening(target, flags, *args, **kwargs):
        if flags & os.O_DIRECTORY and os.fspath(target) == str(lock.parent):
            raised.append(flags)
            raise OSError(code, os.strerror(code), os.fspath(target))
        return real_open(target, flags, *args, **kwargs)
    monkeypatch.setattr(os, "open", opening)
    before, opened = path.read_bytes(), len(os.listdir("/proc/self/fd"))
    with pytest.raises(RuntimeError) as refused:
        cfg.save_shared_config_key(path, "display.compact", True)
    assert str(refused.value).startswith(f"the configuration lock {lock} cannot be taken: [Errno {code}] ")
    assert len(raised) == 1 and len(os.listdir("/proc/self/fd")) == opened
    assert path.read_bytes() == before and not lock.exists()


@pytest.mark.linux_only
def test_4877_the_configuration_lock_never_follows_a_link_at_the_configurations_name(tmp_path, monkeypatch):
    """Finding e516b8d6, the reference read (unprivileged too): right after the real open of the configuration's
    directory, the configuration file is replaced by a symbolic link to a 0666 file elsewhere (of another group when
    this account may give one). The reference is never read through the link: not a regular file, so the lock this
    process creates follows the directory (0700: the lock is 0600, of the directory's owner and group) and is held;
    the link's target keeps its inode, owner, group, mode and bytes."""
    from hermes_cli import config as cfg

    directory, target = tmp_path / "profile", tmp_path / "elsewhere.yaml"
    directory.mkdir()
    os.chmod(directory, 0o700)
    for each in (directory / "config.yaml", target):
        each.write_text("display:\n  compact: false\n", encoding="utf-8")
    os.chmod(target, 0o666)
    if _other_group() is not None:
        os.chown(target, -1, _other_group())
    path, head, real_open, swapped = directory / "config.yaml", os.path.realpath(directory), os.open, []

    def opening(where, flags, *args, **kwargs):
        fd = real_open(where, flags, *args, **kwargs)
        if flags & os.O_DIRECTORY and not swapped and os.fspath(where) == head:
            path.unlink()
            path.symlink_to(target)
            swapped.append(fd)
        return fd
    monkeypatch.setattr(os, "open", opening)
    left = _identity(target), target.read_bytes()
    with cfg._config_file_lock(path):
        held = _lock_free(directory / "config.yaml.lock")
    assert swapped and held is False and _lock_free(directory / "config.yaml.lock")
    assert _identity(directory / "config.yaml.lock")[1:] == (*_identity(directory)[1:3], 0o600)
    assert (_identity(target), target.read_bytes()) == left


# --- a Project deleted in the app: the queue goes on for every other Project ------------------------------------------
# A deletion that can be undone moves the board's store away and keeps the board registered as archived. Every deletion
# and restore below is the kernel's own, by the calls the app makes; only damage is written past the kernel.

import itertools  # noqa: E402


def _delete_project(kb, slug: str):
    """The owner deletes a Project in the app, so that it can be undone: the app's own two calls, the intent and the
    drive to its end. Returns the finished removal record."""
    intent = kb.record_removal_intent(slug, mode=kb.RemovalMode.REVERSIBLE)
    assert intent.success, intent.message
    driven = kb.drive_removal(slug)
    assert driven.success, driven.message
    assert kb.get_register_entry(slug).lifecycle is kb.BoardLifecycle.ARCHIVED and not kb.board_dir(slug).exists()
    return kb.get_removal_phase_record(slug)


def _restore_project(kb, slug: str) -> None:
    """The owner restores it in the app, which leaves it paused, as every restore does."""
    restored = kb.restore_retained_board(slug, removal_id=kb.get_removal_phase_record(slug).removal_id)
    assert restored.success, restored.message


def _resume_project(kb, slug: str) -> None:
    """The owner's Resume of a restored Project in the app: its gate is opened, then its pause is lifted."""
    resumed = kb.resume_restored_board(slug)
    assert resumed.success, resumed.message
    kb.write_board_dispatch_state(slug, dispatch_enabled=True, dispatch_paused_by_owner=False)


def _refusals(caplog) -> list:
    """Why the passes since the last call granted no slot, as they logged it."""
    logged = [record.getMessage() for record in caplog.records if "grants no slot" in record.getMessage()]
    caplog.clear()
    return logged


def _no_store(name: str) -> list:
    """The one refusal of a pass while the board ``name`` is registered and nothing proves why its store is gone."""
    return [f"kanban delivery admission: {REPO.lower()} grants no slot: board {name!r} is registered but its store "
            "cannot be found or is not its own"]


def _goes_on(host, facts: dict, caplog) -> None:
    """The next pass on the first Project's board refuses nothing and gives its waiting change the place."""
    _tick(facts["kb"], host, facts["dbs"]["alpha"], "alpha")
    assert _refusals(caplog) == [] and _queue(facts["root"]) == [("alpha", "active")]
    assert _pull_of(host, facts["a"][0]) is not None and not host.unhandled


def _grants_nothing(host, facts: dict, caplog) -> list:
    """The next pass on the first Project's board gives its waiting change no place; returns why, as it logged it."""
    _tick(facts["kb"], host, facts["dbs"]["alpha"], "alpha")
    assert _ledger(facts["root"]) == [] and _pull_of(host, facts["a"][0]) is None
    return _refusals(caplog)


def _under_each(host, facts: dict, caplog, damages: dict) -> dict:
    """Why a pass grants nothing under each of ``damages`` to the registry's file, each done alone and undone again."""
    register, found = facts["kb"].register_db_path(), {}
    kept = {table: _raw(register, f"SELECT * FROM {table}") for table in ("board_register", "board_removal_phase")}
    for damage, statement in damages.items():
        _raw(register, *statement)
        _tick(facts["kb"], host, facts["dbs"]["alpha"], "alpha")
        found[damage] = _refusals(caplog)
        for table, rows in kept.items():
            _raw(register, f"DELETE FROM {table}")
            for row in rows:
                _raw(register, f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                     *row.values())
    return found


def test_the_queue_goes_on_after_another_project_is_deleted(exact, host, monkeypatch, tmp_path, caplog):
    """The incident of 2026-12-23: the owner deletes the second Project (beta) in the app. The first Project's change
    still gets the place, is published and merges; no pass refuses, and nothing of the deleted Project is touched."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, (a_tid, a_head), (b_tid, _) = (facts[key] for key in ("kb", "dbs", "root", "a", "b"))
    _delete_project(kb, "beta")
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _refusals(caplog) == []
    assert _queue(root) == [("alpha", "active")] and _pull_of(host, a_tid) is not None
    number = _merged_through(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    assert [e["head"] for e in host.of("merged", number)] == [a_head]
    _tick(kb, host, dbs["alpha"], "alpha")  # the next pass settles the recorded merge
    assert _queue(root) == [("alpha", "done")] and _refusals(caplog) == []
    assert _pull_of(host, b_tid) is None and not dbs["beta"].exists() and not host.unhandled


def test_a_restored_project_takes_part_in_the_queue_again(exact, host, monkeypatch, tmp_path, caplog):
    """The owner restores the deleted Project (beta). It is a board of the queue again at once, and its change waits
    only for the pause that a restore leaves; after the owner's Resume it is registered behind the first Project's, gets
    the place once that one is merged, and merges itself. Deleted a second time, the Project takes no part again."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, (a_tid, a_head), (b_tid, _) = (facts[key] for key in ("kb", "dbs", "root", "a", "b"))
    _delete_project(kb, "beta")
    assert admission._boards() == ["default", "alpha"]
    _tick(kb, host, dbs["alpha"], "alpha")
    _restore_project(kb, "beta")
    assert admission._boards() == ["default", "alpha", "beta"]
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _queue(root) == [("alpha", "active")]  # beta is paused until its owner resumes it
    _resume_project(kb, "beta")
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _queue(root) == [("alpha", "active"), ("beta", "queued")] and _pull_of(host, b_tid) is None
    _merged_through(kb, host, dbs["alpha"], "alpha", a_tid, a_head)
    b_update = _until_updated(kb, host, facts, b_tid)
    assert _queue(root) == [("alpha", "done"), ("beta", "active")]
    b_number = _merged_through(kb, host, dbs["beta"], "beta", b_tid, b_update)
    assert [e["head"] for e in host.of("merged", b_number)] == [b_update]
    _tick(kb, host, dbs["alpha"], "alpha")  # the next pass settles the recorded merge
    _delete_project(kb, "beta")
    assert admission._boards() == ["default", "alpha"]
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _queue(root) == [("alpha", "done"), ("beta", "done")]
    assert _refusals(caplog) == [] and not host.unhandled


@pytest.mark.parametrize("record", ["none", "intent", "fenced", "quiesced", "carried", "released", "applied", "swept"])
def test_an_archived_board_with_no_store_and_no_finished_removal_grants_nothing(exact, host, monkeypatch, tmp_path,
                                                                                caplog, record):
    """The registry calls beta archived and its store is gone, but it has no removal record, or the record is still at a
    phase before the end: the first Project's change gets no place. With the finished record back it does."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, (a_tid, _) = (facts[key] for key in ("kb", "dbs", "root", "a"))
    _delete_project(kb, "beta")
    register = kb.register_db_path()
    if record == "none":
        _raw(register, "UPDATE board_removal_phase SET board_name = 'gone' WHERE board_name = 'beta'")
    else:
        _raw(register, "UPDATE board_removal_phase SET phase = ? WHERE board_name = 'beta'", record)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _refusals(caplog) == _no_store("beta") and _ledger(root) == [] and _pull_of(host, a_tid) is None
    _raw(register, "UPDATE board_removal_phase SET board_name = 'beta', phase = 'done'")
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _refusals(caplog) == [] and _queue(root) == [("alpha", "active")]


def test_no_step_of_a_deletion_or_a_restore_shows_a_finished_deletion(exact, host, monkeypatch, tmp_path, caplog):
    """What a pass makes of beta at every access of the real deletion and of the real restore to the registry, so
    between any two of their writes there. The deletion: beta takes part, then every pass refuses, and only the finished
    deletion leaves it out. The restore: from its first recorded step on no pass leaves beta out."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, real, seen, looking = facts["kb"], facts["kb"]._register_connect, [], []

    def look():
        try:
            seen.append("takes part" if "beta" in admission._boards() else "left out")
        except admission.Unresolved:
            seen.append("refused")

    def connect(*args, **kwargs):
        if not looking:  # not the look's own accesses
            looking.append(True)
            look()
            looking.clear()
        return real(*args, **kwargs)

    def watched(step) -> list:
        seen.clear()
        with monkeypatch.context() as patched:
            patched.setattr(kb, "_register_connect", connect)
            step(kb, "beta")
        look()
        return [state for state, _ in itertools.groupby(seen)]

    assert watched(_delete_project) == ["takes part", "refused", "left out"]
    assert watched(_restore_project) == ["left out", "refused", "takes part"]
    assert watched(_resume_project) == ["takes part"]


@pytest.mark.parametrize("stopped", ["at its start", "with the store gone"])
def test_a_removal_that_still_runs_grants_nothing(exact, host, monkeypatch, tmp_path, caplog, stopped):
    """beta's deletion is only recorded, or it broke off after it had moved the store away: the first Project's change
    gets no place. The same deletion, driven on to its end, is a finished one, whatever failure its journal keeps."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, store = facts["kb"], facts["dbs"]["beta"]
    assert kb.record_removal_intent("beta", mode=kb.RemovalMode.REVERSIBLE).success
    if stopped == "with the store gone":
        def broken(*args, **kwargs):
            raise OSError("the disk is full")
        with monkeypatch.context() as patched:
            patched.setattr(kb, "mark_retained_copy_archived", broken)
            assert not kb.drive_removal("beta").success
    assert store.exists() is (stopped == "at its start")
    assert _grants_nothing(host, facts, caplog) == [f"kanban delivery admission: {REPO.lower()} grants no slot: "
                                                    "board 'beta' is registered removing, which grants nothing"]
    assert kb.drive_removal("beta").success and not store.exists()
    failed = [item for item in kb.get_removal_phase_record("beta").journal()["items"] if not item["ok"]]
    assert bool(failed) is (stopped == "with the store gone")
    _goes_on(host, facts, caplog)


def test_a_restore_refused_at_its_first_check_lets_the_queue_go_on(exact, host, monkeypatch, tmp_path, caplog):
    """beta's restore is refused at its first check, once for a write-ahead log in the kept copy and once for the lock
    file of a process that had opened the store before the deletion. A restore writes nothing live before that check has
    passed and is recorded, so beta is still deleted and the queue goes on after each refusal. Once a restore is not
    refused, beta takes part again."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, store = facts["kb"], facts["dbs"]["beta"]
    record = _delete_project(kb, "beta")
    log = kb.reversible_retained_path("beta", record.removal_id) / "kanban.db-wal"
    assert not log.exists()
    log.write_bytes(b"\0")
    assert not kb.restore_retained_board("beta", removal_id=record.removal_id).success
    _goes_on(host, facts, caplog)
    log.unlink()
    with kb._dispatch_tick_lock(store, wait_seconds=0, fail_open=False) as held:
        assert held
    [lock] = store.parent.iterdir()
    assert not kb.restore_retained_board("beta", removal_id=record.removal_id).success
    _goes_on(host, facts, caplog)
    refused = kb.get_removal_phase_record("beta").journal()["items"][len(record.journal()["items"]):]
    assert [(item["step"], item["ok"]) for item in refused] == [(kb.RESTORE_JOURNAL_VALIDATED, False)] * 2
    lock.unlink()
    store.parent.rmdir()
    _restore_project(kb, "beta")
    assert admission._boards() == ["default", "alpha", "beta"]
    _resume_project(kb, "beta")
    _tick(kb, host, facts["dbs"]["alpha"], "alpha")
    assert _queue(facts["root"]) == [("alpha", "active"), ("beta", "queued")]


def test_a_restore_that_did_not_finish_grants_nothing(exact, host, monkeypatch, tmp_path, caplog):
    """beta's restore died after its first check had passed and was recorded, the next one was refused at that check, and
    the one after it found the disk full. The registry still calls beta archived and its removal is still done, but
    something live may have been written since the first of them, so that is no finished deletion any more and the first
    Project's change gets no place. Once a restore finishes, it does."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb = facts["kb"]
    record = _delete_project(kb, "beta")
    log = kb.reversible_retained_path("beta", record.removal_id) / "kanban.db-wal"

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    def still_closed(step, ok):
        left = kb.get_removal_phase_record("beta")
        assert kb.get_register_entry("beta").lifecycle is kb.BoardLifecycle.ARCHIVED
        assert not facts["dbs"]["beta"].exists()
        assert (left.phase, left.mode, left.outcome) == (record.phase, record.mode, record.outcome)
        last = left.journal()["items"][-1]
        assert (last["step"], last["ok"]) == (step, ok)
        assert _grants_nothing(host, facts, caplog) == _no_store("beta")

    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(kb, "_restore_install_store", killed)
        kb.restore_retained_board("beta", removal_id=record.removal_id)
    still_closed(kb.RESTORE_JOURNAL_VALIDATED, True)
    log.write_bytes(b"\0")
    assert not kb.restore_retained_board("beta", removal_id=record.removal_id).success
    still_closed(kb.RESTORE_JOURNAL_VALIDATED, False)
    log.unlink()
    with monkeypatch.context() as patched:
        patched.setattr(kb, "_restore_install_store", full)
        assert not kb.restore_retained_board("beta", removal_id=record.removal_id).success
    still_closed(kb.RESTORE_JOURNAL_INSTALLED, False)
    _restore_project(kb, "beta")
    _goes_on(host, facts, caplog)


@pytest.mark.parametrize("past", ["never deleted", "restored", "a finished record"])
def test_a_live_board_with_no_store_grants_nothing(exact, host, monkeypatch, tmp_path, caplog, past):
    """The registry calls beta live and its store is gone: no place, whatever its removal record says (it has none, or
    the one of a deletion that was undone, or one that would prove the deletion of an archived board)."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, store = facts["kb"], facts["dbs"]["beta"]
    away = store.with_name("away.db")
    if past != "never deleted":
        _delete_project(kb, "beta")
    if past == "restored":
        _restore_project(kb, "beta")
        _resume_project(kb, "beta")
    if past == "a finished record":
        _raw(kb.register_db_path(), "UPDATE board_register SET lifecycle = 'live' WHERE board_name = 'beta'")
    else:
        store.rename(away)
    assert _grants_nothing(host, facts, caplog) == _no_store("beta")
    if past == "a finished record":
        _raw(kb.register_db_path(), "UPDATE board_register SET lifecycle = 'archived' WHERE board_name = 'beta'")
        _goes_on(host, facts, caplog)
    else:
        away.rename(store)
        _tick(kb, host, facts["dbs"]["alpha"], "alpha")
        assert _refusals(caplog) == [] and _queue(facts["root"]) == [("alpha", "active"), ("beta", "queued")]


def test_only_the_boards_own_finished_removal_is_proof(exact, host, monkeypatch, tmp_path, caplog):
    """beta is deleted, and its removal record is changed in one thing at a time: a removal that cannot be undone, no
    outcome or another one, a word no version writes, another removal's identity or epoch, another board's record. Not
    one of them is proof; the record as the deletion wrote it is."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    _delete_project(facts["kb"], "beta")
    record = "UPDATE board_removal_phase SET {} = ? WHERE board_name = 'beta'"
    values = {"mode": ["permanent", "archive", ""], "phase": ["finished", "Done", ""],
              "outcome": [None, "", "abandoned", "cancelled", "completed", "archivé", "archived\0"],
              "removal_id": ["", "another", "é"], "board_name": ["gamma", "Beta"],
              "epoch": [-2, -1, 0, 1, 3, 2 ** 62, float("inf"), "", "two"]}
    damages = {f"{column} {value!r}": (record.format(column), value)
               for column, others in values.items() for value in others}
    damages |= {f"registered at epoch {epoch}": ("UPDATE board_register SET epoch = ? WHERE board_name = 'beta'", epoch)
                for epoch in (-2, -1, 0, 1, 3)}
    assert facts["kb"].get_register_entry("beta").epoch == 2  # so that each epoch above is another one
    assert _under_each(host, facts, caplog, damages) == dict.fromkeys(damages, _no_store("beta"))
    assert _ledger(facts["root"]) == []
    _goes_on(host, facts, caplog)


def test_a_deletion_by_a_process_that_spells_the_root_another_way_is_proof(exact, host, monkeypatch, tmp_path, caplog):
    """beta is deleted by a process that reaches the shared root through a link, so its record names the kept copy by
    that other path. It is the same copy: the first Project's change gets the place."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, link = facts["kb"], tmp_path / "linked-root"
    link.symlink_to(facts["root"], target_is_directory=True)
    with monkeypatch.context() as patched:
        patched.setenv("HERMES_KANBAN_HOME", str(link))
        record = _delete_project(kb, "beta")
    assert str(kb.reversible_retained_path("beta", record.removal_id)) not in kb.journalled_apply_identities(
        record, action=kb.APPLY_JOURNAL_RETAINED_ARCHIVED)
    _goes_on(host, facts, caplog)


@pytest.mark.parametrize("name", ["Beta", "beta ", "", "bêta", "be\0ta", "../boards/beta"])
def test_a_registered_name_that_is_not_its_own_is_no_deleted_project(exact, host, monkeypatch, tmp_path, caplog, name):
    """beta is deleted, and the registry also calls a board of another spelling archived, with beta's record or with the
    same record under its own spelling: a name the boards do not have proves nothing, also when the record names a kept
    copy of that spelling, so no place is given."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb = facts["kb"]
    register, record = kb.register_db_path(), _delete_project(kb, "beta")
    journal = record.journal()
    [kept] = [item for item in journal["items"] if item["action"] == kb.APPLY_JOURNAL_RETAINED_ARCHIVED]
    journal["items"].append(kept | {"identity": str(kb.reversible_retained_path(name, record.removal_id))})
    _raw(register, "UPDATE board_removal_phase SET apply_journal = ?", json.dumps(journal))
    for table in ("board_register", "board_removal_phase"):
        [row] = _raw(register, f"SELECT * FROM {table} WHERE board_name = 'beta'")
        row["board_name"] = name
        _raw(register, f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", *row.values())
        assert _grants_nothing(host, facts, caplog) == _no_store(name)
    for table in ("board_register", "board_removal_phase"):
        _raw(register, f"DELETE FROM {table} WHERE board_name = ?", name)
    _goes_on(host, facts, caplog)


def test_a_removal_that_does_not_say_what_it_did_is_no_proof(exact, host, monkeypatch, tmp_path, caplog):
    """beta is deleted, and the two texts of its record that say what the deletion did and whether a restore began are
    missing (as in a record of an earlier version), cut, no JSON, of another shape, or say something else, up to one
    step of a restore more: no proof, and no pass breaks on them. One such step is no damage, in the exact form the
    kernel writes and with no other step of a restore: the refused first check, before which nothing live is written."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb = facts["kb"]
    record = _delete_project(kb, "beta")
    unread = {"none": None, "empty": "", "null": "null", "a number": "1", "a text": '"é"', "a list": "[]",
              "an empty object": "{}", "cut": "{", "nested too deep": "[" * 200_000, "no text": b"\xff\xfe"}
    marker, journal = record.mode_content(), record.journal()
    assert marker["evidence"] and journal["items"]
    markers = unread | {name: json.dumps(value) for name, value in {
        "outstanding": marker | {"state": "outstanding"}, "another state": marker | {"state": "äpplied"},
        "no state": {**marker, "state": None}, "no evidence": marker | {"evidence": None},
        "empty evidence": marker | {"evidence": {}}}.items()} | {"a NUL behind it": json.dumps(marker) + "\0"}
    items = journal["items"]
    [kept] = [item for item in items if item["action"] == kb.APPLY_JOURNAL_RETAINED_ARCHIVED]
    others = [item for item in items if item is not kept]
    failed = {"action": kb.APPLY_JOURNAL_FAILURE, "ok": False, "identity": "beta", "reason": "no", "detail": {}}
    first = kb.RESTORE_JOURNAL_VALIDATED
    refused = failed | {"step": first}
    journals = unread | {name: json.dumps(journal | {"items": value}) for name, value in {
        "no items": None, "items of no list": {}, "zero items": [], "an item that is none": [*items, None],
        "an item that is a text": [*items, "é"], "the kept copy not named": others,
        "the kept copy failed": [*others, kept | {"ok": False}],
        "the kept copy without a place": [*others, kept | {"identity": None}],
        "another removal's copy": [*others, kept | {"identity": kept["identity"] + "0"}],
        "another board's copy": [*others, kept | {"identity": kept["identity"].replace("beta-", "bêta-")}],
        "a NUL in the copy's name": [*others, kept | {"identity": kept["identity"] + "\0"}],
        **{f"{step} done": [*items, kept | {"action": step, "step": step}] for step in kb.RESTORE_JOURNAL_ACTIONS},
        **{f"{step} failed": [*items, failed | {"step": step}] for step in kb.RESTORE_JOURNAL_ACTIONS if step != first},
        "first check passed, then refused": [*items, kept | {"action": first, "step": first}, refused],
        "first check refused and ok": [*items, refused | {"ok": True}],
        "first check refused, action of a restore": [*items, refused | {"action": first}],
        "action of a restore, step of the deletion": [*items, kept | {"action": kb.RESTORE_JOURNAL_COMPLETED}],
        **{f"first check refused, {field} {value!r}": [*items, refused | {field: value}]
           for field in ("action", "step", "ok") for value in (None, "", 0, -1, "é", f"{refused[field]}\0")},
        **{f"first check refused, no {field}": [*items, {key: refused[key] for key in refused if key != field}]
           for field in ("action", "step", "ok")},
    }.items()} | {"a NUL behind it": json.dumps(journal) + "\0"}
    statement = "UPDATE board_removal_phase SET {} = ? WHERE board_name = 'beta'"
    damages = {f"{column}: {name}": (statement.format(column), text)
               for column, texts in (("applied_mode_content", markers), ("apply_journal", journals))
               for name, text in texts.items()}
    damages["both: none"] = ("UPDATE board_removal_phase SET applied_mode_content = NULL, apply_journal = NULL",)
    assert _under_each(host, facts, caplog, damages) == dict.fromkeys(damages, _no_store("beta"))
    assert _ledger(facts["root"]) == []
    _raw(kb.register_db_path(), "UPDATE board_removal_phase SET apply_journal = ? WHERE board_name = 'beta'",
         # a step of the deletion's own, retried, and a restore refused at its first check
         json.dumps(journal | {"items": [failed | {"step": kept["action"]}, *items, refused]}))
    _goes_on(host, facts, caplog)


def test_a_registry_or_a_record_that_cannot_be_read_grants_nothing(exact, host, monkeypatch, tmp_path, caplog):
    """beta is deleted. While the read of its record raises, whatever it raises, while the records' table is gone, while
    the registry's own row of beta is damaged, or while the registry's file is no database, the first Project's change
    gets no place."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, root, db = facts["kb"], facts["root"], facts["dbs"]["alpha"]
    _delete_project(kb, "beta")
    register = kb.register_db_path()
    for error in (sqlite3.OperationalError("database is locked"), sqlite3.DatabaseError("malformed"),
                  PermissionError(13, "refused"), OSError(5, "I/O error"), ValueError("no such phase"),
                  TypeError("no number"), OverflowError("too large"), RecursionError("too deep"), KeyError("epoch")):
        def unread(board, _error=error):
            raise _error
        with monkeypatch.context() as patched:
            patched.setattr(kb, "get_removal_phase_record", unread)
            assert _grants_nothing(host, facts, caplog) == _no_store("beta"), error
    _raw(register, "ALTER TABLE board_removal_phase RENAME TO away")
    assert _grants_nothing(host, facts, caplog) == _no_store("beta")
    _raw(register, "ALTER TABLE away RENAME TO board_removal_phase")
    for epoch in ("", "two"):  # the registry's reader raises, so the pass breaks off before any grant
        _raw(register, "UPDATE board_register SET epoch = ? WHERE board_name = 'beta'", epoch)
        assert _grants_nothing(host, facts, caplog) == []
        _raw(register, "UPDATE board_register SET epoch = 2 WHERE board_name = 'beta'")
    waiting = [row["id"] for row in _raw(db, "SELECT id FROM kanban_deliveries")]
    kept = register.read_bytes()
    register.write_bytes(b"no database at all" * 512)
    with pytest.raises(admission.Unresolved, match="the board registry cannot be read"):
        admission._boards()
    assert admission.waiting_rows(db) == waiting and len(_refusals(caplog)) == 1 and _ledger(root) == []
    register.write_bytes(kept)
    _goes_on(host, facts, caplog)


@pytest.mark.parametrize("place", ["a directory", "a link to nowhere", "a link to itself", "the board is a file",
                                   "the board is a link to nowhere", "the board is a link to itself",
                                   "no answer", "no answer the second time"])
def test_a_store_whose_place_is_not_proved_empty_is_not_deleted(exact, host, monkeypatch, tmp_path, caplog, place):
    """beta is deleted, but something is at its store's place, or whether anything is there cannot be told: a link that
    leads nowhere, or the operating system gives no answer. The first Project's change gets no place. With nothing
    there it does, also when the board's empty directory is left."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, store = facts["kb"], facts["dbs"]["beta"]
    _delete_project(kb, "beta")
    board_dir, nowhere = store.parent, tmp_path / "not-mounted"
    if not place.startswith(("the board", "no answer")):
        board_dir.mkdir()
    {"a directory": store.mkdir, "a link to nowhere": lambda: store.symlink_to(nowhere / "kanban.db"),
     "a link to itself": lambda: store.symlink_to(store), "the board is a file": lambda: board_dir.write_text("beta"),
     "the board is a link to nowhere": lambda: board_dir.symlink_to(nowhere),
     "the board is a link to itself": lambda: board_dir.symlink_to(board_dir)}.get(place, lambda: None)()
    with monkeypatch.context() as patched:
        if place.startswith("no answer"):  # as root no permission bit stops a look, so the look itself refuses
            for call in ("stat", "lstat"):
                def look(path, *args, _real=getattr(os, call), _call=call, **options):
                    itself = _call == "lstat" or options.get("follow_symlinks") is False
                    if path == store and (itself or place == "no answer"):
                        raise PermissionError(13, "refused", str(path))
                    return _real(path, *args, **options)
                patched.setattr(os, call, look)
        [refusal] = _grants_nothing(host, facts, caplog)
        assert ("refused" in refusal) if place == "no answer" else [refusal] == _no_store("beta")
    if store.is_dir() and not store.is_symlink():
        store.rmdir()
    elif store.is_symlink():
        store.unlink()
    if board_dir.is_symlink() or board_dir.is_file():
        board_dir.unlink()
    board_dir.mkdir(exist_ok=True)
    _goes_on(host, facts, caplog)


def test_the_queue_only_reads_the_registry_and_the_record(exact, host, monkeypatch, tmp_path, caplog):
    """The passes after a deletion, those that leave beta out and those that refuse, commit nothing to the registry's
    file, as a connection of its own beside them sees, and leave the kept copy and the boards' directories as they
    are."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, root = facts["kb"], facts["root"]
    record = _delete_project(kb, "beta")
    register, copy = kb.register_db_path(), kb.reversible_retained_path("beta", record.removal_id)

    def kept() -> tuple:
        return ({path.relative_to(copy): path.read_bytes() for path in copy.rglob("*") if path.is_file()},
                sorted(path.name for path in (root / "kanban" / "boards").iterdir()))

    before = kept()
    assert before[0]
    with contextlib.closing(sqlite3.connect(register, isolation_level=None)) as beside:
        def committed() -> tuple:
            return beside.execute("PRAGMA data_version").fetchone(), list(beside.iterdump())
        for phase in ("swept", "done"):
            _raw(register, "UPDATE board_removal_phase SET phase = ? WHERE board_name = 'beta'", phase)
            was = committed()
            for _ in range(2):
                _tick(kb, host, facts["dbs"]["alpha"], "alpha")
            assert _refusals(caplog) == ([] if phase == "done" else _no_store("beta") * 2)
            assert committed() == was and kept() == before
    assert _queue(root) == [("alpha", "active")]


def test_a_deleted_projects_change_that_holds_the_place_keeps_it(exact, host, monkeypatch, tmp_path, caplog):
    """L1: the first Project (alpha) is deleted while its change holds the place. Its entry stays exactly as it was, and
    the other Project's change goes on waiting behind it; no pass brings anything of the deleted Project back."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    _tick(kb, host, dbs["alpha"], "alpha")
    held = _ledger(root)
    assert _queue(root) == [("alpha", "active"), ("beta", "queued")]
    _delete_project(kb, "alpha")
    for _ in range(2):
        _tick(kb, host, dbs["beta"], "beta")
    assert _ledger(root) == held and _pull_of(host, facts["b"][0]) is None
    assert not kb.board_dir("alpha").exists() and _refusals(caplog) == []


def test_a_waiting_change_of_a_deleted_project_holds_no_other_back(exact, host, monkeypatch, tmp_path, caplog):
    """Three Projects: alpha's change holds the place, beta's and then gamma's wait. beta is deleted and alpha's change
    merges: gamma's gets the place, past beta's, whose entry stays as it was."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, repo = facts["kb"], facts["dbs"], facts["root"], facts["repo"]
    kb.create_board("gamma")
    dbs["gamma"] = root / "kanban" / "boards" / "gamma" / "kanban.db"
    g_tid, _ = _approved_under(kb, repo, "gamma", "docs/gamma", "gamma")
    _raw(dbs["gamma"], "UPDATE tasks SET risk_tier = 2 WHERE id = ?", g_tid)
    _registered(dbs["gamma"], g_tid, repo)
    _tick(kb, host, dbs["alpha"], "alpha")
    assert _queue(root) == [("alpha", "active"), ("beta", "queued"), ("gamma", "queued")]
    [_, waiting, _] = _ledger(root)
    _delete_project(kb, "beta")
    _merged_through(kb, host, dbs["alpha"], "alpha", *facts["a"])
    _tick(kb, host, dbs["gamma"], "gamma")
    assert _queue(root) == [("alpha", "done"), ("beta", "queued"), ("gamma", "active")]
    assert _ledger(root)[1] == waiting and not kb.board_dir("beta").exists() and _refusals(caplog) == []


def test_a_worker_leaves_a_deleted_project_out(exact, host, monkeypatch, tmp_path, caplog):
    """Under the exact environment the dispatcher gives a worker (its own board and file pinned, its card set, a profile
    home under the root), after beta was deleted: the pass still reads the root registry and beta's record there. It
    refuses while the record is no proof; with the proof it uses the boards that an independent count of the registry
    and of the files finds, and gives the first Project's change the place. The worker's pins, its own board and the
    boards' directories stay as they were."""
    from hermes_cli import kanban_delivery_admission as admission

    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, repo = facts["kb"], facts["dbs"], facts["root"], facts["repo"]
    _delete_project(kb, "beta")
    worker = _worker_environment(kb, root, repo, monkeypatch, tmp_path)
    _admission(worker["profile_home"], REPO)
    _registered(dbs["alpha"], facts["a"][0], repo, home=worker["profile_home"])
    register, boards = root / "kanban" / "board_register.db", root / "kanban" / "boards"
    pins = {key: os.environ[key] for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                                             "HERMES_HOME")}
    there, own = sorted(path.name for path in boards.iterdir()), _raw(worker["own_db"], "SELECT * FROM tasks")
    _raw(register, "UPDATE board_removal_phase SET phase = 'swept' WHERE board_name = 'beta'")
    assert _grants_nothing(host, facts, caplog) == _no_store("beta")
    _raw(register, "UPDATE board_removal_phase SET phase = 'done' WHERE board_name = 'beta'")
    listed = {row["board_name"]: row["lifecycle"] for row in _raw(register, "SELECT * FROM board_register")}
    assert listed["beta"] == "archived" and Path(kb.kanban_db_path()) == worker["own_db"]
    on_disk = {path.parent.name for path in boards.glob("*/kanban.db")} | {"default" for _ in root.glob("kanban.db")}
    assert set(admission._boards()) == on_disk == {"default", "alpha", "proj-a"}
    _goes_on(host, facts, caplog)
    assert {key: os.environ[key] for key in pins} == pins
    assert sorted(path.name for path in boards.iterdir()) == there
    assert _raw(worker["own_db"], "SELECT * FROM tasks") == own
