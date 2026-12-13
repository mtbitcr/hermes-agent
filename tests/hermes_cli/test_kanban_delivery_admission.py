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


@pytest.fixture(autouse=True)
def _progress_policy(monkeypatch):
    """The progress deadline is an owner decision the module leaves unset (no slot is granted without it); each test
    stands in for that decision with one hour. With the setting off it changes nothing."""
    from hermes_cli import kanban_delivery_admission as admission

    monkeypatch.setattr(admission, "PROGRESS_SECONDS", 3600)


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
