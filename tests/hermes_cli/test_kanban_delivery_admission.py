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
