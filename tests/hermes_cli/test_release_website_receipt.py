"""Fixture proof for the website delivery receipt validator (hermes_cli/release_website_receipt.py), version 6.

The validator is pure; every side effect here belongs to a fixture. Git facts come from a disposable
bare repository (commits made with hash-object, mktree and commit-tree under an isolated Git
environment) and the live ref is moved by a fake writer doing a real `git update-ref` with the old
value. The publisher, the public readback and the Lighthouse reports are synthetic and independent of
the ref. The attempt log is a JSON-lines file; after a lost response the caller's objects are dropped
and the log is reopened with a new object. Counters on the fixtures, never printed text, prove writes.
Tests import the module through ``_mod`` so a missing module fails that test, not collection.
"""

from __future__ import annotations

import builtins
import calendar
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest


def _mod():
    return importlib.import_module("hermes_cli.release_website_receipt")


def sha(n: int) -> str:
    return f"{n:040x}"


REPO = "acme/raphael-site"
ORIGIN = "https://raphael.agentsbridge.net"
TARGET = {"repository": REPO, "origin": ORIGIN}
LIVE_REF = "refs/heads/live"
MAIN_REF = "refs/heads/main"
PAGES = ("/", "/how-it-works/", "/what-you-decide/", "/contact/", "/privacy/")
FORMS = ("desktop", "mobile")
CATEGORIES = ("performance", "accessibility", "best-practices", "seo")
LABELS = [(page, form) for page in PAGES for form in FORMS]
DEPLOY, BUILD = "deploy-1", "build-1"
OPERATION = "op-1"
ACCOUNT, ENVIRONMENT = "deploy-bot", "production"
MOVER, PUBLISHER_ACTOR = "owner", "publisher-bot"
T0 = 10 * 3600


def T(n: int) -> str:
    """A UTC timestamp n seconds after 10:00:00 on 2026-12-01."""
    seconds = T0 + n
    return f"2026-12-01T{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}Z"


@dataclass
class Facts:
    """The ids one receipt is about: synthetic by default, taken from a real Git repo by the harness."""

    base: str = sha(0xBA5E)
    head: str = sha(0xA11CE)
    merge: str = sha(0xC0FFEE)
    tree: str = sha(0x7EE)
    parents: list = field(default_factory=lambda: [sha(0xBA5E), sha(0xA11CE)])
    l0: str = sha(0x10)
    s0: str = sha(0x50)
    kind: str = "merge_commit"
    merged_tree: str | None = None

    @property
    def key(self) -> str:
        return f"{REPO}|{ORIGIN}|{self.merge}"


FACTS = Facts()
NEWER, STALE = sha(0xF00D), sha(0xDEAD)
UNKNOWN_HEAD = "unknown"


def obs(facts: Facts, n: int, source: str = "fixture") -> dict:
    return {"attempt": facts.key, "source": source, "at": T(n)}


def digest(n: int) -> str:
    return f"{n:064x}"


def lighthouse_report(facts: Facts, page: str, form: str, n: int, *, scores: dict | None = None, final_url: str | None = None,
                      deployment: str = DEPLOY, build: str = BUILD, head: str | None = None) -> bytes:
    """One synthetic raw Lighthouse JSON report for the disposable deployment; the bytes are what the receipt references."""
    scores = {name: 1 for name in CATEGORIES} if scores is None else scores
    body = {
        "lighthouseVersion": "12.2.0", "userAgent": "Chrome/126.0", "fetchTime": T(n), "requestedUrl": ORIGIN + page,
        "finalUrl": final_url or ORIGIN + page, "configSettings": {"formFactor": form},
        "categories": {name: {"id": name, "score": score} for name, score in scores.items()},
        "disposableDeployment": {"deployment": deployment, "build": build, "head": head or facts.merge},
    }
    return json.dumps(body, sort_keys=True).encode()


def served_record(facts: Facts, n: int, *, head: str | None = None, deployment: str = DEPLOY, build: str = BUILD) -> dict:
    return {**obs(facts, n, "public-readback"), "origin": ORIGIN, "heads": [head or facts.merge], "deployment": deployment, "build": build}


def live_record(facts: Facts, n: int, head: str | None = None) -> dict:
    """The caller's read of the live ref: the repository and ref it was read from are part of the observation."""
    return {**obs(facts, n, "ref-readback"), "repository": REPO, "ref": LIVE_REF, "head": head or facts.merge}


def row_record(facts: Facts, index: int, page: str, form: str, n: int, **over: object) -> dict:
    """A row read from its own raw report: the digest, scores, urls, form factor and versions come from the report's bytes."""
    raw = lighthouse_report(facts, page, form, n, scores=over.get("scores"), final_url=over.get("final_url"))
    parsed = json.loads(raw)
    row = {
        **obs(facts, n, "lighthouse"), "page": page, "form_factor": form, "measured": parsed["configSettings"]["formFactor"],
        "outcome": "success", "requested_url": parsed["requestedUrl"], "final_url": parsed["finalUrl"], "status": 200,
        "head": facts.merge, "deployment": DEPLOY, "build": BUILD, "lighthouse": parsed["lighthouseVersion"],
        "browser": parsed["userAgent"], "report": hashlib.sha256(raw).hexdigest(), "report_missing": None,
        "content": {"identity": page, "state": "match"},
        "scores": {name: category["score"] for name, category in parsed["categories"].items()},
    }
    row.update(over)
    return row


def audit_record(facts: Facts, first: int = 85, **over: object) -> dict:
    """before at first, window first+5..first+15, ten rows inside it, after at first+25."""
    rows = [row_record(facts, i, page, form, first + 6 + i) for i, (page, form) in enumerate(LABELS)]
    audit = {
        "before": served_record(facts, first), "after": served_record(facts, first + 25),
        "live": live_record(facts, first + 25),
        "batch": {"lighthouse": "12.2.0", "browser": "Chrome/126.0", "start": T(first + 5), "end": T(first + 15)},
        "pages": rows,
    }
    audit.update(over)
    return audit


def review_record(facts: Facts) -> dict:
    return {
        **obs(facts, 10, "delivery-fence"),
        "delivery": {"reference": "delivery-7", "repository": REPO, "pull_request": 17, "base_branch": "main",
                     "reviewed_base": facts.base, "reviewed_tree": facts.tree, "head": facts.head},
        "implementer": "implementer-bot",
        "check": {"reference": "check-run-1", "name": "quality", "head": facts.head, "conclusion": "success"},
        "verdicts": [
            {"reference": "verdict-1", "lens": "correctness", "reviewer": "reviewer-a", "head": facts.head, "verdict": "approve"},
            {"reference": "verdict-2", "lens": "safety", "reviewer": "reviewer-b", "head": facts.head, "verdict": "approve"},
        ],
    }


def merge_record(facts: Facts) -> dict:
    return {
        **obs(facts, 20, "hosting"), "kind": facts.kind, "merge": facts.merge, "parents": list(facts.parents),
        "tree": facts.merged_tree or facts.tree, "actor": "merger",
        "readback": {"repository": REPO, "pull_request": 17, "merged": True, "head": facts.head, "merge_commit": facts.merge,
                     "base_branch": "main"},
    }


def approval_record(facts: Facts, trigger: str = "separate") -> dict:
    return {
        **obs(facts, 30, "owner-approval"), "decision": "approval-42", "version": "v1", "actor": "owner", "authenticated": True,
        "merge": facts.merge, "expected_live": facts.l0, "expected_served": facts.s0, "origin": ORIGIN, "operation": OPERATION,
        "trigger": trigger, "actions": ["move_live", "publish"],
    }


def publisher_record(facts: Facts, trigger: str = "separate", n: int = 40) -> dict:
    """The caller's own read of the effective trigger and the publisher's production scope for this revision."""
    return {**obs(facts, n, "ci-configuration"), "reference": "publisher-config-3", "merge": facts.merge, "origin": ORIGIN,
            "trigger": trigger, "account": ACCOUNT, "environment": ENVIRONMENT}


def delivery_approval_record(facts: Facts, n: int = 10) -> dict:
    """The protected delivery's own approval record: what it accepted for this repository, PR, base, tree and head."""
    return {**obs(facts, n, "delivery-approval"), "reference": "delivery-7", "repository": REPO, "pull_request": 17,
            "base_branch": "main", "reviewed_base": facts.base, "reviewed_tree": facts.tree, "head": facts.head,
            "check": "check-run-1", "verdicts": ["verdict-1", "verdict-2"]}


def permission_record(facts: Facts, action: str = "move_live", n: int = 40, **over: object) -> dict:
    """The caller's own read of the effective permission one acting identity has for one action on the live ref, the approved
    merge and the production publisher scope. Configuration alone is not such a fact."""
    actor = MOVER if action == "move_live" else PUBLISHER_ACTOR
    record = {**obs(facts, n, "permission"), "reference": f"perm-{action}", "actor": actor, "repository": REPO, "ref": LIVE_REF,
              "revision": facts.merge, "action": action, "account": ACCOUNT, "environment": ENVIRONMENT}
    record.update(over)
    return record


def grant_of(record: dict) -> dict:
    return {name: value for name, value in record.items() if name not in ("attempt", "source", "at")}


def authority_pin(facts: Facts, **over: object) -> dict:
    """What a new intent pins: both permission facts and the ancestry that was read before it."""
    pin = {"move": grant_of(permission_record(facts, "move_live")), "publish": grant_of(permission_record(facts, "publish")),
           "ancestor": True}
    pin.update(over)
    return pin


def entry_record(facts: Facts, *, state: str = "recorded", issued: tuple = (), move: dict | None = None,
                 proof: dict | None = None, trigger: str = "separate", n: int = 45) -> dict:
    return {
        "version": 6, "key": facts.key, "state": state, "at": T(n), "operation": OPERATION, "approval": "approval-42",
        "approval_version": "v1", "live": facts.l0, "served": facts.s0, "trigger": trigger, "target": ORIGIN,
        "scope": {"account": ACCOUNT, "environment": ENVIRONMENT}, "authority": authority_pin(facts), "issued": list(issued),
        "move": move, "proof": proof,
    }


# What an independent update record says about the ref change: where it happened, who made it and which issued action it is.
MOVE_SOURCE = {"repository": REPO, "ref": LIVE_REF, "actor": MOVER, "action": "move_live", "operation": OPERATION}


def move_entry(facts: Facts, n: int = 50, changed: int | None = None, **over: object) -> dict:
    """The independent confirmation of the live update: changed_at is when the ref changed, at is when it was observed."""
    return {"source": "live-ref-update-record", "at": T(n), "changed_at": T(n - 2 if changed is None else changed),
            "old": facts.l0, "new": facts.merge, **MOVE_SOURCE, **over}


def result_record(facts: Facts, started: int = 60, finished: int = 70) -> dict:
    return {"deployment": DEPLOY, "build": BUILD, "source_head": facts.merge, "target": ORIGIN, "actor": "publisher-bot",
            "started": T(started), "finished": T(finished)}


def operation_record(facts: Facts, state: str, n: int = 80, result: dict | None = None) -> dict:
    return {**obs(facts, n, "publisher"), "operation": OPERATION, "state": state, "result": result, "account": ACCOUNT,
            "environment": ENVIRONMENT}


def main_record(facts: Facts, n: int = 80, head: str | None = None) -> dict:
    head = head or facts.merge
    return {**obs(facts, n, "hosting"), "repository": REPO, "ref": MAIN_REF, "head": head,
            "quality": {"name": "quality", "head": head, "conclusion": "success"}}


NOW = 75  # 10:01:15: a recheck after the intent (10:00:45) and before the reads of the stage (10:01:20)


def blank(facts: Facts, request: str) -> dict:
    """Every key of the receipt present; each evidence record is None until a builder fills it."""
    names = ("approval", "review", "delivery_approval", "merge", "permission", "publish_permission", "fast_forward", "publisher",
             "move", "main", "live", "served", "operation", "audit")
    return {"version": 6, "request": request, "target": dict(TARGET), "attempt": {"key": facts.key, "merge": facts.merge},
            "log": [], **{name: None for name in names}}


def build(stage: str, facts: Facts = FACTS, trigger: str = "separate") -> dict:
    """A valid receipt at a stage: new, intent, moved, dispatched, published or verified."""
    receipt = blank(facts, "new" if stage == "new" else "reconcile")
    moved = stage in ("moved", "dispatched", "published", "verified")
    published = stage in ("published", "verified")
    issued = [] if stage in ("new", "intent") else ["move_live"]
    if trigger == "separate" and stage in ("dispatched", "published", "verified"):
        issued = ["move_live", "publish"]
    state = {"dispatched": "running", "published": "succeeded", "verified": "succeeded"}.get(stage, "absent")
    receipt.update(
        approval=approval_record(facts, trigger), review=review_record(facts), merge=merge_record(facts),
        delivery_approval=delivery_approval_record(facts), publisher=publisher_record(facts, trigger),
        main=main_record(facts), live=live_record(facts, 80, facts.merge if moved else facts.l0),
        served=served_record(facts, 80, head=facts.merge) if published else
        served_record(facts, 80, head=facts.s0, deployment="deploy-0", build="build-0"),
    )
    local = 40 if stage == "new" else NOW
    receipt["publisher"] = publisher_record(facts, trigger, n=local)
    if stage in ("new", "intent"):
        receipt.update(permission=permission_record(facts, "move_live", n=local),
                       fast_forward={**obs(facts, local, "git"), "old": facts.l0, "new": facts.merge, "ancestor": True})
    if stage in ("new", "intent", "moved"):
        receipt["publish_permission"] = permission_record(facts, "publish", n=local)
    if stage != "new":
        receipt["log"] = [entry_record(facts, issued=tuple(issued), trigger=trigger, move=move_entry(facts) if moved else None)]
        result = result_record(facts) if published else None
        receipt["operation"] = operation_record(facts, state, result=result)
    if stage == "verified":
        receipt["audit"] = audit_record(facts)
    return receipt


def build_repeat(facts: Facts = FACTS, trigger: str = "separate", at: int = 200) -> dict:
    """A verified attempt: the stored proof is the validator's own, fresh reads follow it."""
    verified = build("verified", facts, trigger)
    proof = _mod().decide(verified, TARGET).proof
    entry = {**verified["log"][0], "state": "verified", "proof": proof}
    receipt = blank(facts, "repeat")
    receipt.update(
        log=[entry], main=main_record(facts, at), live=live_record(facts, at),
        served=served_record(facts, at),
        operation=operation_record(facts, "succeeded", at, result_record(facts)),
    )
    return receipt


DROP = object()


def edit(receipt: dict, changes: dict) -> dict:
    """A deep copy with dotted paths set (digits index lists); DROP removes the item, a function maps the old value."""
    out = copy.deepcopy(receipt)
    for path, value in changes.items():
        *head, last = path.split(".")
        node = out
        for part in head:
            node = node[int(part)] if isinstance(node, list) else node[part]
        key = int(last) if isinstance(node, list) else last
        if value is DROP:
            del node[key]
        else:
            node[key] = value(node[key]) if callable(value) else value
    return out


def run(receipt: object, target: object = None):
    return _mod().decide(receipt, TARGET if target is None else target)


def stopped(decision, code: str, step: str | None = None) -> None:
    assert not decision.allowed, decision
    assert decision.code == code, (decision.code, decision.detail)
    assert decision.proof is None
    if step is not None:
        assert decision.evidence["step"] == step, decision.evidence


def allowed(decision, code: str, action: str = "none") -> None:
    assert decision.allowed, (decision.code, decision.detail, decision.evidence)
    assert (decision.code, decision.action) == (code, action)


# --- a disposable bare Git repository, an isolated Git environment and the fakes around it ---


class Repo:
    """A bare repository under tmp_path; every Git call runs with a fixed identity and no user or system config."""

    def __init__(self, path: Path, existing: bool = False):
        if shutil.which("git") is None:
            pytest.fail("git is required for the receipt fixtures and was not found on PATH")
        self.path = str(path)
        self.env = {
            "PATH": os.environ["PATH"], "HOME": str(path.parent), "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0", "GIT_AUTHOR_NAME": "Fixture Author", "GIT_AUTHOR_EMAIL": "author@example.invalid",
            "GIT_AUTHOR_DATE": "2026-11-30T09:00:00Z", "GIT_COMMITTER_NAME": "Fixture Committer",
            "GIT_COMMITTER_EMAIL": "committer@example.invalid", "GIT_COMMITTER_DATE": "2026-11-30T09:00:00Z",
        }
        if not existing:
            subprocess.run(["git", "init", "--bare", "--quiet", self.path], env=self.env, check=True, capture_output=True)
            self.git("config", "core.logAllRefUpdates", "always")

    def run(self, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "--git-dir", self.path, *args], input=stdin, env=self.env, capture_output=True, text=True)

    def git(self, *args: str, stdin: str | None = None) -> str:
        done = self.run(*args, stdin=stdin)
        if done.returncode != 0:
            pytest.fail(f"git {' '.join(args)} failed ({done.returncode}): {done.stderr.strip()}")
        return done.stdout.strip()

    def tree(self, files: dict) -> str:
        lines = "".join(f"100644 blob {self.git('hash-object', '-w', '--stdin', stdin=text)}\t{name}\n" for name, text in sorted(files.items()))
        return self.git("mktree", stdin=lines)

    def commit(self, tree: str, parents: list, message: str) -> str:
        args = ["commit-tree", tree, "-m", message]
        for parent in parents:
            args += ["-p", parent]
        return self.git(*args)

    def set_ref(self, ref: str, value: str) -> None:
        self.git("update-ref", ref, value)

    def update_ref_as(self, actor: str, ref: str, new: str, old: str, message: str) -> None:
        """A real compare-and-swap ref update whose reflog line names the acting identity and the action it was issued as."""
        env = {**self.env, "GIT_COMMITTER_NAME": actor, "GIT_COMMITTER_EMAIL": f"{actor}@example.invalid"}
        done = subprocess.run(["git", "--git-dir", self.path, "update-ref", "-m", message, ref, new, old], env=env, capture_output=True, text=True)
        if done.returncode != 0:
            pytest.fail(f"git update-ref {ref} failed ({done.returncode}): {done.stderr.strip()}")

    def rev_parse(self, ref: str) -> str:
        return self.git("rev-parse", "--verify", ref)


def make_commits(repo: Repo) -> dict:
    """root, base, the reviewed head, a conventional merge, a squash, an unrelated root, a two-parent fake, a newer
    main tip and a diverged live commit; the merge, squash and fake all carry the reviewed tree."""
    trees = {
        "root": repo.tree({"index.html": "root\n"}), "base": repo.tree({"index.html": "base\n"}),
        "head": repo.tree({"index.html": "base\n", "new.html": "reviewed change\n"}),
        "unrelated": repo.tree({"other.txt": "unrelated\n"}),
        "newer": repo.tree({"index.html": "base\n", "new.html": "reviewed change\n", "later.html": "later\n"}),
        "diverged": repo.tree({"index.html": "diverged\n"}),
    }
    root = repo.commit(trees["root"], [], "root")
    base = repo.commit(trees["base"], [root], "reviewed base")
    head = repo.commit(trees["head"], [base], "reviewed head")
    unrelated = repo.commit(trees["unrelated"], [], "unrelated")
    merge = repo.commit(trees["head"], [base, head], "merge pull request")
    return {
        "root": root, "base": base, "head": head, "unrelated": unrelated, "tree": trees["head"], "merge": merge,
        "squash": repo.commit(trees["head"], [base], "squash"),
        "fake": repo.commit(trees["head"], [unrelated, base], "two parents, neither of them the reviewed head"),
        "swapped": repo.commit(trees["head"], [head, base], "parents in the wrong order"),
        "other_tree": repo.commit(trees["newer"], [base, head], "merge with another tree"),
        "diverged": repo.commit(trees["diverged"], [root], "diverged live"),
        "newer": repo.commit(trees["newer"], [merge], "newer main tip"),
    }


def commit_facts(repo: Repo, sha_: str) -> tuple:
    """Parents and tree of a commit as `git cat-file -p` prints them."""
    parents, tree = [], None
    for line in repo.git("cat-file", "-p", sha_).splitlines():
        word, _, rest = line.partition(" ")
        if not line:
            break
        if word == "parent":
            parents.append(rest)
        elif word == "tree":
            tree = rest
    return parents, tree


def is_ancestor(repo: Repo, old: str, new: str) -> bool:
    done = repo.run("merge-base", "--is-ancestor", old, new)
    if done.returncode not in (0, 1):
        pytest.fail(f"merge-base --is-ancestor failed: {done.stderr.strip()}")
    return done.returncode == 0


def last_update(repo: Repo, ref: str = LIVE_REF) -> dict:
    """The newest update Git itself logged for a ref: old, new, the acting identity and the action and operation it was issued as."""
    line = Path(repo.path, "logs", ref).read_text().splitlines()[-1]
    head, _, message = line.partition("\t")
    old, new, rest = head.split(" ", 2)
    action, _, operation = message.partition(" ")
    return {"old": old, "new": new, "actor": rest.split(" <", 1)[0], "action": action, "operation": operation}


def facts_for(repo: Repo, commits: dict, merge: str, *, kind: str = "merge_commit", live: str | None = None) -> Facts:
    """Facts whose merge parents and merged tree, and the reviewed tree, are read from Git, not typed in."""
    parents, merged_tree = commit_facts(repo, merge)
    live = live or commits["base"]
    reviewed_tree = commit_facts(repo, commits["head"])[1]
    return Facts(base=commits["base"], head=commits["head"], merge=merge, tree=reviewed_tree, merged_tree=merged_tree,
                 parents=parents, l0=live, s0=live, kind=kind)


class ResponseLost(Exception):
    """The publisher did the work but its answer never reached the caller."""


class Clock:
    def __init__(self):
        self.n = 50

    def tick(self) -> int:
        self.n += 1
        return self.n


class Site:
    """The synthetic public address; what it serves is only what a publication deployed, never read from a ref."""

    def __init__(self, head: str):
        self.head, self.deployment, self.build = head, "deploy-0", "build-0"
        self.unreachable: set = set()

    def deploy(self, head: str, deployment: str, build: str) -> None:
        self.head, self.deployment, self.build = head, deployment, build

    def fetch(self, page: str) -> dict:
        """What a browser run would see for one page; a page that is down gives no response at all."""
        if page in self.unreachable:
            raise TimeoutError("connection timed out: no response")
        return {"final_url": ORIGIN + page, "status": 200, "build": self.build}

    def readback(self, facts: Facts, n: int) -> dict:
        return served_record(facts, n, head=self.head, deployment=self.deployment, build=self.build)


class Publisher:
    """A fake publisher keyed by operation id. Modes: succeed, succeed_response_lost, succeed_serves_old, fail, fail_without_build, unknown.
    calls counts every invocation before the duplicate-id check (and every failed call); publications counts completed effects."""

    def __init__(self, site: Site, clock: Clock, mode: str = "succeed"):
        self.site, self.clock, self.mode = site, clock, mode
        self.operations: dict = {}
        self.calls = 0
        self.publications = 0

    def publish(self, operation: str, head: str) -> str:
        self.calls += 1
        if operation in self.operations:
            return self.operations[operation]["state"]
        if self.mode in ("fail", "unknown"):
            state = "failed" if self.mode == "fail" else "unknown"
            self.operations[operation] = {"state": state, "result": None}
            return state
        if self.mode == "fail_without_build":
            result = {"deployment": None, "build": None, "source_head": head, "target": ORIGIN, "actor": "publisher-bot",
                      "started": T(self.clock.tick()), "finished": T(self.clock.tick())}
            self.operations[operation] = {"state": "failed", "result": result}
            return "failed"
        self.publications += 1
        started = self.clock.tick()
        if self.mode != "succeed_serves_old":
            self.site.deploy(head, DEPLOY, BUILD)
        result = {"deployment": DEPLOY, "build": BUILD, "source_head": head, "target": ORIGIN, "actor": "publisher-bot",
                  "started": T(started), "finished": T(self.clock.tick())}
        self.operations[operation] = {"state": "succeeded", "result": result}
        if self.mode == "succeed_response_lost":
            raise ResponseLost(operation)
        return "succeeded"

    def status(self, operation: str) -> dict:
        return copy.deepcopy(self.operations.get(operation, {"state": "absent", "result": None}))


class RefWriter:
    """The live-ref writer: a real compare-and-swap `git update-ref refs/heads/live NEW OLD`; counts the writes that landed."""

    def __init__(self, repo: Repo):
        self.repo, self.writes, self.changed_tick = repo, 0, 0

    def move(self, new: str, old: str, tick: int, *, actor: str = MOVER, ref: str = LIVE_REF, operation: str = OPERATION) -> None:
        self.repo.update_ref_as(actor, ref, new, old, f"move_live {operation}")
        self.writes += 1
        self.changed_tick = tick


class ReceiptLog:
    """A JSON-lines attempt log on disk; every read goes to the file, so a new object sees only what was persisted."""

    def __init__(self, path: Path):
        self.path = path

    def entries(self) -> list:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def record_intent(self, entry: dict) -> None:
        with self.path.open("a") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def update(self, key: str, **changes: object) -> None:
        entries = self.entries()
        for entry in entries:
            if entry["key"] == key:
                entry.update(changes)
        scratch = self.path.with_suffix(".tmp")
        scratch.write_text("".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries))
        os.replace(scratch, self.path)


TEMPLATE: dict = {}


@pytest.fixture(scope="module", autouse=True)
def template_repo(tmp_path_factory):
    """The commit graph is built once with real Git calls; each test works on its own copy of the bare repository."""
    repo = Repo(tmp_path_factory.mktemp("template") / "site.git")
    TEMPLATE.update(path=repo.path, commits=make_commits(repo))
    yield
    TEMPLATE.clear()


class World:
    """The systems that outlive the caller: Git, the ref writer, the publisher, the public address, the clock and the log file."""

    def __init__(self, tmp_path: Path, *, mode: str = "succeed", trigger: str = "separate", live: str = "base",
                 merge: str = "merge", kind: str = "merge_commit"):
        tmp_path.mkdir(parents=True, exist_ok=True)
        shutil.copytree(TEMPLATE["path"], tmp_path / "site.git")
        self.repo = Repo(tmp_path / "site.git", existing=True)
        self.commits = dict(TEMPLATE["commits"])
        self.facts = facts_for(self.repo, self.commits, self.commits[merge], kind=kind, live=self.commits[live])
        self.trigger = trigger
        self.repo.set_ref("refs/heads/main", self.facts.merge)
        self.repo.set_ref(LIVE_REF, self.facts.l0)
        self.clock, self.site = Clock(), Site(self.facts.s0)
        self.publisher = Publisher(self.site, self.clock, mode)
        self.writer = RefWriter(self.repo)
        self.log_path = tmp_path / "attempts.jsonl"

    def live(self) -> str:
        return self.repo.rev_parse(LIVE_REF)

    def counts(self) -> tuple:
        return self.writer.writes, self.publisher.publications

    def tally(self) -> tuple:
        """(ref writes, publisher invocations, completed publications): an absorbed duplicate call shows only in the second."""
        return self.writer.writes, self.publisher.calls, self.publisher.publications

    def caller(self) -> "Caller":
        return Caller(self)


class Caller:
    """The caller's own state is one log object; everything else is read from Git, the publisher, the site and the log file."""

    def __init__(self, world: World):
        self.world, self.log, self.last_reads = world, ReceiptLog(world.log_path), None

    def reads(self, request: str) -> dict:
        """Fresh readbacks of main, live, the public address and (unless new) the publisher operation."""
        world, facts = self.world, self.world.facts
        found = {
            "main": main_record(facts, world.clock.tick(), world.repo.rev_parse("refs/heads/main")),
            "live": live_record(facts, world.clock.tick(), world.live()),
            "served": world.site.readback(facts, world.clock.tick()),
        }
        if request != "new":
            status = world.publisher.status(OPERATION)
            found["operation"] = operation_record(facts, status["state"], world.clock.tick(), status["result"])
        return found

    def receipt(self, request: str, audit: dict | None = None, *, stale: bool = False) -> dict:
        """The caller's own permission, ancestry and configuration reads are taken now (a recheck after the intent), or with
        stale=True are the copies it took before the intent; the readbacks of the stage follow them."""
        world, facts = self.world, self.world.facts
        receipt = blank(facts, request)
        taken = 40 if stale else world.clock.tick()
        receipt.update(log=self.log.entries(), audit=audit, **(self.last_reads if audit is not None else self.reads(request)))
        if request != "repeat":
            receipt.update(
                approval=approval_record(facts, world.trigger), review=review_record(facts), merge=merge_record(facts),
                delivery_approval=delivery_approval_record(facts), publisher=publisher_record(facts, world.trigger, n=taken),
                permission=permission_record(facts, "move_live", n=taken), publish_permission=permission_record(facts, "publish", n=taken),
                fast_forward={**obs(facts, taken, "git"), "old": facts.l0, "new": facts.merge,
                              "ancestor": is_ancestor(world.repo, facts.l0, facts.merge)},
            )
        return receipt

    def decide(self, request: str, audit: dict | None = None, **options: object):
        return run(self.receipt(request, audit, **options))

    def record_intent(self) -> None:
        self.log.record_intent(entry_record(self.world.facts, trigger=self.world.trigger, n=self.world.clock.tick()))

    def move_live(self, *, confirm: bool = True) -> None:
        world, facts = self.world, self.world.facts
        self.log.update(facts.key, issued=["move_live"])
        world.writer.move(facts.merge, facts.l0, world.clock.tick())
        if world.trigger == "branch":
            world.publisher.publish(OPERATION, facts.merge)
        if confirm:
            self.confirm_move()

    def move_record(self, ref: str = LIVE_REF) -> dict:
        """The independent record of the update, read now: what Git logged for the ref, with who made it and the action it was issued as."""
        update = last_update(self.world.repo, ref)
        return {"source": "git-reflog", "at": T(self.world.clock.tick()), "changed_at": T(self.world.writer.changed_tick),
                "old": update["old"], "new": update["new"], "repository": REPO, "ref": ref, "actor": update["actor"],
                "action": update["action"], "operation": update["operation"]}

    def confirm_move(self, ref: str = LIVE_REF) -> None:
        self.log.update(self.world.facts.key, move=self.move_record(ref))

    def publish(self) -> str:
        self.log.update(self.world.facts.key, issued=["move_live", "publish"])
        return self.world.publisher.publish(OPERATION, self.world.facts.merge)

    def audit(self) -> dict:
        world, facts = self.world, self.world.facts
        self.last_reads = self.reads("reconcile")
        first = world.clock.n + 1
        audit = audit_record(facts, first)
        audit["before"], audit["after"] = world.site.readback(facts, first), world.site.readback(facts, first + 25)
        audit["live"] = live_record(facts, first + 25, world.live())
        world.clock.n = first + 26
        return audit

    def store_proof(self, proof: dict) -> None:
        self.log.update(self.world.facts.key, state="verified", proof=proof)


def run_to_publication(tmp_path: Path, **kwargs: object) -> tuple:
    world = World(tmp_path, **kwargs)
    caller = world.caller()
    caller.record_intent()
    caller.move_live()
    return world, caller


# --- the seven plan cases, proven against real Git, a real ref and a reopened log ---


def test_exact_head_success(tmp_path):
    world = World(tmp_path)
    caller, facts = world.caller(), world.facts
    assert world.live() == facts.l0 != facts.merge
    allowed(caller.decide("new"), "eligible_new_attempt", "record_intent")
    assert world.counts() == (0, 0) and world.live() == facts.l0
    caller.record_intent()
    allowed(caller.decide("reconcile"), "move_live_eligible", "move_live")
    assert world.counts() == (0, 0) and world.live() == facts.l0
    caller.move_live()
    assert world.counts() == (1, 0) and world.live() == facts.merge
    allowed(caller.decide("reconcile"), "publish_eligible", "publish")
    assert world.counts() == (1, 0)
    caller.publish()
    assert world.counts() == (1, 1) and world.live() == facts.merge and world.tally() == (1, 1, 1)
    allowed(caller.decide("reconcile"), "await_page_results", "run_page_checks")
    decision = caller.decide("reconcile", caller.audit())
    allowed(decision, "verified", "store_proof")
    assert decision.proof["merge"] == decision.proof["live"] == decision.proof["served"] == facts.merge
    assert decision.proof["head"] == facts.head and len(decision.proof["rows"]) == 10
    caller.store_proof(decision.proof)
    repeat = caller.decide("repeat")
    allowed(repeat, "already_verified")
    assert repeat.proof == decision.proof
    assert world.counts() == (1, 1) and world.live() == facts.merge and world.tally() == (1, 1, 1)


def test_repeat_and_lost_response(tmp_path):
    world, caller = run_to_publication(tmp_path, mode="succeed_response_lost")
    facts, old_log = world.facts, caller.log
    with pytest.raises(ResponseLost):
        caller.publish()
    assert world.counts() == (1, 1) and world.live() == facts.merge and world.tally() == (1, 1, 1)
    caller.__dict__.clear()
    fresh = world.caller()
    assert fresh.log is not old_log and fresh.log.entries()[0]["issued"] == ["move_live", "publish"]
    allowed(fresh.decide("reconcile"), "await_page_results", "run_page_checks")
    assert world.counts() == (1, 1) and world.tally() == (1, 1, 1)
    audit = fresh.audit()
    decision = fresh.decide("reconcile", audit)
    allowed(decision, "verified", "store_proof")
    fresh.store_proof(decision.proof)
    assert world.counts() == (1, 1) and world.tally() == (1, 1, 1)
    again = fresh.decide("reconcile", audit)
    stopped(again, "refused_ordering", "log")
    repeat = fresh.decide("repeat")
    allowed(repeat, "already_verified")
    assert repeat.proof == decision.proof
    reopened = world.caller()
    assert reopened.decide("repeat").proof == decision.proof
    assert world.counts() == (1, 1) and world.live() == facts.merge and world.tally() == (1, 1, 1)


def test_a_second_publish_call_is_absorbed_by_the_publisher_and_only_the_call_count_shows_it(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    assert world.tally() == (1, 1, 1)
    caller.publish()
    assert world.counts() == (1, 1) and world.tally() == (1, 2, 1)


def test_ten_raw_lighthouse_reports_are_distinct_and_the_receipt_references_are_their_digests():
    audit = audit_record(FACTS)
    raws = [lighthouse_report(FACTS, page, form, 91 + i) for i, (page, form) in enumerate(LABELS)]
    assert len(set(raws)) == 10 and all(json.loads(raw)["disposableDeployment"]["head"] == FACTS.merge for raw in raws)
    assert [row["report"] for row in audit["pages"]] == [hashlib.sha256(raw).hexdigest() for raw in raws]
    for row, raw in zip(audit["pages"], raws):
        parsed = json.loads(raw)
        assert row["scores"] == {name: parsed["categories"][name]["score"] for name in CATEGORIES}
        assert (row["measured"], row["final_url"], row["lighthouse"]) == (parsed["configSettings"]["formFactor"], parsed["finalUrl"], "12.2.0")
    failing = lighthouse_report(FACTS, "/", "desktop", 91, scores={**{name: 1 for name in CATEGORIES}, "seo": 0.99})
    assert hashlib.sha256(failing).hexdigest() != audit["pages"][0]["report"]
    assert row_record(FACTS, 0, "/", "desktop", 91, scores={**{name: 1 for name in CATEGORIES}, "seo": 0.99})["report"] == hashlib.sha256(failing).hexdigest()


STALE_CASES = {
    "main_newer_for_a_new_attempt": ("new", "stopped_stale_head", "main"),
    "live_not_the_approved_old_head_for_a_new_attempt": ("new", "stopped_stale_head", "live"),
    "main_newer_before_the_move": ("intent", "stopped_stale_head", "main"),
    "live_moved_elsewhere_before_the_move": ("intent", "stopped_stale_head", "live"),
    "main_newer_before_dispatch": ("moved", "stopped_stale_head", "main"),
    "site_serves_another_head_before_dispatch": ("moved", "stopped_stale_head", "served"),
}


@pytest.mark.parametrize("case", sorted(STALE_CASES))
def test_stale_main_or_live(tmp_path, case):
    stage, code, step = STALE_CASES[case]
    world = World(tmp_path)
    caller, facts, commits = world.caller(), world.facts, world.commits
    if stage != "new":
        caller.record_intent()
    if stage == "moved":
        caller.move_live()
    writes_allowed = 1 if stage == "moved" else 0
    expected_live = facts.merge if stage == "moved" else facts.l0
    if case.startswith("main_newer"):
        world.repo.set_ref("refs/heads/main", commits["newer"])
    elif case.startswith("live_"):
        world.repo.set_ref(LIVE_REF, commits["diverged"])
        expected_live = commits["diverged"]
    else:
        world.site.deploy(commits["unrelated"], "deploy-x", "build-x")
    decision = caller.decide("new" if stage == "new" else "reconcile")
    stopped(decision, code, step)
    assert world.live() == expected_live
    assert world.counts() == (writes_allowed, 0)
    assert decision.evidence["expected"]["merge"] == facts.merge and "observed" in decision.evidence


@pytest.mark.parametrize("mode", ["fail", "unknown", "succeed_serves_old"])
def test_publication_fails_or_serves_old_head(tmp_path, mode):
    world, caller = run_to_publication(tmp_path, mode=mode)
    caller.publish()
    published = 1 if mode == "succeed_serves_old" else 0
    for _ in range(2):
        decision = caller.decide("reconcile")
        stopped(decision, "stopped_publication")
        assert decision.evidence["operation"] == OPERATION and decision.evidence["target"] == ORIGIN
        assert world.counts() == (1, published) and world.live() == world.facts.merge
        assert world.tally() == (1, 1, published)
    assert decision.evidence["step"] == ("readback" if mode == "succeed_serves_old" else "publication")
    assert decision.evidence["provider_state"] == {"fail": "failed", "unknown": "unknown", "succeed_serves_old": "succeeded"}[mode]
    stopped(caller.decide("repeat"), "refused_ordering")
    assert world.counts() == (1, published) and world.tally() == (1, 1, published)


def failing_audit(caller: Caller, change) -> dict:
    audit = caller.audit()
    change(audit)
    return audit


def _drop_row(audit):
    del audit["pages"][3]


def _duplicate_row(audit):
    audit["pages"].append(copy.deepcopy(audit["pages"][0]))


LIGHTHOUSE_CASES = {
    "one_score_below_100": lambda a: a["pages"][4]["scores"].update(accessibility=0.99),
    "seo_score_missing": lambda a: a["pages"][5]["scores"].pop("seo"),
    "seo_score_null": lambda a: a["pages"][5]["scores"].update(seo=None),
    "row_missing": _drop_row,
    "label_duplicated": _duplicate_row,
    "one_raw_report_for_two_rows": lambda a: a["pages"][1].update(report=a["pages"][0]["report"]),
    "navigation_failed": lambda a: a["pages"][2].update(outcome="failure"),
    "page_not_found": lambda a: a["pages"][2].update(status=404),
    "other_route": lambda a: a["pages"][6].update(final_url=ORIGIN + "/privacy/"),
    "measured_as_mobile_for_desktop": lambda a: a["pages"][0].update(measured="mobile"),
    "other_lighthouse_version": lambda a: a["pages"][7].update(lighthouse="11.0.0"),
    "run_after_the_window": lambda a: a["pages"][8].update(at=T(500)),
    "other_deployment": lambda a: a["pages"][9].update(deployment="deploy-other"),
    "other_head": lambda a: a["pages"][9].update(head=NEWER),
}


@pytest.mark.parametrize("case", sorted(LIGHTHOUSE_CASES))
def test_lighthouse_failure_or_missing_evidence(tmp_path, case):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    decision = caller.decide("reconcile", failing_audit(caller, LIGHTHOUSE_CASES[case]))
    stopped(decision, "stopped_page_check", "pages")
    evidence = decision.evidence
    assert evidence["deployment"] == DEPLOY and evidence["build"] == BUILD
    assert len(evidence["rows"]) in (9, 10, 11) and all(len(row["report"]) == 64 for row in evidence["rows"])
    assert any(not row["pass"] for row in evidence["rows"]) or evidence["gaps"] or evidence["duplicated_reports"]
    assert world.counts() == (1, 1) and world.live() == world.facts.merge
    stopped(caller.decide("repeat"), "refused_ordering")


def test_missing_page_evidence_waits_and_other_readbacks_stop(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    allowed(caller.decide("reconcile"), "await_page_results", "run_page_checks")
    audit = caller.audit()
    audit["before"]["heads"] = [world.facts.s0]
    stopped(caller.decide("reconcile", audit), "stopped_page_check", "audit")
    audit = caller.audit()
    audit["after"]["build"] = "build-other"
    stopped(caller.decide("reconcile", audit), "stopped_page_check", "audit")
    assert world.counts() == (1, 1)


def another_attempt_entry(**over: object) -> dict:
    """A well-formed log entry of some other attempt (its own key, a verified state and a stored proof)."""
    other = Facts(merge=sha(0x999), head=sha(0x998), tree=sha(0x997), parents=[FACTS.base, sha(0x998)])
    entry = build_repeat(other)["log"][0]
    return {**entry, **over}


# --- finding 1: the merge must be the reviewed change, judged from Git's own topology ---

MERGE_CASES = {
    "conventional_merge": ("merge", "merge_commit", True),
    "squash": ("squash", "squash", True),
    "unrelated_first_parent_then_reviewed_base": ("fake", "merge_commit", False),
    "parents_in_the_wrong_order": ("swapped", "merge_commit", False),
    "merged_tree_is_not_the_reviewed_tree": ("other_tree", "merge_commit", False),
    "the_reviewed_head_itself": ("head", "merge_commit", False),
    "the_reviewed_base_itself": ("base", "merge_commit", False),
    "an_unrelated_commit_as_squash": ("unrelated", "squash", False),
    "a_squash_declared_as_a_merge_commit": ("squash", "merge_commit", False),
    "a_merge_commit_declared_as_a_squash": ("merge", "squash", False),
}


@pytest.mark.parametrize("case", sorted(MERGE_CASES))
def test_merge_topology_is_read_from_git(tmp_path, case):
    name, kind, good = MERGE_CASES[case]
    world = World(tmp_path, merge=name, kind=kind)
    decision = world.caller().decide("new")
    if good:
        allowed(decision, "eligible_new_attempt", "record_intent")
    else:
        stopped(decision, "stopped_missing_authority_or_proof", "merge")
    assert world.counts() == (0, 0) and world.live() == world.facts.l0


MERGE_EDITS = {
    "pull_request_not_merged": ({"merge.readback.merged": False}, "stopped_missing_authority_or_proof"),
    "readback_names_another_merge": ({"merge.readback.merge_commit": NEWER}, "stopped_missing_authority_or_proof"),
    "readback_shows_another_head": ({"merge.readback.head": NEWER}, "stopped_stale_head"),
    "another_pull_request": ({"merge.readback.pull_request": 18}, "stopped_missing_authority_or_proof"),
    "merged_on_another_branch": ({"merge.readback.base_branch": "release"}, "stopped_missing_authority_or_proof"),
    "merged_tree_differs": ({"merge.tree": NEWER}, "stopped_missing_authority_or_proof"),
    "three_parents": ({"merge.parents": lambda parents: parents + [NEWER]}, "stopped_missing_authority_or_proof"),
}


@pytest.mark.parametrize("case", sorted(MERGE_EDITS))
def test_merge_readback_must_match_the_reviewed_change(case):
    changes, code = MERGE_EDITS[case]
    stopped(run(edit(build("new"), changes)), code, "merge")


def test_rebase_is_not_a_supported_merge_kind():
    stopped(run(edit(build("new"), {"merge.kind": "rebase"})), "refused_invalid_input", "shape")


# --- finding 2: the review is the protected delivery's own record, never silently filtered ---

AMBIGUOUS_REVIEW = {
    "wrong_head_check_beside_the_right_one": {"review.check.head": NEWER},
    "verdict_on_another_head": {"review.verdicts.1.head": NEWER},
    "a_third_verdict": {"review.verdicts": lambda v: v + [{**v[0], "reference": "verdict-3", "lens": "third", "reviewer": "reviewer-c"}]},
    "the_same_lens_twice": {"review.verdicts.1.lens": "correctness"},
    "the_same_verdict_reference_twice": {"review.verdicts.1.reference": "verdict-1"},
    "the_check_reuses_the_delivery_reference": {"review.check.reference": "delivery-7"},
    "delivery_for_another_repository": {"review.delivery.repository": "acme/other-site"},
    "delivery_for_another_base_branch": {"review.delivery.base_branch": "release"},
}
LACKING_REVIEW = {
    "check_failed": {"review.check.conclusion": "failure"},
    "another_check_name": {"review.check.name": "lint"},
    "one_lens_only": {"review.verdicts": lambda v: v[:1]},
    "no_verdicts": {"review.verdicts": []},
    "a_lens_did_not_approve": {"review.verdicts.1.verdict": "reject"},
    "implementer_reviewed_own_change": {"review.verdicts.0.reviewer": "implementer-bot"},
    "delivery_for_another_pull_request": {"review.delivery.pull_request": 18, "delivery_approval.pull_request": 18},
}


@pytest.mark.parametrize("case", sorted(AMBIGUOUS_REVIEW))
def test_mixed_or_ambiguous_review_evidence_refuses_whole(case):
    for stage in ("new", "intent", "verified"):
        stopped(run(edit(build(stage), AMBIGUOUS_REVIEW[case])), "refused_unbound_input", "review")


@pytest.mark.parametrize("case", sorted(LACKING_REVIEW))
def test_review_without_the_exact_fence_evidence_stops(case):
    code = "stopped_missing_authority_or_proof"
    for stage in ("new", "intent", "verified"):
        stopped(run(edit(build(stage), LACKING_REVIEW[case])), code, "review" if "pull_request" not in case else "merge")


def test_exactly_the_fence_count_of_distinct_lenses_is_enough():
    allowed(run(build("new")), "eligible_new_attempt", "record_intent")
    assert len(build("new")["review"]["verdicts"]) == _mod().LENS_COUNT == 2
    for field_name in ("reference", "lens", "reviewer", "head", "verdict"):
        stopped(run(edit(build("new"), {f"review.verdicts.0.{field_name}": DROP})), "refused_invalid_input", "shape")
    for field_name in ("delivery", "check", "verdicts", "implementer"):
        stopped(run(edit(build("new"), {f"review.{field_name}": DROP})), "refused_invalid_input", "shape")


# --- finding 3: the live move needs the exact fast-forward and the scoped permission, from the caller ---


def test_live_move_refuses_an_old_head_that_is_not_an_ancestor(tmp_path):
    world = World(tmp_path, live="diverged")
    assert not is_ancestor(world.repo, world.facts.l0, world.facts.merge)
    decision = world.caller().decide("new")
    stopped(decision, "stopped_missing_authority_or_proof", "live")
    assert world.live() == world.commits["diverged"] and world.counts() == (0, 0)
    caller = world.caller()
    caller.record_intent()
    stopped(caller.decide("reconcile"), "stopped_missing_authority_or_proof", "live")
    assert world.counts() == (0, 0)


AUTHORITY_CASES = {
    "permission_missing": ({"permission": None}, "permission"),
    "fast_forward_missing": ({"fast_forward": None}, "fast_forward"),
    "permission_for_another_ref": ({"permission.ref": "refs/heads/main"}, "live"),
    "permission_for_another_repository": ({"permission.repository": "acme/other-site"}, "live"),
    "fast_forward_from_another_old_head": ({"fast_forward.old": STALE}, "live"),
    "fast_forward_to_another_head": ({"fast_forward.new": NEWER}, "live"),
    "ancestor_is_false": ({"fast_forward.ancestor": False}, "live"),
}


@pytest.mark.parametrize("case", sorted(AUTHORITY_CASES))
def test_live_move_needs_scoped_permission_and_fast_forward_evidence(case):
    changes, step = AUTHORITY_CASES[case]
    for stage in ("new", "intent"):
        stopped(run(edit(build(stage), changes)), "stopped_missing_authority_or_proof", step)


@pytest.mark.parametrize("actions", [["move_live"], ["publish"], [], ["move_live", "move_live"]])
@pytest.mark.parametrize("trigger", ["separate", "branch"])
def test_approval_must_name_the_move_and_the_publication_in_both_trigger_modes(trigger, actions):
    receipt = edit(build("new", trigger=trigger), {"approval.actions": actions})
    stopped(run(receipt), "stopped_missing_authority_or_proof", "approval")


def test_approval_that_expects_the_merge_already_live_or_served_is_stale():
    for field_name in ("expected_live", "expected_served"):
        stopped(run(edit(build("new"), {f"approval.{field_name}": FACTS.merge})), "stopped_stale_head", "approval")


# --- finding 4: the durable intent pins the approval, the old heads, the trigger and the operation ---

PINNED = {
    "substituted_approval_reference": {"approval.decision": "approval-99"},
    "substituted_approval_version": {"approval.version": "v2"},
    "trigger_switched_to_branch": {"approval.trigger": "branch"},
    "other_old_live_head": {"approval.expected_live": STALE},
    "other_old_served_head": {"approval.expected_served": STALE},
    "other_operation_scope": {"approval.operation": "op-2"},
}


@pytest.mark.parametrize("case", sorted(PINNED))
def test_recorded_intent_pins_the_approval_that_enabled_it(case):
    for stage in ("intent", "moved", "dispatched", "published"):
        decision = run(edit(build(stage), PINNED[case]))
        stopped(decision, "stopped_missing_authority_or_proof", "approval")
        assert decision.evidence["conflicting"]


def test_recorded_trigger_switch_from_branch_to_separate_is_refused_too():
    stopped(run(edit(build("intent", trigger="branch"), {"approval.trigger": "separate"})), "stopped_missing_authority_or_proof", "approval")


ENTRY_REFUSED = {
    "entry_for_another_target": ({"log.0.target": "https://preview.example.net"}, "refused_unbound_input", "log"),
    "entry_names_another_operation": ({"log.0.operation": "op-2"}, "refused_unbound_input", "target"),
    "duplicate_entries_for_one_attempt": ({"log": lambda log: log + [copy.deepcopy(log[0])]}, "refused_ordering", "log"),
    "operation_id_reused_by_another_attempt": ({"log": lambda log: log + [another_attempt_entry()]}, "refused_ordering", "log"),
    "another_attempt_is_still_recorded": ({"log": lambda log: log + [another_attempt_entry(
        state="recorded", proof=None, operation="op-77")]}, "refused_ordering", "log"),
    "issued_steps_out_of_order": ({"log.0.issued": ["publish"]}, "refused_ordering", "log"),
    "issued_steps_twice": ({"log.0.issued": ["move_live", "move_live"]}, "refused_ordering", "log"),
    "branch_trigger_with_a_publish_call": ({"log.0.trigger": "branch", "approval.trigger": "branch",
                                            "log.0.issued": ["move_live", "publish"]}, "refused_ordering", "log"),
    "verified_entry_without_proof": ({"log.0.state": "verified"}, "refused_invalid_input", "shape"),
    "recorded_entry_with_a_proof": ({"log.0.proof": lambda _: build_repeat()["log"][0]["proof"]}, "refused_invalid_input", "shape"),
}


@pytest.mark.parametrize("case", sorted(ENTRY_REFUSED))
def test_log_hygiene_refuses_substituted_duplicate_or_reused_entries(case):
    changes, code, step = ENTRY_REFUSED[case]
    stopped(run(edit(build("dispatched"), changes)), code, step)


def test_new_attempt_cannot_reuse_a_recorded_operation_id_or_find_its_own_entry():
    taken = edit(build("new"), {"log": [another_attempt_entry()]})
    stopped(run(taken), "refused_ordering", "log")
    own = edit(build("new"), {"log": [build("intent")["log"][0]]})
    stopped(run(own), "refused_ordering", "log")
    stopped(run(edit(build("new"), {"operation": operation_record(FACTS, "absent")})), "refused_ordering", "log")


def test_log_state_must_match_the_request():
    stopped(run(edit(build("verified"), {"request": "repeat"})), "refused_ordering", "log")
    repeat = edit(build_repeat(), {"request": "reconcile"})
    stopped(run(repeat), "refused_ordering", "log")
    stopped(run(edit(build("intent"), {"log": []})), "refused_ordering", "log")


def test_an_issued_move_is_not_a_confirmed_move_until_the_confirmation_is_recorded_in_the_attempt():
    receipt = edit(build("moved"), {"log.0.move": None})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    assert "lookup" in decision.evidence and decision.evidence["missing"] == ["move"]
    incoming = {**obs(FACTS, 52, "live-ref-update-record"), "changed_at": T(48), "old": FACTS.l0, "new": FACTS.merge, **MOVE_SOURCE}
    confirmed = edit(receipt, {"move": incoming})
    stopped(run(confirmed), "stopped_missing_authority_or_proof", "move")
    allowed(run(edit(confirmed, {"log.0.move": recorded(incoming)})), "publish_eligible", "publish")
    wrong = edit(receipt, {"move": {**obs(FACTS, 52, "live-ref-update-record"), "changed_at": T(48), "old": STALE, "new": FACTS.merge, **MOVE_SOURCE}})
    stopped(run(wrong), "stopped_stale_head", "move")
    for bad in ({"log.0.move.old": STALE}, {"log.0.move.new": NEWER}):
        stopped(run(edit(build("moved"), bad)), "stopped_stale_head", "move")


def test_a_snapshot_showing_live_at_the_merge_does_not_enable_publication():
    unexplained = edit(build("intent"), {"live.head": FACTS.merge})
    decision = run(unexplained)
    stopped(decision, "stopped_missing_authority_or_proof", "live")
    assert decision.evidence["conflicting"] == ["live"] and "lookup" in decision.evidence
    no_issue = edit(build("moved"), {"log.0.issued": [], "log.0.move": None})
    stopped(run(no_issue), "stopped_missing_authority_or_proof", "live")


def test_issued_move_with_live_still_at_the_old_head_is_not_repeated():
    receipt = edit(build("moved"), {"live.head": FACTS.l0, "log.0.move": None})
    stopped(run(receipt), "stopped_stale_head", "live")


def test_live_at_a_third_head_is_stale():
    stopped(run(edit(build("moved"), {"live.head": NEWER})), "stopped_stale_head", "live")
    stopped(run(edit(build("intent"), {"live.head": NEWER})), "stopped_stale_head", "live")


# --- finding 5: the whole state and timeline are judged before either write-eligible outcome ---


def test_absence_lookup_older_than_the_approval_cannot_enable_a_move():
    for stage in ("intent", "moved"):
        stopped(run(edit(build(stage), {"operation.at": T(5)})), "refused_ordering", "timestamps")
    stopped(run(edit(build("intent"), {"operation.at": T(35)})), "refused_ordering", "timestamps")


def test_absent_operation_carrying_a_completed_result_cannot_enable_a_move():
    for stage in ("intent", "moved"):
        decision = run(edit(build(stage), {"operation.result": result_record(FACTS)}))
        stopped(decision, "stopped_publication", "publication")
    stopped(run(edit(build("published"), {"operation.result": None})), "stopped_publication", "publication")


def test_audit_before_a_proven_publication_enables_neither_move_nor_dispatch():
    for stage in ("intent", "moved", "dispatched"):
        stopped(run(edit(build(stage), {"audit": audit_record(FACTS)})), "refused_ordering", "audit")


def test_dispatch_needs_current_main():
    moved = build("moved")
    allowed(run(moved), "publish_eligible", "publish")
    stopped(run(edit(moved, {"main": None})), "stopped_missing_authority_or_proof", "main")
    stopped(run(edit(moved, {"main": main_record(FACTS, 80, NEWER)})), "stopped_stale_head", "main")
    no_quality = edit(moved, {"main.quality": {"name": "quality", "head": FACTS.merge, "conclusion": "failure"}})
    stopped(run(no_quality), "stopped_missing_authority_or_proof", "main")
    stopped(run(edit(moved, {"main.quality": None})), "stopped_missing_authority_or_proof", "main")


def test_the_move_needs_current_main_too():
    intent = build("intent")
    stopped(run(edit(intent, {"main": None})), "stopped_missing_authority_or_proof", "main")
    stopped(run(edit(intent, {"main": main_record(FACTS, 80, NEWER)})), "stopped_stale_head", "main")


def test_finished_audit_needs_reads_not_older_than_the_publication():
    verified = build("verified")
    allowed(run(verified), "verified", "store_proof")
    for name in ("served", "operation"):
        stopped(run(edit(verified, {f"{name}.at": T(65)})), "refused_ordering", "timestamps")
    for name in ("live", "main"):
        allowed(run(edit(verified, {f"{name}.at": T(65)})), "verified", "store_proof")


def test_every_observation_must_follow_the_steps_before_it():
    verified = build("verified")
    ordered = {
        "review_after_merge": {"review.at": T(25)}, "merge_after_approval": {"merge.at": T(35)},
        "approval_after_the_intent": {"approval.at": T(46)}, "intent_before_the_approval": {"log.0.at": T(25)},
        "move_before_the_intent": {"log.0.move.at": T(44)}, "publication_before_the_move": {"operation.result.started": T(49)},
        "publication_ends_before_it_starts": {"operation.result.finished": T(59)},
        "audit_window_before_the_opening_readback": {"audit.batch.start": T(80)},
        "audit_window_ends_before_it_starts": {"audit.batch.end": T(89)},
        "closing_readback_before_the_window_ends": {"audit.after.at": T(99)},
    }
    for name, changes in ordered.items():
        decision = run(edit(verified, changes))
        assert decision.code == "refused_ordering" and not decision.allowed, name


def test_permission_and_fast_forward_evidence_may_be_read_again_after_the_intent_but_not_before_the_approval():
    intent = build("intent")
    allowed(run(intent), "move_live_eligible", "move_live")
    before_the_approval = {
        "permission_before_the_approval": {"permission.at": T(29)}, "fast_forward_before_the_approval": {"fast_forward.at": T(29)},
        "publish_permission_before_the_approval": {"publish_permission.at": T(29)}, "publisher_before_the_approval": {"publisher.at": T(29)},
    }
    for name, changes in before_the_approval.items():
        decision = run(edit(intent, changes))
        assert decision.code == "refused_ordering" and not decision.allowed, name
    after_the_intent = {
        "permission_after_the_intent": {"permission.at": T(46)}, "fast_forward_after_the_intent": {"fast_forward.at": T(46)},
        "publish_permission_after_the_intent": {"publish_permission.at": T(46)}, "publisher_after_the_intent": {"publisher.at": T(46)},
    }
    for name, changes in after_the_intent.items():
        allowed(run(edit(intent, changes)), "move_live_eligible", "move_live")


def test_recovery_of_an_already_published_attempt_stays_read_only():
    published = edit(build("published"), {"main": None})
    allowed(run(published), "await_page_results", "run_page_checks")
    newer_main = edit(build("published"), {"main": main_record(FACTS, 80, NEWER)})
    allowed(run(newer_main), "await_page_results", "run_page_checks")
    branch = edit(build("moved", trigger="branch"), {"main": None})
    allowed(run(branch), "await_publication", "observe_publication")


def test_an_issued_publication_is_not_dispatched_again_and_an_unissued_one_is_not_adopted():
    stopped(run(edit(build("dispatched"), {"operation.state": "absent"})), "stopped_publication", "publication")
    moved = build("moved")
    allowed(run(moved), "publish_eligible", "publish")
    for changes in ({"operation.state": "running"}, {"operation.state": "succeeded", "operation.result": result_record(FACTS)}):
        stopped(run(edit(moved, changes)), "stopped_publication", "publication")


def test_a_publish_call_that_never_reached_the_publisher_is_not_dispatched_again(tmp_path):
    world, caller = run_to_publication(tmp_path)
    allowed(caller.decide("reconcile"), "publish_eligible", "publish")
    caller.log.update(world.facts.key, issued=["move_live", "publish"])
    for _ in range(2):
        stopped(caller.decide("reconcile"), "stopped_publication", "publication")
        assert world.counts() == (1, 0) and world.live() == world.facts.merge and world.tally() == (1, 0, 0)


# --- finding 6: a repeat needs current evidence and a complete original proof ---

REPEAT_STOPS = {
    "main_missing": ({"main": None}, "stopped_missing_authority_or_proof"),
    "live_missing": ({"live": None}, "stopped_missing_authority_or_proof"),
    "served_missing": ({"served": None}, "stopped_missing_authority_or_proof"),
    "operation_missing": ({"operation": None}, "stopped_missing_authority_or_proof"),
    "main_divergent": ({"main.head": NEWER, "main.quality.head": NEWER}, "stopped_stale_head"),
    "live_divergent": ({"live.head": NEWER}, "stopped_stale_head"),
    "served_divergent": ({"served.heads": [NEWER]}, "stopped_stale_head"),
    "served_two_heads": ({"served.heads": [FACTS.merge, NEWER]}, "stopped_stale_head"),
    "served_other_deployment": ({"served.deployment": "deploy-other"}, "stopped_stale_head"),
    "publisher_result_for_a_preview_target": ({"operation.result.target": "https://preview.example.net"}, "stopped_publication"),
    "publisher_no_longer_succeeded": ({"operation.state": "running", "operation.result": None}, "stopped_publication"),
    "publisher_other_deployment": ({"operation.result.deployment": "deploy-other"}, "stopped_publication"),
    "publisher_other_head": ({"operation.result.source_head": NEWER}, "stopped_publication"),
    "live_read_older_than_the_proof": ({"live.at": T(100)}, "stopped_missing_authority_or_proof"),
    "main_read_equal_to_verification": ({"main.at": T(110)}, "stopped_missing_authority_or_proof"),
}


@pytest.mark.parametrize("case", sorted(REPEAT_STOPS))
def test_repeat_needs_current_readbacks_that_still_show_the_verified_merge(case):
    changes, code = REPEAT_STOPS[case]
    stopped(run(edit(build_repeat(), changes)), code)


PROOF_BROKEN = {
    "one_page_only": {"log.0.proof.rows": lambda rows: rows[:1]},
    "page_repeated": {"log.0.proof.rows.1.page": "/", "log.0.proof.rows.1.form_factor": "desktop"},
    "one_raw_report_twice": {"log.0.proof.rows.1.report": hashlib.sha256(lighthouse_report(FACTS, "/", "desktop", 91)).hexdigest()},
    "live_and_served_equal_but_not_the_merge": {"log.0.proof.live": STALE, "log.0.proof.served": STALE},
    "stored_served_is_not_the_merge": {"log.0.proof.served": STALE},
    "stored_proof_for_another_attempt": {"log.0.proof.attempt": "acme/raphael-site|https://raphael.agentsbridge.net|" + NEWER},
    "stored_proof_for_another_operation": {"log.0.proof.operation": "op-2"},
    "stored_proof_for_a_preview_target": {"log.0.proof.target": "https://preview.example.net"},
    "stored_proof_for_another_merge": {"log.0.proof.merge": NEWER},
    "no_steps_issued": {"log.0.issued": []},
    "only_the_move_issued_for_a_separate_trigger": {"log.0.issued": ["move_live"]},
    "one_lens_verdict": {"log.0.proof.review.verdicts": lambda v: v[:1]},
    "approval_version_differs_from_the_intent": {"log.0.proof.approval.version": "v9"},
}


@pytest.mark.parametrize("case", sorted(PROOF_BROKEN))
def test_repeat_refuses_an_incomplete_or_inconsistent_original_proof(case):
    stopped(run(edit(build_repeat(), PROOF_BROKEN[case])), "stopped_missing_authority_or_proof", "proof")


def test_repeat_refuses_a_proof_whose_times_are_impossible():
    for changes in ({"log.0.proof.verified_at": T(95)}, {"log.0.proof.published_at": T(95)}, {"log.0.proof.audit.end": T(80)}):
        stopped(run(edit(build_repeat(), changes)), "refused_ordering", "proof")


def test_repeat_refuses_supplied_evidence_that_conflicts_with_the_proof():
    base = build_repeat()
    other_audit = audit_record(FACTS, 85)
    other_audit["pages"][0]["report"] = digest(0x7777)
    conflicts = {
        "audit": other_audit, "review": {**review_record(FACTS), "check": {**review_record(FACTS)["check"], "reference": "check-other"}},
        "approval": {**approval_record(FACTS), "version": "v9"}, "merge": {**merge_record(FACTS), "kind": "squash"},
    }
    for name, record in conflicts.items():
        decision = run(edit(base, {name: record, "main.at": T(200)}))
        stopped(decision, "refused_unbound_input", "evidence_set")
        assert decision.evidence["conflicting"] == [name]
    same = run(edit(base, {"audit": audit_record(FACTS, 85)}))
    stopped(same, "refused_unbound_input", "evidence_set")


def test_a_valid_repeat_returns_a_copy_of_the_original_proof_and_asks_for_no_write():
    receipt = build_repeat()
    stored = receipt["log"][0]["proof"]
    decision = run(receipt)
    allowed(decision, "already_verified")
    assert decision.proof == stored and decision.proof is not stored and decision.action == "none"
    decision.proof["rows"].clear()
    assert len(receipt["log"][0]["proof"]["rows"]) == 10
    for trigger in ("separate", "branch"):
        allowed(run(build_repeat(trigger=trigger)), "already_verified")


# --- finding 7: ten distinct page runs, each bound to its own report, navigation, form factor and versions ---

ROW_FAILS = {
    "one_report_for_two_rows": lambda rows: rows[1].update(report=rows[0]["report"]),
    "other_lighthouse_version": lambda rows: rows[2].update(lighthouse="11.0.0"),
    "other_browser": lambda rows: rows[3].update(browser="Chrome/100.0"),
    "navigation_failed": lambda rows: rows[4].update(outcome="failure"),
    "status_not_200": lambda rows: rows[5].update(status=503),
    "final_url_is_another_origin": lambda rows: rows[6].update(final_url="https://example.net/contact/"),
    "requested_url_is_another_page": lambda rows: rows[7].update(requested_url=ORIGIN + "/"),
    "measured_in_another_form_factor": lambda rows: rows[8].update(measured="mobile"),
    "run_before_the_window": lambda rows: rows[9].update(at=T(87)),
    "run_after_the_window": lambda rows: rows[9].update(at=T(101)),
    "other_deployment": lambda rows: rows[0].update(deployment="deploy-other"),
    "other_build": lambda rows: rows[0].update(build="build-other"),
    "other_head": lambda rows: rows[0].update(head=NEWER),
    "performance_99": lambda rows: rows[0]["scores"].update(performance=0.99),
    "accessibility_missing": lambda rows: rows[1]["scores"].pop("accessibility"),
    "best_practices_null": lambda rows: rows[1]["scores"].update(**{"best-practices": None}),
    "seo_zero": lambda rows: rows[1]["scores"].update(seo=0),
    "ten_rows_for_nine_labels": lambda rows: rows[9].update(page="/", form_factor="desktop"),
}


@pytest.mark.parametrize("case", sorted(ROW_FAILS))
def test_each_row_is_bound_to_its_own_run(case):
    receipt = build("verified")
    ROW_FAILS[case](receipt["audit"]["pages"])
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    assert any(not row["pass"] for row in decision.evidence["rows"]) or decision.evidence["gaps"] or decision.evidence["duplicated_reports"]


def test_ten_distinct_passing_rows_verify_and_float_one_counts_as_100():
    receipt = build("verified")
    for row in receipt["audit"]["pages"]:
        row["scores"] = {name: 1.0 for name in CATEGORIES}
    allowed(run(receipt), "verified", "store_proof")
    assert len({row["report"] for row in receipt["audit"]["pages"]}) == 10


def test_rows_must_carry_their_attempt_and_source():
    for key in ("attempt", "source", "at", "outcome", "report", "lighthouse", "browser", "deployment", "build", "head", "measured"):
        stopped(run(edit(build("verified"), {f"audit.pages.0.{key}": DROP})), "refused_invalid_input", "shape")
    stopped(run(edit(build("verified"), {"audit.pages.3.attempt": "acme/raphael-site|" + ORIGIN + "|" + NEWER})), "refused_unbound_input", "target")


# --- finding 8: stops and proofs keep the evidence needed to understand and replay them ---


def test_missing_served_head_keeps_the_known_expected_and_observed_references():
    decision = run(edit(build("intent"), {"served": None}))
    stopped(decision, "stopped_missing_authority_or_proof", "served")
    evidence = decision.evidence
    assert evidence["expected"] == {"head": FACTS.head, "merge": FACTS.merge, "main": FACTS.merge, "live": FACTS.l0, "served": [FACTS.s0]}
    assert evidence["observed"] == {"main": FACTS.merge, "live": FACTS.l0, "served": "unknown"}
    assert evidence["missing"] == ["served"] and evidence["unread"] == {"served": "no readback was supplied"}
    assert evidence["key"] == FACTS.key and evidence["approval"] == {"reference": "approval-42", "version": "v1"}
    assert evidence["next"] and evidence["at"] == max(evidence["times"].values()) or evidence["at"]


def test_stale_stops_carry_expected_and_observed_heads():
    decision = run(edit(build("new"), {"live.head": STALE}))
    stopped(decision, "stopped_stale_head", "live")
    assert decision.evidence["expected"]["live"] == FACTS.l0 and decision.evidence["observed"]["live"] == STALE
    assert decision.evidence["observed"]["main"] == FACTS.merge and decision.evidence["observed"]["served"] == [FACTS.s0]
    decision = run(edit(build("published"), {"served.heads": [NEWER]}))
    stopped(decision, "stopped_publication", "readback")
    assert decision.evidence["expected"]["served"] == [FACTS.merge] and decision.evidence["observed"]["served"] == [NEWER]
    assert decision.evidence["deployment"] == DEPLOY and decision.evidence["build"] == BUILD


STAGE_EXPECTS = {
    "new": (FACTS.l0, [FACTS.s0]), "intent": (FACTS.l0, [FACTS.s0]), "moved": (FACTS.merge, [FACTS.s0]),
    "dispatched": (FACTS.merge, [FACTS.s0]), "published": (FACTS.merge, [FACTS.merge]), "verified": (FACTS.merge, [FACTS.merge]),
}


@pytest.mark.parametrize("stage", sorted(STAGE_EXPECTS))
def test_a_stale_stop_expects_the_heads_its_own_stage_has_already_reached(stage):
    decision = run(edit(build(stage), {"merge.readback.head": NEWER}))
    stopped(decision, "stopped_stale_head", "merge")
    assert (decision.evidence["expected"]["live"], decision.evidence["expected"]["served"]) == STAGE_EXPECTS[stage]


def test_publication_stops_carry_the_operation_target_and_known_deployment():
    decision = run(edit(build("dispatched"), {"operation.state": "failed"}))
    stopped(decision, "stopped_publication", "publication")
    assert (decision.evidence["operation"], decision.evidence["target"], decision.evidence["provider_state"]) == (OPERATION, ORIGIN, "failed")
    assert decision.evidence["readback"] == {"source": "publisher", "at": T(80)} and decision.evidence["outcome"] == "failed"
    done = run(edit(build("published"), {"served.deployment": "deploy-other"}))
    stopped(done, "stopped_publication", "readback")
    assert (done.evidence["deployment"], done.evidence["build"], done.evidence["result_target"]) == (DEPLOY, BUILD, ORIGIN)


def test_missing_seo_score_keeps_the_report_and_the_proven_deployment():
    receipt = build("verified")
    victim = receipt["audit"]["pages"][5]
    del victim["scores"]["seo"]
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    row = decision.evidence["rows"][5]
    assert row["failed"] == {"seo": None} and row["report"] == victim["report"] and not row["pass"]
    assert (row["page"], row["form_factor"]) == (victim["page"], victim["form_factor"])
    assert decision.evidence["deployment"] == DEPLOY and decision.evidence["build"] == BUILD
    assert len(decision.evidence["rows"]) == 10 and sum(row["pass"] for row in decision.evidence["rows"]) == 9


def test_verified_proof_holds_immutable_references_not_a_count():
    decision = run(build("verified"))
    proof = decision.proof
    assert proof["approval"] == {"reference": "approval-42", "version": "v1"}
    assert proof["review"] == {"delivery": "delivery-7", "check": "check-run-1", "verdicts": ["verdict-1", "verdict-2"]}
    assert proof["change"] == {"pull_request": 17, "kind": "merge_commit", "tree": FACTS.tree}
    audit = proof["audit"]
    assert (audit["start"], audit["end"], audit["lighthouse"], audit["browser"]) == (T(90), T(100), "12.2.0", "Chrome/126.0")
    assert {name: audit[name]["at"] for name in ("before", "after", "live")} == {"before": T(85), "after": T(110), "live": T(110)}
    assert audit["live"]["ref"] == LIVE_REF and audit["after"]["origin"] == ORIGIN
    assert [(row["page"], row["form_factor"]) for row in proof["rows"]] == LABELS
    assert len({row["report"] for row in proof["rows"]}) == 10 and "pages" not in proof
    assert all(row["final_url"] and row["status"] == 200 and row["build"] == BUILD for row in proof["rows"])
    assert (proof["head"], proof["merge"], proof["operation"], proof["target"]) == (FACTS.head, FACTS.merge, OPERATION, ORIGIN)
    assert (proof["published_at"], proof["verified_at"]) == (T(70), T(110))
    assert proof["actor"] == PUBLISHER_ACTOR and proof["authority"] == authority_pin(FACTS)
    assert decision.evidence["key"] == FACTS.key and decision.evidence["approval"] == proof["approval"]


def test_every_decision_names_its_attempt_and_approval():
    for stage in ("new", "intent", "moved", "dispatched", "published", "verified"):
        decision = run(build(stage))
        assert decision.evidence["key"] == FACTS.key and decision.evidence["approval"]["reference"] == "approval-42"
        assert set(decision.evidence["sources"]) >= {"approval", "review", "merge"}
    assert run(build_repeat()).evidence["approval"] == {"reference": "approval-42", "version": "v1"}


# --- finding 9: inputs are plain data or they are refused; one sweep walks every position of valid receipts ---


class Boom(Exception):
    """Raised by a hostile object the validator must never call a method of."""


def _boom(self, *args, **kwargs):
    raise Boom(type(self).__name__ + " was used")


class BadStr(str):
    __eq__ = __ne__ = __hash__ = __str__ = __repr__ = __format__ = __len__ = __contains__ = __iter__ = __getitem__ = _boom
    lower = upper = strip = encode = split = startswith = endswith = replace = join = _boom


class BadDict(dict):
    __eq__ = __ne__ = __iter__ = __len__ = __getitem__ = __contains__ = __repr__ = _boom
    get = keys = items = values = copy = _boom


class BadList(list):
    __eq__ = __ne__ = __iter__ = __len__ = __getitem__ = __contains__ = __repr__ = _boom


class BadKey(str):
    """A str subclass used as a dict key: once armed, any hash, compare, format or repr of it raises."""

    armed = False

    def _use(self) -> None:
        if BadKey.armed:
            raise Boom("BadKey was used")

    def __hash__(self):
        self._use()
        return str.__hash__(self)

    def __eq__(self, other):
        self._use()
        return str.__eq__(self, other)

    def __ne__(self, other):
        self._use()
        return str.__ne__(self, other)

    def __str__(self):
        self._use()
        return str.__str__(self)

    def __repr__(self):
        self._use()
        return str.__repr__(self)

    def __format__(self, spec):
        self._use()
        return str.__format__(self, spec)


HEX = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
ARABIC_INDIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def hostile_values(original: object, path: tuple) -> list:
    """(label, candidate, must_refuse) for one position; must_refuse marks a value no schema accepts there."""
    kind, score = type(original), len(path) > 1 and path[-2] == "scores"
    row_report = path[-1] == "report" and ("pages" in path or "rows" in path)
    out = [
        ("None", None, "blocked" if row_report else kind in (str, int, bool, list) and not score), ("True", True, True), ("zero", 0, not (kind is int and score)),
        ("minus one", -1, True), ("huge int", 10**30, True), ("float", 1.5, True), ("NaN", math.nan, True),
        ("infinity", math.inf, True), ("empty text", "", True), ("space", " ", True), ("embedded NUL", "ab\x00cd", True),
        ("trailing newline", "ab\n", True), ("multibyte text", "café 日本", True),
        ("Arabic-Indic digits", "٢٠٢٦", True), ("bytes", b"ab", True), ("tuple", ("ab",), True),
        ("set", {"ab"}, True), ("str subclass", BadStr("ab"), True), ("dict subclass", BadDict(), True),
        ("list subclass", BadList(), True),
    ]
    if kind is str:
        out += [("trailing newline kept", original + "\n", True), ("leading space", " " + original, True)]
    if kind is str and HEX.fullmatch(original):
        out += [("upper-case hex", original.upper(), True), ("one hex digit short", original[:-1], True),
                ("one hex digit long", original + "0", True)]
        out += [("all-zero head", "0" * 40, True)] if len(original) == 40 else []
    if kind is str and STAMP.fullmatch(original):
        out += [("year zero", "0000" + original[4:], True), ("Arabic-Indic digits in a time", original.translate(ARABIC_INDIC), True),
                ("no Z", original[:-1], True), ("February 30", original[:5] + "02-30" + original[10:], True)]
    if original == REPO:
        out += [("repository ./..", "./..", True), ("repository acme/..", "acme/..", True)]
    return [(label, value, must) for label, value, must in out if not (type(value) is kind and value == original)]


def container_values(node: object, path: tuple) -> list:
    if type(node) is dict:
        # A category absent from scores is a page failure the page gate reports ("blocked"), not malformed input.
        missing = "blocked" if path[-1] == "scores" else True
        out = [("unknown extra key", {**node, "unknown_extra_key": 1}, True), ("dict subclass, same content", BadDict(node), True)]
        for key in node:
            out.append((f"key {key} missing", {k: v for k, v in node.items() if k != key}, missing))
            out.append((f"key {key} as a str subclass", {(BadKey(k) if k == key else k): v for k, v in node.items()}, True))
        return out
    if type(node) is list:
        return [("list subclass, same content", BadList(node), True), ("tuple, same content", tuple(node), True),
                ("a None item appended", node + [None], True), ("over the item cap", [None] * 201, True)]
    return []


def walk(parent, key, path: tuple):
    node = parent[key]
    yield parent, key, node, path
    if type(node) is dict:
        for inner in list(node):
            yield from walk(node, inner, path + (inner,))
    elif type(node) is list:
        for index in range(len(node)):
            yield from walk(node, index, path + (index,))


def sweep(stage: str, receipt: dict, failures: list) -> int:
    """Every position of the receipt and of the approved target gets every hostile value in turn, then is restored."""
    module, holder, calls = _mod(), {"receipt": receipt, "target": dict(TARGET)}, 0
    for parent, key, node, path in list(walk(holder, "receipt", ("receipt",))) + list(walk(holder, "target", ("target",))):
        codes = ("refused_invalid_input", "refused_unbound_input") if path[0] == "target" else ("refused_invalid_input",)
        for label, value, must_refuse in hostile_values(node, path) + container_values(node, path):
            parent[key], problem = value, None
            BadKey.armed = True
            try:
                decision = module.decide(holder["receipt"], holder["target"])
                if not isinstance(decision, module.Decision):
                    problem = "returned something other than a Decision"
                elif must_refuse == "blocked" and decision.allowed:
                    problem = f"was accepted as {decision.code}"
                elif stage == "repeat" and label == "None" and path[:3] == ("receipt", "operation", "result"):
                    if decision.allowed or decision.code != "stopped_publication" or decision.proof is not None or "historical_proof" not in decision.evidence:
                        problem = f"answered {decision.code} (allowed={decision.allowed}) instead of holding the stored proof as history"
                elif must_refuse is True and (decision.allowed or decision.code not in codes or decision.proof is not None):
                    problem = f"answered {decision.code} (allowed={decision.allowed})"
            except Exception as error:
                problem = f"raised {type(error).__name__}"
            finally:
                BadKey.armed = False
                parent[key] = node
            calls += 1
            if problem:
                failures.append(f"{stage} / {'.'.join(str(part) for part in path)} <- {label}: {problem}")
    return calls


def test_every_leaf_and_container_refuses_hostile_values_without_raising_and_a_repeats_unavailable_result_fact_is_held():
    states = {"new": build("new"), "reconcile (moved)": build("moved"), "reconcile (verified)": build("verified"),
              "reconcile (incoming move)": edit(build("moved"), {"move": incoming_move()}), "repeat": build_repeat()}
    failures, calls = [], 0
    for stage, receipt in states.items():
        before = copy.deepcopy(receipt)
        calls += sweep(stage, receipt, failures)
        assert receipt == before, f"the sweep did not restore {stage}"
        assert run(receipt).allowed, stage
    assert calls > 5000, calls
    assert not failures, f"{len(failures)} of {calls} hostile values were mishandled:\n" + "\n".join(failures[:30])


def test_decide_does_no_io_and_never_mutates_its_arguments(monkeypatch):
    stages = [build(stage) for stage in ("new", "intent", "moved", "dispatched", "published", "verified")] + [build_repeat()]
    stages += [edit(stages[0], {"review.check.conclusion": "failure"}), {"version": 2}, None]
    decide, expected, snapshots = _mod().decide, [run(each) for each in stages], copy.deepcopy(stages)

    def refuse(*args, **kwargs):
        raise AssertionError("decide attempted I/O, a clock read or an environment read")

    class Sealed:
        __getattr__ = __getitem__ = __contains__ = __iter__ = __len__ = refuse

    with monkeypatch.context() as patch:
        for owner, names in (
            (socket, ("socket", "create_connection", "getaddrinfo", "gethostbyname")),
            (subprocess, ("Popen", "run", "call", "check_output")),
            (os, ("system", "popen", "open", "getenv", "putenv", "listdir", "scandir", "stat", "remove", "rename", "write")),
            (builtins, ("open",)),
            (time, ("time", "time_ns", "monotonic", "perf_counter", "sleep", "localtime", "gmtime", "strftime")),
        ):
            for name in names:
                patch.setattr(owner, name, refuse)
        patch.setattr(os, "environ", Sealed())
        results = [decide(each, TARGET) for each in stages]
    assert results == expected and stages == snapshots


def test_decide_is_deterministic_and_repeatable():
    receipt = build("verified")
    first = run(receipt)
    assert [run(receipt) for _ in range(3)] == [first] * 3 and first.allowed


def test_the_module_imports_only_standard_library_modules(monkeypatch):
    name, seen, real_import = "hermes_cli._receipt_import_probe", [], builtins.__import__

    def recording(target, globals=None, locals=None, fromlist=(), level=0):
        if globals is not None and globals.get("__name__") == name:
            seen.append("." * level + target)
        return real_import(target, globals, locals, fromlist, level)

    spec = importlib.util.spec_from_file_location(name, _mod().__file__)
    probe = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, name, probe)
        patch.setattr(builtins, "__import__", recording)
        spec.loader.exec_module(probe)
        decisions = [probe.decide(each, TARGET) for each in (build("new"), build("moved"), build("verified"), build_repeat())]
    assert [decision.allowed for decision in decisions] == [True] * 4
    assert seen and {target.split(".")[0] for target in seen} <= set(sys.stdlib_module_names), seen


# --- the exact malformed inputs of the review, and records stored by the previous version ---


def test_year_zero_non_ascii_digits_and_repository_dot_dot_are_refused():
    arabic = "٢٠٢٦-١٢-٠١T١٠:٠٠:٥٠Z"
    for stage in ("moved", "verified"):
        for stamp in ("0000-12-01T10:00:50Z", arabic, "2026-12-01T10:00:50", "2026-13-01T10:00:50Z", "2026-12-01 10:00:50Z",
                      "2026-02-29T10:00:50Z", "1969-12-31T23:59:59Z", "2026-12-01T24:00:00Z", "2026-12-01T10:00:50Z\n"):
            decision = run(edit(build(stage), {"live.at": stamp}))
            stopped(decision, "refused_invalid_input", "shape")
    for repository in ("./..", "../..", "acme/.", "acme/..", "-acme/site", "acme-/site", "a" * 40 + "/site", "acme/", "/site",
                       "acme/site/extra", "acme/s\x00ite", "acme/site\n", "acme /site", "acmé/site", ""):
        stopped(run(build("new"), {"repository": repository, "origin": ORIGIN}), "refused_invalid_input", "shape")
        stopped(run(edit(build("new"), {"target.repository": repository})), "refused_invalid_input", "shape")
        stopped(run(edit(build("new"), {"review.delivery.repository": repository})), "refused_invalid_input", "shape")
    assert run(build("new"), {"repository": "Acme/Raphael.Site_1", "origin": ORIGIN}).code == "refused_unbound_input"


def with_bad_key(node: dict) -> dict:
    first = next(iter(node))
    return {(BadKey(k) if k == first else k): v for k, v in node.items()}


def test_str_subclass_keys_in_records_and_scores_are_refused_without_being_used():
    for place in ("approval", "review.check", "log.0", "served", "audit.before", "audit.pages.0", "audit.pages.0.scores", "target"):
        receipt = edit(build("verified"), {place: with_bad_key})
        BadKey.armed = True
        try:
            decision = run(receipt)
        finally:
            BadKey.armed = False
        stopped(decision, "refused_invalid_input", "shape")


def test_non_record_inputs_and_hostile_reads_are_refused_not_raised():
    hostile = [None, [], "", "{}", b"{}", 0, 1, 1.5, True, (), {}, set(), object(), BadDict(), BadList(), BadStr("x"), BadKey("x")]
    for value in hostile:
        stopped(_mod().decide(value, TARGET), "refused_invalid_input", "shape")
        stopped(_mod().decide(build("new"), value), "refused_invalid_input", "shape")
        stopped(_mod().decide(edit(build("new"), {"log": [value]}), TARGET), "refused_invalid_input", "shape")


def v1_entry(**over: object) -> dict:
    return {"version": 1, "key": FACTS.key, "state": "recorded", "operation": OPERATION, "issued": [], "proof": None, **over}


def v1_proof() -> dict:
    return {"attempt": FACTS.key, "head": FACTS.head, "merge": FACTS.merge, "live": FACTS.merge, "served": FACTS.merge,
            "deployment": DEPLOY, "build": BUILD, "operation": OPERATION, "pages": 10, "verified_at": T(110)}


def v1_receipt(request: str = "new") -> dict:
    """The shape the first version accepted: publication instead of trigger, checks and reviews lists, a page count."""
    stamp = {"attempt": FACTS.key, "source": "fixture", "at": T(10)}
    verdicts = [{"lens": lens, "reviewer": who, "head": FACTS.head, "verdict": "approve"} for lens, who in (("correctness", "a"), ("safety", "b"))]
    return {
        "version": 1, "request": request, "target": dict(TARGET), "attempt": {"key": FACTS.key, "merge": FACTS.merge}, "log": [],
        "approval": {**stamp, "decision": "approval-42", "actor": "owner", "authenticated": True, "merge": FACTS.merge,
                     "expected_live": FACTS.l0, "expected_served": FACTS.s0, "origin": ORIGIN, "publication": "publisher",
                     "actions": ["move_live", "publish"]},
        "review": {**stamp, "pull_request": 17, "base_branch": "main", "reviewed_base": FACTS.base, "reviewed_tree": FACTS.tree,
                   "head": FACTS.head, "implementer": "implementer-bot",
                   "checks": [{"name": "quality", "head": FACTS.head, "conclusion": "success"}], "reviews": verdicts},
        "merge": {**stamp, "pull_request": 17, "base_branch": "main", "head": FACTS.head, "merge": FACTS.merge,
                  "parents": list(FACTS.parents), "tree": FACTS.tree, "actor": "merger"},
        "main": {**stamp, "head": FACTS.merge, "quality": {"name": "quality", "head": FACTS.merge, "conclusion": "success"}},
        "live": {**stamp, "head": FACTS.l0}, "served": {**stamp, "heads": [FACTS.s0], "deployment": "deploy-0", "build": "build-0"},
        "operation": None, "audit": None,
    }


def test_a_version_one_receipt_or_log_entry_is_refused_cleanly():
    for request in ("new", "reconcile", "repeat"):
        decision = run(v1_receipt(request))
        stopped(decision, "refused_invalid_input", "shape")
        assert "version" in decision.detail or "documented keys" in decision.detail
    stopped(run(edit(build("new"), {"version": 1})), "refused_invalid_input", "shape")
    stopped(run(edit(build("new"), {"version": 3})), "refused_invalid_input", "shape")
    stopped(run(edit(build("new"), {"version": 7})), "refused_invalid_input", "shape")
    stopped(run(edit(build("intent"), {"log": [v1_entry()]})), "refused_invalid_input", "shape")
    stopped(run(edit(build("intent"), {"log.0.version": 1})), "refused_invalid_input", "shape")
    stopped(run(edit(build_repeat(), {"log": [v1_entry(state="verified", proof=v1_proof())]})), "refused_invalid_input", "shape")
    stopped(run(edit(build_repeat(), {"log.0.proof": v1_proof()})), "refused_invalid_input", "shape")
    stopped(run(edit(build("new"), {"approval": v1_receipt()["approval"]})), "refused_invalid_input", "shape")
    stopped(run(edit(build("verified"), {"audit.pages.0.report": "report-desktop-home"})), "refused_invalid_input", "shape")


# --- the two remaining plan cases: unbound input, and overlapping or out-of-order attempts ---

PREVIEW = "https://preview.example.net"
OTHER_KEY = f"{REPO}|{ORIGIN}|{NEWER}"
NOT_THE_WEBSITE = ("mtbitcr/hermes-agent", "mtbitcr/raphael-workspace", "MTBitcr/Hermes-Agent", "MTBITCR/RAPHAEL-WORKSPACE")

UNBOUND = {
    "receipt_names_another_repository": ({"target.repository": "acme/other-site"}, None),
    "receipt_names_a_preview_origin": ({"target.origin": PREVIEW}, None),
    "receipt_names_the_origin_with_a_slash": ({"target.origin": ORIGIN + "/"}, None),
    "attempt_key_for_another_merge": ({"attempt.key": OTHER_KEY}, None),
    "attempt_key_for_another_origin": ({"attempt.key": f"{REPO}|{PREVIEW}|{FACTS.merge}"}, None),
    "attempt_merge_differs_from_the_key": ({"attempt.merge": NEWER}, None),
    "approval_for_another_merge": ({"approval.merge": NEWER}, None),
    "approval_for_another_origin": ({"approval.origin": PREVIEW}, None),
    "merge_record_for_another_merge": ({"merge.merge": NEWER}, None),
    "operation_answered_for_another_operation": ({"operation.operation": "op-2"}, None),
    "log_entry_for_another_target": ({"log.0.target": PREVIEW}, None),
    "approved_target_is_the_http_origin": ({}, {"repository": REPO, "origin": "http://raphael.agentsbridge.net"}),
    "approved_target_is_a_preview_origin": ({}, {"repository": REPO, "origin": PREVIEW}),
    "approved_target_origin_has_a_slash": ({}, {"repository": REPO, "origin": ORIGIN + "/"}),
    "approved_target_origin_in_upper_case": ({}, {"repository": REPO, "origin": ORIGIN.upper()}),
    **{f"approved_target_is_{name.replace('/', '_')}": ({}, {"repository": name, "origin": ORIGIN}) for name in NOT_THE_WEBSITE},
    **{f"{name}_bound_to_another_attempt": ({f"{name}.attempt": OTHER_KEY}, None) for name in (
        "approval", "review", "delivery_approval", "publisher", "merge", "main", "live", "served", "operation", "audit.before",
        "audit.after", "audit.live", "audit.pages.0", "audit.pages.9")},
}


@pytest.mark.parametrize("case", sorted(UNBOUND))
def test_refuse_unbound_input(case):
    changes, target = UNBOUND[case]
    decision = run(edit(build("verified"), changes), target)
    assert decision.code == "refused_unbound_input" and not decision.allowed and decision.proof is None
    assert decision.evidence["step"] in ("target", "log")


def test_unbound_evidence_is_refused_before_anything_is_decided_from_it(tmp_path):
    world = World(tmp_path)
    caller = world.caller()
    caller.record_intent()
    receipt = caller.receipt("reconcile")
    for changes in ({"live.attempt": OTHER_KEY}, {"main.attempt": OTHER_KEY}, {"approval.merge": NEWER}, {"target.origin": PREVIEW}):
        decision = run(edit(receipt, changes))
        stopped(decision, "refused_unbound_input")
        assert world.counts() == (0, 0) and world.live() == world.facts.l0


def advance(caller: Caller, stage: str | None) -> None:
    """Drive a fresh world to a stage using only the fixtures' own writes."""
    if stage is None:
        return
    caller.record_intent()
    if stage == "intent":
        return
    caller.move_live()
    if stage == "moved":
        return
    caller.publish()
    if stage == "published":
        return
    caller.store_proof(caller.decide("reconcile", caller.audit()).proof)


ORDERING = {
    "new_again_after_the_intent_was_recorded": ("intent", "new"),
    "reconcile_before_any_intent": (None, "reconcile"),
    "repeat_before_any_intent": (None, "repeat"),
    "repeat_before_the_attempt_verified": ("published", "repeat"),
    "repeat_after_only_the_intent": ("intent", "repeat"),
    "new_after_the_move": ("moved", "new"),
    "new_after_the_attempt_verified": ("verified", "new"),
    "reconcile_after_the_attempt_verified": ("verified", "reconcile"),
}


@pytest.mark.parametrize("case", sorted(ORDERING))
def test_refuse_overlapping_or_out_of_order_attempt(tmp_path, case):
    stage, request = ORDERING[case]
    world = World(tmp_path)
    caller = world.caller()
    advance(caller, stage)
    counts, live = world.counts(), world.live()
    stopped(caller.decide(request), "refused_ordering", "log")
    assert world.counts() == counts and world.live() == live


OVERLAP = {
    "request_cancel": ({"request": "cancel"}, "request"),
    "request_retry": ({"request": "retry"}, "request"),
    "request_resume": ({"request": "resume"}, "request"),
    "request_in_upper_case": ({"request": "NEW"}, "request"),
    "a_new_attempt_that_carries_a_move": ({"move": {**obs(FACTS, 52, "ref-record"), "changed_at": T(48), "old": FACTS.l0, "new": FACTS.merge, **MOVE_SOURCE}}, "log"),
    "a_new_attempt_that_carries_an_audit": ({"audit": audit_record(FACTS)}, "log"),
    "a_new_attempt_that_carries_an_operation_answer": ({"operation": operation_record(FACTS, "absent")}, "log"),
}


@pytest.mark.parametrize("case", sorted(OVERLAP))
def test_unsupported_or_overlapping_requests_are_refused_by_order(case):
    changes, step = OVERLAP[case]
    stopped(run(edit(build("new"), changes)), "refused_ordering", step)


def test_refusals_add_no_ref_write_and_no_publication(tmp_path):
    world = World(tmp_path)
    caller = world.caller()
    for step in (lambda: caller.record_intent(), lambda: caller.move_live(), lambda: caller.publish()):
        step()
        counts, live = world.counts(), world.live()
        receipt = caller.receipt("reconcile")
        refusals = [
            edit(receipt, {"target.repository": "acme/other-site"}), edit(receipt, {"request": "cancel"}), edit(receipt, {"log": [None]}),
            edit(receipt, {"version": 1}), edit(receipt, {"merge.kind": "rebase"}), edit(receipt, {"approval.merge": NEWER}),
            caller.receipt("new"), caller.receipt("repeat"),
        ]
        for refused in refusals:
            decision = run(refused)
            assert not decision.allowed and decision.code.startswith("refused_"), decision
            assert world.counts() == counts and world.live() == live
        assert caller.decide("reconcile").allowed


# --- round 3, timeline: the ref change and its confirmation are two moments; both confirmation sources are judged ---


def incoming_move(facts: Facts = FACTS, n: int = 52, changed: int = 48, **over: object) -> dict:
    return {**obs(facts, n, "live-ref-update-record"), "changed_at": T(changed), "old": facts.l0, "new": facts.merge, **MOVE_SOURCE, **over}


def shift_times(value: object, seconds: int) -> object:
    """A deep copy with every fixture UTC timestamp moved by a number of seconds (arithmetic on data, no clock)."""
    if isinstance(value, dict):
        return {key: shift_times(inner, seconds) for key, inner in value.items()}
    if isinstance(value, list):
        return [shift_times(inner, seconds) for inner in value]
    if isinstance(value, str) and re.fullmatch(r"2026-12-01T\d\d:\d\d:\d\dZ", value):
        stamp = calendar.timegm(time.strptime(value, "%Y-%m-%dT%H:%M:%SZ")) + seconds
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stamp))
    return value


def earlier_attempt(seconds: int = -1000, **over: object) -> dict:
    """A valid verified entry of an earlier attempt: its own key, operation id and proof, every time moved by `seconds`."""
    other = Facts(merge=sha(0x999), head=sha(0x998), tree=sha(0x997), parents=[FACTS.base, sha(0x998)])
    entry = shift_times(build_repeat(other)["log"][0], seconds)
    entry["operation"] = entry["proof"]["operation"] = entry["move"]["operation"] = entry["proof"]["move"]["operation"] = "op-earlier"
    entry["proof"]["records"]["approval"]["operation"] = "op-earlier"
    return {**entry, **over}


def test_branch_publication_follows_the_ref_change_not_its_confirmation():
    published = build("published", trigger="branch")
    allowed(run(published), "await_page_results", "run_page_checks")
    during_the_job = edit(published, {"log.0.move": move_entry(FACTS, 66, changed=48)})
    allowed(run(during_the_job), "await_page_results", "run_page_checks")
    ordered = {
        "job_started_before_the_ref_changed": move_entry(FACTS, 66, changed=62),
        "ref_changed_before_the_intent": move_entry(FACTS, 50, changed=44),
        "confirmation_observed_before_the_change": move_entry(FACTS, 47, changed=48),
    }
    for name, move in ordered.items():
        decision = run(edit(published, {"log.0.move": move}))
        assert decision.code == "refused_ordering" and not decision.allowed, name


def test_separate_dispatch_needs_the_independent_confirmation_before_it():
    published = build("published")
    allowed(run(published), "await_page_results", "run_page_checks")
    allowed(run(edit(published, {"log.0.move": move_entry(FACTS, 60, changed=48)})), "await_page_results", "run_page_checks")
    for name, move in {"confirmed_after_the_dispatch": move_entry(FACTS, 61, changed=48),
                       "changed_after_the_dispatch": move_entry(FACTS, 70, changed=65)}.items():
        decision = run(edit(published, {"log.0.move": move}))
        assert decision.code == "refused_ordering" and not decision.allowed, name


@pytest.mark.parametrize("stage", ("moved", "dispatched", "published", "verified"))
@pytest.mark.parametrize("trigger", ("separate", "branch"))
def test_reads_that_rely_on_a_confirmation_cannot_be_older_than_it_in_either_trigger_mode(trigger, stage):
    receipt = build(stage, trigger=trigger)
    assert run(receipt).allowed
    decision = run(edit(receipt, {"log.0.move": move_entry(FACTS, 81, changed=48)}))
    assert decision.code == "refused_ordering" and not decision.allowed


def test_branch_publication_after_a_lost_acknowledgement_is_reconciled_and_never_dispatched_again(tmp_path):
    world = World(tmp_path, trigger="branch")
    caller, facts = world.caller(), world.facts
    caller.record_intent()
    caller.move_live(confirm=False)
    assert world.tally() == (1, 1, 1) and world.live() == facts.merge
    caller.__dict__.clear()
    fresh = world.caller()
    lost = fresh.decide("reconcile")
    stopped(lost, "stopped_missing_authority_or_proof", "move")
    assert world.tally() == (1, 1, 1)
    fresh.confirm_move()
    allowed(fresh.decide("reconcile"), "await_page_results", "run_page_checks")
    assert world.tally() == (1, 1, 1)
    decision = fresh.decide("reconcile", fresh.audit())
    allowed(decision, "verified", "store_proof")
    fresh.store_proof(decision.proof)
    allowed(fresh.decide("repeat"), "already_verified")
    assert world.tally() == (1, 1, 1) and world.live() == facts.merge


def test_a_confirmed_move_that_was_never_issued_refuses_before_any_eligibility():
    sources = ({"move": incoming_move()}, {"log.0.move": move_entry(FACTS)}, {"move": incoming_move(), "log.0.move": move_entry(FACTS)})
    for changes in sources:
        for live in (FACTS.l0, FACTS.merge):
            stopped(run(edit(build("intent"), {**changes, "live.head": live})), "refused_ordering", "move")


def test_a_confirmed_move_with_live_still_at_the_old_head_is_unexplained():
    sources = ({"move": incoming_move()}, {"log.0.move": move_entry(FACTS)}, {"move": incoming_move(), "log.0.move": move_entry(FACTS)})
    for changes in sources:
        stopped(run(edit(build("moved"), {**changes, "live.head": FACTS.l0})), "stopped_stale_head", "live")


def test_only_the_recorded_confirmation_keeps_the_lost_response_path_open_whether_or_not_an_agreeing_one_arrives():
    moved = build("moved")
    allowed(run(moved), "publish_eligible", "publish")
    allowed(run(edit(moved, {"move": incoming_move()})), "publish_eligible", "publish")
    stopped(run(edit(moved, {"move": incoming_move(), "log.0.move": None})), "stopped_missing_authority_or_proof", "move")


def test_a_verified_decision_waits_for_the_confirmed_move_to_be_recorded_in_the_entry():
    lost_write = edit(build("verified"), {"move": incoming_move(), "log.0.move": None})
    decision = run(lost_write)
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    assert decision.evidence["missing"] == ["move"] and len(decision.evidence["rows"]) == 10 and not decision.allowed
    allowed(run(edit(lost_write, {"log.0.move": move_entry(FACTS)})), "verified", "store_proof")


def test_conflicting_or_pre_intent_confirmations_are_refused_even_when_the_other_source_is_fine():
    moved = build("moved")
    cases = {
        "durable_before_the_intent_masked_by_a_newer_incoming": ({"move": incoming_move(), "log.0.move": move_entry(FACTS, 44, changed=40)},
                                                                 "refused_ordering", "timestamps"),
        "incoming_before_the_intent": ({"move": incoming_move(n=44, changed=40)}, "refused_ordering", "timestamps"),
        "incoming_for_another_old_head": ({"move": incoming_move(old=STALE)}, "stopped_stale_head", "move"),
        "durable_for_another_new_head": ({"log.0.move.new": NEWER, "move": incoming_move()}, "stopped_stale_head", "move"),
        "the_two_disagree_on_when_the_ref_changed": ({"move": incoming_move(changed=49)}, "refused_ordering", "move"),
    }
    for name, (changes, code, step) in cases.items():
        stopped(run(edit(moved, changes)), code, step)


def test_audit_needs_a_live_observation_at_its_close_that_is_fresh_and_at_the_merge():
    verified = build("verified")
    allowed(run(verified), "verified", "store_proof")
    allowed(run(edit(verified, {"audit.live.at": T(111)})), "verified", "store_proof")
    stopped(run(edit(verified, {"audit.live": None})), "stopped_missing_authority_or_proof", "live")
    moved_after = run(edit(verified, {"audit.live.head": NEWER}))
    stopped(moved_after, "stopped_stale_head", "live")
    assert moved_after.evidence["closing_live"] == NEWER and moved_after.evidence["expected"]["live"] == FACTS.merge
    allowed(run(edit(verified, {"audit.live.at": T(105)})), "verified", "store_proof")
    for name, at in {"before_the_audit_window_ends": T(99), "before_the_opening_readback": T(84)}.items():
        decision = run(edit(verified, {"audit.live.at": at}))
        assert decision.code == "refused_ordering" and not decision.allowed, name
    unbound = run(edit(verified, {"audit.live.attempt": ORIGIN}))
    stopped(unbound, "refused_unbound_input", "target")


def test_a_stop_names_the_latest_observation_it_was_given_the_closing_live_one_included():
    failing = edit(build("verified"), {"audit.live.at": T(111), "audit.pages.2.scores.seo": 0.99})
    decision = run(failing)
    stopped(decision, "stopped_page_check", "pages")
    assert decision.evidence["at"] == T(111)
    assert run(edit(failing, {"audit.live.at": T(105)})).evidence["at"] != T(111)


def test_live_that_moves_after_the_saved_snapshot_is_caught_by_the_closing_observation(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    audit = caller.audit()
    allowed(caller.decide("reconcile", audit), "verified", "store_proof")
    world.repo.set_ref(LIVE_REF, world.commits["diverged"])
    audit["live"] = live_record(world.facts, 112, world.live())
    stale = caller.decide("reconcile", audit)
    stopped(stale, "stopped_stale_head", "live")
    assert stale.evidence["closing_live"] == world.commits["diverged"]
    assert world.tally() == (1, 1, 1)


def test_serial_history_is_kept_and_unbound_or_overlapping_history_is_refused():
    intent, new, repeat = build("intent"), build("new"), build_repeat()
    for receipt, code, action in ((intent, "move_live_eligible", "move_live"), (new, "eligible_new_attempt", "record_intent"),
                                  (repeat, "already_verified", "none")):
        allowed(run(edit(receipt, {"log": lambda log: [earlier_attempt()] + log})), code, action)
    allowed(run(edit(intent, {"log": lambda log: [earlier_attempt(-65)] + log})), "move_live_eligible", "move_live")
    stopped(run(edit(intent, {"log": lambda log: [earlier_attempt(-64)] + log})), "refused_ordering", "log")
    stopped(run(edit(intent, {"log": lambda log: [earlier_attempt(5000)] + log})), "refused_ordering", "log")
    later = run(edit(repeat, {"log": lambda log: [earlier_attempt(5000)] + log}))
    stopped(later, "stopped_missing_authority_or_proof", "main")
    assert later.evidence["missing"] == ["main", "live", "served", "operation"] and later.proof is None
    assert "predates" in later.detail and "historical" in later.detail
    stopped(run(edit(new, {"log": [earlier_attempt(0)]})), "refused_ordering", "log")
    unbound = {
        "another_repository": earlier_attempt(key=f"other/site|{ORIGIN}|{sha(0x999)}"),
        "another_origin": earlier_attempt(key=f"{REPO}|https://example.org|{sha(0x999)}"),
        "key_without_a_commit": earlier_attempt(key=f"{REPO}|{ORIGIN}|main"),
    }
    broken = earlier_attempt()
    broken["proof"]["attempt"] = FACTS.key
    unbound["proof_names_another_attempt"] = broken
    shorter = earlier_attempt()
    shorter["proof"]["rows"] = shorter["proof"]["rows"][:9]
    unbound["proof_with_nine_pages"] = shorter
    liar = earlier_attempt()
    liar["proof"]["live"] = NEWER
    unbound["proof_not_showing_the_merge_live"] = liar
    sibling = REPO[:-1] + ("x" if REPO[-1] != "x" else "y")
    unbound["another_repository_of_the_same_length_with_its_own_consistent_proof"] = json.loads(
        json.dumps(earlier_attempt()).replace(f"{REPO}|", f"{sibling}|"))
    unordered = earlier_attempt()
    unordered["proof"]["started_at"], unordered["proof"]["published_at"] = unordered["proof"]["published_at"], unordered["proof"]["started_at"]
    unbound["proof_with_a_publication_that_ends_before_it_starts"] = unordered
    for name, entry in unbound.items():
        for receipt in (intent, new, repeat):
            stopped(run(edit(receipt, {"log": lambda log: [entry] + log})), "refused_unbound_input", "log")


# --- round 3, cycle B: publication authority, protected delivery, page content, stop evidence and the repeat proof ---

STAGES = ("new", "intent", "moved", "dispatched", "published", "verified")
TRIGGERS = ("separate", "branch")
SOMEONE_ELSE = "someone-else"


WRITE_GATES = {"separate": ("new", "intent", "moved"), "branch": ("new", "intent")}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", STAGES)
def test_publisher_authority_evidence_is_needed_only_at_the_write_gates_in_both_trigger_modes(stage, trigger):
    receipt = build(stage, trigger=trigger)
    with_read = run(receipt)
    assert with_read.allowed
    decision = run(edit(receipt, {"publisher": None}))
    if stage in WRITE_GATES[trigger]:
        stopped(decision, "stopped_missing_authority_or_proof", "publisher")
        assert decision.evidence["missing"] == ["publisher"] and decision.action == "none"
    else:
        assert decision.allowed and (decision.code, decision.action, decision.proof) == (with_read.code, with_read.action, with_read.proof)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", STAGES)
def test_the_effective_trigger_must_be_the_approved_trigger(stage, trigger):
    other = "branch" if trigger == "separate" else "separate"
    decision = run(edit(build(stage, trigger=trigger), {"publisher.trigger": other}))
    stopped(decision, "stopped_missing_authority_or_proof", "publisher")
    assert decision.evidence["conflicting"] == ["publisher"]


PUBLISHER_UNBOUND = {
    "another_merge": {"publisher.merge": NEWER}, "another_origin": {"publisher.origin": PREVIEW},
    "another_attempt": {"publisher.attempt": OTHER_KEY},
}


@pytest.mark.parametrize("case", sorted(PUBLISHER_UNBOUND))
@pytest.mark.parametrize("stage", ("new", "intent", "published"))
def test_publisher_evidence_is_bound_to_the_approved_revision_and_target(stage, case):
    stopped(run(edit(build(stage), PUBLISHER_UNBOUND[case])), "refused_unbound_input", "target")


@pytest.mark.parametrize("field", ("account", "environment"))
@pytest.mark.parametrize("stage", ("intent", "moved", "dispatched", "published", "verified"))
def test_the_scope_pinned_in_the_intent_is_the_scope_the_publisher_evidence_shows(stage, field):
    for changes in ({f"publisher.{field}": SOMEONE_ELSE}, {f"log.0.scope.{field}": SOMEONE_ELSE}):
        decision = run(edit(build(stage), changes))
        stopped(decision, "stopped_missing_authority_or_proof", "publisher")
        assert decision.evidence["conflicting"] == ["publisher"]


@pytest.mark.parametrize("field", ("account", "environment"))
@pytest.mark.parametrize("state", ("absent", "queued", "running", "succeeded", "failed", "unknown"))
def test_every_publisher_observation_is_in_the_pinned_scope_absence_included(state, field):
    base = edit(build("published" if state == "succeeded" else "moved"), {"operation.state": state})
    assert run(base).evidence.get("step") != "operation"
    decision = run(edit(base, {f"operation.{field}": SOMEONE_ELSE}))
    stopped(decision, "stopped_publication", "operation")
    assert decision.evidence["provider_state"] == state


@pytest.mark.parametrize("field", ("account", "environment"))
def test_a_repeat_checks_the_scope_of_the_current_observation_and_of_the_stored_proof(field):
    repeat = build_repeat()
    allowed(run(repeat), "already_verified")
    stopped(run(edit(repeat, {f"operation.{field}": SOMEONE_ELSE})), "stopped_publication", "operation")
    stopped(run(edit(repeat, {f"log.0.proof.scope.{field}": SOMEONE_ELSE})), "stopped_missing_authority_or_proof", "proof")


def test_a_publisher_scope_in_the_world_fixture_reaches_the_publisher_only_through_the_recorded_pin(tmp_path):
    world = World(tmp_path)
    caller = world.caller()
    caller.record_intent()
    allowed(caller.decide("reconcile"), "move_live_eligible", "move_live")
    elsewhere = edit(caller.receipt("reconcile"), {"operation.environment": "preview"})
    stopped(run(elsewhere), "stopped_publication", "operation")
    assert world.tally() == (0, 0, 0)


@pytest.mark.parametrize("field", ("account", "environment"))
def test_the_new_attempt_decision_names_the_scope_the_intent_must_pin(field):
    receipt = build("new")
    allowed(run(receipt), "eligible_new_attempt", "record_intent")
    assert run(receipt).evidence["scope"] == {name: receipt["publisher"][name] for name in ("account", "environment")}
    moved = {f"{name}.{field}": SOMEONE_ELSE for name in ("publisher", "permission", "publish_permission")}
    elsewhere = run(edit(receipt, moved))
    assert elsewhere.allowed and elsewhere.evidence["scope"][field] == SOMEONE_ELSE
    stopped(run(edit(receipt, {f"publisher.{field}": SOMEONE_ELSE})), "stopped_missing_authority_or_proof", "live")


DELIVERY_MISMATCH = {
    "another_selected_check": {"delivery_approval.check": "check-run-2"},
    "another_verdict": {"delivery_approval.verdicts": ["verdict-1", "verdict-9"]},
    "one_verdict_only": {"delivery_approval.verdicts": ["verdict-1"]},
    "another_delivery": {"delivery_approval.reference": "delivery-8"},
    "another_repository": {"delivery_approval.repository": "acme/other-site"},
    "another_pull_request": {"delivery_approval.pull_request": 18},
    "another_base_branch": {"delivery_approval.base_branch": "develop"},
    "another_reviewed_base": {"delivery_approval.reviewed_base": NEWER},
    "another_reviewed_tree": {"delivery_approval.reviewed_tree": NEWER},
    "another_head": {"delivery_approval.head": NEWER},
    "review_selects_another_check": {"review.check.reference": "check-run-2"},
    "review_selects_another_verdict": {"review.verdicts.1.reference": "verdict-9"},
}


@pytest.mark.parametrize("case", sorted(DELIVERY_MISMATCH))
@pytest.mark.parametrize("stage", ("new", "intent"))
def test_the_selected_check_and_verdicts_must_be_the_protected_deliverys_own(stage, case):
    stopped(run(edit(build(stage), DELIVERY_MISMATCH[case])), "refused_unbound_input", "review")


def test_the_protected_delivery_record_is_needed_and_the_verdict_order_does_not_matter():
    for stage in ("new", "intent"):
        decision = run(edit(build(stage), {"delivery_approval": None}))
        stopped(decision, "stopped_missing_authority_or_proof", "delivery_approval")
        assert decision.evidence["missing"] == ["delivery_approval"]
    allowed(run(edit(build("new"), {"delivery_approval.verdicts": ["verdict-2", "verdict-1"]})), "eligible_new_attempt", "record_intent")


def test_the_hosting_readback_must_be_of_the_deliverys_repository():
    for stage in ("new", "intent"):
        decision = run(edit(build(stage), {"merge.readback.repository": "acme/other-site"}))
        stopped(decision, "stopped_missing_authority_or_proof", "merge")


CONTENT_FAILS = {
    "same_route_200_fallback_page": {"identity": "spa-fallback", "state": "mismatch"},
    "another_pages_content_claimed_as_a_match": {"identity": "/contact/", "state": "match"},
    "content_not_observed": {"identity": "/what-you-decide/", "state": "unknown"},
    "mismatch_naming_the_right_page": {"identity": "/what-you-decide/", "state": "mismatch"},
}


@pytest.mark.parametrize("case", sorted(CONTENT_FAILS))
def test_a_page_run_needs_its_own_page_content_observation(case):
    receipt = build("verified")
    row = receipt["audit"]["pages"][4]
    assert (row["page"], row["form_factor"]) == ("/what-you-decide/", "desktop")
    row["content"] = CONTENT_FAILS[case]
    assert (row["status"], row["requested_url"], row["final_url"]) == (200, ORIGIN + row["page"], ORIGIN + row["page"])
    assert row["scores"] == {name: 1 for name in CATEGORIES} and (row["deployment"], row["build"]) == (DEPLOY, BUILD)
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    rows = decision.evidence["rows"]
    assert len(rows) == 10 and [each["pass"] for each in rows].count(False) == 1 and not rows[4]["pass"]
    assert rows[4]["report"] == row["report"] and decision.evidence["gaps"] == {}
    assert rows[4]["content"] == CONTENT_FAILS[case] and rows[0]["content"] == receipt["audit"]["pages"][0]["content"]


def test_a_page_run_with_its_own_content_observation_passes_and_the_observation_is_required():
    allowed(run(build("verified")), "verified", "store_proof")
    for key in ("content", "report_missing"):
        stopped(run(edit(build("verified"), {f"audit.pages.4.{key}": DROP})), "refused_invalid_input", "shape")


def test_a_changed_audit_boundary_keeps_all_ten_rows_and_the_conflicting_observed_build():
    verified = build("verified")
    for boundary, field, value in (("after", "build", "build-2"), ("before", "deployment", "deploy-2"), ("after", "heads", [NEWER])):
        decision = run(edit(verified, {f"audit.{boundary}.{field}": value}))
        stopped(decision, "stopped_page_check", "audit")
        evidence = decision.evidence
        assert len(evidence["rows"]) == 10 and not any(row["pass"] for row in evidence["rows"])
        assert evidence["verification"] == {"state": "unverified", "unknown": [], "conflicting": [f"audit.{boundary}"]}
        assert (evidence["deployment"], evidence["build"]) == (DEPLOY, BUILD)
        assert evidence["audit_readback"] == {"boundary": boundary, **{"heads": [FACTS.merge], "deployment": DEPLOY, "build": BUILD, field: value}}


def test_a_missing_served_head_names_the_merge_as_expected_once_publication_is_proven_and_on_repeat():
    for name, receipt in (("published", build("published")), ("verified", build("verified")), ("repeat", build_repeat())):
        decision = run(edit(receipt, {"served": None}))
        stopped(decision, "stopped_missing_authority_or_proof", "served")
        assert decision.evidence["expected"]["live"] == FACTS.merge, name
        assert decision.evidence["expected"]["served"] == [FACTS.merge], name
        assert decision.evidence["observed"]["served"] == "unknown", name
    moved = run(edit(build("moved"), {"served": None})).evidence["expected"]
    assert (moved["live"], moved["served"]) == (FACTS.merge, [FACTS.s0])
    before = run(edit(build("new"), {"served": None})).evidence["expected"]
    assert (before["live"], before["served"]) == (FACTS.l0, [FACTS.s0])


def test_awaiting_the_audit_keeps_the_proven_deployment_identity():
    for trigger in TRIGGERS:
        decision = run(build("published", trigger=trigger))
        allowed(decision, "await_page_results", "run_page_checks")
        assert (decision.evidence["deployment"], decision.evidence["build"], decision.evidence["operation"]) == (DEPLOY, BUILD, OPERATION)


NO_REPORT = "navigation-timeout"


def test_a_failed_row_may_say_why_it_has_no_report_and_the_stop_keeps_every_row():
    receipt = build("verified")
    receipt["audit"]["pages"][5].update(outcome="failure", report=None, report_missing=NO_REPORT, scores={})
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    rows = decision.evidence["rows"]
    assert len(rows) == 10 and sum(row["pass"] for row in rows) == 9 and decision.evidence["duplicated_reports"] == []
    assert (rows[5]["report"], rows[5]["report_missing"], rows[5]["pass"]) == (None, NO_REPORT, False)
    assert (decision.evidence["deployment"], decision.evidence["build"]) == (DEPLOY, BUILD)
    receipt["audit"]["pages"][6].update(outcome="failure", report=None, report_missing=NO_REPORT, scores={})
    again = run(receipt)
    assert again.evidence["duplicated_reports"] == [] and sum(row["pass"] for row in again.evidence["rows"]) == 8


NO_REPORT_RULES = {
    "a_success_cannot_lack_its_report": {"report": None, "report_missing": NO_REPORT},
    "neither_a_report_nor_a_reason": {"outcome": "failure", "report": None, "report_missing": None},
    "a_report_and_a_reason_together": {"outcome": "failure", "report_missing": NO_REPORT},
}


@pytest.mark.parametrize("case", sorted(NO_REPORT_RULES))
def test_a_row_without_its_report_needs_a_failure_and_a_reason_and_never_counts(case):
    receipt = build("verified")
    receipt["audit"]["pages"][2].update(NO_REPORT_RULES[case])
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    assert len(decision.evidence["rows"]) == 10 and not decision.evidence["rows"][2]["pass"]
    problems = decision.evidence["rows"][2]["problems"]
    assert len(problems) == (1 if case == "a_success_cannot_lack_its_report" else 2), problems


HOSTILE_REASONS = {
    "empty": "", "space": " ", "text_with_a_space": "timed out", "embedded_nul": "a\x00b", "multibyte": "café-日本",
    "over_200_characters": "x" * 201, "zero": 0, "minus_one": -1, "true": True, "list": ["x"], "bytes": b"x", "str_subclass": BadStr("x"),
}


@pytest.mark.parametrize("case", sorted(HOSTILE_REASONS))
def test_the_missing_report_reason_is_plain_printable_text_or_nothing(case):
    receipt = build("verified")
    receipt["audit"]["pages"][5].update(outcome="failure", report=None, report_missing=HOSTILE_REASONS[case], scores={})
    stopped(run(receipt), "refused_invalid_input", "shape")


def test_a_terminal_failure_with_known_result_details_is_held_with_those_details():
    failed = edit(build("published"), {"operation.state": "failed"})
    decision = run(failed)
    stopped(decision, "stopped_publication", "publication")
    assert "contradict" not in decision.detail and "failed" in decision.detail
    evidence = decision.evidence
    assert (evidence["provider_state"], evidence["deployment"], evidence["build"]) == ("failed", DEPLOY, BUILD)
    assert (evidence["started"], evidence["finished"], evidence["source_head"]) == (T(60), T(70), FACTS.merge)
    for changes in ({"operation.result": None}, {"operation.state": "running"}, {"operation.state": "queued"}):
        stopped(run(edit(build("published"), changes)), "stopped_publication", "publication")
    other = run(edit(failed, {"operation.result.source_head": NEWER}))
    stopped(other, "stopped_publication", "result")


def test_repeat_needs_the_durable_move_and_it_must_be_the_one_in_the_proof():
    repeat = build_repeat()
    allowed(run(repeat), "already_verified")
    broken = {
        "durable_move_missing": {"log.0.move": None},
        "durable_move_for_another_old_head": {"log.0.move.old": STALE},
        "durable_move_to_another_head": {"log.0.move.new": NEWER},
        "durable_move_changed_at_differs": {"log.0.move.changed_at": T(49)},
        "durable_move_observed_at_differs": {"log.0.move.at": T(51)},
        "durable_move_source_differs": {"log.0.move.source": "other-source"},
        "proof_move_for_another_old_head": {"log.0.proof.move.old": STALE},
        "both_name_another_old_head": {"log.0.move.old": STALE, "log.0.proof.move.old": STALE},
        "both_name_another_new_head": {"log.0.move.new": NEWER, "log.0.proof.move.new": NEWER},
        "proof_intent_time_differs": {"log.0.proof.intent_at": T(44)},
        "proof_trigger_differs": {"log.0.proof.trigger": "branch"},
        "proof_scope_differs": {"log.0.proof.scope.account": SOMEONE_ELSE},
    }
    for name, changes in broken.items():
        decision = run(edit(repeat, changes))
        assert decision.code == "stopped_missing_authority_or_proof" and decision.evidence["step"] == "proof", name


def test_repeat_refuses_intent_move_and_publication_times_that_are_out_of_order():
    repeat = build_repeat()
    both = lambda path, value: {f"log.0.{path}": value, f"log.0.proof.{path}" if path != "at" else "log.0.proof.intent_at": value}
    cases = {
        "intent_after_the_publication": both("at", T(75)),
        "move_changed_before_the_intent": both("move.changed_at", T(44)),
        "move_changed_after_the_publication_started": {**both("move.changed_at", T(65)), **both("move.at", T(66))},
        "separate_move_confirmed_after_the_dispatch": both("move.at", T(61)),
        "publication_started_after_it_finished": {"log.0.proof.started_at": T(75)},
        "publication_finished_after_the_audit_began": {"log.0.proof.published_at": T(95)},
        "move_confirmed_after_the_audit_began": {**both("move.changed_at", T(48)), **both("move.at", T(91))},
    }
    for name, changes in cases.items():
        decision = run(edit(repeat, changes))
        assert decision.code == "refused_ordering" and decision.evidence["step"] == "proof", name
    late = both("move.at", T(65))
    allowed(run(edit(build_repeat(trigger="branch"), late)), "already_verified")
    stopped(run(edit(build_repeat(trigger="separate"), late)), "refused_ordering", "proof")
    after_the_audit_began = {**both("move.changed_at", T(48)), **both("move.at", T(91))}
    stopped(run(edit(build_repeat(trigger="branch"), after_the_audit_began)), "refused_ordering", "proof")


def test_repeat_holds_on_a_current_publisher_result_with_impossible_or_different_times():
    repeat = build_repeat()
    for name, changes in {"finished_before_it_started": {"operation.result.started": T(75)},
                          "finished_after_its_own_observation": {"operation.result.finished": T(250)}}.items():
        decision = run(edit(repeat, changes))
        stopped(decision, "stopped_publication", "result")
        assert decision.evidence["historical_proof"] == repeat["log"][0]["proof"], name
    for name, changes in {"another_finish": {"operation.result.finished": T(71)}, "another_start": {"operation.result.started": T(61)}}.items():
        stopped(run(edit(repeat, changes)), "stopped_publication", "result")


def _extra(name: str) -> dict:
    stamp = obs(FACTS, 40)
    return {
        "approval": approval_record(FACTS), "review": review_record(FACTS), "delivery_approval": delivery_approval_record(FACTS),
        "merge": merge_record(FACTS), "publisher": publisher_record(FACTS), "move": incoming_move(),
        "permission": permission_record(FACTS, "move_live"), "publish_permission": permission_record(FACTS, "publish"),
        "fast_forward": {**stamp, "old": FACTS.l0, "new": FACTS.merge, "ancestor": True}, "audit": audit_record(FACTS),
    }[name]


EXTRA_NAMES = ("approval", "review", "delivery_approval", "merge", "permission", "publish_permission", "fast_forward", "publisher",
               "move", "audit")


@pytest.mark.parametrize("name", EXTRA_NAMES)
def test_repeat_refuses_any_extra_evidence_record_however_consistent_it_looks(name):
    decision = run(edit(build_repeat(), {name: _extra(name)}))
    stopped(decision, "refused_unbound_input", "evidence_set")
    assert decision.evidence["conflicting"] == [name]
    everything = run(edit(build_repeat(), {each: _extra(each) for each in EXTRA_NAMES}))
    stopped(everything, "refused_unbound_input", "evidence_set")
    assert sorted(everything.evidence["conflicting"]) == sorted(EXTRA_NAMES)


SUBSTANCE = {
    "audit_with_a_failing_score_and_unchanged_report_ids": ("audit", {"pages.0.scores.performance": 0.5}),
    "audit_for_another_head": ("audit", {"after.heads": [NEWER], "live.head": NEWER}),
    "audit_with_a_different_closing_build": ("audit", {"after.build": "build-9"}),
    "review_with_a_failed_check": ("review", {"check.conclusion": "failure"}),
    "review_with_a_changed_verdict": ("review", {"verdicts.0.verdict": "reject"}),
    "merge_not_merged": ("merge", {"readback.merged": False}),
    "approval_with_another_trigger": ("approval", {"trigger": "branch"}),
    "move_for_another_head": ("move", {"new": NEWER}),
    "permission_for_another_ref": ("permission", {"ref": "refs/heads/main"}),
    "fast_forward_that_is_not_an_ancestor": ("fast_forward", {"ancestor": False}),
}


@pytest.mark.parametrize("case", sorted(SUBSTANCE))
def test_repeat_refuses_extra_evidence_that_contradicts_the_original_without_comparing_references(case):
    name, changes = SUBSTANCE[case]
    decision = run(edit(build_repeat(), {name: edit(_extra(name), changes)}))
    stopped(decision, "refused_unbound_input", "evidence_set")
    assert decision.evidence["conflicting"] == [name]


def test_a_successful_repeat_keeps_the_validated_original_proof_and_stays_write_free(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    decision = caller.decide("reconcile", caller.audit())
    allowed(decision, "verified", "store_proof")
    caller.store_proof(decision.proof)
    before = (world.tally(), caller.log.path.read_bytes())
    first, second = caller.decide("repeat"), caller.decide("repeat")
    for each in (first, second):
        allowed(each, "already_verified")
        assert each.proof == decision.proof and each.action == "none"
    assert (world.tally(), caller.log.path.read_bytes()) == before == ((1, 1, 1), caller.log.path.read_bytes())


def test_the_item_limit_is_two_hundred_in_every_list():
    assert _mod().MAX_ITEMS == 200
    shas = lambda count: [sha(0x1000 + index) for index in range(count)]
    other = lambda index: {**build("intent")["log"][0], "key": f"{REPO}|{ORIGIN}|{sha(0x2000 + index)}", "operation": f"op-x{index}"}
    lists = {
        "served.heads": (build("new"), "served.heads", shas),
        "approval.actions": (build("new"), "approval.actions", lambda count: ["move_live"] * count),
        "merge.parents": (build("new"), "merge.parents", shas),
        "review.verdicts": (build("new"), "review.verdicts", lambda count: [
            {"reference": f"v-{index}", "lens": f"lens-{index}", "reviewer": "r", "head": FACTS.head, "verdict": "approve"} for index in range(count)]),
        "delivery_approval.verdicts": (build("new"), "delivery_approval.verdicts", lambda count: [f"v-{index}" for index in range(count)]),
        "audit.pages": (build("verified"), "audit.pages", lambda count: [build("verified")["audit"]["pages"][0]] * count),
        "log": (build("intent"), "log", lambda count: [build("intent")["log"][0]] + [other(index) for index in range(count - 1)]),
        "log.0.issued": (build("intent"), "log.0.issued", lambda count: ["move_live"] * count),
    }
    for name, (receipt, path, make) in lists.items():
        at_the_limit = run(edit(receipt, {path: make(200)}))
        assert at_the_limit.code != "refused_invalid_input", (name, at_the_limit.detail)
        over = run(edit(receipt, {path: make(201)}))
        stopped(over, "refused_invalid_input", "shape")


def test_a_version_two_receipt_or_stored_record_is_refused_cleanly():
    for request, receipt in (("new", build("new")), ("reconcile", build("intent")), ("repeat", build_repeat())):
        stopped(run(edit(receipt, {"version": 2})), "refused_invalid_input", "shape")
    previous = {
        "a_version_two_log_entry": (build("intent"), {"log.0.version": 2, "log.0.scope": DROP}),
        "a_log_entry_without_its_scope": (build("intent"), {"log.0.scope": DROP}),
        "a_stored_move_without_the_ref_change_time": (build("moved"), {"log.0.move.changed_at": DROP}),
        "a_stored_proof_without_the_publication_start": (build_repeat(), {"log.0.proof.started_at": DROP}),
        "a_stored_proof_without_the_intent_time": (build_repeat(), {"log.0.proof.intent_at": DROP}),
        "a_stored_proof_without_the_trigger": (build_repeat(), {"log.0.proof.trigger": DROP}),
        "a_stored_proof_without_the_scope": (build_repeat(), {"log.0.proof.scope": DROP}),
        "a_stored_proof_without_the_move": (build_repeat(), {"log.0.proof.move": DROP}),
        "an_operation_observation_without_its_scope": (build("intent"), {"operation.account": DROP}),
        "an_operation_observation_without_its_environment": (build("intent"), {"operation.environment": DROP}),
        "a_merge_readback_without_its_repository": (build("new"), {"merge.readback.repository": DROP}),
        "an_audit_without_the_closing_live_key": (build("verified"), {"audit.live": DROP}),
        "a_row_without_its_content_observation": (build("verified"), {"audit.pages.0.content": DROP}),
        "a_row_without_the_missing_report_key": (build("verified"), {"audit.pages.0.report_missing": DROP}),
        "a_receipt_without_the_publisher_key": (build("new"), {"publisher": DROP}),
        "a_receipt_without_the_delivery_approval_key": (build("new"), {"delivery_approval": DROP}),
    }
    for name, (receipt, changes) in previous.items():
        decision = run(edit(receipt, changes))
        assert decision.code == "refused_invalid_input" and decision.evidence["step"] == "shape", name


# --- round 4: each invariant is one shared helper, and every test below sends the same contradiction through every entry path:
# a new attempt, a recorded attempt (reconcile, with live not yet or already at the merge), a repeat of a verified attempt,
# and a verified entry of another attempt standing in the history before a later one ---


def repeat_from(verified: dict, facts: Facts = FACTS, at: int = 200) -> dict:
    """A repeat of the attempt `verified` proves: the stored proof is the validator's own, fresh reads follow it."""
    proof = run(verified).proof
    receipt = blank(facts, "repeat")
    receipt.update(
        log=[{**verified["log"][0], "state": "verified", "proof": proof}], main=main_record(facts, at), live=live_record(facts, at),
        served=served_record(facts, at), operation=operation_record(facts, "succeeded", at, result_record(facts)),
    )
    return receipt


def history_facts(index: int) -> Facts:
    return Facts(merge=sha(0x900 + index), head=sha(0x800 + index), tree=sha(0x700 + index), parents=[FACTS.base, sha(0x800 + index)])


def history_entry(index: int, seconds: int, changes: dict | None = None, audit: dict | None = None, **over: object) -> dict:
    """A verified entry of another attempt of the target (own merge, operation id and closed proof), moved in time. `changes`
    are dotted paths of the repeat receipt of that attempt (log.0.proof.head ...), `audit` changes of its verification."""
    other = history_facts(index)
    repeat = edit(repeat_from(edit(build("verified", other), audit or {}), other), changes or {})
    entry = shift_times(repeat["log"][0], seconds)
    entry["operation"] = f"op-history-{index}"
    entry["move"]["operation"] = entry["operation"]
    if entry["proof"] is not None:
        entry["proof"]["operation"] = entry["proof"]["move"]["operation"] = entry["proof"]["records"]["approval"]["operation"] = entry["operation"]
    return {**entry, **over}


def with_history(receipt: dict, *entries: dict) -> dict:
    return edit(receipt, {"log": lambda log: [*entries, *log]})


def with_facts(receipt: dict) -> dict:
    """The permission and ancestry reads a caller supplies again when it reconciles a recorded attempt."""
    out = copy.deepcopy(receipt)
    out.update(permission=permission_record(FACTS, "move_live", n=NOW), publish_permission=permission_record(FACTS, "publish", n=NOW),
               fast_forward={**obs(FACTS, NOW, "git"), "old": FACTS.l0, "new": FACTS.merge, "ancestor": True})
    return out


ENTRY_PATHS = {
    "new_attempt": (lambda: build("new"), "eligible_new_attempt", "record_intent"),
    "move_step": (lambda: build("intent"), "move_live_eligible", "move_live"),
    "publish_step": (lambda: build("moved"), "publish_eligible", "publish"),
    "wait_for_the_publisher": (lambda: build("dispatched"), "await_publication", "observe_publication"),
    "run_the_page_checks": (lambda: build("published"), "await_page_results", "run_page_checks"),
    "verification": (lambda: build("verified"), "verified", "store_proof"),
    "repeat_of_a_verified_attempt": (build_repeat, "already_verified", "none"),
}


# --- G1: a permission fact, not a configuration read, authorizes each external step ---

NEEDS_FACTS = {
    ("new", "separate"): ("permission", "publish_permission", "fast_forward"),
    ("new", "branch"): ("permission", "publish_permission", "fast_forward"),
    ("intent", "separate"): ("permission", "fast_forward"),
    ("intent", "branch"): ("permission", "fast_forward", "publish_permission"),
    ("moved", "separate"): ("publish_permission",),
}


@pytest.mark.parametrize("stage,trigger", sorted(NEEDS_FACTS))
def test_a_configuration_only_publisher_record_authorizes_neither_external_step(stage, trigger):
    receipt = build(stage, trigger=trigger)
    assert run(receipt).allowed
    for name in NEEDS_FACTS[(stage, trigger)]:
        decision = run(edit(receipt, {name: None}))
        stopped(decision, "stopped_missing_authority_or_proof", name)
        assert name in decision.evidence["missing"]
    configuration_only = run(edit(receipt, {name: None for name in NEEDS_FACTS[(stage, trigger)]}))
    stopped(configuration_only, "stopped_missing_authority_or_proof")
    assert set(configuration_only.evidence["missing"]) == set(NEEDS_FACTS[(stage, trigger)])


def test_observing_an_existing_operation_needs_no_permission_fact_and_stays_read_only():
    for stage, trigger, code in (("moved", "branch", "await_publication"), ("dispatched", "separate", "await_publication"),
                                 ("dispatched", "branch", "await_publication"), ("published", "separate", "await_page_results"),
                                 ("published", "branch", "await_page_results"), ("verified", "separate", "verified")):
        receipt = build(stage, trigger=trigger)
        assert run(edit(receipt, {"publish_permission": None, "permission": None, "fast_forward": None})).code == code, (stage, trigger)


WRONG_PERMISSION = {
    "for_another_ref": {"ref": MAIN_REF},
    "for_another_repository": {"repository": "acme/other-site"},
    "for_another_revision": {"revision": NEWER},
    "for_another_action": {"action": "publish"},
    "in_another_account": {"account": SOMEONE_ELSE},
    "in_another_environment": {"environment": SOMEONE_ELSE},
}


@pytest.mark.parametrize("case", sorted(WRONG_PERMISSION))
@pytest.mark.parametrize("name", ("permission", "publish_permission"))
@pytest.mark.parametrize("stage", ("new", "intent"))
def test_a_permission_fact_for_another_ref_revision_action_or_scope_authorizes_nothing(stage, name, case):
    changes = {f"{name}.{field}": value for field, value in WRONG_PERMISSION[case].items()}
    if name == "publish_permission" and WRONG_PERMISSION[case].get("action") == "publish":
        changes = {"publish_permission.action": "move_live"}
    decision = run(edit(build(stage), changes))
    stopped(decision, "stopped_missing_authority_or_proof", "live")
    assert not decision.allowed and decision.evidence["conflicting"]


@pytest.mark.parametrize("stage", ("published", "verified"))
@pytest.mark.parametrize("trigger", TRIGGERS)
def test_the_terminal_result_must_name_the_actor_authorised_to_publish(stage, trigger):
    receipt = build(stage, trigger=trigger)
    assert run(receipt).allowed
    decision = run(edit(receipt, {"operation.result.actor": SOMEONE_ELSE}))
    stopped(decision, "stopped_publication", "result")
    assert decision.evidence["provider_reported"]["actor"] == SOMEONE_ELSE


def test_a_repeat_is_bound_to_the_actor_the_publisher_originally_showed():
    repeat = build_repeat()
    allowed(run(repeat), "already_verified")
    decision = run(edit(repeat, {"operation.result.actor": SOMEONE_ELSE}))
    stopped(decision, "stopped_publication", "result")
    assert "originally observed" in decision.detail and decision.evidence["provider_reported"]["actor"] == SOMEONE_ELSE


# --- G2: the authorized old-to-new transition belongs to the recorded attempt, whatever live shows ---

TRANSITION_CONTRADICTIONS = {
    "ancestry_read_is_false": {"fast_forward.ancestor": False},
    "ancestry_read_is_for_another_old_head": {"fast_forward.old": STALE},
    "move_permission_for_another_ref": {"permission.ref": MAIN_REF},
    "move_permission_for_another_revision": {"permission.revision": NEWER},
    "move_permission_for_another_actor": {"permission.actor": SOMEONE_ELSE},
    "move_permission_in_another_scope": {"permission.environment": SOMEONE_ELSE},
    "publish_permission_for_another_ref": {"publish_permission.ref": MAIN_REF},
    "publish_permission_for_another_actor": {"publish_permission.actor": SOMEONE_ELSE},
    "publish_permission_for_another_action": {"publish_permission.action": "move_live"},
}
PIN_CONTRADICTIONS = {
    "pinned_ancestry_is_false": {"log.0.authority.ancestor": False},
    "pinned_move_permission_for_another_ref": {"log.0.authority.move.ref": MAIN_REF},
    "pinned_move_permission_for_another_revision": {"log.0.authority.move.revision": NEWER},
    "pinned_publish_permission_for_another_ref": {"log.0.authority.publish.ref": MAIN_REF},
    "pinned_publish_permission_in_another_scope": {"log.0.authority.publish.account": SOMEONE_ELSE},
    "pinned_publish_permission_for_another_action": {"log.0.authority.publish.action": "move_live"},
}
RECORDED_STAGES = {"intent": "move_live_eligible", "moved": "publish_eligible", "dispatched": "await_publication",
                   "published": "await_page_results", "verified": "verified"}


@pytest.mark.parametrize("stage", sorted(RECORDED_STAGES))
def test_a_valid_recorded_transition_continues_whether_or_not_live_already_shows_the_merge(stage):
    allowed(run(with_facts(build(stage))), RECORDED_STAGES[stage], {"intent": "move_live", "moved": "publish", "dispatched": "observe_publication",
                                                                   "published": "run_page_checks", "verified": "store_proof"}[stage])


@pytest.mark.parametrize("case", sorted({**TRANSITION_CONTRADICTIONS, **PIN_CONTRADICTIONS}))
@pytest.mark.parametrize("stage", sorted(RECORDED_STAGES))
def test_a_contradiction_of_the_recorded_transition_stops_even_when_live_already_shows_the_merge(stage, case):
    changes = {**TRANSITION_CONTRADICTIONS, **PIN_CONTRADICTIONS}[case]
    receipt = edit(with_facts(build(stage)), changes)
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "live")
    assert decision.evidence["conflicting"] and decision.action == "none"


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_recorded_transition_with_a_false_ancestry_is_stopped_in_real_git_and_publishes_nothing(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, live="diverged", trigger=trigger)
    assert world.live() == world.facts.merge and not is_ancestor(world.repo, world.facts.l0, world.facts.merge)
    before = world.tally()
    decision = caller.decide("reconcile")
    stopped(decision, "stopped_missing_authority_or_proof", "live")
    assert decision.evidence["conflicting"] == ["fast_forward"]
    assert world.tally() == before


def test_a_recorded_transition_with_a_permission_for_another_ref_publishes_nothing(tmp_path):
    world, caller = run_to_publication(tmp_path)
    allowed(caller.decide("reconcile"), "publish_eligible", "publish")
    before = world.tally()
    receipt = edit(caller.receipt("reconcile"), {"publish_permission.ref": MAIN_REF})
    stopped(run(receipt), "stopped_missing_authority_or_proof", "live")
    receipt = edit(caller.receipt("reconcile"), {"permission.ref": MAIN_REF})
    stopped(run(receipt), "stopped_missing_authority_or_proof", "live")
    assert world.tally() == before


# --- G3: the whole validated target ledger is serial, on every path ---

OVERLAPPING = {
    "two_earlier_attempts_overlap_for_twenty_seconds": lambda: [history_entry(1, -1000), history_entry(2, -980)],
    "two_earlier_attempts_with_the_same_interval": lambda: [history_entry(1, -1000), history_entry(2, -1000)],
    "an_earlier_attempt_that_was_never_closed": lambda: [history_entry(1, -1000, state="recorded", proof=None)],
    "the_overlap_is_between_the_second_and_third_entry_only": lambda: [history_entry(1, -3000), history_entry(2, -1000), history_entry(3, -980)],
}


@pytest.mark.parametrize("path", sorted(ENTRY_PATHS))
def test_the_whole_target_ledger_must_be_serial_before_any_step_is_eligible(path):
    make, code, action = ENTRY_PATHS[path]
    allowed(run(make()), code, action)
    allowed(run(with_history(make(), history_entry(1, -2000), history_entry(2, -1000))), code, action)
    for name, entries in OVERLAPPING.items():
        decision = run(with_history(make(), *entries()))
        assert decision.code == "refused_ordering" and not decision.allowed and decision.evidence["step"] == "log", (path, name)


MISSING_INTERVAL = {
    "verified_entry_without_its_proof": lambda entry: entry.update(proof=None),
    "proof_without_its_start": lambda entry: entry["proof"].pop("started_at"),
    "proof_without_its_verification_time": lambda entry: entry["proof"].pop("verified_at"),
    "proof_with_an_unreadable_verification_time": lambda entry: entry["proof"].update(verified_at="not a time"),
    "recorded_entry_that_already_holds_a_proof": lambda entry: entry.update(state="recorded"),
}


@pytest.mark.parametrize("path", sorted(ENTRY_PATHS))
def test_a_ledger_entry_with_missing_or_unreadable_interval_evidence_is_refused_on_every_path(path):
    make = ENTRY_PATHS[path][0]
    for name, damage in MISSING_INTERVAL.items():
        entry = history_entry(1, -1000)
        damage(entry)
        decision = run(with_history(make(), entry))
        assert decision.code == "refused_invalid_input" and not decision.allowed, (path, name)


def test_overlapping_history_adds_no_write_and_no_publication_in_real_git(tmp_path):
    world = World(tmp_path)
    caller = world.caller()
    receipt = with_history(caller.receipt("new"), history_entry(1, -1000), history_entry(2, -980))
    stopped(run(receipt), "refused_ordering", "log")
    assert world.tally() == (0, 0, 0)
    caller.record_intent()
    stopped(run(with_history(caller.receipt("reconcile"), history_entry(1, -1000), history_entry(2, -980))), "refused_ordering", "log")
    assert world.tally() == (0, 0, 0)


# --- G4: a repeat is judged against the latest event of the whole validated target history ---

def test_a_repeat_with_a_later_attempt_still_open_in_the_ledger_is_not_returned_as_verified():
    decision = run(with_history(build_repeat(), history_entry(3, 5000, state="recorded", proof=None)))
    stopped(decision, "refused_ordering", "log")
    assert decision.proof is None and "not yet verified" in decision.detail


def test_a_repeat_with_a_later_attempt_known_asks_for_fresh_readbacks_and_keeps_the_old_proof_historical():
    repeat = with_history(build_repeat(), history_entry(3, 5000))
    decision = run(repeat)
    stopped(decision, "stopped_missing_authority_or_proof", "main")
    assert decision.evidence["missing"] == ["main", "live", "served", "operation"]
    assert "historical" in decision.detail and decision.proof is None
    assert decision.evidence["historical_proof"]["merge"] == FACTS.merge and decision.evidence["historical_proof"]["verified_at"] == T(110)


def test_fresh_readbacks_after_the_later_attempt_are_what_a_repeat_needs():
    repeat = with_history(build_repeat(), history_entry(3, 5000))
    fresh = {f"{name}.at": T(5200) for name in ("main", "live", "served", "operation")}
    allowed(run(edit(repeat, fresh)), "already_verified")
    one_old = run(edit(repeat, {**fresh, "served.at": T(200)}))
    stopped(one_old, "stopped_missing_authority_or_proof", "served")
    assert one_old.evidence["missing"] == ["served"]
    later_head = history_facts(3).merge
    stale = run(edit(repeat, {**fresh, "main.head": later_head, "live.head": later_head}))
    stopped(stale, "stopped_stale_head", "main")
    assert stale.evidence["observed"]["main"] == later_head


def test_a_repeat_read_exactly_at_the_end_of_the_later_attempt_is_still_old():
    later = history_entry(3, 5000)
    end = later["proof"]["verified_at"]
    repeat = edit(with_history(build_repeat(), later), {f"{name}.at": end for name in ("main", "live", "served", "operation")})
    stopped(run(repeat), "stopped_missing_authority_or_proof", "main")


# --- G5: the audit closes with the later of the public read and the live read ---

CLOSINGS = {"public_read_last": (112, 106), "live_read_last": (106, 112), "both_at_once": (110, 110)}


@pytest.mark.parametrize("case", sorted(CLOSINGS))
def test_verified_at_is_the_later_closing_observation_and_both_are_kept(case):
    after, live = CLOSINGS[case]
    decision = run(edit(build("verified"), {"audit.after.at": T(after), "audit.live.at": T(live)}))
    allowed(decision, "verified", "store_proof")
    proof = decision.proof
    assert proof["verified_at"] == T(max(after, live))
    assert (proof["audit"]["after"]["at"], proof["audit"]["live"]["at"]) == (T(after), T(live))
    assert proof["audit"]["live"]["head"] == FACTS.merge and proof["audit"]["after"]["heads"] == [FACTS.merge]


@pytest.mark.parametrize("case", sorted(CLOSINGS))
def test_a_repeat_read_before_the_later_closing_observation_is_not_fresh(case):
    after, live = CLOSINGS[case]
    verified = edit(build("verified"), {"audit.after.at": T(after), "audit.live.at": T(live)})
    closing = max(after, live)
    stopped(run(repeat_from(verified, at=closing - 1)), "stopped_missing_authority_or_proof", "main")
    stopped(run(repeat_from(verified, at=closing)), "stopped_missing_authority_or_proof", "main")
    allowed(run(repeat_from(verified, at=closing + 1)), "already_verified")


def test_the_attempt_interval_ends_at_the_later_closing_observation_so_overlap_is_found_on_every_path():
    audit = {"audit.after.at": T(106), "audit.live.at": T(130)}
    for path, (make, _, _) in ENTRY_PATHS.items():
        entry = history_entry(1, -45, audit=audit)
        assert entry["proof"]["verified_at"] == T(85)
        decision = run(with_history(make(), entry))
        assert decision.code == "refused_ordering" and decision.evidence["step"] == "log", path
    earlier = history_entry(1, -45, audit={"audit.after.at": T(106), "audit.live.at": T(106)})
    assert earlier["proof"]["verified_at"] == T(61)
    allowed(run(with_history(build("new"), earlier)), "eligible_new_attempt", "record_intent")


# --- G6: one closed-proof invariant for verification, a repeat and every historical entry ---


def pin(path: str, value: object) -> dict:
    return {f"log.0.authority.{path}": value, f"log.0.proof.authority.{path}": value}


CLOSED_BROKEN = {
    "the_reviewed_head_is_the_merge": (lambda f: {"log.0.proof.head": f.merge}, "proof"),
    "the_approval_baseline_already_serves_the_merge": (lambda f: {"log.0.served": f.merge}, "proof"),
    "the_approval_baseline_live_is_the_merge": (lambda f: {"log.0.live": f.merge}, "proof"),
    "a_move_from_the_merge_to_the_merge": (lambda f: {"log.0.live": f.merge, "log.0.move.old": f.merge, "log.0.proof.move.old": f.merge}, "proof"),
    "a_row_at_99_seo": (lambda f: {"log.0.proof.rows.2.scores.seo": 0.99}, "proof"),
    "a_row_below_100_performance": (lambda f: {"log.0.proof.rows.4.scores.performance": 0.5}, "proof"),
    "a_row_with_http_500": (lambda f: {"log.0.proof.rows.1.status": 500}, "proof"),
    "a_row_on_another_route": (lambda f: {"log.0.proof.rows.6.final_url": ORIGIN + "/privacy/"}, "proof"),
    "a_row_whose_navigation_failed": (lambda f: {"log.0.proof.rows.3.outcome": "failure"}, "proof"),
    "a_row_of_another_deployment": (lambda f: {"log.0.proof.rows.9.deployment": "deploy-other"}, "proof"),
    "a_row_outside_the_audit_window": (lambda f: {"log.0.proof.rows.8.at": T(500)}, "proof"),
    "a_row_with_content_that_is_not_the_pages_own": (lambda f: {"log.0.proof.rows.5.content.state": "mismatch"}, "proof"),
    "a_closing_public_read_of_another_head": (lambda f: {"log.0.proof.audit.after.heads": [NEWER]}, "proof"),
    "a_closing_live_read_of_another_head": (lambda f: {"log.0.proof.audit.live.head": NEWER}, "proof"),
    "an_opening_read_from_a_preview_host": (lambda f: {"log.0.proof.audit.before.origin": PREVIEW}, "proof"),
    "a_closing_live_read_of_another_ref": (lambda f: {"log.0.proof.audit.live.ref": MAIN_REF}, "proof"),
    "a_retained_observation_of_another_attempt": (lambda f: {"log.0.proof.audit.after.attempt": OTHER_KEY}, "proof"),
    "verified_at_is_not_the_later_closing_read": (lambda f: {"log.0.proof.audit.live.at": T(120)}, "order"),
    "the_audit_ends_after_the_closing_reads": (lambda f: {"log.0.proof.audit.end": T(112)}, "order"),
    "the_proof_authority_is_not_the_pin": (lambda f: {"log.0.proof.authority.move.account": SOMEONE_ELSE}, "proof"),
    "the_observed_actor_is_not_the_authorised_publisher": (lambda f: {"log.0.proof.actor": SOMEONE_ELSE}, "proof"),
    "the_proof_names_another_mover_than_the_pin": (lambda f: {"log.0.proof.authority.move.actor": SOMEONE_ELSE}, "proof"),
    "the_proof_names_another_permission_reference_than_the_pin": (lambda f: {"log.0.proof.authority.publish.reference": "perm-other"}, "proof"),
    "the_pinned_ancestry_is_false": (lambda f: pin("ancestor", False), "proof"),
    "the_pinned_move_permission_is_for_another_ref": (lambda f: pin("move.ref", MAIN_REF), "proof"),
    "the_pinned_publish_permission_is_for_another_revision": (lambda f: pin("publish.revision", NEWER), "proof"),
    "the_pinned_publish_permission_is_in_another_scope": (lambda f: pin("publish.environment", SOMEONE_ELSE), "proof"),
}


def test_the_sound_stored_proof_passes_every_closed_proof_check_it_is_compared_with():
    allowed(run(build_repeat()), "already_verified")
    for path, (make, code, action) in ENTRY_PATHS.items():
        allowed(run(with_history(make(), history_entry(1, -1000))), code, action)


@pytest.mark.parametrize("case", sorted(CLOSED_BROKEN))
def test_a_repeat_refuses_a_stored_proof_that_is_not_a_complete_closed_original(case):
    changes, kind = CLOSED_BROKEN[case]
    decision = run(edit(build_repeat(), changes(FACTS)))
    assert decision.proof is None
    if kind == "order":
        stopped(decision, "refused_ordering", "proof")
    else:
        stopped(decision, "stopped_missing_authority_or_proof", "proof")
        assert "historical_proof" not in decision.evidence and decision.evidence["unverified_saved_proof"]["state"] == "unverified"


@pytest.mark.parametrize("path", sorted(ENTRY_PATHS))
@pytest.mark.parametrize("case", sorted(CLOSED_BROKEN))
def test_a_historical_entry_must_carry_the_same_closed_proof_before_a_later_attempt_may_go_on(case, path):
    make, _, _ = ENTRY_PATHS[path]
    changes, _ = CLOSED_BROKEN[case]
    entry = history_entry(1, -1000, changes=changes(history_facts(1)))
    stopped(run(with_history(make(), entry)), "refused_unbound_input", "log")


VERIFICATION_PATH = {
    "the_approval_baseline_already_serves_the_merge": ({"approval.expected_served": FACTS.merge}, "stopped_stale_head", "approval"),
    "the_approval_baseline_live_is_the_merge": ({"approval.expected_live": FACTS.merge}, "stopped_stale_head", "approval"),
    "a_row_at_99_seo": ({"audit.pages.2.scores.seo": 0.99}, "stopped_page_check", "pages"),
    "a_closing_public_read_of_another_head": ({"audit.after.heads": [NEWER]}, "stopped_page_check", "audit"),
    "a_closing_live_read_of_another_head": ({"audit.live.head": NEWER}, "stopped_stale_head", "live"),
}


@pytest.mark.parametrize("case", sorted(VERIFICATION_PATH))
def test_verification_refuses_what_the_closed_proof_check_refuses_later(case):
    changes, code, step = VERIFICATION_PATH[case]
    stopped(run(edit(build("verified"), changes)), code, step)


# --- G7: the observed repository, ref and origin are explicit facts compared on every path ---

SOURCE_SCOPE = {
    "main_read_in_another_ref": {"main.ref": LIVE_REF},
    "main_read_in_another_repository": {"main.repository": "acme/other-site"},
    "live_read_in_another_ref": {"live.ref": MAIN_REF},
    "live_read_of_a_local_branch_that_holds_the_merge": {"live.ref": "refs/heads/local-copy"},
    "live_read_in_another_repository": {"live.repository": "acme/other-site"},
    "served_sample_from_a_preview_host": {"served.origin": PREVIEW},
    "served_sample_from_the_origin_with_a_slash": {"served.origin": ORIGIN + "/"},
    "opening_sample_from_a_preview_host": {"audit.before.origin": PREVIEW},
    "closing_sample_from_a_preview_host": {"audit.after.origin": PREVIEW},
    "closing_live_read_of_another_ref": {"audit.live.ref": MAIN_REF},
    "closing_live_read_of_another_repository": {"audit.live.repository": "acme/other-site"},
}


CARRIES = {path: {"main", "live", "served"} for path in ENTRY_PATHS} | {"verification": {"main", "live", "served", "audit"}}
SOURCE_CASES = [(case, path) for path in sorted(ENTRY_PATHS) for case in sorted(SOURCE_SCOPE)
                if {name.split(".")[0] for name in SOURCE_SCOPE[case]} <= CARRIES[path]]


@pytest.mark.parametrize("case,path", SOURCE_CASES)
def test_a_read_from_another_ref_repository_or_origin_cannot_stand_in_for_the_required_one(case, path):
    receipt = ENTRY_PATHS[path][0]()
    assert all(receipt[name] is not None for name in CARRIES[path])
    stopped(run(edit(receipt, SOURCE_SCOPE[case])), "refused_unbound_input", "target")


def test_every_source_scope_case_is_sent_through_every_request_that_carries_its_record():
    assert {case for case, _ in SOURCE_CASES} == set(SOURCE_SCOPE)
    assert {path for _, path in SOURCE_CASES} == set(ENTRY_PATHS)
    assert ("closing_live_read_of_another_ref", "verification") in SOURCE_CASES
    assert ("main_read_in_another_ref", "repeat_of_a_verified_attempt") in SOURCE_CASES


def test_the_observed_scope_is_compared_with_the_approved_target_not_with_the_attempt_label(tmp_path):
    world = World(tmp_path)
    caller = world.caller()
    for name, other in (("main", {"ref": LIVE_REF}), ("live", {"ref": MAIN_REF}), ("served", {"origin": PREVIEW})):
        receipt = caller.receipt("new")
        receipt[name] = {**receipt[name], **other}
        stopped(run(receipt), "refused_unbound_input", "target")
    elsewhere = run(edit(caller.receipt("new"), {}), {"repository": "acme/other-site", "origin": ORIGIN})
    stopped(elsewhere, "refused_unbound_input", "target")
    assert world.tally() == (0, 0, 0)


# --- G8: a run that got no response keeps its attempt and its reason; a passing row still needs every response fact ---

NO_RESPONSE = {"final_url": None, "status": None, "build": None, "content": {"identity": None, "state": "unknown"}}


def timeout_row(site: Site, row: dict) -> dict:
    """The failed row a caller records for a page that gave no response at all."""
    try:
        site.fetch(row["page"])
    except TimeoutError:
        return {**row, "outcome": "failure", "report": None, "report_missing": "connection-timeout", "scores": {}, **NO_RESPONSE}
    return row


def test_a_page_that_gave_no_response_is_recorded_with_its_attempt_and_reason_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    world.site.unreachable = {"/contact/"}
    audit = caller.audit()
    audit["pages"] = [timeout_row(world.site, row) for row in audit["pages"]]
    decision = caller.decide("reconcile", audit)
    stopped(decision, "stopped_page_check", "pages")
    rows = decision.evidence["rows"]
    down = [row for row in rows if row["page"] == "/contact/"]
    assert len(rows) == 10 and len(down) == 2 and sum(row["pass"] for row in rows) == 8
    for row in down:
        assert row["attempt"] == world.facts.key and row["outcome"] == "failure" and not row["pass"]
        assert row["response"] == {"final_url": "unknown", "status": "unknown", "build": "unknown"}
        assert (row["report"], row["report_missing"], row["content"]["state"]) == (None, "connection-timeout", "unknown")
    assert (decision.evidence["deployment"], decision.evidence["build"]) == (DEPLOY, BUILD)
    assert world.tally() == (1, 1, 1)


@pytest.mark.parametrize("unknown", [("final_url",), ("status",), ("build",), ("final_url", "status", "build")])
def test_a_failed_row_may_leave_any_response_fact_unknown_and_never_counts(unknown):
    receipt = build("verified")
    receipt["audit"]["pages"][4].update(outcome="failure", report=None, report_missing=NO_REPORT, scores={}, **{name: None for name in unknown})
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    row = decision.evidence["rows"][4]
    assert not row["pass"] and row["report_missing"] == NO_REPORT and all(row["response"][name] == "unknown" for name in unknown)
    assert any("no response was observed" in text and all(name in text for name in unknown) for text in row["problems"])
    assert sum(each["pass"] for each in decision.evidence["rows"]) == 9


@pytest.mark.parametrize("field", ("final_url", "status", "build", "content.identity"))
def test_a_passing_row_still_needs_its_url_status_build_and_identity(field):
    for receipt, prefix in ((build("verified"), "audit.pages.2"), (build_repeat(), "log.0.proof.rows.2")):
        stopped(run(edit(receipt, {f"{prefix}.{field}": None})), "refused_invalid_input", "shape")


@pytest.mark.parametrize("status", (0, -1, True, 200.0, "200"))
def test_a_row_status_is_a_positive_whole_number_or_unknown(status):
    stopped(run(edit(build("verified"), {"audit.pages.2.status": status})), "refused_invalid_input", "shape")


# --- G9: a stop keeps every fact that was already bound, and says what the provider only reported ---


def failed_audit_receipt() -> dict:
    return edit(build("verified"), {"audit.pages.2.scores.seo": 0.99})


STOP_CHANGES = {
    "the_served_readback_is_missing": {"served": None},
    "the_served_head_changed": {"served.heads": [NEWER]},
    "the_served_build_changed": {"served.build": "build-9"},
    "the_closing_live_read_is_missing": {"audit.live": None},
    "the_closing_live_read_changed": {"audit.live.head": NEWER},
    "main_changed": {"main.head": NEWER},
    "live_changed": {"live.head": NEWER},
}


BEFORE_THE_IDENTITY_IS_ESTABLISHED = ("live_changed", "the_served_build_changed", "the_served_head_changed", "the_served_readback_is_missing",
                                      "the_closing_live_read_is_missing", "the_closing_live_read_changed")


@pytest.mark.parametrize("case", sorted(STOP_CHANGES))
def test_a_stop_after_a_failed_audit_keeps_the_rows_the_deployment_and_the_provider_report_with_rows_unverified_until_the_identity_is_established(case):
    receipt = edit(failed_audit_receipt(), STOP_CHANGES[case])
    decision = run(receipt)
    assert not decision.allowed and decision.proof is None
    evidence = decision.evidence
    assert [row["report"] for row in evidence["rows"]] == [row["report"] for row in receipt["audit"]["pages"]]
    assert sum(not row["pass"] for row in evidence["rows"]) == (10 if case in BEFORE_THE_IDENTITY_IS_ESTABLISHED else 1)
    assert (evidence["deployment"], evidence["build"]) == (DEPLOY, BUILD)
    reported = evidence["provider_reported"]
    assert reported["state"] == "succeeded" and reported["actor"] == PUBLISHER_ACTOR and "reported by the publisher" in reported["note"]
    assert (reported["source_head"], reported["deployment"], reported["build"]) == (FACTS.merge, DEPLOY, BUILD)
    assert evidence["approval"] == {"reference": "approval-42", "version": "v1"}
    live = receipt["audit"]["live"]
    assert evidence["closing_live"] == ("unknown" if live is None else live["head"])
    served = receipt["served"]
    if served is not None:
        assert evidence["served_readback"] == {"heads": served["heads"], "deployment": served["deployment"], "build": served["build"]}


def test_a_changed_served_build_names_the_expected_and_the_observed_build():
    decision = run(edit(build("published"), {"served.build": "build-9"}))
    stopped(decision, "stopped_publication", "readback")
    assert decision.evidence["build"] == BUILD and decision.evidence["served_readback"]["build"] == "build-9"


REPEAT_STOP_CHANGES = {
    "the_served_readback_is_missing": {"served": None},
    "the_main_readback_is_missing": {"main": None},
    "the_served_head_changed": {"served.heads": [NEWER]},
    "the_publisher_no_longer_reports_success": {"operation.state": "failed", "operation.result": None},
    "the_publisher_actor_changed": {"operation.result.actor": SOMEONE_ELSE},
}


@pytest.mark.parametrize("case", sorted(REPEAT_STOP_CHANGES))
def test_a_repeat_stop_reports_the_original_approval_and_reviewed_head_from_the_stored_proof(case):
    decision = run(edit(build_repeat(), REPEAT_STOP_CHANGES[case]))
    assert not decision.allowed and decision.proof is None
    evidence = decision.evidence
    assert evidence["approval"] == {"reference": "approval-42", "version": "v1"}
    assert evidence["expected"]["head"] == FACTS.head and evidence["historical_proof"]["approval"] == evidence["approval"]
    assert (evidence["deployment"], evidence["build"]) == (DEPLOY, BUILD)


# --- G10: a known served-head conflict is a stop even while a publication is pending ---

PENDING = {
    "separate_running": lambda: build("dispatched"),
    "separate_queued": lambda: edit(build("dispatched"), {"operation.state": "queued"}),
    "branch_absent_after_the_move": lambda: build("moved", trigger="branch"),
    "branch_queued": lambda: edit(build("moved", trigger="branch"), {"operation.state": "queued"}),
    "branch_running": lambda: build("dispatched", trigger="branch"),
}
SERVED_CONFLICTS = {
    "an_unrelated_head": lambda f: [NEWER],
    "an_old_head": lambda f: [STALE],
    "the_baseline_mixed_with_an_unrelated_head": lambda f: [f.s0, NEWER],
    "the_merge_mixed_with_an_unrelated_head": lambda f: [f.merge, NEWER],
    "the_baseline_mixed_with_the_merge": lambda f: [f.s0, f.merge],
}


@pytest.mark.parametrize("pending", sorted(PENDING))
def test_a_pending_publication_stops_on_a_served_head_outside_the_two_approved_revisions(pending):
    receipt = PENDING[pending]()
    assert receipt["served"]["heads"] == [FACTS.s0]
    allowed(run(receipt), "await_publication", "observe_publication")
    allowed(run(edit(receipt, {"served.heads": [FACTS.merge]})), "await_publication", "observe_publication")
    for name, heads in SERVED_CONFLICTS.items():
        decision = run(edit(receipt, {"served.heads": heads(FACTS)}))
        stopped(decision, "stopped_stale_head", "served")
        assert decision.action == "none" and decision.evidence["observed"]["served"] == heads(FACTS), name


# --- version 4 refuses what version 3 stored, with no migration ---


def as_version_three(receipt: dict) -> dict:
    """What version 3 held: no publish permission, no observed ref or origin on the reads, no authority in the entry or proof."""
    out = copy.deepcopy(receipt)
    out["version"] = 3
    out.pop("publish_permission", None)
    for name in ("main", "live"):
        if out.get(name):
            out[name].pop("repository"), out[name].pop("ref")
    if out.get("served"):
        out["served"].pop("origin")
    for entry in out["log"]:
        entry["version"] = 3
        entry.pop("authority")
        if entry["proof"]:
            entry["proof"] = {name: value for name, value in entry["proof"].items() if name not in ("actor", "authority")}
    return out


def test_a_version_three_receipt_or_stored_record_is_refused_cleanly_and_never_migrated():
    for receipt in (build("new"), build("intent"), build("moved"), build("verified"), build_repeat()):
        decision = run(as_version_three(receipt))
        stopped(decision, "refused_invalid_input", "shape")
    previous = {
        "a_version_three_log_entry": (build("intent"), {"log.0.version": 3}),
        "an_entry_without_its_pinned_authority": (build("intent"), {"log.0.authority": DROP}),
        "a_stored_proof_without_its_actor": (build_repeat(), {"log.0.proof.actor": DROP}),
        "a_stored_proof_without_its_authority": (build_repeat(), {"log.0.proof.authority": DROP}),
        "a_stored_proof_holding_only_the_audit_summary": (build_repeat(), {"log.0.proof.audit": {"start": T(90), "end": T(100), "lighthouse": "12.2.0", "browser": "Chrome/126.0"}}),
        "a_stored_proof_holding_row_references_only": (build_repeat(), {"log.0.proof.rows": lambda rows: [{"page": row["page"], "form_factor": row["form_factor"], "report": row["report"]} for row in rows]}),
        "a_main_read_without_its_repository_and_ref": (build("new"), {"main.repository": DROP, "main.ref": DROP}),
        "a_served_sample_without_its_origin": (build("new"), {"served.origin": DROP}),
        "a_live_read_without_its_ref": (build("new"), {"live.ref": DROP}),
        "a_receipt_without_the_publish_permission_key": (build("new"), {"publish_permission": DROP}),
    }
    for name, (receipt, changes) in previous.items():
        decision = run(edit(receipt, changes))
        assert decision.code == "refused_invalid_input" and decision.evidence["step"] == "shape" and not decision.allowed, name


# --- the new text and number positions refuse empty, multibyte, NUL, zero, negative and missing values ---

HOSTILE_TEXT = {
    "empty": "", "space": " ", "multibyte": "café-日本", "embedded_nul": "a\x00b", "newline": "a\nb", "over_200_characters": "x" * 201,
    "zero": 0, "minus_one": -1, "true": True, "list": ["x"], "bytes": b"x", "str_subclass": BadStr("x"),
}
NEW_TEXT_POSITIONS = (
    ("new", "permission.actor"), ("new", "permission.reference"), ("new", "permission.repository"), ("new", "permission.ref"),
    ("new", "permission.revision"), ("new", "permission.action"), ("new", "permission.account"), ("new", "permission.environment"),
    ("new", "publish_permission.actor"), ("new", "publish_permission.reference"), ("new", "publish_permission.environment"),
    ("new", "main.repository"), ("new", "main.ref"), ("new", "live.repository"), ("new", "live.ref"), ("new", "served.origin"),
    ("verified", "audit.live.ref"), ("verified", "audit.before.origin"), ("verified", "audit.after.origin"),
    ("verified", "audit.pages.0.final_url"), ("verified", "audit.pages.0.build"), ("verified", "audit.pages.0.content.identity"),
    ("intent", "log.0.authority.move.actor"), ("intent", "log.0.authority.publish.ref"), ("intent", "log.0.authority.publish.reference"),
    ("repeat", "log.0.proof.actor"), ("repeat", "log.0.proof.authority.publish.account"), ("repeat", "log.0.proof.audit.live.ref"),
    ("repeat", "log.0.proof.audit.after.origin"), ("repeat", "log.0.proof.rows.0.build"),
)


@pytest.mark.parametrize("value", sorted(HOSTILE_TEXT))
@pytest.mark.parametrize("stage,position", NEW_TEXT_POSITIONS)
def test_every_new_text_position_refuses_hostile_values_and_a_missing_key(stage, position, value):
    receipt = build_repeat() if stage == "repeat" else build(stage)
    stopped(run(edit(receipt, {position: HOSTILE_TEXT[value]})), "refused_invalid_input", "shape")
    stopped(run(edit(receipt, {position: DROP})), "refused_invalid_input", "shape")


def test_a_permission_read_that_raised_leaves_the_fact_missing_and_nothing_is_eligible(tmp_path):
    world = World(tmp_path)
    caller = world.caller()

    def read_permission() -> dict:
        raise PermissionError("the permission service did not answer")

    receipt = caller.receipt("new")
    try:
        receipt["permission"] = read_permission()
    except PermissionError:
        receipt["permission"] = None
    stopped(run(receipt), "stopped_missing_authority_or_proof", "permission")
    assert world.tally() == (0, 0, 0)


# ===== rework round 5: six review findings (H1 to H6) =====

PREVIEW_REF = "refs/heads/preview"
GOOD_STEP = {"new": ("eligible_new_attempt", "record_intent"), "intent": ("move_live_eligible", "move_live"), "moved": ("publish_eligible", "publish")}


# --- H1: a current recheck is a stage-local read; only what the intent pinned is historical ---

RECHECKS = ("permission", "fast_forward", "publish_permission", "publisher")


@pytest.mark.parametrize("trigger", ["separate", "branch"])
def test_matching_rechecks_taken_after_the_intent_are_accepted_at_the_move_gate(trigger):
    intent = build("intent", trigger=trigger)
    assert {intent[name]["at"] for name in RECHECKS} == {T(NOW)} and intent["log"][0]["at"] == T(45) and intent["live"]["at"] == T(80)
    allowed(run(intent), "move_live_eligible", "move_live")
    for name in RECHECKS:
        for n in (45, 46, 79, 120):
            allowed(run(edit(intent, {f"{name}.at": T(n)})), "move_live_eligible", "move_live")


def test_matching_rechecks_taken_after_the_move_are_accepted_at_the_publish_gate():
    moved = build("moved")
    assert moved["publish_permission"]["at"] == moved["publisher"]["at"] == T(NOW) and moved["log"][0]["move"]["at"] == T(50)
    allowed(run(moved), "publish_eligible", "publish")
    for name in ("publish_permission", "publisher"):
        for n in (50, 51, 79, 120):
            allowed(run(edit(moved, {f"{name}.at": T(n)})), "publish_eligible", "publish")


COPIES = [
    (stage, trigger, name, n)
    for stage, trigger, names, times in (
        ("intent", "separate", ("permission", "fast_forward", "publisher"), (40, 44)),
        ("intent", "branch", ("permission", "fast_forward", "publisher", "publish_permission"), (40, 44)),
        ("moved", "separate", ("publish_permission", "publisher"), (40, 44, 46, 49)),
    )
    for name in names for n in times
]


@pytest.mark.parametrize("stage,trigger,name,n", COPIES)
def test_a_copy_read_before_the_intent_or_the_move_alone_never_makes_an_external_action_eligible(stage, trigger, name, n):
    decision = run(edit(build(stage, trigger=trigger), {f"{name}.at": T(n)}))
    stopped(decision, "stopped_missing_authority_or_proof", name)
    assert decision.action == "none" and decision.evidence["stale"] == [name]


MISMATCHING_LATER_READS = {
    "permission_for_another_actor": ("intent", "separate", {"permission.actor": SOMEONE_ELSE}, "live"),
    "permission_for_another_revision": ("intent", "separate", {"permission.revision": NEWER}, "live"),
    "permission_for_a_preview_ref": ("intent", "separate", {"permission.ref": PREVIEW_REF}, "live"),
    "fast_forward_that_is_not_an_ancestor": ("intent", "separate", {"fast_forward.ancestor": False}, "live"),
    "fast_forward_to_another_commit": ("intent", "separate", {"fast_forward.new": NEWER}, "live"),
    "configuration_with_another_trigger": ("intent", "separate", {"publisher.trigger": "branch"}, "publisher"),
    "configuration_for_another_account": ("intent", "separate", {"publisher.account": "other-bot"}, "publisher"),
    "branch_publish_permission_for_another_actor": ("intent", "branch", {"publish_permission.actor": SOMEONE_ELSE}, "live"),
    "publish_permission_for_another_actor": ("moved", "separate", {"publish_permission.actor": SOMEONE_ELSE}, "live"),
    "publish_permission_for_another_action": ("moved", "separate", {"publish_permission.action": "move_live"}, "live"),
    "configuration_for_another_environment": ("moved", "separate", {"publisher.environment": "staging"}, "publisher"),
}


@pytest.mark.parametrize("case", sorted(MISMATCHING_LATER_READS))
def test_a_mismatching_later_read_stops_at_the_move_and_the_publish_gate(case):
    stage, trigger, changes, step = MISMATCHING_LATER_READS[case]
    receipt = edit(build(stage, trigger=trigger), changes)
    assert all(receipt[path.split(".")[0]]["at"] == T(NOW) for path in changes)
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", step)
    assert decision.action == "none"


RECOVERY = (
    ("dispatched", "separate", "await_publication", "observe_publication"), ("published", "separate", "await_page_results", "run_page_checks"),
    ("verified", "separate", "verified", "store_proof"), ("moved", "branch", "await_publication", "observe_publication"),
    ("published", "branch", "await_page_results", "run_page_checks"), ("verified", "branch", "verified", "store_proof"),
)


@pytest.mark.parametrize("stage,trigger,code,action", RECOVERY)
def test_a_matching_current_configuration_read_does_not_stop_read_only_recovery_of_a_publication(stage, trigger, code, action):
    receipt = build(stage, trigger=trigger)
    assert receipt["publisher"]["at"] == T(NOW) and receipt["log"][0]["at"] == T(45)
    allowed(run(receipt), code, action)
    for n in (46, 79, 120):
        allowed(run(edit(receipt, {"publisher.at": T(n)})), code, action)
    allowed(run(edit(receipt, {"publisher.at": T(40)})), code, action)


def test_copies_read_before_the_intent_never_make_a_ref_move_or_a_dispatch_eligible_in_real_fixtures(tmp_path):
    world = World(tmp_path)
    caller, facts = world.caller(), world.facts
    caller.record_intent()
    for _ in range(2):
        stopped(caller.decide("reconcile", stale=True), "stopped_missing_authority_or_proof", "permission")
        assert world.tally() == (0, 0, 0) and world.live() == facts.l0
    allowed(caller.decide("reconcile"), "move_live_eligible", "move_live")
    assert world.tally() == (0, 0, 0)
    caller.move_live()
    for _ in range(2):
        stopped(caller.decide("reconcile", stale=True), "stopped_missing_authority_or_proof", "publish_permission")
        assert world.tally() == (1, 0, 0)
    allowed(caller.decide("reconcile"), "publish_eligible", "publish")
    caller.publish()
    assert world.tally() == (1, 1, 1)


def test_a_current_configuration_read_does_not_stop_recovery_of_a_lost_response_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path, mode="succeed_response_lost")
    with pytest.raises(ResponseLost):
        caller.publish()
    assert world.tally() == (1, 1, 1)
    for _ in range(3):
        receipt = world.caller().receipt("reconcile")
        assert _epoch_of(receipt["publisher"]["at"]) > _epoch_of(receipt["log"][0]["at"])
        allowed(run(receipt), "await_page_results", "run_page_checks")
        assert world.tally() == (1, 1, 1)


def _epoch_of(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))


def test_reconcile_and_repeat_of_a_completed_attempt_stay_read_only_with_current_reads_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    audit = caller.audit()
    decision = caller.decide("reconcile", audit)
    allowed(decision, "verified", "store_proof")
    caller.store_proof(decision.proof)
    done = world.tally()
    assert done == (1, 1, 1)
    for _ in range(2):
        again = world.caller()
        allowed(again.decide("repeat"), "already_verified")
        again.last_reads = again.reads("reconcile")
        stopped(again.decide("reconcile", audit), "refused_ordering", "log")
        assert world.tally() == done and world.live() == world.facts.merge


# --- H2: a move confirmation states where, by whom and as which issued action the ref changed ---

MOVE_IDENTITY = {
    "another_repository": ("repository", "acme/other-site"), "a_preview_ref": ("ref", PREVIEW_REF), "the_main_ref": ("ref", MAIN_REF),
    "another_actor": ("actor", SOMEONE_ELSE), "the_publisher_as_actor": ("actor", PUBLISHER_ACTOR),
    "another_action": ("action", "publish"), "another_operation": ("operation", "op-other"),
}
GOOD_AFTER_THE_MOVE = {"separate": ("publish_eligible", "publish"), "branch": ("await_publication", "observe_publication")}


@pytest.mark.parametrize("trigger", ["separate", "branch"])
@pytest.mark.parametrize("name", sorted(MOVE_IDENTITY))
def test_a_move_confirmation_that_is_not_this_attempts_issued_move_is_refused_supplied_now_or_reopened(name, trigger):
    field, value = MOVE_IDENTITY[name]
    moved = build("moved", trigger=trigger)
    allowed(run(moved), *GOOD_AFTER_THE_MOVE[trigger])
    good_but_unrecorded = run(edit(moved, {"log.0.move": None, "move": incoming_move()}))
    if trigger == "separate":
        stopped(good_but_unrecorded, "stopped_missing_authority_or_proof", "move")
    else:
        allowed(good_but_unrecorded, *GOOD_AFTER_THE_MOVE[trigger])
    supplied_now = edit(moved, {"log.0.move": None, "move": incoming_move(**{field: value})})
    both = edit(moved, {"move": incoming_move(**{field: value})})
    for label, receipt in (("supplied now", supplied_now), ("also supplied now", both)):
        decision = run(receipt)
        stopped(decision, "stopped_missing_authority_or_proof", "move")
        assert decision.action == "none", (name, label)
    for stage in ("moved", "dispatched", "published", "verified"):
        reopened = edit(build(stage, trigger=trigger), {f"log.0.move.{field}": value})
        stopped(run(reopened), "stopped_missing_authority_or_proof", "move")


@pytest.mark.parametrize("name", sorted(MOVE_IDENTITY))
def test_a_historical_entry_whose_move_is_not_its_own_issued_move_is_not_trusted(name):
    field, value = MOVE_IDENTITY[name]
    broken = edit({"log": [history_entry(1, -1000)]}, {f"log.0.move.{field}": value, f"log.0.proof.move.{field}": value})["log"][0]
    for stage, (code, action) in GOOD_STEP.items():
        allowed(run(with_history(build(stage), history_entry(1, -1000))), code, action)
        stopped(run(with_history(build(stage), broken)), "refused_unbound_input", "log")


@pytest.mark.parametrize("name", sorted(MOVE_IDENTITY))
def test_a_repeat_whose_stored_move_is_not_its_own_issued_move_is_not_already_verified(name):
    field, value = MOVE_IDENTITY[name]
    allowed(run(build_repeat()), "already_verified")
    for changes in ({f"log.0.move.{field}": value, f"log.0.proof.move.{field}": value}, {f"log.0.move.{field}": value},
                    {f"log.0.proof.move.{field}": value}):
        stopped(run(edit(build_repeat(), changes)), "stopped_missing_authority_or_proof", "proof")


def test_an_issued_move_that_never_reached_git_then_another_actors_move_is_not_publish_eligible_in_real_fixtures(tmp_path):
    world = World(tmp_path)
    caller, facts = world.caller(), world.facts
    caller.record_intent()
    caller.log.update(facts.key, issued=["move_live"])
    stopped(caller.decide("reconcile"), "stopped_stale_head", "live")
    world.writer.move(facts.merge, facts.l0, world.clock.tick(), actor=SOMEONE_ELSE)
    caller.confirm_move()
    done = world.tally()
    assert done == (1, 0, 0) and world.live() == facts.merge and caller.log.entries()[0]["move"]["actor"] == SOMEONE_ELSE
    for _ in range(2):
        stopped(world.caller().decide("reconcile"), "stopped_missing_authority_or_proof", "move")
        assert world.tally() == done
    move = caller.log.entries()[0]["move"]
    caller.log.update(facts.key, move=None)
    receipt = caller.receipt("reconcile")
    receipt["move"] = {"attempt": facts.key, **move}
    stopped(run(receipt), "stopped_missing_authority_or_proof", "move")
    assert world.tally() == done


def test_a_confirmation_from_a_preview_ref_with_the_same_commits_is_not_publish_eligible_in_real_fixtures(tmp_path):
    world = World(tmp_path)
    caller, facts = world.caller(), world.facts
    caller.record_intent()
    caller.log.update(facts.key, issued=["move_live"])
    world.repo.set_ref(PREVIEW_REF, facts.l0)
    world.writer.move(facts.merge, facts.l0, world.clock.tick(), ref=PREVIEW_REF)
    world.repo.set_ref(LIVE_REF, facts.merge)
    caller.confirm_move(ref=PREVIEW_REF)
    done = world.tally()
    assert done == (1, 0, 0) and caller.log.entries()[0]["move"]["ref"] == PREVIEW_REF
    for _ in range(2):
        stopped(world.caller().decide("reconcile"), "stopped_missing_authority_or_proof", "move")
        assert world.tally() == done
    move = caller.log.entries()[0]["move"]
    caller.log.update(facts.key, move=None)
    receipt = caller.receipt("reconcile")
    receipt["move"] = {"attempt": facts.key, **move}
    stopped(run(receipt), "stopped_missing_authority_or_proof", "move")
    assert world.tally() == done


def test_an_unexplained_live_head_stays_read_only_in_real_fixtures(tmp_path):
    world = World(tmp_path)
    caller, facts = world.caller(), world.facts
    caller.record_intent()
    world.writer.move(facts.merge, facts.l0, world.clock.tick(), actor=SOMEONE_ELSE)
    for _ in range(2):
        decision = caller.decide("reconcile")
        stopped(decision, "stopped_missing_authority_or_proof", "live")
        assert decision.action == "none" and world.tally() == (1, 0, 0)


def test_an_attempts_own_issued_move_is_confirmed_by_the_real_update_record_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    move = caller.log.entries()[0]["move"]
    assert (move["repository"], move["ref"], move["actor"], move["action"], move["operation"]) == (REPO, LIVE_REF, MOVER, "move_live", OPERATION)
    allowed(world.caller().decide("reconcile"), "publish_eligible", "publish")
    assert world.tally() == (1, 0, 0)


# --- H3: the closed proof keeps the protected records and enforces their relationships on every path ---

PROTECTED_BROKEN = {
    "check_names_the_delivery_record": ("review.check.reference", "delivery-7"),
    "check_names_a_verdict": ("review.check.reference", "verdict-1"),
    "verdict_names_the_delivery_record": ("review.verdicts.0.reference", "delivery-7"),
    "verdicts_share_a_reference": ("review.verdicts.1.reference", "verdict-1"),
    "verdicts_share_a_lens": ("review.verdicts.1.lens", "correctness"),
    "check_is_for_another_head": ("review.check.head", NEWER),
    "verdict_is_for_another_head": ("review.verdicts.0.head", NEWER),
    "reviewed_head_is_replaced": ("review.delivery.head", NEWER),
    "reviewer_is_the_implementer": ("review.verdicts.0.reviewer", "implementer-bot"),
    "approval_record_for_another_base": ("delivery_approval.reviewed_base", NEWER),
    "approval_record_for_another_tree": ("delivery_approval.reviewed_tree", NEWER),
    "approval_record_for_another_head": ("delivery_approval.head", NEWER),
    "approval_record_for_another_check": ("delivery_approval.check", "check-other"),
    "merge_of_another_pull_request": ("merge.readback.pull_request", 99),
    "merge_readback_names_another_commit": ("merge.readback.merge_commit", NEWER),
    "merge_readback_shows_another_head": ("merge.readback.head", NEWER),
    "merge_parents_are_not_base_and_head": ("merge.parents", lambda parents: parents[::-1]),
    "merged_tree_is_not_the_reviewed_tree": ("merge.tree", NEWER),
    "pull_request_not_merged": ("merge.readback.merged", False),
    "merged_on_another_branch": ("merge.readback.base_branch", "release"),
    "approval_expects_the_merge_live": ("approval.expected_live", FACTS.merge),
}
SUMMARY_BROKEN = {
    "reviewed_head_replaced_by_an_unrelated_id": ("head", sha(0x555)),
    "check_reference_names_the_delivery_record": ("review.check", "delivery-7"),
    "check_reference_names_a_verdict": ("review.check", "verdict-1"),
    "verdict_names_the_delivery_record": ("review.verdicts.0", "delivery-7"),
    "delivery_reference_replaced": ("review.delivery", "delivery-other"),
    "change_tree_replaced": ("change.tree", sha(0x556)),
    "change_pull_request_replaced": ("change.pull_request", 99),
    "change_kind_replaced": ("change.kind", "squash"),
    "approval_reference_replaced": ("approval.reference", "approval-other"),
}


@pytest.mark.parametrize("name", sorted(PROTECTED_BROKEN))
def test_verification_repeat_and_historical_trust_reject_the_same_broken_protected_records(name):
    path, value = PROTECTED_BROKEN[name]
    verified = run(edit(build("verified"), {path: value}))
    assert not verified.allowed and verified.code != "verified" and verified.proof is None, name
    stored = {f"log.0.proof.records.{path}": value}
    repeated = run(edit(build_repeat(), stored))
    stopped(repeated, "stopped_missing_authority_or_proof", "proof")
    assert repeated.code != "already_verified"
    for stage, (code, action) in GOOD_STEP.items():
        allowed(run(with_history(build(stage), history_entry(1, -1000))), code, action)
        stopped(run(with_history(build(stage), history_entry(1, -1000, stored))), "refused_unbound_input", "log")


@pytest.mark.parametrize("name", sorted(SUMMARY_BROKEN))
def test_a_stored_summary_that_departs_from_the_retained_records_is_refused_on_repeat_and_in_history(name):
    path, value = SUMMARY_BROKEN[name]
    stored = {f"log.0.proof.{path}": value}
    stopped(run(edit(build_repeat(), stored)), "stopped_missing_authority_or_proof", "proof")
    for stage in GOOD_STEP:
        stopped(run(with_history(build(stage), history_entry(1, -1000, stored))), "refused_unbound_input", "log")


def test_the_stored_proof_retains_the_protected_review_approval_delivery_and_merge_records():
    verified = build("verified")
    decision = run(verified)
    allowed(decision, "verified", "store_proof")
    names = ("review", "delivery_approval", "merge", "approval")
    assert decision.proof["records"] == {name: verified[name] for name in names}
    decision.proof["records"]["review"]["check"]["reference"] = "mutated"
    assert verified["review"]["check"]["reference"] == "check-run-1"
    allowed(run(build_repeat()), "already_verified")


def test_a_reopened_log_with_a_swapped_check_or_head_is_not_repeated_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    decision = caller.decide("reconcile", caller.audit())
    allowed(decision, "verified", "store_proof")
    caller.store_proof(decision.proof)
    allowed(world.caller().decide("repeat"), "already_verified")
    done = world.tally()
    for path, value in (("review.check", "delivery-7"), ("head", sha(0x555))):
        broken = edit({"proof": decision.proof}, {f"proof.{path}": value})["proof"]
        caller.store_proof(broken)
        stopped(world.caller().decide("repeat"), "stopped_missing_authority_or_proof", "proof")
        assert world.tally() == done
    caller.store_proof(decision.proof)
    allowed(world.caller().decide("repeat"), "already_verified")


# --- H4: a failed row may leave its observed commit, deployment and form factor unknown; a passing row may not ---

UNKNOWN_OBSERVED = [("head",), ("deployment",), ("measured",), ("head", "deployment", "measured")]
NO_OBSERVATION = {**NO_RESPONSE, "head": None, "deployment": None, "measured": None}


@pytest.mark.parametrize("unknown", UNKNOWN_OBSERVED)
def test_a_failed_row_may_leave_the_observed_commit_deployment_and_form_factor_unknown(unknown):
    receipt = build("verified")
    receipt["audit"]["pages"][4].update(outcome="failure", report=None, report_missing=NO_REPORT, scores={}, **{name: None for name in unknown})
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    rows = decision.evidence["rows"]
    row = rows[4]
    assert len(rows) == 10 and sum(each["pass"] for each in rows) == 9 and row["attempt"] == FACTS.key
    assert not row["pass"] and row["outcome"] == "failure" and row["report_missing"] == NO_REPORT
    assert all(row["observed"][name] == "unknown" for name in unknown)
    assert any("unknown" in text and all(name in text for name in unknown) for text in row["problems"])
    assert decision.code != "verified" and decision.proof is None and decision.action == "none"


def test_a_timeout_row_with_every_observation_unknown_keeps_its_row_and_reason_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    world.site.unreachable = {"/contact/"}
    audit = caller.audit()
    audit["pages"] = [{**row, "outcome": "failure", "report": None, "report_missing": "connection-timeout", "scores": {}, **NO_OBSERVATION}
                      if row["page"] == "/contact/" else row for row in audit["pages"]]
    decision = caller.decide("reconcile", audit)
    stopped(decision, "stopped_page_check", "pages")
    rows = decision.evidence["rows"]
    down = [row for row in rows if row["page"] == "/contact/"]
    assert len(rows) == 10 and len(down) == 2 and sum(row["pass"] for row in rows) == 8
    for row in down:
        assert row["attempt"] == world.facts.key and row["outcome"] == "failure" and not row["pass"] and row["report_missing"] == "connection-timeout"
        assert row["response"] == {"final_url": "unknown", "status": "unknown", "build": "unknown"}
        assert row["observed"] == {"head": "unknown", "deployment": "unknown", "measured": "unknown"}
    assert world.tally() == (1, 1, 1)


@pytest.mark.parametrize("field", ("head", "deployment", "measured"))
def test_a_passing_row_with_an_unknown_observation_is_still_refused(field):
    for receipt, prefix in ((build("verified"), "audit.pages.2"), (build_repeat(), "log.0.proof.rows.2")):
        stopped(run(edit(receipt, {f"{prefix}.{field}": None})), "refused_invalid_input", "shape")


@pytest.mark.parametrize("field,value", (("head", NEWER), ("deployment", "deploy-other"), ("measured", "mobile")))
def test_a_passing_row_that_observed_another_commit_deployment_or_form_factor_still_counts_as_failed(field, value):
    receipt = build("verified")
    assert receipt["audit"]["pages"][0]["form_factor"] == "desktop"
    decision = run(edit(receipt, {f"audit.pages.0.{field}": value}))
    stopped(decision, "stopped_page_check", "pages")
    assert not decision.evidence["rows"][0]["pass"] and sum(row["pass"] for row in decision.evidence["rows"]) == 9


# --- H5: a missing closing public observation or an unavailable publisher lookup keeps every collected row, unverified ---


@pytest.mark.parametrize("trigger", ["separate", "branch"])
def test_ten_rows_with_a_missing_closing_public_observation_stop_without_verifying(trigger):
    receipt = edit(build("verified", trigger=trigger), {"audit.after": None})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "audit")
    evidence = decision.evidence
    assert [row["report"] for row in evidence["rows"]] == [row["report"] for row in receipt["audit"]["pages"]] and len(evidence["rows"]) == 10
    assert all(row["attempt"] == FACTS.key for row in evidence["rows"])
    assert evidence["closing_public"] == "unknown" and evidence["missing"] == ["audit.after"]
    assert evidence["verification"] == {"state": "unverified", "unknown": ["audit.after"]}
    assert decision.code != "verified" and decision.proof is None and decision.action == "none"
    both = run(edit(receipt, {"audit.live": None}))
    stopped(both, "stopped_missing_authority_or_proof", "audit")
    assert both.evidence["verification"] == {"state": "unverified", "unknown": ["audit.after", "audit.live"]} and len(both.evidence["rows"]) == 10


def test_ten_rows_with_an_unavailable_publisher_lookup_keep_their_reports_unverified():
    receipt = edit(build("verified"), {"operation": None})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    evidence = decision.evidence
    assert [row["report"] for row in evidence["rows"]] == [row["report"] for row in receipt["audit"]["pages"]] and len(evidence["rows"]) == 10
    assert all(row["attempt"] == FACTS.key and not row["pass"] for row in evidence["rows"])
    assert all(any("publisher" in text for text in row["problems"]) for row in evidence["rows"])
    assert evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]} and evidence["closing_live"] == FACTS.merge
    assert "deployment" not in evidence and "build" not in evidence
    assert decision.code != "verified" and decision.proof is None and decision.action == "none"
    unreadable = run(edit(receipt, {"audit.after": None}))
    assert unreadable.evidence["verification"]["unknown"] == ["audit.after", "publisher"] and len(unreadable.evidence["rows"]) == 10


def test_a_missing_closing_public_readback_keeps_all_ten_rows_and_never_verifies_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    audit = caller.audit()
    audit["after"] = None
    decision = caller.decide("reconcile", audit)
    stopped(decision, "stopped_missing_authority_or_proof", "audit")
    assert [row["report"] for row in decision.evidence["rows"]] == [row["report"] for row in audit["pages"]]
    assert decision.evidence["verification"]["state"] == "unverified" and world.tally() == (1, 1, 1)
    audit["after"] = world.site.readback(world.facts, 200)
    allowed(caller.decide("reconcile", audit), "verified", "store_proof")


def test_a_publisher_lookup_that_raises_keeps_the_ten_collected_rows_unverified_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    audit = caller.audit()
    receipt = caller.receipt("reconcile", audit)

    def read_publisher() -> dict:
        raise ConnectionError("the publisher lookup is unavailable")

    try:
        receipt["operation"] = read_publisher()
    except ConnectionError:
        receipt["operation"] = None
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert [row["report"] for row in decision.evidence["rows"]] == [row["report"] for row in audit["pages"]]
    assert decision.evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]} and world.tally() == (1, 1, 1)


# --- H6: a terminal publisher failure keeps the facts the provider returned and is never eligible to publish again ---

PARTIAL_FIELDS = ("deployment", "build", "source_head", "target", "actor", "started", "finished")


def failed_partial(*unknown: str) -> dict:
    return edit(build("published"), {"operation.state": "failed", **{f"operation.result.{name}": None for name in unknown}})


@pytest.mark.parametrize("unknown", [("build",), ("deployment", "build"), *[(name,) for name in PARTIAL_FIELDS], PARTIAL_FIELDS])
def test_a_terminal_failure_with_a_partial_result_is_held_with_the_facts_the_provider_returned(unknown):
    decision = run(failed_partial(*unknown))
    stopped(decision, "stopped_publication", "publication")
    reported = decision.evidence["provider_reported"]
    result = result_record(FACTS)
    for name in PARTIAL_FIELDS:
        assert reported[name] == ("unknown" if name in unknown else result[name]), name
    assert reported["state"] == "failed" and decision.evidence["provider_state"] == "failed" and decision.action == "none"
    if "build" in unknown:
        assert decision.evidence["build"] == "unknown"
    if "deployment" in unknown:
        assert decision.evidence["deployment"] == "unknown"


@pytest.mark.parametrize("stage,trigger", [("moved", "separate"), ("moved", "branch"), ("dispatched", "separate"), ("published", "separate")])
def test_a_partial_failure_is_never_eligible_to_publish_again(stage, trigger):
    base = build(stage, trigger=trigger)
    receipt = edit(base, {"operation.state": "failed", "operation.result": {**result_record(FACTS), "build": None, "deployment": None}})
    decision = run(receipt)
    assert not decision.allowed and decision.code == "stopped_publication" and decision.action == "none"
    for issued in ([], ["move_live"], ["move_live", "publish"]):
        decision = run(edit(receipt, {"log.0.issued": issued}))
        assert not decision.allowed and decision.action != "publish" and decision.code != "publish_eligible"


@pytest.mark.parametrize("name", PARTIAL_FIELDS)
def test_a_successful_result_still_needs_every_bound_fact_except_in_a_repeats_fresh_lookup(name):
    for state in ("succeeded", "running", "queued", "absent"):
        receipt = edit(build("published"), {"operation.state": state, f"operation.result.{name}": None})
        stopped(run(receipt), "refused_invalid_input", "shape")
    stopped(run(edit(build("published"), {f"operation.result.{name}": DROP})), "refused_invalid_input", "shape")
    stopped(run(edit(build_repeat(), {f"operation.result.{name}": DROP})), "refused_invalid_input", "shape")
    held = run(edit(build_repeat(), {f"operation.result.{name}": None}))
    stopped(held, "stopped_publication", "publication")
    assert len(held.evidence["historical_proof"]["rows"]) == 10 and held.evidence["provider_reported"][name] == "unknown"


def test_a_terminal_failure_with_known_job_facts_and_no_build_is_held_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path, mode="fail_without_build")
    assert caller.publish() == "failed"
    done = world.tally()
    assert done == (1, 1, 0)
    for reader in (caller, world.caller(), world.caller()):
        decision = reader.decide("reconcile")
        stopped(decision, "stopped_publication", "publication")
        reported = decision.evidence["provider_reported"]
        assert (reported["state"], reported["actor"], reported["source_head"], reported["target"]) == ("failed", PUBLISHER_ACTOR, world.facts.merge, ORIGIN)
        assert reported["started"] < reported["finished"] and (reported["build"], reported["deployment"]) == ("unknown", "unknown")
        assert (decision.evidence["build"], decision.evidence["deployment"]) == ("unknown", "unknown")
        assert not decision.allowed and decision.action == "none" and world.tally() == done


# --- version 5 refuses what version 4 stored, with no migration ---


def without_identity(move: dict | None) -> None:
    for name in MOVE_SOURCE:
        if move:
            move.pop(name)


def as_version_four(receipt: dict) -> dict:
    """What version 4 held: no identity on a move confirmation and no retained protected records in the stored proof."""
    out = copy.deepcopy(receipt)
    out["version"] = 4
    without_identity(out["move"])
    for entry in out["log"]:
        entry["version"] = 4
        without_identity(entry["move"])
        if entry["proof"]:
            entry["proof"].pop("records")
            without_identity(entry["proof"]["move"])
    return out


def test_a_version_four_receipt_or_stored_record_is_refused_cleanly_and_never_migrated():
    incoming = edit(build("moved"), {"log.0.move": None, "move": incoming_move()})
    for receipt in (build("new"), build("intent"), build("moved"), build("published"), build("verified"), build_repeat(), incoming):
        stopped(run(as_version_four(receipt)), "refused_invalid_input", "shape")
    previous = {
        "a_version_four_log_entry": (build("intent"), {"log.0.version": 4}),
        "a_version_four_log_entry_of_a_repeat": (build_repeat(), {"log.0.version": 4}),
        "a_stored_move_without_its_identity": (build("moved"), {"log.0.move": lambda move: {k: v for k, v in move.items() if k not in MOVE_SOURCE}}),
        "an_incoming_move_without_its_identity": (incoming, {"move": lambda move: {k: v for k, v in move.items() if k not in MOVE_SOURCE}}),
        "a_stored_proof_without_the_protected_records": (build_repeat(), {"log.0.proof.records": DROP}),
        "a_stored_proof_move_without_its_identity": (build_repeat(), {"log.0.proof.move.actor": DROP}),
        "a_receipt_marked_version_four": (build("verified"), {"version": 4}),
    }
    for name, (receipt, changes) in previous.items():
        decision = run(edit(receipt, changes))
        assert decision.code == "refused_invalid_input" and decision.evidence["step"] == "shape" and not decision.allowed, name


# --- round 5, the new input positions and the survivors of the mutation self-check ---

ROUND_FIVE_POSITIONS = (
    *[("incoming_move", f"move.{name}") for name in MOVE_SOURCE],
    *[("moved", f"log.0.move.{name}") for name in MOVE_SOURCE],
    *[("repeat", f"log.0.proof.move.{name}") for name in MOVE_SOURCE],
    ("repeat", "log.0.proof.records.review.delivery.reference"), ("repeat", "log.0.proof.records.review.check.reference"),
    ("repeat", "log.0.proof.records.merge.tree"), ("repeat", "log.0.proof.records.approval.decision"),
    ("repeat", "log.0.proof.records.delivery_approval.head"),
    ("verified", "audit.pages.0.head"), ("verified", "audit.pages.0.deployment"), ("verified", "audit.pages.0.measured"),
    ("repeat", "log.0.proof.rows.0.head"), ("repeat", "log.0.proof.rows.0.deployment"), ("repeat", "log.0.proof.rows.0.measured"),
    *[("published", f"operation.result.{name}") for name in PARTIAL_FIELDS],
    ("verified", "audit.after"),
)


def round_five_receipt(stage: str) -> dict:
    if stage == "repeat":
        return build_repeat()
    if stage == "incoming_move":
        return edit(build("moved"), {"log.0.move": None, "move": incoming_move()})
    return build(stage)


@pytest.mark.parametrize("value", sorted(HOSTILE_TEXT))
@pytest.mark.parametrize("stage,position", ROUND_FIVE_POSITIONS)
def test_every_round_five_position_refuses_hostile_values_and_a_missing_key(stage, position, value):
    receipt = round_five_receipt(stage)
    stopped(run(edit(receipt, {position: HOSTILE_TEXT[value]})), "refused_invalid_input", "shape")
    stopped(run(edit(receipt, {position: DROP})), "refused_invalid_input", "shape")


def test_an_unknown_value_is_refused_where_only_a_failed_run_may_leave_it_unknown():
    for name in PARTIAL_FIELDS:
        stopped(run(edit(build("published"), {f"operation.result.{name}": None})), "refused_invalid_input", "shape")
    for name in MOVE_SOURCE:
        stopped(run(edit(round_five_receipt("incoming_move"), {f"move.{name}": None})), "refused_invalid_input", "shape")
        stopped(run(edit(build("moved"), {f"log.0.move.{name}": None})), "refused_invalid_input", "shape")
        stopped(run(edit(build_repeat(), {f"log.0.proof.move.{name}": None})), "refused_invalid_input", "shape")
    for name in ("head", "deployment", "measured"):
        stopped(run(edit(build("verified"), {f"audit.pages.0.{name}": None})), "refused_invalid_input", "shape")
        stopped(run(edit(build_repeat(), {f"log.0.proof.rows.0.{name}": None})), "refused_invalid_input", "shape")


def test_a_move_read_that_raised_after_the_ref_changed_leaves_the_move_unconfirmed_and_adds_nothing(tmp_path):
    world = World(tmp_path)
    caller = world.caller()
    caller.record_intent()
    caller.move_live(confirm=False)
    done = world.tally()
    assert done == (1, 0, 0) and world.live() == world.facts.merge and caller.log.entries()[0]["move"] is None

    def read_update_record() -> dict:
        raise OSError("the update record could not be read")

    for _ in range(2):
        receipt = world.caller().receipt("reconcile")
        try:
            receipt["move"] = read_update_record()
        except OSError:
            receipt["move"] = None
        decision = run(receipt)
        assert not decision.allowed and decision.action == "none" and decision.code != "publish_eligible"
        assert world.tally() == done


def unreadable(read: str) -> dict:
    raise ConnectionError(f"the {read} service did not answer")


@pytest.mark.parametrize("fact", ["publisher", "permission", "fast_forward"])
def test_a_recheck_read_that_raised_leaves_the_fact_missing_at_the_move_gate(tmp_path, fact):
    world = World(tmp_path)
    caller = world.caller()
    caller.record_intent()
    receipt = caller.receipt("reconcile")
    allowed(run(receipt), "move_live_eligible", "move_live")
    try:
        receipt[fact] = unreadable(fact)
    except ConnectionError:
        receipt[fact] = None
    decision = run(receipt)
    assert not decision.allowed and decision.action == "none" and decision.code != "move_live_eligible"
    assert world.tally() == (0, 0, 0) and world.live() == world.facts.l0


@pytest.mark.parametrize("fact", ["publisher", "publish_permission"])
def test_a_recheck_read_that_raised_leaves_the_fact_missing_at_the_publish_gate(tmp_path, fact):
    world, caller = run_to_publication(tmp_path)
    receipt = caller.receipt("reconcile")
    allowed(run(receipt), "publish_eligible", "publish")
    try:
        receipt[fact] = unreadable(fact)
    except ConnectionError:
        receipt[fact] = None
    decision = run(receipt)
    assert not decision.allowed and decision.action == "none" and decision.code != "publish_eligible"
    assert world.tally() == (1, 0, 0)


RECORD_ORDER_BROKEN = {
    "merge_before_the_review": {"merge.at": T(5)},
    "review_after_the_merge": {"review.at": T(25)},
    "delivery_approval_after_the_merge": {"delivery_approval.at": T(25)},
    "approval_before_the_merge": {"approval.at": T(15)},
    "approval_after_the_intent": {"approval.at": T(46)},
}


@pytest.mark.parametrize("name", sorted(RECORD_ORDER_BROKEN))
def test_a_stored_proof_whose_retained_records_are_out_of_order_is_refused_on_every_path(name):
    changes = RECORD_ORDER_BROKEN[name]
    verified = run(edit(build("verified"), changes))
    assert not verified.allowed and verified.proof is None and verified.code in ("refused_ordering", "refused_unbound_input")
    stored = {f"log.0.proof.records.{path}": value for path, value in changes.items()}
    stopped(run(edit(build_repeat(), stored)), "refused_ordering", "proof")
    for stage in GOOD_STEP:
        stopped(run(with_history(build(stage), history_entry(1, -1000, stored))), "refused_unbound_input", "log")


def test_a_held_publication_keeps_the_known_job_facts_beside_the_unknown_ones():
    result = result_record(FACTS)
    for unknown in (("build",), ("build", "deployment"), ("source_head", "target", "actor"), ("started", "finished")):
        evidence = run(failed_partial(*unknown)).evidence
        for name, key in (("started", "started"), ("finished", "finished"), ("source_head", "source_head"), ("target", "result_target"),
                          ("deployment", "deployment"), ("build", "build")):
            assert evidence[key] == ("unknown" if name in unknown else result[name]), (unknown, name)


# ===== rework round 6: five review findings (I1 to I5) =====

# --- I1: a current configuration read is needed at the two write gates only; recovery stands on the authority the intent pinned ---

def after_a_failed_read(receipt: dict, path: str) -> dict:
    """The receipt as a caller builds it when the read of `path` raised: that observation is simply unavailable."""
    try:
        unreadable(path)
    except ConnectionError:
        return edit(receipt, {path: None})
    raise AssertionError("the read did not raise")


CONFLICTS = {"publisher": {"publisher.environment": "staging"}, "permission": {"permission.actor": SOMEONE_ELSE},
             "publish_permission": {"publish_permission.actor": SOMEONE_ELSE}, "fast_forward": {"fast_forward.ancestor": False}}
GATE_READS = [
    (stage, trigger, name)
    for stage, trigger, names in (
        ("intent", "separate", ("permission", "fast_forward", "publisher")),
        ("intent", "branch", ("permission", "fast_forward", "publisher", "publish_permission")),
        ("moved", "separate", ("publish_permission", "publisher")),
    )
    for name in names
]


@pytest.mark.parametrize("stage,trigger,code,action", RECOVERY)
def test_read_only_recovery_needs_no_current_configuration_read_and_decides_the_same(stage, trigger, code, action):
    receipt = build(stage, trigger=trigger)
    with_read, without = run(receipt), run(edit(receipt, {"publisher": None}))
    allowed(without, code, action)
    assert without.proof == with_read.proof and without.evidence["key"] == FACTS.key
    if stage == "verified":
        proof, pinned = without.proof, receipt["log"][0]
        assert (proof["trigger"], proof["scope"], proof["authority"]) == (trigger, {"account": ACCOUNT, "environment": ENVIRONMENT}, pinned["authority"])


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_lost_response_is_reconciled_and_verified_without_the_configuration_read_in_real_fixtures(tmp_path, trigger):
    world = World(tmp_path, mode="succeed_response_lost", trigger=trigger)
    caller = world.caller()
    caller.record_intent()
    if trigger == "branch":
        with pytest.raises(ResponseLost):
            caller.move_live()
        caller.confirm_move()
    else:
        caller.move_live()
        with pytest.raises(ResponseLost):
            caller.publish()
    assert world.tally() == (1, 1, 1) and world.live() == world.facts.merge
    caller.__dict__.clear()
    fresh = world.caller()

    def without_configuration(receipt: dict) -> dict:
        assert receipt["publisher"] is not None
        return after_a_failed_read(receipt, "publisher")

    allowed(run(without_configuration(fresh.receipt("reconcile"))), "await_page_results", "run_page_checks")
    audit = fresh.audit()
    decision = run(without_configuration(fresh.receipt("reconcile", audit)))
    allowed(decision, "verified", "store_proof")
    assert decision.proof == fresh.decide("reconcile", audit).proof and world.tally() == (1, 1, 1)
    fresh.store_proof(decision.proof)
    repeat = fresh.decide("repeat")
    allowed(repeat, "already_verified")
    assert repeat.proof == decision.proof and world.tally() == (1, 1, 1)


@pytest.mark.parametrize("state", ("missing", "stale", "conflicting"))
@pytest.mark.parametrize("stage,trigger,name", GATE_READS)
def test_the_two_write_gates_stay_closed_without_a_current_matching_observation(stage, trigger, name, state):
    receipt = build(stage, trigger=trigger)
    eligible = run(receipt)
    assert eligible.allowed and eligible.action in ("move_live", "publish")
    changes = {"missing": {name: None}, "stale": {f"{name}.at": T(40)}, "conflicting": CONFLICTS[name]}[state]
    decision = run(edit(receipt, changes))
    stopped(decision, "stopped_missing_authority_or_proof")
    assert decision.action == "none"


@pytest.mark.parametrize("variant", ("missing", "stale", "conflicting"))
@pytest.mark.parametrize("trigger", TRIGGERS)
def test_the_move_gate_and_the_dispatch_gate_open_nothing_without_a_current_configuration_read_in_real_fixtures(tmp_path, trigger, variant):
    changes = {"missing": {"publisher": None}, "stale": {"publisher.at": T(40)}, "conflicting": CONFLICTS["publisher"]}[variant]
    world = World(tmp_path, trigger=trigger)
    caller = world.caller()
    caller.record_intent()
    receipt = caller.receipt("reconcile")
    allowed(run(receipt), "move_live_eligible", "move_live")
    decision = run(edit(receipt, changes))
    assert not decision.allowed and decision.action == "none" and decision.code == "stopped_missing_authority_or_proof"
    assert world.tally() == (0, 0, 0) and world.live() == world.facts.l0
    caller.move_live()
    if trigger == "separate":
        receipt = caller.receipt("reconcile")
        allowed(run(receipt), "publish_eligible", "publish")
        decision = run(edit(receipt, changes))
        assert not decision.allowed and decision.action == "none" and decision.code == "stopped_missing_authority_or_proof"
        assert world.tally() == (1, 0, 0)
        caller.publish()
    assert world.tally() == (1, 1, 1)
    allowed(run(edit(caller.receipt("reconcile"), {"publisher": None})), "await_page_results", "run_page_checks")
    assert world.tally() == (1, 1, 1)


@pytest.mark.parametrize("stage,trigger,code,action", RECOVERY)
def test_a_current_read_that_disagrees_with_the_pin_stops_recovery_and_never_replaces_it(stage, trigger, code, action):
    receipt = build(stage, trigger=trigger)
    other = "branch" if trigger == "separate" else "separate"
    for changes in ({"publisher.trigger": other}, {"publisher.account": SOMEONE_ELSE}, {"publisher.environment": "staging"}):
        decision = run(edit(receipt, changes))
        stopped(decision, "stopped_missing_authority_or_proof", "publisher")
        assert decision.evidence["conflicting"] == ["publisher"] and decision.action == "none"
    for field in ("account", "environment"):
        decision = run(edit(receipt, {"publisher": None, f"log.0.scope.{field}": SOMEONE_ELSE}))
        assert not decision.allowed and decision.proof is None and decision.action == "none"
    if stage in ("published", "verified"):
        decision = run(edit(receipt, {"publisher": None, "log.0.authority.publish.actor": SOMEONE_ELSE}))
        assert not decision.allowed and decision.proof is None and decision.action == "none"


# --- I2: a later reading of the same update is checked on its own; history is ordered against the original durable confirmation ---


def with_reread(stage: str, trigger: str, n: int, *, original: tuple = (53, 51), started: int = 59, changed: int | None = None,
                **over: object) -> dict:
    """A recorded attempt whose durable confirmation is at original[0] (the ref changed at original[1]) and that also carries a
    later independent reading of the same update at n."""
    receipt = build(stage, trigger=trigger)
    changes = {"log.0.move": move_entry(FACTS, original[0], changed=original[1]),
               "move": incoming_move(FACTS, n, original[1] if changed is None else changed, **over)}
    if receipt["operation"]["result"] is not None:
        changes["operation.result.started"] = T(started)
    return edit(receipt, changes)


REREAD_TIMES = (53, 54, 59, 64, 70, 79, 81, 90, 105, 130, 500)


def incoming_reread(caller) -> dict:
    """An independent reading of the live update made now, as the receipt's own move record."""
    return {"attempt": caller.world.facts.key, **caller.move_record()}


@pytest.mark.parametrize("n", REREAD_TIMES)
@pytest.mark.parametrize("stage,trigger,code,action", RECOVERY)
def test_a_later_matching_reread_of_the_update_never_becomes_a_historical_prerequisite(stage, trigger, code, action, n):
    receipt = with_reread(stage, trigger, n)
    decision = run(receipt)
    allowed(decision, code, action)
    if stage == "verified":
        assert decision.proof["move"] == receipt["log"][0]["move"] and decision.proof["move"]["at"] == T(53)


@pytest.mark.parametrize("n", (53, 54, 64, 70))
def test_a_matching_reread_before_the_permission_reads_leaves_the_dispatch_gate_open(n):
    allowed(run(with_reread("moved", "separate", n)), "publish_eligible", "publish")


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_later_reread_taken_after_the_publication_began_verifies_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    stored = caller.log.entries()[0]["move"]
    reread = incoming_reread(caller)
    assert reread["at"] > stored["at"] and reread["changed_at"] == stored["changed_at"] and world.tally() == (1, 1, 1)
    audit = caller.audit()
    decision = run(edit(caller.receipt("reconcile", audit), {"move": reread}))
    allowed(decision, "verified", "store_proof")
    assert decision.proof["move"] == stored
    late = incoming_reread(caller)
    allowed(run(edit(caller.receipt("reconcile", audit), {"move": late})), "verified", "store_proof")
    assert world.tally() == (1, 1, 1)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_recorded_attempt_with_a_saved_audit_accepts_later_matching_readbacks_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    audit = caller.audit()
    first = caller.decide("reconcile", audit)
    allowed(first, "verified", "store_proof")
    caller.last_reads = caller.reads("reconcile")
    later = caller.receipt("reconcile", audit)
    assert all(later[name]["at"] > audit["after"]["at"] for name in ("main", "live", "served", "operation"))
    decision = run(later)
    allowed(decision, "verified", "store_proof")
    assert decision.proof == first.proof and world.tally() == (1, 1, 1)
    allowed(run(edit(later, {"move": incoming_reread(caller)})), "verified", "store_proof")
    assert world.tally() == (1, 1, 1)


REREAD_IDENTITY = {
    "another_commit": ({"new": NEWER}, "stopped_stale_head"), "another_old_head": ({"old": STALE}, "stopped_stale_head"),
    "another_ref": ({"ref": PREVIEW_REF}, "stopped_missing_authority_or_proof"),
    "the_main_ref": ({"ref": MAIN_REF}, "stopped_missing_authority_or_proof"),
    "another_repository": ({"repository": "acme/other-site"}, "stopped_missing_authority_or_proof"),
    "another_actor": ({"actor": SOMEONE_ELSE}, "stopped_missing_authority_or_proof"),
    "another_operation": ({"operation": "op-other"}, "stopped_missing_authority_or_proof"),
    "another_action": ({"action": "publish"}, "stopped_missing_authority_or_proof"),
}
REREAD_STAGES = [("published", "separate"), ("verified", "separate"), ("published", "branch"), ("verified", "branch")]


@pytest.mark.parametrize("case", sorted(REREAD_IDENTITY))
@pytest.mark.parametrize("stage,trigger", REREAD_STAGES)
def test_a_reread_of_another_update_never_passes_beside_a_valid_original(stage, trigger, case):
    over, code = REREAD_IDENTITY[case]
    decision = run(with_reread(stage, trigger, 64, **over))
    stopped(decision, code, "move")
    assert decision.action == "none"


@pytest.mark.parametrize("stage,trigger", REREAD_STAGES)
def test_a_reread_that_puts_the_change_at_another_time_is_refused(stage, trigger):
    stopped(run(with_reread(stage, trigger, 64, changed=49)), "refused_ordering", "move")


REREAD_TIMING = {
    "older_than_the_original_confirmation": (52, 51), "before_the_intent": (44, 40), "observed_before_the_change_it_reports": (50, 51),
    "newer_than_the_original_but_before_the_change_it_reports": (54, 58),
}


@pytest.mark.parametrize("case", sorted(REREAD_TIMING))
@pytest.mark.parametrize("stage,trigger", REREAD_STAGES)
def test_a_reread_older_than_the_original_confirmation_or_the_intent_is_refused(stage, trigger, case):
    n, changed = REREAD_TIMING[case]
    stopped(run(with_reread(stage, trigger, n, changed=changed)), "refused_ordering", "timestamps")


@pytest.mark.parametrize("stage", ("published", "verified"))
def test_a_late_reread_offered_instead_of_the_missing_original_confirmation_is_refused_in_separate_mode(stage):
    receipt = edit(build(stage), {"log.0.move": None, "move": incoming_move(FACTS, 64, 48)})
    stopped(run(receipt), "refused_ordering", "timestamps")


def test_a_late_reread_alone_never_verifies_in_branch_mode():
    receipt = edit(build("verified", trigger="branch"), {"log.0.move": None, "move": incoming_move(FACTS, 64, 48)})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    assert decision.evidence["missing"] == ["move"] and decision.action == "none"


def test_a_reread_taken_after_the_permission_reads_or_instead_of_the_original_keeps_the_dispatch_gate_closed():
    for receipt in (with_reread("moved", "separate", 76), edit(build("moved"), {"log.0.move": None, "move": incoming_move(FACTS, 76, 48)})):
        decision = run(receipt)
        assert not decision.allowed and decision.action == "none" and decision.code != "publish_eligible"
        reads = {"publish_permission.at": T(77), "publisher.at": T(77)}
        if receipt["log"][0]["move"] is not None:
            allowed(run(edit(receipt, reads)), "publish_eligible", "publish")


HISTORY_DISORDER = {
    "publication_started_before_the_original_confirmation": {"operation.result.started": T(49)},
    "intent_after_the_original_confirmation": {"log.0.at": T(55)},
    "audit_opened_after_its_window_started": {"audit.before.at": T(95)},
    "audit_closed_before_its_window_ended": {"audit.after.at": T(95)},
    "reads_before_the_publication_ended": {"served.at": T(65)},
    "reads_inside_the_audit": {"live.at": T(95)},
}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("case", sorted(HISTORY_DISORDER))
def test_genuinely_out_of_order_history_is_still_refused_beside_a_valid_reread(case, trigger):
    receipt = with_reread("verified", trigger, 64)
    allowed(run(receipt), "verified", "store_proof")
    stopped(run(edit(receipt, HISTORY_DISORDER[case])), "refused_ordering", "timestamps")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("at", (85, 100, 110, 111, 150, 1000))
def test_reads_taken_at_the_edges_of_a_saved_audit_or_after_it_verify(trigger, at):
    receipt = edit(build("verified", trigger=trigger), {f"{name}.at": T(at) for name in ("main", "live", "served", "operation", "publisher")})
    allowed(run(receipt), "verified", "store_proof")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("at", (91, 95, 99))
@pytest.mark.parametrize("name", ("main", "live", "served", "operation"))
def test_a_read_taken_before_the_end_of_the_page_runs_is_refused(trigger, name, at):
    stopped(run(edit(build("verified", trigger=trigger), {f"{name}.at": T(at)})), "refused_ordering", "timestamps")


# --- I3: ten collected rows beside an unknown or omitted publisher lookup are kept, unverified ---


def ten_rows_kept(decision, receipt: dict) -> None:
    rows = decision.evidence["rows"]
    assert len(rows) == 10 and [row["report"] for row in rows] == [row["report"] for row in receipt["audit"]["pages"]]
    assert all(row["attempt"] == receipt["attempt"]["key"] for row in rows)
    assert decision.proof is None and decision.action == "none" and decision.code != "verified" and not decision.allowed


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", ("intent", "moved", "dispatched", "published", "verified"))
def test_ten_rows_beside_an_unknown_publisher_lookup_are_kept_unverified_at_every_stage(stage, trigger):
    receipt = edit(build(stage, trigger=trigger), {"audit": audit_record(FACTS), "operation": operation_record(FACTS, "unknown", 80)})
    decision = run(receipt)
    assert decision.code == "stopped_publication", (decision.code, decision.detail)
    ten_rows_kept(decision, receipt)
    evidence = decision.evidence
    assert all(not row["pass"] and any("publisher" in text for text in row["problems"]) for row in evidence["rows"])
    assert evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]}
    assert evidence["provider_reported"]["state"] == "unknown" and "reported by the publisher" in evidence["provider_reported"]["note"]
    assert "deployment" not in evidence and "build" not in evidence


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", ("intent", "moved", "dispatched", "published", "verified"))
def test_ten_rows_with_the_publisher_lookup_omitted_are_kept_unverified_at_every_stage(stage, trigger):
    receipt = edit(build(stage, trigger=trigger), {"audit": audit_record(FACTS), "operation": None})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    ten_rows_kept(decision, receipt)
    assert all(not row["pass"] for row in decision.evidence["rows"])
    assert decision.evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]} and "provider_reported" not in decision.evidence


@pytest.mark.parametrize("state", ("absent", "queued", "running", "failed"))
@pytest.mark.parametrize("stage", ("moved", "dispatched", "published"))
def test_a_genuinely_premature_audit_is_still_refused(stage, state):
    receipt = edit(build(stage), {"audit": audit_record(FACTS), "operation": operation_record(FACTS, state, 80)})
    stopped(run(receipt), "refused_ordering", "audit")


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_an_unknown_publisher_lookup_keeps_the_collected_rows_and_nothing_else_happens_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    audit = caller.audit()
    done = world.tally()
    assert done == (1, 1, 1)
    receipt = edit(caller.receipt("reconcile", audit), {"operation.state": "unknown", "operation.result": None})
    decision = run(receipt)
    assert decision.code == "stopped_publication"
    ten_rows_kept(decision, receipt)
    assert decision.evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]}
    assert world.tally() == done and world.live() == world.facts.merge
    allowed(caller.decide("reconcile", audit), "verified", "store_proof")
    assert world.tally() == done


# --- I4: an explicitly unavailable opening observation keeps the collected rows, unverified ---


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_an_unavailable_opening_observation_keeps_the_ten_rows_unverified(trigger):
    receipt = edit(build("verified", trigger=trigger), {"audit.before": None})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "audit")
    ten_rows_kept(decision, receipt)
    evidence = decision.evidence
    assert evidence["opening_public"] == "unknown" and "closing_public" not in evidence and evidence["missing"] == ["audit.before"]
    assert evidence["verification"] == {"state": "unverified", "unknown": ["audit.before"]} and evidence["closing_live"] == FACTS.merge
    both = run(edit(receipt, {"audit.after": None}))
    stopped(both, "stopped_missing_authority_or_proof", "audit")
    ten_rows_kept(both, receipt)
    assert both.evidence["missing"] == ["audit.before", "audit.after"] and both.evidence["opening_public"] == both.evidence["closing_public"] == "unknown"
    assert both.evidence["verification"] == {"state": "unverified", "unknown": ["audit.before", "audit.after"]}
    for more, names in (({"audit.live": None}, ["audit.before", "audit.live"]), ({"audit.after": None, "audit.live": None}, ["audit.before", "audit.after", "audit.live"])):
        wider = run(edit(receipt, more))
        stopped(wider, "stopped_missing_authority_or_proof", "audit")
        ten_rows_kept(wider, receipt)
        assert wider.evidence["missing"] == names and wider.evidence["verification"] == {"state": "unverified", "unknown": names}


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_an_unavailable_opening_observation_is_kept_beside_every_other_stop_and_an_earlier_stop_also_leaves_the_publisher_unestablished(trigger):
    receipt = edit(build("verified", trigger=trigger), {"audit.before": None})
    for changes, code, step, unknown in (
        ({"served.build": "build-9"}, "stopped_publication", "readback", ["audit.before", "publisher"]),
        ({"live.head": NEWER}, "stopped_stale_head", "live", ["audit.before", "publisher"]),
        ({"operation": None}, "stopped_missing_authority_or_proof", "operation", ["audit.before", "publisher"]),
        ({"audit.pages.2.scores.seo": 0.99, "audit.before": None}, "stopped_missing_authority_or_proof", "audit", ["audit.before"]),
    ):
        decision = run(edit(receipt, changes))
        stopped(decision, code, step)
        ten_rows_kept(decision, receipt)
        assert decision.evidence["verification"] == {"state": "unverified", "unknown": unknown}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("field, value", (("build", "build-2"), ("deployment", "deploy-2"), ("heads", [NEWER])))
def test_a_mismatching_closing_readback_is_still_reported_beside_an_unavailable_opening_one(trigger, field, value):
    receipt = edit(build("verified", trigger=trigger), {"audit.before": None, f"audit.after.{field}": value})
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "audit")
    ten_rows_kept(decision, receipt)
    evidence = decision.evidence
    assert evidence["audit_readback"] == {"boundary": "after", **{"heads": [FACTS.merge], "deployment": DEPLOY, "build": BUILD, field: value}}
    assert evidence["verification"] == {"state": "unverified", "unknown": ["audit.before"], "conflicting": ["audit.after"]}


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_an_opening_read_that_raised_keeps_the_rows_unverified_and_changes_nothing_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    audit = caller.audit()
    done = world.tally()
    assert done == (1, 1, 1)
    receipt = after_a_failed_read(caller.receipt("reconcile", audit), "audit.before")
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "audit")
    ten_rows_kept(decision, receipt)
    assert decision.evidence["opening_public"] == "unknown"
    assert decision.evidence["verification"] == {"state": "unverified", "unknown": ["audit.before"]}
    assert world.tally() == done and world.live() == world.facts.merge
    allowed(caller.decide("reconcile", audit), "verified", "store_proof")
    assert world.tally() == done


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_malformed_opening_observation_is_invalid_input_not_an_unavailable_one(trigger):
    receipt = build("verified", trigger=trigger)
    opening = receipt["audit"]["before"]
    for value in ("unavailable", "", 0, -1, True, [], {}, b"x", "a\x00b", "café-日本", {**opening, "unknown_extra_key": 1}, DROP):
        stopped(run(edit(receipt, {"audit.before": value})), "refused_invalid_input", "shape")
    for name in opening:
        stopped(run(edit(receipt, {f"audit.before.{name}": DROP})), "refused_invalid_input", "shape")
    for heads in ([], [FACTS.merge] * 201, ["G" * 40], [""]):
        stopped(run(edit(receipt, {"audit.before.heads": heads})), "refused_invalid_input", "shape")
    for name in ("origin", "at", "heads"):
        for label, value in HOSTILE_TEXT.items():
            stopped(run(edit(receipt, {f"audit.before.{name}": value})), "refused_invalid_input", "shape")
    stopped(run(edit(build_repeat(trigger=trigger), {"log.0.proof.audit.before": None})), "refused_invalid_input", "shape")


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_an_opening_observation_of_another_attempt_or_origin_is_refused_whole(trigger):
    receipt = build("verified", trigger=trigger)
    stopped(run(edit(receipt, {"audit.before.attempt": OTHER_KEY})), "refused_unbound_input")
    stopped(run(edit(receipt, {"audit.before.origin": PREVIEW})), "refused_unbound_input")


def test_a_version_five_receipt_or_stored_record_is_refused_cleanly_and_never_migrated():
    for receipt in [build(stage, trigger=trigger) for stage in STAGES for trigger in TRIGGERS] + [build_repeat(), build_repeat(trigger="branch")]:
        stopped(run(edit(receipt, {"version": 5})), "refused_invalid_input", "shape")
    for name, (receipt, changes) in {
        "a_version_five_log_entry": (build("intent"), {"log.0.version": 5}),
        "a_version_five_log_entry_of_a_dispatched_attempt": (build("dispatched"), {"log.0.version": 5}),
        "a_version_five_log_entry_of_a_repeat": (build_repeat(), {"log.0.version": 5}),
        "a_version_five_log_entry_beside_an_unavailable_opening": (build("verified"), {"log.0.version": 5, "audit.before": None}),
    }.items():
        decision = run(edit(receipt, changes))
        assert decision.code == "refused_invalid_input" and decision.evidence["step"] == "shape" and not decision.allowed, name
    assert run(build("verified")).allowed and run(build_repeat()).allowed


# --- I5: a failed page that gave no response keeps the run metadata that was supplied, in every output that carries rows ---

RUN_METADATA = ("requested_url", "source", "at", "lighthouse", "browser")


def reportless(receipt: dict, index: int = 4) -> dict:
    return edit(receipt, {f"audit.pages.{index}.{name}": value for name, value in
                          {"outcome": "failure", "report": None, "report_missing": "connection-timeout", "scores": {}, **NO_RESPONSE}.items()})


def keeps_the_run_metadata(decision, receipt: dict, index: int = 4) -> None:
    supplied, row = receipt["audit"]["pages"][index], decision.evidence["rows"][index]
    assert all(supplied[name] is not None for name in RUN_METADATA)
    assert {name: row[name] for name in RUN_METADATA} == {name: supplied[name] for name in RUN_METADATA}
    assert not row["pass"] and row["report"] is None and row["report_missing"] == "connection-timeout"
    assert row["response"] == {"final_url": "unknown", "status": "unknown", "build": "unknown"} and row["content"]["state"] == "unknown"
    for each, page in zip(decision.evidence["rows"], receipt["audit"]["pages"]):
        assert {name: each[name] for name in RUN_METADATA} == {name: page[name] for name in RUN_METADATA}


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_failed_page_without_a_response_keeps_its_supplied_run_metadata(trigger):
    receipt = reportless(build("verified", trigger=trigger))
    decision = run(receipt)
    stopped(decision, "stopped_page_check", "pages")
    keeps_the_run_metadata(decision, receipt)
    assert sum(row["pass"] for row in decision.evidence["rows"]) == 9


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("case", sorted(STOP_CHANGES))
def test_every_stop_that_carries_rows_keeps_the_run_metadata_of_a_failed_page(case, trigger):
    receipt = reportless(build("verified", trigger=trigger))
    decision = run(edit(receipt, STOP_CHANGES[case]))
    assert not decision.allowed and decision.proof is None
    keeps_the_run_metadata(decision, receipt)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_the_run_metadata_survives_an_unknown_lookup_an_omitted_lookup_and_an_unavailable_opening(trigger):
    receipt = reportless(build("verified", trigger=trigger))
    for changes in ({"operation": None}, {"operation": operation_record(FACTS, "unknown", 80)}, {"audit.before": None},
                    {"audit.before": None, "audit.after": None}, {"audit.live": None}):
        decision = run(edit(receipt, changes))
        assert not decision.allowed and decision.proof is None
        keeps_the_run_metadata(decision, receipt)


def test_a_page_that_gave_no_response_keeps_its_run_metadata_in_real_fixtures(tmp_path):
    world, caller = run_to_publication(tmp_path)
    caller.publish()
    world.site.unreachable = {"/contact/"}
    audit = caller.audit()
    audit["pages"] = [timeout_row(world.site, row) for row in audit["pages"]]
    decision = caller.decide("reconcile", audit)
    stopped(decision, "stopped_page_check", "pages")
    supplied = {(row["page"], row["form_factor"]): row for row in audit["pages"]}
    down = [row for row in decision.evidence["rows"] if row["page"] == "/contact/"]
    assert len(down) == 2
    for row in down:
        assert not row["pass"] and row["report"] is None and row["report_missing"] == "connection-timeout"
        assert {name: row[name] for name in RUN_METADATA} == {name: supplied[(row["page"], row["form_factor"])][name] for name in RUN_METADATA}
        assert row["requested_url"] == ORIGIN + "/contact/" and row["response"]["final_url"] == "unknown"
    assert world.tally() == (1, 1, 1)


# --- J1 (round 7): a write gate opens only on what the recorded attempt already holds; an incoming confirmation is recorded first ---


def recorded(move: dict) -> dict:
    """An incoming confirmation as the attempt's entry stores it: the same observation without the receipt's attempt key."""
    return {name: value for name, value in move.items() if name != "attempt"}


def unrecorded_incoming(move_at: int = 52):
    """A recorded attempt whose live move landed and whose independent confirmation only arrives with the request."""
    return edit(build("moved"), {"log.0.move": None, "move": incoming_move(FACTS, move_at, 48)})


def test_an_incoming_confirmation_alone_never_makes_the_dispatch_eligible_and_the_caller_is_told_to_record_it():
    receipt = unrecorded_incoming()
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    assert decision.action == "none" and decision.evidence["missing"] == ["move"]
    assert decision.evidence["record_move"] == recorded(receipt["move"]) and "attempt" not in decision.evidence["record_move"] and "record" in decision.detail
    allowed(run(edit(receipt, {"log.0.move": recorded(receipt["move"])})), "publish_eligible", "publish")


def test_an_incoming_confirmation_stays_refused_with_every_fresh_read_current_and_with_none_supplied():
    receipt = unrecorded_incoming()
    for changes in ({"publish_permission.at": T(79), "publisher.at": T(79)}, {"main.at": T(90)}, {"log.0.at": T(46)}):
        decision = run(edit(receipt, changes))
        assert not decision.allowed and decision.action == "none" and decision.code != "publish_eligible"
    bare = run(edit(receipt, {"move": None}))
    stopped(bare, "stopped_missing_authority_or_proof", "move")
    assert "lookup" in bare.evidence and "record_move" not in bare.evidence and bare.action == "none"


def test_an_incoming_confirmation_alone_never_opens_the_dispatch_in_real_fixtures_and_a_lost_response_is_reconciled(tmp_path):
    world = World(tmp_path, mode="succeed_response_lost")
    caller = world.caller()
    caller.record_intent()
    caller.move_live(confirm=False)
    incoming = incoming_reread(caller)
    assert caller.log.entries()[0]["move"] is None and world.tally() == (1, 0, 0)
    decision = run(edit(caller.receipt("reconcile"), {"move": incoming}))
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    assert decision.evidence["record_move"] == recorded(incoming) and decision.action == "none" and world.tally() == (1, 0, 0)
    caller.log.update(world.facts.key, move=recorded(incoming))
    allowed(caller.decide("reconcile"), "publish_eligible", "publish")
    for changes in ({"publisher": None}, {"publisher.at": T(40)}, {"publish_permission": None}, {"publish_permission.at": T(40)}, CONFLICTS["publisher"]):
        stopped(run(edit(caller.receipt("reconcile"), changes)), "stopped_missing_authority_or_proof")
    assert world.tally() == (1, 0, 0)
    with pytest.raises(ResponseLost):
        caller.publish()
    assert world.tally() == (1, 1, 1) and caller.log.entries()[0]["issued"] == ["move_live", "publish"]
    caller.__dict__.clear()
    fresh = world.caller()
    again = incoming_reread(fresh)
    assert again["at"] > recorded(incoming)["at"] and again["changed_at"] == incoming["changed_at"]
    allowed(run(edit(fresh.receipt("reconcile"), {"move": again})), "await_page_results", "run_page_checks")
    audit = fresh.audit()
    decision = run(edit(fresh.receipt("reconcile", audit), {"move": incoming_reread(fresh)}))
    allowed(decision, "verified", "store_proof")
    assert decision.proof["move"] == recorded(incoming) and world.tally() == (1, 1, 1)
    fresh.store_proof(decision.proof)
    allowed(fresh.decide("repeat"), "already_verified")
    assert world.tally() == (1, 1, 1) and world.live() == world.facts.merge


def test_in_branch_mode_an_unrecorded_confirmation_holds_the_page_checks_until_it_is_recorded_in_real_fixtures(tmp_path):
    world = World(tmp_path, mode="succeed_response_lost", trigger="branch")
    caller = world.caller()
    caller.record_intent()
    with pytest.raises(ResponseLost):
        caller.move_live(confirm=False)
    assert world.tally() == (1, 1, 1) and caller.log.entries()[0]["move"] is None
    caller.__dict__.clear()
    fresh = world.caller()
    incoming = incoming_reread(fresh)
    decision = run(edit(fresh.receipt("reconcile"), {"move": incoming}))
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    assert decision.evidence["record_move"] == recorded(incoming) and decision.action == "none"
    fresh.log.update(world.facts.key, move=recorded(incoming))
    allowed(fresh.decide("reconcile"), "await_page_results", "run_page_checks")
    allowed(fresh.decide("reconcile", fresh.audit()), "verified", "store_proof")
    assert world.tally() == (1, 1, 1)


UNRECORDED_PLACES = {
    "move_gate": (lambda trigger: edit(build("intent", trigger=trigger), {"move": incoming_move(FACTS, 52, 48)}),
                  {"separate": ("refused_ordering", "move"), "branch": ("refused_ordering", "move")}),
    "dispatch_gate": (lambda trigger: edit(build("moved", trigger=trigger), {"log.0.move": None, "move": incoming_move(FACTS, 52, 48)}),
                      {"separate": ("stopped_missing_authority_or_proof", "move"), "branch": ("await_publication", None)}),
    "page_checks": (lambda trigger: edit(build("published", trigger=trigger), {"log.0.move": None, "move": incoming_move(FACTS, 57, 48)}),
                    {"separate": ("stopped_missing_authority_or_proof", "move"), "branch": ("stopped_missing_authority_or_proof", "move")}),
    "verification": (lambda trigger: edit(build("verified", trigger=trigger), {"log.0.move": None, "move": incoming_move(FACTS, 57, 48)}),
                     {"separate": ("stopped_missing_authority_or_proof", "move"), "branch": ("stopped_missing_authority_or_proof", "move")}),
    "repeat": (lambda trigger: edit(build_repeat(trigger=trigger), {"move": incoming_move(FACTS, 150, 48)}),
               {"separate": ("refused_unbound_input", "evidence_set"), "branch": ("refused_unbound_input", "evidence_set")}),
}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("place", sorted(UNRECORDED_PLACES))
def test_no_step_is_offered_on_an_incoming_confirmation_alone_in_either_trigger_mode(place, trigger):
    build_receipt, expected = UNRECORDED_PLACES[place]
    decision = run(build_receipt(trigger))
    code, step = expected[trigger]
    assert decision.code == code and (step is None or decision.evidence["step"] == step), (decision.code, decision.detail)
    assert decision.action in ("none", "observe_publication") and decision.proof is None and decision.code not in ("publish_eligible", "move_live_eligible", "verified")


# --- J2 (round 7): the audit-running guard ends with the page runs; a matching closing sample is its own top-level readback ---

CLOSURE_ORDERS = {"live_sample_first": (110, 105), "public_sample_first": (105, 110)}  # (public closing at, live closing at)


def reused_closings(trigger: str, after: int, live: int) -> dict:
    """A verified receipt whose top-level public and live readbacks are the audit's own closing samples, taken at separate times."""
    receipt = edit(build("verified", trigger=trigger), {"audit.after.at": T(after), "audit.live.at": T(live)})
    return edit(receipt, {"served": copy.deepcopy(receipt["audit"]["after"]), "live": copy.deepcopy(receipt["audit"]["live"])})


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("order", sorted(CLOSURE_ORDERS))
def test_a_matching_closing_sample_serves_as_its_own_top_level_readback_whichever_closes_last(order, trigger):
    after, live = CLOSURE_ORDERS[order]
    receipt = reused_closings(trigger, after, live)
    assert (receipt["served"]["at"], receipt["live"]["at"]) == (T(after), T(live))
    decision = run(receipt)
    allowed(decision, "verified", "store_proof")
    proof = decision.proof
    assert proof["verified_at"] == T(max(after, live))
    assert (proof["audit"]["after"]["at"], proof["audit"]["live"]["at"]) == (T(after), T(live))


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("order", sorted(CLOSURE_ORDERS))
def test_the_later_closing_sample_stays_the_verification_time_and_the_repeat_floor_when_each_is_a_top_level_readback(order, trigger):
    after, live = CLOSURE_ORDERS[order]
    verified = reused_closings(trigger, after, live)
    closing = max(after, live)
    for at in (min(after, live), closing - 1, closing):
        stopped(run(repeat_from(verified, at=at)), "stopped_missing_authority_or_proof", "main")
    allowed(run(repeat_from(verified, at=closing + 1)), "already_verified")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("at", (101, 105, 109))
@pytest.mark.parametrize("name", ("main", "live", "served", "operation"))
def test_a_read_taken_after_the_page_runs_ended_but_before_the_later_closing_sample_verifies(name, at, trigger):
    allowed(run(edit(build("verified", trigger=trigger), {f"{name}.at": T(at)})), "verified", "store_proof")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("order", sorted(CLOSURE_ORDERS))
@pytest.mark.parametrize("at", (91, 95, 99))
@pytest.mark.parametrize("name", ("main", "live", "served", "operation"))
def test_a_read_taken_before_the_end_of_the_page_runs_is_refused_even_beside_matching_closing_samples(name, at, order, trigger):
    after, live = CLOSURE_ORDERS[order]
    stopped(run(edit(reused_closings(trigger, after, live), {f"{name}.at": T(at)})), "refused_ordering", "timestamps")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("order", sorted(CLOSURE_ORDERS))
def test_a_closing_sample_taken_before_the_page_runs_ended_or_conflicting_is_still_refused_as_a_top_level_readback(order, trigger):
    after, live = CLOSURE_ORDERS[order]
    receipt = reused_closings(trigger, after, live)
    early_public = edit(receipt, {"audit.after.at": T(95), "served.at": T(95)})
    stopped(run(early_public), "refused_ordering", "timestamps")
    early_live = edit(receipt, {"audit.live.at": T(95), "live.at": T(95)})
    stopped(run(early_live), "refused_ordering", "timestamps")
    stopped(run(edit(receipt, {"live.head": STALE, "audit.live.head": STALE})), "stopped_stale_head", "live")
    stopped(run(edit(receipt, {"served.build": "build-other"})), "stopped_publication", "readback")
    stopped(run(edit(receipt, {"audit.after.build": "build-other", "served.build": "build-other"})), "stopped_publication", "readback")
    stopped(run(edit(receipt, {"audit.after.build": "build-other"})), "stopped_page_check", "audit")


BOUNDARY_PLACES = {
    "current_reads_against_the_page_runs": (lambda trigger: edit(build("verified", trigger=trigger), {"main.at": T(95)}), "refused_ordering", "timestamps"),
    "closing_samples_against_the_page_run_end": (lambda trigger: edit(build("verified", trigger=trigger), {"audit.live.at": T(99)}), "refused_ordering", "timestamps"),
    "opening_readback_against_the_page_run_start": (lambda trigger: edit(build("verified", trigger=trigger), {"audit.before.at": T(95)}), "refused_ordering", "timestamps"),
    "reads_against_the_publication": (lambda trigger: edit(build("verified", trigger=trigger), {"served.at": T(65)}), "refused_ordering", "timestamps"),
    "repeat_floor": (lambda trigger: repeat_from(edit(reused_closings(trigger, 105, 110), {}), at=110), "stopped_missing_authority_or_proof", "main"),
}
BOUNDARY_GOOD = {
    "current_reads_against_the_page_runs": lambda trigger: edit(build("verified", trigger=trigger), {"main.at": T(105)}),
    "closing_samples_against_the_page_run_end": lambda trigger: edit(build("verified", trigger=trigger), {"audit.live.at": T(100), "audit.after.at": T(111)}),
    "opening_readback_against_the_page_run_start": lambda trigger: edit(build("verified", trigger=trigger), {"audit.before.at": T(90)}),
    "reads_against_the_publication": lambda trigger: edit(build("verified", trigger=trigger), {"served.at": T(71)}),
    "repeat_floor": lambda trigger: repeat_from(reused_closings(trigger, 105, 110), at=111),
}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("place", sorted(BOUNDARY_PLACES))
def test_every_place_that_classifies_an_observation_against_a_time_boundary_refuses_the_early_one_and_keeps_the_edge(place, trigger):
    make, code, step = BOUNDARY_PLACES[place]
    stopped(run(make(trigger)), code, step)
    good = run(BOUNDARY_GOOD[place](trigger))
    assert good.allowed and good.code in ("verified", "already_verified"), (place, good.code, good.detail)


# --- J3 (round 7): a lookup after the completed audit that cannot prove success keeps the ten bound rows, unverified ---

def late_lookups(full: dict) -> dict:
    return {
        "failed": ("failed", None),
        "failed_with_job_facts_and_no_build": ("failed", {**full, "build": None}),
        "queued": ("queued", None),
        "running": ("running", None),
        "absent": ("absent", None),
        "unknown": ("unknown", None),
        "unknown_with_residual_details": ("unknown", dict(full)),
        "unknown_with_a_missing_fact": ("unknown", {**full, "build": None}),
        "succeeded_with_the_build_unavailable": ("succeeded", {**full, "build": None}),
        "succeeded_with_the_deployment_unavailable": ("succeeded", {**full, "deployment": None}),
        "succeeded_with_the_finish_unavailable": ("succeeded", {**full, "finished": None}),
        "succeeded_without_a_result": ("succeeded", None),
    }


LATE_LOOKUPS = late_lookups(result_record(FACTS))


def provider_facts_kept(decision, state: str, result: dict | None) -> None:
    reported = decision.evidence["provider_reported"]
    assert reported["state"] == state and "reported by the publisher" in reported["note"]
    for fact, value in (result or {}).items():
        assert reported[fact] == ("unknown" if value is None else value), fact


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", sorted(LATE_LOOKUPS))
def test_a_lookup_after_the_completed_audit_that_cannot_prove_success_keeps_the_ten_rows_unverified(name, trigger):
    state, result = LATE_LOOKUPS[name]
    receipt = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, 120, result)})
    decision = run(receipt)
    assert decision.code == "stopped_publication", (decision.code, decision.detail)
    ten_rows_kept(decision, receipt)
    evidence = decision.evidence
    assert all(not row["pass"] and any("publisher" in text for text in row["problems"]) for row in evidence["rows"])
    assert evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]}
    provider_facts_kept(decision, state, result)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("state", ("failed", "running", "absent", "unknown"))
@pytest.mark.parametrize("at", (101, 105, 111, 150))
def test_a_lookup_taken_any_time_after_the_page_runs_ended_keeps_the_rows(at, state, trigger):
    receipt = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, at)})
    decision = run(receipt)
    assert decision.code == "stopped_publication", (decision.code, decision.detail)
    ten_rows_kept(decision, receipt)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("state", ("failed", "queued", "running", "absent"))
@pytest.mark.parametrize("at", (80, 84, 85, 86, 95, 99, 100))
def test_a_lookup_that_is_not_strictly_after_the_page_runs_is_still_a_premature_audit(at, state, trigger):
    decision = run(edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, at)}))
    assert decision.code == "refused_ordering" and decision.evidence["step"] in ("audit", "timestamps"), (decision.code, decision.detail)
    assert not decision.allowed and "rows" not in decision.evidence


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_partial_answer_that_is_not_after_the_audit_or_has_no_audit_is_still_invalid_input(trigger):
    partial = {**result_record(FACTS), "build": None}
    for state in ("succeeded", "unknown"):
        before = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, 80, partial)})
        stopped(run(before), "refused_invalid_input", "shape")
        at_the_edge = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, 100, partial)})
        stopped(run(at_the_edge), "refused_invalid_input", "shape")
        no_audit = edit(build("published", trigger=trigger), {"operation": operation_record(FACTS, state, 80, partial)})
        stopped(run(no_audit), "refused_invalid_input", "shape")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", ("failed", "running", "absent", "succeeded_with_the_build_unavailable"))
def test_malformed_or_unbound_row_evidence_beside_a_later_lookup_is_still_refused(name, trigger):
    state, result = LATE_LOOKUPS[name]
    later = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, 120, result)})
    stopped(run(edit(later, {"audit.pages.0.status": None})), "refused_invalid_input", "shape")
    stopped(run(edit(later, {"audit.pages.3.scores": "not scores"})), "refused_invalid_input", "shape")
    stopped(run(edit(later, {"audit.pages.4.attempt": "another-attempt"})), "refused_unbound_input")
    stopped(run(edit(later, {"audit.pages": []})), "stopped_publication")
    assert run(edit(later, {"audit.pages": []})).evidence["rows"] == []


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_later_unusable_lookup_keeps_the_collected_rows_and_nothing_else_happens_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    audit = caller.audit()
    done = world.tally()
    assert done == (1, 1, 1)
    lookups = late_lookups(caller.receipt("reconcile", audit)["operation"]["result"])
    for name in sorted(lookups):
        state, result = lookups[name]
        later = operation_record(world.facts, state, world.clock.tick(), result)
        receipt = edit(caller.receipt("reconcile", audit), {"operation": later})
        decision = run(receipt)
        assert decision.code == "stopped_publication", (name, decision.code, decision.detail)
        ten_rows_kept(decision, receipt)
        assert decision.evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]}
        provider_facts_kept(decision, state, result)
        assert world.tally() == done and world.live() == world.facts.merge, name
    allowed(caller.decide("reconcile", audit), "verified", "store_proof")
    assert world.tally() == done


# --- J4 (round 7): rows pass only against an identity the operation, authority, live and public gates established ---

UNESTABLISHED = {
    "unknown_operation_with_residual_details": ({"operation.state": "unknown"}, "stopped_publication", "publication"),
    "wrong_publisher_scope": ({"operation.account": "another-account"}, "stopped_publication", "operation"),
    "wrong_publisher_environment": ({"operation.environment": "another-environment"}, "stopped_publication", "operation"),
    "wrong_actor": ({"operation.result.actor": SOMEONE_ELSE}, "stopped_publication", "result"),
    "wrong_revision": ({"operation.result.source_head": NEWER}, "stopped_publication", "result"),
    "wrong_production_target": ({"operation.result.target": "https://another.example"}, "stopped_publication", "result"),
    "missing_move_proof": ({"log.0.move": None}, "stopped_missing_authority_or_proof", "move"),
    "missing_served_proof": ({"served": None}, "stopped_missing_authority_or_proof", "served"),
    "conflicting_served_build": ({"served.build": "build-9"}, "stopped_publication", "readback"),
    "conflicting_served_deployment": ({"served.deployment": "deploy-9"}, "stopped_publication", "readback"),
    "conflicting_served_head": ({"served.heads": [NEWER]}, "stopped_publication", "readback"),
    "live_not_at_the_merge": ({"live.head": NEWER}, "stopped_stale_head", "live"),
    "an_authority_pin_for_another_revision": ({"log.0.authority.publish.revision": NEWER}, "stopped_missing_authority_or_proof", "live"),
    "a_succeeded_operation_without_its_result": ({"operation.result": None}, "stopped_publication", "publication"),
}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", sorted(UNESTABLISHED))
def test_a_stop_before_the_identity_is_established_keeps_ten_unverified_rows_and_labels_the_publisher_fields(name, trigger):
    changes, code, step = UNESTABLISHED[name]
    receipt = edit(build("verified", trigger=trigger), changes)
    decision = run(receipt)
    stopped(decision, code, step)
    ten_rows_kept(decision, receipt)
    evidence = decision.evidence
    assert not any(row["pass"] for row in evidence["rows"]), name
    assert all(any("publisher" in text for text in row["problems"]) for row in evidence["rows"]), name
    assert evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]}
    operation = receipt["operation"]
    reported = evidence["provider_reported"]
    assert reported["state"] == operation["state"] and "reported by the publisher" in reported["note"]
    for fact, value in (operation["result"] or {}).items():
        assert reported[fact] == ("unknown" if value is None else value)


STOP_PLACES = {
    "operation_gate": ({"operation.result.actor": SOMEONE_ELSE}, "stopped_publication", False, ["publisher"]),
    "authority_gate": ({"log.0.authority.publish.revision": NEWER}, "stopped_missing_authority_or_proof", False, ["publisher"]),
    "move_proof_gate": ({"log.0.move": None}, "stopped_missing_authority_or_proof", False, ["publisher"]),
    "live_gate": ({"live.head": NEWER}, "stopped_stale_head", False, ["publisher"]),
    "public_identity_gate": ({"served.build": "build-9"}, "stopped_publication", False, ["publisher"]),
    "audit_readback_gate": ({"audit.after.build": "build-9"}, "stopped_page_check", False, ["conflicting audit.after"]),
    "audit_missing_readback_gate": ({"audit.before": None}, "stopped_missing_authority_or_proof", False, ["audit.before"]),
    "audit_live_gate": ({"audit.live.head": NEWER}, "stopped_stale_head", False, ["conflicting audit.live"]),
    "audit_missing_live_gate": ({"audit.live": None}, "stopped_missing_authority_or_proof", False, ["audit.live"]),
    "page_gate": ({"audit.pages.2.scores.seo": 0.99}, "stopped_page_check", True, None),
}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("place", sorted(STOP_PLACES))
def test_every_place_that_builds_a_stop_projection_of_rows_passes_them_only_against_an_established_identity(place, trigger):
    changes, code, established, unknown = STOP_PLACES[place]
    receipt = edit(build("verified", trigger=trigger), changes)
    decision = run(receipt)
    assert decision.code == code, (decision.code, decision.detail)
    rows = decision.evidence["rows"]
    assert len(rows) == 10 and decision.proof is None and not decision.allowed
    if established:
        assert sum(row["pass"] for row in rows) >= 9 and "verification" not in decision.evidence
    else:
        conflicting = [name.split(" ")[1] for name in unknown if name.startswith("conflicting ")]
        expected = {"state": "unverified", "unknown": [name for name in unknown if not name.startswith("conflicting ")],
                    **({"conflicting": conflicting} if conflicting else {})}
        assert not any(row["pass"] for row in rows) and decision.evidence["verification"] == expected


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_the_verified_projection_and_the_stored_proof_still_pass_all_ten_rows_against_the_established_identity(trigger):
    decision = run(build("verified", trigger=trigger))
    allowed(decision, "verified", "store_proof")
    assert len(decision.proof["rows"]) == 10 and all(row["outcome"] == "success" for row in decision.proof["rows"])
    allowed(run(repeat_from(build("verified", trigger=trigger))), "already_verified")


# --- J3 sibling (round 7): a repeat's fresh lookup that cannot prove the publication keeps the stored proof as history ---


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", sorted(LATE_LOOKUPS))
def test_a_repeat_whose_fresh_lookup_cannot_prove_the_publication_keeps_the_stored_ten_rows_as_history(name, trigger):
    base = repeat_from(build("verified", trigger=trigger), at=130)
    state, result = late_lookups(base["operation"]["result"])[name]
    decision = run(edit(base, {"operation.state": state, "operation.result": result}))
    assert decision.code == "stopped_publication", (decision.code, decision.detail)
    assert not decision.allowed and decision.proof is None and decision.action == "none"
    history = decision.evidence["historical_proof"]
    assert history == base["log"][0]["proof"] and len(history["rows"]) == 10
    provider_facts_kept(decision, state, result)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("state", ("succeeded", "unknown"))
@pytest.mark.parametrize("at", (80, 95, 100))
def test_a_repeat_with_a_partial_lookup_that_is_not_after_the_stored_audit_is_still_invalid_input(at, state, trigger):
    base = repeat_from(build("verified", trigger=trigger), at=130)
    partial = {**base["operation"]["result"], "build": None}
    stopped(run(edit(base, {"operation.state": state, "operation.result": partial, "operation.at": T(at)})), "refused_invalid_input", "shape")


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_repeat_keeps_the_stored_proof_beside_every_unusable_lookup_and_adds_no_publication_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    verified = caller.decide("reconcile", caller.audit())
    allowed(verified, "verified", "store_proof")
    caller.store_proof(verified.proof)
    done = world.tally()
    assert done == (1, 1, 1)
    base = caller.receipt("repeat")
    for name, (state, result) in sorted(late_lookups(base["operation"]["result"]).items()):
        decision = run(edit(base, {"operation.state": state, "operation.result": result}))
        assert decision.code == "stopped_publication", (name, decision.code, decision.detail)
        assert decision.evidence["historical_proof"] == verified.proof and not decision.allowed and decision.proof is None
        provider_facts_kept(decision, state, result)
        assert world.tally() == done and world.live() == world.facts.merge, name
    again = caller.decide("repeat")
    allowed(again, "already_verified")
    assert again.proof == verified.proof and world.tally() == done


# --- round 7: per-input edge cases of the new and changed inputs (empty, NUL and multibyte text, zero, negative, missing) ---

BAD_VALUES = {"empty": "", "nul": "a\x00b", "multibyte": "ünï‮日本", "zero": 0, "negative": -1, "missing": None}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
def test_a_malformed_incoming_confirmation_is_refused_and_never_offered_for_recording(kind, trigger):
    move = incoming_move(FACTS, 52, 48)
    for field in sorted(set(move) - {"attempt"}):
        decision = run(edit(build("moved", trigger=trigger), {"log.0.move": None, "move": {**move, field: BAD_VALUES[kind]}}))
        assert decision.code == "refused_invalid_input" and not decision.allowed and "record_move" not in decision.evidence, (field, decision.code)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
def test_a_malformed_time_beside_reused_closing_samples_is_invalid_input(kind, trigger):
    for path in ("audit.batch.end", "audit.live.at", "audit.after.at", "main.at"):
        stopped(run(edit(reused_closings(trigger, 105, 110), {path: BAD_VALUES[kind]})), "refused_invalid_input", "shape")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
def test_a_malformed_later_lookup_is_invalid_input_and_an_unavailable_fact_is_kept_unknown(kind, trigger):
    value, full = BAD_VALUES[kind], result_record(FACTS)
    for state in ("succeeded", "unknown", "failed"):
        for field in sorted(full):
            receipt = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, 120, {**full, field: value})})
            decision = run(receipt)
            if value is None:
                assert decision.code == "stopped_publication" and decision.evidence["provider_reported"][field] == "unknown", (state, field, decision.code)
                ten_rows_kept(decision, receipt)
            else:
                assert decision.code == "refused_invalid_input" and not decision.allowed, (state, field, decision.code)
    for path in ("operation.state", "operation.at"):
        stopped(run(edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, "failed", 120), path: value})), "refused_invalid_input", "shape")


PUBLISHER_READ_PLACES = {
    "lookup_taken_before_the_page_runs_ended": (lambda trigger: edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, "failed", 95)}),
                                                "refused_ordering", "nothing"),
    "lookup_taken_after_the_page_runs_ended": (lambda trigger: edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, "failed", 120)}),
                                               "stopped_publication", "rows"),
    "lookup_with_no_audit_yet": (lambda trigger: edit(build("published", trigger=trigger), {"operation": operation_record(FACTS, "failed", 80)}),
                                 "stopped_publication", "nothing"),
    "repeat_lookup_not_succeeded": (lambda trigger: edit(repeat_from(build("verified", trigger=trigger), at=130), {"operation.state": "failed", "operation.result": None}),
                                    "stopped_publication", "history"),
    "repeat_lookup_with_a_missing_fact": (lambda trigger: edit(repeat_from(build("verified", trigger=trigger), at=130), {"operation.result.build": None}),
                                          "stopped_publication", "history"),
}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("place", sorted(PUBLISHER_READ_PLACES))
def test_every_place_that_reads_a_publisher_observation_keeps_what_is_bound_and_never_verifies_or_writes(place, trigger):
    make, code, kept = PUBLISHER_READ_PLACES[place]
    receipt = make(trigger)
    decision = run(receipt)
    assert decision.code == code and not decision.allowed and decision.proof is None and decision.action in ("none", "observe_publication"), (decision.code, decision.detail)
    if kept == "rows":
        ten_rows_kept(decision, receipt)
    elif kept == "history":
        assert len(decision.evidence["historical_proof"]["rows"]) == 10
    else:
        assert "rows" not in decision.evidence and "historical_proof" not in decision.evidence


# --- K1 (round 8): a row counts only after the operation, the identity gates and all three audit-boundary checks established the deployment ---

BOUNDARIES = {
    "opening_readback_missing": ({"audit.before": None}, ["audit.before"], []),
    "closing_readback_missing": ({"audit.after": None}, ["audit.after"], []),
    "closing_live_missing": ({"audit.live": None}, ["audit.live"], []),
    "opening_and_closing_readbacks_missing": ({"audit.before": None, "audit.after": None}, ["audit.before", "audit.after"], []),
    "all_three_missing": ({"audit.before": None, "audit.after": None, "audit.live": None}, ["audit.before", "audit.after", "audit.live"], []),
    "opening_build_other": ({"audit.before.build": "build-9"}, [], ["audit.before"]),
    "closing_build_other": ({"audit.after.build": "build-9"}, [], ["audit.after"]),
    "opening_deployment_other": ({"audit.before.deployment": "deploy-9"}, [], ["audit.before"]),
    "closing_deployment_other": ({"audit.after.deployment": "deploy-9"}, [], ["audit.after"]),
    "opening_head_other": ({"audit.before.heads": [NEWER]}, [], ["audit.before"]),
    "closing_head_other": ({"audit.after.heads": [NEWER]}, [], ["audit.after"]),
    "closing_live_drifted": ({"audit.live.head": NEWER}, [], ["audit.live"]),
    "opening_missing_closing_build_other": ({"audit.before": None, "audit.after.build": "build-9"}, ["audit.before"], ["audit.after"]),
    "closing_live_missing_opening_build_other": ({"audit.live": None, "audit.before.build": "build-9"}, ["audit.live"], ["audit.before"]),
    "closing_readback_missing_live_drifted": ({"audit.after": None, "audit.live.head": NEWER}, ["audit.after"], ["audit.live"]),
}
BOUNDARY_STOPS = ("stopped_page_check", "stopped_missing_authority_or_proof", "stopped_stale_head")


def with_audit(stage: str, trigger: str) -> dict:
    receipt = build(stage, trigger=trigger)
    return receipt if receipt["audit"] is not None else edit(receipt, {"audit": audit_record(FACTS)})


def boundary_rows_unverified(decision, receipt: dict, missing: list, conflicting: list) -> None:
    ten_rows_kept(decision, receipt)
    evidence = decision.evidence
    assert not any(row["pass"] for row in evidence["rows"])
    assert all(any("audit boundary" in text for text in row["problems"]) for row in evidence["rows"])
    assert [(row["outcome"], row["failed"]) for row in evidence["rows"]] == [
        ("success" if row["outcome"] == "success" else row["outcome"], {}) for row in receipt["audit"]["pages"]]
    assert evidence["verification"] == {"state": "unverified", "unknown": missing, **({"conflicting": conflicting} if conflicting else {})}
    result = receipt["operation"]["result"]
    assert (evidence["deployment"], evidence["build"]) == (result["deployment"], result["build"])
    assert evidence["provider_reported"]["state"] == "succeeded" and "reported by the publisher" in evidence["provider_reported"]["note"]


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", ("published", "verified"))
@pytest.mark.parametrize("name", sorted(BOUNDARIES))
def test_a_stop_at_an_audit_boundary_keeps_ten_unverified_rows_and_names_the_boundary(name, stage, trigger):
    changes, missing, conflicting = BOUNDARIES[name]
    receipt = edit(with_audit(stage, trigger), changes)
    decision = run(receipt)
    assert decision.code in BOUNDARY_STOPS, (decision.code, decision.detail)
    boundary_rows_unverified(decision, receipt, missing, conflicting)
    good = run(with_audit(stage, trigger))
    allowed(good, "verified", "store_proof")
    assert len(good.proof["rows"]) == 10 and all(row["outcome"] == "success" for row in good.proof["rows"])


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("path", ("audit.before", "audit.after", "audit.live"))
def test_an_audit_boundary_read_that_raised_is_a_missing_observation_and_the_rows_stay_unverified(path, trigger):
    receipt = after_a_failed_read(build("verified", trigger=trigger), path)
    decision = run(receipt)
    assert decision.code == "stopped_missing_authority_or_proof", (decision.code, decision.detail)
    boundary_rows_unverified(decision, receipt, [path], [])


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
@pytest.mark.parametrize("path", ("audit.before.build", "audit.after.deployment", "audit.after.heads", "audit.live.head", "audit.before.at", "audit.live.at"))
def test_an_audit_boundary_field_that_is_empty_zero_negative_or_not_plain_text_never_counts_a_row(path, kind, trigger):
    value = [BAD_VALUES[kind]] if path.endswith("heads") and BAD_VALUES[kind] is not None else BAD_VALUES[kind]
    decision = run(edit(build("verified", trigger=trigger), {path: value}))
    assert not decision.allowed and decision.proof is None and decision.code != "verified", (decision.code, decision.detail)
    assert not any(row["pass"] for row in decision.evidence.get("rows", [])), (decision.code, decision.detail)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_an_audit_boundary_stop_keeps_ten_unverified_rows_and_changes_nothing_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    audit = caller.audit()
    done = world.tally()
    assert done == (1, 1, 1)
    for name in sorted(BOUNDARIES):
        changes, missing, conflicting = BOUNDARIES[name]
        receipt = edit(caller.receipt("reconcile", audit), changes)
        decision = run(receipt)
        assert decision.code in BOUNDARY_STOPS, (name, decision.code, decision.detail)
        boundary_rows_unverified(decision, receipt, missing, conflicting)
        assert world.tally() == done and world.live() == world.facts.merge, name
    reopened = world.caller()
    reopened.last_reads = caller.last_reads
    allowed(reopened.decide("reconcile", audit), "verified", "store_proof")
    assert world.tally() == done


# --- K2 (round 8): a later answer that cannot prove the publication is classified, not ordered into the history ---

def unusable_later_answers(full: dict, inside: str, after: str, beyond: str, early: str) -> dict:
    """Every kind of later provider answer that cannot prove the publication, in every timing shape: `inside` is a time within the
    page runs, `after` one after them and before the lookup, `beyond` one after the lookup, `early` one before the attempt's intent."""
    bare = {name: None for name in full}
    return {
        "failed_with_a_new_finish": ("failed", {**full, "finished": after}),
        "failed_with_reversed_times": ("failed", {**full, "started": full["finished"], "finished": full["started"]}),
        "failed_with_a_finish_after_the_lookup": ("failed", {**full, "finished": beyond}),
        "failed_with_a_new_start_and_no_build": ("failed", {**full, "started": after, "build": None}),
        "unknown_with_residual_times": ("unknown", {**bare, "started": inside, "finished": after}),
        "unknown_with_reversed_residual_times": ("unknown", {**bare, "started": after, "finished": inside}),
        "queued_with_a_new_start": ("queued", {**bare, "started": after}),
        "running_with_a_new_start": ("running", {**bare, "started": inside}),
        "absent_with_residual_times": ("absent", {**bare, "started": inside, "finished": after}),
        "succeeded_with_a_conflicting_finish": ("succeeded", {**full, "finished": inside}),
        "succeeded_with_a_conflicting_finish_and_no_build": ("succeeded", {**full, "finished": inside, "build": None}),
        "succeeded_with_a_finish_after_the_lookup": ("succeeded", {**full, "finished": beyond}),
        "succeeded_with_reversed_times": ("succeeded", {**full, "started": full["finished"], "finished": full["started"]}),
        "succeeded_with_a_new_start": ("succeeded", {**full, "started": inside, "finished": after}),
        "succeeded_with_a_start_before_the_intent": ("succeeded", {**full, "started": early}),
    }


LATE_ANSWERS = unusable_later_answers(result_record(FACTS), T(95), T(115), T(125), T(40))
PREMATURE_SHAPES = ("failed_with_a_new_finish", "failed_with_reversed_times", "failed_with_a_finish_after_the_lookup",
                    "succeeded_with_a_conflicting_finish", "succeeded_with_a_finish_after_the_lookup", "succeeded_with_reversed_times")


def held_with_the_provider_facts(decision, receipt: dict, state: str, result: dict) -> None:
    assert decision.code == "stopped_publication", (decision.code, decision.detail)
    ten_rows_kept(decision, receipt)
    evidence = decision.evidence
    assert all(not row["pass"] and any("publisher" in text for text in row["problems"]) for row in evidence["rows"])
    assert evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]}
    provider_facts_kept(decision, state, result)
    for fact in ("started", "finished"):
        assert evidence[fact] == ("unknown" if result[fact] is None else result[fact]), fact


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", ("published", "verified"))
@pytest.mark.parametrize("name", sorted(LATE_ANSWERS))
def test_a_later_unusable_answer_in_any_timing_shape_holds_with_the_ten_rows_unverified_and_the_provider_facts(name, stage, trigger):
    state, result = LATE_ANSWERS[name]
    receipt = edit(with_audit(stage, trigger), {"operation": operation_record(FACTS, state, 120, result)})
    held_with_the_provider_facts(run(receipt), receipt, state, result)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("at", (80, 95, 100))
@pytest.mark.parametrize("name", PREMATURE_SHAPES)
def test_the_same_answers_taken_before_the_page_runs_ended_stay_refused_as_premature(name, at, trigger):
    state, result = LATE_ANSWERS[name]
    decision = run(edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, at, result)}))
    assert decision.code == "refused_ordering" and not decision.allowed and "rows" not in decision.evidence, (decision.code, decision.detail)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", sorted(LATE_ANSWERS))
def test_unbound_or_malformed_row_evidence_beside_a_later_answer_in_any_timing_shape_is_still_refused(name, trigger):
    state, result = LATE_ANSWERS[name]
    later = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, 120, result)})
    stopped(run(edit(later, {"audit.pages.4.attempt": "another-attempt"})), "refused_unbound_input")
    stopped(run(edit(later, {"audit.pages.0.status": None})), "refused_invalid_input", "shape")
    stopped(run(edit(later, {"operation.account": "another-account"})), "stopped_publication", "operation")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("at", (101, 120, 150))
def test_a_later_succeeded_answer_with_the_same_ordered_job_times_still_verifies(at, trigger):
    receipt = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, "succeeded", at, result_record(FACTS))})
    allowed(run(receipt), "verified", "store_proof")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
@pytest.mark.parametrize("state", ("queued", "running", "absent", "unknown", "failed", "succeeded"))
@pytest.mark.parametrize("field", ("started", "finished"))
def test_a_later_answer_with_an_empty_zero_negative_or_not_plain_text_time_is_invalid_input_and_a_missing_one_is_held(field, state, kind, trigger):
    value, full = BAD_VALUES[kind], result_record(FACTS)
    receipt = edit(build("verified", trigger=trigger), {"operation": operation_record(FACTS, state, 120, {**full, field: value})})
    decision = run(receipt)
    if value is None:
        assert decision.code == "stopped_publication", (decision.code, decision.detail)
        ten_rows_kept(decision, receipt)
        assert decision.evidence["provider_reported"][field] == "unknown"
    else:
        assert decision.code == "refused_invalid_input" and not decision.allowed, (decision.code, decision.detail)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_later_unusable_answer_in_every_timing_shape_keeps_the_rows_and_changes_nothing_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    audit = caller.audit()
    done = world.tally()
    assert done == (1, 1, 1)
    full = caller.receipt("reconcile", audit)["operation"]["result"]
    after = T(world.clock.tick())
    observed = world.clock.tick()
    beyond = T(world.clock.tick())
    for name, (state, result) in sorted(unusable_later_answers(full, audit["batch"]["end"], after, beyond, T(50)).items()):
        receipt = edit(caller.receipt("reconcile", audit), {"operation": operation_record(world.facts, state, observed, result)})
        held_with_the_provider_facts(run(receipt), receipt, state, result)
        assert world.tally() == done and world.live() == world.facts.merge, name
    reopened = world.caller()
    reopened.last_reads = caller.last_reads
    allowed(reopened.decide("reconcile", audit), "verified", "store_proof")
    assert world.tally() == done


# --- K3 (round 8): a repeat's fresh result whose own times are out of order keeps the stored proof and the provider facts ---

K3_REPEAT_TIMINGS = {
    "finish_before_start": {"operation.result.started": T(70), "operation.result.finished": T(60)},
    "finish_one_second_before_start": {"operation.result.started": T(71)},
    "finish_after_its_own_observation": {"operation.result.finished": T(135)},
    "start_and_finish_after_its_own_observation": {"operation.result.started": T(132), "operation.result.finished": T(135)},
}
K3_REPEAT_STOPS = {
    **K3_REPEAT_TIMINGS,
    "another_scope": {"operation.account": "another-account"},
    "no_longer_succeeded": {"operation.state": "failed", "operation.result": None},
    "a_fact_unknown": {"operation.result.build": None},
    "another_revision": {"operation.result.source_head": NEWER},
    "another_deployment": {"operation.result.deployment": "deploy-9"},
    "another_target": {"operation.result.target": "https://another.example"},
    "times_not_the_stored_ones": {"operation.result.started": T(61)},
    "another_actor": {"operation.result.actor": SOMEONE_ELSE},
}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", sorted(K3_REPEAT_STOPS))
def test_every_contradiction_of_a_repeat_keeps_the_stored_proof_and_the_provider_facts_without_a_write(name, trigger):
    base = repeat_from(build("verified", trigger=trigger), at=130)
    receipt = edit(base, K3_REPEAT_STOPS[name])
    decision = run(receipt)
    assert decision.code == "stopped_publication", (decision.code, decision.detail)
    assert not decision.allowed and decision.proof is None and decision.action == "none"
    assert decision.evidence["historical_proof"] == base["log"][0]["proof"] and len(decision.evidence["historical_proof"]["rows"]) == 10
    provider_facts_kept(decision, receipt["operation"]["state"], receipt["operation"]["result"])
    if name in K3_REPEAT_TIMINGS:
        assert decision.evidence["step"] == "result"


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
@pytest.mark.parametrize("field", ("started", "finished"))
def test_a_repeat_whose_fresh_result_time_is_empty_zero_negative_or_not_plain_text_is_invalid_input_or_held(field, kind, trigger):
    base = repeat_from(build("verified", trigger=trigger), at=130)
    decision = run(edit(base, {f"operation.result.{field}": BAD_VALUES[kind]}))
    if BAD_VALUES[kind] is None:
        assert decision.code == "stopped_publication" and decision.evidence["historical_proof"] == base["log"][0]["proof"]
        assert decision.evidence["provider_reported"][field] == "unknown"
    else:
        assert decision.code == "refused_invalid_input" and not decision.allowed, (decision.code, decision.detail)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_repeat_with_out_of_order_fresh_result_times_keeps_the_proof_and_adds_no_publication_in_real_fixtures(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    verified = caller.decide("reconcile", caller.audit())
    allowed(verified, "verified", "store_proof")
    caller.store_proof(verified.proof)
    done = world.tally()
    assert done == (1, 1, 1)
    reopened = world.caller()
    base = reopened.receipt("repeat")
    result = base["operation"]["result"]
    beyond = T(world.clock.tick())
    for name, changes in sorted({
        "finish_before_start": {"operation.result.started": result["finished"], "operation.result.finished": result["started"]},
        "finish_after_its_own_observation": {"operation.result.finished": beyond},
        "start_and_finish_after_its_own_observation": {"operation.result.started": beyond, "operation.result.finished": beyond},
    }.items()):
        receipt = edit(base, changes)
        decision = run(receipt)
        assert decision.code == "stopped_publication" and decision.evidence["step"] == "result", (name, decision.code, decision.detail)
        assert decision.evidence["historical_proof"] == verified.proof and not decision.allowed and decision.proof is None
        provider_facts_kept(decision, "succeeded", receipt["operation"]["result"])
        assert world.tally() == done and world.live() == world.facts.merge, name
    again = reopened.decide("repeat")
    allowed(again, "already_verified")
    assert again.proof == verified.proof and world.tally() == done


# --- K4 (round 8): each observation is ordered against the event it establishes; in branch mode the provider observation follows the job ---

K4_BRANCH_GOOD = {
    "operation_read_after_the_job_and_before_the_recorded_confirmation": ("published", {"operation.at": T(75), "log.0.move.at": T(78)},
                                                                         "await_page_results", "run_page_checks"),
    "operation_read_at_the_job_finish_before_the_recorded_confirmation": ("published", {"operation.at": T(70), "log.0.move.at": T(78)},
                                                                          "await_page_results", "run_page_checks"),
    "operation_read_before_a_confirmation_recorded_late": ("published", {"operation.at": T(72), "log.0.move.at": T(79)},
                                                           "await_page_results", "run_page_checks"),
    "the_same_beside_a_complete_audit": ("verified", {"operation.at": T(75), "log.0.move.at": T(80), "main.at": T(105), "live.at": T(105),
                                                      "served.at": T(105)}, "verified", "store_proof"),
}
K4_REFUSED = {
    "reads_of_main_live_and_public_before_the_recorded_confirmation": ("published", {"log.0.move.at": T(82)}, "refused_ordering", "timestamps"),
    "operation_read_before_the_job_finished": ("published", {"operation.at": T(65), "log.0.move.at": T(78)}, "refused_ordering", "timestamps"),
    "operation_read_before_the_ref_change": ("published", {"operation.at": T(47), "log.0.move.at": T(78)}, "refused_ordering", "timestamps"),
    "confirmation_after_the_audit_start": ("verified", {"operation.at": T(75), "log.0.move.at": T(92), "main.at": T(105), "live.at": T(105),
                                                        "served.at": T(105)}, "refused_ordering", "proof"),
    "confirmation_before_the_ref_change_it_reports": ("published", {"log.0.move.at": T(47)}, "refused_ordering", "timestamps"),
}


@pytest.mark.parametrize("name", sorted(K4_BRANCH_GOOD))
def test_in_branch_mode_the_provider_observation_may_precede_a_confirmation_recorded_later(name):
    stage, changes, code, action = K4_BRANCH_GOOD[name]
    allowed(run(edit(build(stage, trigger="branch"), changes)), code, action)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", sorted(K4_REFUSED))
def test_an_observation_that_does_not_follow_the_event_it_establishes_stays_refused(name, trigger):
    stage, changes, code, step = K4_REFUSED[name]
    if trigger == "separate" and name == "operation_read_before_the_job_finished":
        changes = {**changes, "log.0.move.at": T(50)}
    stopped(run(edit(build(stage, trigger=trigger), changes)), code, "timestamps" if trigger == "separate" and step == "proof" else step)


@pytest.mark.parametrize("name", sorted(K4_BRANCH_GOOD))
def test_in_separate_dispatch_the_confirmation_must_still_precede_the_job(name):
    stage, changes, code, action = K4_BRANCH_GOOD[name]
    stopped(run(edit(build(stage, trigger="separate"), changes)), "refused_ordering", "timestamps")


def test_a_repeat_of_a_branch_attempt_verified_with_the_operation_read_before_the_recorded_confirmation_is_already_verified():
    stage, changes, code, action = K4_BRANCH_GOOD["the_same_beside_a_complete_audit"]
    verified = edit(build(stage, trigger="branch"), changes)
    for at in (112, 200):
        allowed(run(repeat_from(verified, at=at)), "already_verified", "none")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
@pytest.mark.parametrize("path", ("log.0.move.at", "log.0.move.changed_at", "operation.at", "operation.result.finished"))
def test_a_confirmation_or_operation_time_that_is_empty_zero_negative_or_not_plain_text_is_invalid_input_beside_the_branch_rule(path, kind, trigger):
    receipt = edit(build("published", trigger=trigger), {"operation.at": T(75), "log.0.move.at": T(78), path: BAD_VALUES[kind]})
    stopped(run(receipt), "refused_invalid_input", "shape")


def test_in_branch_mode_a_confirmation_that_is_not_recorded_durably_never_opens_the_page_checks():
    receipt = edit(build("published", trigger="branch"), {"operation.at": T(75), "log.0.move": None, "move": incoming_move(FACTS, 78, 48)})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    assert decision.action == "none" and "record_move" in decision.evidence


@pytest.mark.parametrize("mode", ("succeed", "succeed_response_lost"))
def test_in_branch_mode_an_operation_read_before_the_recorded_confirmation_offers_the_page_checks_in_real_fixtures(tmp_path, mode):
    world = World(tmp_path, mode=mode, trigger="branch")
    caller = world.caller()
    caller.record_intent()
    if mode == "succeed_response_lost":
        with pytest.raises(ResponseLost):
            caller.move_live(confirm=False)
        caller.__dict__.clear()
        caller = world.caller()
    else:
        caller.move_live(confirm=False)
    assert world.tally() == (1, 1, 1) and caller.log.entries()[0]["move"] is None
    status = world.publisher.status(OPERATION)
    assert status["state"] == "succeeded"
    observed = operation_record(world.facts, status["state"], world.clock.tick(), status["result"])
    caller.confirm_move()
    before = edit(caller.receipt("reconcile"), {"operation": observed})
    allowed(run(before), "await_page_results", "run_page_checks")
    assert world.tally() == (1, 1, 1)
    audit = caller.audit()
    verifying = edit(caller.receipt("reconcile", audit), {"operation": observed})
    allowed(run(verifying), "verified", "store_proof")
    assert world.tally() == (1, 1, 1) and world.live() == world.facts.merge


# --- L1 (round 9, K2/K4): a read is ordered against the event it proves, not against the publisher's terminal time ---

NO_BUILD = {"deployment": None, "build": None}
SUCCESS_STAGES = {"published": ("await_page_results", "run_page_checks"), "verified": ("verified", "store_proof")}


def failed_job(trigger: str, reads: int = 65, observed: int = 80, started: int = 60, finished: int = 70, changes: dict | None = None) -> dict:
    """A dispatched receipt whose issued job failed without a build: snapshots of main, live and the public baseline taken at
    `reads`, the provider's own observation of the failure at `observed`."""
    result = {**result_record(FACTS, started, finished), **NO_BUILD}
    return edit(build("dispatched", trigger=trigger), {"operation.state": "failed", "operation.result": result, "operation.at": T(observed),
                                                        "main.at": T(reads), "live.at": T(reads), "served.at": T(reads), **(changes or {})})


def held_failure(decision, reads: int, observed: int = 80, early: tuple | None = None) -> None:
    """The terminal failure and the pre-terminal snapshots, each with its own time, survive in the hold (`early`: one read, its time)."""
    stopped(decision, "stopped_publication", "publication")
    evidence = decision.evidence
    assert (evidence["provider_state"], evidence["started"], evidence["finished"]) == ("failed", T(60), T(70))
    assert evidence["observed"] == {"main": FACTS.merge, "live": FACTS.merge, "served": [FACTS.s0]}
    assert evidence["served_readback"]["deployment"] == "deploy-0" and evidence["served_readback"]["build"] == "build-0"
    expected = {"main": T(reads), "live": T(reads), "served": T(reads), "operation": T(observed), **({early[0]: T(early[1])} if early else {})}
    assert {name: evidence["times"][name] for name in expected} == expected and evidence["provider_reported"]["state"] == "failed"
    assert (evidence["provider_reported"]["build"], evidence["provider_reported"]["deployment"]) == ("unknown", "unknown")
    assert (evidence["build"], evidence["deployment"]) == ("unknown", "unknown")
    assert decision.action == "none" and not decision.allowed


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("reads", (50, 51, 55, 59, 60, 61, 65, 69, 70, 71, 80))
def test_l1_a_failed_job_keeps_the_terminal_failure_and_the_snapshots_taken_before_it_ended(reads, trigger):
    held_failure(run(failed_job(trigger, reads)), reads)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("reads", (50, 59, 60, 69))
@pytest.mark.parametrize("name", ("main", "live", "served"))
def test_l1_one_early_snapshot_beside_later_ones_is_kept_with_its_own_time(name, reads, trigger):
    decision = run(failed_job(trigger, 80, changes={f"{name}.at": T(reads)}))
    held_failure(decision, 80, early=(name, reads))


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("reads", (30, 44, 47, 48, 49))
@pytest.mark.parametrize("name", ("main", "live", "served"))
def test_l1_a_snapshot_taken_before_the_move_confirmation_is_still_refused_and_names_both_events(name, reads, trigger):
    decision = run(failed_job(trigger, 80, changes={f"{name}.at": T(reads)}))
    stopped(decision, "refused_ordering", "timestamps")
    assert any(event in decision.detail for event in ("move confirmation", "ref change", "intent", "approval", "recorded before"))
    assert "before" in decision.detail


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("observed", (55, 59, 60, 65, 69))
def test_l1_the_providers_observation_must_follow_the_job_it_reports(observed, trigger):
    decision = run(failed_job(trigger, 55, observed))
    stopped(decision, "refused_ordering", "timestamps")
    assert "operation read" in decision.detail and "publication end" in decision.detail


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("observed", (70, 71, 80))
def test_l1_the_providers_observation_at_or_after_the_job_end_is_held_with_the_earlier_snapshots(observed, trigger):
    held_failure(run(failed_job(trigger, 55, observed)), 55, observed)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("observed,good", ((58, False), (59, False), (60, True), (61, True)))
def test_l1_the_providers_observation_must_follow_the_job_start_even_for_an_instant_job(observed, good, trigger):
    decision = run(failed_job(trigger, 55, observed, started=60, finished=60))
    if good:
        stopped(decision, "stopped_publication", "publication")
        assert decision.evidence["times"]["operation"] == T(observed) and decision.evidence["times"]["main"] == T(55)
    else:
        stopped(decision, "refused_ordering", "timestamps")
        assert "operation read" in decision.detail and "publication start" in decision.detail


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", sorted(SUCCESS_STAGES))
@pytest.mark.parametrize("name", ("main", "live"))
@pytest.mark.parametrize("at", (50, 51, 55, 59, 60, 65, 69, 70, 71))
def test_l1_a_matching_git_sample_taken_while_the_successful_job_ran_is_accepted_beside_the_public_readback(at, name, stage, trigger):
    code, action = SUCCESS_STAGES[stage]
    allowed(run(edit(build(stage, trigger=trigger), {f"{name}.at": T(at)})), code, action)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", sorted(SUCCESS_STAGES))
def test_l1_both_git_samples_taken_while_the_successful_job_ran_are_accepted_and_the_proof_keeps_their_times(stage, trigger):
    decision = run(edit(build(stage, trigger=trigger), {"main.at": T(65), "live.at": T(65)}))
    allowed(decision, *SUCCESS_STAGES[stage])
    if stage == "verified":
        assert decision.proof["verified_at"] == T(110) and decision.proof["audit"]["live"]["at"] == T(110)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", sorted(SUCCESS_STAGES))
@pytest.mark.parametrize("name", ("main", "live"))
@pytest.mark.parametrize("at", (30, 44, 47, 49))
def test_l1_a_git_sample_before_the_move_confirmation_is_refused_for_a_success_too(at, name, stage, trigger):
    stopped(run(edit(build(stage, trigger=trigger), {f"{name}.at": T(at)})), "refused_ordering", "timestamps")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", sorted(SUCCESS_STAGES))
@pytest.mark.parametrize("name", ("served", "operation"))
@pytest.mark.parametrize("at,good", ((55, False), (65, False), (69, False), (70, True), (71, True)))
def test_l1_the_public_identity_read_and_the_provider_observation_of_a_success_must_follow_the_publication_end(at, good, name, stage, trigger):
    decision = run(edit(build(stage, trigger=trigger), {f"{name}.at": T(at)}))
    if good:
        allowed(decision, *SUCCESS_STAGES[stage])
    else:
        stopped(decision, "refused_ordering", "timestamps")
        assert f"the {name} read" in decision.detail and "publication end" in decision.detail


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_l1_a_success_stays_unverified_without_the_post_publication_readback_and_the_closing_audit(trigger):
    during = {"main.at": T(65), "live.at": T(65)}
    published = build("published", trigger=trigger)
    assert run(edit(published, during)).code == "await_page_results"
    for name, changes in {
        "no_public_identity_read": {"served": None},
        "a_baseline_public_read_after_the_publication": {"served": served_record(FACTS, 80, head=FACTS.s0, deployment="deploy-0", build="build-0")},
        "only_a_baseline_public_read_before_the_end": {"served": served_record(FACTS, 65, head=FACTS.s0, deployment="deploy-0", build="build-0")},
        "a_stale_live": {"live.head": STALE},
    }.items():
        decision = run(edit(published, {**during, **changes}))
        assert not decision.allowed and decision.code != "await_page_results" and decision.proof is None, (name, decision.code)
    verified = build("verified", trigger=trigger)
    allowed(run(edit(verified, during)), "verified", "store_proof")
    for name, changes in {
        "no_audit": {"audit": None},
        "no_closing_live_sample": {"audit.live": None},
        "a_drifted_closing_live_sample": {"audit.live.head": STALE},
        "a_changed_closing_readback": {"audit.after.build": "build-other"},
        "no_public_identity_read": {"served": None},
        "a_baseline_public_read_before_the_end": {"served": served_record(FACTS, 65, head=FACTS.s0, deployment="deploy-0", build="build-0")},
    }.items():
        decision = run(edit(verified, {**during, **changes}))
        assert not (decision.allowed and decision.code == "verified") and decision.proof is None, (name, decision.code)


def move_without_job(caller: Caller) -> None:
    """The ref move and its durable confirmation with no job yet: the fake publisher answers synchronously, so a branch
    job is started by the test itself, after the independent reads."""
    world, facts = caller.world, caller.world.facts
    caller.log.update(facts.key, issued=["move_live"])
    world.writer.move(facts.merge, facts.l0, world.clock.tick())
    caller.confirm_move()


def start_job(caller: Caller) -> str:
    world = caller.world
    return caller.publish() if world.trigger == "separate" else world.publisher.publish(OPERATION, world.facts.merge)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_l1_a_failed_job_after_independent_reads_is_held_with_its_snapshots_and_no_write_in_real_fixtures(tmp_path, trigger):
    world = World(tmp_path, mode="fail_without_build", trigger=trigger)
    caller = world.caller()
    caller.record_intent()
    move_without_job(caller)
    snapshots = caller.reads("reconcile")
    assert start_job(caller) == "failed"
    done = world.tally()
    assert done == (1, 1, 0)
    for reader in (caller, world.caller(), world.caller()):
        decision = run(edit(reader.receipt("reconcile"), {name: snapshots[name] for name in ("main", "live", "served")}))
        stopped(decision, "stopped_publication", "publication")
        assert decision.evidence["provider_state"] == "failed" and decision.evidence["observed"]["served"] == [world.facts.s0]
        assert [decision.evidence["times"][name] for name in ("main", "live", "served")] == [snapshots[name]["at"] for name in ("main", "live", "served")]
        assert decision.evidence["times"]["operation"] > decision.evidence["finished"] and not decision.allowed
        assert world.tally() == done and world.live() == world.facts.merge


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_l1_git_samples_taken_before_a_job_ended_verify_and_reconcile_and_repeat_add_no_write_in_real_fixtures(tmp_path, trigger):
    world = World(tmp_path, mode="succeed_response_lost", trigger=trigger)
    caller = world.caller()
    caller.record_intent()
    move_without_job(caller)
    snapshots = caller.reads("reconcile")
    with pytest.raises(ResponseLost):
        start_job(caller)
    caller.__dict__.clear()
    caller = world.caller()
    done = world.tally()
    assert done == (1, 1, 1)
    audit = caller.audit()
    verifying = edit(caller.receipt("reconcile", audit), {name: snapshots[name] for name in ("main", "live")})
    assert snapshots["main"]["at"] < json.loads(json.dumps(verifying["operation"]["result"]["started"])) < verifying["operation"]["at"]
    verified = run(verifying)
    allowed(verified, "verified", "store_proof")
    assert world.tally() == done
    caller.store_proof(verified.proof)
    reopened = world.caller()
    again = reopened.decide("repeat")
    allowed(again, "already_verified")
    assert again.proof == verified.proof and world.tally() == done
    for request in ("reconcile", "repeat"):
        decision = world.caller().decide(request)
        assert decision.action == "none" and decision.code in ("already_verified", "stopped_missing_authority_or_proof", "refused_ordering")
        assert world.tally() == done and world.live() == world.facts.merge


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", ("intent", "moved"))
@pytest.mark.parametrize("name", ("main", "live", "served"))
@pytest.mark.parametrize("at", (30, 44))
def test_l1_a_read_before_the_intent_is_refused_whether_or_not_a_move_was_confirmed_yet(at, name, stage, trigger):
    stopped(run(edit(build(stage, trigger=trigger), {f"{name}.at": T(at)})), "refused_ordering", "timestamps")


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", ("main", "live", "served"))
@pytest.mark.parametrize("at", (55, 65))
def test_l1_a_baseline_read_is_still_refused_while_the_job_has_not_ended_when_it_claims_to_follow_the_publication(at, name, trigger):
    decision = run(edit(build("published", trigger=trigger), {"operation.at": T(at), f"{name}.at": T(at)}))
    stopped(decision, "refused_ordering", "timestamps")
    assert "the operation read" in decision.detail or f"the {name} read" in decision.detail


# --- L2 (round 9, J2/K4): "page runs in progress" is the actual page-run start and end; the opening and closing observations are ordered on their own ---

READS = ("main", "live", "served", "operation")
L2_PATHS = ("audit.batch.start", "audit.batch.end", "audit.before.at", "audit.after.at", "audit.live.at", "main.at", "live.at", "served.at", "operation.at",
            "operation.result.started", "operation.result.finished")


def seconds(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")) - calendar.timegm(time.strptime(T(0), "%Y-%m-%dT%H:%M:%SZ"))


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("name", READS)
@pytest.mark.parametrize("at,good", ((80, True), (85, True), (86, True), (88, True), (89, True), (90, True), (91, False), (95, False), (99, False),
                                     (100, True), (101, True), (109, True), (110, True)))
def test_l2_a_read_is_in_progress_only_strictly_between_the_actual_start_and_end_of_the_page_runs(at, good, name, trigger):
    decision = run(edit(build("verified", trigger=trigger), {f"{name}.at": T(at)}))
    if good:
        allowed(decision, "verified", "store_proof")
    else:
        stopped(decision, "refused_ordering", "timestamps")
        assert f"the {name} read" in decision.detail and "page runs" in decision.detail


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("path,at,good", (
    ("audit.before.at", 85, True), ("audit.before.at", 89, True), ("audit.before.at", 90, True), ("audit.before.at", 91, False), ("audit.before.at", 95, False),
    ("audit.after.at", 99, False), ("audit.after.at", 100, True), ("audit.after.at", 101, True),
    ("audit.live.at", 99, False), ("audit.live.at", 100, True), ("audit.live.at", 101, True),
))
def test_l2_the_opening_observation_must_precede_the_runs_and_both_closing_ones_must_follow_them(path, at, good, trigger):
    decision = run(edit(build("verified", trigger=trigger), {path: T(at)}))
    if good:
        allowed(decision, "verified", "store_proof")
    else:
        stopped(decision, "refused_ordering", "timestamps")
        assert "audit" in decision.detail and "recorded before" in decision.detail


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("at,good", ((60, False), (69, False), (70, True), (71, True), (79, True), (80, True), (81, True)))
def test_l2_the_opening_readback_follows_the_publication_end_and_may_precede_or_follow_the_other_reads(at, good, trigger):
    decision = run(edit(build("verified", trigger=trigger), {"audit.before.at": T(at)}))
    if good:
        allowed(decision, "verified", "store_proof")
    else:
        stopped(decision, "refused_ordering", "timestamps")
        assert "audit opening readback" in decision.detail and "publication end" in decision.detail


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
@pytest.mark.parametrize("path", L2_PATHS)
def test_l2_every_time_the_audit_window_and_read_checks_compare_is_invalid_input_when_empty_zero_negative_missing_or_not_plain_text(path, kind, trigger):
    stopped(run(edit(build("verified", trigger=trigger), {path: BAD_VALUES[kind]})), "refused_invalid_input", "shape")


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_l2_a_refresh_after_the_opening_snapshot_and_before_the_page_runs_verifies_in_real_fixtures(tmp_path, trigger):
    world = World(tmp_path, trigger=trigger)
    caller = world.caller()
    caller.record_intent()
    caller.move_live()
    if trigger == "separate":
        assert caller.publish() == "succeeded"
    done = world.tally()
    assert done == (1, 1, 1)
    audit = caller.audit()
    opened, started = seconds(audit["before"]["at"]), seconds(audit["batch"]["start"])
    assert opened < started - 1
    receipt = caller.receipt("reconcile", audit)
    for at, good in ((opened + 1, True), (started - 1, True), (started, True), (started + 1, False)):
        refreshed = edit(receipt, {f"{name}.at": T(at) for name in READS})
        decision = run(refreshed)
        assert decision.allowed == good and decision.code == ("verified" if good else "refused_ordering"), (at, decision.code, decision.detail)
        assert world.tally() == done and world.live() == world.facts.merge
    reopened = world.caller()
    verified = run(edit(receipt, {f"{name}.at": T(opened + 1) for name in READS}))
    reopened.store_proof(verified.proof)
    again = reopened.decide("repeat")
    allowed(again, "already_verified")
    assert again.proof == verified.proof and world.tally() == done


# --- L3 (round 9, K1/K4): the durable-confirmation deadline (confirmation <= audit start) holds before any row is projected as passing ---

L3_AUDITS = {
    "ten_passing_reports": {},
    "one_score_99": {"audit.pages.2.scores.seo": 0.99},
    "one_report_missing": {"audit.pages.5": lambda row: {**row, "outcome": "failure", "report": None, "report_missing": NO_REPORT, "scores": {}}},
}
L3_FRESH = {"operation.at": T(75), "main.at": T(105), "live.at": T(105), "served.at": T(105)}


def confirmed(trigger: str, at: int, audit: str = "ten_passing_reports", more: dict | None = None) -> dict:
    """A verified-stage receipt whose durable confirmation was recorded at `at` (the audit starts at 90); the provider read at 75 precedes it."""
    return edit(build("verified", trigger=trigger), {**L3_FRESH, "log.0.move.at": T(at), **L3_AUDITS[audit], **(more or {})})


def unverified_for_timing(decision, receipt: dict) -> None:
    """A refusal that keeps every report reference but passes no row, and names the two events that are out of order."""
    stopped(decision, "refused_ordering", "proof")
    assert "move confirmation" in decision.detail and "audit start" in decision.detail
    rows = decision.evidence["rows"]
    assert len(rows) == 10 and not any(row["pass"] for row in rows)
    assert sorted(row["report"] or "" for row in rows) == sorted(page["report"] or "" for page in receipt["audit"]["pages"])
    assert sorted(row["report_missing"] or "" for row in rows) == sorted(page["report_missing"] or "" for page in receipt["audit"]["pages"])
    assert all(any("move confirmation" in problem and "audit start" in problem for problem in row["problems"]) for row in rows)
    verification = decision.evidence["verification"]
    assert verification["state"] == "unverified" and verification["conflicting"] == ["move"]
    assert "move confirmation" in verification["problem"] and "audit start" in verification["problem"]


@pytest.mark.parametrize("audit", sorted(L3_AUDITS))
@pytest.mark.parametrize("at", (80, 88, 89, 90))
def test_l3_in_branch_mode_a_confirmation_at_or_before_the_audit_start_keeps_the_ordinary_outcome_and_its_passing_rows(at, audit):
    decision = run(confirmed("branch", at, audit))
    if audit == "ten_passing_reports":
        allowed(decision, "verified", "store_proof")
        assert len(decision.proof["rows"]) == 10
    else:
        stopped(decision, "stopped_page_check", "pages")
        assert sum(row["pass"] for row in decision.evidence["rows"]) == 9 and "verification" not in decision.evidence


@pytest.mark.parametrize("audit", sorted(L3_AUDITS))
@pytest.mark.parametrize("at", (91, 92, 95, 100, 105))
def test_l3_in_branch_mode_a_confirmation_after_the_audit_start_is_refused_with_every_row_unverified_and_the_defect_named(at, audit):
    receipt = confirmed("branch", at, audit)
    unverified_for_timing(run(receipt), receipt)


L3_SIBLINGS = {
    "a_changed_closing_readback": {"audit.after.build": "build-other"},
    "a_changed_opening_readback": {"audit.before.deployment": "deploy-other"},
    "a_missing_opening_readback": {"audit.before": None},
    "a_missing_closing_readback": {"audit.after": None},
    "a_drifted_closing_live_ref": {"audit.live.head": STALE},
    "a_missing_closing_live_ref": {"audit.live": None},
    "a_score_99_and_a_changed_closing_readback": {"audit.after.build": "build-other", "audit.pages.2.scores.seo": 0.99},
}


@pytest.mark.parametrize("name", sorted(L3_SIBLINGS))
@pytest.mark.parametrize("at", (91, 100))
def test_l3_every_stop_of_the_page_gate_gives_way_to_the_confirmation_deadline_in_branch_mode(at, name):
    receipt = confirmed("branch", at, more=L3_SIBLINGS[name])
    unverified_for_timing(run(receipt), receipt)


@pytest.mark.parametrize("name", sorted(L3_SIBLINGS))
def test_l3_the_same_stops_keep_their_own_outcome_when_the_confirmation_is_in_time(name):
    decision = run(confirmed("branch", 90, more=L3_SIBLINGS[name]))
    assert not decision.allowed and decision.code in ("stopped_page_check", "stopped_stale_head", "stopped_missing_authority_or_proof")
    assert decision.evidence["step"] != "proof"


@pytest.mark.parametrize("audit", sorted(L3_AUDITS))
@pytest.mark.parametrize("at,good", ((58, True), (59, True), (60, True), (61, False), (89, False), (91, False)))
def test_l3_in_separate_dispatch_the_confirmation_stays_a_history_tier_before_the_job(at, good, audit):
    decision = run(confirmed("separate", at, audit))
    if good:
        assert decision.code in ("verified", "stopped_page_check") and (decision.code == "verified") == (audit == "ten_passing_reports")
    else:
        stopped(decision, "refused_ordering", "timestamps")
        assert "move confirmation" in decision.detail and ("rows" in decision.evidence) == (at > 90)
        if at > 90:
            assert len(decision.evidence["rows"]) == 10 and not any(row["pass"] for row in decision.evidence["rows"])


@pytest.mark.parametrize("audit", sorted(L3_AUDITS))
@pytest.mark.parametrize("operation", (50, 60, 75, 80, 88, 90))
def test_l3_the_branch_provider_read_need_not_follow_the_confirmation(operation, audit):
    decision = run(confirmed("branch", 90, audit, {"operation.at": T(operation)}))
    assert decision.code == ("verified" if audit == "ten_passing_reports" else "stopped_page_check") or operation < 70
    if operation >= 70:
        assert decision.code != "refused_ordering"


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
def test_l3_a_confirmation_time_that_is_empty_zero_negative_missing_or_not_plain_text_is_invalid_input_before_the_deadline_check(kind, trigger):
    stopped(run(confirmed(trigger, 88, "one_score_99", {"log.0.move.at": BAD_VALUES[kind]})), "refused_invalid_input", "shape")


@pytest.mark.parametrize("audit", sorted(L3_AUDITS))
def test_l3_a_late_confirmation_in_real_fixtures_refuses_with_unverified_rows_and_adds_no_write(tmp_path, audit):
    world = World(tmp_path, trigger="branch")
    caller = world.caller()
    caller.record_intent()
    caller.move_live(confirm=False)
    done = world.tally()
    assert done == (1, 1, 1) and caller.log.entries()[0]["move"] is None
    page_audit = caller.audit()
    page_audit = edit({"audit": page_audit}, {f"audit.{path[len('audit.'):]}": value for path, value in L3_AUDITS[audit].items()})["audit"]
    caller.confirm_move()
    receipt = edit(caller.receipt("reconcile", page_audit), caller.reads("reconcile"))
    assert seconds(receipt["log"][0]["move"]["at"]) > seconds(page_audit["batch"]["start"])
    unverified_for_timing(run(receipt), receipt)
    assert world.tally() == done and world.live() == world.facts.merge
    again = world.caller()
    again.last_reads = caller.reads("reconcile")
    unverified_for_timing(run(edit(again.receipt("reconcile", page_audit), {})), receipt)
    assert world.tally() == done


@pytest.mark.parametrize("audit", sorted(L3_AUDITS))
def test_l3_a_confirmation_recorded_in_time_keeps_the_ordinary_outcome_in_real_fixtures(tmp_path, audit):
    world = World(tmp_path, trigger="branch")
    caller = world.caller()
    caller.record_intent()
    caller.move_live()
    done = world.tally()
    page_audit = edit({"audit": caller.audit()}, {f"audit.{path[len('audit.'):]}": value for path, value in L3_AUDITS[audit].items()})["audit"]
    decision = run(caller.receipt("reconcile", page_audit))
    if audit == "ten_passing_reports":
        allowed(decision, "verified", "store_proof")
    else:
        stopped(decision, "stopped_page_check", "pages")
        assert sum(row["pass"] for row in decision.evidence["rows"]) == 9
    assert world.tally() == done


# --- L4 (round 9, H3/K3): a saved proof is historical proof only after its own closure is validated ---

L4_OTHER_ATTEMPTS = {
    "a_whole_proof_of_another_attempt": lambda: {"log.0.proof": history_entry(1, 0)["proof"]},
    "a_proof_naming_another_attempt_key": lambda: {"log.0.proof.attempt": OTHER_KEY},
    "a_proof_naming_another_merge": lambda: {"log.0.proof.merge": NEWER},
    "a_proof_naming_another_operation": lambda: {"log.0.proof.operation": "op-another"},
    "a_proof_for_another_production_target": lambda: {"log.0.proof.target": PREVIEW},
}
L4_CASES = sorted([*CLOSED_BROKEN, *L4_OTHER_ATTEMPTS])
L4_READS = ("operation", "main", "live", "served")


def l4_saved_row(case: str, trigger: str) -> dict:
    changes = CLOSED_BROKEN[case][0](FACTS) if case in CLOSED_BROKEN else L4_OTHER_ATTEMPTS[case]()
    return edit(build_repeat(trigger=trigger), changes)


def l4_unverified(decision, receipt: dict, problem: str) -> None:
    evidence = decision.evidence
    assert "historical_proof" not in evidence, evidence.get("historical_proof")
    saved = evidence["unverified_saved_proof"]
    assert saved["state"] == "unverified" and saved["problem"] == problem and saved["record"] == receipt["log"][0]["proof"], saved
    assert evidence["expected"]["head"] == "unknown", evidence["expected"]


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("case", L4_CASES)
def test_l4_a_repeat_stopped_at_the_proof_check_does_not_return_the_rejected_row_as_historical_proof(case, trigger):
    receipt = l4_saved_row(case, trigger)
    decision = run(receipt)
    assert not decision.allowed and decision.proof is None and decision.action == "none"
    assert decision.code in ("stopped_missing_authority_or_proof", "refused_ordering") and decision.evidence["step"] == "proof", (decision.code, decision.detail)
    assert "historical_proof" not in decision.evidence
    if decision.code == "stopped_missing_authority_or_proof":
        l4_unverified(decision, receipt, decision.detail)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("missing", L4_READS)
@pytest.mark.parametrize("case", L4_CASES)
def test_l4_a_missing_read_before_the_proof_check_does_not_label_the_rejected_row_historical_and_names_its_problem(case, missing, trigger):
    full = l4_saved_row(case, trigger)
    problem = run(full).detail
    receipt = edit(full, {missing: None})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", missing)
    assert decision.evidence["missing"] == [missing]
    l4_unverified(decision, receipt, problem)
    if missing == "operation":
        assert "deployment" not in decision.evidence and "build" not in decision.evidence


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("missing", L4_READS)
def test_l4_a_valid_saved_proof_stays_historical_proof_on_a_missing_read(missing, trigger):
    base = build_repeat(trigger=trigger)
    proof = base["log"][0]["proof"]
    decision = run(edit(base, {missing: None}))
    stopped(decision, "stopped_missing_authority_or_proof", missing)
    assert decision.evidence["historical_proof"] == proof and "unverified_saved_proof" not in decision.evidence
    assert decision.evidence["expected"]["head"] == FACTS.head
    if missing == "operation":
        assert (decision.evidence["deployment"], decision.evidence["build"]) == (proof["deployment"], proof["build"])


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("case", sorted(REPEAT_STOP_CHANGES))
def test_l4_a_valid_saved_proof_stays_historical_proof_when_current_evidence_is_unusable(case, trigger):
    base = build_repeat(trigger=trigger)
    decision = run(edit(base, REPEAT_STOP_CHANGES[case]))
    assert not decision.allowed and decision.proof is None
    assert decision.evidence["historical_proof"] == base["log"][0]["proof"] and "unverified_saved_proof" not in decision.evidence
    assert decision.evidence["expected"]["head"] == FACTS.head


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_l4_the_unverified_record_is_a_copy_and_the_receipt_is_not_touched(trigger):
    receipt = edit(l4_saved_row("a_whole_proof_of_another_attempt", trigger), {"operation": None})
    before = copy.deepcopy(receipt)
    decision = run(receipt)
    decision.evidence["unverified_saved_proof"]["record"]["rows"].clear()
    assert receipt == before


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("stage", ("intent", "moved", "dispatched", "published", "verified"))
def test_l4_a_recorded_attempt_carries_no_saved_proof_so_a_reconcile_has_nothing_to_label(stage, trigger):
    receipt = edit(build(stage, trigger=trigger), {"log.0.proof": build_repeat(trigger=trigger)["log"][0]["proof"]})
    decision = run(receipt)
    stopped(decision, "refused_invalid_input", "shape")
    assert "historical_proof" not in decision.evidence and "unverified_saved_proof" not in decision.evidence


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_l4_a_saved_row_of_another_attempt_is_not_historical_proof_in_real_fixtures_and_adds_no_write(tmp_path, trigger):
    world, caller = run_to_publication(tmp_path, trigger=trigger)
    if trigger == "separate":
        caller.publish()
    verified = caller.decide("reconcile", caller.audit())
    allowed(verified, "verified", "store_proof")
    caller.store_proof(verified.proof)
    done = world.tally()
    assert done == (1, 1, 1)
    base = world.caller().receipt("repeat")
    wrong = edit(base, {"log.0.proof": history_entry(1, 0)["proof"]})
    for name, changes in sorted({"all_reads_present": {}, "provider_lookup_unavailable": {"operation": None}}.items()):
        receipt = edit(wrong, changes)
        decision = run(receipt)
        assert not decision.allowed and decision.proof is None and decision.action == "none", name
        l4_unverified(decision, receipt, run(wrong).detail)
        assert world.tally() == done and world.live() == world.facts.merge, name
    kept = edit(base, {"operation": None})
    decision = run(kept)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["historical_proof"] == verified.proof and "unverified_saved_proof" not in decision.evidence
    assert world.tally() == done
    again = world.caller().decide("repeat")
    allowed(again, "already_verified")
    assert again.proof == verified.proof and world.tally() == done


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
def test_l4_a_saved_proof_text_that_is_empty_zero_negative_missing_multibyte_or_nul_is_invalid_input_and_labels_nothing(kind, trigger):
    decision = run(edit(build_repeat(trigger=trigger), {"log.0.proof.actor": BAD_VALUES[kind]}))
    stopped(decision, "refused_invalid_input", "shape")
    assert "historical_proof" not in decision.evidence and "unverified_saved_proof" not in decision.evidence


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_l4_a_stop_of_a_new_attempt_never_shows_another_attempts_saved_proof(trigger):
    decision = run(edit(with_history(build("new", trigger=trigger), history_entry(1, -1000)), {"main": None}))
    stopped(decision, "stopped_missing_authority_or_proof", "main")
    assert "historical_proof" not in decision.evidence and "unverified_saved_proof" not in decision.evidence


# --- M1 (round 10): the rows of a finished page audit pass only when the attempt log itself holds a valid move confirmation dated no later than the audit start ---

M1_NOT_SAVED = "move_confirmation_missing_from_the_attempt_log"
M1_LATE = "move_confirmation_after_the_audit_start"
M1_AUDITS = {**L3_AUDITS, "one_page_row_missing": {"audit.pages": lambda pages: pages[:9]}}
M1_AT = {"branch": (80, 85, 89, 90, 91, 95, 105), "separate": (55, 60, 61, 75, 90, 91, 95, 105)}
M1_CASES = [(trigger, at) for trigger in TRIGGERS for at in M1_AT[trigger]]
M1_WHEN = ("before", "at", "after")


def m1_incoming(trigger: str, at: int, audit: str = "ten_passing_reports", more: dict | None = None) -> dict:
    """A verified-stage receipt whose attempt log holds no confirmation: only the incoming receipt carries it, read at `at` (the audit starts at 90)."""
    return edit(build("verified", trigger=trigger), {**L3_FRESH, "log.0.move": None, "move": incoming_move(FACTS, at, 48), **M1_AUDITS[audit], **(more or {})})


def m1_saved(trigger: str, at: int, audit: str = "ten_passing_reports", more: dict | None = None) -> dict:
    """The same evidence with the confirmation already saved in the attempt log."""
    return confirmed(trigger, at, "ten_passing_reports", {**M1_AUDITS[audit], **(more or {})})


def m1_where(trigger: str, at: int) -> tuple:
    """Where an incoming-only confirmation read at `at` stops: a separate dispatch keeps it a history tier before the job (any later one is a timestamps
    refusal), a late one is refused at the page gate, an early one is handed back to be recorded."""
    if trigger == "separate" and at > 60:
        return "refused_ordering", "timestamps"
    return ("refused_ordering", "proof") if at > 90 else ("stopped_missing_authority_or_proof", "move")


def m1_unverified(decision, receipt: dict, prerequisite: str, *, rows_name_it: bool = True) -> None:
    """Every report reference and raw failure kept, no row passing, no proof or action, and the failed prerequisite named."""
    assert not decision.allowed and decision.code != "verified" and decision.proof is None and decision.action == "none", (decision.code, decision.detail)
    pages, rows = receipt["audit"]["pages"], decision.evidence["rows"]
    assert len(rows) == len(pages) and not any(row["pass"] for row in rows)
    for kept, page in zip(sorted(rows, key=lambda r: (r["page"], r["form_factor"])), sorted(pages, key=lambda r: (r["page"], r["form_factor"]))):
        assert (kept["report"], kept["report_missing"], kept["outcome"]) == (page["report"], page["report_missing"], page["outcome"])
        assert kept["failed"] == {name: page["scores"].get(name) for name in CATEGORIES if page["scores"].get(name) != 1}
    assert decision.evidence["prerequisite"] == prerequisite
    verification = decision.evidence["verification"]
    assert verification["state"] == "unverified"
    if rows_name_it:
        assert all(any("move confirmation" in problem for problem in row["problems"]) for row in rows)
        assert "move" in verification.get("unknown", []) + verification.get("conflicting", [])


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("trigger,at", M1_CASES)
def test_m1_a_confirmation_held_only_by_the_incoming_receipt_counts_no_row_as_passing_and_names_the_failed_prerequisite(trigger, at, audit):
    receipt = m1_incoming(trigger, at, audit)
    decision = run(receipt)
    code, step = m1_where(trigger, at)
    stopped(decision, code, step)
    m1_unverified(decision, receipt, M1_LATE if at > 90 else M1_NOT_SAVED)
    assert "move confirmation" in decision.detail
    if code == "stopped_missing_authority_or_proof":
        assert decision.evidence["missing"] == ["move"] and decision.evidence["record_move"] == recorded(receipt["move"])
        assert "attempt" not in decision.evidence["record_move"] and "record it, then ask again" in decision.detail and "attempt's entry" in decision.detail


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("trigger,at", M1_CASES)
def test_m1_the_same_evidence_gives_the_same_refusal_whether_the_confirmation_is_incoming_only_or_saved_and_rows_pass_only_once_saved_in_time(trigger, at, audit):
    incoming, saved = run(m1_incoming(trigger, at, audit)), run(m1_saved(trigger, at, audit))
    placed = m1_where(trigger, at)
    if at > 90 or (trigger == "separate" and at > 60):
        assert (incoming.allowed, incoming.code, incoming.action, incoming.proof, incoming.detail) == (saved.allowed, saved.code, saved.action, saved.proof, saved.detail)
        assert incoming.evidence["step"] == saved.evidence["step"] == placed[1]
    if at > 90:
        assert incoming.evidence["rows"] == saved.evidence["rows"] and incoming.evidence["verification"] == saved.evidence["verification"]
        assert incoming.evidence["prerequisite"] == saved.evidence["prerequisite"] == M1_LATE
    elif placed[1] != "timestamps":
        assert not any(row["pass"] for row in incoming.evidence["rows"])
        passing = sum(row["pass"] for row in saved.evidence["rows"]) if saved.code != "verified" else len(saved.proof["rows"])
        assert passing == (10 if audit == "ten_passing_reports" else 9) and "prerequisite" not in saved.evidence


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_with_no_confirmation_anywhere_the_rows_stay_unverified_and_the_missing_prerequisite_is_named(trigger, audit):
    receipt = edit(build("verified", trigger=trigger), {"log.0.move": None, "move": None, **M1_AUDITS[audit]})
    decision = run(receipt)
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    m1_unverified(decision, receipt, M1_NOT_SAVED, rows_name_it=False)
    assert decision.evidence["missing"] == ["move"] and "lookup" in decision.evidence and "record_move" not in decision.evidence


M1_MOVE_FIELDS = sorted(set(incoming_move(FACTS)) - {"attempt"})


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
@pytest.mark.parametrize("field", M1_MOVE_FIELDS)
def test_m1_an_incoming_confirmation_field_that_is_empty_zero_negative_missing_multibyte_or_nul_is_invalid_input_with_no_row_passing(field, kind, trigger):
    decision = run(m1_incoming(trigger, 85, "one_score_99", {f"move.{field}": BAD_VALUES[kind]}))
    stopped(decision, "refused_invalid_input", "shape")
    assert not any(row["pass"] for row in decision.evidence.get("rows", [])) and "record_move" not in decision.evidence


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("whole", ({}, "", 0, -1, "a\x00b", "ünï‮日本", [], [1]), ids=("empty_record", "empty_text", "zero", "negative", "nul", "multibyte", "empty_list", "list"))
def test_m1_an_incoming_confirmation_that_is_not_a_record_is_invalid_input_with_no_row_passing(whole, trigger):
    decision = run(m1_incoming(trigger, 85, "one_score_99", {"move": whole}))
    stopped(decision, "refused_invalid_input", "shape")
    assert not any(row["pass"] for row in decision.evidence.get("rows", [])) and "record_move" not in decision.evidence


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
@pytest.mark.parametrize("field", sorted(set(move_entry(FACTS))))
def test_m1_a_saved_confirmation_field_that_is_empty_zero_negative_missing_multibyte_or_nul_is_invalid_input_with_no_row_passing(field, kind, trigger):
    decision = run(m1_saved(trigger, 85 if trigger == "branch" else 55, "one_score_99", {f"log.0.move.{field}": BAD_VALUES[kind]}))
    stopped(decision, "refused_invalid_input", "shape")
    assert not any(row["pass"] for row in decision.evidence.get("rows", []))


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("trigger,at", [("branch", 80), ("branch", 85), ("branch", 90), ("separate", 50), ("separate", 55), ("separate", 60)])
def test_m1_a_confirmation_the_attempt_log_holds_in_time_counts_the_rows_exactly_as_before(trigger, at, audit):
    decision = run(m1_saved(trigger, at, audit))
    if audit == "ten_passing_reports":
        allowed(decision, "verified", "store_proof")
        assert len(decision.proof["rows"]) == 10 and decision.proof["move"]["at"] == T(at)
    else:
        stopped(decision, "stopped_page_check", "pages")
        assert sum(row["pass"] for row in decision.evidence["rows"]) == 9 and "verification" not in decision.evidence
    assert "prerequisite" not in decision.evidence


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("trigger,refresh", [(trigger, n) for trigger in TRIGGERS for n in (60, 85, 90)])
def test_m1_a_matching_refresh_in_the_incoming_receipt_before_the_audit_start_is_still_accepted(trigger, refresh, audit):
    receipt = edit(with_reread("verified", trigger, refresh), M1_AUDITS[audit])
    assert receipt["log"][0]["move"] is not None and receipt["move"] is not None
    decision = run(receipt)
    if audit == "ten_passing_reports":
        allowed(decision, "verified", "store_proof")
        assert decision.proof["move"] == receipt["log"][0]["move"] and len(decision.proof["rows"]) == 10
    else:
        stopped(decision, "stopped_page_check", "pages")
        assert sum(row["pass"] for row in decision.evidence["rows"]) == 9
    assert "prerequisite" not in decision.evidence


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("trigger,at", [("branch", 91), ("branch", 95), ("branch", 105), ("separate", 91), ("separate", 95)])
def test_m1_a_saved_confirmation_dated_after_the_audit_start_is_still_refused_as_before_and_now_names_its_prerequisite(trigger, at, audit):
    receipt = m1_saved(trigger, at, audit)
    decision = run(receipt)
    stopped(decision, "refused_ordering", "timestamps" if trigger == "separate" else "proof")
    m1_unverified(decision, receipt, M1_LATE)
    assert "move confirmation" in decision.detail and ("audit start" in decision.detail or trigger == "separate")


L3_SIBLINGS_M1 = L3_SIBLINGS


@pytest.mark.parametrize("name", sorted(L3_SIBLINGS_M1))
@pytest.mark.parametrize("trigger,at", [("branch", 85), ("branch", 95), ("separate", 55)])
def test_m1_every_stop_of_the_page_gate_gives_way_to_the_confirmation_prerequisite_when_the_confirmation_is_incoming_only(trigger, at, name):
    receipt = m1_incoming(trigger, at, more=L3_SIBLINGS_M1[name])
    decision = run(receipt)
    code, step = m1_where(trigger, at)
    stopped(decision, code, step)
    m1_unverified(decision, receipt, M1_LATE if at > 90 else M1_NOT_SAVED)


@pytest.mark.parametrize("name", sorted(L3_SIBLINGS_M1))
@pytest.mark.parametrize("trigger,at", [("branch", 90), ("separate", 55)])
def test_m1_the_same_stops_keep_their_own_outcome_and_passing_rows_when_the_attempt_log_holds_the_confirmation_in_time(trigger, at, name):
    decision = run(m1_saved(trigger, at, more=L3_SIBLINGS_M1[name]))
    assert not decision.allowed and decision.code in ("stopped_page_check", "stopped_stale_head", "stopped_missing_authority_or_proof")
    assert decision.evidence["step"] != "proof" and "prerequisite" not in decision.evidence


M1_EARLIER = {
    "the_publisher_lookup_omitted": {"operation": None},
    "the_publisher_state_unknown": {"operation": operation_record(FACTS, "unknown", 80)},
    "live_at_another_head": {"live.head": STALE},
    "the_public_address_at_another_head": {"served.heads": [STALE]},
}
M1_HELD = {"only_in_the_incoming_receipt": M1_NOT_SAVED, "nowhere": M1_NOT_SAVED, "saved_in_time": None, "saved_after_the_audit_start": M1_LATE}


def m1_held(trigger: str, held: str, more: dict) -> dict:
    """A verified-stage receipt with an audit whose move confirmation is held as `held` says, stopped by an earlier gate (`more`)."""
    if held == "nowhere":
        return edit(build("verified", trigger=trigger), {"log.0.move": None, "move": None, **more})
    if held == "only_in_the_incoming_receipt":
        return m1_incoming(trigger, 85, more=more)
    return m1_saved(trigger, 55 if held == "saved_in_time" else 95, more=more)


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("held", sorted(M1_HELD))
@pytest.mark.parametrize("name", sorted(M1_EARLIER))
def test_m1_a_stop_of_an_earlier_gate_keeps_every_row_unverified_and_names_the_failed_prerequisite_only_when_one_failed(name, held, trigger):
    decision = run(m1_held(trigger, held, M1_EARLIER[name]))
    assert not decision.allowed and decision.proof is None and decision.action == "none" and decision.code != "verified"
    rows = decision.evidence["rows"]
    assert len(rows) == 10 and not any(row["pass"] for row in rows)
    assert decision.evidence.get("prerequisite") == M1_HELD[held]


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_the_no_audit_path_still_needs_the_saved_confirmation_before_it_offers_the_page_checks(trigger):
    receipt = build("published", trigger=trigger)
    allowed(run(receipt), "await_page_results", "run_page_checks")
    for incoming, text in ((None, "no independent old-to-new update evidence"), (incoming_move(FACTS, 57, 48), "before the page checks are run")):
        decision = run(edit(receipt, {"log.0.move": None, "move": incoming}))
        stopped(decision, "stopped_missing_authority_or_proof", "move")
        assert decision.evidence["missing"] == ["move"] and text in decision.detail and decision.action == "none"


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_a_verified_result_always_carries_the_saved_confirmation_dated_no_later_than_the_audit_start(trigger):
    receipt = m1_saved(trigger, 55)
    decision = run(receipt)
    allowed(decision, "verified", "store_proof")
    assert decision.proof["move"] == receipt["log"][0]["move"] and seconds(decision.proof["move"]["at"]) <= seconds(decision.proof["audit"]["start"])


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("at", (91, 95, 105))
def test_m1_a_repeat_never_returns_a_stored_proof_whose_confirmation_is_dated_after_its_own_audit_start(trigger, at):
    receipt = edit(build_repeat(trigger=trigger), {"log.0.move.at": T(at), "log.0.proof.move.at": T(at)})
    decision = run(receipt)
    assert not decision.allowed and decision.proof is None and decision.action == "none" and decision.code != "already_verified"
    assert decision.evidence["step"] == "proof" and "historical_proof" not in decision.evidence
    exactly = 55 if trigger == "separate" else 90
    on_time = run(edit(build_repeat(trigger=trigger), {"log.0.move.at": T(exactly), "log.0.proof.move.at": T(exactly)}))
    allowed(on_time, "already_verified")


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_a_repeat_with_only_an_incoming_confirmation_is_not_a_repeat_of_a_verified_attempt(trigger):
    receipt = edit(build_repeat(trigger=trigger), {"log.0.move": None, "move": incoming_move(FACTS, 150, 48)})
    decision = run(receipt)
    assert not decision.allowed and decision.proof is None and decision.action == "none" and decision.code != "already_verified"


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("path", ("verification", "run_the_page_checks", "new_attempt"))
def test_m1_a_historical_entry_whose_proof_confirmation_is_after_its_audit_start_is_not_history(trigger, path):
    make, code, action = ENTRY_PATHS[path]
    good = history_entry(1, -1000)
    late = history_entry(1, -1000, changes={"log.0.move.at": T(95), "log.0.proof.move.at": T(95)})
    allowed(run(with_history(make(), good)), code, action)
    stopped(run(with_history(make(), late)), "refused_unbound_input", "log")


M1_PROOF_KEYS = ["actor", "approval", "attempt", "audit", "authority", "build", "change", "deployment", "head", "intent_at", "live", "merge", "move",
                 "operation", "published_at", "records", "review", "rows", "scope", "served", "started_at", "target", "trigger", "verified_at"]
M1_ENTRY_KEYS = ["approval", "approval_version", "at", "authority", "issued", "key", "live", "move", "operation", "proof", "scope", "served", "state",
                 "target", "trigger", "version"]


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_a_record_stored_by_the_previous_version_keeps_its_shape_and_still_repeats(trigger):
    stored = build_repeat(trigger=trigger)["log"][0]
    assert sorted(stored["proof"]) == M1_PROOF_KEYS and sorted(stored) == M1_ENTRY_KEYS and stored["version"] == 6
    allowed(run(build_repeat(trigger=trigger)), "already_verified")
    entry = {name: value for name, value in stored.items() if name != "proof"}
    receipt = edit(build("verified", trigger=trigger), {"log": lambda log: [{**log[0], "version": entry["version"]}]})
    allowed(run(receipt), "verified", "store_proof")


def m1_real(tmp_path, trigger: str, when: str, audit: str = "ten_passing_reports", mode: str = "succeed"):
    """The job has completed and the audit has run; the independent confirmation was read before, exactly at or after the audit start, and only
    the incoming receipt holds it. The attempt log has none."""
    world = World(tmp_path, trigger=trigger, mode=mode)
    caller = world.caller()
    caller.record_intent()
    caller.move_live(confirm=False)
    move = incoming_reread(caller)
    if trigger == "separate":
        if mode == "succeed_response_lost":
            with pytest.raises(ResponseLost):
                caller.publish()
        else:
            caller.publish()
    page_audit = edit({"audit": caller.audit()}, {f"audit.{path[len('audit.'):]}": value for path, value in M1_AUDITS[audit].items()})["audit"]
    if when == "after":
        move = incoming_reread(caller)
    elif when == "at":
        move = {**move, "at": page_audit["batch"]["start"]}
    receipt = caller.receipt("reconcile", page_audit)
    if when != "before":
        receipt = edit(receipt, caller.reads("reconcile"))
    receipt["move"] = move
    assert caller.log.entries()[0]["move"] is None
    return world, caller, receipt, world.tally()


def m1_real_outcome(trigger: str, when: str) -> tuple:
    if trigger == "separate" and when != "before":
        return "refused_ordering", "timestamps"
    return ("refused_ordering", "proof") if when == "after" else ("stopped_missing_authority_or_proof", "move")


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("when", M1_WHEN)
@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_in_real_fixtures_an_incoming_only_confirmation_counts_no_row_and_adds_no_write_call_or_publication(tmp_path, trigger, when, audit):
    world, caller, receipt, done = m1_real(tmp_path, trigger, when, audit)
    assert done == (1, 1, 1)
    for _ in range(2):
        decision = run(receipt)
        stopped(decision, *m1_real_outcome(trigger, when))
        m1_unverified(decision, receipt, M1_LATE if when == "after" else M1_NOT_SAVED)
        assert world.tally() == done and world.live() == world.facts.merge and caller.log.entries()[0]["move"] is None


@pytest.mark.parametrize("audit", sorted(M1_AUDITS))
@pytest.mark.parametrize("when", M1_WHEN)
@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_in_real_fixtures_saving_the_confirmation_gives_the_same_refusal_when_late_and_counts_rows_only_when_on_time(tmp_path, trigger, when, audit):
    world, caller, receipt, done = m1_real(tmp_path, trigger, when, audit)
    before = run(receipt)
    caller.log.update(world.facts.key, move=recorded(receipt["move"]))
    saved = edit(receipt, {"log": lambda _: caller.log.entries(), "move": None})
    after = run(saved)
    code, step = m1_real_outcome(trigger, when)
    if code == "refused_ordering":
        assert (after.code, after.detail, after.evidence["step"]) == (before.code, before.detail, before.evidence["step"]) == (code, before.detail, step)
        if when == "after":
            assert after.evidence["rows"] == before.evidence["rows"] and after.evidence["prerequisite"] == M1_LATE
    elif audit == "ten_passing_reports":
        allowed(after, "verified", "store_proof")
        assert len(after.proof["rows"]) == 10 and after.proof["move"] == caller.log.entries()[0]["move"]
    else:
        stopped(after, "stopped_page_check", "pages")
        assert sum(row["pass"] for row in after.evidence["rows"]) == 9
    assert world.tally() == done


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("mode", ("succeed", "succeed_response_lost"))
def test_m1_a_completed_attempt_gets_no_second_publication_or_ref_update_from_a_repeat_or_a_reconcile_after_an_incoming_only_stop(tmp_path, trigger, mode):
    if trigger == "branch" and mode != "succeed":
        pytest.skip("a branch-triggered job has no publisher response to lose")
    world, caller, receipt, done = m1_real(tmp_path, trigger, "before", mode=mode)
    assert done == (1, 1, 1)
    for _ in range(2):
        stopped(run(receipt), "stopped_missing_authority_or_proof", "move")
        assert world.tally() == done
    caller.log.update(world.facts.key, move=recorded(receipt["move"]))
    saved = edit(receipt, {"log": lambda _: caller.log.entries(), "move": None})
    verified = run(saved)
    allowed(verified, "verified", "store_proof")
    caller.store_proof(verified.proof)
    for _ in range(3):
        again = world.caller().decide("repeat")
        allowed(again, "already_verified")
        assert again.proof == verified.proof and world.tally() == done
    stopped(caller.decide("reconcile", receipt["audit"]), "refused_ordering", "log")
    stopped(run(edit(receipt, {"log": lambda _: caller.log.entries()})), "refused_ordering", "log")
    assert world.tally() == done and world.live() == world.facts.merge


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_m1_a_confirmation_read_that_raises_leaves_the_rows_unverified_and_adds_no_write_in_real_fixtures(tmp_path, trigger, monkeypatch):
    world, caller, receipt, done = m1_real(tmp_path, trigger, "before", "one_score_99")

    def failing_read(*_args, **_kwargs):
        raise OSError("the live ref's update record could not be read")

    monkeypatch.setattr(caller, "move_record", failing_read)
    try:
        move = incoming_reread(caller)
    except OSError:
        move = None
    assert move is None
    decision = run(edit(receipt, {"move": move}))
    stopped(decision, "stopped_missing_authority_or_proof", "move")
    m1_unverified(decision, receipt, M1_NOT_SAVED, rows_name_it=False)
    assert "lookup" in decision.evidence and "record_move" not in decision.evidence and world.tally() == done


M1_HOSTILE = {"bad_str": lambda: BadStr("2026-12-01T10:01:25Z"), "bad_dict": BadDict, "bad_list": BadList, "bad_key": lambda: BadKey("2026-12-01T10:01:25Z")}


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(M1_HOSTILE))
@pytest.mark.parametrize("path", ("move", "move.at", "log.0.move", "log.0.move.at", "audit.batch", "audit.batch.start"))
def test_m1_a_hostile_object_where_the_confirmation_or_the_audit_start_is_read_is_refused_not_raised_and_counts_no_row(path, kind, trigger):
    base = m1_saved(trigger, 55 if trigger == "separate" else 85, "one_score_99") if path.startswith("log.") else m1_incoming(trigger, 85, "one_score_99")
    decision = run(edit(base, {path: M1_HOSTILE[kind]()}))
    stopped(decision, "refused_invalid_input", "shape")
    assert not any(row["pass"] for row in decision.evidence.get("rows", []))


@pytest.mark.parametrize("trigger", TRIGGERS)
@pytest.mark.parametrize("kind", sorted(BAD_VALUES))
def test_m1_an_audit_start_that_is_empty_zero_negative_missing_multibyte_or_nul_is_invalid_input_and_counts_no_row(kind, trigger):
    for receipt in (m1_incoming(trigger, 85, "one_score_99"), m1_saved(trigger, 55 if trigger == "separate" else 85, "one_score_99")):
        decision = run(edit(receipt, {"audit.batch.start": BAD_VALUES[kind]}))
        stopped(decision, "refused_invalid_input", "shape")
        assert not any(row["pass"] for row in decision.evidence.get("rows", []))
