"""Focused proof for the website delivery receipt validator (hermes_cli/release_website_receipt.py).

Everything here is synthetic: an in-memory Git, a fake publisher, a fake public readback and ten
fixture Lighthouse reports. No network, credential, branch, form request or real publication
exists, and the validator under test is pure. A small driver builds a receipt from the fixtures and
a durable attempt log, asks the validator, and performs only the action the decision names, so
every side-effect assertion reads a counter on a fixture and never text the code printed.
Each test imports the module through ``_mod`` so a missing module fails that test, not collection.
"""

from __future__ import annotations

import builtins
import copy
import dataclasses
import importlib
import os
import socket
import subprocess
import time

import pytest


def _mod():
    return importlib.import_module("hermes_cli.release_website_receipt")


def sha(n: int) -> str:
    return f"{n:040x}"


REPO = "acme/raphael-site"
ORIGIN = "https://raphael.agentsbridge.net"
TARGET = {"repository": REPO, "origin": ORIGIN}
BASE, HEAD, MERGE, TREE = sha(0xBA5E), sha(0xA11CE), sha(0xC0FFEE), sha(0x7EE)
L0, S0, STALE, NEWER = sha(0x10), sha(0x50), sha(0xDEAD), sha(0xF00D)
KEY = f"{REPO}|{ORIGIN}|{MERGE}"
OPERATION = "op-" + MERGE[:12]


class RefMoved(Exception):
    """The fake remote refused a ref update: wrong expected old head, or not a fast-forward."""


class FakeGit:
    """In-memory refs for the website main and live; counts every successful ref write."""

    def __init__(self, main, live, parents):
        self.refs = {"main": main, "live": live}
        self.parents = parents
        self.ref_writes = 0
        self.after_live_write = None

    def read(self, ref):
        return self.refs[ref]

    def _descends(self, new, old):
        while new is not None:
            if new == old:
                return True
            new = self.parents.get(new)
        return False

    def fast_forward(self, ref, expected_old, new):
        if self.refs[ref] != expected_old:
            raise RefMoved(f"{ref} is {self.refs[ref]}, not {expected_old}")
        if not self._descends(new, expected_old):
            raise RefMoved(f"{new} does not descend from {expected_old}")
        self.refs[ref] = new
        self.ref_writes += 1
        if ref == "live" and self.after_live_write is not None:
            self.after_live_write(new)


class FakeSite:
    """The public address, read independently of any ref: heads, deployment and build identity."""

    def __init__(self, head, deployment="dep-0", build="build-0"):
        self.state = {"heads": [head], "deployment": deployment, "build": build}
        self.reads = 0

    def deploy(self, head, deployment, build):
        self.state = {"heads": [head], "deployment": deployment, "build": build}

    def serve_mixed(self, heads):
        self.state = {**self.state, "heads": list(heads)}

    def serve_nothing(self):
        self.state = None

    def read(self):
        self.reads += 1
        return copy.deepcopy(self.state)


class FakePublisher:
    """Counts every invocation. mode: ok, fail (terminal), lose_response (succeeds, reply lost).

    lookup answers any operation state through ``forced``, or is unreadable (returns None)."""

    def __init__(self, site, mode="ok"):
        self.site, self.mode = site, mode
        self.invocations = 0
        self.publications = 0
        self.operations = {}
        self.forced = {}
        self.unreadable = False
        self.serves_new_head = True

    def _create(self, operation_id, head, target, state, at):
        self.publications += 1
        result = {
            "deployment": f"dep-{self.publications}",
            "build": f"build-{head[:7]}",
            "source_head": head,
            "target": target,
            "actor": "release-executor",
            "started": at,
            "finished": at,
        }
        self.operations[operation_id] = {"operation": operation_id, "state": state, "result": result}
        if state == "succeeded" and self.serves_new_head:
            self.site.deploy(head, result["deployment"], result["build"])
        return self.operations[operation_id]

    def publish(self, operation_id, head, target, at):
        self.invocations += 1
        if self.mode == "fail":
            record = self._create(operation_id, head, target, "failed", at)
            return {**record, "state": "failed"}
        record = self._create(operation_id, head, target, "succeeded", at)
        return None if self.mode == "lose_response" else record

    def on_branch_move(self, head, at):
        self._create("op-" + head[:12], head, ORIGIN, "succeeded", at)

    def lookup(self, operation_id):
        if self.unreadable:
            return None
        if operation_id in self.forced:
            return copy.deepcopy(self.forced[operation_id])
        return copy.deepcopy(self.operations.get(operation_id, {"operation": operation_id, "state": "absent", "result": None}))


# --- fixture self-tests: the counters every later proof relies on ---


def test_fake_git_refuses_a_wrong_expected_old_head_and_counts_only_successful_writes():
    git = FakeGit(MERGE, L0, {MERGE: BASE, BASE: L0})
    with pytest.raises(RefMoved):
        git.fast_forward("live", STALE, MERGE)
    with pytest.raises(RefMoved):
        git.fast_forward("live", L0, STALE)
    assert (git.read("live"), git.ref_writes) == (L0, 0)
    git.fast_forward("live", L0, MERGE)
    assert (git.read("live"), git.ref_writes) == (MERGE, 1)


def test_fake_publisher_counts_every_invocation_and_answers_every_lookup_state():
    pub = FakePublisher(FakeSite(S0))
    assert pub.lookup(OPERATION)["state"] == "absent"
    pub.publish(OPERATION, MERGE, ORIGIN, "2026-12-02T10:10:00Z")
    pub.publish(OPERATION, MERGE, ORIGIN, "2026-12-02T10:10:00Z")
    assert (pub.invocations, pub.publications) == (2, 2)
    pub.forced[OPERATION] = {"operation": OPERATION, "state": "running", "result": None}
    assert pub.lookup(OPERATION)["state"] == "running"
    pub.unreadable = True
    assert pub.lookup(OPERATION) is None


def test_fake_site_serves_independently_of_the_ref_and_can_serve_nothing():
    git, site = FakeGit(MERGE, MERGE, {}), FakeSite(S0)
    assert git.read("live") == MERGE and site.read()["heads"] == [S0]
    site.serve_mixed([S0, MERGE])
    assert site.read()["heads"] == [S0, MERGE]
    site.serve_nothing()
    assert site.read() is None and site.reads == 3


# --- group 1: approved target, types, purity ---


class _Hostile(dict):
    """A dict subclass whose every read raises: it must be refused by its type, never read."""

    def _boom(self, *args, **kwargs):
        raise AssertionError("the validator read a mapping it should have refused by type")

    __getitem__ = get = __contains__ = keys = items = values = __iter__ = __len__ = _boom


class _BadText(str):
    """A str subclass whose comparison raises: only a plain str is a fact."""

    def __eq__(self, other):
        raise AssertionError("the validator compared a str subclass")

    __ne__ = __eq__


class _BadKey:
    def __repr__(self):
        raise AssertionError("the validator printed an unknown key")


def test_decision_is_frozen_and_carries_the_documented_fields():
    decision = _mod().decide(None, TARGET)
    for name in ("allowed", "code", "detail", "action", "proof", "evidence"):
        assert hasattr(decision, name)
    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.allowed = True


def test_decide_does_not_mutate_its_arguments_and_is_deterministic_on_refusals():
    receipt = {"version": 1, "request": "new", "target": dict(TARGET), "extra": [1, {"a": 2}]}
    target = dict(TARGET)
    before = copy.deepcopy((receipt, target))
    first, second = _mod().decide(receipt, target), _mod().decide(receipt, target)
    assert (receipt, target) == before and first == second


# --- synthetic evidence, ten fixture Lighthouse reports, the durable log and the driver ---

PAGES = ("/", "/how-it-works/", "/what-you-decide/", "/contact/", "/privacy/")
FORMS = ("desktop", "mobile")
CATEGORIES = ("performance", "accessibility", "best-practices", "seo")


def at(minute: int, second: int = 0) -> str:
    return f"2026-12-02T10:{minute:02d}:{second:02d}Z"


def review_record(**over):
    record = {
        "attempt": KEY, "source": "github-review-read", "at": at(0), "pull_request": 41, "base_branch": "main",
        "reviewed_base": BASE, "reviewed_tree": TREE, "head": HEAD, "implementer": "builder-profile",
        "checks": [{"name": "quality", "head": HEAD, "conclusion": "success"}],
        "reviews": [
            {"lens": "correctness", "reviewer": "reviewer-a", "head": HEAD, "verdict": "approved"},
            {"lens": "safety", "reviewer": "reviewer-b", "head": HEAD, "verdict": "approved"},
        ],
    }
    return {**record, **over}


def merge_record(**over):
    record = {
        "attempt": KEY, "source": "github-merge-readback", "at": at(1), "pull_request": 41, "base_branch": "main",
        "head": HEAD, "merge": MERGE, "parents": [BASE], "tree": TREE, "actor": "github-app",
    }
    return {**record, **over}


def approval_record(publication="publisher", **over):
    record = {
        "attempt": KEY, "source": "owner-release-decision", "at": at(2), "decision": "decision-7",
        "actor": "owner-release-executor", "authenticated": True, "merge": MERGE, "expected_live": L0,
        "expected_served": S0, "origin": ORIGIN, "publication": publication,
        "actions": ["move_live", "publish"] if publication == "publisher" else ["move_live"],
    }
    return {**record, **over}


def lighthouse_report(page, form, *, scores=None, final_url=None, status=200):
    """A synthetic Lighthouse JSON report, never a real run; every category scores 1 unless overridden."""
    scores = {name: 1 for name in CATEGORIES} if scores is None else scores
    return {
        "requestedUrl": ORIGIN + page, "finalUrl": final_url or ORIGIN + page, "status": status,
        "lighthouseVersion": "12.2.1", "browser": "HeadlessChrome/126.0", "configSettings": {"formFactor": form},
        "categories": {name: {"score": score} for name, score in scores.items()},
    }


class Log:
    """The durable attempt log: the intent and each external write are recorded before they happen."""

    def __init__(self):
        self.entries = []

    def record_intent(self, key, operation):
        self.entries.append({"version": 1, "key": key, "state": "recorded", "operation": operation, "issued": [], "proof": None})

    def issue(self, step):
        self.entries[-1]["issued"].append(step)

    def verify(self, proof):
        self.entries[-1].update(state="verified", proof=copy.deepcopy(proof))

    def snapshot(self):
        return copy.deepcopy(self.entries)


class Driver:
    """Builds a receipt from the fixtures and the log, asks the validator, and performs only the
    action the decision names. It never decides anything itself."""

    def __init__(self, git, publisher, site, publication="publisher"):
        self.git, self.publisher, self.site, self.publication = git, publisher, site, publication
        self.log, self.audit_data, self.codes, self.actions = Log(), None, [], []
        self.ticks, self.quality, self.report_overrides, self.mid_batch = 0, {MERGE: "success"}, {}, None
        self.replies = []
        if publication == "branch":
            git.after_live_write = lambda head: publisher.on_branch_move(head, self.now())

    def now(self):
        self.ticks += 1
        return at(10 + self.ticks // 60, self.ticks % 60)

    def _stamp(self, source, **fields):
        return {"attempt": KEY, "source": source, "at": self.now(), **fields}

    def observe_main(self):
        head = self.git.read("main")
        quality = {"name": "quality", "head": head, "conclusion": self.quality[head]} if head in self.quality else None
        return self._stamp("github-main-ref", head=head, quality=quality)

    def observe_live(self):
        return self._stamp("github-live-ref", head=self.git.read("live"))

    def observe_served(self):
        state = self.site.read()
        return None if state is None else self._stamp("public-readback", **state)

    def observe_operation(self):
        found = self.publisher.lookup(self.log.entries[0]["operation"]) if self.log.entries else None
        return None if found is None else self._stamp("publisher-lookup", **found)

    def receipt(self, request, **over):
        record = {
            "version": 1, "request": request, "target": dict(TARGET), "attempt": {"key": KEY, "merge": MERGE},
            "log": self.log.snapshot(), "approval": approval_record(self.publication), "review": review_record(),
            "merge": merge_record(), "main": self.observe_main(), "live": self.observe_live(),
            "served": self.observe_served(), "operation": self.observe_operation(), "audit": copy.deepcopy(self.audit_data),
        }
        return {**record, **over}

    def _row(self, page, form):
        report = lighthouse_report(page, form, **self.report_overrides.get((page, form), {}))
        state = self.site.read() or {"heads": [NEWER], "deployment": "none", "build": "none"}
        return {
            "attempt": KEY, "source": "verifier-1", "at": self.now(), "page": page, "form_factor": form,
            "requested_url": report["requestedUrl"], "final_url": report["finalUrl"], "status": report["status"],
            "head": state["heads"][0], "deployment": state["deployment"], "build": state["build"],
            "lighthouse": report["lighthouseVersion"], "browser": report["browser"].replace(" ", "_"),
            "report": f"report-{form}-{page.strip('/') or 'home'}",
            "scores": {name: entry["score"] for name, entry in report["categories"].items()},
        }

    def run_page_checks(self):
        before = self.observe_served()
        rows = [self._row(page, form) for page in PAGES for form in FORMS]
        if self.mid_batch is not None:
            self.mid_batch()
        self.audit_data = {"before": before, "pages": rows, "after": self.observe_served()}

    def _record_intent(self, decision):
        self.log.record_intent(KEY, OPERATION)

    def _move_live(self, decision):
        self.log.issue("move_live")
        self.git.fast_forward("live", L0, MERGE)

    def _publish(self, decision):
        self.log.issue("publish")
        self.replies.append(self.publisher.publish(OPERATION, MERGE, ORIGIN, self.now()))

    def _store_proof(self, decision):
        self.log.verify(decision.proof)

    def _page_checks(self, decision):
        self.run_page_checks()

    ACTIONS = {
        "record_intent": _record_intent, "move_live": _move_live, "publish": _publish,
        "run_page_checks": _page_checks, "store_proof": _store_proof,
    }

    def act(self, decision):
        self.codes.append(decision.code)
        self.actions.append(decision.action)
        handler = self.ACTIONS.get(decision.action)
        if handler is not None:
            handler(self, decision)
        return decision

    def step(self, request="reconcile", **over):
        return self.act(_mod().decide(self.receipt(request, **over), TARGET))

    def run_to_end(self, limit=10):
        decisions = [self.step("new")]
        while len(decisions) < limit and decisions[-1].allowed and decisions[-1].action not in ("none", "observe_publication", "store_proof"):
            decisions.append(self.step("reconcile"))
        return decisions


def make_driver(publication="publisher", publisher_mode="ok"):
    git = FakeGit(MERGE, L0, {MERGE: BASE, BASE: L0})
    site = FakeSite(S0)
    return Driver(git, FakePublisher(site, publisher_mode), site, publication)


# --- group 2: binding, presence, orderings, timestamp order ---


def _decide(receipt):
    return _mod().decide(receipt, TARGET)


def _set(receipt, path, **changes):
    """Replace the record at path (keys and list indexes) with a copy that has the changes applied."""
    holder = receipt
    for part in path[:-1]:
        holder = holder[part]
    holder[path[-1]] = {**holder[path[-1]], **changes}
    return receipt


def proof_record(**over):
    record = {
        "attempt": KEY, "head": HEAD, "merge": MERGE, "live": MERGE, "served": MERGE, "deployment": "dep-1",
        "build": "build-" + MERGE[:7], "operation": OPERATION, "pages": 10, "verified_at": at(11),
    }
    return {**record, **over}


def log_entry(key=KEY, state="recorded", **over):
    entry = {"version": 1, "key": key, "state": state, "operation": OPERATION, "issued": [],
             "proof": proof_record() if state == "verified" else None}
    return {**entry, **over}


def driven_to_audit(publication="publisher"):
    """A driver whose attempt was written by hand (no decision involved) up to the finished page batch."""
    driver = make_driver(publication)
    driver.log.record_intent(KEY, OPERATION)
    driver.log.issue("move_live")
    driver.git.fast_forward("live", L0, MERGE)
    if publication == "publisher":
        driver.log.issue("publish")
        driver.publisher.publish(OPERATION, MERGE, ORIGIN, driver.now())
    driver.run_page_checks()
    return driver


def _untouched(driver):
    assert (driver.git.ref_writes, driver.publisher.invocations, driver.publisher.publications) == (0, 0, 0)


OTHER_KEY = f"{REPO}|{ORIGIN}|{STALE}"
RECORDS = ["approval", "review", "merge", "main", "live", "served"]
AUDIT_PATHS = [("operation",), ("audit", "before"), ("audit", "after"), ("audit", "pages", 0), ("audit", "pages", 9)]


UNBOUND, INVALID, ORDERING = "refused_unbound_input", "refused_invalid_input", "refused_ordering"
MISSING, STALE_HEAD, HELD = "stopped_missing_authority_or_proof", "stopped_stale_head", "stopped_publication"
RECORD_PATHS = [(name,) for name in RECORDS] + AUDIT_PATHS
BAD_HEADS = [HEAD[:8], HEAD.upper(), HEAD + " ", HEAD[:39], HEAD + "0", "0" * 40, None, 12345, HEAD[:39] + "\x00", HEAD[:39] + "é", ""]
HEAD_FIELDS = [("approval", "merge"), ("approval", "expected_live"), ("approval", "expected_served"),
               ("review", "head"), ("merge", "merge"), ("main", "head")]


def _counts(driver):
    return driver.git.ref_writes, driver.publisher.invocations, driver.publisher.publications


def _world(driver):
    return _counts(driver), copy.deepcopy(driver.log.entries), dict(driver.git.refs), copy.deepcopy(driver.site.state)


def _edit(path, **changes):
    return lambda receipt: _set(receipt, path, **changes)


def _retarget(**changes):
    return lambda receipt: receipt.update(target={**TARGET, **changes})


def _refused(edit=None, *, request="reconcile", target=TARGET, base=None):
    """Decide on an edited receipt and let the driver do whatever the decision names: nothing may change."""
    driver = base or driven_to_audit()
    receipt = driver.receipt(request)
    if edit is not None:
        edit(receipt)
    before = _world(driver)
    decision = driver.act(_mod().decide(receipt, target))
    assert driver.actions[-1] == "none" and _world(driver) == before
    return decision


UNBOUND_INPUT = (
    [(f"approved_repository_{repo}", {"repository": repo, "origin": ORIGIN}, None, UNBOUND, "target") for repo in (
        "mtbitcr/hermes-agent", "mtbitcr/raphael-workspace", "MTBITCR/Hermes-Agent", "MtbitCR/RAPHAEL-WORKSPACE")]
    + [(f"approved_origin_{origin or 'empty'}", {"repository": REPO, "origin": origin}, None, UNBOUND, "target") for origin in (
        "https://example.com", "http://raphael.agentsbridge.net", ORIGIN + "/", ORIGIN.upper(),
        "https://raphael.agentsbridge.net:8443", "https://raphael.agentsbridge.net.evil.example", "")]
    + [(f"receipt_target_{name}", TARGET, _retarget(**change), UNBOUND, "target") for name, change in (
        ("other_repository", {"repository": "acme/other-site"}), ("repository_case", {"repository": "acme/Raphael-Site"}),
        ("platform", {"repository": "mtbitcr/hermes-agent"}), ("origin_slash", {"origin": ORIGIN + "/"}))]
    + [(f"attempt_{name}", TARGET, edit, UNBOUND, "target") for name, edit in (
        ("key", lambda r: r["attempt"].update(key=OTHER_KEY)), ("merge", lambda r: r["attempt"].update(merge=STALE)),
        ("approval_merge", _edit(("approval",), merge=STALE)), ("approval_origin", _edit(("approval",), origin=ORIGIN + "/")),
        ("merge_record", _edit(("merge",), merge=STALE)), ("operation_lookup", _edit(("operation",), operation="op-other")))]
    + [(f"{'.'.join(map(str, path))}_of_another_attempt", TARGET, _edit(path, attempt=OTHER_KEY), UNBOUND, "target") for path in RECORD_PATHS]
    + [(f"{'.'.join(path)}_{bad!r:.14}", TARGET, _edit(path[:1], **{path[1]: bad}), INVALID, "shape") for path in HEAD_FIELDS for bad in BAD_HEADS]
    + [("missing_release_approval", TARGET, lambda r: r.update(approval=None), MISSING, "approval")]
)


@pytest.mark.parametrize("target,edit,code,step", [row[1:] for row in UNBOUND_INPUT], ids=[row[0] for row in UNBOUND_INPUT])
def test_refuse_unbound_input(target, edit, code, step):
    decision = _refused(edit, target=target)
    assert (decision.allowed, decision.code, decision.evidence["step"]) == (False, code, step)


BAD_TARGETS = [
    None, [], "acme/raphael-site", b"x", 0, {"repository": REPO}, {"origin": ORIGIN},
    {"repository": REPO, "origin": ORIGIN, "extra": 1}, {"repository": None, "origin": ORIGIN},
    {"repository": REPO, "origin": None}, {"repository": "", "origin": ORIGIN},
    {"repository": "no-slash", "origin": ORIGIN}, {"repository": "a/b/c", "origin": ORIGIN},
    {"repository": "acme/site\x00", "origin": ORIGIN}, {"repository": "acme/sité", "origin": ORIGIN},
    {"repository": " acme/site", "origin": ORIGIN}, _Hostile(),
]
BAD_RECEIPTS = [None, [], "", b"{}", 0, 1.5, True, (), {}, {"version": 1}, {"version": 1, "request": "new"}, [{}], _Hostile()]


@pytest.mark.parametrize("target,receipt", [(bad, {}) for bad in BAD_TARGETS] + [(TARGET, bad) for bad in BAD_RECEIPTS], ids=lambda value: None)
def test_refuse_invalid_input_a_target_or_receipt_that_is_not_a_structured_record(target, receipt):
    decision = _mod().decide(receipt, target)
    assert (decision.allowed, decision.code, decision.action, decision.proof) == (False, INVALID, "none", None)


VALUE_CASES = [
    (("review",), "pull_request", 0), (("review",), "pull_request", -1), (("review",), "pull_request", True),
    (("review",), "pull_request", "41"), (("review",), "pull_request", 1.0), (("main",), "source", ""),
    (("main",), "source", None), (("main",), "source", "has space"), (("main",), "source", "x" * 201),
    (("main",), "source", "nul\x00"), (("main",), "source", "sité"), (("live",), "at", "2026-12-02 10:00:00"),
    (("live",), "at", "2026-12-02T10:00:00+00:00"), (("live",), "at", "2026-13-02T10:00:00Z"),
    (("live",), "at", "2026-02-30T10:00:00Z"), (("live",), "at", "2026-12-02T24:00:00Z"),
    (("live",), "at", "2026-12-02T10:60:00Z"), (("live",), "at", ""), (("live",), "at", None),
    (("approval",), "authenticated", 1), (("approval",), "authenticated", False), (("approval",), "publication", "other"),
    (("approval",), "actions", ("move_live",)), (("approval",), "actions", ["rollback"]),
    (("review",), "checks", ()), (("review",), "reviews", None), (("served",), "heads", []),
    (("served",), "heads", [HEAD[:8]]), (("served",), "heads", HEAD),
]
BAD_TOKENS = ["", "nul\x00", "sité", "has space", "x" * 201]
BAD_TIMES = ["", "2026-12-02", "2026-13-02T10:00:00Z", "2026-12-02T10:00:00+00:00", None]
ROW = ("audit", "pages", 0)
FULL = dict.fromkeys(CATEGORIES, 1)
VALUE_CASES += (
    [(path, name, bad) for path, name in (
        (("approval",), "decision"), (("approval",), "actor"), (("review",), "implementer"), (("merge",), "actor"),
        (("served",), "deployment"), (("served",), "build"), (("operation",), "operation"), (("operation", "result"), "actor"),
        (ROW, "browser"), (ROW, "report"), (ROW, "final_url")) for bad in BAD_TOKENS]
    + [(path, name, bad) for path, name in (
        (("approval",), "at"), (("operation", "result"), "started"), (("operation", "result"), "finished"), (ROW, "at")) for bad in BAD_TIMES]
    + [(ROW, "status", bad) for bad in (0, -1, True, "200", 200.0)]
    + [(ROW, "scores", {**FULL, "seo": bad}) for bad in (True, "1", [1], {})]
    + [(ROW, "scores", {**FULL, "extra": 1}), (ROW, "scores", None), (ROW, "scores", [])]
)
INVALID_EDITS = [_edit(path, **{field: bad}) for path, field, bad in VALUE_CASES] + [
    _edit(("main",), source=_BadText("x")), _edit(("approval",), merge=_BadText(MERGE)), _edit(("live",), at=_BadText(at(3))),
    lambda r: r["main"].update({_BadKey(): 1}),
    lambda r: r["log"][0].pop("issued"), lambda r: r["log"][0].pop("proof"), lambda r: r.update(review=_Hostile()),
    lambda r: r["log"].append(_Hostile()), lambda r: r["audit"]["pages"].append(_Hostile()), lambda r: r["main"].update(quality=_Hostile()),
    *[lambda r, bad=bad: r["log"].append(log_entry(bad)) for bad in BAD_TOKENS],
    *[lambda r, bad=bad: r["log"].append(log_entry(OTHER_KEY, operation=bad)) for bad in BAD_TOKENS],
    lambda r: r.update(version=0), lambda r: r.update(version=2), lambda r: r.update(version="1"),
    lambda r: r.update(version=True), lambda r: r.pop("version"), lambda r: r.update(extra=1),
    lambda r: r.update(request=None), lambda r: r.update(request=""), lambda r: r.update(request="new "),
    lambda r: r.update(request="neü"), lambda r: r.update(request="ne\x00w"), lambda r: r["attempt"].update(extra=1),
    lambda r: r["main"].update(extra=1), lambda r: r["main"].pop("head"), lambda r: r.update(log=None),
    lambda r: r.update(log=({},)), lambda r: r["log"].append({**log_entry(OTHER_KEY, "verified"), "version": 0}),
    lambda r: r["log"].append({**log_entry(OTHER_KEY, "verified"), "proof": None}),
    lambda r: r["log"].append({**log_entry(OTHER_KEY, "recorded"), "proof": proof_record()}),
    lambda r: r["log"].append({**log_entry(OTHER_KEY), "state": "retrying"}),
]


@pytest.mark.parametrize("edit", INVALID_EDITS, ids=lambda edit: None)
def test_refuse_invalid_input_a_malformed_value_an_unknown_key_or_a_record_of_the_previous_version(edit):
    decision = _refused(edit)
    assert (decision.allowed, decision.code, decision.evidence["step"]) == (False, INVALID, "shape")


def _log(*entries):
    return lambda receipt: receipt.update(log=copy.deepcopy(list(entries)))


def _new_with_only(name):
    return lambda receipt: receipt.update(log=[], **{later: None for later in ("operation", "audit") if later != name})


OUT_OF_ORDER = [
    ("new_while_this_attempt_is_recorded", "new", _log(log_entry()), "log"),
    ("new_after_this_attempt_was_verified", "new", _log(log_entry(state="verified")), "log"),
    ("new_while_another_attempt_is_recorded", "new", _log(log_entry(OTHER_KEY)), "log"),
    ("new_while_two_others_are_recorded", "new", _log(log_entry(OTHER_KEY), log_entry(OTHER_KEY)), "log"),
    ("reconcile_with_nothing_recorded", "reconcile", _log(), "log"),
    ("reconcile_of_a_verified_attempt", "reconcile", _log(log_entry(state="verified")), "log"),
    ("reconcile_of_a_duplicated_record", "reconcile", _log(log_entry(), log_entry()), "log"),
    ("reconcile_beside_another_recorded_attempt", "reconcile", _log(log_entry(), log_entry(OTHER_KEY)), "log"),
    ("repeat_with_nothing_recorded", "repeat", _log(), "log"),
    ("repeat_of_an_unverified_attempt", "repeat", _log(log_entry()), "log"),
    ("repeat_of_a_duplicated_record", "repeat", _log(log_entry(state="verified"), log_entry(state="verified")), "log"),
    ("repeat_beside_another_recorded_attempt", "repeat", _log(log_entry(state="verified"), log_entry(OTHER_KEY)), "log"),
    ("new_carrying_an_operation", "new", _new_with_only("operation"), "evidence_set"),
    ("new_carrying_an_audit", "new", _new_with_only("audit"), "evidence_set"),
    *[(f"issued_{'_'.join(issued)}", "reconcile", _log(log_entry(issued=issued)), "log") for issued in (
        ["publish"], ["publish", "move_live"], ["move_live", "move_live"], ["move_live", "publish", "publish"])],
    *[(f"request_{name}", name, None, "request") for name in ("rollback", "retry", "publish", "NEW", "verify")],
    ("review_after_the_merge", "reconcile", _edit(("review",), at=at(5)), "timestamps"),
    ("merge_after_the_approval", "reconcile", _edit(("merge",), at=at(5)), "timestamps"),
    ("approval_after_the_fresh_reads", "reconcile", _edit(("approval",), at=at(30)), "timestamps"),
    ("main_before_the_approval", "reconcile", _edit(("main",), at=at(0)), "timestamps"),
    ("live_before_the_approval", "reconcile", _edit(("live",), at=at(1)), "timestamps"),
    ("served_before_the_approval", "reconcile", _edit(("served",), at=at(1)), "timestamps"),
    ("operation_read_before_the_publisher_finished", "reconcile", _edit(("operation",), at=at(10, 0)), "timestamps"),
    ("publisher_started_after_it_finished", "reconcile", _edit(("operation", "result"), started=at(40)), "timestamps"),
    ("publisher_started_before_the_approval", "reconcile", _edit(("operation", "result"), started=at(1)), "timestamps"),
    ("served_read_before_the_publisher_finished", "reconcile", _edit(("served",), at=at(10, 0)), "timestamps"),
    ("first_readback_before_the_publisher_finished", "reconcile", _edit(("audit", "before"), at=at(10, 0)), "timestamps"),
    ("page_result_before_the_first_readback", "reconcile", _edit(("audit", "pages", 0), at=at(10, 1)), "timestamps"),
    ("last_readback_before_the_page_results", "reconcile", _edit(("audit", "after"), at=at(10, 2)), "timestamps"),
]


@pytest.mark.parametrize("request_name,edit,step", [row[1:] for row in OUT_OF_ORDER], ids=[row[0] for row in OUT_OF_ORDER])
def test_refuse_overlapping_or_out_of_order_attempt(request_name, edit, step):
    decision = _refused(edit, request=request_name)
    assert (decision.allowed, decision.code, decision.evidence["step"]) == (False, ORDERING, step)


NEW_NEEDS = ["approval", "review", "merge", "main", "live", "served"]
RECONCILE_NEEDS = ["approval", "review", "merge", "live", "served", "operation"]
REPEAT_NEEDS = ["live", "served", "operation"]


def _receipt_for(request_name):
    driver = make_driver()
    if request_name == "new":
        return driver.receipt("new")
    driver.log.entries = [log_entry(state="verified" if request_name == "repeat" else "recorded")]
    return driver.receipt(request_name)


@pytest.mark.parametrize("request_name,name", [("new", n) for n in NEW_NEEDS] + [("reconcile", n) for n in RECONCILE_NEEDS]
                         + [("repeat", n) for n in REPEAT_NEEDS], ids=lambda value: None)
def test_missing_evidence_required_for_the_request_is_reported_not_invented(request_name, name):
    receipt = _receipt_for(request_name)
    receipt[name] = None
    decision = _decide(receipt)
    assert (decision.allowed, decision.code, decision.action) == (False, "stopped_missing_authority_or_proof", "none")
    assert decision.evidence["step"] == name and decision.evidence["missing"] == [name]
    assert decision.evidence["observed"][name] == "unknown"


def test_missing_evidence_every_missing_record_is_named_not_just_the_first():
    receipt = _receipt_for("new")
    receipt["approval"] = receipt["live"] = None
    decision = _decide(receipt)
    assert decision.evidence["missing"] == ["approval", "live"]


# --- group 3: a new eligible attempt and the evidence it stands on ---


def test_exact_head_success_a_new_attempt_is_eligible_and_only_asks_to_record_intent():
    driver = make_driver()
    decision = driver.step("new")
    assert (decision.allowed, decision.code, decision.action, decision.proof) == (True, "eligible_new_attempt", "record_intent", None)
    _untouched(driver)
    assert driver.log.entries == [{"version": 1, "key": KEY, "state": "recorded", "operation": OPERATION, "issued": [], "proof": None}]


def test_exact_head_success_other_verified_attempts_do_not_block_a_new_one_and_equal_times_are_in_order():
    receipt = make_driver().receipt("new")
    receipt["log"] = [log_entry(OTHER_KEY, "verified", proof=proof_record(attempt=OTHER_KEY, merge=STALE))]
    for name in ("review", "merge", "approval", "main", "live", "served"):
        receipt[name]["at"] = at(3)
    assert _decide(receipt).code == "eligible_new_attempt"


def test_decide_makes_no_network_file_process_or_clock_call_and_changes_nothing(monkeypatch):
    module = _mod()
    receipt = make_driver().receipt("new")
    before = copy.deepcopy(receipt)

    def touched(*args, **kwargs):
        raise AssertionError("the validator reached outside itself")

    with monkeypatch.context() as patched:
        for owner, name in [(socket, "socket"), (socket, "create_connection"), (socket, "getaddrinfo"), (subprocess, "Popen"),
                            (os, "system"), (builtins, "open"), (time, "time"), (time, "monotonic")]:
            patched.setattr(owner, name, touched)
        first, second = module.decide(receipt, TARGET), module.decide(receipt, TARGET)
    assert first == second and first.code == "eligible_new_attempt" and receipt == before


@pytest.mark.parametrize("field", ["expected_live", "expected_served"])
def test_stale_main_or_live_an_approval_expecting_the_merge_to_be_live_or_served_already_is_stale(field):
    receipt = _set(make_driver().receipt("new"), ("approval",), **{field: MERGE})
    decision = _decide(receipt)
    assert (decision.code, decision.evidence["step"]) == ("stopped_stale_head", "approval")


def test_stale_main_or_live_missing_served_proof_is_unknown_not_assumed_equal():
    driver = make_driver()
    driver.site.serve_nothing()
    decision = driver.step("new")
    assert (decision.code, decision.evidence["step"], decision.evidence["observed"]["served"]) == ("stopped_missing_authority_or_proof", "served", "unknown")
    _untouched(driver)


def test_stale_main_or_live_a_stop_receipt_carries_key_approval_time_sources_and_a_read_only_next_step():
    driver = make_driver()
    driver.git.refs["main"] = NEWER
    decision = driver.step("new")
    evidence = decision.evidence
    assert (evidence["key"], evidence["approval"], evidence["at"]) == (KEY, "decision-7", at(10, 3))
    assert evidence["sources"]["main"] == "github-main-ref" and evidence["next"] and decision.action == "none"


@pytest.mark.parametrize("quality", [
    None, {"name": "quality", "head": MERGE, "conclusion": "failure"}, {"name": "quality", "head": HEAD, "conclusion": "success"},
    {"name": "lint", "head": MERGE, "conclusion": "success"},
], ids=["none", "failed", "other_head", "other_check"])
def test_new_attempt_needs_a_successful_quality_run_on_the_merge_at_main(quality):
    receipt = make_driver().receipt("new")
    receipt["main"]["quality"] = quality
    decision = _decide(receipt)
    assert (decision.code, decision.evidence["step"]) == ("stopped_missing_authority_or_proof", "main")


GATE_BREAKS = {
    "no_reviews": (lambda r: r["review"].update(reviews=[]), "review"),
    "one_review": (lambda r: r["review"].update(reviews=r["review"]["reviews"][:1]), "review"),
    "same_lens_twice": (lambda r: r["review"]["reviews"][1].update(lens="correctness"), "review"),
    "not_approved": (lambda r: r["review"]["reviews"][1].update(verdict="changes_requested"), "review"),
    "review_of_another_head": (lambda r: r["review"]["reviews"][1].update(head=STALE), "review"),
    "implementer_reviewed": (lambda r: r["review"]["reviews"][1].update(reviewer="builder-profile"), "review"),
    "no_checks": (lambda r: r["review"].update(checks=[]), "review"),
    "quality_failed": (lambda r: r["review"]["checks"][0].update(conclusion="failure"), "review"),
    "quality_on_another_head": (lambda r: r["review"]["checks"][0].update(head=STALE), "review"),
    "other_check_only": (lambda r: r["review"]["checks"][0].update(name="lint"), "review"),
    "other_pull_request": (lambda r: r["merge"].update(pull_request=42), "merge"),
    "merged_into_another_branch": (lambda r: r["merge"].update(base_branch="live"), "merge"),
    "reviewed_on_another_branch": (lambda r: r["review"].update(base_branch="live"), "merge"),
    "reviewed_base_not_a_parent": (lambda r: r["merge"].update(parents=[STALE]), "merge"),
    "no_parents": (lambda r: r["merge"].update(parents=[]), "merge"),
    "other_tree": (lambda r: r["merge"].update(tree=STALE), "merge"),
    "no_move_live": (lambda r: r["approval"].update(actions=[]), "approval"),
    "publisher_without_publish": (lambda r: r["approval"].update(actions=["move_live"]), "approval"),
    "publish_only": (lambda r: r["approval"].update(actions=["publish"]), "approval"),
    "branch_with_a_second_trigger": (lambda r: r["approval"].update(publication="branch"), "approval"),
}


@pytest.mark.parametrize("request_name", ["new", "reconcile"])
@pytest.mark.parametrize("name", list(GATE_BREAKS))
def test_new_attempt_and_reconcile_both_need_the_independent_review_the_matching_merge_and_the_scoped_approval(request_name, name):
    receipt = _receipt_for(request_name)
    change, step = GATE_BREAKS[name]
    change(receipt)
    decision = _decide(receipt)
    assert (decision.allowed, decision.code, decision.evidence["step"]) == (False, "stopped_missing_authority_or_proof", step)


@pytest.mark.parametrize("request_name", ["new", "reconcile"])
def test_new_attempt_and_reconcile_refuse_a_merge_of_another_head_than_the_reviewed_one(request_name):
    receipt = _receipt_for(request_name)
    receipt["merge"]["head"] = STALE
    decision = _decide(receipt)
    assert (decision.code, decision.evidence["step"]) == ("stopped_stale_head", "merge")
    assert decision.evidence["expected"]["head"] == HEAD


# --- group 4: reconciling one recorded attempt ---

STAGES = {"new": 0, "recorded": 1, "moved": 2, "published": 3}


def _at(stage, publication="publisher", mode="ok"):
    """A driver stepped by the validator's own decisions up to: nothing, intent recorded, live moved, publication dispatched."""
    driver = make_driver(publication, mode)
    if STAGES[stage]:
        driver.run_to_end(limit=STAGES[stage])
    return driver


def _result(driver):
    return copy.deepcopy(driver.publisher.operations[OPERATION]["result"])


def _answer(driver, state, result=None):
    driver.publisher.forced[OPERATION] = {"operation": OPERATION, "state": state, "result": result}


def _newer_deploy(driver):
    driver.site.deploy(NEWER, "dep-x", "build-x")


STALE_CASES = [
    ("new_main_moved", "new", lambda d: d.git.refs.update(main=NEWER), "main", MERGE, NEWER),
    ("new_live_other", "new", lambda d: d.git.refs.update(live=STALE), "live", L0, STALE),
    ("new_live_newer", "new", lambda d: d.git.refs.update(live=NEWER), "live", L0, NEWER),
    ("new_live_already_at_the_merge", "new", lambda d: d.git.refs.update(live=MERGE), "live", L0, MERGE),
    ("new_served_mixed", "new", lambda d: d.site.serve_mixed([S0, NEWER]), "served", [S0], [S0, NEWER]),
    ("new_served_newer", "new", _newer_deploy, "served", [S0], [NEWER]),
    ("new_served_already_the_merge", "new", lambda d: d.site.deploy(MERGE, "dep-x", "build-x"), "served", [S0], [MERGE]),
    ("main_moved_after_the_decision", "recorded", lambda d: d.git.refs.update(main=NEWER), "main", MERGE, NEWER),
    ("live_moved_by_another_after_the_decision", "recorded", lambda d: d.git.refs.update(live=STALE), "live", L0, STALE),
    ("live_at_the_merge_unexplained", "recorded", lambda d: d.git.refs.update(live=MERGE), "live", L0, MERGE),
    ("served_changed_after_the_decision", "recorded", _newer_deploy, "served", [S0], [NEWER]),
    ("served_changed_after_the_live_move", "moved", _newer_deploy, "served", [S0], [NEWER]),
    ("live_move_issued_but_not_seen", "recorded", lambda d: d.log.issue("move_live"), "live", MERGE, L0),
    ("live_moved_on_after_the_attempts_move", "moved", lambda d: d.git.refs.update(live=NEWER), "live", MERGE, NEWER),
]


@pytest.mark.parametrize("stage,mutate,step,expected,observed", [row[1:] for row in STALE_CASES], ids=[row[0] for row in STALE_CASES])
def test_stale_main_or_live(stage, mutate, step, expected, observed):
    driver = _at(stage)
    mutate(driver)
    before = _world(driver)
    decision = driver.step("new" if stage == "new" else "reconcile")
    assert (decision.allowed, decision.code, decision.action, decision.evidence["step"]) == (False, STALE_HEAD, "none", step)
    assert (decision.evidence["expected"][step], decision.evidence["observed"][step]) == (expected, observed)
    assert driver.actions[-1] == "none" and _world(driver) == before


HELD_CASES = [
    ("publication_before_the_move", "recorded", "publisher", "ok", lambda d: _answer(d, "succeeded"), HELD, "publication"),
    ("terminal_failure", "published", "publisher", "fail", lambda d: None, HELD, "publication"),
    ("operation_unknown", "published", "publisher", "ok", lambda d: _answer(d, "unknown"), HELD, "publication"),
    ("operation_absent_after_dispatch", "published", "publisher", "ok", lambda d: _answer(d, "absent"), HELD, "publication"),
    ("success_without_result", "published", "publisher", "ok", lambda d: _answer(d, "succeeded"), HELD, "publication"),
    ("result_for_unfinished_operation", "published", "publisher", "ok", lambda d: _answer(d, "running", _result(d)), HELD, "publication"),
    ("dispatch_issued_though_branch_publishes", "moved", "branch", "ok", lambda d: d.log.issue("publish"), HELD, "publication"),
    ("operation_this_attempt_never_issued", "moved", "publisher", "ok", lambda d: d.publisher.on_branch_move(MERGE, d.now()), HELD, "publication"),
    ("result_of_another_head", "published", "publisher", "ok", lambda d: _answer(d, "succeeded", {**_result(d), "source_head": STALE}), HELD, "result"),
    ("result_for_another_target", "published", "publisher", "ok", lambda d: _answer(d, "succeeded", {**_result(d), "target": "https://x.example"}), HELD, "result"),
    ("old_head_still_served", "published", "publisher", "ok", lambda d: d.site.deploy(S0, "dep-0", "build-0"), HELD, "readback"),
    ("mixed_heads_served", "published", "publisher", "ok", lambda d: d.site.serve_mixed([MERGE, S0]), HELD, "readback"),
    ("other_deployment_served", "published", "publisher", "ok", lambda d: d.site.deploy(MERGE, "dep-9", "build-9"), HELD, "readback"),
    ("newer_head_served", "published", "publisher", "ok", lambda d: d.site.deploy(NEWER, "dep-9", "build-9"), HELD, "readback"),
    ("served_unreadable", "published", "publisher", "ok", lambda d: d.site.serve_nothing(), MISSING, "served"),
    ("publisher_unreadable", "published", "publisher", "ok", lambda d: setattr(d.publisher, "unreadable", True), MISSING, "operation"),
]


@pytest.mark.parametrize("stage,publication,mode,mutate,code,step", [row[1:] for row in HELD_CASES], ids=[row[0] for row in HELD_CASES])
def test_publication_fails_or_serves_old_head(stage, publication, mode, mutate, code, step):
    driver = _at(stage, publication, mode)
    mutate(driver)
    before = _world(driver)
    for _ in range(2):
        decision = driver.step("reconcile")
        assert (decision.allowed, decision.code, decision.action, decision.proof, decision.evidence["step"]) == (False, code, "none", None, step)
        assert _world(driver) == before
    if code == HELD:
        assert (decision.evidence["outcome"], decision.evidence["expected"]["served"]) == (driver.publisher.lookup(OPERATION)["state"], [MERGE])
    assert driver.log.entries[0]["state"] == "recorded"


MAIN_UNPROVEN = {"main_unread": lambda d: {"main": None}, "main_quality_failed": lambda d: d.quality.update({MERGE: "failure"})}


@pytest.mark.parametrize("name", list(MAIN_UNPROVEN))
def test_reconcile_before_the_live_move_needs_a_fresh_main_with_a_successful_quality_run(name):
    driver = _at("recorded")
    overrides = MAIN_UNPROVEN[name](driver) or {}
    before = _world(driver)
    decision = driver.step("reconcile", **overrides)
    assert (decision.code, decision.action, decision.evidence["step"]) == (MISSING, "none", "main")
    assert _world(driver) == before


def test_reconcile_branch_path_observes_the_triggered_job_and_never_dispatches_one():
    driver = _at("moved", "branch")
    assert (driver.log.entries[0]["issued"], _counts(driver)) == (["move_live"], (1, 0, 1))
    assert driver.step("reconcile").code == "await_page_results"
    assert _counts(driver) == (1, 0, 1)


@pytest.mark.parametrize("publication,state", [("branch", "absent"), ("branch", "queued"), ("publisher", "queued"), ("publisher", "running")])
def test_reconcile_an_unfinished_publication_is_awaited_and_nothing_is_dispatched(publication, state):
    driver = _at("moved" if publication == "branch" else "published", publication)
    _answer(driver, state)
    before = _counts(driver)
    decision = driver.step("reconcile")
    assert (decision.allowed, decision.code, decision.action) == (True, "await_publication", "observe_publication")
    assert _counts(driver) == before


def test_reconcile_a_main_that_moved_on_after_the_live_move_does_not_stop_the_approved_merge():
    driver = _at("moved")
    driver.git.refs["main"] = NEWER
    assert driver.step("reconcile", main=None).code == "publish_eligible"
    assert _counts(driver) == (1, 1, 1)


def test_a_live_write_refused_after_the_intent_is_recorded_is_never_repeated_and_reconciles_as_stale():
    driver = _at("recorded")
    decision = _decide(driver.receipt("reconcile"))
    assert (decision.code, decision.action) == ("move_live_eligible", "move_live")
    driver.git.refs["live"] = STALE
    with pytest.raises(RefMoved):
        driver.act(decision)
    assert (driver.log.entries[0]["issued"], _counts(driver)) == (["move_live"], (0, 0, 0))
    for _ in range(2):
        stopped = driver.step("reconcile")
        assert (stopped.code, stopped.action, stopped.evidence["step"]) == (STALE_HEAD, "none", "live")
        assert (stopped.evidence["expected"]["live"], stopped.evidence["observed"]["live"], _counts(driver)) == (MERGE, STALE, (0, 0, 0))


# --- group 5: the ten page results, verified, and repeat of a verified attempt ---

ABSENT = object()


def _scores(category=None, value=1):
    """All four categories at 100, with one changed or (ABSENT) left out."""
    scores = dict.fromkeys(CATEGORIES, 1)
    if value is ABSENT:
        del scores[category]
    elif category is not None:
        scores[category] = value
    return scores


def _verified(publication="publisher", mode="ok"):
    driver = make_driver(publication, mode)
    driver.run_to_end()
    assert driver.codes[-1] == "verified"
    return driver


def test_exact_head_success():
    driver = make_driver()
    decisions = driver.run_to_end()
    assert driver.codes == ["eligible_new_attempt", "move_live_eligible", "publish_eligible", "await_page_results", "verified"]
    assert driver.actions == ["record_intent", "move_live", "publish", "run_page_checks", "store_proof"]
    proof, entry = decisions[-1].proof, driver.log.entries[0]
    assert [decision.proof for decision in decisions[:-1]] == [None] * 4
    assert {key: value for key, value in proof.items() if key != "verified_at"} == {
        "attempt": KEY, "head": HEAD, "merge": MERGE, "live": MERGE, "served": MERGE, "deployment": "dep-1",
        "build": "build-" + MERGE[:7], "operation": OPERATION, "pages": 10,
    }
    assert proof["verified_at"] >= driver.audit_data["after"]["at"]
    assert (entry["state"], entry["issued"], entry["proof"]) == ("verified", ["move_live", "publish"], proof)
    assert (driver.git.refs, driver.site.state["heads"], len(driver.audit_data["pages"])) == ({"main": MERGE, "live": MERGE}, [MERGE], 10)
    assert _counts(driver) == (1, 1, 1)


def test_exact_head_success_a_branch_trigger_publishes_without_any_publisher_call():
    driver = _verified("branch")
    assert (driver.codes, _counts(driver)) == (["eligible_new_attempt", "move_live_eligible", "await_page_results", "verified"], (1, 0, 1))


def test_repeat_and_lost_response():
    driver = _at("published", mode="lose_response")
    assert (driver.replies, _counts(driver)) == ([None], (1, 1, 1))
    driver.publisher.unreadable = True
    for _ in range(2):
        stopped = driver.step("reconcile")
        assert (stopped.code, stopped.action, stopped.evidence["step"], _counts(driver)) == (MISSING, "none", "operation", (1, 1, 1))
    driver.publisher.unreadable = False
    decisions = [driver.step("reconcile"), driver.step("reconcile")]
    assert [decision.code for decision in decisions] == ["await_page_results", "verified"]
    proof, result = decisions[-1].proof, driver.publisher.operations[OPERATION]["result"]
    assert (proof["operation"], proof["deployment"], proof["build"], proof["served"]) == (OPERATION, result["deployment"], result["build"], MERGE)
    assert (driver.log.entries[0]["proof"], driver.replies, _counts(driver)) == (proof, [None], (1, 1, 1))
    for overrides in ({}, {}, {"approval": None, "review": None, "merge": None, "main": None, "audit": None}):
        again = driver.step("repeat", **overrides)
        assert (again.allowed, again.code, again.action, again.proof) == (True, "already_verified", "none", proof)
    for request in ("reconcile", "new"):
        refused = driver.step(request)
        assert (refused.code, refused.evidence["step"]) == ("refused_ordering", "log")
    assert (driver.log.entries[0]["proof"], _counts(driver)) == (proof, (1, 1, 1))


def test_repeat_returns_a_copy_of_the_stored_proof_and_changes_nothing():
    receipt = _verified().receipt("repeat")
    before = copy.deepcopy(receipt)
    decision = _decide(receipt)
    assert decision.proof == receipt["log"][0]["proof"] and decision.proof is not receipt["log"][0]["proof"]
    assert receipt == before


REPEAT_STOPS = [
    ("live_moved", lambda d: d.git.refs.update(live=NEWER), STALE_HEAD, "live"),
    ("other_head_served", _newer_deploy, STALE_HEAD, "served"),
    ("mixed_heads_served", lambda d: d.site.serve_mixed([MERGE, NEWER]), STALE_HEAD, "served"),
    ("other_deployment_served", lambda d: d.site.deploy(MERGE, "dep-9", "build-9"), STALE_HEAD, "served"),
    ("served_unreadable", lambda d: d.site.serve_nothing(), MISSING, "served"),
    ("publisher_unreadable", lambda d: setattr(d.publisher, "unreadable", True), MISSING, "operation"),
    ("operation_failed", lambda d: _answer(d, "failed"), HELD, "publication"),
    ("operation_absent", lambda d: _answer(d, "absent"), HELD, "publication"),
    ("operation_running", lambda d: _answer(d, "running"), HELD, "publication"),
    ("operation_of_another_deployment", lambda d: _answer(d, "succeeded", {**_result(d), "deployment": "dep-9"}), HELD, "result"),
    ("operation_of_another_head", lambda d: _answer(d, "succeeded", {**_result(d), "source_head": STALE}), HELD, "result"),
    ("proof_of_another_attempt", lambda d: d.log.entries[0]["proof"].update(attempt=OTHER_KEY), "refused_unbound_input", "target"),
    ("proof_of_another_merge", lambda d: d.log.entries[0]["proof"].update(merge=STALE), "refused_unbound_input", "target"),
    ("proof_of_another_operation", lambda d: d.log.entries[0]["proof"].update(operation="op-other"), "refused_unbound_input", "target"),
]


@pytest.mark.parametrize("mutate,code,step", [row[1:] for row in REPEAT_STOPS], ids=[row[0] for row in REPEAT_STOPS])
def test_repeat_stops_when_production_or_the_stored_proof_no_longer_agree(mutate, code, step):
    driver = _verified()
    mutate(driver)
    before = (_counts(driver), copy.deepcopy(driver.log.entries))
    decision = driver.step("repeat")
    assert (decision.allowed, decision.code, decision.action, decision.proof, decision.evidence["step"]) == (False, code, "none", None, step)
    assert (_counts(driver), driver.log.entries) == before


def _duplicate_for_mobile(audit):
    audit["pages"][1] = copy.deepcopy(audit["pages"][0])


PAGE_LOADS = [("404", {"status": 404}), ("500", {"status": 500}), ("redirect_off_site", {"final_url": "https://elsewhere.example/"}),
              ("redirect_on_site", {"final_url": ORIGIN + "/other/"})]
LIGHTHOUSE_CASES = (
    [(f"{page}_{form}_seo_99", {(page, form): {"scores": _scores("seo", 0.99)}}, None, "pages", {f"{page} {form}": "seo"}, {})
     for page in PAGES for form in FORMS]
    + [(f"{name}_{'absent' if bad is ABSENT else bad}", {("/", "desktop"): {"scores": _scores(name, bad)}}, None, "pages", {"/ desktop": name}, {})
       for name in CATEGORIES for bad in (0.99, 0, None, float("nan"), ABSENT)]
    + [(f"page_{label}", {("/contact/", "mobile"): override}, None, "pages", {"/contact/ mobile": "status 200"}, {}) for label, override in PAGE_LOADS]
    + [
        ("empty_scores", {("/", "desktop"): {"scores": {}}}, None, "pages", {"/ desktop": "performance"}, {}),
        ("row_missing", {}, lambda a: a["pages"].pop(3), "pages", {}, {"/how-it-works/ mobile": 0}),
        ("last_row_missing", {}, lambda a: a["pages"].pop(), "pages", {}, {"/privacy/ mobile": 0}),
        ("no_rows", {}, lambda a: a["pages"].clear(), "pages", {}, {f"{page} {form}": 0 for page in PAGES for form in FORMS}),
        ("extra_row", {}, lambda a: a["pages"].append(copy.deepcopy(a["pages"][0])), "pages", {}, {"/ desktop": 2}),
        ("duplicate_for_the_mobile_run", {}, _duplicate_for_mobile, "pages", {}, {"/ desktop": 2, "/ mobile": 0}),
        ("requested_another_page", {}, lambda a: a["pages"][2].update(requested_url=ORIGIN + "/contact/"), "pages", {"/how-it-works/ desktop": "status 200"}, {}),
        ("result_of_old_head", {}, lambda a: a["pages"][4].update(head=S0), "pages", {"/what-you-decide/ desktop": "published head"}, {}),
        ("result_of_other_deployment", {}, lambda a: a["pages"][5].update(deployment="dep-9"), "pages", {"/what-you-decide/ mobile": "published head"}, {}),
        ("result_of_other_build", {}, lambda a: a["pages"][6].update(build="build-9"), "pages", {"/contact/ desktop": "published head"}, {}),
        ("readback_before_not_the_published_head", {}, lambda a: a["before"].update(heads=[S0]), "audit", {}, {}),
        ("readback_after_mixed_heads", {}, lambda a: a["after"].update(heads=[MERGE, S0]), "audit", {}, {}),
        ("readback_after_other_deployment", {}, lambda a: a["after"].update(deployment="dep-9"), "audit", {}, {}),
    ]
)


@pytest.mark.parametrize("overrides,edit,step,failed,gaps", [row[1:] for row in LIGHTHOUSE_CASES], ids=[row[0] for row in LIGHTHOUSE_CASES])
def test_lighthouse_failure_or_missing_evidence(overrides, edit, step, failed, gaps):
    driver = make_driver()
    driver.report_overrides.update(overrides)
    driver.run_to_end(limit=4)
    if edit:
        edit(driver.audit_data)
    before = _world(driver)
    decision = driver.step("reconcile")
    assert (decision.allowed, decision.code, decision.action, decision.evidence["step"], decision.proof) == (False, "stopped_page_check", "none", step, None)
    assert (list(decision.evidence.get("failed", {})), decision.evidence.get("gaps", {})) == (list(failed), gaps)
    assert all(token in decision.evidence["failed"][label] for label, token in failed.items())
    assert (driver.log.entries[0]["state"], _world(driver)) == ("recorded", before)


def test_a_newer_deployment_during_the_audit_invalidates_the_batch_even_if_the_head_returns():
    driver = make_driver()
    driver.run_to_end(limit=3)
    driver.mid_batch = lambda: driver.site.deploy(NEWER, "dep-x", "build-x")
    driver.step("reconcile")
    decision = driver.step("reconcile")
    assert (decision.code, decision.evidence["step"]) == (HELD, "readback")
    published = driver.publisher.operations[OPERATION]["result"]
    driver.site.deploy(MERGE, published["deployment"], published["build"])
    decision = driver.step("reconcile")
    assert (decision.code, decision.evidence["step"], driver.log.entries[0]["state"], _counts(driver)) == ("stopped_page_check", "audit", "recorded", (1, 1, 1))
