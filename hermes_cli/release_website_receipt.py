"""Website delivery receipt checks: pure decisions, no publication authority.

decide(receipt, approved_target) judges one structured receipt for one website and returns a
Decision. It reads and writes nothing: no file, network, process, environment, clock, Git ref,
publisher or deployment. It never raises for bad caller data and never mutates its arguments. The
caller supplies evidence it has already verified; this module only checks that the evidence is
well formed, bound to one attempt, in order and sufficient for the requested state. Eligibility is
not proof of publication, and no decision here is a production permission.

Approved target: {"repository": "owner/name", "origin": ORIGIN}. The caller names the website
repository (the plan does not); the module pins only the production origin. The platform and the
owner app are refused as the website. Heads are full lowercase 40-hex ids (not all zero); tokens
are printable ASCII without spaces; times are UTC "YYYY-MM-DDTHH:MM:SSZ"; scores are Lighthouse
JSON category scores, where exactly 1 is 100.

Requests: "new" (a new eligible attempt), "reconcile" (one recorded attempt, including after a
lost response) and "repeat" (a verified attempt). Anything else is refused.

Receipt, with exact keys (an unknown or missing key is refused); None marks evidence the caller
does not have, which is reported as missing and never invented:
  version 1, request, target, attempt {key, merge}, log [entry], and the evidence records
  approval, review, merge, main, live, served, operation, audit.
  Every record names its own source and time (source, at) and carries attempt, the key
  "repository|origin|M", so each record is bound to one attempt.
  approval: decision, actor, authenticated, merge M, expected_live L0, expected_served S0, origin,
    publication (branch: moving live publishes, or publisher: a separate call), actions.
  review: pull_request, base_branch, reviewed_base, reviewed_tree, head H, implementer, checks
    [name, head, conclusion], reviews [lens, reviewer, head, verdict].
  merge: pull_request, base_branch, head, merge M, parents, tree, actor.
  main / live: head, and for main the quality run on that head.
  served: heads (all heads the public address answered with), deployment, build.
  operation: the publisher's answer for the attempt's operation: state (absent, queued, running,
    succeeded, failed, unknown) and result (deployment, build, source_head, target, actor, started,
    finished), or None when the lookup was unreadable.
  audit: before and after (the served readbacks around the batch) and pages (one row per page and
    form factor: urls, status, head, deployment, build, versions, report reference or reason, scores).
  log entry: version, key, state (recorded or verified), operation, issued (external writes already
    started), proof (the stored original proof once verified).

Decision codes: allowed are eligible_new_attempt, move_live_eligible, publish_eligible,
await_publication, await_page_results, verified and already_verified; the action names the one
step the caller may take. The refusals are refused_invalid_input, refused_unbound_input and
refused_ordering; the plan's stopped results are stopped_stale_head, stopped_publication,
stopped_page_check and stopped_missing_authority_or_proof. A stop is never a licence to retry.
"""
from __future__ import annotations

import calendar
import re
from collections import Counter
from dataclasses import dataclass, field, replace

PRODUCTION_ORIGIN = "https://raphael.agentsbridge.net"
VERSION = 1
# The platform and the owner app have their own release paths; neither may be treated as the website.
_NOT_THE_WEBSITE = frozenset({"mtbitcr/hermes-agent", "mtbitcr/raphael-workspace"})
PAGES = ("/", "/how-it-works/", "/what-you-decide/", "/contact/", "/privacy/")
FORM_FACTORS = ("desktop", "mobile")
CATEGORIES = ("performance", "accessibility", "best-practices", "seo")

_SHA = re.compile(r"[0-9a-f]{40}")
_TOKEN = re.compile(r"[\x21-\x7e]{1,200}")
_TIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z")
_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class Decision:
    """allowed is False for every refusal and every stop. action names the one step the caller may
    take next ("none" when there is none); proof is set only for verified and already_verified;
    evidence carries a stop's failed step with the expected and observed heads, and for page checks
    the failed results ("page form": problem) or the missing and duplicated ones ("page form": count)."""

    allowed: bool
    code: str
    detail: str
    action: str = "none"
    proof: dict | None = None
    evidence: dict = field(default_factory=dict)


def _refuse(code: str, step: str, detail: str) -> Decision:
    return Decision(False, code, detail, evidence={"step": step})


def _stop(code: str, step: str, detail: str, expected: dict, observed: dict, **more: object) -> Decision:
    """A stop receipt: the failed step with the expected and observed heads ("unknown" when unread)."""
    return Decision(False, code, detail, evidence={"step": step, "expected": expected, "observed": observed, **more})


# One small check per fact type; a fact of the wrong type is invalid input, never truthy or equal.
def _is_sha(value: object) -> bool:
    return type(value) is str and _SHA.fullmatch(value) is not None and value != "0" * 40


def _is_token(value: object) -> bool:
    return type(value) is str and _TOKEN.fullmatch(value) is not None


def _is_repo(value: object) -> bool:
    return type(value) is str and _REPO.fullmatch(value) is not None


def _is_pos_int(value: object) -> bool:
    return type(value) is int and value >= 1


def _is_version(value: object) -> bool:
    # A record stored by another version is refused, not read as this one.
    return type(value) is int and value == VERSION


def _is_time(value: object) -> bool:
    match = _TIME.fullmatch(value) if type(value) is str else None
    if match is None:
        return False
    year, month, day, hour, minute, second = (int(part) for part in match.groups())
    return 1 <= month <= 12 and 1 <= day <= calendar.monthrange(year, month)[1] and hour < 24 and minute < 60 and second < 60


def _is_score(value: object) -> bool:
    # null is what Lighthouse reports for a category it could not score; bool and text are not scores.
    return value is None or type(value) in (int, float)


def _is_scores(value: object) -> bool:
    # A category that is absent is a page failure the page gate reports, not malformed input.
    return type(value) is dict and set(value) <= set(CATEGORIES) and all(_is_score(score) for score in value.values())


def _is_heads(value: object) -> bool:
    # A readback names every head it saw; no head at all is no readback, which the caller reports as None.
    return type(value) is list and len(value) > 0 and all(_is_sha(head) for head in value)


def _one_of(*allowed: str):
    return lambda value: type(value) is str and value in allowed


_OBSERVED = {"attempt": _is_token, "source": _is_token, "at": _is_time}
_APPROVAL = {
    **_OBSERVED, "decision": _is_token, "actor": _is_token, "authenticated": lambda value: value is True, "merge": _is_sha,
    "expected_live": _is_sha, "expected_served": _is_sha, "origin": _is_token,
    "publication": _one_of("branch", "publisher"), "actions": [_one_of("move_live", "publish")],
}
_REVIEW = {
    **_OBSERVED, "pull_request": _is_pos_int, "base_branch": _is_token, "reviewed_base": _is_sha,
    "reviewed_tree": _is_sha, "head": _is_sha, "implementer": _is_token,
    "checks": [{"name": _is_token, "head": _is_sha, "conclusion": _is_token}],
    "reviews": [{"lens": _is_token, "reviewer": _is_token, "head": _is_sha, "verdict": _is_token}],
}
_MERGE = {
    **_OBSERVED, "pull_request": _is_pos_int, "base_branch": _is_token, "head": _is_sha, "merge": _is_sha,
    "parents": [_is_sha], "tree": _is_sha, "actor": _is_token,
}
_MAIN = {**_OBSERVED, "head": _is_sha, "quality": ("opt", {"name": _is_token, "head": _is_sha, "conclusion": _is_token})}
_LIVE = {**_OBSERVED, "head": _is_sha}
_SERVED = {**_OBSERVED, "heads": _is_heads, "deployment": _is_token, "build": _is_token}
_RESULT = {
    "deployment": _is_token, "build": _is_token, "source_head": _is_sha, "target": _is_token,
    "actor": _is_token, "started": _is_time, "finished": _is_time,
}
_OPERATION = {**_OBSERVED, "operation": _is_token, "state": _one_of("absent", "queued", "running", "succeeded", "failed", "unknown"), "result": ("opt", _RESULT)}
_ROW = {
    **_OBSERVED, "page": _one_of(*PAGES), "form_factor": _one_of(*FORM_FACTORS), "requested_url": _is_token,
    "final_url": _is_token, "status": _is_pos_int, "head": _is_sha, "deployment": _is_token, "build": _is_token,
    "lighthouse": _is_token, "browser": _is_token, "report": _is_token, "scores": _is_scores,
}
_PROOF = {
    "attempt": _is_token, "head": _is_sha, "merge": _is_sha, "live": _is_sha, "served": _is_sha,
    "deployment": _is_token, "build": _is_token, "operation": _is_token, "pages": _is_pos_int, "verified_at": _is_time,
}
_LOG_ENTRY = {
    "version": _is_version, "key": _is_token, "state": _one_of("recorded", "verified"), "operation": _is_token,
    "issued": [_one_of("move_live", "publish")], "proof": ("opt", _PROOF),
}
_RECEIPT = {
    "version": _is_version, "request": _is_token, "target": {"repository": _is_repo, "origin": _is_token},
    "attempt": {"key": _is_token, "merge": _is_sha}, "log": [_LOG_ENTRY],
    "approval": ("opt", _APPROVAL), "review": ("opt", _REVIEW), "merge": ("opt", _MERGE), "main": ("opt", _MAIN),
    "live": ("opt", _LIVE), "served": ("opt", _SERVED), "operation": ("opt", _OPERATION),
    "audit": ("opt", {"before": _SERVED, "pages": [_ROW], "after": _SERVED}),
}
_TARGET = {"repository": _is_repo, "origin": lambda value: type(value) is str}


def _problem(path: str, value: object, spec: object) -> str | None:
    """The first way value departs from spec, or None. A record is exactly a dict with exactly the
    spec's keys, so a subclass, an unknown key or a missing key is refused before any value is read."""
    if isinstance(spec, tuple):
        return None if value is None else _problem(path, value, spec[1])
    if isinstance(spec, list):
        if type(value) is not list:
            return f"{path} is not a list"
        return next((p for i, item in enumerate(value) if (p := _problem(f"{path}[{i}]", item, spec[0]))), None)
    if isinstance(spec, dict):
        if type(value) is not dict:
            return f"{path} is not a record"
        if set(value) != set(spec):
            return f"{path} has the wrong keys: {sorted(key[:40] for key in set(value) ^ set(spec) if type(key) is str)}"
        return next((p for key, inner in spec.items() if (p := _problem(f"{path}.{key}", value[key], inner))), None)
    return None if spec(value) else f"{path} is invalid"


def _approved_target(value: object) -> dict | Decision:
    problem = _problem("approved target", value, _TARGET)
    if problem:
        return _refuse("refused_invalid_input", "shape", problem)
    if value["repository"].lower() in _NOT_THE_WEBSITE:
        return _refuse("refused_unbound_input", "target", "the platform and the owner app are never the website")
    if value["origin"] != PRODUCTION_ORIGIN:
        return _refuse("refused_unbound_input", "target", f"the production target is {PRODUCTION_ORIGIN}")
    return {"repository": value["repository"], "origin": value["origin"]}


def _log_problem(receipt: dict) -> str | None:
    # A verified entry carries the stored original proof and a recorded one carries none.
    bad = next((i for i, entry in enumerate(receipt["log"]) if (entry["state"] == "verified") != (entry["proof"] is not None)), None)
    return None if bad is None else f"log[{bad}] is {receipt['log'][bad]['state']} but its proof disagrees"


def decide(receipt: object, approved_target: object) -> Decision:
    """The next eligible step, already_verified, or the explicit refusal or stop; no side effects."""
    target = _approved_target(approved_target)
    if isinstance(target, Decision):
        return target
    problem = _problem("receipt", receipt, _RECEIPT) or _log_problem(receipt)
    if problem:
        return _refuse("refused_invalid_input", "shape", problem)
    pipeline = _PIPELINES.get(receipt["request"])
    if pipeline is None:
        return _refuse("refused_ordering", "request", "only new, reconcile and repeat are supported")
    for gate in pipeline:
        decision = gate(receipt, target)
        if decision is not None:
            return _with_stop_receipt(decision, receipt)
    return _refuse("refused_ordering", "undecided", "no supported step follows from this receipt")


# --- what every request passes first: binding, log state, presence, time order ---

_EVIDENCE = ("approval", "review", "merge", "main", "live", "served", "operation")
# The log state each request needs for its own attempt: no entry yet, recorded, or verified.
_LOG_NEEDS = {"new": None, "reconcile": "recorded", "repeat": "verified"}
# Evidence a request cannot be judged without; what is absent is reported, never assumed.
_NEEDS = {
    "new": ("approval", "review", "merge", "main", "live", "served"),
    "reconcile": ("approval", "review", "merge", "live", "served", "operation"),
    "repeat": ("live", "served", "operation"),
}
# (earlier, later): the merge and its review come first, then the approval; every fresh read follows the
# approval; the publisher's run follows it and precedes each read that proves the result; the page batch
# sits between the two served readbacks.
_ORDER = (
    ("review", "merge"), ("merge", "approval"), ("approval", "main"), ("approval", "live"), ("approval", "served"),
    ("approval", "started"), ("started", "finished"), ("finished", "operation"), ("finished", "served"),
    ("finished", "before"), ("before", "row"), ("row", "after"),
)


def _bound(receipt: dict) -> list[tuple[str, dict]]:
    """Every record that is present, named for refusals; the audit readbacks and page rows included."""
    found = [(name, receipt[name]) for name in _EVIDENCE if receipt[name] is not None]
    audit = receipt["audit"]
    if audit is not None:
        found += [("audit.before", audit["before"]), ("audit.after", audit["after"])]
        found += [(f"audit.pages[{index}]", row) for index, row in enumerate(audit["pages"])]
    return found


def _unbound(detail: str) -> Decision:
    return _refuse("refused_unbound_input", "target", detail)


def _g_target(receipt: dict, target: dict) -> Decision | None:
    attempt, approval, merge, operation = receipt["attempt"], receipt["approval"], receipt["merge"], receipt["operation"]
    if receipt["target"] != target:
        return _unbound("the receipt names a different website target than the approved one")
    if attempt["key"] != f"{target['repository']}|{target['origin']}|{attempt['merge']}":
        return _unbound("the attempt key is not repository|origin|merge for the approved target")
    if approval is not None and (approval["merge"], approval["origin"]) != (attempt["merge"], target["origin"]):
        return _unbound("the approval is for another merge or origin")
    if merge is not None and merge["merge"] != attempt["merge"]:
        return _unbound("the merge record is for another merge")
    stray = next((name for name, record in _bound(receipt) if record["attempt"] != attempt["key"]), None)
    if stray:
        return _unbound(f"{stray} is bound to another attempt")
    recorded = [entry["operation"] for entry in receipt["log"] if entry["key"] == attempt["key"]]
    if operation is not None and recorded and operation["operation"] not in recorded:
        return _unbound("the publisher answered for another operation than the one recorded")
    return None


# The external writes of one attempt, in the only order they can be issued, each at most once.
_ISSUED_ORDER = ([], ["move_live"], ["move_live", "publish"])


def _issued(receipt: dict) -> list:
    key = receipt["attempt"]["key"]
    return next((entry["issued"] for entry in receipt["log"] if entry["key"] == key), [])


def _g_log(receipt: dict, target: dict) -> Decision | None:
    """Attempts never overlap, and each request needs its own attempt in the log state it supports."""
    key, request = receipt["attempt"]["key"], receipt["request"]
    if any(entry["state"] == "recorded" for entry in receipt["log"] if entry["key"] != key):
        return _refuse("refused_ordering", "log", "another attempt is recorded and not yet verified")
    wanted = _LOG_NEEDS[request]
    states = [entry["state"] for entry in receipt["log"] if entry["key"] == key]
    if states != ([wanted] if wanted else []):
        return _refuse("refused_ordering", "log", f"{request} needs {wanted or 'no entry'} for this attempt, found {states}")
    if _issued(receipt) not in _ISSUED_ORDER:
        return _refuse("refused_ordering", "log", "the issued steps are not move_live and then publish, once each")
    if request == "new" and (receipt["operation"] is not None or receipt["audit"] is not None):
        return _refuse("refused_ordering", "evidence_set", "a new attempt carries no operation or audit evidence")
    return None


def _g_presence(receipt: dict, target: dict) -> Decision | None:
    missing = [name for name in _NEEDS[receipt["request"]] if receipt[name] is None]
    return _stop(
        "stopped_missing_authority_or_proof", missing[0], f"missing evidence: {', '.join(missing)}",
        {name: "present" for name in missing}, {name: "unknown" for name in missing}, missing=missing,
    ) if missing else None


def _moments(receipt: dict) -> dict[str, list[str]]:
    """The time of each step in the sequence; the page rows share one entry."""
    when = {name: [receipt[name]["at"]] for name in _EVIDENCE if receipt[name] is not None}
    result = (receipt["operation"] or {}).get("result")
    if result is not None:
        when.update(started=[result["started"]], finished=[result["finished"]])
    audit = receipt["audit"]
    if audit is not None:
        when.update(before=[audit["before"]["at"]], after=[audit["after"]["at"]], row=[row["at"] for row in audit["pages"]])
    return when


def _g_times(receipt: dict, target: dict) -> Decision | None:
    when = _moments(receipt)
    for earlier, later in _ORDER:
        if when.get(earlier) and when.get(later) and max(when[earlier]) > min(when[later]):
            return _refuse("refused_ordering", "timestamps", f"{earlier} is recorded after {later}")
    return None


def _latest(receipt: dict) -> str:
    return max((stamp for group in _moments(receipt).values() for stamp in group), default="unknown")


# What a stop tells the caller to do next: only reads, never a write.
_NEXT = {
    "stopped_stale_head": "read main, live and the served head again; write nothing and approve any other candidate separately",
    "stopped_publication": "read the publisher operation and the public address; never publish again to fix this",
    "stopped_page_check": "keep every page result and read the served head again; never publish to fix a check",
    "stopped_missing_authority_or_proof": "obtain the missing evidence by reading; do not carry on to the affected step",
}


def _with_stop_receipt(decision: Decision, receipt: dict) -> Decision:
    """A stop carries the key, the approval reference, the latest evidence time, the sources and the next safe step."""
    if decision.code not in _NEXT:
        return decision
    approval = receipt["approval"]
    more = {
        "key": receipt["attempt"]["key"], "approval": approval["decision"] if approval else "unknown", "at": _latest(receipt),
        "next": _NEXT[decision.code], "sources": {name: receipt[name]["source"] for name in _EVIDENCE if receipt[name] is not None},
    }
    return replace(decision, evidence={**decision.evidence, **more})


# --- the approved change: review, merge and approval, then the heads a new attempt starts from ---


def _go(code: str, action: str, detail: str) -> Decision:
    return Decision(True, code, detail, action=action)


def _seen(receipt: dict) -> dict:
    """The heads this receipt observed, by name; "unknown" for what was not read."""
    main, live, served = receipt["main"], receipt["live"], receipt["served"]
    return {
        "main": main["head"] if main else "unknown", "live": live["head"] if live else "unknown",
        "served": served["heads"] if served else "unknown",
    }


def _expected(receipt: dict, live: str, served: list) -> dict:
    review, merge = receipt["review"], receipt["attempt"]["merge"]
    return {"head": review["head"] if review else "unknown", "merge": merge, "main": merge, "live": live, "served": served}


def _before(receipt: dict, *, moved: bool = False) -> dict:
    """The heads expected before the publication: the approval's baseline, with live at the merge once this attempt moved it."""
    approval = receipt["approval"]
    return _expected(receipt, receipt["attempt"]["merge"] if moved else approval["expected_live"], [approval["expected_served"]])


def _after(receipt: dict) -> dict:
    merge = receipt["attempt"]["merge"]
    return _expected(receipt, merge, [merge])


def _stale(receipt: dict, step: str, detail: str, expected: dict) -> Decision:
    return _stop("stopped_stale_head", step, detail, expected, _seen(receipt))


def _unproven(receipt: dict, step: str, detail: str) -> Decision:
    return _stop("stopped_missing_authority_or_proof", step, detail, _before(receipt), _seen(receipt))


def _g_review(receipt: dict, target: dict) -> Decision | None:
    """The independent review: a successful quality check and two distinct approving lenses, none by the implementer."""
    review = receipt["review"]
    head, reviews = review["head"], review["reviews"]
    quality = [check for check in review["checks"] if check["name"] == "quality" and check["head"] == head]
    checks = (
        (not quality or any(check["conclusion"] != "success" for check in quality), "the reviewed head has no successful quality check"),
        (not reviews or any(each["head"] != head or each["verdict"] != "approved" for each in reviews),
         "a review is missing, is not an approval or is not of the reviewed head"),
        (any(each["reviewer"] == review["implementer"] for each in reviews), "the implementer may not review their own change"),
        (len({each["lens"] for each in reviews}) < 2, "two distinct review lenses must both approve"),
    )
    problem = next((text for failed, text in checks if failed), None)
    return _unproven(receipt, "review", problem) if problem else None


def _g_merge(receipt: dict, target: dict) -> Decision | None:
    """The merge must be the reviewed change: same head, pull request, branch, base and tree."""
    review, merge = receipt["review"], receipt["merge"]
    if merge["head"] != review["head"]:
        return _stale(receipt, "merge", "the merge is of another head than the reviewed one", _before(receipt))
    checks = (
        (merge["pull_request"] != review["pull_request"], "the merge is of another pull request"),
        ({merge["base_branch"], review["base_branch"]} != {"main"}, "the change was not reviewed and merged on main"),
        (review["reviewed_base"] not in merge["parents"], "the merge does not sit on the reviewed base"),
        (merge["tree"] != review["reviewed_tree"], "the merged tree is not the reviewed tree"),
    )
    problem = next((text for failed, text in checks if failed), None)
    return _unproven(receipt, "merge", problem) if problem else None


def _g_approval(receipt: dict, target: dict) -> Decision | None:
    approval, merge = receipt["approval"], receipt["attempt"]["merge"]
    if merge in (approval["expected_live"], approval["expected_served"]):
        return _stale(receipt, "approval", "the approval expects the merge to be live or served already", _before(receipt))
    wanted = {"move_live", "publish"} if approval["publication"] == "publisher" else {"move_live"}
    if set(approval["actions"]) != wanted:
        return _unproven(receipt, "approval", f"the approval authorizes {sorted(set(approval['actions']))}, not {sorted(wanted)}")
    return None


def _g_main(receipt: dict, target: dict) -> Decision | None:
    main, merge = receipt["main"], receipt["attempt"]["merge"]
    if main["head"] != merge:
        return _stale(receipt, "main", "main is not the approved merge", _before(receipt))
    if main["quality"] != {"name": "quality", "head": merge, "conclusion": "success"}:
        return _unproven(receipt, "main", "main has no successful quality run on the merge")
    return None


def _old_heads(receipt: dict, *, live: bool) -> Decision | None:
    """Live (until this attempt moves it) and the public address still show the approved old heads."""
    approval = receipt["approval"]
    if live and receipt["live"]["head"] != approval["expected_live"]:
        return _stale(receipt, "live", "live is not the approved old head", _before(receipt))
    if receipt["served"]["heads"] != [approval["expected_served"]]:
        return _stale(receipt, "served", "the public address does not serve exactly the approved baseline", _before(receipt))
    return None


def _g_new(receipt: dict, target: dict) -> Decision | None:
    return _old_heads(receipt, live=True) or _go("eligible_new_attempt", "record_intent", "the approved merge may be recorded as one attempt")


# --- one recorded attempt: the live move, the publication and its public readback ---


def _held(receipt: dict, step: str, detail: str, outcome: str) -> Decision:
    """A publication that is not proven and must not be retried; the operation's state stays as evidence."""
    return _stop("stopped_publication", step, detail, _after(receipt), _seen(receipt), outcome=outcome)


def _g_live(receipt: dict, target: dict) -> Decision | None:
    """Live is at the merge by this attempt's own move, or still at the approved old head where the one move is next."""
    live, merge, state = receipt["live"]["head"], receipt["attempt"]["merge"], receipt["operation"]["state"]
    moved = "move_live" in _issued(receipt)
    expected = _before(receipt, moved=moved)
    if live == merge:
        return None if moved else _stale(receipt, "live", "live is at the merge but this attempt never moved it", expected)
    if live != receipt["approval"]["expected_live"]:
        return _stale(receipt, "live", "live is neither the approved old head nor the merge", expected)
    if moved:
        return _stale(receipt, "live", "the live move was issued but live still shows the old head; it is not repeated", expected)
    if state != "absent":
        return _held(receipt, "publication", "an operation exists before this attempt moved live", state)
    if receipt["main"] is None:
        return _unproven(receipt, "main", "the live move needs a fresh read of main")
    return _g_main(receipt, target) or _old_heads(receipt, live=False) or _go("move_live_eligible", "move_live", "main is the merge; live may move once")


def _g_publication(receipt: dict, target: dict) -> Decision | None:
    """With live at the merge: dispatch the one publication, wait for it, or stop. Nothing is published twice."""
    operation = receipt["operation"]
    state, finished = operation["state"], operation["result"] is not None
    by_branch, dispatched = receipt["approval"]["publication"] == "branch", "publish" in _issued(receipt)
    problems = (
        (state in ("failed", "unknown"), f"the publisher reports the operation {state}"),
        (finished != (state == "succeeded"), "the operation's state and result contradict each other"),
        (by_branch and dispatched, "a publish call was issued although the branch move publishes"),
        (not by_branch and not dispatched and state != "absent", "an operation exists that this attempt never issued"),
        (dispatched and state == "absent", "the publish call was issued but no operation exists; it is not repeated"),
    )
    problem = next((text for bad, text in problems if bad), None)
    if problem:
        return _held(receipt, "publication", problem, state)
    if state == "succeeded":
        return None
    if state != "absent" or by_branch:
        return _go("await_publication", "observe_publication", "the publication has not finished; only read again")
    return _old_heads(receipt, live=False) or _go("publish_eligible", "publish", "live is at the merge; the one publication may be dispatched")


def _g_readback(receipt: dict, target: dict) -> Decision | None:
    """A successful publication is of this merge to this origin, and the public address serves exactly it."""
    result, served, merge = receipt["operation"]["result"], receipt["served"], receipt["attempt"]["merge"]
    if (result["source_head"], result["target"]) != (merge, target["origin"]):
        return _held(receipt, "result", "the publication is of another head or for another target", "succeeded")
    if (served["heads"], served["deployment"], served["build"]) != ([merge], result["deployment"], result["build"]):
        return _held(receipt, "readback", "the public address does not serve exactly the published head and deployment", "succeeded")
    return None


def _page_stop(receipt: dict, step: str, detail: str, **more: object) -> Decision:
    return _stop("stopped_page_check", step, detail, _after(receipt), _seen(receipt), **more)


def _row_problem(row: dict, origin: str, identity: tuple) -> str | None:
    """Why one page result cannot count, or None: it loaded where asked, is of the published build and scores 100."""
    url = origin + row["page"]
    if (row["requested_url"], row["final_url"], row["status"]) != (url, url, 200):
        return "did not load at the requested address with status 200"
    if ([row["head"]], row["deployment"], row["build"]) != identity:
        return "is not of the published head and deployment"
    low = [name for name in CATEGORIES if row["scores"].get(name) != 1]
    return f"is not 100 in {', '.join(low)}" if low else None


def _g_pages(receipt: dict, target: dict) -> Decision | None:
    """Ten page results, one per page and form factor, each 100 in all four categories on the published build."""
    audit, operation, merge = receipt["audit"], receipt["operation"], receipt["attempt"]["merge"]
    if audit is None:
        return _go("await_page_results", "run_page_checks", "the publication is proven; run the ten page checks")
    identity = ([merge], operation["result"]["deployment"], operation["result"]["build"])
    for name in ("before", "after"):
        if (audit[name]["heads"], audit[name]["deployment"], audit[name]["build"]) != identity:
            return _page_stop(receipt, "audit", f"the {name} readback is not the published head and deployment")
    rows = audit["pages"]
    counts = Counter((row["page"], row["form_factor"]) for row in rows)
    gaps = {f"{page} {form}": counts[page, form] for page in PAGES for form in FORM_FACTORS if counts[page, form] != 1}
    if gaps:
        return _page_stop(receipt, "pages", "exactly one desktop and one mobile result for each of the five pages are required", gaps=gaps)
    failed = {f"{row['page']} {row['form_factor']}": why for row in rows if (why := _row_problem(row, target["origin"], identity))}
    if failed:
        return _page_stop(receipt, "pages", f"{len(failed)} of {len(rows)} page results fail", failed=failed)
    proof = {
        "attempt": receipt["attempt"]["key"], "head": receipt["review"]["head"], "merge": merge,
        "live": receipt["live"]["head"], "served": receipt["served"]["heads"][0], "deployment": identity[1],
        "build": identity[2], "operation": operation["operation"], "pages": len(rows), "verified_at": _latest(receipt),
    }
    return Decision(True, "verified", "the published head passed all ten page checks", action="store_proof", proof=proof)


def _g_repeat(receipt: dict, target: dict) -> Decision | None:
    """A verified attempt is repeated only against its stored proof: production must still show exactly what was proven."""
    key, merge = receipt["attempt"]["key"], receipt["attempt"]["merge"]
    entry = next(entry for entry in receipt["log"] if entry["key"] == key)
    proof, live, served, operation = entry["proof"], receipt["live"], receipt["served"], receipt["operation"]
    if (proof["attempt"], proof["merge"], proof["operation"]) != (key, merge, entry["operation"]):
        return _unbound("the stored proof is not this attempt's")
    expected, result = _expected(receipt, proof["live"], [proof["served"]]), operation["result"]
    if live["head"] != proof["live"]:
        return _stale(receipt, "live", "live no longer shows the verified head", expected)
    if (served["heads"], served["deployment"], served["build"]) != ([proof["served"]], proof["deployment"], proof["build"]):
        return _stale(receipt, "served", "the public address no longer serves the verified deployment", expected)
    if operation["state"] != "succeeded" or result is None:
        return _held(receipt, "publication", "the publisher no longer reports this operation as succeeded", operation["state"])
    if (result["source_head"], result["deployment"], result["build"]) != (merge, proof["deployment"], proof["build"]):
        return _held(receipt, "result", "the publisher's result is not the verified one", operation["state"])
    return Decision(True, "already_verified", "this attempt is verified and production still shows it", proof=dict(proof))


# The gates of each request, in order; the first that decides ends the check.
_COMMON = (_g_target, _g_log, _g_presence, _g_times)
_APPROVED = (_g_review, _g_merge, _g_approval)
_PIPELINES: dict[str, tuple] = {
    "new": _COMMON + _APPROVED + (_g_main, _g_new),
    "reconcile": _COMMON + _APPROVED + (_g_live, _g_publication, _g_readback, _g_pages),
    "repeat": _COMMON + (_g_repeat,),
}
