"""Website delivery receipt checks: pure decisions, no publication authority.

decide(receipt, approved_target) judges one structured receipt for one website and returns a
Decision; it never raises. Purity: it reads and writes no file, network, process, environment,
clock, Git ref, publisher or deployment and never mutates its arguments. The caller supplies every
observation (Git facts, scoped permission, public readbacks); this module checks only that the
evidence is well formed, bound to one attempt, in order and sufficient. Eligibility is not proof of
publication, and no decision here is a production permission. Input is judged by exact builtin
types, exact str keys and ASCII shapes before anything is compared or formatted; refusal texts
come from this file, never from the input.

Requests: "new" (a new eligible attempt), "reconcile" (one recorded attempt, also after a lost
response) and "repeat" (a verified attempt). Anything else is refused.
Shapes: sha = 40 lowercase hex; digest = 64 lowercase hex; token = printable ASCII; time =
YYYY-MM-DDTHH:MM:SSZ; reference = a token naming an immutable record held elsewhere; None marks
evidence the caller does not have. Scores are Lighthouse category scores: exactly 1 is 100.
Receipt keys (exact; an unknown or missing key is refused): version 6, request, target
{repository, origin}, attempt {key = "repository|origin|M", merge M}, log [entry], and the optional
evidence records below. Each record also carries attempt (the key), source and at.
  approval     decision, version, actor, authenticated, merge, expected_live (L0), expected_served
               (S0), origin, operation, trigger (branch: the live update publishes; separate: a
               publisher is dispatched after it), actions (exactly move_live and publish)
  review       delivery {reference, repository, pull_request, base_branch, reviewed_base,
               reviewed_tree, head}, implementer, check {reference, name, head, conclusion},
               verdicts [{reference, lens, reviewer, head, verdict}]
  delivery_approval  the protected delivery's own approval record: reference, repository,
               pull_request, base_branch, reviewed_base, reviewed_tree, head (each the review's
               delivery), check (the accepted check reference), verdicts (the accepted references)
  merge        kind (merge_commit | squash), merge, parents, tree, actor, readback {repository,
               pull_request, merged, head, merge_commit, base_branch}
  permission, publish_permission   the trusted effective permission fact the caller read for one
               action (move_live | publish): reference, actor (the acting identity), repository,
               ref (the live ref), revision (the approved merge), action, account, environment
               (the production publisher scope). Configuration alone never authorizes
  fast_forward old, new, ancestor (Git read by the caller: old is an ancestor of new)
  publisher    reference, merge, origin, trigger (the effective trigger the caller read; it must be
               the approval's), account, environment (the production scope the intent pins)
  move         changed_at (when the live ref changed), old, new, repository, ref, actor (who changed
               it), action and operation (the issued call it confirms), and at (when the caller
               observed the change): independent confirmation of the live update, never the issued
               call; it must be this attempt's own move_live of the live ref by the actor the
               intent pinned, whichever source it comes from. In branch mode the provider's
               observation is ordered against the job, so it may precede a confirmation recorded
               later; the main, live and public reads must follow it
  main, live   repository and ref the head was read from, head (main also quality {name, head, conclusion})
  served       origin the public readback was made at, heads (every head the public address
               answered with), deployment, build
  operation    operation, state (absent queued running succeeded failed unknown), result
               {deployment, build, source_head, target, actor, started, finished}, account and
               environment (the scope the status was read in, also when the state is absent). A
               failed state may leave any result fact None (the provider returned none of it): the
               returned facts are kept, the failure is held, never published again; every other
               state states all of them. Asked again after the audit, an answer that cannot prove
               the publication (any state, missing facts, times that do not fit) holds the attempt:
               rows unverified, the provider's facts and, on a repeat, the stored proof kept
  audit        before, after (served records; None when that public readback was not made), live (the
               live ref read when the audit closed), batch {lighthouse, browser, start, end}, pages
               [row]. A row counts only when the operation, the identity gates and all three of
               before, after and live show the one deployment and the attempt log's own entry
               already holds the move confirmation, dated no later than the audit start (equal is
               on time; one only the incoming receipt carries, or a late one, is a named failed
               prerequisite: every row is kept, unverified, none counts); any other stop keeps
               every row and report, unverified, and names the missing or conflicting observation
  row          page, form_factor, measured, outcome, requested_url, final_url, status, head,
               deployment, build, lighthouse, browser, report (digest of the raw report, or None),
               report_missing (why a failed run has no report, else None), content {identity, state
               (match | mismatch | unknown)} (what the route served, observed by the caller), scores.
               A failed run may state None for final_url, status, build, content identity and for
               the observed head, deployment and measured form factor (nothing was observed); a
               successful run states them all
  log entry    version, key, state (recorded | verified), at, operation, approval, approval_version,
               live, served, trigger, target, scope {account, environment} and authority {move,
               publish (the two permission facts), ancestor} (pinned at the intent), issued, move
               {source, at, changed_at, old, new, repository, ref, actor, action, operation}, proof
               (the closed original proof once verified: the protected review, delivery approval,
               merge and approval records it rests on, the validated audit and its ten rows, both
               closing observations, the observed
               publisher actor, and the intent time, trigger, scope, authority, move and publication
               start; verified_at is the later closing observation)
A repeat takes only the log, main, live, served and operation: any other record is refused.
Reads of permission, ancestry and the publisher configuration: a new attempt carries the copies read
before its intent; for a recorded attempt they are current reads (at or after the approval). An
external step (the live move, a separate dispatch) is eligible only with matching reads taken at
or after the intent (for a dispatch, after the move's confirmation): a copy read earlier is history
and stops the step. Read-only recovery of a completed publication needs no such read.
Outcomes: allowed are eligible_new_attempt (record_intent), move_live_eligible (move_live),
publish_eligible (publish), await_publication, await_page_results, verified (store_proof) and
already_verified. Refusals: refused_invalid_input, refused_unbound_input, refused_ordering. Stops:
stopped_stale_head, stopped_publication, stopped_page_check, stopped_missing_authority_or_proof; a
stop is never a licence to retry. Every Decision carries evidence built from validated input.
"""
from __future__ import annotations

import calendar
import copy
import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace

PRODUCTION_ORIGIN = "https://raphael.agentsbridge.net"
VERSION = 6
LIVE_REF = "refs/heads/live"
BASE_BRANCH = "main"
MAIN_REF = "refs/heads/main"
REQUIRED_CHECK = "quality"
# kanban_delivery_fences.LENS_COUNT: the exact head needs this many distinct approving lenses.
LENS_COUNT = 2
MAX_ITEMS = 200
# The platform and the owner app have their own release paths; neither may be treated as the website.
_NOT_THE_WEBSITE = frozenset({"mtbitcr/hermes-agent", "mtbitcr/raphael-workspace"})
PAGES = ("/", "/how-it-works/", "/what-you-decide/", "/contact/", "/privacy/")
FORM_FACTORS = ("desktop", "mobile")
CATEGORIES = ("performance", "accessibility", "best-practices", "seo")
_LABELS = tuple(f"{page} {form}" for page in PAGES for form in FORM_FACTORS)

_SHA = re.compile(r"[0-9a-f]{40}", re.ASCII)
_DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)
_TOKEN = re.compile(r"[\x21-\x7e]{1,200}", re.ASCII)
_TIME = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})Z", re.ASCII)
_REPO = re.compile(r"([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)/([A-Za-z0-9._-]{1,100})", re.ASCII)
_ALNUM = re.compile(r"[A-Za-z0-9]", re.ASCII)


@dataclass(frozen=True)
class Decision:
    """allowed is False for every refusal and every stop. action names the one step the caller may
    take next ("none" when there is none); proof is set only for verified and already_verified;
    evidence holds vetted references: the failed step, expected and observed heads, the operation and
    deployment identity, every page row (passing only against an identity the earlier gates established),
    and for a stop the key, approval, time and next safe read."""

    allowed: bool
    code: str
    detail: str
    action: str = "none"
    proof: dict | None = None
    evidence: dict = field(default_factory=dict)


def _refuse(code: str, step: str, detail: str, **more: object) -> Decision:
    return Decision(False, code, detail, evidence={"step": step, **more})


def _stop(code: str, step: str, detail: str, expected: dict, observed: dict, **more: object) -> Decision:
    """A stop receipt: the failed step with the expected and observed heads ("unknown" when unread)."""
    return Decision(False, code, detail, evidence={"step": step, "expected": expected, "observed": observed, **more})


# One small check per fact type; type() never calls a method of the value, so a hostile object only fails.
def _is_text(value: object) -> bool:
    return type(value) is str


def _is_sha(value: object) -> bool:
    return type(value) is str and _SHA.fullmatch(value) is not None and value != "0" * 40


def _is_digest(value: object) -> bool:
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def _is_token(value: object) -> bool:
    return type(value) is str and _TOKEN.fullmatch(value) is not None


def _is_repo(value: object) -> bool:
    match = _REPO.fullmatch(value) if type(value) is str else None
    return match is not None and _ALNUM.search(match.group(2)) is not None and match.group(2) not in (".", "..")


def _is_pos_int(value: object) -> bool:
    return type(value) is int and 1 <= value <= 10**9


def _is_bool(value: object) -> bool:
    return type(value) is bool


def _is_true(value: object) -> bool:
    return value is True


def _is_version(value: object) -> bool:
    # A record stored by another version is refused, not read as this one.
    return type(value) is int and value == VERSION


def _epoch(value: object) -> int | None:
    """Seconds since 1970 for exactly YYYY-MM-DDTHH:MM:SSZ in ASCII digits and a real date, else None."""
    match = _TIME.fullmatch(value) if type(value) is str else None
    if match is None:
        return None
    year, month, day, hour, minute, second = (int(part) for part in match.groups())
    if not (1970 <= year <= 9999 and 1 <= month <= 12 and 1 <= day <= calendar.monthrange(year, month)[1]
            and hour < 24 and minute < 60 and second < 60):
        return None
    return calendar.timegm((year, month, day, hour, minute, second, 0, 0, 0))


def _is_time(value: object) -> bool:
    return _epoch(value) is not None


def _is_score(value: object) -> bool:
    # null is what Lighthouse reports for a category it could not score; the scale is 0..1 and never NaN or infinite.
    if value is None:
        return True
    if type(value) is int:
        return 0 <= value <= 1
    return type(value) is float and math.isfinite(value) and 0.0 <= value <= 1.0


def _is_scores(value: object) -> bool:
    # A category that is absent is a page failure the page gate reports, not malformed input.
    if type(value) is not dict or any(type(key) is not str for key in value):
        return False
    return set(value) <= set(CATEGORIES) and all(_is_score(score) for score in value.values())


def _is_heads(value: object) -> bool:
    # A readback names every head it saw; no head at all is no readback, which the caller reports as None.
    return type(value) is list and 0 < len(value) <= MAX_ITEMS and all(_is_sha(head) for head in value)


def _one_of(*allowed: str):
    return lambda value: type(value) is str and value in allowed


_OBSERVED = {"attempt": _is_token, "source": _is_token, "at": _is_time}
_ACTION = _one_of("move_live", "publish")
_TRIGGER = _one_of("branch", "separate")
_APPROVAL = {
    **_OBSERVED, "decision": _is_token, "version": _is_token, "actor": _is_token, "authenticated": _is_true,
    "merge": _is_sha, "expected_live": _is_sha, "expected_served": _is_sha, "origin": _is_token,
    "operation": _is_token, "trigger": _TRIGGER, "actions": [_ACTION],
}
_DELIVERY = {
    "reference": _is_token, "repository": _is_repo, "pull_request": _is_pos_int, "base_branch": _is_token,
    "reviewed_base": _is_sha, "reviewed_tree": _is_sha, "head": _is_sha,
}
_REVIEW = {
    **_OBSERVED, "delivery": _DELIVERY, "implementer": _is_token,
    "check": {"reference": _is_token, "name": _is_token, "head": _is_sha, "conclusion": _is_token},
    "verdicts": [{"reference": _is_token, "lens": _is_token, "reviewer": _is_token, "head": _is_sha, "verdict": _is_token}],
}
_DELIVERY_APPROVAL = {**_OBSERVED, **_DELIVERY, "check": _is_token, "verdicts": [_is_token]}
_MERGE = {
    **_OBSERVED, "kind": _one_of("merge_commit", "squash"), "merge": _is_sha, "parents": [_is_sha], "tree": _is_sha,
    "actor": _is_token,
    "readback": {"repository": _is_repo, "pull_request": _is_pos_int, "merged": _is_bool, "head": _is_sha, "merge_commit": _is_sha, "base_branch": _is_token},
}
_SCOPE = {"account": _is_token, "environment": _is_token}
_REF_SCOPE = {"repository": _is_repo, "ref": _is_token}
_GRANT = {"reference": _is_token, "actor": _is_token, **_REF_SCOPE, "revision": _is_sha, "action": _ACTION, **_SCOPE}
_PERMISSION = {**_OBSERVED, **_GRANT}
_AUTHORITY = {"move": _GRANT, "publish": _GRANT, "ancestor": _is_bool}
_FAST_FORWARD = {**_OBSERVED, "old": _is_sha, "new": _is_sha, "ancestor": _is_bool}
_PUBLISHER = {**_OBSERVED, "reference": _is_token, "merge": _is_sha, "origin": _is_token, "trigger": _TRIGGER, **_SCOPE}
_MOVE_FACTS = {"repository": _is_repo, "ref": _is_token, "actor": _is_token, "action": _ACTION, "operation": _is_token}
_MOVE = {**_OBSERVED, "changed_at": _is_time, "old": _is_sha, "new": _is_sha, **_MOVE_FACTS}
_STORED_MOVE = {"source": _is_token, "at": _is_time, "changed_at": _is_time, "old": _is_sha, "new": _is_sha, **_MOVE_FACTS}
_MAIN = {**_OBSERVED, **_REF_SCOPE, "head": _is_sha, "quality": ("opt", {"name": _is_token, "head": _is_sha, "conclusion": _is_token})}
_LIVE = {**_OBSERVED, **_REF_SCOPE, "head": _is_sha}
_SERVED = {**_OBSERVED, "origin": _is_token, "heads": _is_heads, "deployment": _is_token, "build": _is_token}
# A fact the provider did not return is None; only a failed operation may leave one unknown (_log_problem).
_RESULT = {
    "deployment": ("opt", _is_token), "build": ("opt", _is_token), "source_head": ("opt", _is_sha), "target": ("opt", _is_token),
    "actor": ("opt", _is_token), "started": ("opt", _is_time), "finished": ("opt", _is_time),
}
_STATES = ("absent", "queued", "running", "succeeded", "failed", "unknown")
_OPERATION = {**_OBSERVED, "operation": _is_token, "state": _one_of(*_STATES), "result": ("opt", _RESULT), **_SCOPE}
_ROW = {
    **_OBSERVED, "page": _one_of(*PAGES), "form_factor": _one_of(*FORM_FACTORS), "measured": ("opt", _one_of(*FORM_FACTORS)),
    "outcome": _one_of("success", "failure"), "requested_url": _is_token, "final_url": ("opt", _is_token), "status": ("opt", _is_pos_int),
    "head": ("opt", _is_sha), "deployment": ("opt", _is_token), "build": ("opt", _is_token), "lighthouse": _is_token, "browser": _is_token,
    "report": ("opt", _is_digest), "report_missing": ("opt", _is_token),
    "content": {"identity": ("opt", _is_token), "state": _one_of("match", "mismatch", "unknown")}, "scores": _is_scores,
}
# What a run that got no response leaves unknown, and what a run may leave unobserved; a successful run states every one of them.
_RESPONSE = ("final_url", "status", "build")
_OBSERVED_ROW = ("head", "deployment", "measured")
_BATCH = {"lighthouse": _is_token, "browser": _is_token, "start": _is_time, "end": _is_time}
_AUDIT = {"before": ("opt", _SERVED), "after": ("opt", _SERVED), "live": ("opt", _LIVE), "batch": _BATCH, "pages": [_ROW]}
# The protected records a verified attempt rests on; the stored proof keeps them whole so every later check replays the same gates.
_PROTECTED = ("review", "delivery_approval", "merge", "approval")
_PROOF = {
    "attempt": _is_token, "head": _is_sha, "merge": _is_sha, "live": _is_sha, "served": _is_sha, "deployment": _is_token,
    "build": _is_token, "operation": _is_token, "target": _is_token, "actor": _is_token,
    "approval": {"reference": _is_token, "version": _is_token},
    "review": {"delivery": _is_token, "check": _is_token, "verdicts": [_is_token]},
    "change": {"pull_request": _is_pos_int, "kind": _one_of("merge_commit", "squash"), "tree": _is_sha},
    "audit": {"start": _is_time, "end": _is_time, "lighthouse": _is_token, "browser": _is_token,
              "before": _SERVED, "after": _SERVED, "live": _LIVE},
    "rows": [_ROW], "records": {"review": _REVIEW, "delivery_approval": _DELIVERY_APPROVAL, "merge": _MERGE, "approval": _APPROVAL},
    "started_at": _is_time, "published_at": _is_time, "verified_at": _is_time,
    "intent_at": _is_time, "trigger": _TRIGGER, "scope": _SCOPE, "move": _STORED_MOVE, "authority": _AUTHORITY,
}
_ENTRY = {
    "version": _is_version, "key": _is_token, "state": _one_of("recorded", "verified"), "at": _is_time,
    "operation": _is_token, "approval": _is_token, "approval_version": _is_token, "live": _is_sha, "served": _is_sha,
    "trigger": _TRIGGER, "target": _is_token, "scope": _SCOPE, "authority": _AUTHORITY, "issued": [_ACTION],
    "move": ("opt", _STORED_MOVE), "proof": ("opt", _PROOF),
}
_RECORDS = {
    "approval": _APPROVAL, "review": _REVIEW, "delivery_approval": _DELIVERY_APPROVAL, "merge": _MERGE,
    "permission": _PERMISSION, "publish_permission": _PERMISSION, "fast_forward": _FAST_FORWARD, "publisher": _PUBLISHER,
    "move": _MOVE, "main": _MAIN, "live": _LIVE, "served": _SERVED, "operation": _OPERATION, "audit": _AUDIT,
}
_RECEIPT = {
    "version": _is_version, "request": _is_token, "target": {"repository": _is_repo, "origin": _is_token},
    "attempt": {"key": _is_token, "merge": _is_sha}, "log": [_ENTRY], **{name: ("opt", spec) for name, spec in _RECORDS.items()},
}
_TARGET = {"repository": _is_repo, "origin": _is_text}


def _problem(path: str, value: object, spec: object) -> str | None:
    """The first way value departs from spec, or None. The path is built from the schema alone. A record
    is exactly a dict with exactly the spec's keys, each an exact str, so a subclass or any other key
    is refused before a key is hashed, compared, sorted or formatted."""
    kind = type(spec)
    if kind is tuple:
        return None if value is None else _problem(path, value, spec[1])
    if kind is list:
        if type(value) is not list or len(value) > MAX_ITEMS:
            return f"{path} is not a list of at most {MAX_ITEMS}"
        return next((p for index, item in enumerate(value) if (p := _problem(f"{path}[{index}]", item, spec[0]))), None)
    if kind is dict:
        if type(value) is not dict:
            return f"{path} is not a record"
        if any(type(key) is not str for key in value) or set(value) != set(spec):
            return f"{path} does not have exactly the documented keys"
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


# --- what every request passes first: binding, log state, presence, time order ---

_LOG_NEEDS = {"new": None, "reconcile": "recorded", "repeat": "verified"}
# Evidence a request cannot be judged without; what is absent is reported, never assumed.
_NEEDS = {
    "new": ("approval", "review", "merge", "permission", "publish_permission", "fast_forward", "main", "live", "served",
            "delivery_approval", "publisher"),
    "reconcile": ("approval", "review", "merge", "live", "served", "operation", "delivery_approval"),
    "repeat": ("main", "live", "served", "operation"),
}
# The external writes of one attempt, in the only order they can be issued, each at most once.
_ISSUED_ORDER = ([], ["move_live"], ["move_live", "publish"])
_SINGLE = tuple(name for name in _RECORDS if name != "audit")


def _entry(receipt: dict) -> dict | None:
    key = receipt["attempt"]["key"]
    return next((entry for entry in receipt["log"] if entry["key"] == key), None)


def _bound(receipt: dict) -> list[tuple[str, dict]]:
    """Every record that is present, named for refusals; the audit readbacks and page rows included."""
    found = [(name, receipt[name]) for name in _SINGLE if receipt[name] is not None]
    audit = receipt["audit"]
    if audit is not None:
        found += [(f"audit.{name}", audit[name]) for name in ("before", "after", "live") if audit[name] is not None]
        found += [(f"audit.pages[{index}]", row) for index, row in enumerate(audit["pages"])]
    return found


def _unbound(detail: str) -> Decision:
    return _refuse("refused_unbound_input", "target", detail)


def _source_scope(name: str, record: dict) -> tuple | str | None:
    """Where an observation says it was made: (repository, ref) for a Git read, the origin for a public readback."""
    if name in ("main", "live", "audit.live"):
        return record["repository"], record["ref"]
    return record["origin"] if name in ("served", "audit.before", "audit.after") else None


def _source_problem(name: str, record: dict, target: dict) -> str | None:
    """The observed source scope is supplied by the observer and compared with the expected ref and target; it is never
    inferred from the attempt label. Shared by every request and by the audit and stored closing observations."""
    expected = {"main": (target["repository"], MAIN_REF), "live": (target["repository"], LIVE_REF),
                "audit.live": (target["repository"], LIVE_REF), "served": target["origin"],
                "audit.before": target["origin"], "audit.after": target["origin"]}.get(name)
    if expected is None or _source_scope(name, record) == expected:
        return None
    return f"{name} was observed in another repository, ref or production origin than the approved target's"


def _g_sources(receipt: dict, target: dict) -> Decision | None:
    wrong = next((text for name, record in _bound(receipt) if (text := _source_problem(name, record, target))), None)
    return _unbound(wrong) if wrong else None


def _g_target(receipt: dict, target: dict) -> Decision | None:
    attempt, approval, merge = receipt["attempt"], receipt["approval"], receipt["merge"]
    entry, operation = _entry(receipt), receipt["operation"]
    if receipt["target"] != target:
        return _unbound("the receipt names a different website target than the approved one")
    if attempt["key"] != f"{target['repository']}|{target['origin']}|{attempt['merge']}":
        return _unbound("the attempt key is not repository|origin|merge for the approved target")
    if approval is not None and (approval["merge"], approval["origin"]) != (attempt["merge"], target["origin"]):
        return _unbound("the approval is for another merge or origin")
    if merge is not None and merge["merge"] != attempt["merge"]:
        return _unbound("the merge record is for another merge")
    publisher = receipt["publisher"]
    if publisher is not None and (publisher["merge"], publisher["origin"]) != (attempt["merge"], target["origin"]):
        return _unbound("the publisher evidence is for another merge or origin")
    stray = next((name for name, record in _bound(receipt) if record["attempt"] != attempt["key"]), None)
    if stray:
        return _unbound(f"{stray} is bound to another attempt")
    if operation is not None and entry is not None and operation["operation"] != entry["operation"]:
        return _unbound("the publisher answered for another operation than the one recorded")
    return None


def _g_log(receipt: dict, target: dict) -> Decision | None:
    """One writer per target: an attempt and an operation id each appear once, no other attempt is open,
    and the request finds its own attempt in the log state it supports."""
    key, request, log = receipt["attempt"]["key"], receipt["request"], receipt["log"]
    entry, approval, operations = _entry(receipt), receipt["approval"], [each["operation"] for each in log]
    wanted = _LOG_NEEDS[request]
    problems = (
        (any(each["target"] != target["origin"] for each in log), "refused_unbound_input", "a log entry is for another production target"),
        (len({each["key"] for each in log}) != len(log), "refused_ordering", "the log holds more than one entry for one attempt"),
        (len(set(operations)) != len(operations), "refused_ordering", "one operation id is used by more than one log entry"),
        (any(each["state"] == "recorded" for each in log if each["key"] != key), "refused_ordering",
         "another attempt is recorded and not yet verified"),
        ((entry["state"] if entry else None) != wanted, "refused_ordering",
         f"{request} needs {wanted or 'no entry'} for this attempt"),
        (entry is not None and entry["issued"] not in _ISSUED_ORDER, "refused_ordering",
         "the issued steps are not move_live and then publish, once each"),
        (entry is not None and entry["trigger"] == "branch" and "publish" in entry["issued"], "refused_ordering",
         "a publish call is recorded although the branch move publishes"),
        (request == "new" and approval is not None and approval["operation"] in operations, "refused_ordering",
         "the approval's operation id is already used by another attempt"),
        (request == "new" and any(receipt[name] is not None for name in ("operation", "move", "audit")), "refused_ordering",
         "a new attempt carries no operation, move or audit evidence"),
    )
    found = next(((code, detail) for failed, code, detail in problems if failed), None) or _history_problem(receipt, target)
    return _refuse(found[0], "log", found[1]) if found else None


def _span(entry: dict) -> tuple[int, float]:
    """When an attempt held the target: from its intent to its verification, open-ended while it is only recorded."""
    done = entry["proof"]["verified_at"] if entry["state"] == "verified" else None
    return _epoch(entry["at"]), math.inf if done is None else _epoch(done)


def _history_problem(receipt: dict, target: dict) -> tuple[str, str] | None:
    """Every entry is bound to this repository, origin and a commit; every other completed entry carries its own closed
    proof; and the whole target ledger is serial: each entry has a start and an end, and no two intervals overlap, the
    requested attempt's (open-ended until it is verified, or yet to start for a new one) included."""
    own, log = _entry(receipt), receipt["log"]
    prefix = f"{target['repository']}|{target['origin']}|"
    if any(not (each["key"].startswith(prefix) and _is_sha(each["key"][len(prefix):])) for each in log):
        return "refused_unbound_input", "a log entry is not bound to the approved repository, origin and a commit"
    for each in (each for each in log if each["state"] == "verified" and each is not own):
        if _closed_proof(each["proof"], each, {"key": each["key"], "merge": each["key"][len(prefix):]}, target):
            return "refused_unbound_input", "a completed log entry's proof is not its own closed, complete and ordered proof"
    spans = [_span(each) for each in log]
    if own is None:
        reads = [_epoch(receipt[name]["at"]) for name in ("main", "live", "served") if receipt[name] is not None]
        spans.append((min(reads) if reads else math.inf, math.inf))
    if any(end < start for start, end in spans):
        return "refused_ordering", "an attempt's interval ends before it starts"
    ordered = sorted(spans)
    if any(earlier[1] > later[0] for earlier, later in zip(ordered, ordered[1:])):
        return "refused_ordering", "two attempts of this target overlap in time: the target's history is not serial"
    return None


def _ledger_end(receipt: dict) -> float:
    """The latest event end in the validated target history: every attempt, the requested one and later ones included."""
    return max((_span(each)[1] for each in receipt["log"]), default=-1)


def _phase(receipt: dict) -> str:
    """The heads a stop expects by default: the merge live and served once published or on a repeat, live at
    the merge once the move was issued, else the approved old heads."""
    entry, operation = _entry(receipt), receipt["operation"]
    if receipt["request"] == "repeat" or (operation is not None and operation["state"] == "succeeded"):
        return "after"
    return "moved" if entry is not None and "move_live" in entry["issued"] else "before"


def _scope(holder: dict) -> tuple[str, str]:
    return holder["scope"]["account"], holder["scope"]["environment"]


def _lack(receipt: dict, step: str, detail: str, phase: str | None = None, **more: object) -> Decision:
    return _stop("stopped_missing_authority_or_proof", step, detail, _expected(receipt, phase or _phase(receipt)), _seen(receipt), **more)


def _g_presence(receipt: dict, target: dict) -> Decision | None:
    missing = [name for name in _NEEDS[receipt["request"]] if receipt[name] is None]
    return _lack(receipt, missing[0], f"missing evidence: {', '.join(missing)}", missing=missing) if missing else None


# The caller's own permission, ancestry and configuration reads: copies pinned before an intent, current reads once one exists.
_STAGE_READS = ("permission", "publish_permission", "fast_forward", "publisher")


def _moves(receipt: dict) -> list[dict]:
    """Both sources of a move confirmation: the incoming receipt's and the durable entry's, each judged on its own."""
    entry = _entry(receipt)
    return [move for move in (receipt["move"], entry["move"] if entry else None) if move is not None]


def _original_move(receipt: dict) -> dict | None:
    """The confirmation the sequence is ordered against: the durable entry's own, else the only one supplied."""
    entry = _entry(receipt)
    stored = entry["move"] if entry is not None else None
    return stored if stored is not None else receipt["move"]


def _reread_move(receipt: dict) -> dict | None:
    """A later reading of the same update beside the durable confirmation: checked on its own, never a step of the sequence."""
    entry = _entry(receipt)
    return receipt["move"] if entry is not None and entry["move"] is not None else None


_MOVE_NOT_SAVED = "move_confirmation_missing_from_the_attempt_log"
_MOVE_AFTER_AUDIT = "move_confirmation_after_the_audit_start"


def _move_prerequisite(receipt: dict) -> tuple[str, str] | None:
    """Why the rows of a finished page audit cannot count as passing yet: only a confirmation the attempt log's own entry already
    holds, dated no later than the audit start (equal is on time), lets a page result count. A late one is named first, whichever
    source supplied it; one that only the incoming receipt carries is not saved. None when no audit was run or the prerequisite holds."""
    audit, entry = receipt["audit"], _entry(receipt)
    if audit is None or entry is None:
        return None
    start, move = audit["batch"]["start"], _original_move(receipt)
    if move is not None and _epoch(move["at"]) > _epoch(start):
        return _MOVE_AFTER_AUDIT, (f"the move confirmation ({move['at']}) is recorded after the audit start ({start}): "
                                   "the confirmation must be durable before any page check runs, so no page result counts")
    if entry["move"] is None:
        return _MOVE_NOT_SAVED, (f"the move confirmation is not recorded in the attempt's entry (audit start {start}): a page result counts only "
                                 "against a confirmation the attempt log already holds, dated no later than the audit start, so no page result counts")
    return None


def _at(receipt: dict, *names: str) -> list[int]:
    return [_epoch(receipt[name]["at"]) for name in names if receipt[name] is not None]


def _one(record: dict | None, name: str = "at") -> list[int]:
    return [] if record is None or record[name] is None else [_epoch(record[name])]


def _history_tiers(receipt: dict) -> list[tuple[str, list[int]]]:
    """The actions up to the ref change in the only order they can happen, against the original durable evidence; times
    inside one tier may tie. A separate dispatch also needs the original confirmation of the change before the job, while a
    branch move publishes by itself, so its confirmation may be observed after the job began."""
    entry, original = _entry(receipt), _original_move(receipt)
    by_branch = entry is not None and entry["trigger"] == "branch"
    return [
        ("review", _at(receipt, "review", "delivery_approval")), ("merge", _at(receipt, "merge")), ("approval", _at(receipt, "approval")),
        ("permission, fast-forward and publisher evidence", [] if entry is not None else _at(receipt, *_STAGE_READS)),
        ("intent", _one(entry)),
        ("ref change", [_epoch(move["changed_at"]) for move in _moves(receipt)]),
        ("move confirmation", [] if by_branch or original is None else [_epoch(original["at"])]),
    ]


def _publication_tiers(receipt: dict) -> list[tuple[str, list[int]]]:
    """The publisher's own start and finish: they join the history only for an answer that is part of it (a later lookup's
    are classified, not ordered)."""
    operation = receipt["operation"]
    result = operation["result"] if operation else None
    return [("publication start", _one(result, "started")), ("publication end", _one(result, "finished"))]


def _audit_tiers(receipt: dict) -> list[tuple[str, list[int]]]:
    audit = receipt["audit"]
    return [
        ("audit opening readback", _one(audit and audit["before"])), ("audit start", _one(audit and audit["batch"], "start")),
        ("audit end", _one(audit and audit["batch"], "end")),
        ("audit closing readbacks", _one(audit and audit["after"]) + _one(audit and audit["live"])),
    ]


def _g_times(receipt: dict, target: dict) -> Decision | None:
    problem = _timeline_problem(receipt, provider=not _later_lookup(receipt))
    if problem is None:
        return None
    blocked = _move_prerequisite(receipt)
    return _refuse("refused_ordering", "timestamps", problem, **({} if blocked is None else _unverified_rows(receipt, blocked)))


def _timeline_problem(receipt: dict, provider: bool) -> str | None:
    """How the receipt's times break the order of the sequence, or None. Historical actions and the audit follow the original
    durable evidence in order. The caller's own reads and a later reading of the same update are checked separately: a
    corroborating observation is never a step of the sequence. Each read is ordered against the event it establishes: a Git
    or public sample proves the confirmed move, so it follows the move, not the job's end (before a job ended it is a
    snapshot); the public identity read of a success and the provider's observation follow the job; the provider's
    observation of a branch-triggered job follows the job, not the Git confirmation recorded beside it."""
    floor, floor_name = -1, ""

    def walk(tiers: list[tuple[str, list[int]]]) -> str | None:
        nonlocal floor, floor_name
        for name, times in tiers:
            if times and min(times) < floor:
                return f"{name} is recorded before {floor_name}"
            if times and max(times) > floor:
                floor, floor_name = max(times), name
        return None
    refused = walk(_history_tiers(receipt))
    if refused is not None:
        return refused
    moved, moved_name = floor, floor_name
    refused = walk(_publication_tiers(receipt)) if provider else None
    if refused is not None:
        return refused
    reads = {name: _epoch(receipt[name]["at"]) for name in ("main", "live", "served", "operation") if receipt[name] is not None}
    operation = receipt["operation"]
    succeeded = provider and operation is not None and operation["state"] == "succeeded"
    for name, at in reads.items():
        after, event = (floor, floor_name) if name == "operation" or (name == "served" and succeeded) else (moved, moved_name)
        if at < after:
            return f"the {name} read is recorded before {event}"
    audit = receipt["audit"]
    if audit is not None:
        started, ended = _epoch(audit["batch"]["start"]), _epoch(audit["batch"]["end"])
        inside = next((name for name, at in reads.items() if started < at < ended), None)
        if inside is not None:
            return f"the {inside} read is recorded while the page runs were still in progress"
    refused = walk(_audit_tiers(receipt))
    if refused is not None:
        return refused
    original, reread = _original_move(receipt), _reread_move(receipt)
    if original is not None:
        if _epoch(original["at"]) < _epoch(original["changed_at"]):
            return "a move confirmation is observed before the ref change it reports"
        entry = _entry(receipt)
        relying = [at for name, at in reads.items() if name != "operation" or entry is None or entry["trigger"] != "branch"]
        if relying and _epoch(original["at"]) > min(relying):
            return "the reads are recorded before the move confirmation they rely on"
    if reread is not None:
        if _epoch(reread["at"]) < _epoch(reread["changed_at"]):
            return "a later reading of the update is observed before the ref change it reports"
        if _epoch(reread["at"]) < _epoch(original["at"]):
            return "a later reading of the update is older than its durable confirmation"
    approval = receipt["approval"]
    if _entry(receipt) is not None and approval is not None:
        early = next((name for name in _STAGE_READS if receipt[name] is not None and _epoch(receipt[name]["at"]) < _epoch(approval["at"])), None)
        if early:
            return f"{early} is recorded before the approval"
    return None


def _stamps(receipt: dict) -> list[str]:
    entry, audit, operation = _entry(receipt), receipt["audit"], receipt["operation"]
    found = [receipt[name]["at"] for name in _SINGLE if receipt[name] is not None]
    found += [receipt["move"]["changed_at"]] if receipt["move"] is not None else []
    if entry is not None:
        found += [entry["at"]] + ([entry["move"]["at"], entry["move"]["changed_at"]] if entry["move"] else [])
    if operation is not None and operation["result"] is not None:
        found += [operation["result"][name] for name in ("started", "finished") if operation["result"][name] is not None]
    if audit is not None:
        found += [audit["batch"]["start"], audit["batch"]["end"]]
        found += [audit["before"]["at"]] if audit["before"] is not None else []
        found += [audit["after"]["at"]] if audit["after"] is not None else []
        found += [audit["live"]["at"]] if audit["live"] is not None else []
        found += [row["at"] for row in audit["pages"]]
    return found


# What a stop tells the caller to do next: only reads, never a write.
_NEXT = {
    "stopped_stale_head": "read main, live and the served head again; write nothing and approve any other candidate separately",
    "stopped_publication": "read the publisher operation and the public address; never publish again to fix this",
    "stopped_page_check": "keep every page result and read the served head again; never publish to fix a check",
    "stopped_missing_authority_or_proof": "obtain the missing evidence by reading; do not carry on to the affected step",
}


_PROVIDER_NOTE = "reported by the publisher; neither a verified publication nor a page check"


def _known_approval(receipt: dict) -> dict | str:
    """The approval the attempt rests on: the one supplied, else the one its recorded intent pinned."""
    approval, entry = receipt["approval"], _entry(receipt)
    if approval is not None:
        return _approval_ref(approval)
    return {"reference": entry["approval"], "version": entry["approval_version"]} if entry is not None else "unknown"


def _known(value: object) -> object:
    return "unknown" if value is None else value


def _boundary_gaps(receipt: dict, identity: tuple | None) -> tuple[list[str], list[str]]:
    """The audit's boundary observations (opening and closing public readback, closing live ref) that are missing and, given an
    established identity, those that show another head, deployment or build."""
    audit, merge = receipt["audit"], receipt["attempt"]["merge"]
    missing = [f"audit.{name}" for name in ("before", "after", "live") if audit[name] is None]
    if identity is None:
        return missing, []
    conflicting = [f"audit.{name}" for name in ("before", "after")
                   if audit[name] is not None and (audit[name]["heads"], audit[name]["deployment"], audit[name]["build"]) != identity]
    return missing, conflicting + (["audit.live"] if audit["live"] is not None and audit["live"]["head"] != merge else [])


def _audit_rows(receipt: dict, established: bool) -> tuple[list[dict], dict | None]:
    """The saved audit's page rows and what keeps them unverified. A row counts only against a deployment the operation and
    identity gates established (`established`), the audit's own three boundary observations confirm and the attempt log's own
    on-time move confirmation backs; otherwise every row keeps its raw outcome and report but is unverified, and `verification`
    names the missing or conflicting observation."""
    audit, operation, merge = receipt["audit"], receipt["operation"], receipt["attempt"]["merge"]
    blocked = _move_prerequisite(receipt) if established else None
    if blocked is not None:
        kept = _unverified_rows(receipt, blocked)
        return kept["rows"], kept["verification"]
    identity = ([merge], operation["result"]["deployment"], operation["result"]["build"]) if established else None
    missing, conflicting = _boundary_gaps(receipt, identity)
    why = _NO_IDENTITY
    if identity is not None and (missing or conflicting):
        identity = None
        why = f"an audit boundary is not established (missing: {', '.join(missing) or 'none'}; conflicting: {', '.join(conflicting) or 'none'}): unverified"
    rows = [_row_evidence(row, receipt["target"]["origin"], identity, audit["batch"], why) for row in audit["pages"]]
    unknown = missing + ([] if established else ["publisher"])
    if not unknown and not conflicting:
        return rows, None
    return rows, {"state": "unverified", "unknown": unknown, **({"conflicting": conflicting} if conflicting else {})}


def _saved(receipt: dict) -> tuple[dict | None, str | None]:
    """The selected attempt's stored proof and why it is not that attempt's closed original (None when it is): only a proof that
    passes the one closure check is history, on every stop and whichever gate stopped it."""
    entry = _entry(receipt)
    proof = entry["proof"] if entry is not None else None
    closed = _closed_proof(proof, entry, receipt["attempt"], receipt["target"]) if proof is not None else None
    return proof, closed[1] if closed else None


def _bound_evidence(receipt: dict, established: bool) -> dict:
    """What the receipt already binds, kept on every stop whichever gate failed: the publisher's own report (labelled as
    reported), the expected and the observed build, every page row with its report and failure, the closing live read and,
    on a repeat, the stored proof as history once it is closed (a record that is not stays apart as an unverified saved proof,
    never history). The rows pass only against a deployment identity the operation, authority, live and public gates
    established (`established`); a stop before that keeps the raw outcomes and reports, all unverified."""
    operation, audit, served = receipt["operation"], receipt["audit"], receipt["served"]
    result = operation["result"] if operation is not None else None
    saved, problem = _saved(receipt)
    proof = saved if problem is None else None
    found: dict = {}
    if operation is not None:
        found["provider_reported"] = {"operation": operation["operation"], "state": operation["state"], "note": _PROVIDER_NOTE,
                                      **{name: _known(value) for name, value in (result or {}).items()}}
    published = result or (proof and {"deployment": proof["deployment"], "build": proof["build"]})
    if published:
        found.update(deployment=_known(published["deployment"]), build=_known(published["build"]))
    if served is not None:
        found["served_readback"] = {"heads": list(served["heads"]), "deployment": served["deployment"], "build": served["build"]}
    if audit is not None:
        found["closing_live"] = audit["live"]["head"] if audit["live"] is not None else "unknown"
        found["rows"], verification = _audit_rows(receipt, established)
        if verification is not None:
            found["verification"] = verification
        blocked = _move_prerequisite(receipt)
        if blocked is not None:
            found["prerequisite"] = blocked[0]
    if proof is not None:
        found["historical_proof"] = copy.deepcopy(proof)
    elif saved is not None:
        found["unverified_saved_proof"] = {"state": "unverified", "problem": problem, "record": copy.deepcopy(saved)}
    return found


def _finish(decision: Decision, receipt: dict, established: bool = False) -> Decision:
    """Every decision names its attempt, the approval it rests on, and the source and time of each record; a stop adds its
    latest time, what was never read, the next safe read-only step and everything the receipt already bound."""
    more = {
        "key": receipt["attempt"]["key"], "approval": _known_approval(receipt),
        "sources": {name: receipt[name]["source"] for name in _SINGLE if receipt[name] is not None},
        "times": {name: receipt[name]["at"] for name in _SINGLE if receipt[name] is not None},
    }
    if decision.code in _NEXT:
        more.update(_bound_evidence(receipt, established), next=_NEXT[decision.code], at=max(_stamps(receipt), key=_epoch, default="unknown"),
                    unread={name: "no readback was supplied" for name in ("main", "live", "served") if receipt[name] is None})
    return replace(decision, evidence={**more, **decision.evidence})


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
        return _finish(_refuse("refused_ordering", "request", "only new, reconcile and repeat are supported"), receipt)
    for gate in pipeline:
        decision = gate(receipt, target)
        if decision is not None:
            return _finish(decision, receipt, established=gate is _g_pages)
    return _finish(_refuse("refused_ordering", "undecided", "no supported step follows from this receipt"), receipt)


def _rows_problem(path: str, rows: list) -> str | None:
    """A run that got no response may leave response and observation facts unknown; a run that claims success states every one of them."""
    bad = next((i for i, row in enumerate(rows) if row["outcome"] == "success"
                and (any(row[name] is None for name in _RESPONSE + _OBSERVED_ROW) or row["content"]["identity"] is None)), None)
    return None if bad is None else f"{path}[{bad}] claims success without stating every response and observation fact"


def _later_lookup(receipt: dict) -> bool:
    """The publisher was asked again strictly after the page runs of a saved audit (a repeat's: the stored proof's) ended: an
    unusable answer then shows what the publisher says now, not that the audit ran before the publication was proven."""
    operation, audit, entry = receipt["operation"], receipt["audit"], _entry(receipt)
    if operation is None:
        return False
    if audit is not None:
        ended = audit["batch"]["end"]
    elif receipt["request"] == "repeat" and entry is not None and entry["proof"] is not None:
        ended = entry["proof"]["audit"]["end"]
    else:
        return False
    return _epoch(operation["at"]) > _epoch(ended)


def _log_problem(receipt: dict) -> str | None:
    # A verified entry carries the stored original proof and a recorded one carries none.
    bad = next((i for i, entry in enumerate(receipt["log"]) if (entry["state"] == "verified") != (entry["proof"] is not None)), None)
    if bad is not None:
        return f"log[{bad}] is not stored with exactly the proof its state needs"
    operation = receipt["operation"]
    if (operation is not None and operation["result"] is not None and operation["state"] != "failed" and None in operation["result"].values()
            and not _later_lookup(receipt)):
        return "receipt.operation.result leaves a fact unknown, which only a failed operation may"
    groups = [("receipt.audit.pages", receipt["audit"]["pages"])] if receipt["audit"] is not None else []
    groups += [(f"receipt.log[{i}].proof.rows", entry["proof"]["rows"]) for i, entry in enumerate(receipt["log"]) if entry["proof"]]
    return next((text for path, rows in groups if (text := _rows_problem(path, rows))), None)


# --- the approved change: review, merge and approval, then the heads a new attempt starts from ---


def _go(code: str, action: str, detail: str, **evidence: object) -> Decision:
    return Decision(True, code, detail, action=action, evidence=evidence)


def _seen(receipt: dict) -> dict:
    """The heads this receipt observed, by name; "unknown" for what was not read."""
    main, live, served = receipt["main"], receipt["live"], receipt["served"]
    return {
        "main": main["head"] if main else "unknown", "live": live["head"] if live else "unknown",
        "served": list(served["heads"]) if served else "unknown",
    }


def _pins(receipt: dict) -> tuple[str, str]:
    """The approved old live and served heads (L0, S0): the approval's, else the recorded intent's."""
    approval, entry = receipt["approval"], _entry(receipt)
    if approval is not None:
        return approval["expected_live"], approval["expected_served"]
    return (entry["live"], entry["served"]) if entry is not None else ("unknown", "unknown")


def _expected(receipt: dict, phase: str = "before") -> dict:
    """The heads a stop expected: main at the merge; live and served at the approved old heads before the
    move and publication, live at the merge once moved, both at the merge after the publication."""
    merge, (live, served) = receipt["attempt"]["merge"], _pins(receipt)
    live, served = {"before": (live, [served]), "moved": (merge, [served]), "after": (merge, [merge])}[phase]
    return {"head": _reviewed_head(receipt), "merge": merge, "main": merge, "live": live, "served": served}


def _reviewed_head(receipt: dict) -> str:
    """The reviewed head: the review's, else the one the attempt's closed stored proof kept, else unknown."""
    if receipt["review"] is not None:
        return receipt["review"]["delivery"]["head"]
    saved, problem = _saved(receipt)
    return saved["head"] if saved is not None and problem is None else "unknown"


def _stale(receipt: dict, step: str, detail: str, phase: str | None = None, **more: object) -> Decision:
    return _stop("stopped_stale_head", step, detail, _expected(receipt, phase or _phase(receipt)), _seen(receipt), **more)


def _first(checks: tuple) -> str | None:
    return next((text for failed, text in checks if failed), None)


def _g_review(receipt: dict, target: dict) -> Decision | None:
    """The independent review is the protected delivery's own record: one successful quality check and exactly
    the fence's count of distinct approving lenses, all on the one reviewed head. Mixed evidence refuses whole."""
    review = receipt["review"]
    delivery, check, verdicts = review["delivery"], review["check"], review["verdicts"]
    head, lenses = delivery["head"], [each["lens"] for each in verdicts]
    references = [delivery["reference"], check["reference"]] + [each["reference"] for each in verdicts]
    ambiguous = _first((
        (delivery["repository"] != target["repository"] or delivery["base_branch"] != BASE_BRANCH,
         "the delivery receipt is for another repository or base branch"),
        (check["head"] != head or any(each["head"] != head for each in verdicts),
         "a check or verdict record is for another head than the delivery receipt's"),
        (len(set(references)) != len(references) or len(set(lenses)) != len(lenses),
         "a record reference or a lens appears more than once"),
        (len(verdicts) > LENS_COUNT, "more verdicts were supplied than the delivery fence counts"),
    ))
    if ambiguous:
        return _refuse("refused_unbound_input", "review", ambiguous)
    lacking = _first((
        (check["name"] != REQUIRED_CHECK or check["conclusion"] != "success", "the reviewed head has no successful quality check"),
        (len(verdicts) < LENS_COUNT, f"the reviewed head lacks approve verdicts from {LENS_COUNT} distinct lenses"),
        (any(each["verdict"] != "approve" for each in verdicts), "a lens verdict for the reviewed head is not approve"),
        (any(each["reviewer"] == review["implementer"] for each in verdicts), "the implementer may not review their own change"),
    ))
    return _lack(receipt, "review", lacking) if lacking else None


def _g_delivery(receipt: dict, target: dict) -> Decision | None:
    """The selected check and the verdicts are the ones the protected delivery's own approval record accepted for this
    repository, pull request, base, tree and head; the fence's own counting is not repeated here."""
    review, approved = receipt["review"], receipt["delivery_approval"]
    differs = [name for name in _DELIVERY if approved[name] != review["delivery"][name]]
    differs += ["check"] if approved["check"] != review["check"]["reference"] else []
    differs += ["verdicts"] if sorted(approved["verdicts"]) != sorted(each["reference"] for each in review["verdicts"]) else []
    if differs:
        return _refuse("refused_unbound_input", "review", f"the protected delivery's approval record differs from the review in: {', '.join(differs)}",
                       conflicting=["delivery_approval"])
    return None


# The parents each supported kind of merge has, from the reviewed base and the reviewed head.
_PARENTS = {"merge_commit": lambda base, head: [base, head], "squash": lambda base, head: [base]}


def _g_merge(receipt: dict, target: dict) -> Decision | None:
    """The merge must be the reviewed change: the hosting readback and the Git topology both say so."""
    delivery, merge = receipt["review"]["delivery"], receipt["merge"]
    readback, head, base = merge["readback"], delivery["head"], delivery["reviewed_base"]
    if readback["repository"] != delivery["repository"]:
        return _lack(receipt, "merge", "the hosting readback is of another repository than the protected delivery's")
    if readback["head"] != head:
        return _stale(receipt, "merge", "the hosting readback shows another pull request head than the reviewed one")
    problem = _first((
        (readback["merged"] is not True, "the hosting readback does not show the pull request merged"),
        (readback["merge_commit"] != merge["merge"], "the hosting readback names another merge commit"),
        (readback["pull_request"] != delivery["pull_request"], "the merge is of another pull request"),
        (readback["base_branch"] != BASE_BRANCH, "the change was not merged on the approved base branch"),
        (merge["merge"] in (head, base), "the merge commit is the reviewed head or the reviewed base itself"),
        (merge["parents"] != _PARENTS[merge["kind"]](base, head), "the parents are not the supported shape for this kind of merge"),
        (merge["tree"] != delivery["reviewed_tree"], "the merged tree is not the reviewed tree"),
    ))
    return _lack(receipt, "merge", problem) if problem else None


def _g_approval(receipt: dict, target: dict) -> Decision | None:
    approval, merge = receipt["approval"], receipt["attempt"]["merge"]
    if merge in (approval["expected_live"], approval["expected_served"]):
        return _stale(receipt, "approval", "the approval expects the merge to be live or served already")
    if sorted(approval["actions"]) != ["move_live", "publish"]:
        return _lack(receipt, "approval", "the approval must name exactly the live move and the publication, also when the move triggers it")
    return None


def _g_publisher(receipt: dict, target: dict) -> Decision | None:
    """A read of the effective trigger and of the production scope the publisher acts in that the caller supplies must be the
    approved trigger and, once an intent pins a scope, that scope: it never replaces the pin. A read not supplied is judged at
    the two write gates only; recovery stands on the authority the intent pinned."""
    publisher, approval, entry = receipt["publisher"], receipt["approval"], _entry(receipt)
    if publisher is None:
        return None
    wrong = [text for bad, text in (
        (publisher["trigger"] != approval["trigger"], "the effective trigger is not the approved trigger"),
        (entry is not None and (publisher["account"], publisher["environment"]) != _scope(entry),
         "the publisher's production scope is not the scope the intent pinned"),
    ) if bad]
    return _lack(receipt, "publisher", wrong[0], conflicting=["publisher"]) if wrong else None


def _g_main(receipt: dict, target: dict) -> Decision | None:
    """Every write starts from a fresh read of main at the merge with a successful quality run on it."""
    main, merge = receipt["main"], receipt["attempt"]["merge"]
    if main is None:
        return _lack(receipt, "main", "a write needs a fresh read of main", missing=["main"])
    if main["head"] != merge:
        return _stale(receipt, "main", "main is not the approved merge")
    if main["quality"] != {"name": REQUIRED_CHECK, "head": merge, "conclusion": "success"}:
        return _lack(receipt, "main", "main has no successful quality run on the merge")
    return None


# --- authority: the trusted permission facts and the fast-forward an attempt is pinned to; one set of checks for every path ---


def _grant(record: dict) -> dict:
    """A permission fact as an intent pins it: the acting identity, ref, revision, action and scope, without the read's own times."""
    return {name: record[name] for name in _GRANT}


def _grant_problem(grant: dict, action: str, merge: str, scope: tuple, target: dict) -> str | None:
    """One trusted effective permission fact is for this action, on the live ref of the approved repository, for the approved
    merge and in the production scope the publisher acts in. Configuration alone is never such a fact."""
    return _first((
        (grant["action"] != action, f"the {action} permission fact is for another action"),
        ((grant["repository"], grant["ref"]) != (target["repository"], LIVE_REF),
         f"the {action} permission fact is not for this repository and the live ref"),
        (grant["revision"] != merge, f"the {action} permission fact is not for the approved merge"),
        ((grant["account"], grant["environment"]) != scope, f"the {action} permission fact is not for the production scope of the publisher"),
    ))


def _authority_problem(authority: dict, merge: str, scope: tuple, target: dict) -> str | None:
    """Both external steps are permitted facts for one revision and scope, and the old live head was an ancestor of the merge."""
    return (_grant_problem(authority["move"], "move_live", merge, scope, target)
            or _grant_problem(authority["publish"], "publish", merge, scope, target)
            or (None if authority["ancestor"] is True else "the approved old live head is not an ancestor of the merge: not a fast-forward"))


def _forward_problem(forward: dict, live: str, merge: str) -> str | None:
    return _first((
        ((forward["old"], forward["new"]) != (live, merge), "the fast-forward evidence is not for the approved old head and the merge"),
        (forward["ancestor"] is not True, "the approved old live head is not an ancestor of the merge: not a fast-forward"),
    ))


def _authority(receipt: dict) -> dict:
    """The authority a new intent must pin, from the permission facts and the fast-forward read supplied with the request."""
    return {"move": _grant(receipt["permission"]), "publish": _grant(receipt["publish_permission"]),
            "ancestor": receipt["fast_forward"]["ancestor"]}


def _g_authority(receipt: dict, target: dict) -> Decision | None:
    """A new attempt needs the caller's own trusted permission facts for both external steps and the exact fast-forward."""
    names = ("permission", "publish_permission", "fast_forward")
    missing = [name for name in names if receipt[name] is None]
    if missing:
        return _lack(receipt, missing[0], f"a new attempt needs evidence of: {', '.join(missing)}", missing=missing)
    merge, publisher = receipt["attempt"]["merge"], receipt["publisher"]
    problem = (_authority_problem(_authority(receipt), merge, (publisher["account"], publisher["environment"]), target)
               or _forward_problem(receipt["fast_forward"], _pins(receipt)[0], merge))
    return _lack(receipt, "live", problem, conflicting=list(names)) if problem else None


def _g_transition(receipt: dict, target: dict) -> Decision | None:
    """A recorded attempt is the authorised transition whatever live shows: its pinned authority is whole, and every permission
    or ancestry fact supplied now says what the pin says (a re-read may have another reference). Read-only: it runs before
    any wait, eligibility or verification, also when live is already the merge."""
    entry, merge = _entry(receipt), receipt["attempt"]["merge"]
    authority = entry["authority"]
    problem = _authority_problem(authority, merge, _scope(entry), target)
    if problem:
        return _lack(receipt, "live", problem, conflicting=["authority"])
    for name, pinned in (("permission", authority["move"]), ("publish_permission", authority["publish"])):
        if receipt[name] is not None and _grant(receipt[name]) != pinned | {"reference": receipt[name]["reference"]}:
            return _lack(receipt, "live", f"the supplied {name} fact is not the one the intent pinned", conflicting=[name])
    forward = receipt["fast_forward"]
    problem = forward and _forward_problem(forward, entry["live"], merge)
    return _lack(receipt, "live", problem, conflicting=["fast_forward"]) if problem else None


def _g_step_facts(receipt: dict, names: tuple, floor: int) -> Decision | None:
    """An external step is eligible only with the permission, ancestry and trigger facts it needs supplied again and current: read at or
    after `floor`, the step before it. They were checked against the pin; a copy read earlier is history, never authority to act."""
    missing = [name for name in names if receipt[name] is None]
    if missing:
        return _lack(receipt, missing[0], f"the step needs evidence of: {', '.join(missing)}", missing=missing)
    old = [name for name in names if _epoch(receipt[name]["at"]) < floor]
    return _lack(receipt, old[0], f"the step needs a current read of: {', '.join(old)} was read before the step it follows", stale=old) if old else None


def _old_heads(receipt: dict, *, live: bool) -> Decision | None:
    """Live (until this attempt moves it) and the public address still show the approved old heads."""
    approval = receipt["approval"]
    if live and receipt["live"]["head"] != approval["expected_live"]:
        return _stale(receipt, "live", "live is not the approved old head")
    if receipt["served"]["heads"] != [approval["expected_served"]]:
        return _stale(receipt, "served", "the public address does not serve exactly the approved baseline")
    return None


def _g_new(receipt: dict, target: dict) -> Decision | None:
    publisher = receipt["publisher"]
    return _old_heads(receipt, live=True) or _go(
        "eligible_new_attempt", "record_intent", "the approved merge may be recorded as one attempt",
        scope={"account": publisher["account"], "environment": publisher["environment"]}, authority=_authority(receipt))


# --- one recorded attempt: the live move, the publication and its public readback ---


def _held(receipt: dict, step: str, detail: str, outcome: str) -> Decision:
    """A publication that is not proven and must not be retried; its identity and provider state stay as evidence."""
    operation = receipt["operation"]
    result = operation["result"]
    known = {
        "operation": operation["operation"], "target": receipt["target"]["origin"], "provider_state": outcome,
        "readback": {"source": operation["source"], "at": operation["at"]},
    }
    if result is not None:
        known.update(deployment=_known(result["deployment"]), build=_known(result["build"]), result_target=_known(result["target"]),
                     started=_known(result["started"]), finished=_known(result["finished"]), source_head=_known(result["source_head"]))
    return _stop("stopped_publication", step, detail, _expected(receipt, "after"), _seen(receipt), outcome=outcome, **known)


def _g_pins(receipt: dict, target: dict) -> Decision | None:
    """The recorded intent pins the approval, the old heads, the trigger and the operation scope; a substitute refuses."""
    entry, approval = _entry(receipt), receipt["approval"]
    now = {
        "approval": approval["decision"], "approval_version": approval["version"], "live": approval["expected_live"],
        "served": approval["expected_served"], "trigger": approval["trigger"], "target": approval["origin"],
        "operation": approval["operation"],
    }
    changed = [name for name, value in now.items() if entry[name] != value]
    if changed:
        return _lack(receipt, "approval", f"the approval differs from the recorded intent in: {', '.join(changed)}", conflicting=changed)
    return None


def _g_operation(receipt: dict, target: dict) -> Decision | None:
    """The publisher's answer is consistent with itself and with the sequence before any outcome is chosen."""
    operation, audit, merge = receipt["operation"], receipt["audit"], receipt["attempt"]["merge"]
    state, result = operation["state"], operation["result"]
    if (operation["account"], operation["environment"]) != _scope(_entry(receipt)):
        return _held(receipt, "operation", "the publisher observation is not in the production scope the intent pinned", state)
    if (state == "succeeded" and result is None) or (result is not None and state not in ("succeeded", "failed")):
        return _held(receipt, "publication", "the operation's state and result contradict each other", state)
    if state == "succeeded" and _later_lookup(receipt) and None in result.values():
        return _held(receipt, "publication", "the publisher, asked again after the audit, leaves a fact of its result unknown: it cannot prove the publication", state)
    if state == "succeeded" and _later_lookup(receipt) and (problem := _timeline_problem(receipt, provider=True)):
        return _held(receipt, "publication", f"the publisher, asked again after the audit, reports times that do not fit the recorded sequence ({problem}): "
                     "it cannot prove the publication", state)
    if audit is not None and state not in ("succeeded", "unknown"):
        if _later_lookup(receipt):
            return _held(receipt, "publication", f"the publisher, asked again after the audit, no longer shows a proven publication: it reports the operation {state}", state)
        return _refuse("refused_ordering", "audit", "page results exist before a proven publication")
    if result is not None and (result["source_head"] not in (None, merge) or result["target"] not in (None, target["origin"])):
        return _held(receipt, "result", "the publication is of another head or for another target", state)
    if result is not None and result["actor"] not in (None, _entry(receipt)["authority"]["publish"]["actor"]):
        return _held(receipt, "result", "the publication was made by another actor than the one authorised to publish", state)
    return None


def _move_problem(move: dict, entry: dict, target: dict) -> str | None:
    """A confirmation is of this attempt's own issued move: the live ref of the approved repository, changed by the actor the intent
    pinned for the move, as the move_live call of the intent's operation. The same check serves an incoming, a stored and a historical move."""
    return _first((
        ((move["repository"], move["ref"]) != (target["repository"], LIVE_REF), "the update record is of another repository or ref than the approved live ref"),
        (move["actor"] != entry["authority"]["move"]["actor"], "the update record was made by another actor than the one authorised to move live"),
        ((move["action"], move["operation"]) != ("move_live", entry["operation"]), "the update record is not for the move_live this attempt issued"),
    ))


def _g_moves(receipt: dict, target: dict) -> Decision | None:
    """Every confirmation, from either source, is this intent's own issued move from the approved old head to the
    merge, changed once; checked before any eligibility, so a confirmed-but-unissued or conflicting move never passes."""
    entry, merge, moves = _entry(receipt), receipt["attempt"]["merge"], _moves(receipt)
    if moves and "move_live" not in entry["issued"]:
        return _refuse("refused_ordering", "move", "an update record exists but this attempt never issued the move", conflicting=["move"])
    wrong = next((text for move in moves if (text := _move_problem(move, entry, target))), None)
    if wrong:
        return _lack(receipt, "move", wrong, "moved", conflicting=["move"])
    if any((move["old"], move["new"]) != (entry["live"], merge) for move in moves):
        return _stale(receipt, "move", "the update evidence is not the approved old-to-new move", "moved", conflicting=["move"])
    if len({move["changed_at"] for move in moves}) > 1:
        return _refuse("refused_ordering", "move", "the move confirmations disagree on when the ref changed", conflicting=["move"])
    return None


_MOVE_LOOKUP = "read the live ref's update record from the approved old head to the merge; write nothing"


def _unrecorded_move(receipt: dict, phase: str, detail: str, **more: object) -> Decision:
    """The attempt's entry holds no confirmed move: hand back an incoming one in the entry's shape to be recorded, never acted on."""
    incoming = receipt["move"]
    found = {"lookup": _MOVE_LOOKUP} if incoming is None else {"record_move": {name: value for name, value in incoming.items() if name != "attempt"}}
    return _lack(receipt, "move", detail, phase, missing=["move"], **found, **more)


def _g_confirmed(receipt: dict, moved: bool) -> Decision | None:
    """Live shows the merge: only this intent's own issued move, independently confirmed old to new, explains it."""
    if not moved:
        return _lack(receipt, "live", "live is at the merge but this attempt never issued the move: an unexplained head",
                     "moved", conflicting=["live"], lookup=_MOVE_LOOKUP)
    if not _moves(receipt):
        return _lack(receipt, "move", "the move was issued but no independent old-to-new update evidence was supplied",
                     "moved", missing=["move"], lookup=_MOVE_LOOKUP)
    return None


def _g_live(receipt: dict, target: dict) -> Decision | None:
    """Live is at the merge by this intent's own confirmed move, or still at the approved old head where the one move is next."""
    live, merge, entry = receipt["live"]["head"], receipt["attempt"]["merge"], _entry(receipt)
    state, moved = receipt["operation"]["state"], "move_live" in entry["issued"]
    phase = "moved" if moved else "before"
    if live == merge:
        return _g_confirmed(receipt, moved)
    if live != entry["live"]:
        return _stale(receipt, "live", "live is neither the approved old head nor the merge", phase)
    if moved:
        return _stale(receipt, "live", "the live move was issued but live still shows the old head; it is not repeated", phase)
    if state != "absent":
        return _held(receipt, "publication", "an operation exists before this attempt moved live", state)
    facts = ("permission", "fast_forward", "publisher") + (("publish_permission",) if entry["trigger"] == "branch" else ())
    return (_g_main(receipt, target) or _g_step_facts(receipt, facts, _epoch(entry["at"])) or _old_heads(receipt, live=False)
            or _go("move_live_eligible", "move_live", "main is the merge and the move is a fast-forward; live may move once"))


def _g_publication(receipt: dict, target: dict) -> Decision | None:
    """With live at the merge: dispatch the one publication, wait for it, or stop. Nothing is published twice."""
    state, entry = receipt["operation"]["state"], _entry(receipt)
    by_branch, dispatched = entry["trigger"] == "branch", "publish" in entry["issued"]
    problem = _first((
        (state in ("failed", "unknown"), f"the publisher reports the operation {state}"),
        (not by_branch and not dispatched and state != "absent", "an operation exists that this attempt never issued"),
        (dispatched and state == "absent", "the publish call was issued but no operation exists; it is not repeated"),
    ))
    if problem:
        return _held(receipt, "publication", problem, state)
    if state == "succeeded":
        return None
    if state != "absent" or by_branch:
        return _pending_conflict(receipt, entry) or _go(
            "await_publication", "observe_publication", "the publication has not finished; only read again")
    if entry["move"] is None:
        return _unrecorded_move(receipt, "moved", "the dispatch needs the independent move confirmation recorded in the attempt's entry "
                                "first, so a lost publisher response can still be reconciled: record it, then ask again")
    moved = max((_epoch(move["at"]) for move in _moves(receipt)), default=-1)
    return (_g_main(receipt, target) or _g_step_facts(receipt, ("publish_permission", "publisher"), moved) or _old_heads(receipt, live=False)
            or _go("publish_eligible", "publish", "live is at the merge and main is the merge; the one publication may be dispatched"))


def _pending_conflict(receipt: dict, entry: dict) -> Decision | None:
    """While a publication is in flight the public address may answer with the approved baseline or with the merge, nothing else
    and never a mix: any other head is a known conflict, not something to wait for."""
    if receipt["served"]["heads"] in ([entry["served"]], [receipt["attempt"]["merge"]]):
        return None
    return _stale(receipt, "served", "the public address answered with a head outside the two approved revisions, or with a mix of heads")


def _g_readback(receipt: dict, target: dict) -> Decision | None:
    """The public address serves exactly the published head, deployment and build."""
    result, served, merge = receipt["operation"]["result"], receipt["served"], receipt["attempt"]["merge"]
    if (served["heads"], served["deployment"], served["build"]) != ([merge], result["deployment"], result["build"]):
        return _held(receipt, "readback", "the public address does not serve exactly the published head and deployment", "succeeded")
    return None


# --- the page audit and the stored proof ---


def _page_stop(receipt: dict, step: str, detail: str, **more: object) -> Decision:
    return _stop("stopped_page_check", step, detail, _expected(receipt, "after"), _seen(receipt), **more)


_NO_IDENTITY = "the publisher's result is not established for this attempt, so its head, deployment and build cannot be checked: unverified"


def _row_evidence(row: dict, origin: str, identity: tuple | None, batch: dict, why: str = _NO_IDENTITY) -> dict:
    """What one page result shows, passing or not: why it cannot count, its failed categories and its report. No identity
    (the publisher's result is not established for the attempt) leaves the row unverified, never passing."""
    url = origin + row["page"]
    failed = {name: row["scores"].get(name) for name in CATEGORIES if row["scores"].get(name) != 1}
    report, missing, content = row["report"], row["report_missing"], row["content"]
    unknown = [name for name in _RESPONSE if row[name] is None]
    unseen = [name for name in _OBSERVED_ROW if row[name] is None]
    problems = [text for bad, text in (
        (row["outcome"] != "success", "the Lighthouse navigation did not succeed"),
        (bool(unknown), f"no response was observed: {', '.join(unknown)} unknown"),
        (bool(unseen), f"the commit, deployment or form factor was not observed: {', '.join(unseen)} unknown"),
        (not unknown and (row["requested_url"], row["final_url"], row["status"]) != (url, url, 200),
         "did not load at the requested address on its own route with status 200"),
        (row["measured"] is not None and row["measured"] != row["form_factor"], "was measured in another form factor than its label"),
        ((row["lighthouse"], row["browser"]) != (batch["lighthouse"], batch["browser"]), "ran on other versions than the batch pins"),
        (not _epoch(batch["start"]) <= _epoch(row["at"]) <= _epoch(batch["end"]), "ran outside the audit window"),
        (identity is None, why),
        (identity is not None and not unseen and ([row["head"]], row["deployment"], row["build"]) != identity,
         "is not of the published head and deployment"),
        (content["state"] == "unknown", "the content the route served was not observed"),
        (content["state"] != "unknown" and (content["state"] == "mismatch" or content["identity"] != row["page"]),
         "served content that is not the page's own"),
        (bool(failed), "is not 100 in every category"),
        (report is None and missing is None, "has neither a raw report nor the reason it has none"),
        (report is not None and missing is not None, "names a raw report and also a reason it has none"),
        (report is None and row["outcome"] == "success", "claims success without a raw report"),
    ) if bad]
    return {"attempt": row["attempt"], "page": row["page"], "form_factor": row["form_factor"], "outcome": row["outcome"],
            "requested_url": row["requested_url"], "source": row["source"], "at": row["at"],
            "lighthouse": row["lighthouse"], "browser": row["browser"],
            "response": {name: _known(row[name]) for name in _RESPONSE}, "observed": {name: _known(row[name]) for name in _OBSERVED_ROW},
            "report": report, "report_missing": missing, "content": {name: "unknown" if value is None else value for name, value in content.items()},
            "pass": not problems, "problems": problems, "failed": failed}


def _unverified_rows(receipt: dict, blocked: tuple[str, str]) -> dict:
    """Every page row kept with its report and raw failures but passing none, the prerequisite that failed named."""
    name, why = blocked
    audit = receipt["audit"]
    rows = [_row_evidence(row, receipt["target"]["origin"], None, audit["batch"], why) for row in audit["pages"]]
    late = name == _MOVE_AFTER_AUDIT
    verification = {"state": "unverified", "unknown": [] if late else ["move"], **({"conflicting": ["move"]} if late else {}), "problem": why}
    return {"rows": rows, "verification": verification, "prerequisite": name}


def _label_order(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: _LABELS.index(f"{row['page']} {row['form_factor']}"))


def _approval_ref(approval: dict) -> dict:
    return {"reference": approval["decision"], "version": approval["version"]}


def _review_ref(review: dict) -> dict:
    return {"delivery": review["delivery"]["reference"], "check": review["check"]["reference"],
            "verdicts": [each["reference"] for each in review["verdicts"]]}


def _change_ref(merge: dict) -> dict:
    return {"pull_request": merge["readback"]["pull_request"], "kind": merge["kind"], "tree": merge["tree"]}


def _audit_ref(audit: dict) -> dict:
    """The validated audit as it closed: its batch, both public readbacks and the closing live read, all kept whole."""
    batch = audit["batch"]
    return {"start": batch["start"], "end": batch["end"], "lighthouse": batch["lighthouse"], "browser": batch["browser"],
            "before": copy.deepcopy(audit["before"]), "after": copy.deepcopy(audit["after"]), "live": copy.deepcopy(audit["live"])}


def _closing(audit: dict) -> str:
    """When the audit closed: the later of its two closing observations, whichever order they were read in."""
    return max(audit["after"]["at"], audit["live"]["at"], key=_epoch)


def _proof(receipt: dict, target: dict) -> dict:
    """The original closed proof: the validated audit with its ten rows, the publisher's observed actor and the intent facts;
    a repeat or a history entry is judged against this alone."""
    audit, review, operation, entry = receipt["audit"], receipt["review"], receipt["operation"], _entry(receipt)
    result = operation["result"]
    return {
        "attempt": receipt["attempt"]["key"], "head": review["delivery"]["head"], "merge": receipt["attempt"]["merge"],
        "live": audit["live"]["head"], "served": audit["after"]["heads"][0], "deployment": result["deployment"],
        "build": result["build"], "operation": operation["operation"], "target": target["origin"], "actor": result["actor"],
        "approval": _approval_ref(receipt["approval"]), "review": _review_ref(review), "change": _change_ref(receipt["merge"]),
        "audit": _audit_ref(audit), "rows": copy.deepcopy(_label_order(audit["pages"])),
        "records": {name: copy.deepcopy(receipt[name]) for name in _PROTECTED}, "started_at": result["started"],
        "published_at": result["finished"], "verified_at": _closing(audit), "intent_at": entry["at"],
        "trigger": entry["trigger"], "scope": dict(entry["scope"]), "move": dict(entry["move"]),
        "authority": copy.deepcopy(entry["authority"]),
    }


def _g_pages(receipt: dict, target: dict) -> Decision | None:
    """Ten page results, one per page and form factor, each 100 in all four categories of the published build, counted only
    once the attempt log itself holds the move confirmation, dated no later than the audit start."""
    audit, result, merge = receipt["audit"], receipt["operation"]["result"], receipt["attempt"]["merge"]
    if audit is None:
        if _entry(receipt)["move"] is None:
            return _unrecorded_move(receipt, "after", "the publication is proven but the independent move confirmation is not recorded "
                                    "in the attempt's entry: record it before the page checks are run")
        return _go("await_page_results", "run_page_checks", "the publication is proven; run the ten page checks",
                   deployment=result["deployment"], build=result["build"], operation=receipt["operation"]["operation"])
    identity = ([merge], result["deployment"], result["build"])
    blocked = _move_prerequisite(receipt)
    if blocked is not None:
        name, why = blocked
        if name == _MOVE_AFTER_AUDIT:
            return _refuse("refused_ordering", "proof", why, **_unverified_rows(receipt, blocked))
        # a stop's unverified rows, verification and prerequisite come from the stop projection (_bound_evidence through _audit_rows)
        return _unrecorded_move(receipt, "after", f"{why}: record it, then ask again")
    rows, _ = _audit_rows(receipt, True)
    unavailable = [name for name in ("before", "after", "live") if audit[name] is None]
    markers = {f"{part}_public": "unknown" for part, name in (("opening", "before"), ("closing", "after")) if name in unavailable}

    def readback_stop(name: str) -> Decision | None:
        if audit[name] is None or (audit[name]["heads"], audit[name]["deployment"], audit[name]["build"]) == identity:
            return None
        return _page_stop(receipt, "audit", f"the {name} readback is not the published head and deployment", rows=rows,
                          deployment=result["deployment"], build=result["build"],
                          audit_readback={"boundary": name, "heads": list(audit[name]["heads"]),
                                          "deployment": audit[name]["deployment"], "build": audit[name]["build"]})
    for name in ("before", "after"):
        stop = readback_stop(name)
        if stop is not None:
            return stop
    if markers:
        return _lack(receipt, "audit", "the audit has no public readback at its opening or close: nothing verifies the served head",
                     "after", missing=[f"audit.{name}" for name in unavailable], rows=rows, **markers)
    live = audit["live"]
    if live is None:
        return _lack(receipt, "live", "the audit has no live ref observation at its close", "after", missing=["audit.live"], rows=rows)
    if live["head"] != merge:
        return _stale(receipt, "live", "live no longer shows the merge at the close of the audit", "after",
                      closing_live=live["head"], rows=rows)
    counts = Counter(f"{row['page']} {row['form_factor']}" for row in rows)
    reports = Counter(row["report"] for row in rows if row["report"] is not None)
    gaps = {label: counts[label] for label in _LABELS if counts[label] != 1}
    repeated = sorted(report for report, count in reports.items() if count > 1)
    failed = [row for row in rows if not row["pass"]]
    if gaps or repeated or failed:
        return _page_stop(
            receipt, "pages", f"{len(failed)} of {len(rows)} page results fail, {len(gaps)} are missing or duplicated, {len(repeated)} reports repeat",
            rows=rows, gaps=gaps, duplicated_reports=repeated, deployment=result["deployment"], build=result["build"],
        )
    proof = _proof(receipt, target)
    closed = _closed_proof(proof, _entry(receipt), receipt["attempt"], target)
    if closed:
        return _closed_stop(receipt, closed, rows=rows)
    return Decision(True, "verified", "the published head passed all ten page checks", action="store_proof", proof=proof)


def _closed_stop(receipt: dict, closed: tuple[str, str], **more: object) -> Decision:
    kind, text = closed
    if kind == "order":
        return _refuse("refused_ordering", "proof", text)
    return _lack(receipt, "proof", text, "after", conflicting=["proof"], **more)


# --- a verified attempt: its stored proof and current evidence ---


def _records_problem(proof: dict, entry: dict, attempt: dict, target: dict) -> str | None:
    """The protected records the proof retains pass the gates they passed at verification (one successful check and distinct verdict,
    delivery and check references on one reviewed head; the exact base, tree and merge relationships; the approval's pins), and the
    summary kept beside them is derived from them alone."""
    records = proof["records"]
    held = {name: None for name in _RECORDS} | {"request": "repeat", "target": target, "attempt": attempt, "log": [entry], **records}
    for gate in (_g_target, _g_review, _g_delivery, _g_merge, _g_approval, _g_pins):
        stopped = gate(held, target)
        if stopped is not None:
            return stopped.detail
    return _first((
        (proof["head"] != records["review"]["delivery"]["head"], "the stored proof's reviewed head is not the retained review's"),
        (proof["review"] != _review_ref(records["review"]), "the stored proof's review references are not the retained review's"),
        (proof["change"] != _change_ref(records["merge"]), "the stored proof's change is not the retained merge's"),
    ))


def _proof_problem(proof: dict, entry: dict, attempt: dict, target: dict) -> str | None:
    """Why the stored proof cannot be the complete original proof of this attempt, or None."""
    labels, verdicts = Counter(f"{row['page']} {row['form_factor']}" for row in proof["rows"]), proof["review"]["verdicts"]
    moved = _move_problem(proof["move"], entry, target)
    return _records_problem(proof, entry, attempt, target) or _first((
        ((proof["attempt"], proof["merge"], proof["operation"], proof["target"]) != (attempt["key"], attempt["merge"], entry["operation"], target["origin"]),
         "the stored proof is not this attempt's, operation's or production target's"),
        (not proof["merge"] == proof["live"] == proof["served"], "the stored proof does not show the merge live and served"),
        (proof["head"] == proof["merge"] or proof["merge"] in (entry["live"], entry["served"]),
         "the stored proof's reviewed head or approval baseline is the merge itself, which the initial gates refuse"),
        (len(proof["rows"]) != len(_LABELS) or any(labels[label] != 1 for label in _LABELS),
         "the stored proof does not hold exactly ten distinct page results"),
        (len({row["report"] for row in proof["rows"]}) != len(proof["rows"]), "the stored proof repeats one raw report"),
        (len(verdicts) != LENS_COUNT or len(set(verdicts)) != LENS_COUNT, "the stored proof lacks the distinct lens verdicts"),
        ((proof["approval"]["reference"], proof["approval"]["version"]) != (entry["approval"], entry["approval_version"]),
         "the stored proof's approval is not the recorded one"),
        (entry["issued"] != (["move_live"] if entry["trigger"] == "branch" else ["move_live", "publish"]),
         "the recorded intent did not issue exactly the steps of its trigger"),
        (entry["move"] != proof["move"], "the stored proof's move is not the confirmed move recorded in the attempt's entry"),
        (moved is not None, moved),
        ((proof["move"]["old"], proof["move"]["new"]) != (entry["live"], attempt["merge"]),
         "the stored proof's move is not the approved old head to the merge"),
        ((proof["intent_at"], proof["trigger"], proof["scope"]) != (entry["at"], entry["trigger"], entry["scope"]),
         "the stored proof's intent time, trigger or scope is not the recorded one"),
    ))


def _retained_problem(proof: dict, target: dict) -> str | None:
    """The evidence the proof keeps is the validated original: each retained observation is of this attempt and of the
    production ref or origin, both closings show the published identity, and every one of the ten rows passes the row check."""
    audit, merge = proof["audit"], proof["merge"]
    identity = ([merge], proof["deployment"], proof["build"])
    seen = [(f"audit.{name}", audit[name]) for name in ("before", "after", "live")]
    return _first((
        (any(record["attempt"] != proof["attempt"] for _, record in seen) or any(row["attempt"] != proof["attempt"] for row in proof["rows"]),
         "an observation kept in the stored proof is bound to another attempt"),
        (any(_source_problem(name, record, target) for name, record in seen),
         "an observation kept in the stored proof was made in another repository, ref or production origin"),
        (any((audit[name]["heads"], audit[name]["deployment"], audit[name]["build"]) != identity for name in ("before", "after")),
         "a closing readback kept in the stored proof is not the published head, deployment and build"),
        (audit["live"]["head"] != merge, "the closing live read kept in the stored proof is not the merge"),
        (any(not _row_evidence(row, target["origin"], identity, audit)["pass"] for row in proof["rows"]),
         "a page result kept in the stored proof does not pass the page check: it is not the validated original batch"),
    ))


def _stored_authority_problem(proof: dict, entry: dict, target: dict) -> str | None:
    """The proof's authority is the intent's pin, whole, and the publisher it observed is the one that pin authorised."""
    return _first((
        (proof["authority"] != entry["authority"], "the stored proof's authority is not the one the intent pinned"),
        (proof["actor"] != proof["authority"]["publish"]["actor"], "the stored proof's publisher actor is not the authorised one"),
    )) or _authority_problem(proof["authority"], proof["merge"], _scope(proof), target)


def _proof_in_order(proof: dict, by_branch: bool) -> bool:
    """The stored times run intent, ref change, (separate: its confirmation,) publication start and end, the opening readback, the audit,
    both closing observations in either order, and verified_at is the later of those two; a branch move's confirmation may be observed
    after its job began, but never before the change or after the audit began."""
    move, audit = proof["move"], proof["audit"]
    closing = sorted([audit["after"]["at"], audit["live"]["at"]], key=_epoch)
    chain = [proof["intent_at"], move["changed_at"]] + ([] if by_branch else [move["at"]]) + [
        proof["started_at"], proof["published_at"], audit["before"]["at"], audit["start"], audit["end"]] + closing
    times = [_epoch(each) for each in chain]
    records, floor = proof["records"], -1
    for tier in ([records["review"]["at"], records["delivery_approval"]["at"]], [records["merge"]["at"]], [records["approval"]["at"]], [proof["intent_at"]]):
        stamps = [_epoch(each) for each in tier]
        if min(stamps) < floor:
            return False
        floor = max(floor, *stamps)
    return (times == sorted(times) and _epoch(move["changed_at"]) <= _epoch(move["at"]) <= _epoch(audit["start"])
            and proof["verified_at"] == closing[-1])


def _closed_proof(proof: dict, entry: dict, attempt: dict, target: dict) -> tuple[str, str] | None:
    """The one closed-proof invariant, for verification, a repeat and every historical entry alike: ("proof", why) when the
    proof cannot be this attempt's complete validated original, ("order", why) when its times are out of sequence, else None."""
    problem = _proof_problem(proof, entry, attempt, target)
    if problem:
        return "proof", problem
    if not _proof_in_order(proof, entry["trigger"] == "branch"):
        return "order", "the stored proof's intent, move, publication, audit and verification times are out of order"
    problem = _retained_problem(proof, target) or _stored_authority_problem(proof, entry, target)
    return ("proof", problem) if problem else None


# A repeat is judged by the stored proof and fresh readbacks alone; any other record is refused, never half-compared.
_NOT_ON_REPEAT = ("approval", "review", "delivery_approval", "merge", "permission", "publish_permission", "fast_forward",
                  "publisher", "move", "audit")


def _g_repeat(receipt: dict, target: dict) -> Decision | None:
    """A verified attempt is repeated only against its complete, ordered stored proof and fresh evidence that production still shows it."""
    entry, attempt = _entry(receipt), receipt["attempt"]
    proof, merge = entry["proof"], attempt["merge"]
    closed = _closed_proof(proof, entry, attempt, target)
    if closed:
        return _closed_stop(receipt, closed)
    extra = [name for name in _NOT_ON_REPEAT if receipt[name] is not None]
    if extra:
        return _refuse("refused_unbound_input", "evidence_set", "a repeat is judged by the stored proof and fresh readbacks alone", conflicting=extra)
    floor = _ledger_end(receipt)
    old = [name for name in ("main", "live", "served", "operation") if _epoch(receipt[name]["at"]) <= floor]
    if old:
        later = floor > _epoch(proof["verified_at"])
        return _lack(receipt, old[0], "a later attempt of this target is known and this readback predates it: read again, the stored proof is historical"
                     if later else "a current readback is not newer than the stored proof", "after", missing=old)
    main, live, served, operation = receipt["main"], receipt["live"], receipt["served"], receipt["operation"]
    if (operation["account"], operation["environment"]) != _scope(proof):
        return _held(receipt, "operation", "the publisher observation is not in the production scope the proof was made in", operation["state"])
    if main["head"] != merge or live["head"] != merge:
        return _stale(receipt, "main" if main["head"] != merge else "live", "main or live no longer shows the verified merge", "after")
    if (served["heads"], served["deployment"], served["build"]) != ([merge], proof["deployment"], proof["build"]):
        return _stale(receipt, "served", "the public address no longer serves the verified deployment", "after")
    result = operation["result"]
    if operation["state"] != "succeeded" or result is None:
        return _held(receipt, "publication", "the publisher no longer reports this operation as succeeded", operation["state"])
    if None in result.values():
        return _held(receipt, "publication", "the publisher, asked again, leaves a fact of its result unknown: it cannot prove the publication still stands",
                     operation["state"])
    if not _epoch(result["started"]) <= _epoch(result["finished"]) <= _epoch(operation["at"]):
        return _held(receipt, "result", "the publisher's result times are out of order or later than its own observation", operation["state"])
    if (result["source_head"], result["deployment"], result["build"], result["target"]) != (merge, proof["deployment"], proof["build"], target["origin"]):
        return _held(receipt, "result", "the publisher's result is not the verified one for the production target", operation["state"])
    if (result["started"], result["finished"]) != (proof["started_at"], proof["published_at"]):
        return _held(receipt, "result", "the publisher's publication times are not the stored ones", operation["state"])
    if result["actor"] != proof["actor"]:
        return _held(receipt, "result", "the publisher's actor is not the one originally observed for this operation", operation["state"])
    return Decision(True, "already_verified", "this attempt is verified and production still shows it", proof=copy.deepcopy(proof))


# The gates of each request, in order; the first that decides ends the check.
_COMMON = (_g_target, _g_sources, _g_log, _g_presence, _g_times)
_APPROVED = (_g_review, _g_delivery, _g_merge, _g_approval)
_PIPELINES: dict[str, tuple] = {
    "new": _COMMON + _APPROVED + (_g_publisher, _g_main, _g_authority, _g_new),
    "reconcile": _COMMON + _APPROVED + (
        _g_pins, _g_publisher, _g_transition, _g_moves, _g_operation, _g_live, _g_publication, _g_readback, _g_pages),
    "repeat": (_g_target, _g_sources, _g_log, _g_presence, _g_repeat),
}
