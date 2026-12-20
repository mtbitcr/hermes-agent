"""Hourly check of the owner write routes, run by one script-only cron job per serving profile.

``python -m hermes_cli.owner_write_watch <page check path>``

Each run sends this profile's fixed table of harmless requests to the local API server listener,
under the same ``/p/<profile>`` prefix the owner app uses and with this profile's own
API_SERVER_KEY. Every request names something that does not exist, so a healthy route answers
"not found" or "not valid" and nothing changes; only the exact healthy status and code passes, and
a refusal (401, 403, 404 owner_workspace_not_enabled, 503) fails. The default profile's job also
runs the page check and asks the deployed route policy whether each Automations, Connections and
Models route the owner app calls is still registered for its key (indirect signals: those keys stay
with the owner app, and no request is sent to those routes).

That job also reads each kanban board database read-only and, for the head of each waiting delivery
published 6 hours ago or more, asks GitHub (one read-only ``read_checks`` request, at most 20 in a run)
whether the head has a workflow run: a head with no run fails the pull_request_runs item, and anything
that cannot be read keeps the item's last known state.

That job, when the scheduler runs it with its own job id, also checks the Claude organization sign-in
(owner decision 238(b)): one ``Reply OK.`` request on the OAuth sign-in the raphael-claude-worker
role's own runtime selects, read-only, 15 s in all. Only the exact structured refusal (403
permission_error, oauth_not_allowed_for_organization) reads refused and only a complete reply reads
ok; anything else keeps the last known state and prints nothing. One sentence follows the first
refusal and one the first sign-in after it, on its own line after any other message.

Printed output is the job's message: nothing while the state stays the same, one alert when checks
start to fail, one update when the failing set changes, one recovery message. A message whose
delivery failed prints again hourly when HERMES_CRON_JOB_ID gives the job's own id; without it
nothing prints twice, and the first alert says that the hourly repeat is off. Exit 0 whenever the
checks ran; non-zero only when they could not run (no key, unreadable state file, page check
missing, listener address unknown). The key is only ever the request's bearer: never printed,
logged or written.
"""

from __future__ import annotations

import contextvars
import copy
import json
import os
import platform
import re
import selectors
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from hermes_constants import get_hermes_home

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"
OK, FAILING = "ok", "failing"
STATE_FILE = "owner_write_watch_state.json"
REPORT_FILE = "owner_write_watch_report.json"
LAST_FAILURE_FILE = "owner_write_watch_last_failure.json"
GAP = timedelta(hours=2)
# A failed announcement prints again at most once an hour; the margin absorbs scheduler jitter.
REPEAT_AFTER = timedelta(minutes=50)
# Added to the first alert when the job runs without its own job id.
REPEAT_OFF = "The hourly repeat is off: if this alert is not delivered, it is not sent again."
REQUEST_TIMEOUT_SECONDS = 30.0
PAGE_CHECK_TIMEOUT_SECONDS = 600
PAGE_CHECK_RETRY_WAIT_SECONDS = 30
PAGE_CHECK_RETRY_MIN_SECONDS = 120
PAGE_CHECK_OUTPUT_BYTES = 16000
PAGE_CHECK_LINES = 20
PAGE_CHECK_STOP_SECONDS = 10  # whole-tree mode: the longest wait for the supervisor's confirmed end of the tree
# A page check line is kept only in the fixed form: FAIL <words> or the count line, 200 characters at most.
_PAGE_LINE = re.compile(r"(?=.{1,200}\Z)(FAIL [A-Za-z0-9 :_()-]*|page check failed: [0-9]+ failure\(s\))")
# The dashboard serving Connections and Models runs as the default profile; one job runs the
# indirect signals so a failure there alerts once, not once per profile.
INDIRECT_PROFILE = "default"
# The API server's DEFAULT_PORT and DEFAULT_HOST (gateway/platforms/api_server.py; a test keeps them
# equal): the port when the root listener section gives none, and the address every request goes to.
DEFAULT_PORT = 8642
DEFAULT_HOST = "127.0.0.1"
# The Claude sign-in check: its state entry, the role whose sign-in it uses, its one request and the
# deadline of the whole check, the credential selection included.
CLAUDE_LOGIN = "claude_org_login"
REFUSED = "refused"
CLAUDE_ROLE = "raphael-claude-worker"
CLAUDE_MODEL = "claude-haiku-5-5"
CLAUDE_PROMPT = "Reply OK."
CLAUDE_MAX_TOKENS = 8
CLAUDE_LOGIN_SECONDS = 15.0
# The credential pool refreshes an Anthropic grant this close to its recorded expiry.
_CLAUDE_REFRESH_MARGIN_MS = 120_000
CLAUDE_REFUSED_TEXT = "The Claude organization is refusing Raphael's sign-in, so please check the payment."
CLAUDE_RECOVERED_TEXT = "Raphael can sign in to Claude again."
_CLAUDE_TEXTS = {REFUSED: CLAUDE_REFUSED_TEXT, OK: CLAUDE_RECOVERED_TEXT}


class Inconclusive(Exception):
    """No verdict from this answer (a timeout); the check keeps its previous state."""


class StateUnreadable(Exception):
    pass


class ListenerUnknown(Exception):
    """The listener is not in the one shape this check supports; the message names the shape."""


@dataclass(frozen=True)
class Probe:
    name: str
    label: str
    method: str
    path: str
    body: Optional[Dict[str, Any]]  # None sends no payload at all: an empty body
    status: int
    code: Optional[str] = None
    # The platform sends no code with these 400s, so the exact message is compared instead.
    message: Optional[str] = None
    busy_is_inconclusive: bool = False


@dataclass(frozen=True)
class Signal:
    group: str
    method: str
    path: str
    scope: str


@dataclass(frozen=True)
class Result:
    name: str
    label: str
    outcome: str
    detail: str = ""
    method: str = ""
    path: str = ""
    status: Optional[int] = None
    code: Optional[str] = None
    at: str = ""
    page_lines: Optional[Dict[str, Any]] = None
    page_tries: Optional[List[Dict[str, Any]]] = None


@dataclass(frozen=True)
class Outcome:
    code: int
    kind: Optional[str] = None
    text: str = ""


_ZEROS = "0" * 32
_DECISION = f"decision_{_ZEROS}"
_CONVERSATION = f"/v1/responses/conversations/raphael-owner-{_ZEROS}"
_PLANNER = "/p/raphael-planner"

# Paths and prefixes as the owner app's conversation client builds them (main 7419773d).
PROBES: Dict[str, tuple] = {
    "default": (
        Probe("decisions", "Decisions accept, reject and defer (route 1)", "POST",
              f"/p/default/v1/owner-workspace/decisions/{_DECISION}/defer", {"reason": "hourly check"},
              404, "decision_not_found"),
        Probe("runs", "Starting owner runs: commit, lifecycle, removal, retry (routes 4, 6, 7, 8)", "POST",
              "/p/default/v1/runs", {"owner_lifecycle_authority": "hourly-check"},
              400, message="Invalid owner-workspace authority"),
        Probe("run_approval", "Run approvals (routes 5 to 8)", "POST",
              "/p/default/v1/runs/run_hourlycheck0000/approval", {}, 404, "run_not_found"),
        Probe("release_accept", "Accepting a release", "POST",
              "/p/default/v1/owner-workspace/release/0/accept", {}, 400, "invalid_argument"),
        Probe("release_defer", "Putting off a release", "POST",
              "/p/default/v1/owner-workspace/release/0/defer", {}, 400, "invalid_argument"),
        Probe("release_start", "Starting a release", "POST",
              "/p/default/v1/owner-workspace/release/0/start", {}, 400, "invalid_argument"),
        Probe("repository_check", "Checking a repository before it is connected", "POST",
              "/p/default/v1/owner-workspace/projects/0/repository/check", {}, 400, "invalid_argument"),
        Probe("repository_connect", "Connecting a repository to a project", "POST",
              "/p/default/v1/owner-workspace/projects/0/repository/connect", {}, 400, "invalid_argument"),
        Probe("input_upload", "Giving a waiting card the file it asks for", "POST",
              f"/p/default/v1/owner-workspace/decisions/{_DECISION}/inputs/1", None, 404, "decision_not_found"),
    ),
    "raphael-planner": (
        Probe("planner_turn", "Conversation and automation planning (routes 2, 3)", "POST",
              f"{_PLANNER}/v1/responses", {}, 400, message="Missing 'input' field",
              busy_is_inconclusive=True),
        Probe("conversation_close", "Closing a conversation (route 9)", "POST",
              f"{_PLANNER}{_CONVERSATION}/authority", {}, 400,
              message="Invalid owner proposal authority request"),
        # Start over is the authority call with the action close (applyConversationAuthority, from
        # closeConversation), not a DELETE: without its response id it is refused before any lookup.
        Probe("conversation_history", "Clearing conversation history: Start over (route 12)", "POST",
              f"{_PLANNER}{_CONVERSATION}/authority", {"action": "close"}, 400,
              message="Invalid owner proposal authority request"),
        Probe("conversation_recovery", "Conversation recovery (route 10)", "POST",
              f"{_PLANNER}{_CONVERSATION}/recovery", {}, 400,
              message="Invalid owner recovery acknowledgement"),
        Probe("conversation_receipt", "Marking a proposal used (route 11)", "POST",
              f"{_PLANNER}{_CONVERSATION}/consume", {}, 400,
              message="Invalid owner proposal consumption request"),
    ),
}

_AUTOMATIONS_SCOPE = "cron.automations.manage"
_CONNECTIONS_SCOPE = "mcp.connections.manage"
_MODELS_SCOPE = "models.manage"
_JOB = "0" * 12
_ROLES = ("default", "raphael-planner", "raphael-business", "raphael-designer",
          "raphael-claude-worker", "raphael-builder", "raphael-verifier")

# Each method and path the owner app's Automations, Connections and Models clients send (main 7419773d).
SIGNALS = tuple(
    [Signal("automations", method, path, _AUTOMATIONS_SCOPE) for method, path in (
        ("GET", "/api/cron/jobs"),
        ("GET", "/api/cron/executions"),
        ("POST", "/api/cron/jobs"),
        ("POST", f"/api/cron/jobs/{_JOB}/pause"),
        ("POST", f"/api/cron/jobs/{_JOB}/resume"),
        ("POST", f"/api/cron/executions/{_ZEROS}/resend"),
    )]
    + [Signal("connections", method, path, _CONNECTIONS_SCOPE) for method, path in (
        ("GET", "/api/mcp/catalog"),
        ("GET", "/api/mcp/servers"),
        ("POST", "/api/mcp/catalog/install"),
        ("PUT", "/api/mcp/servers/claude-design/enabled"),
        ("POST", "/api/mcp/servers/claude-design/auth"),
        ("DELETE", "/api/mcp/servers/claude-design"),
        ("POST", f"/api/mcp/oauth/flows/{_ZEROS}/submit"),
        ("GET", f"/api/mcp/oauth/flows/{_ZEROS}"),
        ("GET", "/api/mcp/oauth/callback/claude-design"),
    )]
    + [Signal("models", method, path, _MODELS_SCOPE) for method, path in (
        ("GET", "/api/providers/oauth"),
        ("GET", "/api/model/options"),
        ("GET", "/api/model/info"),
        ("POST", "/api/providers/oauth/anthropic/start"),
        ("POST", "/api/providers/oauth/openai-codex/start"),
        ("POST", "/api/providers/oauth/anthropic/submit"),
        ("GET", f"/api/providers/oauth/openai-codex/poll/{_ZEROS}"),
        ("DELETE", "/api/providers/oauth/anthropic"),
        ("DELETE", "/api/providers/oauth/openai-codex"),
        ("POST", "/api/profiles/model-batch"),
        *(("PUT", f"/api/profiles/{role}/model") for role in _ROLES),
    )]
)
_WIRING = (
    ("automations", "Automations permission wiring (routes 13 to 15)"),
    ("connections", "Connections permission wiring (route 16)"),
    ("models", "Models permission wiring (route 17)"),
)
_PAGE_CHECK = "page_check"
_PAGE_CHECK_LABEL = "Page check of the Automations, Connections and Models pages (routes 13 to 17)"
_JOURNEYS = "journeys"
_JOURNEYS_LABEL = "Owner journeys run"
# RUN_MAX_SECONDS in scripts/journeys/start.sh (2,700 seconds, the user manager's time limit) plus 10 minutes.
JOURNEYS_STUCK_AFTER = timedelta(minutes=130)
_JOURNEYS_LINE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)")
_JOURNEYS_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_PULL_REQUEST_RUNS = "pull_request_runs"
_PULL_REQUEST_RUNS_LABEL = "Checks of waiting pull requests"
# A waiting delivery's head with no workflow run for this long fails the item; at most this many
# heads are read in one run, and at most this many pull requests are named.
_PULL_REQUEST_RUNS_AFTER = timedelta(hours=6)
_PULL_REQUEST_RUNS_READS = 20
_PULL_REQUEST_RUNS_NAMED = 5
_PULL_REQUEST_HEAD = re.compile(r"[0-9a-f]{40}")
_PULL_REQUEST_RUNS_HINT = "GitHub may have turned off this repository's workflows"
# The fixed details of an item without a verdict: never a response body, an error text or a path.
_PULL_REQUEST_BOARD_UNREAD = "a board database could not be read"
_PULL_REQUEST_RUNS_UNREAD = "the workflow runs of a waiting pull request could not be read"
_PULL_REQUEST_INCOMPLETE = "the check of waiting pull requests could not be completed"
_DELIVERY_COLUMNS = {"source_task_id", "pull_request_number", "pull_request_head", "pull_request_state"}


def state_path() -> Path:
    return get_hermes_home() / STATE_FILE


def report_path() -> Path:
    return get_hermes_home() / REPORT_FILE


def last_failure_path() -> Path:
    return report_path().with_name(LAST_FAILURE_FILE)


def format_time(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def format_duration(length: timedelta) -> str:
    days, minutes = divmod(max(0, int(length.total_seconds() // 60)), 1440)
    hours, minutes = divmod(minutes, 60)
    parts = [f"{days} d"] if days else []
    if hours:
        parts.append(f"{hours} h")
    if minutes or not parts:
        parts.append(f"{minutes} min")
    return " ".join(parts)


def classify(probe: Probe, status: Optional[int], payload: Any) -> str:
    """PASS only for the probe's exact healthy status and code (and message where it has no code)."""
    if status == 429 and probe.busy_is_inconclusive:
        return UNKNOWN
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict) or status != probe.status or error.get("code") != probe.code:
        return FAIL
    if probe.message is not None and error.get("message") != probe.message:
        return FAIL
    return PASS


def run(
    page_check: str,
    *,
    profile: Optional[str] = None,
    base: Optional[str] = None,
    send: Optional[Callable[..., Any]] = None,
    run_page_check: Optional[Callable[[str], Any]] = None,
    read_key: Optional[Callable[[], Optional[str]]] = None,
    delivery_state: Optional[Callable[[Dict[str, Any]], str]] = None,
    route_policy: Optional[Callable[[str, str], Any]] = None,
    now: Optional[Callable[[], datetime]] = None,
    job_id: Optional[str] = None,
    claude_login: Optional[Callable[[], str]] = None,
    transport: Optional[Callable[[str], Any]] = None,
) -> Outcome:
    """One hourly run. Every argument after ``page_check`` defaults to the production one.
    ``job_id`` is the watch job's own cron job id, which main() reads from HERMES_CRON_JOB_ID:
    without it no delivery can be read, so every announcement reads unknown and never prints again.
    ``claude_login`` is the Claude sign-in check (``refused``, ``ok`` or ``unknown``); only the
    default profile's run with its job id calls it, and any other run keeps the stored entry.
    ``transport`` is the pull request runs check's GitHub access: a factory from a repository to the
    transport that reads that repository's workflow runs (``GitHubTransport("read_checks", repository)``)."""
    clock = now or (lambda: datetime.now(timezone.utc))
    if profile is None:
        from hermes_cli.profiles import get_active_profile_name
        profile = get_active_profile_name()
    probes = PROBES.get(profile)
    if probes is None:
        return _cannot_run(f"no owner write checks are defined for profile {profile!r}")
    indirect = profile == INDIRECT_PROFILE
    if indirect and not Path(page_check).is_file():
        return _cannot_run(f"page check missing: {page_check}")
    try:
        previous = _read_state(state_path())
    except StateUnreadable as exc:
        return _cannot_run(f"state file unreadable ({exc}): {state_path()}")
    key = (read_key or _own_profile_key)()
    if not key:
        return _cannot_run("no usable API_SERVER_KEY in this profile's own .env; nothing was sent")
    try:
        base = base or _listener_base()
    except ListenerUnknown as exc:
        return _cannot_run(f"listener address unknown: {exc}")
    except Exception as exc:
        return _cannot_run(f"listener address unknown: root configuration unreadable ({type(exc).__name__})")

    moment = clock()
    results = [_probe(probe, base, key, send or _http_send, clock) for probe in probes]
    if indirect:
        results.append(_page_check(page_check, run_page_check, clock))
        results.extend(_wiring(route_policy or _deployed_route_policy, clock))
        results.append(_journeys(moment, clock))
        results.append(_pull_request_runs(moment, clock, transport))
    reader = delivery_state or (lambda announced: _previous_delivery(announced, job_id))
    state, kind, text = _decide(previous, results, moment, profile, reader)
    # The sign-in check is no check of the failing set: its sentence goes on its own last line and
    # leaves the watch's own text, kind and state as they are.
    claude = _claude_verdict(claude_login or _claude_login) if indirect and job_id else None
    entry, claude_text = _decide_claude(previous, claude, moment, reader)
    if entry is not None:
        state[CLAUDE_LOGIN] = entry
    if claude_text:
        text = f"{text}\n{claude_text}" if text else claude_text
    try:
        report = {"profile": profile, "run_at": moment.isoformat(), "state": state["state"],
                  "checks": [{k: v for k, v in asdict(result).items() if k not in ("page_lines", "page_tries") or v is not None}
                             for result in results]}
        if claude is not None:
            report[CLAUDE_LOGIN] = claude
        _write(report_path(), report)
        _write(state_path(), state)
    except OSError as exc:
        print(f"owner write watch: state not saved: {type(exc).__name__}", file=sys.stderr)
        return Outcome(1, kind, text)
    if any(result.outcome == FAIL or any(t["outcome"] == FAIL for t in result.page_tries or ()) for result in results):
        try:
            _write(last_failure_path(), report)
        except OSError as exc:
            print(f"owner write watch: last failure report not saved: {type(exc).__name__}", file=sys.stderr)
    return Outcome(0, kind, text)


def _cannot_run(reason: str) -> Outcome:
    print(f"owner write watch: checks not run: {reason}", file=sys.stderr)
    return Outcome(1)


def _probe(probe: Probe, base: str, key: str, send: Callable[..., Any], clock) -> Result:
    fields = dict(name=probe.name, label=probe.label, method=probe.method, path=probe.path)
    try:
        status, payload = send(probe.method, base + probe.path, probe.body, key)
    except Inconclusive:
        return Result(outcome=UNKNOWN, detail="no answer in time", at=clock().isoformat(), **fields)
    except Exception:
        return Result(outcome=FAIL, detail="no answer", at=clock().isoformat(), **fields)
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) and isinstance(error.get("code"), str) else None
    outcome = classify(probe, status, payload)
    detail = f"answered {status} {code}" if code else f"answered {status}"
    return Result(outcome=outcome, detail=detail, status=status, code=code, at=clock().isoformat(), **fields)


class _RetryDeadline(float):
    """The shared deadline as the second try gets it: each launch of its script needs PAGE_CHECK_RETRY_MIN_SECONDS left."""


def _page_check(path: str, run_page_check: Optional[Callable[[str], Any]], clock) -> Result:
    deadline = time.monotonic() + PAGE_CHECK_TIMEOUT_SECONDS  # one absolute limit for both tries and their waits

    def attempt(limit):
        outcome = run_page_check(path) if run_page_check else _run_page_check(path, limit)
        if outcome is None and not run_page_check:  # no launch was allowed
            return None
        outcome, page_lines = outcome if isinstance(outcome, tuple) else (outcome, None)
        return outcome if outcome in (PASS, FAIL, UNKNOWN) else FAIL, page_lines

    tries = [attempt(deadline)]
    if tries[0][0] == FAIL and deadline - time.monotonic() - PAGE_CHECK_RETRY_WAIT_SECONDS >= PAGE_CHECK_RETRY_MIN_SECONDS:
        time.sleep(PAGE_CHECK_RETRY_WAIT_SECONDS)
        if deadline - time.monotonic() >= PAGE_CHECK_RETRY_MIN_SECONDS:  # the sleep may have woken late
            second = attempt(_RetryDeadline(deadline))
            if second:
                tries.append(second)
    outcome, page_lines = tries[-1]
    return Result(_PAGE_CHECK, _PAGE_CHECK_LABEL, outcome, detail="did not pass", method="run", path=path,
                  at=clock().isoformat(), page_lines=page_lines,
                  page_tries=[{"outcome": o, "page_lines": lines} for o, lines in tries])


def _journeys(moment: datetime, clock) -> Result:
    outcome, detail = _journeys_verdict(moment)
    return Result(_JOURNEYS, _JOURNEYS_LABEL, outcome, detail=detail, method="read", at=clock().isoformat())


def _journeys_verdict(moment: datetime):
    """``(outcome, detail)`` for journeys/result: a "started" result older than the stuck limit failed."""
    try:
        text = (get_hermes_home() / "journeys" / "result").read_text(encoding="utf-8")
    except FileNotFoundError:
        return PASS, ""
    except (OSError, UnicodeDecodeError):
        return UNKNOWN, "result file unreadable"
    fields = {}
    for line in text.splitlines():
        pair = _JOURNEYS_LINE.fullmatch(line)
        if not pair:
            return UNKNOWN, "result file not in NAME=value lines"
        fields[pair.group(1)] = pair.group(2)
    result = fields.get("result")
    if result not in ("passed", "failed", "started") or not _JOURNEYS_TIME.fullmatch(fields.get("started", "")):
        return UNKNOWN, "result file not understood"
    try:
        started = datetime.strptime(fields["started"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return UNKNOWN, "result file not understood"
    if result != "started":
        return PASS, ""
    if moment - started > JOURNEYS_STUCK_AFTER:
        return FAIL, f"stuck since {format_time(started)}; the time limit ended it"
    return PASS, ""


def _wiring(route_policy: Callable[[str, str], Any], clock) -> List[Result]:
    results = []
    for group, label in _WIRING:
        signals = [signal for signal in SIGNALS if signal.group == group]
        try:
            missing = [f"{s.method} {s.path}" for s in signals
                       if getattr(route_policy(s.method, s.path), "required_scope", None) != s.scope]
            detail = "not registered for the owner app's key: " + ", ".join(missing)
        except Exception as exc:
            missing, detail = [group], f"route policy unreadable: {type(exc).__name__}"
        results.append(Result(group, label, FAIL if missing else PASS, detail=detail if missing else "",
                              method="policy", at=clock().isoformat()))
    return results


def _pull_request_runs(moment: datetime, clock, transport: Optional[Callable[[str], Any]]) -> Result:
    try:
        outcome, detail = _pull_request_runs_verdict(moment, transport or _github_transport)
    except Exception:
        outcome, detail = UNKNOWN, _PULL_REQUEST_INCOMPLETE
    return Result(_PULL_REQUEST_RUNS, _PULL_REQUEST_RUNS_LABEL, outcome, detail=detail, method="read",
                  at=clock().isoformat())


def _pull_request_runs_verdict(moment: datetime, transport: Callable[[str], Any]):
    """``(outcome, detail)``: FAIL when the head of a waiting delivery published 6 hours ago or more has no
    workflow run on GitHub. Without such a head, UNKNOWN when a board or a read failed, else PASS."""
    from hermes_cli import kanban_db as kb, kanban_delivery

    finished = (kanban_delivery._MERGED, kanban_delivery._UPDATED, kanban_delivery._REPLACED,
                "returned_for_changes", kanban_delivery._CLOSED_OUTSIDE)
    old, board_unread = [], False
    try:
        slugs = [board["slug"] for board in kb.list_boards()]
    except Exception:
        slugs, board_unread = [], True
    for slug in slugs:
        try:
            # Never kanban_db_path(): a worker's HERMES_KANBAN_DB pins every board to the worker's own file.
            path = (kb.kanban_home() if slug == kb.DEFAULT_BOARD else kb.board_dir(slug)) / "kanban.db"
            rows, unreadable = _old_waiting_rows(path, finished, moment)
        except Exception:
            board_unread = True
            continue
        old.extend(rows)
        board_unread = board_unread or unreadable
    old.sort(key=lambda row: (-row[0], row[1]))  # oldest first, then by number; a tie keeps the board's order
    transports, has_run, runs_unread = {}, {}, False
    for _, _, pr_head, repository in old:
        key = (repository, pr_head)
        if key not in has_run and len(has_run) < _PULL_REQUEST_RUNS_READS:
            has_run[key] = _head_has_run(transport, transports, repository, pr_head)
            runs_unread = runs_unread or has_run[key] is None
    missing = [row for row in old if has_run.get((row[3], row[2])) is False]
    if missing:
        clauses = [f"pull request {number} has had no workflow run for {age // 3600} h"
                   for age, number, _, _ in missing[:_PULL_REQUEST_RUNS_NAMED]]
        if len(missing) > _PULL_REQUEST_RUNS_NAMED:
            clauses.append(f"and {len(missing) - _PULL_REQUEST_RUNS_NAMED} more")
        return FAIL, "; ".join([*clauses, _PULL_REQUEST_RUNS_HINT])
    if board_unread:
        return UNKNOWN, _PULL_REQUEST_BOARD_UNREAD
    return (UNKNOWN, _PULL_REQUEST_RUNS_UNREAD) if runs_unread else (PASS, "")


def _old_waiting_rows(path: Path, finished: tuple, moment: datetime):
    """``(rows, unreadable)`` of one board file: each waiting delivery whose head was published 6 hours ago or
    more as ``(age in seconds, pull request number, head, repository)``, and whether a waiting row's events
    could not be read. A file that is not there, a board with no deliveries table or one from before the pull
    request columns has no waiting row; any other failure to read the board raises."""
    try:
        path.stat()
    except FileNotFoundError:
        return [], False
    now, rows, unreadable = int(moment.timestamp()), [], False
    with closing(_read_only(path)) as conn:
        if not _DELIVERY_COLUMNS <= {column[1] for column in conn.execute("PRAGMA table_info(kanban_deliveries)")}:
            return [], False
        deliveries = conn.execute("SELECT source_task_id, pull_request_number, pull_request_head, "
                                  "pull_request_state FROM kanban_deliveries ORDER BY id").fetchall()
        for task, number, pr_head, state in deliveries:
            if type(number) is not int or number < 1 or not isinstance(pr_head, str) or not pr_head \
                    or state in finished:
                continue
            try:
                published = _publication(conn, task, number, pr_head)
            except ValueError:
                unreadable = True
                continue
            if published is not None and now - published[0] >= _PULL_REQUEST_RUNS_AFTER.total_seconds():
                rows.append((now - published[0], number, pr_head, published[1]))
    return rows, unreadable


def _publication(conn: sqlite3.Connection, task: Any, number: int, pr_head: str):
    """``(time, repository)`` of a waiting row from its source card's ``delivery_published`` events, read
    newest first: the time of the newest event that names ``pr_head``, the repository of the newest that also
    names ``number`` (the delivery code's receipt). None when no event names the head. ValueError when an
    event on the way, or the one that decides, cannot be read; an older event is never reached."""
    stamp = None
    cursor = conn.execute("SELECT payload, created_at FROM task_events "
                          "WHERE task_id = ? AND kind = 'delivery_published' ORDER BY id DESC", (task,))
    try:
        for payload, created_at in cursor:
            if payload is None:
                continue
            if not isinstance(payload, str):
                raise ValueError("event payload")
            event = json.loads(payload)
            if not isinstance(event, dict) or event.get("head") != pr_head:
                continue
            if stamp is None:
                if type(created_at) is not int:
                    raise ValueError("event time")
                stamp = created_at
            if type(event.get("pull_request_number")) is int and event["pull_request_number"] == number:
                repository = event.get("repository")
                if not isinstance(repository, str) or not repository:
                    raise ValueError("receipt repository")
                return stamp, repository
    finally:
        cursor.close()
    if stamp is not None:
        raise ValueError("receipt")
    return None


def _head_has_run(transport: Callable[[str], Any], transports: Dict[str, Any], repository: str,
                  pr_head: str) -> Optional[bool]:
    """Whether GitHub lists a workflow run of ``pr_head`` in ``repository``: one GET of the runs listing, first
    page, whose ``total_count`` says it. None when that cannot be read, whatever the reason (the reasons are
    not told apart); the transport of a repository is made once for the run."""
    if not _PULL_REQUEST_HEAD.fullmatch(pr_head):
        return None
    if repository not in transports:
        try:
            transports[repository] = transport(repository)
        except Exception:
            transports[repository] = None
    if transports[repository] is None:
        return None
    try:
        reply = transports[repository].request("GET", f"/repos/{repository}/actions/runs",
                                               query={"head_sha": pr_head})
    except Exception:
        return None
    data = reply.get("data") if isinstance(reply, dict) and reply.get("status") == 200 else None
    total = data.get("total_count") if isinstance(data, dict) else None
    if type(total) is not int or total < 0 or not isinstance(data.get("workflow_runs"), list):
        return None
    return total > 0


def _github_transport(repository: str):
    from hermes_cli import kanban_delivery_github as github

    return github.GitHubTransport("read_checks", repository)


def _decide(previous, results, moment, profile, delivery_state):
    """Compare with the stored state: ``(new state, message kind, message text)``."""
    labels = {result.name: result.label for result in results}
    inconclusive = {result.name for result in results if result.outcome == UNKNOWN}
    before = previous["state"] if previous else UNKNOWN
    failed_before = set(previous["failing"]) if previous else set()
    # A check without a verdict keeps its previous state: no update or recovery on a guess.
    failing = {r.name for r in results if r.outcome == FAIL} | (failed_before & inconclusive)
    if failing:
        state = FAILING
    elif inconclusive and before == UNKNOWN:
        state = UNKNOWN
    else:
        state = OK
    since = _moment(previous.get("since")) if previous else None
    announced = previous.get("announced") if previous else None
    kind, text = None, ""
    if state == FAILING and before != FAILING:
        kind, since = "alert", moment
        text = f"Owner actions check: {len(failing)} failing since {format_time(moment)}.\n"
        text += _failing_lines(results, failing)
    elif state == FAILING and failing != failed_before:
        kind = "update"
        text = f"Owner actions check update: {len(failing)} failing (since {format_time(since or moment)}).\n"
        text += _failing_lines(results, failing)
        fixed = sorted(failed_before - failing)
        if fixed:
            text += "\nFixed: " + "; ".join(labels.get(name, name) for name in fixed)
    elif state == OK and before == FAILING:
        kind = "recovery"
        began = since or moment
        text = (f"Owner actions check: all checks pass again. The failure lasted "
                f"{format_duration(moment - began)} ({format_time(began)} to {format_time(moment)}).")
    elif state == OK and before == UNKNOWN:
        kind = "active"
        text = (f"Owner actions hourly check is now active for profile {profile}: all {len(results)} checks "
                "pass. One message follows when a check fails and one when it is fixed.")
    if state != FAILING:
        since = None
    if kind:
        announced = {"text": text, "at": moment.isoformat()}
    elif announced and not announced.get("settled") and state == before and _repeat_due(announced, moment):
        # Owner decision 2: a failed announcement prints again, at most hourly while it stays
        # failed; once delivered or unknown it is settled and never prints again.
        if delivery_state(announced) == "failed":
            kind, text = "repeat", announced["text"]
            announced = {"text": text, "at": moment.isoformat()}
        else:
            announced = dict(announced, settled=True)
    last_run = _moment(previous.get("last_run")) if previous else None
    if last_run is not None and moment - last_run > GAP:
        gap = f"Checks stopped after {format_time(last_run)} and resumed at {format_time(moment)}."
        text = f"{text}\n{gap}" if text else gap
    return {
        "version": 1,
        "profile": profile,
        "state": state,
        "failing": sorted(failing),
        "since": since.isoformat() if since else None,
        "last_run": moment.isoformat(),
        "announced": announced,
    }, kind, text


def _failing_lines(results: List[Result], failing: set) -> str:
    lines = []
    for result in results:
        if result.name in failing:
            detail = result.detail if result.outcome == FAIL else "no clear answer this run"
            lines.append(f"- {result.label}: {detail}")
    return "\n".join(lines)


def _decide_claude(previous, verdict, moment, delivery_state):
    """The Claude sign-in entry and its sentence: ``(entry, text)``. Only refused or ok is a verdict;
    without one the entry stays as stored and nothing prints. A state file without the entry knows no
    refusal, so a first ok prints nothing. The entry has its own announcement, repeated by the same
    rule as the watch's own: on a later run in the same state, after a send read as failed."""
    entry = previous.get(CLAUDE_LOGIN) if previous else None
    if verdict not in _CLAUDE_TEXTS:
        return entry, ""
    before = entry["state"] if entry else OK
    announced = entry["announced"] if entry else None
    sentence, text = _CLAUDE_TEXTS[verdict], ""
    if verdict != before:
        text, announced = sentence, {"text": sentence, "at": moment.isoformat()}
    elif announced and not announced.get("settled") and announced["text"] == sentence \
            and _repeat_due(announced, moment):
        if delivery_state(announced) == "failed":
            text, announced = sentence, {"text": sentence, "at": moment.isoformat()}
        else:
            announced = dict(announced, settled=True)
    return {"state": verdict, "announced": announced}, text


def _repeat_due(announced: Dict[str, Any], moment: datetime) -> bool:
    at = _moment(announced.get("at"))
    return isinstance(announced.get("text"), str) and at is not None and moment - at >= REPEAT_AFTER


def _moment(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _read_state(path: Path) -> Optional[Dict[str, Any]]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise StateUnreadable(type(exc).__name__) from None
    try:
        failing = state["failing"]
        if state["state"] not in (OK, FAILING, UNKNOWN) or not isinstance(failing, list) \
                or not all(isinstance(name, str) for name in failing):
            raise ValueError("unexpected shape")
        for field in ("since", "last_run"):
            _moment(state.get(field))
        announced = state.get("announced")
        if announced is not None and not isinstance(announced, dict):
            raise ValueError("unexpected shape")
        # The Claude sign-in entry is optional: a file written before it has none.
        entry = state.get(CLAUDE_LOGIN)
        if entry is not None:
            if not isinstance(entry, dict) or entry.get("state") not in _CLAUDE_TEXTS:
                raise ValueError("unexpected shape")
            marker = entry["announced"]
            if marker is not None and (not isinstance(marker, dict) or not isinstance(marker.get("text"), str)
                                       or _moment(marker.get("at")) is None):
                raise ValueError("unexpected shape")
    except (KeyError, TypeError, ValueError) as exc:
        raise StateUnreadable(type(exc).__name__) from None
    return state


def _write(path: Path, data: Dict[str, Any]) -> None:
    from utils import atomic_json_write
    atomic_json_write(path, data)


def _own_profile_key() -> Optional[str]:
    """This profile's API_SERVER_KEY from its own .env, read at run time; no other source."""
    from agent.secret_scope import load_env_file
    from hermes_cli.auth import has_usable_secret

    key = load_env_file(get_hermes_home() / ".env").get("API_SERVER_KEY")
    return key.strip() if has_usable_secret(key, min_length=16) else None


def _listener_base() -> str:
    """The one local listener serving every profile under ``/p/<profile>``, in the one shape this
    check supports: the root profile's own listener section (config.yaml over gateway.json, merged as
    the gateway merges them) gives the port, or none and the port is DEFAULT_PORT, and gives no host
    or 127.0.0.1, localhost or 0.0.0.0; the root config.yaml has no top-level api_server section; and
    this job's environment has neither API_SERVER_HOST nor API_SERVER_PORT, which the gateway applies
    over its configuration. Any other shape raises ListenerUnknown naming it. Nothing else of the root
    profile is read: never its .env or its key, and this process's environment is left as it was."""
    import os
    from gateway import config_loader
    from hermes_constants import get_default_hermes_root

    for name in ("API_SERVER_HOST", "API_SERVER_PORT"):
        if name in os.environ:
            raise ListenerUnknown(f"{name} in this job's environment")
    root = get_default_hermes_root()
    data = config_loader.load_legacy_gateway_json(root)
    layers = config_loader.read_yaml_layers(root)
    listener = config_loader.merge_platform_sections(layers, layers.get("gateway"), data).get("api_server")
    if "api_server" in layers:
        raise ListenerUnknown("a top-level api_server section in the root config.yaml")
    extra = listener.get("extra") if isinstance(listener, dict) else None
    extra = extra if isinstance(extra, dict) else {}
    if extra.get("host") not in (None, DEFAULT_HOST, "localhost", "0.0.0.0"):
        raise ListenerUnknown(f"the host {extra['host']!r}")
    raw = extra.get("port")
    port = DEFAULT_PORT if raw is None else int(raw) if isinstance(raw, str) and raw.isdecimal() else raw
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise ListenerUnknown(f"the port {raw!r}, not an integer from 1 to 65535")
    return f"http://{DEFAULT_HOST}:{port}"


def _http_send(method: str, url: str, body: Optional[Dict[str, Any]], key: str):
    import httpx

    try:
        # trust_env=False: never through a proxy; the bearer goes to the local listener only.
        with httpx.Client(trust_env=False, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False) as client:
            response = client.request(method, url, json=body, headers={"Authorization": f"Bearer {key}"})
    except httpx.TimeoutException:
        raise Inconclusive() from None
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, None


def _read_page_check_output(proc, deadline: float) -> Optional[bytes]:
    """One loop in the calling thread: keeps the first PAGE_CHECK_OUTPUT_BYTES of the pipe and drops the rest, so the
    child never blocks. It ends with the direct child (one last read of what is ready), never at the end of the pipe."""
    data = b""
    try:
        with selectors.DefaultSelector() as selector:  # unlike select.select, no limit on the descriptor number
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                if time.monotonic() >= deadline:
                    return data
                ended = proc.poll() is not None
                if selector.select(0 if ended else 0.05):
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        return data
                    data += chunk[:PAGE_CHECK_OUTPUT_BYTES - len(data)]
                if ended:
                    return data
    except (OSError, ValueError):
        proc.stdout.close()  # at once: a child that still writes dies on the closed pipe instead of blocking to the timeout
        return None


class PageCheckTreeRunning(RuntimeError):
    """Whole-tree mode: the supervisor did not confirm the end of the page check's tree PAGE_CHECK_STOP_SECONDS after
    the script's status or the stop request; it holds what it was given (the journeys run lock) until that end.
    ``deadline_passed``: the absolute deadline had passed when the runner gave up waiting."""

    def __init__(self, *args: Any, deadline_passed: bool = False) -> None:
        super().__init__(*args)
        self.deadline_passed = deadline_passed


# Whole-tree mode: the supervisor, run as ``python -I -S -c _PAGE_CHECK_SUPERVISOR deadline status_fd path names...``
# in a new session, with the standard library only. ``deadline`` is the caller's own absolute time.monotonic() limit
# (CLOCK_MONOTONIC is system-wide), held as it is for the whole run. A child subreaper, it gets every orphan of the
# script's tree however it detached (setsid, double fork, an ended launcher). Right before its one launch it checks the
# deadline and the stop request (EOF on its standard input): when either holds, it starts nothing and reports nothing.
# It starts the script with no standard input, its own standard output (the data pipe or /dev/null), no standard
# error, no other descriptor and only the named variables of its own environment (never one its interpreter added,
# such as the LC_CTYPE of PEP 538). It reports the script's status on status_fd ("S <code>", or "N" when the script
# could not start) as soon as it sees it, then kills its children layer by layer (an unreaped child's pid is its own)
# and reaps until waitpid raises ChildProcessError: no descendant is left. A listing of /proc that fails gives up
# nothing: that round reaps, waits briefly and lists again. It stops the same way on EOF on its standard input, at the
# deadline and on SIGTERM or SIGINT. It exits 0 only after that proof, and what it inherited (the journeys run lock)
# is held until then.
_PAGE_CHECK_SUPERVISOR = r"""
import os, select, signal, subprocess, sys, time
end, status_fd, path, names = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
asked = []
signal.signal(signal.SIGTERM, lambda signum, frame: asked.append(signum))
signal.signal(signal.SIGINT, lambda signum, frame: asked.append(signum))

def report(text):
    try:
        os.write(status_fd, text.encode())
    except OSError:  # the caller is gone: the cleanup goes on
        pass

def children():
    me, found = os.getpid(), []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open("/proc/" + name + "/stat", "rb") as stat:
                    data = stat.read()
                if int(data[data.rindex(b")") + 2:].split()[1]) == me:
                    found.append(int(name))
            except (OSError, ValueError, IndexError):
                continue
    return found

script = status = stop = None
try:
    try:
        import ctypes
        reaper = ctypes.CDLL(None, use_errno=True).prctl(36, *map(ctypes.c_ulong, (1, 0, 0, 0))) == 0
    except Exception:
        reaper = False
    if reaper:
        environ = {os.fsencode(name): os.environb[os.fsencode(name)] for name in names if os.fsencode(name) in os.environb}
        stop = not time.monotonic() < end or select.select([0], [], [], 0)[0] and not os.read(0, 512)
        if not stop:
            try:
                script = subprocess.Popen([path], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=environ)
            except OSError:
                pass
    if script is None and not stop:
        report("N\n")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)
    while script is not None and status is None and not asked:
        pid, code = os.waitpid(-1, os.WNOHANG)
        if pid == script.pid:
            script.returncode = status = os.waitstatus_to_exitcode(code)
            report("S %d\n" % status)
        elif not pid:
            left = end - time.monotonic()
            if left <= 0 or select.select([0], [], [], min(0.05, left))[0] and not os.read(0, 512):
                break
finally:
    while True:
        try:
            listed = children()
        except OSError:  # no listing of /proc this round: it still reaps, waits briefly and lists again
            listed = []
        for pid in listed:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            while True:
                pid, code = os.waitpid(-1, os.WNOHANG)
                if not pid:
                    break
                if script is not None and pid == script.pid and status is None:
                    script.returncode = status = os.waitstatus_to_exitcode(code)
                    report("S %d\n" % status)
        except ChildProcessError:
            break
        time.sleep(0.01)
"""


def _run_page_check_tree(path: str, deadline: float, options: Dict[str, Any], hold_fd: Optional[int]):
    """Whole-tree mode of _run_page_check: ``(outcome, data)``. The supervisor runs the script (see
    _PAGE_CHECK_SUPERVISOR) and holds ``hold_fd``; the status counts only when read before the deadline. It returns
    once the supervisor exited 0 (the tree's end confirmed); else PageCheckTreeRunning."""
    names = list(os.environ if options.get("env") is None else options["env"])
    status_r, status_w = os.pipe()
    try:
        try:
            for stdout in (subprocess.PIPE, subprocess.DEVNULL):  # no pipe: the script's output goes to /dev/null
                left = deadline - time.monotonic()
                if left <= 0:
                    return UNKNOWN, None
                try:
                    proc = subprocess.Popen(
                        [sys.executable, "-I", "-S", "-c", _PAGE_CHECK_SUPERVISOR, repr(deadline), str(status_w), path,
                         *names], stdin=subprocess.PIPE, stdout=stdout, stderr=subprocess.DEVNULL,
                        start_new_session=True, pass_fds=(status_w,) if hold_fd is None else (status_w, hold_fd),
                        **options)
                    break
                except OSError:
                    pass
            else:
                return FAIL, None
        finally:
            os.close(status_w)  # the supervisor's copy is the only writer
        try:
            data, status = _read_page_check_tree(proc, deadline, status_r)
        finally:
            try:
                proc.stdin.close()  # the stop request; once the status is in, the supervisor stops the rest by itself
            except OSError:
                pass
            ended = _page_check_tree_ended(proc, status_r)
            if proc.stdout:
                proc.stdout.close()
            if not ended:
                raise PageCheckTreeRunning("the page check's tree was not confirmed ended",
                                           deadline_passed=time.monotonic() >= deadline)
    finally:
        os.close(status_r)
    if status is None:
        return UNKNOWN, data
    if status == "N":
        return FAIL, None
    return PASS if status == 0 else FAIL, data


def _page_check_tree_ended(proc, status_r: int) -> bool:
    """The supervisor exited 0 within PAGE_CHECK_STOP_SECONDS: the end of the status pipe (only the supervisor holds it)
    and then its status, so that no wait sleeps on another clock than this module's."""
    end = time.monotonic() + PAGE_CHECK_STOP_SECONDS
    with selectors.DefaultSelector() as selector:
        selector.register(status_r, selectors.EVENT_READ)
        while True:
            if selector.select(0.05) and not os.read(status_r, 64):
                return proc.wait() == 0  # its descriptors close as it exits: no wait for long
            if time.monotonic() >= end:
                return False


def _read_page_check_tree(proc, deadline: float, status_r: int):
    """``(data, status)``: the first PAGE_CHECK_OUTPUT_BYTES of the data pipe (None on the fallback or after a read
    that raised) and the script's status as the supervisor reported it ("N": the script did not start), None when it
    was not read before the deadline: a status first seen at or after the deadline decides nothing."""
    data = b"" if proc.stdout else None
    said, status = b"", None
    with selectors.DefaultSelector() as selector:
        selector.register(status_r, selectors.EVENT_READ)
        if proc.stdout:
            selector.register(proc.stdout, selectors.EVENT_READ)
        while status is None:
            if time.monotonic() >= deadline:
                return data, None
            for key, _ in selector.select(0.05):
                if key.fd == status_r:
                    chunk = os.read(status_r, 64)
                    if not chunk:  # the supervisor ended with no status
                        selector.unregister(status_r)
                        return data, None
                    said += chunk
                    if b"\n" in said:
                        word = said.split(b"\n", 1)[0]
                        status = "N" if word == b"N" else int(word.split()[1])
                    continue
                try:
                    chunk = os.read(key.fd, 65536)
                except OSError:
                    chunk, data = b"", None
                if not chunk:  # the end of the pipe, or a read that raised: the status still decides
                    selector.unregister(key.fd)
                    if data is None:
                        proc.stdout.close()
                    continue
                data += chunk[:PAGE_CHECK_OUTPUT_BYTES - len(data)]
        if time.monotonic() >= deadline:  # read after the cutoff: an unknown outcome
            return data, None
        # one last read of what is ready, as with the direct child: only when the output pipe itself is ready (a status
        # pipe at its end must not wake a read that a silent leftover holding the output pipe would block)
        if data is not None and proc.stdout.fileno() in [key.fd for key, _ in selector.select(0)]:
            try:
                data += os.read(proc.stdout.fileno(), 65536)[:PAGE_CHECK_OUTPUT_BYTES - len(data)]
            except OSError:
                pass
    return data, status


def _run_page_check(path: str, deadline: float, *, env: Optional[Dict[str, str]] = None, whole_tree: bool = False,
                    hold_fd: Optional[int] = None):
    """``(outcome, page_lines)``: page_lines is the kept lines of the script's standard output, None when none were captured.
    ``deadline`` is the absolute time.monotonic() limit, taken before the first launch. ``env``: the script's whole
    environment, for both launches. ``whole_tree``: the script runs under the supervisor of _PAGE_CHECK_SUPERVISOR,
    and the runner returns only once the supervisor confirmed that no process of its tree is left; else
    PageCheckTreeRunning. ``hold_fd`` (whole-tree mode): a descriptor the supervisor holds to that end, never the
    script."""
    floor = PAGE_CHECK_RETRY_MIN_SECONDS if isinstance(deadline, _RetryDeadline) else 0
    options: Dict[str, Any] = {} if env is None else {"env": env}
    if whole_tree:
        outcome, data = _run_page_check_tree(path, deadline, options, hold_fd)
    else:
        for stdout in (subprocess.PIPE, subprocess.DEVNULL):  # no pipe: run the script as before, with no lines
            left = deadline - time.monotonic()
            if left <= 0 or left < floor:  # every launch, the fallback too, needs its time
                return None if floor else (UNKNOWN, None)
            try:
                proc = subprocess.Popen([path], stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.DEVNULL,
                                        **options)
                break
            except OSError:
                pass
        else:
            return FAIL, None
        try:
            data = _read_page_check_output(proc, deadline) if proc.stdout else None
            try:
                left = deadline - time.monotonic()
                if left <= 0:  # an exit first seen after the deadline decides nothing
                    raise subprocess.TimeoutExpired(path, 0)
                outcome = PASS if proc.wait(timeout=left) == 0 else FAIL
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                outcome = UNKNOWN
        finally:
            if proc.stdout:
                proc.stdout.close()
    if data is None:
        return outcome, None
    lines = data.decode("utf-8", "replace").split("\n")
    kept, other = [], int(bool(lines.pop()))
    for line in lines:
        if len(kept) < PAGE_CHECK_LINES and _PAGE_LINE.fullmatch(line):
            kept.append(line)
        else:
            other += 1
    return outcome, {"lines": kept, "not_kept": other}


_ROUTE_POLICIES_LOADED = False


def _deployed_route_policy(method: str, path: str):
    """The token route policy the deployed dashboard code registers, loaded in this process."""
    global _ROUTE_POLICIES_LOADED
    from hermes_cli.dashboard_auth.token_auth import get_token_route_policy

    if not _ROUTE_POLICIES_LOADED:
        import hermes_cli.web_routers.cron  # noqa: F401  registers the Automations routes on import
        import hermes_cli.web_routers.mcp  # noqa: F401  registers the Connections routes on import
        from plugins.dashboard_auth.raphael_workspace.model_policy import register_models_machine_routes

        register_models_machine_routes()
        _ROUTE_POLICIES_LOADED = True
    return get_token_route_policy(method, path)


def _claude_verdict(check: Callable[[], str]) -> str:
    """The sign-in check's verdict: anything but refused or ok, a raised error included, is unknown."""
    try:
        verdict = check()
    except Exception:
        return UNKNOWN
    return verdict if isinstance(verdict, str) and verdict in _CLAUDE_TEXTS else UNKNOWN


def _claude_login() -> str:
    """The Claude sign-in check: ``refused``, ``ok`` or ``unknown``. The attempt runs on its own thread,
    in this context (the profile home override is a context variable), so the wait ends at the
    deadline whatever the attempt is doing; a client still open then is closed, and a late answer
    changes nothing. The multiplexing switch the attempt's read turns on (``_claude_multiplexed``) is
    off again before this thread goes on: the attempt sets it back when its read ends, and at the
    deadline this thread does, after which the attempt cannot turn it on."""
    deadline = time.monotonic() + CLAUDE_LOGIN_SECONDS
    held: Dict[str, Any] = {}
    done = threading.Event()

    def attempt() -> None:
        try:
            held["verdict"] = _claude_attempt(deadline, held)
        except Exception:
            held["verdict"] = UNKNOWN
        finally:
            done.set()

    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(attempt,), name="claude-org-login", daemon=True).start()
    if done.wait(max(0.0, deadline - time.monotonic())):
        return held.get("verdict", UNKNOWN)
    held["over"] = True
    _claude_multiplexed(held, False)
    try:
        if held.get("client") is not None:
            held["client"].close()
    except Exception:
        pass
    return UNKNOWN


# Held while the multiplexing switch is turned on for a read of the sign-in check, or set back.
_CLAUDE_SWITCH = threading.Lock()


def _claude_multiplexed(held: Dict[str, Any], on: bool) -> bool:
    """The gateway's multiplexing switch (``agent.secret_scope``) around one read of the sign-in
    check's attempt ``held``. ``on`` turns it on, keeping what it was, unless the check's main thread
    has gone on (``held["over"]``), and says whether it did; otherwise it is set back to what it was
    if this attempt turned it on. A process-wide switch: the main thread waits while it is on."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active

    with _CLAUDE_SWITCH:
        if on:
            if held.get("over"):
                return False
            held["prior"] = is_multiplex_active()
            set_multiplex_active(True)
            return True
        if "prior" in held:
            set_multiplex_active(held.pop("prior"))
        return False


def _claude_grant(held: Dict[str, Any]) -> str:
    """The OAuth grant raphael-claude-worker's runtime would use now, or "" when that is not proven.

    Run in the role's scope by ``model_update_check._role_value``, for the attempt ``held``. It reads
    as the multiplexing gateway reads for the role: with the multiplexing switch on
    (``_claude_multiplexed``) a name the role's scope lacks is missing, never this process's value or
    a blank (a secret read gives its default, and a config reference stays as written), and a global
    setting reads this process's environment; once the check's main thread has gone on nothing is
    read. The preview copies a malformed store aside, and the config
    loader a malformed config, so it reads nothing until both stores and the role's config read
    cleanly (the role's runtime refuses a config that is no mapping). The config must then load and
    normalize as the runtime loads it, with no fallback, the machine's managed overlay apply in full
    and anthropic be enabled. Nothing from outside may fill the role's environment first
    (``_claude_nothing_filled``), each rung the role's resolver tries before its credential pool must
    decline (``_claude_rungs_decline``), and each other file a sign-in is read from be absent or read
    cleanly (``_claude_sources_read``). The grant must be OAuth, its recorded expiry (if any) outside the
    runtime's refresh margin, and the pool rung's own runtime for it must be the native Messages
    endpoint, compared as the adapter normalizes a base URL. Nothing is healed, stored, refreshed,
    written or printed: every config read would first set up the home it reads (its folders, a default
    SOUL.md), so the role's own home is taken as set up while this runs, and a config version the
    loader cannot load is taken as already reported, so it copies nothing aside and warns nowhere.
    """
    from agent import anthropic_adapter
    from agent.anthropic_credentials import claude_code_credentials_path
    from agent.credential_pool import AUTH_TYPE_OAUTH, preview_runtime_selection
    from agent.secret_scope import current_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_cli import managed_scope, runtime_provider
    from hermes_cli.config import (_CONFIG_PARSE_WARNED, _HERMES_HOME_ENSURED, get_active_config_parse_failure,
                                   get_config_path, load_config)
    from hermes_cli.owner_retry_route import _auth_stores, _store_is_well_formed, _writer_holds
    from hermes_constants import get_hermes_home
    from utils import fast_safe_load

    home = str(get_hermes_home())
    adopted = home not in _HERMES_HOME_ENSURED
    _HERMES_HOME_ENSURED.add(home)
    # The key the loader reports a failed config version under (config._warn_config_parse_failure).
    path = get_config_path()
    try:
        status = path.stat()
        version = (str(path), status.st_mtime_ns, status.st_size)
    except OSError:
        version = (str(path), 0, 0)
    reported = version in _CONFIG_PARSE_WARNED
    _CONFIG_PARSE_WARNED.add(version)
    token = set_secret_scope(current_secret_scope() or {})
    try:
        if not _claude_multiplexed(held, True):
            return ""
        if not all(not _writer_holds(store) and _store_is_well_formed(store) for store in _auth_stores()):
            return ""
        try:
            with open(path, encoding="utf-8") as f:
                config = fast_safe_load(f)
        except FileNotFoundError:
            config = None
        except Exception:
            return ""
        if config is not None and not isinstance(config, dict):
            return ""
        # A failure inside the loader leaves the defaults or the last good config in place and is
        # recorded as this version's parse failure. One in normalization raises, as do the managed
        # overlay the loader skips with a warning, applied strictly, and the runtime's refusal of a
        # provider its config disables.
        try:
            loaded = load_config()
            managed_scope.apply_managed_overlay(copy.deepcopy(loaded), strict=True)
            runtime_provider._raise_if_provider_disabled("anthropic")
        except Exception:
            return ""
        if get_active_config_parse_failure() is not None:
            return ""
        if not _claude_nothing_filled(config, loaded):
            return ""
        model_cfg = _claude_model_section(loaded)
        if not _claude_rungs_decline(model_cfg):
            return ""
        if not _claude_sources_read():
            return ""
        if _writer_holds(claude_code_credentials_path()):
            return ""
        entry, _borrowed = preview_runtime_selection("anthropic")
        if entry is None or entry.auth_type != AUTH_TYPE_OAUTH:
            return ""
        # A grant the runtime would refresh first is unusable here: this check refreshes nothing.
        expiry = entry.expires_at_ms
        now_ms = datetime.now(timezone.utc).timestamp() * 1000
        if expiry is not None and (type(expiry) not in (int, float)
                                   or not now_ms + _CLAUDE_REFRESH_MARGIN_MS < expiry < float("inf")):
            return ""
        # The pool rung (runtime_provider._resolve_from_pool) takes the grant only with a key and for
        # the pool's own provider, then builds its runtime on it.
        base_url = runtime_provider._pool_entry_base_url(entry)
        if not (runtime_provider._pool_entry_api_key(entry) and isinstance(base_url, str)
                and runtime_provider.credential_pool_matches_provider("anthropic", "anthropic", base_url=base_url)):
            return ""
        runtime = runtime_provider._resolve_runtime_from_pool_entry(
            provider="anthropic", entry=entry, requested_provider="anthropic", model_cfg=model_cfg)
        endpoint = runtime["base_url"]
        # Compared as the adapter builds its client on it: blanks, a trailing slash and /v1 go.
        if (runtime["provider"], runtime["api_mode"]) != ("anthropic", "anthropic_messages") \
                or not isinstance(endpoint, str) \
                or anthropic_adapter._base_client_kwargs(endpoint, None)[0] != runtime_provider._ANTHROPIC_DEFAULT_BASE_URL:
            return ""
        return str(runtime["api_key"] or "").strip()
    finally:
        _claude_multiplexed(held, False)
        reset_secret_scope(token)
        if adopted:
            _HERMES_HOME_ENSURED.discard(home)
        if not reported:
            _CONFIG_PARSE_WARNED.discard(version)


def _claude_sources_read() -> bool:
    """Each file the anthropic preview reads a sign-in from, beside the stores and the config, is absent
    or reads cleanly: the role's .env as UTF-8 text, the Hermes-managed OAuth file and Claude Code's
    credentials file as JSON objects. Their loaders take a failed read for absence (or drop it), so
    another sign-in would stand in; a file that is not there, or under a path that cannot hold it, is
    absent. On macOS the preview first reads Claude Code's keychain entry, whose reader cannot tell a
    failed read from none: not proven there."""
    from agent.anthropic_credentials import _get_hermes_oauth_file, claude_code_credentials_path
    from hermes_cli.config import get_env_path

    if platform.system() == "Darwin":
        return False
    for path, as_json in ((get_env_path(), False), (_get_hermes_oauth_file(), True),
                          (claude_code_credentials_path(), True)):
        try:
            text = path.read_text(encoding="utf-8" if as_json else "utf-8-sig")
            if as_json and not isinstance(json.loads(text), dict):
                return False
        except (FileNotFoundError, NotADirectoryError):
            continue
        except Exception:
            return False
    return True


def _claude_nothing_filled(written: Optional[Dict[str, Any]], loaded: Dict[str, Any]) -> bool:
    """Nothing from outside fills the role's environment before its runtime selects a sign-in: its
    config, as written and as loaded, enables no external secret source, and the machine's managed
    .env assigns no name but global settings. The runtime fills both first; filling them here is no read
    (it contacts the source), so either leaves the selection unproven. A ``secrets`` value that is no
    mapping counts; a registered source counts as its own rule decides, one whose rule raises
    included; an entry no source registers in this process counts unless it disables itself; and a
    managed .env that is there must read cleanly. Nothing is fetched, sanitized or written."""
    from io import StringIO

    from dotenv import dotenv_values

    from agent.secret_scope import _is_global_env
    from agent.secret_sources.registry import _section, list_sources
    from hermes_cli import managed_scope
    from hermes_constants import get_hermes_home, hermes_home_key

    sources = list_sources(scope=hermes_home_key(get_hermes_home()))
    names = {source.name for source in sources}
    for secrets in ((written or {}).get("secrets") or {}, loaded.get("secrets") or {}):
        if not isinstance(secrets, dict):
            return False
        if not secrets:
            continue  # an empty section fills nothing
        for source in sources:
            try:
                if source.is_enabled(_section(secrets, source.name)):
                    return False
            except Exception:
                return False
        if any(name not in names and name not in ("sources", "preserve_existing", "profile_alias")
               and not (isinstance(section, dict) and section.get("enabled") is False)
               for name, section in secrets.items()):
            return False
    managed = managed_scope.get_managed_dir()
    if managed is None:
        return True
    try:
        text = (managed / ".env").read_text(encoding="utf-8-sig")
    except (FileNotFoundError, NotADirectoryError):
        return True
    except Exception:
        return False
    # Parsed as the runtime applies it (python-dotenv): a name with no "=" sets nothing.
    assigned = dotenv_values(stream=StringIO(text), interpolate=False)
    return all(_is_global_env(name) for name, value in assigned.items() if value is not None)


def _claude_model_section(config: Dict[str, Any]) -> Dict[str, Any]:
    """The ``model`` section of ``config`` as the role's resolver reads it
    (``runtime_provider._get_model_config``), but for the model name the resolver asks a local server
    for when ``default`` is empty: no rung up to the credential pool reads that name for anthropic,
    and this check asks nothing."""
    from hermes_cli.config import split_model_config_default

    model_cfg = config.get("model")
    if isinstance(model_cfg, str) and model_cfg.strip():
        return {"default": model_cfg.strip()}
    if not isinstance(model_cfg, dict):
        return {}
    cfg = dict(model_cfg)
    if not cfg.get("default") and cfg.get("model"):
        cfg["default"] = cfg["model"]
    if isinstance(cfg.get("default"), dict):
        cfg_model, cfg_provider = split_model_config_default(cfg["default"])
        cfg_provider = cfg_provider or str(model_cfg.get("provider") or "")
        cfg["default"] = cfg_model
        if cfg_provider and not cfg.get("provider"):
            cfg["provider"] = cfg_provider
    # The resolver strips the base URL next: one that cannot be stripped fails it, and fails here.
    (cfg.get("base_url") or "").strip()
    return cfg


def _claude_rungs_decline(model_cfg: Dict[str, Any]) -> bool:
    """Each rung the role's resolver tries before its credential pool declines, asked for anthropic
    with no explicit key or base URL (``runtime_provider.resolve_runtime_provider``), each read as
    that rung reads it: no requested-name shortcut, no named custom provider, no automatic route
    (provider auto or unset) to a configured base URL on no cloud host, which the resolver takes
    before resolving the provider, anthropic resolving to itself, and no OpenCode free tier or
    explicit runtime. ``model_cfg`` is the role's ``_claude_model_section``; nothing is asked."""
    from hermes_cli import runtime_provider

    base_url = str(model_cfg.get("base_url") or "").strip()
    automatic = bool(base_url) and runtime_provider._cfg_provider(model_cfg) in ("auto", "") and not any(
        runtime_provider.base_url_host_matches(base_url, host) for host in runtime_provider._LOCAL_BYPASS_CLOUD_HOSTS)
    return not (runtime_provider._resolve_requested_shortcuts("anthropic", None, None, None)
                or runtime_provider._get_named_custom_provider("anthropic")
                or automatic
                or runtime_provider.resolve_provider("anthropic", explicit_api_key=None,
                                                     explicit_base_url=None) != "anthropic"
                or runtime_provider._opencode_free_runtime("anthropic", "anthropic", model_cfg, None)
                or runtime_provider._resolve_explicit_runtime(provider="anthropic", requested_provider="anthropic",
                                                              model_cfg=model_cfg))


class _DeadlineStream:
    """One connection of the sign-in check: no read or write starts after the deadline, and none
    may wait past it."""

    def __init__(self, stream: Any, deadline: float) -> None:
        self._stream, self._deadline = stream, deadline

    def _left(self, timeout: Optional[float], fault: Callable[[str], Exception]) -> float:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise fault("the check's deadline has passed")
        return left if timeout is None else min(timeout, left)

    def read(self, max_bytes: int, timeout: Optional[float] = None) -> bytes:
        import httpcore

        return self._stream.read(max_bytes, self._left(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: Optional[float] = None) -> None:
        import httpcore

        self._stream.write(buffer, self._left(timeout, httpcore.WriteTimeout))

    def close(self) -> None:
        self._stream.close()

    def start_tls(self, ssl_context: Any, server_hostname: Optional[str] = None,
                  timeout: Optional[float] = None) -> "_DeadlineStream":
        import httpcore

        stream = self._stream.start_tls(ssl_context, server_hostname=server_hostname,
                                        timeout=self._left(timeout, httpcore.ConnectTimeout))
        return _DeadlineBackend.made(stream, self._deadline)

    def get_extra_info(self, info: str) -> Any:
        return self._stream.get_extra_info(info)


class _DeadlineBackend:
    """The network under the sign-in check's client: each connection, TLS included, waits no longer
    than the deadline, and one made after it is closed before anything is written."""

    def __init__(self, backend: Any, deadline: float) -> None:
        self._backend, self._deadline = backend, deadline

    @staticmethod
    def made(stream: Any, deadline: float) -> _DeadlineStream:
        import httpcore

        if time.monotonic() >= deadline:
            stream.close()
            raise httpcore.ConnectTimeout("the check's deadline has passed")
        return _DeadlineStream(stream, deadline)

    def _left(self, timeout: Optional[float]) -> float:
        import httpcore

        left = self._deadline - time.monotonic()
        if left <= 0:
            raise httpcore.ConnectTimeout("the check's deadline has passed")
        return left if timeout is None else min(timeout, left)

    def connect_tcp(self, host: str, port: int, timeout: Optional[float] = None, local_address: Any = None,
                    socket_options: Any = None) -> _DeadlineStream:
        stream = self._backend.connect_tcp(host, port, timeout=self._left(timeout), local_address=local_address,
                                           socket_options=socket_options)
        return self.made(stream, self._deadline)

    def connect_unix_socket(self, path: str, timeout: Optional[float] = None,
                            socket_options: Any = None) -> _DeadlineStream:
        stream = self._backend.connect_unix_socket(path, timeout=self._left(timeout), socket_options=socket_options)
        return self.made(stream, self._deadline)

    def sleep(self, seconds: float) -> None:
        self._backend.sleep(seconds)


def _claude_bound(http: Any, deadline: float) -> None:
    """Every transport of the check's HTTP client connects through the deadline; one whose network
    cannot be reached raises, so nothing is sent."""
    for transport in (http._transport, *http._mounts.values()):
        if transport is None:
            continue
        pool = getattr(transport, "_pool", None)
        if getattr(pool, "_network_backend", None) is None:
            raise LookupError("a transport the check's deadline cannot reach")
        pool._network_backend = _DeadlineBackend(pool._network_backend, deadline)


def _claude_json(raw: Any) -> Any:
    """An answer's own bytes read as JSON, strictly: UTF-8, no NaN or infinity (no JSON, though
    Python's decoder, and so the SDK's, reads them) and no name twice in one object, whose reading
    would depend on the decoder. Anything else raises."""
    def constant(name: str) -> Any:
        raise ValueError(f"{name} is no JSON value")

    def unique(pairs: List[Any]) -> Dict[str, Any]:
        if len({name for name, _ in pairs}) != len(pairs):
            raise ValueError("a name stands twice in one object")
        return dict(pairs)

    if not isinstance(raw, bytes):
        raise TypeError("no answer bytes")
    return json.loads(raw.decode("utf-8"), parse_constant=constant, object_pairs_hook=unique)


def _claude_complete(answers: List[Any]) -> bool:
    """The one answer is HTTP 200, its bytes are strict JSON (``_claude_json``) and pass the pinned
    SDK's Message schema in strict mode, with no field's type coerced (the SDK itself checks nothing),
    and it reads as signed in."""
    from anthropic.types import Message

    if len(answers) != 1 or answers[0].status_code != 200:
        return False
    _claude_json(answers[0].content)
    return _claude_signed_in(Message.model_validate_json(answers[0].content, strict=True))


def _claude_attempt(deadline: float, held: Dict[str, Any]) -> str:
    """One sign-in on the OAuth grant raphael-claude-worker's own runtime selects (``_claude_grant``),
    read in that role's scope as model_update_check reads it: it heals, stores, leases and refreshes
    nothing, and no other sign-in stands in. One plain ``messages.create`` on the native endpoint,
    with no install, retry, redirect or fallback, every connection behind the deadline, and no log
    record while the sign-in is held. Nothing from the sign-in or the answer is kept: only the
    verdict leaves."""
    from hermes_cli import model_update_check
    from tools import lazy_deps

    with model_update_check._no_log_records():
        value = model_update_check._role_value(CLAUDE_ROLE, lambda: _claude_grant(held))
        from agent import anthropic_adapter
        from agent.anthropic_credentials import _is_oauth_token
        from agent.auxiliary_client import _ANTHROPIC_DEFAULT_BASE_URL

        # No proven OAuth selection, a read the deadline cut short, or no SDK already installed:
        # nothing is sent and nothing installed.
        if held.get("over") or not _is_oauth_token(value) or not lazy_deps.is_available("provider.anthropic"):
            return UNKNOWN
        kwargs = anthropic_adapter.build_anthropic_kwargs(
            model=CLAUDE_MODEL,
            messages=[{"role": "user", "content": CLAUDE_PROMPT}],
            tools=None,
            max_tokens=CLAUDE_MAX_TOKENS,
            reasoning_config={"enabled": False},
            is_oauth=True,
            base_url=_ANTHROPIC_DEFAULT_BASE_URL,
        )
        # Exactly this model, prompt, cap and no thinking; beside them only the sign-in's system block.
        request = {"model": CLAUDE_MODEL, "messages": [{"role": "user", "content": CLAUDE_PROMPT}],
                   "max_tokens": CLAUDE_MAX_TOKENS, "thinking": {"type": "disabled"}}
        if {k: v for k, v in kwargs.items() if k != "system"} != request \
                or "cache_control" in json.dumps(kwargs.get("system")):
            return UNKNOWN
        left = deadline - time.monotonic()
        if left <= 0:
            return UNKNOWN
        # max_retries=0, and the timeout bounds read, write and pool (connect: 10 s).
        client = anthropic_adapter.build_anthropic_client(value, _ANTHROPIC_DEFAULT_BASE_URL, timeout=left)
        held["client"] = client
        try:
            model_update_check._one_request(client)
            http = client._client
            _claude_bound(http, deadline)
            answers: List[Any] = []

            def in_time(_request) -> None:
                if time.monotonic() >= deadline:
                    raise LookupError("the check's deadline has passed")

            http.event_hooks = {"request": [*http.event_hooks["request"], in_time],
                                "response": [*http.event_hooks["response"], answers.append]}
            anthropic_adapter.create_anthropic_message(client, kwargs, prefer_stream=False)
            verdict = OK if _claude_complete(answers) else UNKNOWN
        except Exception as exc:
            verdict = REFUSED if _claude_refused(exc) else UNKNOWN
        finally:
            client.close()
    # An answer after the deadline is no verdict.
    return UNKNOWN if time.monotonic() > deadline else verdict


def _claude_refused(exc: BaseException) -> bool:
    """The organization's exact refusal of the sign-in, read only from the structured error envelope:
    HTTP 403, ``error.type`` permission_error and ``error.details.error_code``
    oauth_not_allowed_for_organization. The envelope is the response's own bytes as strict JSON
    (``_claude_json``), never the body the SDK's permissive decoder parsed. No message text is read."""
    status = getattr(exc, "status_code", None)
    if type(status) is not int or status != 403:
        return False
    try:
        body = _claude_json(getattr(getattr(exc, "response", None), "content", None))
    except Exception:
        return False
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    return isinstance(details, dict) and error.get("type") == "permission_error" \
        and details.get("error_code") == "oauth_not_allowed_for_organization"


def _claude_signed_in(reply: Any) -> bool:
    """A complete Messages answer: a message from the assistant with its id, model, content list, stop
    reason and usage. Text, an error body or a partial message proves no sign-in."""
    def named(field: str) -> bool:
        value = getattr(reply, field, None)
        return isinstance(value, str) and value != ""

    return getattr(reply, "type", None) == "message" and getattr(reply, "role", None) == "assistant" \
        and named("id") and named("model") and named("stop_reason") \
        and isinstance(getattr(reply, "content", None), list) and getattr(reply, "usage", None) is not None


def _previous_delivery(announced: Dict[str, Any], job_id: Optional[str]) -> str:
    """Delivery state of the announcement, read only from the watch job's own execution that printed
    it: of every execution of ``job_id``, all read at once with no page and no fixed window, the one
    whose claimed_at is the newest instant at or before the announcement, compared in UTC and never
    as text (a daylight saving or time zone change puts the scheduler's local text out of order).
    Other jobs' executions are never read. ``unknown`` without the job id; when any own claimed_at is
    not ISO text with a UTC offset, or two own executions share that newest instant; or when that
    execution's record cannot be read or does not hold the announced text. Both stores are only
    read: a missing store reads unknown, and no store is created, set up, migrated or written."""
    at = _moment(announced.get("at"))
    if not job_id or at is None or not isinstance(announced.get("text"), str):
        return UNKNOWN
    try:
        newest, tied = None, False
        for execution_id, claimed_at in _own_executions(job_id):
            claimed = _instant(claimed_at)
            if claimed is None:
                return UNKNOWN
            if claimed > at:
                continue
            if newest is None or claimed > newest[0]:
                newest, tied = (claimed, execution_id), False
            elif claimed == newest[0]:
                tied = True
        if newest is None or tied:
            return UNKNOWN
        return _delivery_outcome(_delivery_record(newest[1]), announced["text"])
    except Exception:
        return UNKNOWN


def _own_executions(job_id: str) -> List[tuple]:
    """``(id, claimed_at)`` of every execution of ``job_id``, newest first in the store's order, read in
    one query over one snapshot. No page and no cursor: list_executions pages by ``claimed_at < cursor``,
    which drops the rest of the executions sharing the claimed_at a full page ends on; here all of them
    are read, however many there are, and the read always ends."""
    from cron import executions

    path = Path(executions.EXECUTIONS_FILE or get_hermes_home().resolve() / "cron" / "executions.db")
    with closing(_read_only(path)) as conn:
        return conn.execute(
            "SELECT id, claimed_at FROM executions WHERE job_id=? ORDER BY claimed_at DESC, id DESC",
            (job_id,),
        ).fetchall()


def _delivery_record(execution_id: str) -> Optional[Dict[str, Any]]:
    """One execution's delivery record with its re-send attempts, read by delivery_record's own rules,
    as load_many reads it, but over a read-only connection and in one snapshot: load_many also sets up
    the store it reads."""
    from cron import delivery_record

    delivery_record._platform_keys()  # imported before the store is read, as load_many does
    with closing(_read_only(delivery_record._path())) as conn:
        conn.row_factory = sqlite3.Row
        conn.text_factory = delivery_record._decoded
        conn.execute("BEGIN")
        return delivery_record._load_unlocked(conn, [execution_id], True).get(execution_id)


def _read_only(path: Path) -> sqlite3.Connection:
    """A connection that can only read the SQLite store at ``path``: a missing store raises instead of
    being created, and nothing in the store is set up, migrated or written."""
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def _instant(value: Any) -> Optional[datetime]:
    """An own execution's claimed_at as its instant in UTC; None unless it is ISO text with a UTC
    offset. Only the reader above reads a time this way."""
    try:
        moment = datetime.fromisoformat(value)
        return moment.astimezone(timezone.utc) if moment.utcoffset() is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _delivery_outcome(record: Optional[Dict[str, Any]], text: str) -> str:
    """How one execution's report ended for its chats, re-sends included: ``failed`` only when every
    chat ended failed (a re-send whose every chat was refused keeps it failed), ``delivered`` when
    every chat was delivered; a re-send in progress or unreadable, or any unknown outcome, reads
    ``unknown``."""
    from cron import delivery_record

    if not record or not isinstance(record.get("text"), str) or text not in record["text"]:
        return UNKNOWN
    if any(attempt["chats"] is None or attempt["state"] == "in_progress" for attempt in record["attempts"]):
        return UNKNOWN
    # The targets as the re-send attempts left them, by the same rule the re-send view applies.
    states = {target["state"] for target in delivery_record._latest_targets(record)}
    return states.pop() if len(states) == 1 and states <= {"failed", "delivered"} else UNKNOWN


def main(argv: Optional[List[str]] = None) -> int:
    import os

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m hermes_cli.owner_write_watch <page check path>", file=sys.stderr)
        return 2
    # The job's own id, which the scheduler gives a script-only job; unset or empty, it is absent.
    job_id = os.environ.get("HERMES_CRON_JOB_ID") or None
    outcome = run(args[0], job_id=job_id)
    text = outcome.text
    if outcome.kind == "alert" and job_id is None:
        text += "\n" + REPEAT_OFF
    if text:
        print(text)
    return outcome.code


if __name__ == "__main__":
    sys.exit(main())
