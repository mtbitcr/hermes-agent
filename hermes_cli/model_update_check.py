"""``hermes model update-check``: offer a newer model version, never apply it.

Card 2 of the model update flow. For every model a role uses now, the check
looks for a higher version of the same family in the live account lists and
runs three checks on it, cheapest first:

1. Account: every sign-in a role of that model uses, read in that role's own
   profile, lists the version.
2. Compatibility, free: the capability row, from the catalog refreshed once in
   this run, supports each role's effort, and the context window is not
   smaller than the current one's. On openai-codex the account lists also
   advertise each version's efforts: every list is read before any candidate
   can pass, and one decision per new version, across the visible rows of
   every proven account of its predecessors (also of one that another,
   unproven role keeps out), is reused for each of them. Lists that disagree,
   or one that could not be read, refuse it; an agreed set, on the Codex
   effort vocabulary, is the new version's effort evidence and must hold each
   role's effort; with no advertised level the route's name rule decides.
3. Probe: one short coding question per distinct sign-in, with fallbacks
   disabled. On Codex the final request of a real run must carry the selected
   effort; a practice run's probe is as it was. A probe of a candidate that
   rests on an agreed set must also end in a confirmed completed response (the
   stream's first terminal frame is a ``response.completed`` whose response has
   an id, no error or incomplete details, the object 'response' if it names
   one, and the id any lifecycle frame announced), so that what is written as
   learned rests on a finished answer; the probe of a practice, of a name-rule
   candidate and of an Anthropic one is as it was.

The first ranked candidate that passes all three is filed as one suggestion
through Decisions (a ``provider_model_policy`` recommendation on the board of
the planning card's project) and the run writes one receipt, the task event
``model_update_checked``, on that card. One suggestion covers one new version
of one model for every role that uses it. A candidate that rests on an agreed
set, and so passed its probes with a confirmed completed response, first writes
it to the learned effort record (``model_efforts.json`` at the shared root),
inside the filing step and before the board insert; when that write fails the
run stops and files nothing.

Proposal-only on purpose: the check never calls the route batch, never writes
configuration and never writes the approved update record. Only the Update
button on the Decisions screen does that, after the owner chose it. A practice
run (``--practice <role>``) files the role's current model as its own
candidate so the owner can try the buttons before a real release; Update then
changes nothing.

It runs inside the monthly planning card's worker, whose environment pins one
board. Past suggestions can sit on any board, so every board and the root
project registry are opened by their own paths, never through the pin.

No sign-in value is written anywhere: account lists and probes hold it only in
memory, and an error is recorded by its type, never its text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from hermes_cli import fallback_config
from hermes_cli import kanban_db as kb
from hermes_cli.sqlite_util import InitLockUnavailable, cross_process_init_lock
from plugins.dashboard_auth.raphael_workspace import model_policy

logger = logging.getLogger(__name__)

RECEIPT_KIND = "model_update_checked"
SUBJECT_PREFIX = "model-update:"
RECOMMENDATION_KIND = "provider_model_policy"
# The receipt a completed Undo leaves on its suggestion's own row (hermes_cli/owner_model_updates.py).
_ROLLED_BACK_KIND = "model_update_rolled_back"
# An owner decision on a suggestion's own row; the Decisions screen names its decision after this prefix,
# and Update records that decision in its record entry (hermes_cli/owner_model_updates.py).
_DECIDED_KIND = "recommendation_decided"
_DECISIONS_SCREEN = "owner-workspace:decisions:"
# A real filing waits at most this long for the one filing guard every real check on every Project
# shares (``kanban/model-update-filing.init.lock`` beside the boards); then its run stops on its error.
_FILING_GUARD_SECONDS = 120.0

PROBE_QUESTION = (
    "What does the Python expression sum(range(10)) evaluate to? "
    "Reply with the number only."
)
PROBE_ANSWER = "45"
# The narrow format the question asks for: the number only, then at most one
# full stop or exclamation mark; surrounding whitespace is ignored.
_ANSWER_RE = re.compile(rf"\s*{re.escape(PROBE_ANSWER)}[.!]?\s*")
# Room for a reasoning model to think briefly and still answer: the plan's
# estimate for one probe is about 2-8k tokens.
_PROBE_MAX_TOKENS = 8000
_PROBE_TIMEOUT_SECONDS = 120.0
# The check's own clock for the probe's deadline; a test moves it instead of waiting.
_clock = time.monotonic

OWNER_TITLE = "A newer version of an AI model is ready for part of your team."
_CHECKED = (
    "Raphael checked that your account can use it, that it works with Raphael, "
    "and that it did one sample piece of work correctly."
)
OWNER_REASON = (
    f"{_CHECKED} Update uses it for new work only. Work already started or "
    "waiting keeps its current setting. You can undo it in Settings."
)
PRACTICE_SENTENCE = "This is a practice run. Clicking Update changes nothing."
_PRACTICE_TITLE = "A practice model update is ready for part of your team."
_PRACTICE_REASON = f"{PRACTICE_SENTENCE} {_CHECKED}"

# Owner-visible through the Decisions feed, so no model or provider is named;
# the exact names live in the subject id and the receipt only.
_EVIDENCE = {
    "need": "A newer version of an AI model that part of your team uses is available.",
    "expected_benefit": "New work can use the newer version.",
    "risks": "The newer version may behave a little differently.",
    "cost": "Deciding costs nothing. The check used one short sample piece of work.",
    "rollback": "You can undo it in Settings.",
}
_PRACTICE_EVIDENCE = {
    "need": "You asked for a practice run of a model update.",
    "expected_benefit": "You can try the buttons before a real update arrives.",
    "risks": "None. Clicking Update changes nothing.",
    "cost": "Deciding costs nothing. The check used one short sample piece of work.",
    "rollback": "There is nothing to undo.",
}

_TIER_RANK = {"deep": 0, "routine": 1}
_NO_EFFORT = frozenset({"", "none"})
_VERSION_PART_RE = re.compile(r"[0-9]+(?:\.[0-9]+)*")
# The UTC month a subject ends with, as the filing step writes it; any other text there is no month.
_MONTH_RE = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")


class UpdateCheckRefused(RuntimeError):
    """The check cannot run here: it needs the planning card's worker."""


@dataclass(frozen=True)
class Route:
    """One route a role runs now: its routine route or its deep lane."""

    role: str
    provider: str
    model: str
    effort: str
    tier: str


@dataclass(frozen=True)
class Capability:
    """What the catalog proves about one model; a field is None when it is unknown.

    ``efforts`` is the set of efforts the provider's route sends unchanged for
    this model, so a role's exact effort is checked, not reasoning in general.
    """

    reasoning: Optional[bool]
    context_window: Optional[int]
    efforts: Optional[frozenset] = None


@dataclass(frozen=True)
class ProbeReply:
    text: str
    input_tokens: int
    output_tokens: int
    # From the send to the end of the reply's read, by the check's clock; None
    # when the probe does not time its own send.
    seconds: Optional[float] = None


def _fresh_catalog_for_tests_without_a_refresh_seam() -> bool:
    """Reports a fresh catalog and fetches nothing; ``Seams.refresh_catalog`` says when it applies."""
    return True


@dataclass(frozen=True)
class Seams:
    """Everything the check reads from outside; tests pass fakes."""

    routes: Callable[[str], tuple]
    sign_ins: Callable[[str, str], tuple]
    account_models: Callable[[str, str], tuple]
    capabilities: Callable[[str, str], Capability]
    probe: Callable[[str, str, str, str, str], ProbeReply]
    route_revision: Callable[[str], str]
    now: Callable[[], datetime]
    # Refreshes the catalog that ``capabilities`` reads; True only when the
    # catalog service answered in this run. The default is the owner's
    # decision: the board tool's released test file, which this change does
    # not own, builds Seams with seven fields, and a default that called the
    # real forced fetch would make those tests use the network or fail. So it
    # reports a fresh catalog, only for a construction with no refresh seam
    # in tests. Production builds Seams only in default_seams, which carries
    # the real forced fetch; tests prove both. A later change by the owner,
    # which owns that test file, removes this default.
    refresh_catalog: Callable[[], bool] = _fresh_catalog_for_tests_without_a_refresh_seam


@dataclass(frozen=True)
class _Card:
    task_id: str
    run_id: Optional[int]
    profile: str
    project_id: str
    # None when the card has no open project; the run then files nothing.
    project_board: Optional[str]


@dataclass
class _Model:
    """One model in use, with every role that uses it."""

    provider: str
    model: str
    rank: tuple
    roles: list
    efforts: dict
    sign_ins: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Production readers (the defaults when no seams are passed)
# ---------------------------------------------------------------------------


def _configured_routes(role: str) -> tuple:
    """The role's configured route and, when it differs, its deep lane.

    Read through the model policy, so an owner-approved update record is
    applied exactly as every other route read applies it.
    """
    routine = model_policy.configured_assignment_for(role)
    routes = [Route(role, routine.provider, routine.model, routine.reasoning_effort, "routine")]
    deep = model_policy.task_assignment_for(role, routine.provider, "deep")
    if (deep.model, deep.reasoning_effort) != (routine.model, routine.reasoning_effort):
        routes.append(Route(role, deep.provider, deep.model, deep.reasoning_effort, "deep"))
    return tuple(routes)


def _runtime_token(provider: str) -> str:
    """The sign-in the runtime of ``provider`` selects now: the pool's choice, and nothing else.

    The choice is read with ``preview_runtime_selection`` in the scope the
    caller opened; it heals, stores, leases, counts and refreshes nothing. It is
    the only source. No legacy or environment resolver is asked, since those can
    load, heal, prune, refresh, lease or store a pool. No usable choice is ""
    and leaves the sign-in unproven; a store that cannot be read raises.
    """
    from agent.credential_pool import credential_pool_matches_provider, preview_runtime_selection
    from hermes_cli import runtime_provider

    entry, _borrowed = preview_runtime_selection(provider)
    if entry is not None:
        value = runtime_provider._pool_entry_api_key(entry)
        base_url = runtime_provider._pool_entry_base_url(entry)
        if value and credential_pool_matches_provider(provider, provider, base_url=base_url):
            return str(value).strip()
    return ""


def _gateway_token() -> str:
    """The Anthropic account the runtime selects."""
    return _runtime_token("anthropic")


def _build_token() -> str:
    from plugins.dashboard_auth.raphael_workspace.build_sign_in_file import read_build_token

    found = read_build_token()
    return found[0] if found is not None else ""


def _codex_token() -> str:
    """The account the openai-codex runtime selects (web_server.py:7087-7107)."""
    return _runtime_token("openai-codex")


def _anthropic_ids(token: str):
    from hermes_cli.models import _fetch_anthropic_models

    return _fetch_anthropic_models(api_key=token)


def _codex_ids(token: str):
    """The live account list only.

    ``get_codex_model_ids`` falls back to a local cache and built-in defaults
    when the account cannot be read, which would pass the account check for a
    version the account does not offer; an empty live answer is unreadable.
    """
    from hermes_cli.codex_models import _fetch_models_from_api

    return _fetch_models_from_api(token) or None


# (provider, sign-in) -> (reader of its value, reader of its live model ids).
# The value stays in memory: it is only ever handed to the reader or the probe.
_SIGN_INS = {
    ("anthropic", "gateway"): (_gateway_token, _anthropic_ids),
    ("anthropic", "build"): (_build_token, _anthropic_ids),
    ("openai-codex", "codex"): (_codex_token, _codex_ids),
}


def _held_value(provider: str, sign_in: str) -> str:
    reader = _SIGN_INS.get((provider, sign_in))
    return reader[0]() if reader is not None else ""


def _sign_in_value(provider: str, sign_in: str) -> str:
    value = _held_value(provider, sign_in)
    if not value:
        raise LookupError("the sign-in holds no value")
    return value


class _SignIn:
    """One sign-in a role uses: its name, and its value in memory only.

    Two sign-ins are the same account when their values are equal, which is
    compared here and nowhere else. Showing, copying or pickling one gives its
    name only, so a value never reaches a receipt, a log or a suggestion.
    """

    __slots__ = ("name", "value")

    def __init__(self, name: str, value: str):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "value", value)

    def __setattr__(self, _name, _value):
        raise AttributeError("a sign-in is read-only")

    def __eq__(self, other):
        return isinstance(other, _SignIn) and other.value == self.value

    def __hash__(self):
        return hash((_SignIn, self.value))

    def __repr__(self):
        return f"_SignIn({self.name!r})"

    def __str__(self):
        return self.name

    def __reduce__(self):
        return (str, (self.name,))


def _value_of(provider: str, sign_in) -> str:
    """The value of a proven sign-in, or of a named one in the current scope."""
    return sign_in.value if isinstance(sign_in, _SignIn) else _sign_in_value(provider, sign_in)


def _name_of(sign_in) -> str:
    return getattr(sign_in, "name", sign_in)


def _in_scope(home, secrets: dict, reader: Callable[[], str]) -> str:
    """``reader`` run in one profile's read-only scope: its home and its secrets."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home_token = set_hermes_home_override(home)
    secret_token = set_secret_scope(secrets)
    try:
        with _no_log_records():
            return (reader() or "").strip()
    finally:
        reset_secret_scope(secret_token)
        reset_hermes_home_override(home_token)


def _role_value(role: str, reader: Callable[[], str]) -> str:
    """What ``reader`` resolves in ``role``'s own scope, or "" when that is not proven.

    A secret the role's own sources lack falls through to this process's
    environment, which holds the planning profile's values. So for any other
    role the answer must stay the same when every secret only the planning
    profile defines is blanked; one that changes was borrowed, never the
    role's own.
    """
    from agent.secret_scope import build_profile_secret_scope
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home

    planner_home, home = get_hermes_home(), get_profile_dir(role)
    secrets = build_profile_secret_scope(home)
    value = _in_scope(home, secrets, reader)
    if home.resolve() == planner_home.resolve():
        return value
    masked = {name: "" for name in build_profile_secret_scope(planner_home) if name not in secrets}
    if not value or value != _in_scope(home, {**masked, **secrets}, reader):
        return ""
    return value


def _role_sign_ins(role: str, provider: str) -> tuple:
    """The sign-ins ``role`` itself uses for ``provider``: ``(sign-ins, "")`` or ``(None, why)``.

    Each role's gateway or codex sign-in is the pool's choice that
    ``preview_runtime_selection`` reads in the role's own read-only scope, held
    as a ``_SignIn``. The coding worker also uses the build sign-in when
    ``read_build_token`` finds one in its file; no resolver is asked.
    No usable choice is not proven, and neither is a choice whose store raises;
    the reason names the error's type only.
    """
    try:
        with _no_log_records():
            return _read_sign_ins(role, provider)
    except Exception as exc:
        logger.warning("model update check: a sign-in could not be read (%s)", type(exc).__name__)
        return None, f"The role's own sign-in for this provider could not be read ({type(exc).__name__})."


def _read_sign_ins(role: str, provider: str) -> tuple:
    """Once the coding worker's gateway sign-in is proven, a build sign-in in its file is its second one.

    A build value equal to the gateway's is the same account, so it is kept once.
    """
    from plugins.dashboard_auth.raphael_workspace.sandbox_dispatch import WORKER_PROFILE

    if provider == "openai-codex":
        value = _role_value(role, _codex_token)
        if not value:
            return None, "The role's own sign-in for this provider could not be proven."
        return (_SignIn("codex", value),), ""
    if provider != "anthropic":
        return None, "The check has no account list for this provider."
    gateway = _role_value(role, _gateway_token)
    if not gateway:
        return None, "The role's own sign-in for this provider could not be proven."
    sign_ins = (_SignIn("gateway", gateway),)
    if role == WORKER_PROFILE:
        build = _role_value(role, _build_token)
        if build:
            sign_ins = tuple(dict.fromkeys((*sign_ins, _SignIn("build", build))))
    return sign_ins, ""


_QUIET = threading.Lock()
_quiet = {"depth": 0, "prior": logging.NOTSET}


@contextmanager
def _no_log_records():
    """No log record is created anywhere while a shared helper holds a sign-in value.

    The shared account-list helpers log the raw text of a remote error
    (models.py:1798, codex_models.py:167), and that text can echo the sign-in
    the request carried. Records are switched off for the length of the call,
    so no handler, formatter or record factory ever sees it; the check then
    logs the error's type only.
    """
    with _QUIET:
        if _quiet["depth"] == 0:
            _quiet["prior"] = logging.root.manager.disable
            logging.disable(logging.CRITICAL)
        _quiet["depth"] += 1
    try:
        yield
    finally:
        with _QUIET:
            _quiet["depth"] -= 1
            if _quiet["depth"] == 0:
                logging.disable(_quiet["prior"])


class _AccountIds(tuple):
    """The ids one account lists, and the efforts its visible rows advertise.

    ``rows`` is ``((id, efforts), ...)``, one pair per visible row of the live
    list, in its order with duplicates kept; each ``efforts`` is already on the
    route's effort ladder and ``()`` is a row without level data. A reader that
    gives ids only, as the anthropic list does, has no rows.
    """

    def __new__(cls, ids=(), rows=()):
        listed = super().__new__(cls, ids)
        listed.rows = tuple(rows)
        return listed


def _account_model_ids(provider: str, sign_in) -> tuple:
    with _no_log_records():
        listed = _SIGN_INS[(provider, _name_of(sign_in))][1](_value_of(provider, sign_in))
    if listed is None:
        raise LookupError("the account list could not be read")
    return _AccountIds(listed, getattr(listed, "rows", ()))


def _route_efforts(provider: str, model: str) -> Optional[frozenset]:
    """The efforts the provider's adapter sends unchanged for ``model``; None when unknown.

    The anthropic adapter turns an effort it cannot send into another one (xhigh
    into max, or a fixed budget), so only the efforts it keeps count.
    """
    if provider == "anthropic":
        from agent import anthropic_adapter

        if not anthropic_adapter._supports_adaptive_thinking(model):
            return frozenset(anthropic_adapter.THINKING_BUDGET)
        efforts = {"low", "medium", "high", "max"}
        if anthropic_adapter._supports_xhigh_effort(model):
            efforts.add("xhigh")
        return frozenset(efforts)
    if provider == "openai-codex":
        from agent.reasoning_effort import codex_supported_efforts

        return frozenset(codex_supported_efforts(model))
    return None


def _capability_row(provider: str, model: str) -> Capability:
    """The capability row inventory.py:272 shows, without its defaults.

    A model the catalog does not know is unknown, never capable; the context
    window comes only from a catalog or override value, because the row's own
    200000 is a default when the catalog has none.
    """
    from agent.models_dev import get_model_capabilities, lookup_models_dev_context

    meta = get_model_capabilities(provider, model)
    if meta is None:
        return Capability(reasoning=None, context_window=None, efforts=None)
    return Capability(
        reasoning=bool(meta.supports_reasoning),
        context_window=lookup_models_dev_context(provider, model),
        efforts=_route_efforts(provider, model) if meta.supports_reasoning else frozenset(),
    )


def _refresh_catalog() -> bool:
    """One forced fetch of the catalog that ``_capability_row`` reads; True when the service answered.

    The fetch returns the held copy both when the service confirms it and when
    the service does not answer, so the answer is read from the module's own
    marks: an answer (new data or not modified) stamps the copy at its arrival
    and clears the retry backoff; a failure sets the backoff and leaves the
    stamp older than this call.
    """
    from agent import models_dev

    started = time.time()
    try:
        models_dev.fetch_models_dev(force_refresh=True)
    except Exception as exc:
        logger.warning("model update check: the model catalog could not be refreshed (%s)", type(exc).__name__)
        return False
    return models_dev._models_dev_cache_time >= started and models_dev._models_dev_retry_after == 0


def _probe_call(provider: str, model: str, sign_in, effort: str, question: str) -> ProbeReply:
    """One request on this sign-in and model, and nothing else; the caller disables fallbacks.

    The client is built for exactly this provider, model and sign-in value,
    not through ``call_llm``: with fallbacks disabled that pins a call to the
    planning profile's main route, which refuses the candidate or swaps its
    key. Nor through the shared auxiliary wrappers, which repeat a refused
    stream as a plain request, replace the output cap and the timeout, and log
    raw error text: the probe calls the provider adapters' public functions.
    The SDK never retries and a refusal ends the probe. Its HTTP client follows
    no redirect and sends no second request (``_one_request``), so a redirect
    ends the probe as failed too. No log record is made from the build of the
    client to the read of the reply, nested errors included
    (``_no_log_records``); the caller names only the error's type.
    """
    messages = [{"role": "user", "content": question}]
    reasoning = None if effort in _NO_EFFORT else {"enabled": True, "effort": effort}
    with _no_log_records():
        value = _value_of(provider, sign_in)
        if provider == "anthropic":
            return _anthropic_probe(model, value, messages, reasoning)
        if provider == "openai-codex":
            return _codex_probe(model, value, messages, reasoning)
    raise LookupError("the check has no probe for this provider")


# A real run's Codex probe must send its selected effort exactly; a practice run's probe is as it was.
_EXACT_EFFORT: ContextVar = ContextVar("model_update_check_exact_effort", default=True)
# The probe of a real run's candidate that rests on agreed effort levels must end in a confirmed completed
# response (``_CompletionWatch``); any other probe is as it was.
_COMPLETION_REQUIRED: ContextVar = ContextVar("model_update_check_completion_required", default=False)


def _wire_effort(request: Any) -> Optional[str]:
    """The reasoning effort a Responses request body carries; None when it carries none or is no JSON object."""
    try:
        reasoning = json.loads(request.content).get("reasoning")
        effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
    return effort if isinstance(effort, str) else None


def _one_request(client: Any, effort: Optional[str] = None) -> None:
    """Bind the probe client's own HTTP client to one request: no redirect, nothing sent again.

    The SDKs' HTTP clients follow redirects. Here a redirect answer comes back
    as it is, and the SDK raises on any answer that is no success. Any second
    request through this client (a redirect hop, a retry, a repeat) is refused
    before it is sent. A client whose HTTP client cannot be bound sends nothing.
    With a selected positive ``effort`` the one request must carry exactly that
    effort in its final body, or it is refused before it is sent.
    """
    import httpx

    http = getattr(client, "_client", None)
    if not isinstance(http, httpx.Client):
        raise LookupError("the probe's HTTP client cannot be bound to one request")
    sent = []

    def once(request) -> None:
        if sent:
            raise LookupError("the probe sends one request")
        sent.append(True)
        if effort is not None and _wire_effort(request) != effort:
            raise LookupError("the request does not carry the selected effort")

    http.follow_redirects = False
    http.event_hooks = {**http.event_hooks, "request": [*http.event_hooks["request"], once]}


class _CompletionWatch:
    """Whether the probe's one Responses call ended in a confirmed completed response.

    The Codex adapter builds its reply from the event stream and never looks at
    how the stream ended, so a failed or incomplete response, or a stream that
    just stops after some output, reads as a good answer. This sets ``create``
    on the probe client's own ``responses`` resource (the one the adapter calls),
    passes the SDK's stream on as it is and keeps only the verdict on its first
    terminal frame: a ``response.completed`` whose response is a clean
    envelope (``_completed``) that names no object but 'response' and has the
    id any lifecycle frame announced (an id that differs from it, or between
    two such frames, leaves the watch unconfirmed; no such frame is required).
    A reply that already is a completed response must be one too, with the
    status exactly 'completed'. A read that raises while one is checked leaves
    the watch unconfirmed for good. Nothing of a frame is kept but a digest of
    the announced id, so no frame, status, id or error text can reach a receipt
    or log.
    """

    _TERMINAL = ("response.completed", "response.incomplete", "response.failed")
    _LIFECYCLE = ("response.created", "response.in_progress", "response.queued")

    def __init__(self, client: Any) -> None:
        self.confirmed = False
        self._settled = False
        self._announced = None
        responses = client.responses
        create = responses.create

        def watched(*args: Any, **kwargs: Any) -> Any:
            reply = create(*args, **kwargs)
            if hasattr(reply, "output"):
                try:
                    self._settle(self._completed(reply, exact=True))
                except Exception:
                    self._settle(False)
                return reply
            return _WatchedStream(reply, self)

        responses.create = watched

    @staticmethod
    def _field(event: Any, name: str) -> Any:
        # As the adapter's own assembler reads an event: attribute first, then dict key.
        from agent.codex_runtime import _event_field

        return _event_field(event, name)

    @staticmethod
    def _digest(identifier: str) -> str:
        # surrogatepass: an id with a lone surrogate still compares (equal ids stay equal) instead of raising.
        return hashlib.sha256(identifier.encode("utf-8", "surrogatepass")).hexdigest()

    @classmethod
    def _completed(cls, response: Any, *, exact: bool = False) -> bool:
        """Whether ``response`` is a response object that shows a completed reply and no contradiction.

        It needs an id (a string with a character that is no whitespace), a status that is absent or
        'completed' (only 'completed' when ``exact``), and an error and incomplete details that are absent
        or null: a false value, 0, "", {} or [] contradicts as an error object does. An object that is
        named must be exactly 'response' (absent or null is no contradiction). The adapter takes no
        notice of any of it, so this is the one place that does.
        """
        if response is None or isinstance(response, (str, bytes, int, float, list, tuple)):
            return False
        identifier, status = cls._field(response, "id"), cls._field(response, "status")
        return (
            isinstance(identifier, str)
            and bool(identifier.strip())
            and (status == "completed" if exact else status in (None, "completed"))
            and cls._field(response, "error") is None
            and cls._field(response, "incomplete_details") is None
            and cls._field(response, "object") in (None, "response")
        )

    def _settle(self, confirmed: bool) -> None:
        if not self._settled:
            self._settled, self.confirmed = True, confirmed

    def _announce(self, event: Any) -> None:
        """Remember the first id a lifecycle frame announces; a bad id, or a later one that differs, refuses."""
        identifier = self._field(self._field(event, "response"), "id")
        if identifier is None:
            return
        if not (isinstance(identifier, str) and identifier.strip()):
            self._settle(False)
            return
        digest = self._digest(identifier)
        if self._announced is None:
            self._announced = digest
        elif digest != self._announced:
            self._settle(False)

    def see(self, event: Any) -> None:
        """Note ``event``; only the first terminal frame decides, as it does for the assembler."""
        if self._settled:
            return
        try:
            kind = self._field(event, "type")
            if kind in self._LIFECYCLE:
                self._announce(event)
                return
            if kind not in self._TERMINAL:
                return
            response = self._field(event, "response")
            self._settle(
                kind == "response.completed"
                and self._completed(response)
                and (self._announced is None or self._digest(self._field(response, "id")) == self._announced)
            )
        except Exception:
            self._settle(False)


class _WatchedStream:
    """The SDK's event stream, passed on as it is while the watch sees each frame.

    It has no ``output``: the adapter takes an object that has one for an
    already completed response and would not read the stream.
    """

    def __init__(self, stream: Any, watch: _CompletionWatch) -> None:
        self._stream = stream
        self._watch = watch

    def __iter__(self):
        for event in self._stream:
            self._watch.see(event)
            yield event

    def close(self) -> None:
        self._stream.close()


def _anthropic_probe(model: str, value: str, messages: list, reasoning: Optional[dict]) -> ProbeReply:
    """One plain ``messages.create``: max_tokens 8000, a 120 s transport timeout, no retry, no redirect."""
    from agent import anthropic_adapter
    from agent.anthropic_credentials import _is_oauth_token
    from agent.auxiliary_client import _ANTHROPIC_DEFAULT_BASE_URL

    kwargs = anthropic_adapter.build_anthropic_kwargs(
        model=model,
        messages=messages,
        tools=None,
        max_tokens=_PROBE_MAX_TOKENS,
        reasoning_config=reasoning,
        is_oauth=_is_oauth_token(value),
        base_url=_ANTHROPIC_DEFAULT_BASE_URL,
    )
    # A model with a manual thinking budget raises the cap; that is no short probe.
    if (kwargs.get("model"), kwargs.get("max_tokens")) != (model, _PROBE_MAX_TOKENS):
        raise LookupError("the request would not go to exactly this model with the probe's cap")
    # max_retries=0, and the timeout bounds read, write and pool (connect: 10 s).
    client = anthropic_adapter.build_anthropic_client(
        value, _ANTHROPIC_DEFAULT_BASE_URL, timeout=_PROBE_TIMEOUT_SECONDS
    )
    try:
        _one_request(client)
        sent = _clock()
        reply = anthropic_adapter.create_anthropic_message(client, kwargs, prefer_stream=False)
        seconds = _clock() - sent
    finally:
        client.close()
    if not isinstance(getattr(reply, "content", None), list):
        raise TypeError("the reply is not one message")
    usage = getattr(reply, "usage", None)
    return ProbeReply(
        text="".join(str(getattr(block, "text", "") or "") for block in reply.content
                     if getattr(block, "type", "") == "text"),
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        seconds=seconds,
    )


def _codex_probe(model: str, value: str, messages: list, reasoning: Optional[dict]) -> ProbeReply:
    """One streamed Responses request through the Codex client: no retry, no redirect, 120 s in total.

    The service refuses an output cap field, so the bound is the client's
    total timeout and the check's own clock (``_probe``). Where the check
    requires it (``_COMPLETION_REQUIRED``: the candidate rests on agreed effort
    levels) the reply must also have ended in a confirmed completed response
    (``_CompletionWatch``), or the probe fails: the adapter never looks at how
    the stream ended, and a failed or cut-off answer must not become what is
    learned.
    """
    from agent import auxiliary_client as aux

    client = aux._create_openai_client(
        api_key=value,
        base_url=aux._CODEX_AUX_BASE_URL,
        default_headers=aux._codex_cloudflare_headers(value),
        max_retries=0,
    )
    try:
        _one_request(client, reasoning["effort"] if reasoning is not None and _EXACT_EFFORT.get() else None)
        watch = _CompletionWatch(client) if _COMPLETION_REQUIRED.get() else None
        kwargs = aux._build_call_kwargs(
            "openai-codex",
            model,
            messages,
            max_tokens=_PROBE_MAX_TOKENS,
            timeout=_PROBE_TIMEOUT_SECONDS,
            reasoning_config=reasoning,
            base_url=aux._CODEX_AUX_BASE_URL,
        )
        if kwargs.get("model") != model or kwargs.get("timeout") != _PROBE_TIMEOUT_SECONDS:
            raise LookupError("the request would not go to exactly this model within the probe's time")
        completions = aux.CodexAuxiliaryClient(client, model).chat.completions
        sent = _clock()
        response = completions.create(**kwargs)
        seconds = _clock() - sent
        if watch is not None and not watch.confirmed:
            raise LookupError("the reply did not end in a confirmed completed response")
    finally:
        client.close()
    usage = getattr(response, "usage", None)
    return ProbeReply(
        text=str(response.choices[0].message.content or ""),
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        seconds=seconds,
    )


def _route_revision(role: str) -> str:
    from hermes_cli.config import profile_route_revision
    from hermes_cli.profiles import get_profile_dir

    return profile_route_revision(get_profile_dir(role))


def default_seams() -> Seams:
    return Seams(
        routes=_configured_routes,
        sign_ins=_role_sign_ins,
        account_models=_account_model_ids,
        capabilities=_capability_row,
        probe=_probe_call,
        route_revision=_route_revision,
        now=lambda: datetime.now(timezone.utc),
        refresh_catalog=_refresh_catalog,
    )


# ---------------------------------------------------------------------------
# Boards, the card and past suggestions
# ---------------------------------------------------------------------------


def _board_store(slug: str):
    """A board's own store. ``kanban_db_path`` would answer the worker's pin."""
    if slug == kb.DEFAULT_BOARD:
        return kb.kanban_home() / "kanban.db"
    return kb.board_dir(slug) / "kanban.db"


def _project_board(project_id: str) -> Optional[str]:
    """The board of ``project_id`` in the root registry, read-only.

    The registry sits beside the shared board at the root, never in the
    worker's profile home (see tools/kanban_tools.py).
    """
    from hermes_cli import projects_db

    path = kb.kanban_home() / "projects.db"
    if not path.exists():
        return None
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        project = projects_db.get_project(conn, project_id)
    finally:
        conn.close()
    if project is None or project.archived:
        return None
    return project.board_slug or project.slug


def _planning_card() -> _Card:
    """The card this worker was spawned for, read from its own pinned board."""
    from hermes_cli.profiles import get_active_profile_name, normalize_profile_name

    task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not task_id:
        raise UpdateCheckRefused(
            "the update check runs only inside the worker of a planning card"
        )
    with kb.connect_closing() as conn:
        task = kb.get_task(conn, task_id)
    if task is None:
        raise UpdateCheckRefused("the planning card was not found on its board")
    profile = normalize_profile_name(get_active_profile_name())
    if normalize_profile_name(task.assignee or "") != profile:
        raise UpdateCheckRefused("the planning card belongs to another profile")
    project_id = (task.project_id or "").strip()
    run_id = (os.environ.get("HERMES_KANBAN_RUN_ID") or "").strip()
    return _Card(
        task_id=task_id,
        run_id=int(run_id) if run_id.isdigit() else None,
        profile=profile,
        project_id=project_id,
        project_board=_project_board(project_id) if project_id else None,
    )


def _provenance_ref(card: _Card) -> str:
    return f"kanban-task:{card.task_id}"


def _past_suggestions(receipt: dict, card: _Card) -> dict:
    """``(provider, from, to) -> [(month, decision, undone)]`` from every board.

    ``undone`` is the owner decision of an accepted real suggestion whose own
    row carries exactly one Undo receipt, naming its pair, and exactly one
    accepted owner decision, which the Decisions screen named; any other
    suggestion has False. A decision that another suggestion row on any board
    also names marks nothing, nor does any decision when the decisions of a
    board cannot all be read. ``_prove_undos`` keeps a mark only where the
    record and the undo state prove the Undo of that decision. A suggestion
    this planning card filed, in any run, is also noted in the receipt's
    budget: the card files at most one.
    """
    past: dict = {}
    claims: Optional[dict] = {}  # owner decision -> the suggestion rows naming it; None when not all are read
    for meta in kb.list_boards(include_archived=True):
        slug = meta.get("slug")
        store = _board_store(slug) if slug else None
        if store is None or not store.exists():
            continue
        with kb.connect_closing(db_path=store) as conn:
            rows = conn.execute(
                "SELECT id, recommendation_subject_id, recommendation_decision, provenance_ref "
                "FROM tasks WHERE task_kind = 'recommendation' AND recommendation_subject_id LIKE ? "
                "ORDER BY rowid",
                (SUBJECT_PREFIX + "%",),
            ).fetchall()
            undos = _suggestion_events(conn, _ROLLED_BACK_KIND)
            decided = _suggestion_events(conn, _DECIDED_KIND)
        receipt["boards_read"].append(slug)
        named = {task_id: [_decision_named(payload) for payload in payloads]
                 for task_id, payloads in (decided or {}).items()}
        if decided is None or any(made is None for events in named.values() for made, _ref in events):
            claims = None
        elif claims is not None:
            for events in named.values():
                for owner_ref in {owner_ref for _made, owner_ref in events if owner_ref}:
                    claims[owner_ref] = claims.get(owner_ref, 0) + 1
        for task_id, subject, decision, ref in rows:
            if ref == _provenance_ref(card):
                receipt["budget"]["filed_before"].append(
                    {"board": slug, "task_id": task_id, "subject_id": subject}
                )
            parts = str(subject).split(":")
            if len(parts) == 5:
                pair = tuple(parts[1:4])
                accepted = [owner_ref for made, owner_ref in named.get(task_id, ()) if made == "accepted"]
                receipted = _names_pair((undos or {}).get(task_id), pair)
                undone = decision == "accepted" and pair[1] != pair[2] and receipted and len(accepted) == 1
                past.setdefault(pair, []).append((parts[4], decision, undone and accepted[0] or False))
    for decisions in past.values():
        decisions[:] = [
            (month, decision, undone if claims is not None and claims.get(undone) == 1 else False)
            for month, decision, undone in decisions
        ]
    return past


def _suggestion_events(conn: sqlite3.Connection, kind: str) -> Optional[dict]:
    """``suggestion id -> [payload text]``: the ``kind`` events on one board's own suggestion rows.

    None when the read fails, which proves no Undo: the suggestions keep their holds.
    """
    try:
        rows = conn.execute(
            "SELECT task_events.task_id, task_events.payload FROM task_events "
            "JOIN tasks ON tasks.id = task_events.task_id "
            "WHERE task_events.kind = ? AND tasks.task_kind = 'recommendation' "
            "AND tasks.recommendation_subject_id LIKE ? ORDER BY task_events.id",
            (kind, SUBJECT_PREFIX + "%"),
        ).fetchall()
    except sqlite3.Error:
        return None
    found: dict = {}
    for task_id, payload in rows:
        found.setdefault(task_id, []).append(payload)
    return found


def _decision_named(payload: Any) -> tuple:
    """``(decision, owner decision)`` of one owner decision event; ``(None, None)`` when it cannot be read.

    The owner decision is the one the Decisions screen names after its exact
    prefix; it is None when the event names none, as an operator decision
    does, or an empty or blank one.
    """
    try:
        event = json.loads(payload)
    except (TypeError, ValueError, RecursionError):
        return None, None
    if not isinstance(event, dict) or not isinstance(event.get("decision"), str):
        return None, None
    screen = event.get("owner_screen_ref")
    if not isinstance(screen, str) or not screen.startswith(_DECISIONS_SCREEN):
        return event["decision"], None
    owner_ref = screen[len(_DECISIONS_SCREEN):]
    return event["decision"], (owner_ref if owner_ref.strip() else None)


def _names_pair(payloads: Optional[list], pair: tuple) -> bool:
    """Whether a row's Undo receipts are exactly one, and it names ``pair``; an unparsable one names nothing."""
    if payloads is None or len(payloads) != 1:
        return False
    try:
        payload = json.loads(payloads[0])
    except (TypeError, ValueError, RecursionError):
        return False
    return isinstance(payload, dict) and (
        payload.get("provider"), payload.get("from_model"), payload.get("to_model")
    ) == pair


def _undo_pending() -> bool | str:
    """Whose Undo may still be pending: False for none, the owner decision its state names, or True for any.

    Its state file being there means an Undo is pending; a state that cannot
    be read, or names no decision in its entry, may be any decision's.
    """
    try:
        path = model_policy._model_update_undo_path()
        path.lstat()
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return True
    entry = state.get("entry") if isinstance(state, dict) else None
    owner_ref = entry.get("decision_ref") if isinstance(entry, dict) else None
    return owner_ref if isinstance(owner_ref, str) and owner_ref.strip() else True


def _prove_undos(past: dict, updates: tuple) -> None:
    """Keep an ``undone`` mark only where the current record and the undo state prove the Undo of its decision.

    The record holds exactly one entry of that decision, of the same pair and
    rolled back; the pair has no active entry; and no Undo of that decision,
    or of a decision the undo state does not name, is pending. The undo state
    is read once, after the boards and the record: an Undo writes its receipt
    before it removes its state, and removes it only once its whole outcome
    was read back.
    """
    pending = None
    for pair, decisions in past.items():
        if not any(undone for _month, _decision, undone in decisions):
            continue
        if pending is None:
            pending = _undo_pending()
        active = any(update["state"] == "active" for update in updates
                     if (update["provider"], update["from_model"], update["to_model"]) == pair)
        for index, (month, decision, undone) in enumerate(decisions):
            if not undone:
                continue
            entries = [(update["provider"], update["from_model"], update["to_model"], update["state"])
                       for update in updates if update["decision_ref"] == undone]
            if active or pending is True or pending == undone or entries != [(*pair, "rolled_back")]:
                decisions[index] = (month, decision, False)


def _blocked_by_past(decisions: list, month: str, practice: bool) -> Optional[str]:
    """Why an earlier suggestion of the same pair stops filing it now, or None.

    A rejected or accepted pair is never asked again; a deferred pair is asked
    again only in a new month, which is why the month is part of the subject
    id. An accepted pair whose Undo is proved counts as deferred: it is held
    through its own offer month, never from the month the Undo completed (the
    Founder's Later rule of 2026-12-01). For a real pair a month is new only
    after every month it was held in: a filing whose own UTC month is behind
    a stored, well-formed one is held as in that month, so a backdated filing
    never asks again what Later held. A practice pair is asked again
    whenever no practice of it is waiting or was filed this month.
    """
    seen = {decision for _month, decision, undone in decisions if not undone}
    if not practice:
        for decision in ("rejected", "accepted"):
            if decision in seen:
                return f"{decision}_before"
    if "pending" in seen:
        return "waiting_for_owner"
    for past_month, decision, _undone in decisions:
        if past_month == month or (not practice and _MONTH_RE.fullmatch(past_month) and past_month > month):
            return f"{decision}_this_month"
    return None


# ---------------------------------------------------------------------------
# Candidates and the three checks
# ---------------------------------------------------------------------------


def _version(model: str) -> tuple:
    """The version digits of ``model`` as numbers, in order."""
    return tuple(
        int(number)
        for part in model.split("-")
        if _VERSION_PART_RE.fullmatch(part)
        for number in part.split(".")
    )


def _is_newer(candidate: str, model: str) -> bool:
    """Same family and a higher version, by the update record's own family rule.

    The approved update record accepts only a pair whose ids differ in their
    version parts (``model_policy._model_family``), so the check uses that rule
    and no suggestion is filed that Update could not record. A same-family id
    is never a forbidden one, because the current model is admitted. A dated
    snapshot of the current id is the same version, not a newer one.
    """
    return (
        candidate != model
        and not candidate.startswith(model + "-")
        and model_policy._model_family(candidate) == model_policy._model_family(model)
        and _version(candidate) > _version(model)
    )


def _models_in_use(routes: list, roles: tuple) -> list:
    """One entry per model, ranked by role order and then deep before routine."""
    found: dict = {}
    for route in routes:
        rank = (roles.index(route.role), _TIER_RANK.get(route.tier, len(_TIER_RANK)))
        entry = found.setdefault(
            (route.provider, route.model),
            _Model(route.provider, route.model, rank, [], {}),
        )
        entry.rank = min(entry.rank, rank)
        if route.role not in entry.roles:
            entry.roles.append(route.role)
        # Every effort the role runs this model at: its routine and deep lanes.
        efforts = entry.efforts.setdefault(route.role, [])
        if route.effort not in efforts:
            efforts.append(route.effort)
    for entry in found.values():
        entry.roles.sort(key=roles.index)
    return sorted(found.values(), key=lambda entry: entry.rank)


_SWITCH = threading.Lock()
_switch: dict = {"depth": 0, "prior": None}


@contextmanager
def _fallbacks_disabled():
    """Disable fallbacks for one probe and leave the worker's env as it was.

    ``disable_fallbacks_for_process`` is a one-way latch, so the probe uses the
    environment switch every model call honours and restores it afterwards.
    """
    name = fallback_config.FALLBACKS_DISABLED_ENV
    with _SWITCH:
        if _switch["depth"] == 0:
            _switch["prior"] = os.environ.get(name)
            os.environ[name] = "1"
        _switch["depth"] += 1
    try:
        yield
    finally:
        with _SWITCH:
            _switch["depth"] -= 1
            if _switch["depth"] == 0:
                if _switch["prior"] is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = _switch["prior"]


def _answered(text: Optional[str]) -> bool:
    """The whole reply is the number the probe asks for, as it asks for it.

    "45", "45." or " 45 " pass. A reply that only contains the number, such as
    a contradiction, a negation or an explanation, fails, and so does a near
    match such as "-45" or "45.0".
    """
    return _ANSWER_RE.fullmatch(text or "") is not None


def _probe(seams: Seams, provider: str, model: str, sign_in, effort: str, label: str,
           require_completion: bool = False) -> dict:
    """One probe's result; a reply after ``_PROBE_TIMEOUT_SECONDS`` by the check's clock fails.

    The clock runs from the send to the reply when the probe times its own
    send (``ProbeReply.seconds``), so a slow first build of a client is no
    late reply; otherwise it runs over the whole call.

    With ``require_completion`` a Codex probe fails unless its reply ended in a
    confirmed completed response (``_codex_probe``). It reaches the probe through
    ``_COMPLETION_REQUIRED``, set only around ``seams.probe``, so that the
    ``Seams.probe`` signature stays as it is.
    """
    started = _clock()
    result = {"sign_in": label, "passed": False, "input_tokens": 0, "output_tokens": 0}
    reply = None
    token = _COMPLETION_REQUIRED.set(require_completion)
    try:
        with _fallbacks_disabled():
            reply = seams.probe(provider, model, sign_in, effort, PROBE_QUESTION)
    except Exception as exc:
        # The type only: an error text can carry what a sign-in returned.
        logger.warning("model update check: a probe failed (%s)", type(exc).__name__)
        result["error"] = type(exc).__name__
    else:
        result.update(
            passed=_answered(reply.text),
            input_tokens=int(reply.input_tokens),
            output_tokens=int(reply.output_tokens),
        )
    finally:
        _COMPLETION_REQUIRED.reset(token)
    seconds = _clock() - started
    if reply is not None and reply.seconds is not None:
        seconds = reply.seconds
    result["seconds"] = round(seconds, 3)
    if seconds > _PROBE_TIMEOUT_SECONDS:
        # Too late to count, however it reads; the tokens it cost stay recorded.
        result.update(passed=False, late=True)
    return result


def _needed_efforts(model: _Model) -> list:
    """Every exact effort an affected role runs ``model`` at, sorted; no effort is not one."""
    return sorted({effort for efforts in model.efforts.values() for effort in efforts
                   if effort not in _NO_EFFORT})


# Providers whose live account list advertises the efforts each version accepts.
# Every other provider's path is unchanged.
_ADVERTISED_EFFORTS = ("openai-codex",)
# Why the account lists' agreement refuses a new version, for the receipt's own reason field.
_EFFORT_REFUSALS = {
    "efforts_disagree": "The account lists disagree on which efforts the new version accepts, "
                        "so it is not offered.",
    "efforts_unproven": "An account list could not be read, so the efforts the new version "
                        "accepts are not proven.",
}
_EFFORT_RESULTS = frozenset({*_EFFORT_REFUSALS, "effort_not_offered"})


def _effort_facts(models: list, read: dict, lists: dict, provider: str, to_model: str) -> list:
    """The normalized list facts on ``to_model``: one per distinct proven account of its predecessors.

    A predecessor is a model of ``provider`` in use that ``to_model`` is newer
    than; each of its proven roles' accounts counts, even when another of its
    roles is unproven and it cannot be offered anything. A fact is None when
    that account's list could not be read, else the efforts each of its
    visible rows for ``to_model`` advertises, duplicates kept. No sign-in,
    account or raw answer leaves here.
    """
    facts, seen = [], set()
    for index, model in enumerate(models):
        if model.provider != provider or index not in read or not _is_newer(to_model, model.model):
            continue
        for _label, sign_in, _roles in _accounts(model):
            if sign_in in seen:
                continue
            seen.add(sign_in)
            ids, rows = lists[(provider, sign_in)]
            facts.append(None if ids is None else tuple(levels for slug, levels in rows if slug == to_model))
    return facts


def _agreement(facts: list) -> tuple:
    """The one effort decision on a new version, from its list facts: ``(outcome, agreed efforts)``.

    Nonempty advertised sets that differ refuse it, even beside an unreadable
    list. Otherwise an unreadable list leaves it unproven: it is not a list
    without level data. Otherwise the one nonempty set is agreed; and when no
    row advertises a level the route's name rule decides, as before.
    """
    sets = {frozenset(levels) for fact in facts if fact is not None for levels in fact if levels}
    if len(sets) > 1:
        return "efforts_disagree", None
    if any(fact is None for fact in facts):
        return "efforts_unproven", None
    if sets:
        return "agreed", next(iter(sets))
    return "unadvertised", None


def _projection(agreement: Optional[tuple]) -> tuple:
    """The agreed advertised efforts on the Codex effort vocabulary, in its order; ``()`` without an agreed set.

    A level the vocabulary lacks (``minimal``, ``ultra``) is no evidence and is
    dropped, so it never reaches the learned record's ``efforts`` or ``refused``.
    """
    from agent.reasoning_effort import CODEX_GPT56_EFFORTS

    if agreement is None or agreement[0] != "agreed":
        return ()
    return tuple(effort for effort in CODEX_GPT56_EFFORTS if effort in agreement[1])


def _effort_refusal(model: _Model, agreement: Optional[tuple]) -> Optional[dict]:
    """The compatibility record when the lists' agreement refuses the candidate, else None.

    It only ever refuses: a candidate it lets through still needs the capability row's check.
    An agreed set counts through its projection (``_projection``); one that projects to no
    effort the route can send supplies no effort evidence, so it refuses the candidate.
    """
    if agreement is None:
        return None
    outcome, _agreed = agreement
    needed = _needed_efforts(model)
    if outcome in _EFFORT_REFUSALS:
        return {"effort": None, "context": None, "efforts": needed, "result": outcome,
                "reason": _EFFORT_REFUSALS[outcome]}
    if outcome != "agreed":
        return None
    projection = _projection(agreement)
    if not projection:
        return {"effort": False, "context": None, "efforts": needed, "result": "effort_not_offered",
                "reason": "The account lists advertise no effort level the new version can be sent."}
    missing = [effort for effort in needed if effort not in projection]
    if not missing:
        return None
    return {"effort": False, "context": None, "efforts": needed, "result": "effort_not_offered",
            "reason": "The account lists do not offer the effort a role uses: " + ", ".join(missing) + "."}


def _compatibility(model: _Model, new: Capability, old: Capability, projection: tuple = ()) -> dict:
    """The local check: True, False or None (unknown) per property, and why it stops.

    Every exact effort an affected role runs this model at must be one the
    candidate's route accepts, and the candidate's context window must be
    known and not smaller than the current model's known one. A nonempty
    ``projection`` (``_projection``) is the candidate's effort evidence in
    place of the name rule, but only for a row that is known to reason.
    """
    needed = _needed_efforts(model)
    found = {"effort": None, "context": None, "efforts": needed, "result": "compatible", "reason": ""}
    if new.reasoning is None:
        found.update(result="capability_unknown",
                     reason="The catalog has no capability row for the new version.")
        return found
    efforts = frozenset(projection) if projection and new.reasoning else new.efforts
    if needed and efforts is None:
        found.update(result="effort_unknown",
                     reason="The catalog does not show which efforts the new version accepts.")
        return found
    missing = [effort for effort in needed if effort not in (efforts or ())]
    found["effort"] = not missing
    if missing:
        found.update(result="effort_unsupported",
                     reason="The new version does not accept the effort a role uses: " + ", ".join(missing) + ".")
        return found
    if new.context_window is None or old.context_window is None:
        found.update(result="context_unknown",
                     reason="The catalog does not show the context window of the new or the current version.")
        return found
    found["context"] = new.context_window >= old.context_window
    if not found["context"]:
        found.update(result="context_smaller",
                     reason="The new version has a smaller context window than the current one.")
    return found


def _check(seams: Seams, model: _Model, to_model: str, accounts: list, listed: dict,
           blocked: Optional[str], catalog: dict, agreement: Optional[tuple] = None) -> Optional[dict]:
    """Run the three checks on one candidate, stopping at the first that fails.

    ``agreement`` is the account lists' one effort decision on ``to_model``
    (``_agreement``); it can refuse the candidate after the account check, and
    never lets it skip the capability row's check. None when the run's one
    catalog refresh, made before its first capability read, failed: no
    candidate is judged from an old copy of the catalog.

    A candidate that rests on an agreed set (``_projection`` not empty: the case
    where the run writes the learned record) has each account's probe also
    required to end in a confirmed completed response, so that nothing is
    learned from an answer that failed or was cut off.
    """
    provider = model.provider
    checked = {
        "provider": provider,
        "from_model": model.model,
        "to_model": to_model,
        "roles": list(model.roles),
        "result": None,
        "account": {label: to_model in (listed[label] or ()) for label, _, _ in accounts},
        "compatibility": {"effort": None, "context": None},
        "probe": [],
        "route_revisions": {role: seams.route_revision(role) for role in model.roles},
    }
    refused = _effort_refusal(model, agreement)
    if blocked is not None or not all(checked["account"].values()):
        checked["result"] = "not_listed" if blocked is None else blocked
        if refused is not None and refused["result"] == "efforts_disagree":
            # A hold or the account check refused it first; its known disagreement still shows here.
            del refused["result"]
            checked["compatibility"] = refused
        return checked
    if refused is not None:
        checked["result"] = refused.pop("result")
        checked["compatibility"] = refused
        return checked
    if "refreshed" not in catalog:
        catalog["refreshed"] = seams.refresh_catalog() is True
    if not catalog["refreshed"]:
        return None
    projection = _projection(agreement)
    compatibility = _compatibility(model, seams.capabilities(provider, to_model),
                                   seams.capabilities(provider, model.model), projection)
    checked["compatibility"] = compatibility
    if compatibility["result"] != "compatible":
        # Unknown is not a pass: every property must be proven before the probe.
        checked["result"] = compatibility.pop("result")
        return checked
    compatibility.pop("result")
    for label, sign_in, roles in accounts:
        probed = _probe(seams, provider, to_model, sign_in, model.efforts[roles[0]][0], label,
                        require_completion=bool(projection))
        checked["probe"].append(probed)
        if not probed["passed"]:
            checked["result"] = "probe_failed"
            return checked
    checked["result"] = "passed"
    return checked


def _list_ids(seams: Seams, provider: str, sign_in, label: str) -> tuple:
    """One account's list: ``(ids, rows)``; ids are None when it could not be read.

    ``rows`` are the visible rows' advertised efforts (``_AccountIds.rows``), or
    ``()`` when the reader gives ids only.
    """
    try:
        listed = seams.account_models(provider, sign_in)
        return frozenset(listed), tuple(getattr(listed, "rows", ()))
    except Exception as exc:
        logger.warning(
            "model update check: the %s account list could not be read (%s)",
            label, type(exc).__name__,
        )
        return None, ()


def _read_lists(seams: Seams, model: _Model, entry: dict, lists: dict, compared: bool = False) -> Optional[tuple]:
    """Prove every role's own sign-ins, then read each distinct account's list once.

    ``(accounts, listed)``: listed maps each account's label to its ids, None
    when unreadable. None when a role's sign-in is not proven; ``entry`` then
    says why. ``lists`` keeps each account's one answer for the whole run.
    When the run ``compared`` the efforts the lists advertise, the model stays
    unproven but its other roles are still proven, and their own accounts
    listed, for the one effort decision on each new version only.
    """
    proven = True
    for role in model.roles:
        names, why = seams.sign_ins(role, model.provider)
        if names is None:
            if proven:
                entry.update(result="sign_in_unproven", reason=why, role=role)
            if not compared:
                return None
            proven = False
            continue
        model.sign_ins[role] = tuple(names)
    accounts = _accounts(model)
    if proven:
        # Every role is proven: each distinct account is listed and probed once.
        entry["sign_ins"] = [{"sign_in": label, "roles": roles} for label, _, roles in accounts]
    for label, sign_in, _ in accounts:
        if (model.provider, sign_in) not in lists:
            lists[(model.provider, sign_in)] = _list_ids(seams, model.provider, sign_in, label)
    if not proven:
        return None
    return accounts, {label: lists[(model.provider, sign_in)][0] for label, sign_in, _ in accounts}


def _accounts(model: _Model) -> list:
    """The distinct accounts the model's proven roles use, in role order: ``(label, sign-in, roles)``.

    Roles share an account only when their sign-ins are equal in memory. The
    label is the sign-in's name, with its first role added when distinct
    accounts of this model share that name.
    """
    groups: dict = {}
    for role in model.roles:
        for sign_in in model.sign_ins.get(role, ()):
            roles = groups.setdefault(sign_in, [])
            if role not in roles:
                roles.append(role)
    names = [_name_of(sign_in) for sign_in in groups]
    return [
        (name if names.count(name) == 1 else f"{name}:{roles[0]}", sign_in, roles)
        for name, (sign_in, roles) in zip(names, groups.items())
    ]


def _held_now(card: _Card, pair: tuple, month: str, proved: frozenset) -> Optional[str]:
    """The hold that stands on ``pair`` now, or None while nothing holds it.

    Read again at every real filing step, after the slow checks, as ``_run``
    first read it: the record, every board's suggestions with their Undo
    receipts and owner decisions, then the undo state. Each owner decision in
    ``proved``, the Undos a re-offer rests on, must still be proved undone;
    then the pair's past holds and an active update to its version are
    decided again, for a first offer as for a re-offer. A record that cannot
    be read proves no Undo, so a re-offer's acceptance keeps its own hold;
    with no Undo to prove, it raises as at the first read, and no hold is
    named. The first read stays the one the receipt reports.
    """
    try:
        updates = model_policy.read_model_updates()
    except model_policy.EnrollmentUnavailable:
        if not proved:
            raise
        return "accepted_before"
    past = _past_suggestions({"boards_read": [], "budget": {"filed_before": []}}, card)
    _prove_undos(past, updates)
    decisions = past.get(pair, [])
    if not proved <= {undone for _month, _decision, undone in decisions}:
        return "accepted_before"
    blocked = _blocked_by_past(decisions, month, False)
    if blocked is None and any(update["state"] == "active" and (update["provider"], update["to_model"])
                               == (pair[0], pair[2]) for update in updates):
        blocked = "already_approved"
    return blocked


def _learned_key(provider: str, model: str) -> str:
    """The key the effort record reader looks ``model`` up by: lower-case bare slug, no ``-900k`` suffix."""
    bare = model.strip().lower().rsplit("/", 1)[-1]
    if bare.endswith("-900k"):
        bare = bare[: -len("-900k")]
    return f"{provider}:{bare}"


def _learned_entry(projection: tuple, moment: datetime) -> dict:
    """One record entry: the projection accepted, the vocabulary's other levels refused, no thinking proof."""
    from agent.reasoning_effort import CODEX_GPT56_EFFORTS

    stamp = moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)
    return {
        "efforts": list(projection),
        "refused": [effort for effort in CODEX_GPT56_EFFORTS if effort not in projection],
        "thinking": {"adaptive": None, "manual": None, "disable": None},
        "source": "account_list",
        "observed_at": int(stamp.timestamp()),
    }


def _refuse_constant(name: str) -> Any:
    raise ValueError("not a JSON value")


# The record is read as strictly as it is written: no NaN or Infinity, and a number keeps its text as a
# 1-tuple, so no float or digit limit can change or refuse a member this code never looks at.
_RECORD_JSON = json.JSONDecoder(
    parse_constant=_refuse_constant, parse_int=lambda text: (text,), parse_float=lambda text: (text,),
)
_SPACE = re.compile(r"[ \t\n\r]*")
# A missing record starts as an empty version 1 record, laid out as ``json.dumps(..., indent=2)`` lays it out.
_NO_RECORD = '{\n  "schema_version": 1,\n  "models": {\n  }\n}\n'


def _members(text: str, start: int) -> list:
    """(key, value start, value end) of each member of the object that opens at ``start`` in valid JSON ``text``."""
    def skip(at: int) -> int:
        return _SPACE.match(text, at).end()

    found, at = [], skip(start + 1)
    while text[at] != "}":
        key, at = _RECORD_JSON.raw_decode(text, at)
        begin = skip(skip(at) + 1)
        end = _RECORD_JSON.raw_decode(text, begin)[1]
        found.append((key, begin, end))
        at = skip(end)
        if text[at] == ",":
            at = skip(at + 1)
    return found


def _with_entry(text: str, key: str, body: str) -> str:
    """``text`` with the entry ``body`` of ``key`` where the reader finds it (the last); no other character moves."""
    opening = [begin for name, begin, _end in _members(text, _SPACE.match(text, 0).end()) if name == "models"][-1]
    members = _members(text, opening)
    body = body.replace("\n", "\n    ")
    for name, begin, end in reversed(members):
        if name == key:
            return text[:begin] + body + text[end:]
    at = members[-1][2] if members else opening + 1
    added = ("," if members else "") + "\n    " + json.dumps(key, ensure_ascii=False) + ": " + body
    return text[:at] + added + text[at:]


@contextmanager
def _bounded_lock(path: Any, seconds: float):
    """``cross_process_init_lock`` that also refuses a lock taken after its deadline.

    The helper checks the time only after a failed try, so a poll that outlasts
    the bound can end in a lock it never measured. A bound of zero or less is
    one try there, and cannot be late here. Only the learned-record lock uses
    this: the filing guard keeps the shared helper's own bound on purpose, so a
    competing filing never stops an otherwise eligible offer on a path this
    card leaves unchanged.
    """
    started = time.monotonic()
    with cross_process_init_lock(path, timeout_seconds=seconds, required=True):
        if seconds > 0 and time.monotonic() >= started + seconds:
            raise InitLockUnavailable("the lock was taken only after its deadline")
        yield


def _replace_strictly(target: Any, payload: bytes, expected: Any) -> None:
    """Put ``payload`` at ``target`` by staging a whole file beside it and one ``os.replace``.

    The staged file is written, flushed, synchronized and closed, then read
    back: it must parse strictly (``_RECORD_JSON``) as ``expected``. Only then
    is it replaced. A failure at any step removes the staged file and
    re-raises, with the former bytes (or no file) still at ``target``. No
    copy, truncation, in-place write, second replace or fresh resolution of
    the path follows a refused replace: this is not ``utils.atomic_replace``.
    """
    descriptor, staged = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        with open(staged, "rb") as handle:
            if _RECORD_JSON.decode(handle.read().decode("utf-8")) != expected:
                raise ValueError("the staged record is not the former record with only the destination replaced")
        os.replace(staged, target)
    except BaseException:
        with suppress(OSError):
            os.unlink(staged)
        raise


def _write_learned(provider: str, model: str, projection: tuple, moment: datetime) -> bool:
    """Write ``model``'s agreed levels to the learned effort record; False when they could not be saved.

    The reader's path is resolved once, with a missing leaf allowed, and that
    one path is the lock key, the read path and the replacement target. The
    required sibling lock must be held within ``_FILING_GUARD_SECONDS`` of the
    attempt, or nothing is read or written. Under it a missing record starts
    as an empty version 1 record; an existing one must be strict JSON (no NaN
    or Infinity) in UTF-8, an object with the integer ``schema_version`` 1 and
    an object at ``models``, or nothing is written. Only the destination's own
    entry is spliced into the record's text: every other member keeps the
    exact text it was written in. The staged file is read back and must be
    the former record with only that entry replaced. Nothing but the
    failure's type is logged.
    """
    from agent import model_effort_record

    try:
        target = model_effort_record.record_path().resolve()
        entry = _learned_entry(projection, moment)
        if not 0 <= entry["observed_at"] <= 253_402_300_799:
            raise ValueError("the filing moment is outside the record's range")
        with _bounded_lock(target, _FILING_GUARD_SECONDS):
            try:
                text = target.read_bytes().decode("utf-8")
            except FileNotFoundError:
                text = _NO_RECORD
            record = _RECORD_JSON.decode(text)
            if not isinstance(record, dict) or record.get("schema_version") != ("1",) \
                    or not isinstance(record.get("models"), dict):
                raise ValueError("the record is not a version 1 record")
            key = _learned_key(provider, model)
            body = json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False)
            record["models"][key] = _RECORD_JSON.decode(body)
            _replace_strictly(target, _with_entry(text, key, body).encode("utf-8"), record)
    except Exception as exc:
        logger.warning("model update check: the learned effort record could not be saved (%s)", type(exc).__name__)
        return False
    return True


def _file(card: _Card, checked: dict, month: str, practice: bool, now: Callable[[], datetime],
          proved: frozenset = frozenset(), projection: tuple = ()) -> Optional[dict | str | bool]:
    """File the one suggestion, or None when this planning card already filed one.

    The budget check and the new row share one write transaction on the
    project's board, so of two runs of the card at the same time only one
    files; the other sees the first one's row. A real filing first takes the
    one filing guard every real check on every Project shares, and keeps it
    until that transaction commits or rolls back; it waits at most
    ``_FILING_GUARD_SECONDS``, then raises, and nothing is filed. Practice
    takes no guard. After the budget check, the filing moment is read once
    from the run's clock ``now``, and stamps the row. Every real filing is
    then decided again in that transaction on fresh reads, under the guard,
    so any Project's filing before it is seen: a first offer as a re-offer
    that proved Undos made eligible (``proved`` names their owner decisions).
    A real filing decides its holds and its subject on the filing moment's
    UTC month, never on ``month``, the month its run started in; practice
    keeps ``month``. The result of a hold that stands now is returned
    instead, and nothing is filed; a record that cannot be read then raises,
    as at the first read. A nonempty ``projection`` (the agreed efforts the
    candidate rests on) is written to the learned effort record after the
    last hold check and before the insert, still under the guard; False is
    returned, and nothing is filed, when that write fails.
    """
    pair = (checked["provider"], checked["from_model"], checked["to_model"])
    evidence = dict(_PRACTICE_EVIDENCE if practice else _EVIDENCE)
    # Accepting a real update changes the route new work runs on; a practice
    # one changes nothing.
    evidence["schema_version"] = 1
    evidence["requested_scope"] = {
        flag: flag == "production_effect" and not practice
        for flag in kb.RECOMMENDATION_SCOPE_FLAGS
    }
    guard = nullcontext() if practice else cross_process_init_lock(
        kb.kanban_home() / "kanban" / "model-update-filing", timeout_seconds=_FILING_GUARD_SECONDS, required=True,
    )
    with guard, kb.connect_closing(db_path=_board_store(card.project_board)) as conn, kb.write_txn(conn):
        spent = conn.execute(
            "SELECT 1 FROM tasks WHERE task_kind = 'recommendation' AND provenance_ref = ? "
            "AND recommendation_subject_id LIKE ? LIMIT 1",
            (_provenance_ref(card), SUBJECT_PREFIX + "%"),
        ).fetchone()
        if spent is not None:
            return None
        moment = now()
        if not practice:
            month = moment.strftime("%Y-%m")
        held = None if practice else _held_now(card, pair, month, proved)
        if held is not None:
            return held
        if projection and not practice and not _write_learned(pair[0], pair[2], projection, moment):
            return False
        subject = SUBJECT_PREFIX + ":".join((*pair, month))
        task_id = kb.create_recommendation(
            conn,
            project_id=card.project_id,
            target_profile=checked["roles"][0],
            recommendation_kind=RECOMMENDATION_KIND,
            recommendation_subject_id=subject,
            recommendation_label=_PRACTICE_TITLE if practice else OWNER_TITLE,
            recommendation_rationale=_PRACTICE_REASON if practice else OWNER_REASON,
            recommendation_evidence=evidence,
            provenance_authority=f"hermes-profile:{card.profile}",
            provenance_ref=_provenance_ref(card),
            provenance_observed_at=int(moment.timestamp()),
        )
    return {
        "board": card.project_board,
        "task_id": task_id,
        "subject_id": subject,
        "target_profile": checked["roles"][0],
    }


def _write_receipt(card: _Card, receipt: dict) -> None:
    """One ``model_update_checked`` event on the card, under its own run."""
    with kb.connect_closing() as conn:
        with kb.write_txn(conn):
            kb._append_event(conn, card.task_id, RECEIPT_KIND, receipt, run_id=card.run_id)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _candidates(model: _Model, listed: dict, practice: bool) -> list:
    if practice:
        return [model.model]
    seen = set().union(*(ids or () for ids in listed.values()))
    newer = [candidate for candidate in seen if _is_newer(candidate, model.model)]
    return sorted(newer, key=lambda candidate: (_version(candidate), candidate), reverse=True)


def _run(seams: Seams, card: _Card, practice_role: Optional[str], receipt: dict) -> None:
    month, practice = receipt["month"], practice_role is not None
    roles = model_policy.admitted_profile_ids()
    if card.project_board is None:
        receipt["reason"] = "The planning card has no open project to file a suggestion in."
        return
    if practice and practice_role not in roles:
        receipt["reason"] = "The practice role is not one of the team's roles."
        return
    routes = []
    for role in (practice_role,) if practice else roles:
        try:
            routes.extend(seams.routes(role))
        except (ValueError, OSError, LookupError, model_policy.EnrollmentUnavailable) as exc:
            receipt["unread_roles"].append({"role": role, "error": type(exc).__name__})
    if practice:
        if not routes:
            receipt["reason"] = "The practice role has no route the policy admits."
            return
        routes = [min(routes, key=lambda route: _TIER_RANK.get(route.tier, len(_TIER_RANK)))]
    try:
        updates = model_policy.read_model_updates()
    except model_policy.EnrollmentUnavailable:
        receipt["reason"] = "The approved update record could not be read."
        return
    approved = {(update["provider"], update["to_model"]) for update in updates if update["state"] == "active"}
    past = _past_suggestions(receipt, card)
    if receipt["budget"]["filed_before"]:
        # Checked before any pair is chosen: the card's one suggestion is spent.
        receipt["reason"] = "This planning card already filed its one suggestion."
        return
    if not practice:
        _prove_undos(past, updates)
    lists: dict = {}  # (provider, sign-in) -> that account's one list in this run: (ids, rows)
    catalog: dict = {}  # the run's one catalog refresh, made before its first capability read
    models = _models_in_use(routes, roles)
    entries = [{"provider": model.provider, "model": model.model, "roles": list(model.roles)} for model in models]
    read: dict = {}  # model index -> (accounts, listed), or None when a sign-in is unproven
    agreements: dict = {}  # (provider, new version) -> the lists' one effort decision on it
    for index, (model, entry) in enumerate(zip(models, entries)):
        receipt["models"].append(entry)
        if not practice and model.provider in _ADVERTISED_EFFORTS and index not in read:
            # Every list an effort decision compares is read before any candidate can pass,
            # a proven account's too when another role of its model is unproven.
            for other, found in enumerate(models):
                if found.provider == model.provider and other not in read:
                    read[other] = _read_lists(seams, found, entries[other], lists, compared=True)
        if index not in read:
            read[index] = _read_lists(seams, model, entry, lists)
        if read[index] is None:
            continue
        accounts, listed = read[index]
        entry["unreadable_lists"] = [label for label, ids in listed.items() if ids is None]
        candidates = _candidates(model, listed, practice)
        if candidates:
            entry["result"] = "candidates"
        else:
            entry["result"] = "list_unreadable" if entry["unreadable_lists"] else "no_newer_version"
        for to_model in candidates:
            blocked = _blocked_by_past(past.get((model.provider, model.model, to_model), []),
                                       month, practice)
            if blocked is None and not practice and (model.provider, to_model) in approved:
                blocked = "already_approved"
            agreement = None
            if not practice and model.provider in _ADVERTISED_EFFORTS:
                # Decided once per provider and new version, and reused for every predecessor.
                key = (model.provider, to_model)
                if key not in agreements:
                    agreements[key] = _agreement(_effort_facts(models, read, lists, *key))
                agreement = agreements[key]
            checked = _check(seams, model, to_model, accounts, listed, blocked, catalog, agreement)
            if checked is None:
                receipt["reason"] = "The model catalog could not be refreshed."
                return
            receipt["candidates"].append(checked)
            if checked["result"] == "passed":
                # The Undos a re-offer rests on; the filing step reads the holds again, in the UTC month
                # of its filing moment, and proves them again.
                proved = frozenset() if practice else frozenset(
                    undone for _month, _decision, undone in past.get((model.provider, model.model, to_model), [])
                    if undone)
                try:
                    filed = _file(card, checked, month, practice, seams.now, proved, _projection(agreement))
                except model_policy.EnrollmentUnavailable:
                    # As at the first read: nothing is filed, and no hold is named.
                    receipt["reason"] = "The approved update record could not be read."
                    return
                if filed is None:
                    checked["result"] = "budget_spent"
                    receipt["reason"] = "Another run of this planning card filed its one suggestion first."
                    return
                if filed is False:
                    # The agreed levels could not be written: the prior record stands and nothing is offered.
                    checked["result"] = "effort_record_unsaved"
                    receipt["reason"] = "The learned effort record could not be saved."
                    return
                if isinstance(filed, str):
                    # A hold recorded while the checks ran: the candidate takes its result, as if read first.
                    checked["result"] = filed
                    continue
                receipt["filed"] = filed
                receipt["result"] = "filed"
                receipt["reason"] = "One suggestion was filed."
                return
    if receipt["candidates"]:
        receipt["reason"] = "No newer version passed all three checks."
        refusals = [checked["compatibility"]["reason"] for checked in receipt["candidates"]
                    if checked["result"] in _EFFORT_RESULTS]
        if refusals:
            receipt["reason"] += " " + refusals[0]
        disagree = _EFFORT_REFUSALS["efforts_disagree"]
        if disagree not in receipt["reason"] and any(
                outcome == "efforts_disagree" for outcome, _agreed in agreements.values()):
            # A hold or the account check refused that version first; its known disagreement still shows.
            receipt["reason"] += " " + disagree
    elif any(entry.get("result") == "list_unreadable" for entry in receipt["models"]):
        receipt["reason"] = "An account list could not be read, and no newer version was found."
    else:
        receipt["reason"] = "No newer version was found."


def run_update_check(*, practice_role: Optional[str] = None,
                     seams: Optional[Seams] = None) -> dict[str, Any]:
    """Run one check, file at most one suggestion, and return its receipt.

    The receipt is also written on the planning card; it names exact models,
    which is why it is not owner-visible. ``practice_role`` files the role's
    current model as a practice suggestion; the probe still runs.
    """
    seams = seams or default_seams()
    card = _planning_card()
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "month": seams.now().strftime("%Y-%m"),
        "practice": practice_role is not None,
        "practice_role": practice_role,
        "result": "nothing_filed",
        "reason": "",
        "boards_read": [],
        "unread_roles": [],
        "models": [],
        "candidates": [],
        "filed": None,
        # The planning card files at most one suggestion over all its runs.
        "budget": {"planning_card": card.task_id, "filed_before": []},
        "error": None,
    }
    exact = _EXACT_EFFORT.set(practice_role is None)
    try:
        _run(seams, card, practice_role, receipt)
    except Exception as exc:
        # The run still leaves its one receipt; the type only, as everywhere.
        receipt["error"] = type(exc).__name__
        receipt["reason"] = "The check stopped on an unexpected error."
        _write_receipt(card, receipt)
        raise
    finally:
        _EXACT_EFFORT.reset(exact)
    _write_receipt(card, receipt)
    return receipt
