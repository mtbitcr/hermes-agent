"""Update on a model update suggestion of the Decisions feed, applied once.

A model update suggestion is a native recommendation of kind
``provider_model_policy`` whose subject is
``model-update:<provider>:<current model>:<new model>:<month>``; a practice
suggestion names the same model twice. To a request that names
:data:`MODEL_UPDATE_CAPABILITY` the Decisions feed shows it as a
``model_update`` item. Later and Keep current are the existing defer and reject
of the suggestion; Update is :func:`apply_model_update`, behind its own route.

One Update moves every role that runs the current model, read at the click, in
one route batch with the revisions read at the click. The owner's decision is
taken first, with the lifecycle compare-and-swap, so a second click or another
tab finds nothing waiting. The board and the role configs are not one
transaction, so the receipt is its own event on the suggestion, appended right
after the batch.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from hermes_cli import kanban_db
from hermes_cli.owner_workspace import (
    OwnerContext,
    OwnerWorkspaceError,
    _owner_pending_suggestion,
)

MODEL_UPDATE_CAPABILITY = "model_update_v1"

_log = logging.getLogger(__name__)

# The owner's texts. None names a model or a provider.
REASON = (
    "Raphael checked that your account can use it, that it works with Raphael, "
    "and that it did one sample piece of work correctly. Update uses it for new "
    "work only. Work already started or waiting keeps its current setting. You "
    "can undo it in Settings."
)
PRACTICE = "This is a practice run. Clicking Update changes nothing."
DONE = "Done. New work will use the newer version."
NOT_AVAILABLE = "This update is no longer available, so nothing changed."
NOT_APPLIED = "Raphael could not apply this update, so nothing changed."
NOT_WAITING = "This choice is no longer waiting."
# What the owner app says for each answer of the Settings undo and practice.
UNDO_TEXTS = {
    "undone": "The last model update was undone. New work uses the earlier version again.",
    "none": "There is no model update to undo.",
    "already_undone": "The last model update was already undone.",
    "busy": "Some work is running right now, so nothing changed. Try again when it has finished.",
    "not_applied": "Raphael could not undo this update, so nothing changed.",
}
PRACTICE_TEXTS = {
    "started": "A practice update is on its way. It will show in Decisions in a few minutes.",
    "already_started": "A practice update for this part of your team has already started this month.",
}
PRACTICE_CARD_TITLE = "Practice a model update for part of the team"

_ACTIONS = ("update", "later", "keep_current")
_KIND = "provider_model_policy"
_PREFIX = "model-update:"


@dataclass(frozen=True)
class ModelUpdate:
    provider: str
    from_model: str
    to_model: str
    month: str

    @property
    def practice(self) -> bool:
        return self.from_model == self.to_model


def parse_subject(kind: Any, subject: Any) -> Optional[ModelUpdate]:
    """The update a suggestion names, or None when it is no model update."""
    if kind != _KIND or not isinstance(subject, str) or not subject.startswith(_PREFIX):
        return None
    parts = subject.split(":")
    if len(parts) != 5 or not all(part and part == part.strip() for part in parts):
        return None
    return ModelUpdate(*parts[1:])


# The plain names of the owner app's Settings page, pinned equal to release_cmd._ROLE_NAMES by a test.
# That module loads the whole release system, so it is copied here and never imported.
_ROLE_NAMES = {
    "default": "Raphael CEO",
    "raphael-planner": "Planning and architecture",
    "raphael-business": "Business operations",
    "raphael-designer": "Product design",
    "raphael-claude-worker": "Software engineering",
    "raphael-builder": "Delivery and infrastructure",
    "raphael-verifier": "Independent verification",
}
_VERSION_PART = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_TITLE_MAX = 240
_PREFIX_TEXT = "A newer AI model version"


def _version(model: str) -> str:
    """The version parts of a model id joined with full stops, or "" when it has no plain number.

    No plain number: no version part, a part of more than three digits (a date), or
    more than three parts, which keeps the title within its limit.
    """
    numbers = [number for part in model.split("-") if _VERSION_PART.fullmatch(part) for number in part.split(".")]
    if not numbers or len(numbers) > 3 or any(len(number) > 3 for number in numbers):
        return ""
    return ".".join(numbers)


def _in_policy_order(roles: Any) -> list[str]:
    from plugins.dashboard_auth.raphael_workspace import model_policy

    order = {role: place for place, role in enumerate(model_policy.admitted_profile_ids())}
    return sorted(roles, key=lambda role: (order.get(role, len(order)), role))


def _role_list(roles: list[str]) -> str:
    """Friendly names in the given order; a role with none is counted, never shown by its id."""
    named = [_ROLE_NAMES[role] for role in roles if role in _ROLE_NAMES]
    other = len(roles) - len(named)
    if other == 1:
        named.append("another team role")
    elif other:
        named.append(f"{other} other team roles")
    return ", ".join(named)


def _demanding_roles(update: ModelUpdate, main: list[str]) -> list[str]:
    """Live roles outside ``main`` on the offer's provider whose most demanding work runs the earlier version now.

    A role that the policy gives no new work (``resolve_task_assignment`` raises ValueError)
    is left out; any other error propagates.
    """
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import assert_named_profile_home_live
    from plugins.dashboard_auth.raphael_workspace import model_policy

    found = []
    for profile in model_policy.admitted_profile_ids():
        if profile in main:
            continue
        try:
            assert_named_profile_home_live(get_profile_dir(profile))
        except FileNotFoundError:
            continue
        if _strict_route(profile)[0] != update.provider:
            continue
        try:
            deep = model_policy.resolve_task_assignment(profile, "deep")
        except ValueError:
            continue
        if (deep.provider, deep.model) == (update.provider, update.from_model):
            found.append(profile)
    return found


def _read_roles(update: ModelUpdate) -> tuple[list[str], list[str]]:
    """``(main roles, roles with only their most demanding work moved)``; raises when either is unreadable."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    model_policy.read_model_updates()  # An unreadable record is unreadable roles.
    main = _in_policy_order(roles_on(update.provider, update.from_model))
    if not main or update.practice:
        return main, []
    return main, _in_policy_order(_demanding_roles(update, main))


def _card_text(update: ModelUpdate) -> tuple[str, str]:
    """``(title, reason)`` of one card, from the roles as they are now."""
    old, new = _version(update.from_model), _version(update.to_model)
    versions = f" ({new} instead of {old})" if old and new else ""
    try:
        main, demanding = _read_roles(update)
    except Exception:
        _log.debug("the roles of a model update could not be read", exc_info=True)
        main, demanding = None, []
    if update.practice:
        if not main:
            return "This is a practice model update. It changes no team role.", PRACTICE
        return f"This is a practice model update for: {_role_list(main)}. It changes no team role.", PRACTICE
    if main is None:
        return (
            f"{_PREFIX_TEXT}{versions} is ready, but its team roles cannot be shown now.",
            "Raphael could not read which team roles this update changes. " + REASON,
        )
    if not main:
        return (
            f"{_PREFIX_TEXT}{versions} was offered, but it is not the main version of any team role now.",
            "Update changes nothing now, because no team role has the earlier version as its main version.",
        )
    from plugins.dashboard_auth.raphael_workspace import model_policy

    if set(model_policy.admitted_profile_ids()) <= set(main):
        title = f"{_PREFIX_TEXT}{versions} is ready for your whole team."
    else:
        title = f"{_PREFIX_TEXT}{versions} is ready for: {_role_list(main)}."
    if not demanding:
        return title, REASON
    return title, f"{REASON} It also changes the most demanding work of: {_role_list(demanding)}."


def feed_item(decision_ref: str, kind: Any, subject: Any) -> Optional[dict]:
    """The ``model_update`` item of one pending suggestion, or None."""
    update = parse_subject(kind, subject)
    if update is None:
        return None
    title, reason = _card_text(update)
    return {
        "decision_ref": decision_ref,
        "kind": "model_update",
        "title": title,
        "reason": reason,
        "actions": list(_ACTIONS),
        "practice": update.practice,
    }


def number_equal_titles(decisions: list[dict]) -> None:
    """Number model update items that share a title, "(Offer 1 of 2)", in decision key order.

    The number is for reading only. A title that would pass its limit with the number stays as it is.
    """
    groups: dict[str, list[dict]] = {}
    for item in decisions:
        if item.get("kind") == "model_update":
            groups.setdefault(item["title"], []).append(item)
    for title, items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda item: str(item["decision_ref"]))
        for place, item in enumerate(items, 1):
            numbered = f"{title} (Offer {place} of {len(items)})"
            if len(numbered) <= _TITLE_MAX:
                item["title"] = numbered


def model_available(provider: str, model: str) -> bool:
    """Whether this account's fresh model list names ``model`` right now.

    The list is the provider's own answer for the sign-in the runtime resolves,
    never a picker catalog: a picker falls back to curated or default entries
    when that answer is empty or fails, and those say nothing about this
    account. No sign-in, a provider without such a list, an empty answer or a
    failed one is no. The sign-in goes to the provider read and nowhere else.
    """
    read = _ACCOUNT_MODEL_LISTS.get(provider)
    if read is None:
        return False
    try:
        listed = read()
    except Exception:
        return False  # e.g. no sign-in the runtime can resolve
    return bool(listed) and model in listed


def _anthropic_account_models() -> Optional[list[str]]:
    from agent.anthropic_credentials import resolve_anthropic_token
    from hermes_cli import models

    sign_in = resolve_anthropic_token()
    return models._fetch_anthropic_models(api_key=sign_in) if sign_in else None


def _codex_account_models() -> Optional[list[str]]:
    from hermes_cli import codex_models
    from hermes_cli.auth import resolve_codex_runtime_credentials

    sign_in = resolve_codex_runtime_credentials(refresh_if_expiring=True).get("api_key")
    return codex_models._fetch_models_from_api(sign_in) if sign_in else None


# The account model list of each provider an admitted route runs on.
_ACCOUNT_MODEL_LISTS = {
    "anthropic": _anthropic_account_models,
    "openai-codex": _codex_account_models,
}


def roles_on(provider: str, model: str) -> dict[str, str]:
    """Each role whose configured route runs ``model`` now, with its revision; fails closed.

    The strict role read of the Update and of the undo. A role whose route or
    authority cannot be read is unknown, not absent, and raises
    :class:`Unavailable` before anything is written. Only a role with no live
    profile home, or one that the strict read of its route
    (:func:`_strict_route`) shows on another version, is outside the set. A
    role on ``model`` is in it only when the native authority reader admits
    that route; any error of that reader is a 503, never an absence
    (``configured_assignment_for`` raises the same error for both).
    """
    from hermes_cli import config as hermes_config
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import assert_named_profile_home_live
    from plugins.dashboard_auth.raphael_workspace import model_policy

    wanted = (provider, model)
    roles: dict[str, str] = {}
    try:
        for profile in model_policy.admitted_profile_ids():
            try:
                assert_named_profile_home_live(get_profile_dir(profile))
            except FileNotFoundError:
                continue  # Missing or deleted, so the role runs no model.
            if _strict_route(profile) != wanted:
                continue  # Read whole, and on another version.
            # Accepted limit (round-three sheet, points 9-10): the authority reads the user file leniently, so with
            # an administrator file that pins this same route a read fault of the user file here is admitted, and the
            # Update answers "not applied" after its decision with no file changed, not a refusal before it.
            token = hermes_config._UNCACHED_LOAD.set(True)  # Reads the file itself; the caches stay as they were.
            try:
                route = model_policy.strict_configured_assignment_for(profile)
            finally:
                hermes_config._UNCACHED_LOAD.reset(token)
            if (route.provider, route.model) != wanted:
                raise Unavailable()
            roles[profile] = hermes_config.profile_route_revision(get_profile_dir(profile))
    except Exception as exc:
        raise Unavailable() from exc
    return roles


def apply_model_update(ctx: OwnerContext, *, decision_ref: Any, reason: Any) -> dict:
    """Decide Update on one pending model update suggestion and apply it once.

    Refused with nothing written (``model_update_unavailable``) when no role
    runs the current model or the account does not list the new one now, and
    the suggestion is still waiting; if another click has taken it meanwhile,
    the answer is ``decision_not_found``. Otherwise the decision is taken by
    compare-and-swap before any write, so a lost race is ``decision_not_found``.
    A batch that fails after the decision leaves the record and every config as
    they were, appends one ``model_update_not_applied`` event and raises
    ``model_update_not_applied``. From before the decision until the end, a note
    says what is under way, so an Update that is cut off is ended by the next
    start or call (:mod:`hermes_cli.owner_model_update_recovery`).
    """
    if not isinstance(reason, str) or not reason.strip():
        raise OwnerWorkspaceError("invalid_argument", "a decision needs the owner's reason")
    reason = reason.strip()
    if len(reason) > kanban_db._RECOMMENDATION_LIFECYCLE_TEXT_MAX_LEN:
        raise OwnerWorkspaceError("invalid_argument", "the owner's reason is too long")
    try:
        _settle_pending()
    except Unavailable as exc:
        raise _not_started(exc) from exc

    board_slug, suggestion_id, version, update = _pending_update(ctx, decision_ref)
    try:
        roles = roles_on(update.provider, update.from_model)
    except Unavailable as exc:
        # A role that cannot be read stops the Update before the decision; not
        # a refusal of the Update route, so it answers 503.
        raise OwnerWorkspaceError("model_update_roles_unreadable", NOT_APPLIED) from exc
    if not roles or not model_available(update.provider, update.to_model):
        # The click that took this decision meanwhile may be what moved the
        # routes; then the choice is gone, not unavailable.
        _pending_update(ctx, decision_ref)
        raise OwnerWorkspaceError("model_update_unavailable", NOT_AVAILABLE)

    receipt = {
        "provider": update.provider,
        "from_model": update.from_model,
        "to_model": update.to_model,
        "roles": sorted(roles),
        "prior_revisions": dict(sorted(roles.items())),
        "practice": update.practice,
    }
    from hermes_cli import config as hermes_config
    from hermes_cli import owner_model_update_recovery as recovery

    with contextlib.ExitStack() as held:
        try:
            # Held from before the note until after its removal: a note found under this lock is a cut Update.
            held.enter_context(hermes_config._route_batch_journal_lock())
            _settle_pending()
            recovery.begin({
                "board": board_slug, "suggestion_id": suggestion_id, "lifecycle_version": version,
                "decision_ref": decision_ref, "receipt": receipt, "prior": recovery.read_record()[0],
            })
        except Exception as exc:
            raise _not_started(exc) from exc
        try:
            answer = _apply_decided(ctx, decision_ref, reason, board_slug, suggestion_id, version, update, roles, receipt)
        except OwnerWorkspaceError:
            # Refused whole. A journal that is still there owes the roles their earlier
            # settings, and the note stays with it.
            if not hermes_config._route_batch_journal_path().exists():
                _clear_note()
            raise
        _clear_note()
        return answer


def _not_started(exc: Exception) -> OwnerWorkspaceError:
    """Nothing is decided and the offer stays; not a refusal of the Update route, so it answers 503."""
    _log.warning("a model update could not start", exc_info=exc)
    return OwnerWorkspaceError("model_update_undo_pending", NOT_APPLIED)


def _clear_note() -> None:
    from hermes_cli import owner_model_update_recovery as recovery

    try:
        recovery.clear()
    except OSError:
        # The Update has ended all the same; the next start or call removes the note.
        _log.warning("the note of a finished model update could not be removed", exc_info=True)


def _apply_decided(
    ctx: OwnerContext, decision_ref: str, reason: str, board_slug: str, suggestion_id: str, version: int,
    update: ModelUpdate, roles: dict[str, str], receipt: dict,
) -> dict:
    """The decision, then the batch and its receipt, under the lock and the note of :func:`apply_model_update`."""
    with contextlib.closing(kanban_db.connect(board=board_slug)) as conn:
        try:
            kanban_db.decide_recommendation_on_owner_screen(
                conn,
                suggestion_id,
                decision="accepted",
                reason=reason,
                actor=ctx.actor,
                owner_screen_ref=f"owner-workspace:decisions:{decision_ref}",
                expected_lifecycle_version=version,
            )
        except ValueError as exc:
            raise OwnerWorkspaceError("decision_not_found", NOT_WAITING) from exc

    if update.practice:
        # A practice run writes no config and no update record.
        _append_receipt(board_slug, suggestion_id, "model_update_applied", receipt)
        return {"decision_ref": decision_ref, "decision": "accepted", "message": PRACTICE}
    try:
        revisions = _apply_routes(update, decision_ref, roles)
    except _NotApplied as exc:
        _append_receipt(
            board_slug, suggestion_id, "model_update_not_applied",
            {**receipt, "error": type(exc.__cause__).__name__},
        )
        raise OwnerWorkspaceError("model_update_not_applied", NOT_APPLIED) from exc
    _append_receipt(
        board_slug, suggestion_id, "model_update_applied",
        {**receipt, "revisions": dict(sorted(revisions.items()))},
    )
    return {"decision_ref": decision_ref, "decision": "accepted", "message": DONE}


def _pending_update(ctx: OwnerContext, decision_ref: Any) -> tuple[str, str, int, ModelUpdate]:
    """``(board, suggestion id, lifecycle version, update)`` of a waiting update."""
    found = _owner_pending_suggestion(ctx, decision_ref)
    if found is not None:
        board_slug, row = found
        with contextlib.closing(kanban_db.connect(board=board_slug)) as conn:
            named = conn.execute(
                "SELECT recommendation_kind, recommendation_subject_id FROM tasks "
                "WHERE id = ?",
                (str(row["id"]),),
            ).fetchone()
        update = named and parse_subject(
            named["recommendation_kind"], named["recommendation_subject_id"]
        )
        if update and not row["legacy"]:
            return (
                board_slug, str(row["id"]),
                int(row["recommendation_lifecycle_version"] or 0), update,
            )
    raise OwnerWorkspaceError("decision_not_found", NOT_WAITING)


class _NotApplied(Exception):
    """The update was refused with the record and every config as they were."""


def _apply_routes(update: ModelUpdate, decision_ref: str, roles: dict[str, str]) -> dict[str, str]:
    """Record the update, then move every role in one batch; undo the record on failure.

    The record is one document for every Update, and the undo puts back the
    whole text this Update read. So the record write, the batch and the undo
    run under the route batch journal lock, first in the route lock order (the
    batch takes it again inside): no other Update can commit an entry in
    between for the undo to erase from under that Update's live routes.

    A record that cannot be put back is not "nothing changed", so that error
    propagates as it is rather than as :class:`_NotApplied`.
    """
    from hermes_cli import config as hermes_config
    from plugins.dashboard_auth.raphael_workspace import model_policy

    committed: dict[str, str] = {}

    def enroll(revisions: dict[str, str]) -> None:
        with model_policy.enrollment_transaction(sorted(revisions)) as snapshot:
            hermes_config.mark_route_batch_enrollment_written(snapshot)
            hermes_config.mark_route_batch_audit_committed()
            committed.update(revisions)

    with contextlib.ExitStack() as held:
        try:
            held.enter_context(hermes_config._route_batch_journal_lock())
            prior = model_policy.apply_model_update_record({
                "provider": update.provider,
                "from_model": update.from_model,
                "to_model": update.to_model,
                "decision_ref": decision_ref,
                "approved_at": int(time.time()),
                "state": "active",
            }, exact=True)
        except Exception as exc:
            raise _NotApplied() from exc
        try:
            return hermes_config.apply_profile_route_batch(
                sorted(roles.items()),
                apply_one=functools.partial(_write_model, update.to_model),
                after_write=enroll,
            )
        except Exception as exc:
            if committed:
                return committed  # Rolled forward: the new routes are live.
            model_policy.restore_model_update_record(prior, exact=True)
            raise _NotApplied() from exc


def _write_model(model: str, profile: str, expected_revision: str) -> str:
    """One role's guarded write: ``model`` on its own provider and effort, by CAS.

    It loads and saves strictly: a read or parse error of the role's file saves
    nothing for that role and raises :class:`Unavailable`.
    """
    from hermes_cli.config import StrictConfigReadError, load_config, save_config
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(get_profile_dir(profile)))
    try:
        cfg = load_config(strict=True)
        route = cfg.get("model")
        route = dict(route) if isinstance(route, dict) else {}
        route["default"] = model
        route.pop("context_length", None)
        cfg["model"] = route
        return save_config(cfg, expected_revision=expected_revision, strict=True)
    except StrictConfigReadError as exc:
        raise Unavailable() from exc
    finally:
        reset_hermes_home_override(token)


def _append_receipt(board_slug: str, suggestion_id: str, kind: str, payload: dict) -> None:
    with contextlib.closing(kanban_db.connect(board=board_slug)) as conn:
        with kanban_db.write_txn(conn):
            kanban_db._append_event(conn, suggestion_id, kind, payload)


class Unavailable(Exception):
    """The record, the route journal, the audit or the board could not be used."""


def undo_last_model_update(*, audit) -> dict:
    """Roll the last applied model update back: its record entry and every role it moved.

    It ends at outcome A (undone) or B (no change), and the answer says which
    (Owner rule 1). The last entry of the record is the last update; an entry
    already rolled back answers ``already_undone``, so an older update is never
    reached. The role set is read strictly (:func:`_undo_roles`). Before the
    first change, the undo state holds the entry, the roles with their
    revisions, the earlier record text, the fields of each role's audit record
    (``audit(roles, provider, model)``, no secret value) and the event. Then
    the entry flips, so the policy admits the earlier version again, and every
    role on the newer version moves back in one batch; its enrollment
    transaction begins the audit before the batch commits. From there, and
    after any failure, :func:`_settle_undo` alone ends the undo state.

    Held under the route batch journal lock, as Update is; a pending undo
    state is settled first, then an Update that was cut off. Raises
    :class:`Unavailable` whenever no whole outcome is confirmed, and the undo
    state then stays for the next call.
    """
    from hermes_cli import config as hermes_config
    from hermes_cli import owner_model_update_recovery as recovery
    from plugins.dashboard_auth.raphael_workspace import model_policy

    begun: list = []

    def enroll(revisions: dict[str, str]) -> None:
        with model_policy.enrollment_transaction(sorted(revisions)) as snapshot:
            hermes_config.mark_route_batch_enrollment_written(snapshot)
            begun.append(_begin_audit(state, set(revisions)))
            hermes_config.mark_route_batch_audit_committed()

    with hermes_config._route_batch_journal_lock():
        pending = _read_undo_state()
        if pending is not None and _settle_undo(pending) == "undone":
            return _undone(pending)  # This call finished an earlier call's undo.
        if recovery.settle() not in (None, "completed"):
            # The last update never took effect, and the owner did not ask for the one before it.
            return {"state": "none"}
        try:
            hermes_config.assert_route_journal_reconciled()
            entries = model_policy.read_model_updates()
        except (model_policy.EnrollmentUnavailable, hermes_config.RouteJournalUnreconciled) as exc:
            raise Unavailable() from exc
        last = entries[-1] if entries else None
        if last is None:
            return {"state": "none"}
        if last["state"] != "active":
            return {"state": "already_undone", "from_model": last["from_model"], "to_model": last["to_model"]}
        roles = _undo_roles(last)
        try:
            prior, _document = model_policy._load_model_updates(model_policy._model_updates_path())
            undo_id = uuid.uuid4().hex
            state = _save_undo_state({
                "phase": "prepared", "undo_id": undo_id, "entry": last, "roles": roles, "prior": prior,
                "audit": [
                    {**fields, "undo_id": undo_id}
                    for fields in audit(sorted(roles), last["provider"], last["from_model"])
                ],
                "receipt": _receipt(last, roles, {}),
            })
        except Exception as exc:
            raise Unavailable() from exc
        try:
            model_policy.apply_model_update_record({**last, "state": "rolled_back"})
            revisions = hermes_config.apply_profile_route_batch(
                sorted(roles.items()),
                apply_one=functools.partial(_write_model, last["from_model"]),
                after_write=enroll,
            ) if roles else {}
        except Exception as exc:
            return _undo_failed(state, exc)
        try:
            state = _save_undo_state({**state, "phase": "committed", "receipt": _receipt(last, roles, revisions)})
        except Exception as exc:
            raise Unavailable() from exc  # The next call goes forward from the prepared state.
        _settle_undo(state, begun=begun[0] if begun else None)
    return _undone(state)


def _undone(state: dict) -> dict:
    entry = state["entry"]
    return {"state": "undone", "roles": sorted(state["roles"]),
            "from_model": entry["from_model"], "to_model": entry["to_model"]}


def _undo_roles(entry: dict) -> dict[str, str]:
    """Each role on the newer version of ``entry`` now, with its revision; fails closed.

    The strict role read of :func:`roles_on`, shared with the Update.
    """
    return roles_on(entry["provider"], entry["to_model"])


def _strict_route(profile: str) -> tuple[str, str]:
    """``(provider, model)`` of the role's native config from one strict read.

    The native loader answers a read or parse error with its last good copy
    or the defaults, so only its strict load can prove a version: no fallback
    and no cache, a missing file reads as the defaults, and any other error
    raises. A file read whole with no model block shows no version:
    ``("", "")``.
    """
    from collections.abc import Mapping

    from hermes_cli import config as hermes_config
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from plugins.dashboard_auth.raphael_workspace import model_policy

    token = set_hermes_home_override(str(get_profile_dir(profile)))
    try:
        config = hermes_config._load_config_impl(want_deepcopy=False, strict=True)
    finally:
        reset_hermes_home_override(token)
    route = config.get("model")
    if not isinstance(route, Mapping):
        return "", ""  # Read whole, and no route of any version.
    # In the form the native authority compares, after its own whitespace normalisation.
    return model_policy._normalized_lock_parts(
        "", route.get("provider"), route.get("default") or route.get("model"), "", ""
    )[1:3]


def _begin_audit(state: dict, roles: set) -> Any:
    """Begin the audit batch of ``roles`` from the undo state's own fields; None for no role."""
    from hermes_cli.dashboard_auth.audit import AuditEvent
    from plugins.dashboard_auth.raphael_workspace import model_policy

    entries = [(AuditEvent.TOKEN_AUTH_SUCCESS, fields) for fields in state["audit"] if fields["profile"] in roles]
    if not entries:
        return None
    try:
        return model_policy.begin_audit_batch(entries)
    except Exception as exc:
        raise Unavailable() from exc


def _causes(exc: BaseException) -> list[BaseException]:
    seen, cause = [], exc
    while cause is not None and cause not in seen:
        seen.append(cause)
        cause = cause.__cause__ or cause.__context__
    return seen


def _undo_failed(state: dict, exc: Exception) -> dict:
    """The answer once the record flip or the batch failed, after :func:`_settle_undo` decided.

    A failure of the journal, the record or the audit is 503: the stores go
    back to outcome B, but the undo state stays until the next call confirms
    it. Any other failure answers ``busy`` or ``not_applied`` once B is
    confirmed and the state is gone.
    """
    from hermes_cli.config import RouteJournalUnreconciled
    from plugins.dashboard_auth.raphael_workspace import model_policy

    unavailable = any(
        isinstance(error, (Unavailable, RouteJournalUnreconciled, model_policy.EnrollmentUnavailable))
        for error in _causes(exc)
    )
    if _settle_undo(state, end_at_b=not unavailable) != "B":
        return _undone(state)  # The batch committed after all.
    if unavailable:
        raise Unavailable() from exc
    return _undo_refused(exc, sorted(state["roles"]))


def _undo_refused(exc: BaseException, roles: list[str]) -> dict:
    """The answer for a batch that changed nothing, by what refused it."""
    from hermes_cli.config import ProfileRouteBatchError, RouteJournalUnreconciled

    seen = _causes(exc)
    if any(isinstance(error, (RouteJournalUnreconciled, Unavailable)) for error in seen):
        raise Unavailable() from exc
    if any(getattr(error, "code", None) == "execution_state_busy" for error in seen):
        try:
            busy = _running_roles(roles)
        except Exception:
            busy = []
        refused = [error.profile for error in seen if isinstance(error, ProfileRouteBatchError) and error.profile]
        return {"state": "busy", "roles": busy or refused[:1]}
    return {"state": "not_applied"}


def _running_roles(roles: list[str]) -> list[str]:
    """Each of ``roles`` whose owner work the fence would refuse to move now; reads only."""
    from hermes_cli.owner_workspace import _owner_receipt_task_ids, _owner_tasks_for_role

    running = set()
    for board_slug, task_ids in sorted(_owner_receipt_task_ids().items()):
        with contextlib.closing(kanban_db.connect(board=board_slug)) as conn:
            for role in roles:
                held = _owner_tasks_for_role(conn, task_ids, role)
                if held and kanban_db.list_active_unpinned_owner_tasks(conn, task_ids=held):
                    running.add(role)
    return sorted(running)


def _rolled_back_event(entry: dict) -> Optional[tuple[str, str, int]]:
    """``(board, suggestion id, its count of the event)`` for the suggestion of ``entry``'s decision.

    One read of each board, counted, never set membership. None when no
    suggestion row is found: then nothing can hold the event.
    """
    from hermes_cli.owner_workspace import _owner_decision_ref, list_committed_projects, resolve_owner_context

    ctx = resolve_owner_context()
    subject = f"{_PREFIX}{entry['provider']}:{entry['from_model']}:{entry['to_model']}:%"
    for project in list_committed_projects(ctx):
        try:
            conn = kanban_db.connect(board=project["board"])
        except kanban_db.BoardFenceClosedError as exc:
            # A removed board holds no suggestion: the undo goes on with the other Projects.
            _log.warning("model update undo: board skipped (%s)", type(exc).__name__)
            continue
        with contextlib.closing(conn):
            rows = conn.execute(
                "SELECT id, (SELECT COUNT(*) FROM task_events WHERE task_id = tasks.id AND kind = ?) AS done "
                "FROM tasks WHERE task_kind = 'recommendation' "
                "AND recommendation_kind = ? AND recommendation_subject_id LIKE ?",
                ("model_update_rolled_back", _KIND, subject),
            ).fetchall()
        for row in rows:
            ref = _owner_decision_ref(ctx, authority="recommendation", native_id=str(row["id"]))
            if ref == entry["decision_ref"]:
                return project["board"], str(row["id"]), int(row["done"])
    return None


def _receipt(entry: dict, prior: dict[str, str], revisions: dict[str, str]) -> dict:
    return {
        "from_model": entry["from_model"], "to_model": entry["to_model"], "provider": entry["provider"],
        "roles": sorted(prior), "revisions": dict(sorted(revisions.items())),
        "prior_revisions": dict(sorted(prior.items())),
    }


def _settle_undo(state: dict, *, begun: Any = None, end_at_b: bool = True) -> str:
    """Bring the undo of ``state`` to one whole outcome; the only code that ends an undo state.

    Called under the route batch journal lock, and decided from the stores,
    not from memory. The route journal is reconciled first, so the batch is
    all or nothing. When the state is committed, or each role runs the earlier
    version, it goes forward to outcome A: the record entry, the audit record
    of each role (``begun`` is this call's begun batch, if any) and the event
    are each written once, and none that exists. When no role runs the
    earlier version, it goes back to outcome B: the record gets its earlier
    text. No other record write lands while the state is pending (see
    ``model_policy._refuse_while_undo_pending``), so that text erases no later
    entry. The state goes only once a read back confirmed the outcome;
    ``end_at_b`` False keeps it at B. Answers ``"undone"`` when this call
    wrote a part of A, ``"A"`` when A stood whole, or ``"B"``. Raises
    :class:`Unavailable` when no whole outcome is confirmed, and the state
    stays.
    """
    from hermes_cli import config as hermes_config
    from hermes_cli.profiles import get_profile_dir
    from plugins.dashboard_auth.raphael_workspace import model_policy

    entry, roles = state["entry"], sorted(state["roles"])
    try:
        hermes_config.reconcile_profile_route_batch_journal()
        on_earlier = _on_earlier(state)
        if state["phase"] != "committed" and not all(on_earlier):
            if any(on_earlier):
                raise Unavailable()  # Split roles: neither outcome can be confirmed.
            text, _document = model_policy._load_model_updates(model_policy._model_updates_path())
            if text != state["prior"]:
                model_policy.restore_model_update_record(state["prior"])
            _confirm(state, "B")
            if end_at_b:
                _clear_undo_state()
            return "B"
        wrote = False
        if _record_entry(entry)["state"] == "active":
            model_policy.apply_model_update_record({**entry, "state": "rolled_back"})
            wrote = True
        expected = {fields["profile"]: 1 for fields in state["audit"]}
        if begun is not None:
            # This call's own batch, begun under its fresh undo id: no record
            # of that id can be committed by anything else, so it is written
            # once without a read, and the read below confirms it.
            model_policy.commit_audit_batch(begun)
            wrote = True
        else:
            audited = _audit_counts(state["undo_id"])
            if not audited and expected:
                model_policy.commit_audit_batch(_begin_audit(state, set(expected)))
                wrote = True
            elif audited != expected:
                raise Unavailable()  # A part or a copy: no write can make it exactly one.
            # An empty role set expects no audit record and begins no batch.
        found = _rolled_back_event(entry)
        if found is None:
            # The suggestion is gone, so there is nothing to hold the event.
            _log.warning("model update undo: no suggestion for its receipt")
        elif found[2] > 1:
            raise Unavailable()
        elif found[2] == 0:
            revisions = state["receipt"].get("revisions") or {
                role: hermes_config.profile_route_revision(get_profile_dir(role)) for role in roles
            }
            _append_receipt(found[0], found[1], "model_update_rolled_back", {**state["receipt"], "revisions": revisions})
            wrote = True
        _confirm(state, "A")
        _clear_undo_state()
        return "undone" if wrote else "A"
    except Unavailable:
        raise
    except Exception as exc:
        raise Unavailable() from exc


def _on_earlier(state: dict) -> list[bool]:
    """For each role of the undo, whether its native route runs the earlier version now."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    earlier = (state["entry"]["provider"], state["entry"]["from_model"])
    return [_strict_route(role) == earlier for role in sorted(state["roles"])]


def _record_entry(entry: dict) -> dict:
    """The record's own entry for ``entry``'s decision, read strictly."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    found = [e for e in model_policy.read_model_updates() if e.get("decision_ref") == entry["decision_ref"]]
    if not found:
        raise Unavailable()
    return found[-1]


class _AuditSnapshot:
    """The audit log's text from one strict read, handed to the merged parser."""

    def __init__(self, text: str):
        self._text = text

    def read_text(self, *args: Any, **kwargs: Any) -> str:
        return self._text


def _audit_counts(undo_id: str) -> dict[str, int]:
    """Committed audit records of the undo ``undo_id`` per role, from one strict read.

    ``read_audit_records`` answers a read error with no record, so it cannot
    prove absence. This reads the log once, lets any error raise, and parses
    that one text with the merged reader. Only a missing log reads as empty.
    """
    from hermes_cli.dashboard_auth import audit as dashboard_audit

    try:
        text = dashboard_audit._resolve_log_path().read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        text = ""
    counts: dict[str, int] = {}
    for record in dashboard_audit.read_audit_records(_AuditSnapshot(text)):
        if record.get("undo_id") == undo_id:
            profile = str(record.get("profile"))
            counts[profile] = counts.get(profile, 0) + 1
    return counts


def _confirm(state: dict, outcome: str) -> None:
    """Read each part of ``outcome`` back; :class:`Unavailable` unless it is whole."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    entry = state["entry"]
    routes = [_strict_route(role) for role in sorted(state["roles"])]
    audited = _audit_counts(state["undo_id"])
    found = _rolled_back_event(entry)
    if outcome == "A":
        whole = (
            _record_entry(entry)["state"] == "rolled_back"
            and all(route == (entry["provider"], entry["from_model"]) for route in routes)
            and audited == {fields["profile"]: 1 for fields in state["audit"]}
            and (found is None or found[2] == 1)
        )
    else:
        text, _document = model_policy._load_model_updates(model_policy._model_updates_path())
        whole = (
            text == state["prior"]
            and not any(route == (entry["provider"], entry["from_model"]) for route in routes)
            and not audited and not (found and found[2])
        )
    if not whole:
        raise Unavailable()


def _settle_pending() -> None:
    """Settle a pending undo state, then a cut Update, before a new call; Unavailable if one cannot end."""
    from hermes_cli import config as hermes_config
    from hermes_cli import owner_model_update_recovery as recovery

    try:
        with hermes_config._route_batch_journal_lock():
            state = _read_undo_state()
            if state is not None:
                _settle_undo(state)
            recovery.settle()
    except Unavailable:
        raise
    except Exception as exc:
        raise Unavailable() from exc


def _read_undo_state() -> Optional[dict]:
    from plugins.dashboard_auth.raphael_workspace import model_policy

    try:
        return json.loads(model_policy._model_update_undo_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise Unavailable() from exc


def _save_undo_state(state: dict) -> dict:
    from hermes_cli.config import _fsync_directory
    from plugins.dashboard_auth.raphael_workspace import model_policy
    from utils import atomic_json_write

    path = model_policy._model_update_undo_path()
    atomic_json_write(path, state)
    _fsync_directory(path.parent)
    return state


def _clear_undo_state() -> None:
    from hermes_cli.config import _fsync_directory
    from plugins.dashboard_auth.raphael_workspace import model_policy

    path = model_policy._model_update_undo_path()
    path.unlink(missing_ok=True)
    _fsync_directory(path.parent)


def start_practice(project: dict, role: str) -> str:
    """File the practice card for ``role`` on ``project``'s board, once a month.

    The card is ordinary work of the planning role, sealed on that role's
    current route, and its worker runs the check card's command for ``role``.
    It is the only write. The look-up and the create run under the route batch
    journal lock, as Update and undo do, because the board's own idempotency
    look-up is not atomic; a pending undo state is settled first, or
    :class:`Unavailable` is raised. Answers ``started`` or ``already_started``.
    """
    from hermes_cli import config as hermes_config
    from hermes_cli.owner_workspace import _resolved_route_pin

    key = f"model-update-practice:{role}:{time.strftime('%Y-%m', time.gmtime())}"
    body = (
        f"Run `hermes model update-check --practice {role}` and finish with its receipt. "
        "It is a practice model update: it changes no setting."
    )
    with hermes_config._route_batch_journal_lock():
        _settle_pending()
        with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
            found = conn.execute(
                "SELECT id FROM tasks WHERE idempotency_key = ? AND status != 'archived' "
                "AND task_kind = 'work'",
                (key,),
            ).fetchone()
            if found:
                return "already_started"
            kanban_db.create_task(
                conn, title=PRACTICE_CARD_TITLE, body=body, assignee="raphael-planner",
                project_id=project["project_id"], idempotency_key=key, board=project["board"],
                created_by="model-update-practice", owned_paths=[],
                **_resolved_route_pin("raphael-planner", "routine", "assignee"),
            )
    return "started"
