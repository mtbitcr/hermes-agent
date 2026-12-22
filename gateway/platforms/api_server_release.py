"""The owner's release decision (release card 8), served by the API server.

The owner reads the waiting batch and the current or last release in plain
words, and accepts, puts off or starts again without the operator. There is no
reject. The release record is the authority. It is read only through
``release_cmd._record``, the reader of ``hermes release status``; a read never
changes the database file. Each answer reads first, then takes one reservation,
then takes one action. Accept and put off go through the decide step, bound to
the version and digest the owner was shown: a stale answer records nothing,
and a repeated one records no second answer. A recorded accept, and start
again, run ``hermes release start BATCH`` once as a child process of the
gateway, never the start function inside this process, because the start
removes variables from its own environment; the start's own checks refuse
while a release unit is at work. After the action, one more read of the
release record and the release units is the only source of the answer and of
the decision returned with it; the request, the exit code and every earlier read
decide nothing. Whether Raphael holds new work is read last, once per read, from
``release_due_hold.state``, and only adds words: an error or an unknown answer leaves today's words.
Each title is shown as ``owner_title`` shows it, the one title boundary of every owner surface; the
version and digest keep their own fields.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import time
from typing import Any, Optional

from aiohttp import web

from gateway.platforms.api_server import _openai_error, _owner_workspace_toolset_enabled
from hermes_cli import release_cmd, release_ledger, release_unit
from hermes_cli.kanban_risk_tier import RISK_NOT_RECORDED

logger = logging.getLogger(__name__)

# What the decide step records as the answer's origin: this page, never a secret.
_PAGE_REF = "owner-workspace:release"
_DECISIONS = {"accept": "accepted", "defer": "deferred"}
_STARTABLE = ("accepted", "releasing", "failed")
_BATCH_ID = re.compile(r"[1-9][0-9]{0,17}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_WAITING = {
    "open": "Waiting for your decision.",
    "deferred": "Put off by you. New changes still join it.",
}
# What is added after today's words while Raphael holds new work: to the waiting batch when the hold's
# reason is "due", and to an accepted or releasing release with no outcome yet for any hold.
_DUE_HOLD = " Raphael is starting no new work for now, so the release can start soon after you accept."
_RELEASE_HOLD = " The release starts once the work that was already running has ended. No new work starts meanwhile."
_TIERS = {
    0: "Tier 0, low risk.",
    1: "Tier 1, medium risk.",
    2: "Tier 2, high risk.",
}
_STATES = {
    "accepted": "Accepted. Its release has not begun.",
    "releasing": "Releasing.",
    "failed": "Stopped midway.",
    "released": "Released.",
    "folded": "Ended without being released.",
}
_UNIT = {
    True: "Its release unit is running.",
    False: "Its release unit is not running.",
    None: "Whether its release unit is running could not be read.",
}
_OUTCOMES = {
    None: "No outcome yet.",
    "released": "It was released.",
    "failed": "It failed midway and is kept for recovery.",
    "restored": "It was rolled back. Its changes went back to the waiting batch.",
    "refused": "It was refused before anything changed. Its changes went back to the waiting batch.",
}
# What an answer says. The final read alone picks it, after a put off and after the start child alike
# on the accept and the start route; a release that ended answers with its outcome sentence instead.
_ANSWERS = {
    "put_off": "Put off. The batch keeps waiting, and new changes join it.",
    "releasing": "The release is running.",
    "could_not_start": "The release could not start.",
    "another_release": "Another release is at work.",
}
# What the parts of a batch are said to update before Accept, and to run after the release, keyed
# (has a platform part, has an owner app part). A batch with no part at all has no words.
_PARTS_BEFORE = {
    (True, False): "These changes update Raphael's platform.",
    (False, True): "These changes update your Raphael app. It restarts once, is checked, rehearses the way back,"
    " and goes forward again.",
    (True, True): "These changes update Raphael's platform first, then your Raphael app."
    " If either part fails, both go back.",
}
# What the waiting batch says each part will do, before Accept. Only the platform's movement follows the tier
# (tiers 0 and 1 go forward once; tier 2 and any other tier rehearse the way back); the app's does not.
_PLATFORM_MOVES = {
    False: "goes forward once.",
    True: "goes forward, rehearses the way back, then goes forward again.",
}
_APP_MOVES = "restarts once, is checked, rehearses the way back, and goes forward again."
_NO_PARTS = "Raphael could not read which parts this release updates."
_PARTS_AFTER = {
    (True, False): "Raphael's platform now runs these changes.",
    (False, True): "Your Raphael app now runs these changes.",
    (True, True): "Raphael's platform and your Raphael app now run these changes.",
}
_BOTH_WENT_BACK = "Both parts went back."
_CHANGED = "The waiting batch changed after it was shown. Nothing was recorded; here is the new list."
# The batches an answer is under way for in this gateway: the one reservation before its action.
_RESERVED: set[int] = set()


def route(adapter: Any, action: str):
    """The handler of one release route, behind the owner authentication of the decision routes."""

    async def handle(request: web.Request) -> web.Response:
        auth_err = adapter._check_auth(request)
        if auth_err:
            return auth_err
        try:
            from gateway.run import _load_gateway_config

            if not _owner_workspace_toolset_enabled(_load_gateway_config()):
                return _refusal(
                    404, "Owner workspace is not enabled for this profile", "owner_workspace_not_enabled"
                )
            if action == "view":
                return web.json_response(_view(*await asyncio.to_thread(_read)))
            body: dict[str, Any] = {}
            if action != "start":
                body, err = await adapter._read_json_body(request)
                if err:
                    return err
            return await _answer(request, action, body)
        except release_cmd._UnreadableRecord as error:  # refused as hermes release status refuses it
            logger.warning("[api_server] owner release %s refused: %s", action, error)
            return _refusal(503, "The release record could not be read.", "release_record_unreadable")
        except Exception:
            logger.exception("[api_server] owner release %s failed", action)
            return _refusal(
                503,
                "The release decision is unavailable right now. Please try again shortly.",
                "owner_workspace_unavailable",
            )

    return handle


async def _answer(request: web.Request, action: str, body: dict[str, Any]) -> web.Response:
    """Accept, put off or start again: every read first, then one reservation, then one action."""
    batch_id, version, digest = _batch_id(request), body.get("version"), body.get("digest")
    shown = set(body) == {"version", "digest"} and type(version) is int and version >= 0 and type(digest) is str
    if batch_id is None or (action != "start" and not (shown and _DIGEST.fullmatch(digest))):
        return _refusal(400, "Invalid release decision request", "invalid_argument")
    batches, busy, held = await asyncio.to_thread(_read)
    refused = _refused(action, batch_id, version, digest, batches, busy)
    if refused:
        return _refusal(*refused, _view(batches, busy, held))
    _RESERVED.add(batch_id)
    try:
        if action != "start":
            await asyncio.to_thread(_decide, batch_id, _DECISIONS[action], version, digest)
        # Accept and start again run the start once; its own checks refuse while a release unit is at work.
        if action != "defer":
            await _run_start(batch_id)
    except PermissionError:  # the decide step refuses a kanban worker
        return _refusal(403, "Only the owner decides a release. Nothing was recorded.", "release_decision_refused")
    except ValueError:  # the batch changed between the reads and the decide step
        return _refusal(409, _CHANGED, "release_changed", _view(*await asyncio.to_thread(_read)))
    finally:
        _RESERVED.discard(batch_id)
    # One readback, for the answer and the decision it returns, so the two cannot disagree.
    batches, busy, held = await asyncio.to_thread(_read)
    if action == "defer":
        answer, message = _after_put_off(batch_id, batches, busy, held)
    else:  # accept and start again alike, whatever the start child exited with
        answer, message = _after_start(batch_id, batches, busy, held)
    return web.json_response({
        "object": "hermes.owner_workspace.release_answer",
        "answer": answer,
        "message": message,
        "decision": _view(batches, busy, held),
    })


def _after_start(
    batch_id: int, batches: list[dict[str, Any]], busy: Optional[list[tuple[str, str]]], held: Optional[str] = None
) -> tuple[str, str]:
    """The answer after the start child, as (answer, message), from the final read alone.

    The child's exit code and every earlier read decide nothing. The words agree with the decision
    returned with them: ``_release`` reads this batch from the same snapshot, and tells which batch
    a busy unit belongs to by the unit's name.
    """
    release = _release(next(batch for batch in batches if batch["batch_id"] == batch_id), busy, held)
    if release["outcome"]:  # released, restored, refused or failed: never announced as running
        return release["outcome"], release["outcome_text"]
    if release["unit_running"]:  # its own unit is starting or at work, accepted or already releasing
        return "releasing", _ANSWERS["releasing"]
    if busy:  # only units of other batches are at work, and the decision offers no start again
        return "another_release", _ANSWERS["another_release"]
    if busy == [] and release["state"] == "accepted":  # no unit of it is loaded; start again is offered
        return "could_not_start", _ANSWERS["could_not_start"]
    # Any other snapshot, as a release that stopped midway (releasing, and no unit runs) or units that
    # could not be read: the words the decision gives it.
    words = f"{release['status']} {release['unit']} {_OUTCOMES[release['outcome']]}"  # no hold notice here
    return ("stopped" if busy == [] else "unreadable"), words


def _after_put_off(
    batch_id: int, batches: list[dict[str, Any]], busy: Optional[list[tuple[str, str]]], held: Optional[str] = None
) -> tuple[str, str]:
    """The answer after the put off, as (answer, message), from the final read alone.

    Another answer, as an accept, can land before that read; the request then decides nothing.
    """
    batch = next(batch for batch in batches if batch["batch_id"] == batch_id)
    if batch["state"] == "deferred":  # still put off, and waiting
        return "put_off", _ANSWERS["put_off"]
    release = _release(batch, busy, held)  # no longer waiting: the words the decision gives it
    return release["state"], f"{release['status']} {release['unit']} {_OUTCOMES[release['outcome']]}"


def _refused(action, batch_id, version, digest, batches, busy) -> Optional[tuple[int, str, str]]:
    """Why the reads refuse the answer, as (status, message, code); None when it may go on."""
    if batch_id in _RESERVED:
        return 409, "An answer for this release is under way. Nothing was changed.", "release_under_way"
    if action != "start":
        waiting = _waiting_batch(batches)
        shown = waiting and (waiting["batch_id"], waiting["version"], waiting["digest"])
        if shown != (batch_id, version, digest):
            return 409, _CHANGED, "release_changed"
        if action == "defer" and waiting["state"] == "deferred":
            return 409, "The batch is already put off. Nothing was recorded.", "release_already_put_off"
        return None
    if busy is None:
        return 503, "Whether a release unit runs could not be read. Nothing was started.", "release_units_unreadable"
    if busy:
        return 409, "A release unit is running. Nothing was started.", "release_unit_running"
    current = _current(batches)
    if current is None or current["batch_id"] != batch_id or current["state"] not in _STARTABLE:
        return 409, "This release cannot be started again. Nothing was started.", "release_not_startable"
    return None


def _read() -> tuple[list[dict[str, Any]], Optional[list[tuple[str, str]]], Optional[str]]:
    """Every read: the release record as ``hermes release status`` reads it, which refuses a record it
    cannot read, the release units at work (None: unreadable), and last, whether Raphael holds new work."""
    batches, _live, _finished = release_cmd._record()
    try:
        busy = release_unit.busy_units()
    except release_unit.UnitError as error:
        logger.debug("[api_server] the release units could not be read: %s", error)
        busy = None
    return batches, busy, _held()


def _held() -> Optional[str]:
    """The reason the hold rule gives for holding new work, "due" or "accepted"; None for no hold.

    An error, a rule that cannot be imported, or an answer in any other form, is no hold.
    """
    try:
        from hermes_cli.release_due_hold import state  # inside the guard: an unimportable rule is no hold

        return _hold_reason(state(time.time))
    except Exception as error:
        logger.debug("[api_server] the hold on new work could not be read: %s", error)
    return None


def _hold_reason(answer: Any) -> Optional[str]:
    """The reason of an active hold answer, "due" or "accepted"; None for any other form."""
    if isinstance(answer, dict) and answer.get("active") is True and answer.get("reason") in ("due", "accepted"):
        return answer["reason"]
    return None


def _decide(batch_id: int, decision: str, version: int, digest: str) -> None:
    """The merged decide step, bound to the version and digest the owner was shown."""
    conn = release_ledger.connect()
    try:
        release_ledger.decide_release(
            conn, batch_id, decision=decision, shown_digest=digest, expected_version=version, decision_ref=_PAGE_REF
        )
    finally:
        conn.close()


async def _run_start(batch_id: int) -> None:
    """``hermes release start BATCH`` as a child process.

    Its exit code and its output go to the gateway log, never into the answer.
    """
    try:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "hermes_cli.main", "release", "start", str(batch_id),
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await child.communicate()
    except OSError:
        logger.exception("[api_server] the release start of batch %s could not run", batch_id)
        return
    logger.info(
        "[api_server] the release start of batch %s exited %s: %s",
        batch_id, child.returncode, output.decode(errors="replace").strip(),
    )


def _view(
    batches: list[dict[str, Any]], busy: Optional[list[tuple[str, str]]], held: Optional[str] = None
) -> dict[str, Any]:
    """The decision in plain words: the waiting batch, and the current or last release."""
    waiting, current = _waiting_batch(batches), _current(batches)
    return {
        "object": "hermes.owner_workspace.release_decision",
        "waiting": None if waiting is None else _waiting(waiting, held),
        "release": None if current is None else _release(current, busy, held),
    }


def _waiting_batch(batches: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    return next((batch for batch in batches if batch["state"] in _WAITING), None)


def _current(batches: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The release at work or kept for recovery, else the next accepted one, else the last that ended.

    Releases begin one at a time in batch order, so the last that ended is the last one listed.
    """
    for states, pick in ((("releasing", "failed"), 0), (("accepted",), 0), (("released", "folded"), -1)):
        found = [batch for batch in batches if batch["state"] in states]
        if found:
            return found[pick]
    return None


def _waiting(batch: dict[str, Any], held: Optional[str] = None) -> dict[str, Any]:
    from hermes_cli.owner_workspace import owner_title

    members = batch["members"]
    sentence = _TIERS.get(batch["tier"], _TIERS[2])
    if not all(member["tier_recorded"] for member in members):
        sentence = f"{RISK_NOT_RECORDED} {sentence}"
    return {
        "batch_id": batch["batch_id"],
        "status": _WAITING[batch["state"]] + (_DUE_HOLD if held == "due" and batch["state"] == "open" else ""),
        "titles": [owner_title(member["title"]) for member in members],
        "count": len(members),
        "tier": batch["tier"],
        "tier_sentence": sentence,
        "version": batch["version"],
        "digest": batch["digest"],
        "actions": ["accept"] if batch["state"] == "deferred" else ["accept", "defer"],
        "parts": _part_titles(batch),
        "parts_sentence": _waiting_parts_sentence(batch),
    }


def _waiting_parts_sentence(batch: dict[str, Any]) -> str:
    """What happens to each part of a waiting batch, true for the parts it has (the release object keeps
    ``_PARTS_BEFORE``)."""
    platform_moves = _PLATFORM_MOVES[batch["tier"] not in (0, 1)]
    return {
        (True, False): f"These changes update Raphael's platform. The release {platform_moves}",
        (False, True): f"These changes update your Raphael app. It {_APP_MOVES}",
        (True, True): "These changes update Raphael's platform first, then your Raphael app."
        f" The platform {platform_moves} The app {_APP_MOVES} If either part fails, both go back.",
    }.get(_has_parts(batch), _NO_PARTS)


def _release(
    batch: dict[str, Any], busy: Optional[list[tuple[str, str]]], held: Optional[str] = None
) -> dict[str, Any]:
    from hermes_cli.owner_workspace import owner_title

    running = None if busy is None else any(unit == release_unit.unit_name(batch["batch_id"]) for unit, _ in busy)
    titles = [owner_title(member["title"]) for member in batch["members"]]
    has_parts = _has_parts(batch)
    waits_for_work = held is not None and batch["state"] in ("accepted", "releasing") and batch["outcome"] is None
    return {
        "batch_id": batch["batch_id"],
        "state": batch["state"],
        "status": _STATES[batch["state"]],
        "unit_running": running,
        "unit": _UNIT[running],
        "outcome": batch["outcome"],
        "outcome_text": _OUTCOMES[batch["outcome"]] + (_RELEASE_HOLD if waits_for_work else ""),
        "titles": titles,
        "count": len(titles),
        # A failed release is kept for recovery and has not ended, though the record stamps its stop.
        "outcome_at": batch["outcome_at"] if batch["state"] in ("released", "folded") else None,
        # Start again: an accepted release that could not start, or one that stopped midway.
        "actions": ["start"] if busy == [] and batch["state"] in _STARTABLE else [],
        "parts": _parts_view(batch, has_parts),
        "parts_sentence": _PARTS_BEFORE.get(has_parts, ""),
        "released_parts_sentence": _released_parts_sentence(batch, has_parts),
    }


def _parts_view(batch: dict[str, Any], has_parts: tuple[bool, bool]) -> dict[str, Any]:
    """The parts of a release: titles per part, or for a batch that went back one boolean per part."""
    if batch["state"] == "folded":
        return {"platform": has_parts[0], "owner_app": has_parts[1]}
    return _part_titles(batch)


def _part_titles(batch: dict[str, Any]) -> dict[str, list[str]]:
    """The titles of the platform part and of the owner app part, as the member repositories split them."""
    from hermes_cli.owner_workspace import owner_title

    platform, app = release_ledger._parts(batch["members"])
    return {
        "platform": [owner_title(member["title"]) for member in platform],
        "owner_app": [owner_title(member["title"]) for member in app],
    }


def _has_parts(batch: dict[str, Any]) -> tuple[bool, bool]:
    """Whether the batch has a platform part and an owner app part.

    A batch that went back (folded) keeps no members, so its parts are read from the versions its release
    stored: a platform part moved PREV to a NEW that differs (without one NEW is PREV), and an owner app part
    stored APP_PREV and APP_NEW. Any other batch reads them from its members.
    """
    if batch["state"] == "folded":
        platform = batch["prev"] is not None and batch["new"] is not None and batch["prev"] != batch["new"]
        return platform, "app_new" in batch
    platform, app = release_ledger._parts(batch["members"])
    return bool(platform), bool(app)


def _released_parts_sentence(batch: dict[str, Any], has_parts: tuple[bool, bool]) -> str:
    """What now runs the changes once released; for a batch that went back with both parts, its outcome
    sentence and one more. Every other case has no words of its own."""
    if batch["state"] == "released":
        return _PARTS_AFTER.get(has_parts, "")
    if batch["outcome"] == "restored" and has_parts == (True, True):
        return f"{_OUTCOMES['restored']} {_BOTH_WENT_BACK}"
    return ""


def _batch_id(request: web.Request) -> Optional[int]:
    text = request.match_info.get("batch_id", "")
    return int(text) if _BATCH_ID.fullmatch(text) else None


def _refusal(status: int, message: str, code: str, view: Optional[dict[str, Any]] = None) -> web.Response:
    body = _openai_error(message, code=code)
    if view is not None:
        body["decision"] = view
    return web.json_response(body, status=status)
