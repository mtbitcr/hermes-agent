"""Card A of "A returned card's pull request goes on to merge with no operator": a review that sent H back to its
builder leaves the row in review_cards_created, so nothing read main again once H's continuation was archived.
With ``kanban.delivery.exact_base`` exactly true, :func:`release_return` reads main for such a row. Main moved on:
the row becomes base_moved once and the update step brings the same pull request up to date. Main not moved on:
one waiting record says why and the row waits. It reads main and the pull request only, sends nothing to GitHub,
and reports every refusal as a PublishRefused, which the arm step logs. In every other case it runs today's return
path itself (``_return_review``). A continuation a release spent (:func:`spent`) is no longer H's continuation, so
a refused update hands the work to its builder on a new card, on a branch of its own at H
(:func:`continuation_branch`). A pull request GitHub shows closed is recorded by the same write transaction that
rechecks the evidence. Either outcome needs the answer to be the recorded pull request, its number an int, and a
release or a waiting record needs it open at H against main as well."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_delivery as kd

CODE = "review_return_archived"
_ROW_STATE = "review_cards_created"
_OPEN = frozenset({"todo", "ready", "running", "blocked", "review"})
_BRANCH_ID = re.compile(r"[A-Za-z0-9_]+")


def release_return(db_path: Path, row: dict, evidence: tuple, github, returned: list) -> Optional[str]:
    """Release the row whose review return's continuation is archived: the state stored (base_moved), the waiting
    code, or the closure outside the delivery step, which the one write transaction that rechecks the evidence
    stores as well. Today's return path runs instead when no continuation is
    recorded (or only a spent one), H was not returned yet, the setting is not exactly true, the continuation is open
    or done, or another card's pull request replaces this one (the replace-close owns the row). A row not waiting on
    its review, a continuation status this step does not list, an unreadable main, a base or head git cannot read, a
    pull request answer that is neither the recorded number (an int) open at H against main nor that number closed
    with a merged flag, or evidence that changed while GitHub was read is refused, with nothing stored."""
    from hermes_cli.kanban_delivery_github import GitHubTransportError

    if row["pull_request_state"] != _ROW_STATE:
        raise kd.PublishRefused("return_row_state", f"a row in state {row['pull_request_state']!r} is not read here")
    source, head, number, repository = (row[key] for key in (
        "source_task_id", "pull_request_head", "pull_request_number", "repository"))
    with kb.connect_closing(db_path=db_path) as conn:
        _, item, status = kd._continued(conn, source, head)
        returned_before = any(record.get("head") == head for record in kd._recorded(conn, source, "review_returned"))
        waited = any(record.get("head") == head for record in kd._recorded(conn, source, CODE))
        replaced = kd._replaced(conn, row["id"])
    today = item is None or not returned_before or status in _OPEN or status == "done" or bool(replaced)
    if today or not kd.exact_base_settings():
        return kd._return_review(db_path, row, evidence, github, returned)
    if status != "archived":
        raise kd.PublishRefused("return_card_status", f"the continuation {item!r} is {status!r}, not archived")
    try:
        main = kd._branch_head(github, kd._PULL_REQUEST_BASE, named=True)
    except GitHubTransportError as error:
        raise kd._transport_refusal(error) from None
    if main is None:
        raise kd.PublishRefused("return_main_not_shown", "GitHub shows no main")
    with kb.connect_closing(db_path=db_path) as conn:
        reviewed_base, workdir = kd._reviewed(conn, source, head)
    if not all(kd._git_proof(workdir, commit, None)[0] for commit in (reviewed_base, head)):
        raise kd.PublishRefused("no_repository", "git holds no reviewed base or head of this delivery")
    moved = not kd.base_allows_merge(workdir, reviewed_base, main, head)
    if waited and not moved:
        return CODE  # the waiting record stands; main is read again on the next pass
    try:
        pull = kd._pull(github, repository, row)
    except GitHubTransportError as error:
        raise kd._transport_refusal(error) from None
    named = type(pull.get("number")) is int and pull["number"] == number
    closed = named and pull.get("state") == "closed" and type(pull.get("merged")) is bool
    base = pull["base"].get("ref") if isinstance(pull.get("base"), dict) else None
    opened = named and base == kd._PULL_REQUEST_BASE and kd._open_at_head(github, repository, row, pull)
    if not (closed or opened):
        raise kd.PublishRefused("return_pull_request", f"GitHub does not show pull request {number} open at {head} "
                                                       f"against {kd._PULL_REQUEST_BASE}, or closed")
    refusal = stored = None
    with kb.connect_closing(db_path=db_path) as conn, kb.write_txn(conn):
        refusal = _stale(conn, row, evidence, item)
        if refusal is None and closed:
            stored = _close_outside(conn, row, pull["merged"])  # with whether GitHub shows it merged
        elif refusal is None and moved:
            conn.execute("UPDATE kanban_deliveries SET pull_request_state = ? WHERE id = ?",
                         (kd._BASE_MOVED, row["id"]))
            kb._append_event(conn, source, f"delivery_{kd._BASE_MOVED}", kd._outcome(
                row, repository=repository, reviewed_base=reviewed_base, observed_main=main, cards=returned,
                released_return=item))
        elif refusal is None:
            kd._waiting(conn, row, CODE, cards=returned, rework=item, reviewed_base=reviewed_base, observed_main=main)
    if refusal is not None:
        raise kd.PublishRefused(*refusal)
    if closed:
        return stored
    return kd._BASE_MOVED if moved else CODE


def spent(conn, source: str, head: str, item: str) -> bool:
    """H's archived continuation ``item`` was spent by a release: a delivery_base_moved of the source card names H and
    records ``item`` as its released_return. The arm's own record, and one a previous version stored with none, spend
    nothing."""
    for (payload,) in conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = ?",
                                   (source, f"delivery_{kd._BASE_MOVED}")):
        released = json.loads(payload)
        if isinstance(released, dict) and released.get("head") == head and released.get("released_return") == item:
            return True
    return False


def continuation_branch(conn, source: str, head: str) -> str:
    """The branch H's continuation is made on. Today's name, from the source card and the first 12 characters of H,
    while no release of H spent a continuation; after one did, that name, ``-`` and the id of the newest continuation
    of H that a release spent. The archived card keeps the usual name, with whatever its builder did on it, and git
    holds a branch in one checkout only, so the new card's branch is another name at the same H, the same on every
    pass. Read from the board's records alone: an id no branch can be named after is refused as ``branch_not_at_head``,
    and a read that fails raises, never the usual name as a guess."""
    usual = f"delivery-return/{source}-{head[:12]}"
    identity = kb._review_followup_identity_key(reviewed_task_id=source, candidate=f"{head} continuation")
    for (payload,) in conn.execute("SELECT payload FROM task_events WHERE task_id = ? "
                                   "AND kind = 'review_followup_recorded' ORDER BY id DESC", (source,)):
        recorded = json.loads(payload)
        item = recorded.get("identity") == identity and recorded.get("followup_task_id")
        if item and spent(conn, source, head, item):
            if not (isinstance(item, str) and _BRANCH_ID.fullmatch(item)):
                raise kd.PublishRefused("branch_not_at_head", f"no branch can be named after the continuation {item!r}")
            return f"{usual}-{item}"
    return usual


def _stale(conn, row: dict, evidence: tuple, item: str) -> Optional[tuple]:
    """Why the write must not go on, as ``(code, detail)``, read inside the write transaction: the setting, the
    evidence the arm began with, the continuation, the pull request's claim, or another card's pull request that now
    replaces this one."""
    source, head = row["source_task_id"], row["pull_request_head"]
    if not kd.delivery_settings() or not kd.exact_base_settings():
        return "return_changed", "the delivery settings changed while GitHub was read"
    if kd._arm_evidence(conn, row) != evidence:
        return "return_changed", "the delivery or its cards changed while GitHub was read"
    if kd._continued(conn, source, head)[1:] != (item, "archived"):
        return "return_changed", "the continuation changed while GitHub was read"
    if kd._claimed(conn, row["repository"], row["pull_request_number"]):
        return "return_changed", "another pass holds the pull request"
    if kd._replaced(conn, row["id"]):
        return "return_changed", "another card's pull request replaces this one"
    return None


def _close_outside(conn, row: dict, merged: bool) -> Optional[str]:
    """What ``kd._closed_outside`` stores, inside the caller's write transaction, the one that just rechecked the
    evidence: the row's state while it is still the state, head and pull request number it was read with, and one
    delivery_closed_outside event on the source card naming them and whether GitHub shows the pull request merged.
    Returns the state stored, None for a row changed meanwhile."""
    if not conn.execute(
            "UPDATE kanban_deliveries SET pull_request_state = ? WHERE id = ? AND pull_request_state = ? "
            "AND pull_request_head = ? AND pull_request_number = ?",
            (kd._CLOSED_OUTSIDE, row["id"], row["pull_request_state"], row["pull_request_head"],
             row["pull_request_number"])).rowcount:
        return None
    kb._append_event(conn, row["source_task_id"], f"delivery_{kd._CLOSED_OUTSIDE}", kd._outcome(row, merged=merged))
    return kd._CLOSED_OUTSIDE
