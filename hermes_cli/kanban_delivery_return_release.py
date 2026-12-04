"""Card A of "A returned card's pull request goes on to merge with no operator": a review that sent H back to its
builder leaves the row in review_cards_created, so nothing read main again once H's continuation was archived.
With ``kanban.delivery.exact_base`` exactly true, :func:`release_return` reads main for such a row. Main moved on:
the row becomes base_moved once and the update step brings the same pull request up to date. Main not moved on:
one waiting record says why and the row waits. It reads main and the pull request only, sends nothing to GitHub,
and reports every refusal as a PublishRefused, which the arm step logs. In every other case it runs today's return
path itself (``_return_review``). A continuation a release spent (:func:`spent`) is no longer H's continuation, so
a refused update hands the work to its builder on a new card."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_delivery as kd

CODE = "review_return_archived"
_ROW_STATE = "review_cards_created"
_OPEN = frozenset({"todo", "ready", "running", "blocked", "review"})


def release_return(db_path: Path, row: dict, evidence: tuple, github, returned: list) -> Optional[str]:
    """Release the row whose review return's continuation is archived: the state stored (base_moved), the waiting
    code, or the closure outside the delivery step. Today's return path runs instead when no continuation is
    recorded (or only a spent one), H was not returned yet, the setting is not exactly true, the continuation is open
    or done, or another card's pull request replaces this one (the replace-close owns the row). A row not waiting on
    its review, a continuation status this step does not list, an unreadable main, a base or head git cannot read, or
    evidence that changed while GitHub was read is refused, with nothing stored."""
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
    closed = (pull.get("number"), pull.get("state")) == (number, "closed") and type(pull.get("merged")) is bool
    if not closed and not kd._open_at_head(github, repository, row, pull):
        raise kd.PublishRefused("return_pull_request", "the pull request is no longer open at H")
    refusal = None
    with kb.connect_closing(db_path=db_path) as conn, kb.write_txn(conn):
        refusal = _stale(conn, row, evidence, item)
        if refusal is None and closed:
            pass  # closed outside the delivery step: recorded below, in its own transaction, once the evidence holds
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
        return kd._closed_outside(db_path, row, pull["merged"])  # with whether GitHub shows it merged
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
