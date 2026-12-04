"""Card A of "A returned card's pull request goes on to merge with no operator": a review that sent H back to its
builder leaves the row in review_cards_created, so nothing read main again once H's continuation was archived.
With ``kanban.delivery.exact_base`` exactly true, :func:`release_return` reads main for such a row. Main moved on:
the row becomes base_moved once and the update step brings the same pull request up to date. Main not moved on:
one waiting record says why and the row waits. It reads main and the pull request only, sends nothing to GitHub,
and reports every refusal as a PublishRefused, which the arm step logs."""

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
    code, or None when today's return path is the one to run (no continuation recorded, the setting not exactly
    true, the continuation open or done). A row not waiting on its review, a continuation status this step does not
    list, an unreadable main, a base or head git cannot read, or evidence that changed while GitHub was read is
    refused, with nothing stored."""
    from hermes_cli.kanban_delivery_github import GitHubTransportError

    if row["pull_request_state"] != _ROW_STATE:
        raise kd.PublishRefused("return_row_state", f"a row in state {row['pull_request_state']!r} is not read here")
    source, head, number, repository = (row[key] for key in (
        "source_task_id", "pull_request_head", "pull_request_number", "repository"))
    with kb.connect_closing(db_path=db_path) as conn:
        _, item, status = kd._continued(conn, source, head)
        returned_before = any(record.get("head") == head for record in kd._recorded(conn, source, "review_returned"))
        waited = any(record.get("head") == head for record in kd._recorded(conn, source, CODE))
    if item is None or not returned_before or not kd.exact_base_settings() or status in _OPEN or status == "done":
        return None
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
        at_head, closed = kd._review_pull(db_path, github, repository, row)
    except GitHubTransportError as error:
        raise kd._transport_refusal(error) from None
    if not at_head:
        if closed:
            return closed  # closed outside, recorded with whether GitHub shows it merged
        raise kd.PublishRefused("return_pull_request", "the pull request is no longer open at H")
    refusal = None
    with kb.connect_closing(db_path=db_path) as conn, kb.write_txn(conn):
        refusal = _stale(conn, row, evidence, item)
        if refusal is None and moved:
            conn.execute("UPDATE kanban_deliveries SET pull_request_state = ? WHERE id = ?", (kd._BASE_MOVED, row["id"]))
            kb._append_event(conn, source, f"delivery_{kd._BASE_MOVED}", kd._outcome(
                row, repository=repository, reviewed_base=reviewed_base, observed_main=main, cards=returned,
                released_return=item))
        elif refusal is None:
            kd._waiting(conn, row, CODE, cards=returned, rework=item, reviewed_base=reviewed_base, observed_main=main)
    if refusal is not None:
        raise kd.PublishRefused(*refusal)
    return kd._BASE_MOVED if moved else CODE


def _stale(conn, row: dict, evidence: tuple, item: str) -> Optional[tuple]:
    """Why the write must not go on, as ``(code, detail)``, read inside the write transaction: the setting, the
    evidence the arm began with, the continuation, the pull request's claim, or a release this continuation
    already made for the head. A delivery_base_moved a previous version stored names no release and blocks nothing."""
    source, head = row["source_task_id"], row["pull_request_head"]
    if not kd.delivery_settings() or not kd.exact_base_settings():
        return "return_changed", "the delivery settings changed while GitHub was read"
    if kd._arm_evidence(conn, row) != evidence:
        return "return_changed", "the delivery or its cards changed while GitHub was read"
    if kd._continued(conn, source, head)[1:] != (item, "archived"):
        return "return_changed", "the continuation changed while GitHub was read"
    if kd._claimed(conn, row["repository"], row["pull_request_number"]):
        return "return_changed", "another pass holds the pull request"
    for (payload,) in conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = ?",
                                   (source, f"delivery_{kd._BASE_MOVED}")):
        released = json.loads(payload)
        if isinstance(released, dict) and released.get("head") == head and released.get("released_return") == item:
            return "return_released", "this continuation already released the pull request"
    return None
