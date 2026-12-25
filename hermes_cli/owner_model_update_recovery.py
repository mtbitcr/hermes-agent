"""End an owner's Update that was cut off, as a whole: finished, or as before the click.

The suggestion, the update record and the role settings are three stores. Before
it takes the owner's decision, ``apply_model_update`` writes what it is about to
do to one note beside the record, and removes it last. It holds the route batch
journal lock from before that write until after that removal. So a note read
under that lock is a cut Update, never a running one.

This module imports nothing heavy: every start of Hermes asks it one question.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from typing import Any, Optional

_log = logging.getLogger(__name__)

# The decision event of a cut Update keeps its payload under this kind: the lifecycle
# readers count ``recommendation_decided`` events and admit no way back to pending.
CUT_DECISION_KIND = "model_update_decision_cut"
_RECEIPTS = {"model_update_applied": "completed", "model_update_not_applied": "not_applied"}
_NOTE_FIELDS = {"board", "suggestion_id", "lifecycle_version", "decision_ref", "receipt", "prior"}
_RECEIPT_FIELDS = {"provider", "from_model", "to_model", "roles", "prior_revisions", "practice"}


def intent_path():
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root() / "raphael" / "model_policy_updates.apply.json"


def begin(state: dict) -> None:
    from hermes_cli.config import _fsync_directory
    from utils import atomic_json_write

    path = intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, state)
    _fsync_directory(path.parent)


def clear() -> None:
    from hermes_cli.config import _fsync_directory

    path = intent_path()
    path.unlink(missing_ok=True)
    _fsync_directory(path.parent)


def recover_at_start() -> None:
    """Settle a cut Update at process start; nothing in a worker, whose board is pinned to its own."""
    if os.environ.get("HERMES_KANBAN_TASK") or os.environ.get("HERMES_KANBAN_DB"):
        return
    if not intent_path().exists():
        return
    from hermes_cli.config import _route_journal_lock_held

    # A plugin that a running Update loads can import the CLI's main module in the Update's own
    # thread. The lock does not stop that thread, and the note is then the running Update's.
    if not _route_journal_lock_held():
        settle()


def read_record() -> tuple[Optional[str], list]:
    """``(exact text or None, entries)`` of the update record; only a missing file reads as none."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    token = model_policy._STRICT_MODEL_UPDATES.set(True)
    try:
        text, document = model_policy._load_model_updates(model_policy._model_updates_path(), exact=True)
    finally:
        model_policy._STRICT_MODEL_UPDATES.reset(token)
    return text, document["updates"]


def settle() -> Optional[str]:
    """End the cut Update, if there is one: ``"completed"``, ``"put_back"`` or ``"not_applied"``; None for none.

    Decided from the stores alone. Every step looks before it writes and the note
    goes last, so a cut in here is finished by the next call. Raises
    ``Unavailable`` with the note kept when a store cannot be used, or when the
    stores show no whole outcome; the note is then for the next call.
    """
    from hermes_cli import config as hermes_config
    from hermes_cli import owner_model_updates as omu

    try:
        with hermes_config._route_batch_journal_lock():
            state = _read_note()
            if state is None:
                return None
            if omu._read_undo_state() is not None:
                raise omu.Unavailable("an unfinished Undo has to be settled before the cut model update")
            with _suggestion(state) as conn:
                outcome = _settle_stores(conn, state)
            clear()
            _log.warning("a model update that was cut off was settled (%s)", outcome)
            return outcome
    except omu.Unavailable:
        raise
    except Exception as exc:
        raise omu.Unavailable("a store of the cut model update could not be used") from exc


def _settle_stores(conn: Any, state: dict) -> str:
    """Every refusal comes before the first write, so a refused note leaves the stores as they are."""
    from hermes_cli import config as hermes_config
    from hermes_cli import kanban_db
    from hermes_cli import owner_model_updates as omu
    from plugins.dashboard_auth.raphael_workspace import model_policy

    receipt = state["receipt"]
    _text, entries = read_record()
    own = [entry for entry in entries if entry.get("decision_ref") == state["decision_ref"]]
    decided = None if conn is None else _decision_event(conn, state)
    ended = None if decided is None else _ended(conn, state, decided)
    if ended is not None:
        hermes_config.reconcile_profile_route_batch_journal()
        return ended  # Only the note was left.
    if own and entries != [*_entries(state["prior"]), own[0]]:
        raise omu.Unavailable("the update record holds a later entry than the cut model update")
    if decided is not None:
        # A board whose removal has begun can still come back, so it is not a board that is gone.
        kanban_db.assert_fence_admits_mutation(conn, board=state["board"])
    journal = hermes_config._read_route_batch_journal()
    if journal is not None and journal.get("phase") != "audit-committed":
        hermes_config.reconcile_profile_route_batch_journal()  # Puts every role back; they can be read after it.

    routes = [] if receipt["practice"] else [omu._strict_route(role) for role in receipt["roles"]]
    moved = (receipt["provider"], receipt["to_model"]) in routes
    if moved:
        if (receipt["provider"], receipt["from_model"]) in routes:
            raise omu.Unavailable("the roles are split between both models")
        if not own or own[0].get("state") != "active":
            raise omu.Unavailable("the roles run the new model, but the record does not hold this update")
        if conn is not None and decided is None:
            raise omu.Unavailable("the roles run the new model, but the suggestion does not carry this decision")
    hermes_config.reconcile_profile_route_batch_journal()
    if moved:
        if conn is not None:
            _finish(conn, state)
        return "completed"
    if own:
        model_policy.restore_model_update_record(state["prior"], exact=True)
    if conn is not None:
        _reopen(conn, state)
    return "put_back"


def _read_note() -> Optional[dict]:
    """The note, checked whole: only the form that an Update writes may change a store."""
    from hermes_cli.owner_model_updates import Unavailable

    try:
        state = json.loads(intent_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise Unavailable("the note of a cut model update could not be read") from exc
    if not _is_note(state):
        raise Unavailable("the note of a cut model update is damaged")
    return state


def _is_note(state: Any) -> bool:
    if not isinstance(state, dict) or set(state) != _NOTE_FIELDS:
        return False
    receipt, version = state["receipt"], state["lifecycle_version"]
    if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_FIELDS:
        return False
    models = [receipt["provider"], receipt["from_model"], receipt["to_model"]]
    roles, revisions = receipt["roles"], receipt["prior_revisions"]
    return (
        _are_names([state["board"], state["suggestion_id"], state["decision_ref"], *models])
        and type(version) is int and version >= 0
        and isinstance(roles, list) and bool(roles) and _are_names(roles)
        and isinstance(revisions, dict) and sorted(revisions) == roles and _are_names(revisions.values())
        and receipt["practice"] is (receipt["from_model"] == receipt["to_model"])
        and _entries(state["prior"]) is not None
    )


def _are_names(values: Any) -> bool:
    return all(isinstance(value, str) and value != "" and value.isprintable() for value in values)


def _entries(text: Any) -> Optional[list]:
    """The entries of an earlier record text; None when it is not a record of this build's shape."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    if text is None:
        return []
    try:
        document = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(document, dict) or document.get("version") != model_policy._MODEL_UPDATES_SCHEMA_VERSION:
        return None
    updates = document.get("updates")
    return updates if isinstance(updates, list) else None


@contextlib.contextmanager
def _suggestion(state: dict):
    """The suggestion's open board, or None when the board or the suggestion is gone."""
    from hermes_cli import kanban_db

    with contextlib.ExitStack() as opened:
        conn = None
        if kanban_db.board_exists(state["board"]):
            conn = opened.enter_context(contextlib.closing(kanban_db.connect(board=state["board"])))
            if conn.execute(
                "SELECT 1 FROM tasks WHERE id = ? AND task_kind = 'recommendation'", (state["suggestion_id"],)
            ).fetchone() is None:
                conn = None
        if conn is None:
            _log.warning("a cut model update has no suggestion any more; its record and its settings are settled alone")
        yield conn


def _decision_event(conn: Any, state: dict) -> Optional[int]:
    """The id of the decision event this Update wrote, or None."""
    for row in conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'recommendation_decided' ORDER BY id DESC",
        (state["suggestion_id"],),
    ):
        payload = json.loads(row["payload"])
        if (payload.get("decision"), payload.get("lifecycle_version"), payload.get("owner_screen_ref")) == (
            "accepted", state["lifecycle_version"] + 1, f"owner-workspace:decisions:{state['decision_ref']}",
        ):
            return int(row["id"])
    return None


def _ended(conn: Any, state: dict, decided: int) -> Optional[str]:
    """The outcome that the Update's own receipt already states, or None."""
    row = conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? AND id > ? AND kind IN (?, ?) ORDER BY id",
        (state["suggestion_id"], decided, *_RECEIPTS),
    ).fetchone()
    return None if row is None else _RECEIPTS[row["kind"]]


def _finish(conn: Any, state: dict) -> None:
    """The receipt a completed Update still owes."""
    from hermes_cli import config as hermes_config
    from hermes_cli import kanban_db
    from hermes_cli.profiles import get_profile_dir

    revisions = {role: hermes_config.profile_route_revision(get_profile_dir(role)) for role in state["receipt"]["roles"]}
    with kanban_db.write_txn(conn):
        kanban_db._append_event(
            conn, state["suggestion_id"], "model_update_applied", {**state["receipt"], "revisions": revisions})


def _reopen(conn: Any, state: dict) -> None:
    """The suggestion as before the click, in one transaction; any other decision on it stays."""
    from hermes_cli import kanban_db

    with kanban_db.write_txn(conn):
        decided = _decision_event(conn, state)
        if decided is None:
            return  # Not decided yet, or put back by an earlier call.
        changed = conn.execute(
            "UPDATE tasks SET recommendation_decision = 'pending', recommendation_lifecycle_version = ? "
            "WHERE id = ? AND recommendation_decision = 'accepted' AND recommendation_lifecycle_version = ? "
            "AND COALESCE(recommendation_effective_state, 'none') = 'none'",
            (state["lifecycle_version"], state["suggestion_id"], state["lifecycle_version"] + 1),
        ).rowcount
        if changed:
            conn.execute("UPDATE task_events SET kind = ? WHERE id = ?", (CUT_DECISION_KIND, decided))
            kanban_db._append_event(conn, state["suggestion_id"], "model_update_put_back", state["receipt"])
