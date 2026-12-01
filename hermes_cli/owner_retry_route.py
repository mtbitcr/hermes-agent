"""The approved alternate route for one card after a provider limit."""

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_cli import kanban_db, kanban_provider_stops
from plugins.dashboard_auth.raphael_workspace import model_policy


_OPENAI = "openai-codex"
_ANTHROPIC = "anthropic"
_ALTERNATE = {_ANTHROPIC: _OPENAI, _OPENAI: _ANTHROPIC}
_PIN_COLUMNS = (
    "assignee", "provider_override", "model_override", "reasoning_effort",
    "execution_tier", "model_policy_lock",
)
# One switch record per card: its held run and the pin it had before the
# switch. ``kanban_db.gc_events`` prunes events, never this table.
_RUN_PINS = "owner_retry_run_pins"


@dataclass(frozen=True)
class RetryRoute:
    token: str
    previous: dict
    replacement: dict

    def view(self) -> dict:
        view = {
            "token": self.token,
            "model": self.replacement["model"],
            "effort": self.replacement["reasoning_effort"],
        }
        # Older Workspace versions read three keys, so only the new direction adds one.
        if self.replacement["provider"] == _ANTHROPIC:
            view["provider"] = _ANTHROPIC
        return view


def resolve_retry_authority(value: Any) -> "dict[str, Any] | None":
    """Validate the closed transport shape for one owner retry run."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {
        "operation", "idempotency_key", "payload",
    }:
        raise ValueError("invalid owner retry authority")
    operation = value.get("operation")
    idempotency_key = value.get("idempotency_key")
    payload = value.get("payload")
    required = {"idempotency_key", "project_id", "task_id", "reason"}
    if (
        operation != "owner_task_retry"
        or not isinstance(idempotency_key, str)
        or re.fullmatch(r"[A-Za-z0-9._:-]{1,200}", idempotency_key) is None
        or not isinstance(payload, dict)
        or not required <= set(payload) <= required | {"route_token"}
        or payload.get("idempotency_key") != idempotency_key
    ):
        raise ValueError("invalid owner retry authority")
    if "route_token" in payload and (
        not isinstance(payload["route_token"], str)
        or re.fullmatch(r"[0-9a-f]{64}", payload["route_token"]) is None
    ):
        raise ValueError("invalid owner retry route token")
    return {
        "operation": operation,
        "idempotency_key": idempotency_key,
        "payload": payload,
    }

def pilot_card_id() -> str | None:
    """The one card the settings name for an alternate retry, exactly as set."""
    if "HERMES_ALTERNATE_RETRY_TASK_ID" in os.environ:
        return os.environ["HERMES_ALTERNATE_RETRY_TASK_ID"]
    return os.environ.get("HERMES_OPENAI_RETRY_TASK_ID")


def offer(
    conn: sqlite3.Connection, task: kanban_db.Task, held: sqlite3.Row, *, revision: int,
) -> RetryRoute | None:
    role, tier = task.assignee, task.execution_tier
    source = task.provider_override or ""
    provider = _ALTERNATE.get(source)
    # The gateway enables one approved card. The policy lock alone is insufficient.
    # The old setting enables the OpenAI direction only.
    if (
        provider is None
        or task.id != pilot_card_id()
        or (provider == _ANTHROPIC and "HERMES_ALTERNATE_RETRY_TASK_ID" not in os.environ)
        or task.status != "ready"
        or not task.model_policy_lock
        or any(value is not None for value in (task.claim_lock, task.current_run_id, task.worker_pid))
        or held["task_id"] != task.id
    ):
        return None
    previous = {column: getattr(task, column) for column in _PIN_COLUMNS}
    if kanban_db.task_policy_lock_error(previous):
        return None
    metadata = kanban_provider_stops._metadata(held["metadata"])
    if kanban_provider_stops._recorded_for(metadata) != (True, source):
        return None

    # Model policy stays the authority for both role-wide and task-only routes.
    try:
        if provider == _ANTHROPIC:
            # Only a role with a role-wide route on the source provider goes back; others raise ValueError.
            model_policy.assignment_for(role, source)
        assignment = model_policy.task_assignment_for(role, provider, tier)
        effort = assignment.reasoning_effort
        if provider == _ANTHROPIC:
            row = conn.execute(
                "SELECT pinned_effort FROM tasks WHERE id = ?", (task.id,),
            ).fetchone()
            if row is None:
                return None
            if row[0] is not None:
                effort = row[0]
        lock = model_policy.mint_policy_lock(
            role, provider, assignment.model, effort, tier, owner_retry=True,
        )
    except (ValueError, sqlite3.Error):
        return None
    replacement = {
        "assignee": role,
        "provider": provider,
        "model": assignment.model,
        "reasoning_effort": effort,
        "execution_tier": tier,
        "model_policy_lock": lock,
    }
    # This token checks freshness. The native owner-run authority grants permission.
    # Bind the approval to the card version that the owner saw.
    binding = [task.project_id, task.id, held["id"], revision, task.model_policy_lock, lock]
    token = hashlib.sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest()
    return RetryRoute(token, previous, replacement)


def openai_ready(role: str) -> bool:
    """Read the selected role's local sign-in expiry without a provider request."""
    from hermes_cli.auth_constants import _decode_jwt_claims
    from hermes_cli.model_update_check import _role_value, _runtime_token

    try:
        token = _role_value(role, lambda: _runtime_token(_OPENAI))
        expires_at = _decode_jwt_claims(token).get("exp")
        return (
            type(expires_at) in (int, float)
            and time.time() < expires_at < math.inf
        )
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def _auth_stores() -> "list[Path]":
    """The auth stores the preview reads in this scope: the role's own, then the shared root's."""
    from hermes_cli import auth

    shared = auth._global_auth_file_path()
    return [auth._auth_file_path(), *([shared] if shared else [])]


def _writer_holds(store: Path) -> bool:
    """Whether the writer's advisory lock on ``store`` is held: a lock file that is only there is not."""
    from hermes_cli import auth

    try:
        fd = os.open(store.with_suffix(".lock"), os.O_RDONLY)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        if auth.fcntl:
            auth.fcntl.flock(fd, auth.fcntl.LOCK_SH | auth.fcntl.LOCK_NB)
            auth.fcntl.flock(fd, auth.fcntl.LOCK_UN)
        elif auth.msvcrt:
            auth.msvcrt.locking(fd, auth.msvcrt.LK_NBLCK, 1)
            auth.msvcrt.locking(fd, auth.msvcrt.LK_UNLCK, 1)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def _store_is_well_formed(store: Path) -> bool:
    """Read ``store`` as the preview does, without its repair copy; a store that is not there is fine."""
    try:
        raw = json.loads(store.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return True
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(raw, dict):
        return False
    pool = raw.get("credential_pool")
    if pool is not None and not isinstance(pool, dict):
        return False
    rows = (pool or {}).get(_ANTHROPIC)
    if rows is None:
        return True
    return isinstance(rows, list) and all(
        isinstance(row, dict) and all(isinstance(row.get(field, ""), str) for field in ("access_token", "source"))
        for row in rows
    )


def anthropic_ready(role: str) -> bool:
    """Read the role's Anthropic subscription: no refresh, no write, no provider request."""
    from agent.anthropic_credentials import claude_code_credentials_path, is_claude_code_token_valid
    from agent.credential_pool import AUTH_TYPE_OAUTH, preview_runtime_selection
    from hermes_cli import runtime_provider
    from hermes_cli.config import load_config
    from hermes_cli.model_update_check import _role_value

    def subscription() -> str:
        # The preview copies an unparseable store aside, so it reads nothing until both stores pass.
        if not all(not _writer_holds(store) and _store_is_well_formed(store) for store in _auth_stores()):
            return ""
        # The preview also reads the shared Claude Code login, and every refresh of it holds the lock beside it.
        if _writer_holds(claude_code_credentials_path()):
            return ""
        entry, _borrowed = preview_runtime_selection(_ANTHROPIC)
        if entry is None or entry.auth_type != AUTH_TYPE_OAUTH:
            return ""
        expiry = entry.expires_at_ms
        if type(expiry) not in (int, float) or not 0 < expiry < math.inf:
            return ""
        if not is_claude_code_token_valid({"expiresAt": expiry}):
            return ""
        base_url = runtime_provider._pool_entry_base_url(entry)
        if not isinstance(base_url, str):
            return ""
        model = load_config().get("model")
        model_cfg = model if isinstance(model, dict) else {}
        _mode, endpoint = runtime_provider._pool_entry_mode_and_url(
            _ANTHROPIC, entry, model_cfg, None, base_url.rstrip("/"),
        )
        if endpoint != runtime_provider._ANTHROPIC_DEFAULT_BASE_URL:
            return ""
        return str(runtime_provider._pool_entry_api_key(entry) or "").strip()

    try:
        return bool(_role_value(role, subscription))
    except (ArithmeticError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def replacement_ready(route: RetryRoute) -> bool:
    """Check the sign-in of the replacement's own provider, in the replacement role's scope."""
    provider = route.replacement["provider"]
    role = route.replacement["assignee"]
    if provider == _OPENAI:
        return openai_ready(role)
    return provider == _ANTHROPIC and anthropic_ready(role)


def keep_switch(conn: sqlite3.Connection, task_id: str, route: RetryRoute, held_run_id: int) -> None:
    """Write the card's one switch record inside the caller's retry transaction, before :func:`repin`.

    The record is the held run and ``route.previous``, the card's pin before
    the switch; a later approved switch of the same card replaces it.
    """
    columns = ("task_id", "held_run_id", *_PIN_COLUMNS)
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_RUN_PINS} (task_id TEXT PRIMARY KEY, "
        "held_run_id INTEGER NOT NULL, "
        + ", ".join(f"{column} TEXT" for column in _PIN_COLUMNS) + ")"
    )
    conn.execute(
        f"INSERT INTO {_RUN_PINS} ({', '.join(columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)}) ON CONFLICT(task_id) DO UPDATE SET "
        + ", ".join(f"{column} = excluded.{column}" for column in columns[1:]),
        (task_id, held_run_id, *(route.previous[column] for column in _PIN_COLUMNS)),
    )


def repin(conn: sqlite3.Connection, task_id: str, route: RetryRoute, run_id: int) -> None:
    """Change the next route inside the caller's retry transaction."""
    assignments, event = kanban_db._approved_route_assignments(
        task_id, route.previous["assignee"], route.replacement,
    )
    columns = ", ".join(f"{column} = ?" for column, _ in assignments)
    values = [value for _, value in assignments]
    conn.execute(f"UPDATE tasks SET {columns} WHERE id = ?", (*values, task_id))
    kanban_db._append_event(conn, task_id, "model_route_repinned", event, run_id=run_id)
