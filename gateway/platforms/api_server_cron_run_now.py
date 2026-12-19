"""Owner Run now on the gateway: ``POST /api/cron/jobs/{job_id}/run-now``.

The gateway that serves the job's profile starts one run, or reads one request's receipt, for the
exact owner binding configured under ``cron.owner_run_now`` (null by default). It requires a real
loopback peer, a usable profile key and the exact route rule in ``gateway.api_server.allowed_routes``;
an unrestricted or prefix policy gives no authority. A start goes through the merged core
(:func:`cron.owner_manual.owner_run_now`) on a worker the drain can see from admission until the
native fence proves teardown. Answers carry fixed codes and the receipt projection only.

The parsers and the reply projection are pure and stdlib-only so the dashboard forwarder can share
them; aiohttp and the adapter internals are imported inside :func:`route`.
"""

import asyncio
import contextvars
import hmac
import ipaddress
import json
import logging
import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

ROUTE = "/api/cron/jobs/{job_id}/run-now"
RULE = f"POST {ROUTE}"
MODES = ("start", "status")
BODY_FIELDS = frozenset({"request_id", "mode", "owner_key"})
BINDING_FIELDS = frozenset({"enabled", "owner_key", "profile", "job_id"})
MAX_BODY_BYTES = 1024
RECEIPT_FIELDS = ("id", "status", "claimed_at", "started_at", "finished_at")
RECEIPT_STATES = frozenset({"claimed", "running", "completed", "failed", "unknown"})
# Refusals the core proves before it records anything.
NOT_ELIGIBLE_REASONS = frozenset({"disabled", "busy", "ineligible", "schedule_busy", "receipt_limit"})
_PROVEN_REFUSALS = NOT_ELIGIBLE_REASONS | {"held", "not_found", "bad_request"}
# How long a start answer waits for the core before it reads the same key back.
WAIT_SECONDS = 20.0
FENCE_POLL_SECONDS = 0.05

_JOB_ID = re.compile(r"[0-9a-f]{12}")
_REQUEST_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_RECEIPT_ID = re.compile(r"[0-9a-f]{32}")
_OWNER_KEY = re.compile(r"[\x21-\x7e]{1,256}")

INVALID = (400, {"detail": {"code": "invalid_request"}})
NOT_FOUND = (404, {"detail": {"code": "not_found"}})
NO_RUN_RECORDED = (404, {"detail": {"code": "no_run_recorded"}})
UNAVAILABLE = (503, {"detail": {"code": "gateway_unavailable"}})
UNCONFIRMED = (502, {"detail": {"code": "outcome_unconfirmed"}})
# The gateway's own refusals before its handler reads anything, exactly as it emits them.
GATEWAY_REFUSALS = {
    401: {"error": {"message": "Invalid gateway API key (API_SERVER_KEY)", "type": "gateway_auth_error", "code": "gateway_auth_failed"}},
    403: {"error": {"message": "Route not permitted for this profile", "type": "invalid_request_error", "param": None, "code": "route_not_allowed"}},
}


def not_eligible(reason: str) -> tuple:
    return 409, {"detail": {"code": "not_eligible", "reason": reason}}


def _no_duplicates(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field")
        result[key] = value
    return result


def job_id_ok(value: Any) -> bool:
    return isinstance(value, str) and _JOB_ID.fullmatch(value) is not None


def owner_key_ok(value: Any) -> bool:
    """Printable ASCII without spaces: multibyte, NUL and control text are refused."""
    return isinstance(value, str) and _OWNER_KEY.fullmatch(value) is not None


def canonical_profile(value: Any) -> bool:
    """One explicit profile id exactly as stored: no alias, no case variant, never ``all``."""
    if not isinstance(value, str) or value == "all":
        return False
    try:
        from hermes_cli.profiles import normalize_profile_name, validate_profile_name

        if normalize_profile_name(value) != value:
            return False
        validate_profile_name(value)
    except Exception:
        return False
    return True


def media_type_ok(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parts = [part.strip().lower() for part in value.split(";")]
    return parts[0] == "application/json" and parts[1:] in ([], ["charset=utf-8"])


def parse_request_body(raw: Any) -> Optional[dict]:
    """The request key, mode and owner key from one small strict JSON object, else None."""
    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= MAX_BODY_BYTES:
        return None
    try:
        body = json.loads(bytes(raw).decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(body, dict) or set(body) != BODY_FIELDS:
        return None
    request_id, mode, owner_key = body["request_id"], body["mode"], body["owner_key"]
    if not isinstance(request_id, str) or _REQUEST_ID.fullmatch(request_id) is None:
        return None
    if not isinstance(mode, str) or mode not in MODES or not owner_key_ok(owner_key):
        return None
    return {"request_id": request_id, "mode": mode, "owner_key": owner_key}


def binding_from_config(root: Any) -> Optional[dict]:
    """The ``cron.owner_run_now`` binding when it is exactly one valid binding, else None."""
    cron = root.get("cron") if isinstance(root, dict) else None
    binding = cron.get("owner_run_now") if isinstance(cron, dict) else None
    if not isinstance(binding, dict) or set(binding) != BINDING_FIELDS:
        return None
    if not isinstance(binding["enabled"], bool) or not owner_key_ok(binding["owner_key"]):
        return None
    if not canonical_profile(binding["profile"]) or not job_id_ok(binding["job_id"]):
        return None
    return {field: binding[field] for field in ("enabled", "owner_key", "profile", "job_id")}


def _read_strict_root(path: Any, absent: Any = None, *, blank_is_absent: bool = False) -> Any:
    """The YAML root of one config file, read so that no mapping in it can be ambiguous.

    The general loader keeps the last of two equal keys. Here a mapping that names one key twice
    loads as None, so an ambiguous mapping on the path to a setting or inside it gives no setting.
    A missing file is ``absent``; with ``blank_is_absent`` so is one with no YAML content (blank
    or only comments), as in ``_read_raw_config_root``. A file that cannot be read or parsed
    raises, and the caller grants nothing. Nothing but this route reads configuration this way.
    """
    import yaml

    class StrictLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
        pass

    def mapping(loader: Any, node: Any) -> Optional[dict]:
        value = loader.construct_mapping(node, deep=True)
        return value if len(value) == len(node.value) else None

    StrictLoader.add_constructor("tag:yaml.org,2002:map", mapping)
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except FileNotFoundError:
        return absent
    if blank_is_absent and not any(
        line.strip() and not line.lstrip().startswith("#") for line in text.splitlines()
    ):
        return absent
    return yaml.load(text, Loader=StrictLoader)


def read_binding(path: Any) -> Optional[dict]:
    """The binding in one config file read by :func:`_read_strict_root`; None when it has none."""
    return binding_from_config(_read_strict_root(path))


def read_config_snapshot(path: Any) -> tuple:
    """``(mode, patterns, root)`` of the gateway's config file from one duplicate-aware read.

    The route rule is classified by the allowlist's own pure classifier, so its normalization is
    the allowlist's; only the reading differs, and an ambiguous mapping on the path to the rule
    gives no rule. The caller takes the binding from the same ``root``. Raises when the file cannot
    be read, parsed or classified.
    """
    from gateway.platforms import api_server_route_list
    from gateway.platforms.api_server import _CONFIG_ROOT_ABSENT

    root = _read_strict_root(path, _CONFIG_ROOT_ABSENT, blank_is_absent=True)
    mode, patterns = api_server_route_list._classify_allowed_routes(root)
    return mode, patterns, root


def binding_admits(binding: Optional[dict], *, owner_key: str, profile: str, job_id: str) -> bool:
    if binding is None or binding["profile"] != profile or binding["job_id"] != job_id:
        return False
    return hmac.compare_digest(binding["owner_key"].encode("ascii"), owner_key.encode("ascii"))


def _safe_time(value: Any) -> bool:
    if not isinstance(value, str) or not value.isascii() or len(value) > 40:
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def receipt_projection(value: Any) -> Optional[dict]:
    """The receipt ID, known state and safe times, or None for anything else."""
    if not isinstance(value, dict) or set(value) != set(RECEIPT_FIELDS):
        return None
    if not isinstance(value["id"], str) or _RECEIPT_ID.fullmatch(value["id"]) is None:
        return None
    if not isinstance(value["status"], str) or value["status"] not in RECEIPT_STATES:
        return None
    if not _safe_time(value["claimed_at"]):
        return None
    if not all(value[field] is None or _safe_time(value[field]) for field in RECEIPT_FIELDS[3:]):
        return None
    return {field: value[field] for field in RECEIPT_FIELDS}


def reply_answer(mode: str, status: int, content: bytes, content_type: Optional[str]) -> tuple:
    """The dashboard's fixed answer for one gateway reply; never the reply itself."""
    try:
        payload = json.loads(content.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except Exception:
        return UNCONFIRMED
    if not media_type_ok(content_type):
        return UNCONFIRMED
    if status in GATEWAY_REFUSALS:
        # Only the gateway's own key or route refusal proves that nothing was submitted.
        return UNAVAILABLE if payload == GATEWAY_REFUSALS[status] else UNCONFIRMED
    if status == 200 or (status == 202 and mode == "start"):
        receipt = receipt_projection(payload)
        return (status, receipt) if receipt is not None else UNCONFIRMED
    if status == 409 and isinstance(payload, dict) and isinstance(payload.get("detail"), dict):
        reason = payload["detail"].get("reason")
        if isinstance(reason, str) and reason in NOT_ELIGIBLE_REASONS and payload == not_eligible(reason)[1]:
            return not_eligible(reason)
        return UNCONFIRMED
    fixed = [INVALID, NOT_FOUND, UNAVAILABLE, UNCONFIRMED] + ([NO_RUN_RECORDED] if mode == "status" else [])
    for answer in fixed:
        if (status, payload) == answer:
            return answer
    return UNCONFIRMED


def _loopback_peer(request: Any) -> bool:
    """True only when the transport peer itself is a loopback address; headers never count."""
    transport = request.transport
    peer = transport.get_extra_info("peername") if transport is not None else None
    if not isinstance(peer, (tuple, list)) or not peer or not isinstance(peer[0], str):
        return False
    try:
        address = ipaddress.ip_address(peer[0].split("%", 1)[0])
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def _fence_may_be_held(job_id: str) -> bool:
    """False only when the native fence is proven free; unreadable counts as held."""
    from cron import executions

    try:
        os.lstat(executions._owner_manual_lock_path(job_id))
    except FileNotFoundError:
        return False  # never created, so no worker or child can hold it
    except Exception:
        return True  # a metadata error proves nothing: check again
    try:
        return executions._owner_manual_worker_is_live(job_id)
    except Exception:
        return True


def _hold_active() -> bool:
    """Whether a journeys hold is detectable now, with the clock read where the hold is read."""
    from hermes_cli import journeys_hold

    return bool(journeys_hold.state(time.time()).get("active"))


def _call_core(grant: Any, call: dict, mode: str) -> Optional[dict]:
    from cron import owner_manual

    return owner_manual.owner_run_now(grant, mode=mode, **call)


def _call_soon(loop: Any, func: Any, *args: Any) -> None:
    try:
        loop.call_soon_threadsafe(func, *args)
    except RuntimeError:  # the loop is closed: nothing awaits it any more
        func(*args)


def _settle(future: Any, outcome: tuple) -> None:
    try:
        if not future.done():
            future.set_result(outcome)
    except RuntimeError:  # its loop closed: the release below must still run
        pass


def _start_worker(adapter: Any, reservation: dict, loop: Any, settled: Any, grant: Any, call: dict) -> None:
    """Run one start, then hold the drain reservation until the fence proves teardown."""
    from cron.owner_manual import OwnerRunNowRefused
    from gateway.platforms.api_server import _release_pending_api_work

    outcome: tuple = ("error", None)
    try:
        outcome = ("result", _call_core(grant, call, "start"))
    except OwnerRunNowRefused as exc:
        outcome = ("refused", str(exc.args[0]) if exc.args else "")
    except BaseException as exc:  # an unproved failure: the same key decides later
        outcome = ("error", type(exc).__name__)
    finally:
        _call_soon(loop, _settle, settled, outcome)
        if outcome[0] != "refused" or outcome[1] not in _PROVEN_REFUSALS:
            while _fence_may_be_held(call["job_id"]):
                time.sleep(FENCE_POLL_SECONDS)
        # Released only once teardown is proved: a failed inspection never reaches this line.
        _call_soon(loop, _release_pending_api_work, adapter, reservation)


def route(adapter: Any) -> Any:
    """The aiohttp handler for ``POST /api/cron/jobs/{job_id}/run-now`` on this adapter."""
    from aiohttp import web

    from gateway.platforms import api_server as gw
    from hermes_constants import get_hermes_home

    def answer(result: tuple) -> "web.Response":
        status, payload = result
        return web.json_response(payload, status=status)

    def route_not_allowed() -> "web.Response":
        return web.json_response(
            gw._openai_error("Route not permitted for this profile", code="route_not_allowed"), status=403
        )

    async def read_receipt(grant: Any, call: dict) -> Optional[dict]:
        return receipt_projection(await asyncio.to_thread(_call_core, grant, call, "status"))

    async def handle(request: "web.Request") -> "web.Response":
        from cron.owner_manual import OwnerRunNowGrant, OwnerRunNowRefused
        from hermes_cli.auth import has_usable_secret

        if not _loopback_peer(request):
            return route_not_allowed()
        auth_err = adapter._check_auth(request)
        if auth_err:
            return auth_err
        if not has_usable_secret(adapter._expected_api_key(), min_length=16):
            # _check_auth admits a keyless default listener for local wiring; this route never does.
            return web.json_response(GATEWAY_REFUSALS[401], status=401)
        try:
            from hermes_cli.config import get_config_path

            # One read gives both the exact rule and, below, the binding.
            mode, patterns, config = await asyncio.to_thread(read_config_snapshot, get_config_path())
        except Exception:
            return route_not_allowed()
        if mode != gw._ROUTES_ALLOWLIST or RULE not in patterns:
            return route_not_allowed()

        job_id = request.match_info.get("job_id", "")
        query = list(request.query.items())
        length = request.content_length
        if (
            not job_id_ok(job_id)
            or len(query) != 1
            or query[0][0] != "profile"
            or not canonical_profile(query[0][1])
            or not media_type_ok(request.headers.get("Content-Type"))
            or length is None
            or not 0 < length <= MAX_BODY_BYTES
        ):
            return answer(INVALID)
        body = parse_request_body(await request.read())
        if body is None:
            return answer(INVALID)
        profile = query[0][1]

        try:
            from hermes_cli.profiles import profile_name_for_home

            served = gw._api_request_profile.get()
            if "profile" not in request.match_info:
                served = served or profile_name_for_home(get_hermes_home())
            elif request.match_info["profile"] != served:
                served = None  # a mirror counts only for the canonical prefix the resolver selected
            binding = binding_from_config(config)
        except Exception:
            served = binding = None
        if served != profile or not binding_admits(
            binding, owner_key=body["owner_key"], profile=profile, job_id=job_id
        ):
            return answer(NOT_FOUND)
        grant = OwnerRunNowGrant(
            owner_key=binding["owner_key"], profile=binding["profile"],
            home=get_hermes_home().resolve(), job_id=binding["job_id"], enabled=binding["enabled"],
        )
        call = {"owner_key": body["owner_key"], "profile": profile, "job_id": job_id, "request_id": body["request_id"]}

        # The same key first: a recorded receipt stays readable whatever the gates say now.
        try:
            prior = await asyncio.to_thread(_call_core, grant, call, "status")
        except OwnerRunNowRefused as exc:
            code = str(exc.args[0]) if exc.args else ""
            return answer(NOT_FOUND if code == "not_found" else INVALID if code == "bad_request" else UNAVAILABLE)
        except Exception as exc:
            logger.warning("cron run-now receipt read failed: %s", type(exc).__name__)
            return answer(UNAVAILABLE)
        if prior is not None:
            receipt = receipt_projection(prior)
            return answer((200, receipt)) if receipt is not None else answer(UNCONFIRMED)
        if body["mode"] == "status":
            return answer(NO_RUN_RECORDED)
        if binding["enabled"] is not True:
            return answer(not_eligible("disabled"))

        with gw._reserve_pending_api_work(adapter) as reservation:
            runner = adapter.gateway_runner or request.app.get("gateway_runner")
            if runner is None:
                from gateway.run import _gateway_runner_ref

                runner = _gateway_runner_ref()
            if runner is None or getattr(runner, "_draining", False) or getattr(
                runner, "_external_drain_active", False
            ):
                return answer(UNAVAILABLE)
            try:
                held = await asyncio.to_thread(_hold_active)
            except Exception:
                held = False  # an unreadable hold is not a detectable one
            if held or getattr(runner, "_draining", False) or getattr(runner, "_external_drain_active", False):
                return answer(UNAVAILABLE)

            loop = asyncio.get_running_loop()
            settled = loop.create_future()
            worker = threading.Thread(
                target=contextvars.copy_context().run,
                args=(_start_worker, adapter, reservation, loop, settled, grant, call),
                name="cron-run-now",
                daemon=True,
            )
            try:
                worker.start()
            except Exception as exc:
                logger.warning("cron run-now worker did not start: %s", type(exc).__name__)
                return answer(UNAVAILABLE)
            # From here only the worker releases the reservation, after teardown.
            reservation["detached"] = True

        try:
            # Shielded: a timeout or a disconnect never reaches the worker or its fence.
            kind, value = await asyncio.wait_for(asyncio.shield(settled), WAIT_SECONDS)
        except asyncio.TimeoutError:
            kind, value = "timeout", None
        if kind == "refused" and value in ("not_found", "bad_request"):
            return answer(NOT_FOUND if value == "not_found" else INVALID)
        # The same key decides what the caller learns: 202 only with the exact durable receipt.
        try:
            receipt = await read_receipt(grant, call)
        except Exception:
            receipt = None
        if receipt is not None:
            if kind == "result" and isinstance(value, dict) and value.get("id") != receipt["id"]:
                return answer(UNCONFIRMED)
            return answer((202, receipt))
        if kind == "refused" and value in NOT_ELIGIBLE_REASONS:
            return answer(not_eligible(value))
        if kind == "refused" and value == "held":
            return answer(UNAVAILABLE)
        return answer(UNCONFIRMED)

    return handle
