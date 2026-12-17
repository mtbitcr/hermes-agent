"""Cron dashboard routes and the narrow owner-Automations API adapter.

Legacy handler bodies remain on their established helpers. The ``*_sync``
workers, profile resolution and threadpool wrapper
(``_run_cron_dashboard_io``) still live in web_server — reached via the
late-binding seam in :mod:`hermes_cli.web_deps` so
``monkeypatch.setattr(web_server, ...)`` keeps working.
"""

import asyncio  # noqa: F401 — used by handlers
import functools  # noqa: F401
import hashlib
import json
import logging
from datetime import datetime
from typing import Optional  # noqa: F401

from fastapi import APIRouter, HTTPException, Request  # noqa: F401
from fastapi.responses import JSONResponse, Response  # noqa: F401

from hermes_cli.dashboard_auth.audit import AuditEvent, AuditWriteError, audit_log
from hermes_cli.dashboard_auth.token_auth import (
    register_machine_token_family,
    register_token_route,
    register_token_route_template,
    transport_peer_ip,
)

from hermes_cli.web_deps import late
from hermes_cli.web_models import (
    CronJobCreate,
    CronJobUpdate,
    AutomationBlueprintInstantiate,
)

# Same logger the handlers used before extraction (identical logger object).
_log = logging.getLogger("hermes_cli.web_server")

router = APIRouter()

from plugins.dashboard_auth.raphael_workspace import (  # noqa: E402
    AUTOMATIONS_GRANT,
    AUTOMATIONS_SCOPE,
    AUTOMATIONS_TOKEN_PREFIX,
)

_AUTOMATIONS_LITERAL_ROUTES = (
    ("GET", "/api/cron/jobs"),
    ("GET", "/api/cron/executions"),
    ("GET", "/api/cron/schedule-preview"),
    ("POST", "/api/cron/jobs"),
)
_AUTOMATIONS_TEMPLATE_ROUTES = (
    ("POST", "/api/cron/jobs/{job_id}/pause"),
    ("POST", "/api/cron/jobs/{job_id}/resume"),
    ("POST", "/api/cron/executions/{execution_id}/resend"),
)
_RUN_NOW_ROUTE = "/api/cron/jobs/{job_id}/run-now"

def _register_automations_machine_routes() -> None:
    register_machine_token_family(AUTOMATIONS_TOKEN_PREFIX, strict_audit=True)
    for method, path in _AUTOMATIONS_LITERAL_ROUTES:
        register_token_route(
            path,
            method=method,
            required_scope=AUTOMATIONS_SCOPE,
            optional=True,
            strict_audit=True,
        )
    for method, path in _AUTOMATIONS_TEMPLATE_ROUTES:
        register_token_route_template(
            path,
            method=method,
            required_scope=AUTOMATIONS_SCOPE,
            optional=True,
            strict_audit=True,
        )
    # Run now takes the strict machine credential only: no optional policy, so an
    # interactive session alone never reaches it.
    register_token_route_template(
        _RUN_NOW_ROUTE,
        method="POST",
        required_scope=AUTOMATIONS_SCOPE,
        strict_audit=True,
    )


_register_automations_machine_routes()


def _audit_automations_machine_success(
    request: Request, *, action: str, job_id: Optional[str] = None
) -> None:
    if not getattr(request.state, "token_authenticated", False):
        return
    principal = request.state.token_principal
    try:
        audit_log(
            AuditEvent.TOKEN_AUTH_SUCCESS,
            strict=True,
            provider=principal.provider,
            principal=principal.principal,
            credential_id=principal.credential_id,
            grant=AUTOMATIONS_GRANT,
            source="raphael-automations",
            method=request.method,
            route_template=getattr(
                request.state, "token_route_template", request.url.path
            ),
            action=action,
            job_id=job_id,
            decision="allow",
            status=200,
            ip=transport_peer_ip(request),
        )
        request.state.token_route_audited = True
    except AuditWriteError as exc:
        raise HTTPException(status_code=503, detail="Service Unavailable") from exc

# Late-bound web_server helpers (resolved at call time; cycle-safe,
# monkeypatch-transparent — includes config readers so existing
# ``monkeypatch.setattr(web_server, "load_config", ...)`` idioms behave
# identically for these routes).
_run_cron_dashboard_io = late("_run_cron_dashboard_io")
_list_cron_jobs_sync = late("_list_cron_jobs_sync")
_get_cron_job_sync = late("_get_cron_job_sync")
_list_cron_job_runs_sync = late("_list_cron_job_runs_sync")
_list_cron_executions_sync = late("_list_cron_executions_sync")
_create_cron_job_sync = late("_create_cron_job_sync")
_update_cron_job_sync = late("_update_cron_job_sync")
_pause_cron_job_sync = late("_pause_cron_job_sync")
_resume_cron_job_sync = late("_resume_cron_job_sync")
_trigger_cron_job_sync = late("_trigger_cron_job_sync")
_delete_cron_job_sync = late("_delete_cron_job_sync")
_find_cron_job_profile = late("_find_cron_job_profile")
_fire_cron_job_for_profile = late("_fire_cron_job_for_profile")
_forward_cron_fire_to_gateway = late("_forward_cron_fire_to_gateway")
_forward_cron_resend_to_gateway = late("_forward_cron_resend_to_gateway")
_forward_cron_run_now_to_gateway = late("_forward_cron_run_now_to_gateway")
_read_cron_run_now_binding = late("_read_cron_run_now_binding")
_cron_profile_home = late("_cron_profile_home")
_gateway_intentionally_stopped = late("_gateway_intentionally_stopped")
_notify_cron_provider_for_profile = late("_notify_cron_provider_for_profile")
_call_cron_for_profile = late("_call_cron_for_profile")
_raise_if_cron_registration_error = late("_raise_if_cron_registration_error")
load_config = late("load_config")
cfg_get = late("cfg_get")

# Retry-After hint (seconds) stamped on retryable cron-fire 503s. Sized to
# clear the common transient windows — a scale-to-zero wake or an s6 gateway
# restart completes well within a minute — so a scheduler that honors it
# spaces its next attempt PAST the outage window instead of burning its whole
# retry budget inside it (OOF-266). Honored by QStash once NAS propagates it;
# harmless (ignored) until then.
_CRON_FIRE_RETRY_AFTER_SECONDS = 60


async def list_cron_jobs(profile: str = "all", include_project: bool = False):
    if include_project:
        return await _run_cron_dashboard_io(_list_cron_jobs_sync, profile, True)
    return await _run_cron_dashboard_io(_list_cron_jobs_sync, profile)


def _capability_requested(request: Request, capability: str) -> bool:
    """True only when ``?capabilities=`` is given exactly once and names ``capability``."""
    raw_values = request.query_params.getlist("capabilities")
    if len(raw_values) != 1 or len(raw_values[0]) > 256:
        return False
    return capability in {t.strip() for t in raw_values[0].split(",")}


def _automation_project_requested(request: Request) -> bool:
    return _capability_requested(request, "automation_project")


def _with_run_now_hint_sync(jobs):
    """``jobs`` with ``run_now: {"available": true}`` on each profile's one configured job.

    Only a job listed under a profile whose own valid ``cron.owner_run_now`` binding names that
    profile and that job, with ``enabled: true``, gets the hint, on a new job object. The hint
    is not admission: holds, drains and eligibility stay the gateway's. A binding that is
    missing, invalid or unreadable gives no hint, and the read still answers.
    """
    bindings = {}
    for job in jobs:
        profile = job.get("profile") if isinstance(job, dict) else None
        if not isinstance(profile, str) or profile in bindings:
            continue
        try:
            name, home = _cron_profile_home(profile)
            bindings[profile] = _read_cron_run_now_binding(home) if name == profile else None
        except Exception as exc:
            _log.warning("cron run-now binding could not be read (%s)", type(exc).__name__)
            bindings[profile] = None
    hinted = []
    for job in jobs:
        profile = job.get("profile") if isinstance(job, dict) else None
        binding = bindings.get(profile) if isinstance(profile, str) else None
        if (
            binding is not None
            and binding["enabled"] is True
            and binding["profile"] == job["profile"]
            and binding["job_id"] == job.get("id")
        ):
            job = {**job, "run_now": {"available": True}}
        hinted.append(job)
    return hinted


@router.get("/api/cron/jobs")
async def list_cron_jobs_route(request: Request, profile: str = "all"):
    result = await list_cron_jobs(profile, _automation_project_requested(request))
    # Run now hint (opt-in): only for a caller admitted by the strict Automations machine credential.
    if getattr(request.state, "token_authenticated", False) and _capability_requested(
        request, "automation_run_now_v1"
    ):
        result = await _run_cron_dashboard_io(_with_run_now_hint_sync, result)
    _audit_automations_machine_success(request, action="list")
    return result


@router.get("/api/cron/executions")
async def list_cron_executions_route(
    request: Request, profile: str = "all", limit: int = 100
):
    result = await _run_cron_dashboard_io(
        _list_cron_executions_sync, profile, limit
    )
    _audit_automations_machine_success(request, action="history")
    return result


@router.get("/api/cron/jobs/{job_id}")
async def get_cron_job(job_id: str, profile: Optional[str] = None):
    return await _run_cron_dashboard_io(_get_cron_job_sync, job_id, profile)


@router.get("/api/cron/jobs/{job_id}/runs")
async def list_cron_job_runs(job_id: str, profile: Optional[str] = None, limit: int = 20):
    return await _run_cron_dashboard_io(_list_cron_job_runs_sync, job_id, profile, limit)


def _preview_cron_schedule_sync(schedule: str, profile: Optional[str] = None):
    """First run of ``schedule`` in ``profile``, computed as create_job computes it.

    parse_schedule and compute_next_run run under the profile's home, as
    ``_call_cron_for_profile`` runs create_job, so the profile's time zone
    applies. Nothing is written: no job store, no state, no file.
    """
    from cron import jobs as cron_jobs
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    _profile_name, home = _cron_profile_home(profile)
    token = set_hermes_home_override(str(home))
    try:
        now = cron_jobs._hermes_now()
        # A first run that cannot be computed is refused like a schedule that does not parse:
        # a cron date that never comes is a ValueError, a time out of range an OverflowError.
        try:
            parsed = cron_jobs.parse_schedule(schedule)
            next_run_at = cron_jobs.compute_next_run(parsed)
        except (ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        reset_hermes_home_override(token)
    # A one-time start before now is refused, inside the one-shot grace window too:
    # create_job would still accept it, but the run it describes has already passed.
    if parsed["kind"] == "once" and (
        next_run_at is None or datetime.fromisoformat(next_run_at) < now
    ):
        raise HTTPException(
            status_code=409,
            detail={"code": "schedule_in_past", "now": now.isoformat()},
        )
    return {"now": now.isoformat(), "next_run_at": next_run_at}


@router.get("/api/cron/schedule-preview")
async def preview_cron_schedule_route(
    request: Request, schedule: str, profile: Optional[str] = None
):
    """When ``schedule`` would first run in ``profile``, and the platform's time now.

    Read-only: answers the ``next_run_at`` create_job would store, without
    creating anything. A one-time start before now answers 409
    ``schedule_in_past``.
    """
    result = await _run_cron_dashboard_io(_preview_cron_schedule_sync, schedule, profile)
    _audit_automations_machine_success(request, action="preview")
    return result


async def create_cron_job(body: CronJobCreate, profile: Optional[str] = None, idempotency_key: Optional[str] = None):
    return await _run_cron_dashboard_io(_create_cron_job_sync, body, profile, idempotency_key)


@router.post("/api/cron/jobs")
async def create_cron_job_route(request: Request, body: CronJobCreate, profile: Optional[str] = None):
    idempotency_key = request.headers.get("idempotency-key")
    result = await create_cron_job(body, profile, idempotency_key)
    _audit_automations_machine_success(request, action="create", job_id=result.get("id"))
    return result


@router.get("/api/cron/delivery-targets")
async def get_cron_delivery_targets():
    """Delivery targets the cron dropdown should offer.

    Always includes the implicit ``local`` option. Beyond that, the list is
    derived dynamically from the configured gateway platforms via
    ``cron.scheduler.cron_delivery_targets()`` — no hardcoded platform list. A
    configured platform that hasn't set its cron home channel is still returned
    with ``home_target_set: false`` so the UI can surface it as "configure a
    home channel first" rather than hiding it.
    """
    targets = [
        {
            "id": "local",
            "name": "Local (save only)",
            "home_target_set": True,
            "home_env_var": None,
        }
    ]
    try:
        from cron.scheduler import cron_delivery_targets

        targets.extend(cron_delivery_targets())
    except Exception:
        _log.exception("GET /api/cron/delivery-targets failed")
    return {"targets": targets}


@router.put("/api/cron/jobs/{job_id}")
async def update_cron_job(job_id: str, body: CronJobUpdate, profile: Optional[str] = None):
    return await _run_cron_dashboard_io(_update_cron_job_sync, job_id, body, profile)


async def pause_cron_job(job_id: str, profile: Optional[str] = None):
    return await _run_cron_dashboard_io(_pause_cron_job_sync, job_id, profile)


@router.post("/api/cron/jobs/{job_id}/pause")
async def pause_cron_job_route(
    request: Request, job_id: str, profile: Optional[str] = None
):
    result = await pause_cron_job(job_id, profile)
    _audit_automations_machine_success(request, action="pause", job_id=job_id)
    return result


async def resume_cron_job(job_id: str, profile: Optional[str] = None):
    return await _run_cron_dashboard_io(_resume_cron_job_sync, job_id, profile)


@router.post("/api/cron/jobs/{job_id}/resume")
async def resume_cron_job_route(
    request: Request, job_id: str, profile: Optional[str] = None
):
    result = await resume_cron_job(job_id, profile)
    _audit_automations_machine_success(request, action="resume", job_id=job_id)
    return result


@router.post("/api/cron/executions/{execution_id}/resend")
async def resend_cron_execution_route(
    request: Request, execution_id: str, profile: Optional[str] = None
):
    """Owner re-send of one run's failed chats, decided and done by the gateway.

    The request id travels to the profile's own gateway as-is (the gateway
    validates it) and the gateway's answer comes back unchanged. 503
    ``gateway_unavailable`` means the gateway was never reached, so nothing
    was claimed.
    """
    # Unknown or invalid profile answers 400/404 before anything is audited or sent.
    profile_name, _home = await _run_cron_dashboard_io(_cron_profile_home, profile)
    # Audited before forwarding: an audit failure must stop the send.
    _audit_automations_machine_success(request, action="resend")
    try:
        body = await request.json()
    except Exception:
        body = None
    request_id = body.get("request_id") if isinstance(body, dict) else None
    forwarded = await _forward_cron_resend_to_gateway(
        profile_name, execution_id, request_id
    )
    if forwarded is None:
        return JSONResponse(
            status_code=503, content={"detail": {"code": "gateway_unavailable"}}
        )
    status_code, content, content_type = forwarded
    return Response(
        content=content,
        status_code=status_code,
        headers={"content-type": content_type} if content_type else None,
    )


@router.post(_RUN_NOW_ROUTE)
async def run_now_cron_job_route(request: Request, job_id: str):
    """Owner Run now of the one configured automation, decided and run by its gateway.

    Machine credential only. The explicit canonical profile, the strict body and the profile's
    ``cron.owner_run_now`` binding are checked first; then the admission is audited, and only
    then is the request forwarded. Answers are fixed codes or the receipt projection, never the
    gateway's reply.
    """
    from gateway.platforms.api_server_cron_run_now import (
        INVALID,
        MAX_BODY_BYTES,
        NOT_FOUND,
        binding_admits,
        canonical_profile,
        job_id_ok,
        media_type_ok,
        parse_request_body,
    )

    def fixed(answer):
        return JSONResponse(status_code=answer[0], content=answer[1])

    if not getattr(request.state, "token_authenticated", False):
        return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    query = request.query_params.multi_items()
    length = request.headers.get("content-length") or ""
    if (
        not job_id_ok(job_id)
        or len(query) != 1
        or query[0][0] != "profile"
        or not canonical_profile(query[0][1])
        or not media_type_ok(request.headers.get("content-type"))
        or not length.isdigit()
        or not 0 < int(length) <= MAX_BODY_BYTES
    ):
        return fixed(INVALID)
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY_BYTES:
            return fixed(INVALID)
    body = parse_request_body(raw)
    if body is None:
        return fixed(INVALID)
    try:
        profile, home = await _run_cron_dashboard_io(_cron_profile_home, query[0][1])
    except HTTPException:
        return fixed(NOT_FOUND)
    try:
        binding = await _run_cron_dashboard_io(_read_cron_run_now_binding, home)
    except Exception as exc:
        _log.warning("cron run-now binding could not be read (%s)", type(exc).__name__)
        binding = None
    if profile != query[0][1] or not binding_admits(
        binding, owner_key=body["owner_key"], profile=profile, job_id=job_id
    ):
        return fixed(NOT_FOUND)

    # Audited before forwarding: an audit failure must stop the request. The record carries
    # identifiers and a one-way correlation value only: never the body, a key or the binding.
    principal = request.state.token_principal
    correlation = hashlib.sha256(
        json.dumps(["run-now", profile, job_id, body["request_id"]]).encode("utf-8")
    ).hexdigest()[:16]
    try:
        audit_log(
            AuditEvent.TOKEN_AUTH_SUCCESS,
            strict=True,
            provider=principal.provider,
            principal=principal.principal,
            credential_id=principal.credential_id,
            grant=AUTOMATIONS_GRANT,
            source="raphael-automations",
            method=request.method,
            route_template=getattr(request.state, "token_route_template", _RUN_NOW_ROUTE),
            action="run_now_start" if body["mode"] == "start" else "run_now_status",
            scope=AUTOMATIONS_SCOPE,
            decision="allow",
            profile=profile,
            job_id=job_id,
            correlation=correlation,
            ip=transport_peer_ip(request),
        )
        request.state.token_route_audited = True
    except AuditWriteError as exc:
        raise HTTPException(status_code=503, detail="Service Unavailable") from exc
    return fixed(await _forward_cron_run_now_to_gateway(profile, home, job_id, body))


@router.post("/api/cron/jobs/{job_id}/trigger")
async def trigger_cron_job(job_id: str, profile: Optional[str] = None):
    return await _run_cron_dashboard_io(_trigger_cron_job_sync, job_id, profile)


@router.delete("/api/cron/jobs/{job_id}")
async def delete_cron_job(job_id: str, profile: Optional[str] = None):
    return await _run_cron_dashboard_io(_delete_cron_job_sync, job_id, profile)


@router.post("/api/cron/fire")
async def cron_fire_webhook(request: Request):
    """Chronos managed-cron fire webhook (NAS -> agent) — gateway forwarder.

    Authenticated by a short-lived NAS-minted JWT (verified by the pluggable
    Chronos fire-verifier), NOT the dashboard session cookie — so this path is
    in ``PUBLIC_API_PATHS`` to bypass the dashboard auth gate, and the JWT is
    the real gate.

    The dashboard is only the PUBLIC DOOR here (on hosted deployments the Fly
    proxy exposes exactly one port, the dashboard's). Cron execution belongs
    to the GATEWAY process, which owns the live platform adapters — required
    for relay-fronted logical platforms (their only sender is the live relay
    adapter) and E2EE rooms, neither of which the dashboard's standalone send
    path can serve. So after verifying the JWT this handler FORWARDS the fire
    to the gateway api_server's own ``/api/cron/fire`` on loopback and passes
    the gateway's response through (the gateway re-verifies the JWT — defense
    in depth, no new trust link).

    Gateway unreachable (scale-to-zero wake still booting, restart window,
    api_server disabled) → 503, so NAS retries per the Chronos contract
    (non-2xx = retryable). The store CAS claim de-dupes the eventual double
    fire. Deliberately NO local-execution fallback: delivering from the wrong
    process is worse than a delayed retry.
    """
    from plugins.cron_providers.chronos.verify import get_fire_verifier

    auth = request.headers.get("Authorization", "")
    token = auth[7:].strip() if auth.startswith("Bearer ") else ""

    cfg = await asyncio.to_thread(load_config)
    claims = get_fire_verifier()(
        token=token,
        expected_audience=cfg_get(cfg, "cron", "chronos", "expected_audience", default=""),
        jwks_or_key=cfg_get(cfg, "cron", "chronos", "nas_jwks_url", default="") or None,
        issuer=cfg_get(cfg, "cron", "chronos", "portal_url", default="") or None,
    )
    if claims is None:
        return JSONResponse({"error": "invalid fire token"}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        body = {}
    job_id = (body or {}).get("job_id") if isinstance(body, dict) else None
    if not job_id:
        return JSONResponse({"error": "missing job_id"}, status_code=400)

    # _find_cron_job_profile walks every profile and lists its jobs (file
    # I/O per profile) — run it off the event loop like the other cron
    # dashboard endpoints.
    profile = await _run_cron_dashboard_io(_find_cron_job_profile, job_id)
    if not profile:
        # Job is gone (cancelled / completed) — nothing to fire. 200 so NAS
        # does not retry a fire that is intentionally absent.
        return JSONResponse({"status": "gone", "job_id": job_id}, status_code=200)

    forwarded = await _forward_cron_fire_to_gateway(profile, job_id, auth)
    if forwarded is None:
        # Gateway unreachable. Split by OPERATOR INTENT (OOF-266):
        #
        # - Deliberately stopped gateway (durable desired_state == "stopped",
        #   written only by the s6 lifecycle commands): retrying can never
        #   succeed until a human starts the gateway again, so the retry
        #   budget is pure waste and the resulting 503→502 storms page the
        #   NAS on-call for a non-incident. Drop with 200 + a structured log
        #   line, mirroring NAS's own instance_stopped drop in the relay.
        #   The fire is NOT lost silently: the log names job and profile,
        #   and the gateway's Chronos provider reconciles + re-arms every
        #   job on its next startup (plugins/cron_providers/chronos
        #   start() -> reconcile()), so fires resume when the operator
        #   starts the gateway.
        #
        # - Transient window (scale-to-zero wake, restart, crash loop —
        #   desired_state is "running" or unknown): keep the retryable 503,
        #   but stamp Retry-After so a scheduler that honors it spaces its
        #   next attempt past the wake/restart window instead of exhausting
        #   the whole retry budget inside it.
        if await _run_cron_dashboard_io(_gateway_intentionally_stopped, profile):
            _log.info(
                "cron fire dropped: gateway for profile %r is deliberately "
                "stopped (desired_state=stopped); job %s will resume via "
                "Chronos reconcile on next gateway start",
                profile, job_id,
            )
            return JSONResponse(
                {
                    "status": "gateway_stopped",
                    "detail": "gateway deliberately stopped; fire dropped, "
                              "jobs re-arm on next gateway start",
                    "job_id": job_id,
                    "profile": profile,
                },
                status_code=200,
            )
        return JSONResponse(
            {
                "error": "gateway unreachable; retry",
                "job_id": job_id,
                "profile": profile,
            },
            status_code=503,
            headers={"Retry-After": str(_CRON_FIRE_RETRY_AFTER_SECONDS)},
        )
    status_code, gateway_body = forwarded
    if isinstance(gateway_body, dict):
        gateway_body.setdefault("job_id", job_id)
    headers = (
        # The gateway's own 503s (draining, admission failure) are equally
        # transient — give the scheduler the same spacing hint.
        {"Retry-After": str(_CRON_FIRE_RETRY_AFTER_SECONDS)}
        if status_code == 503
        else None
    )
    return JSONResponse(gateway_body, status_code=status_code, headers=headers)


@router.get("/api/cron/blueprints")
async def list_cron_blueprints():
    """Return the blueprint catalog as form schemas for the dashboard gallery.

    The ``deliver`` slot's options are rewritten from the user's actually
    configured gateway platforms (plus the universal origin/local/all), so the
    form never offers a platform that isn't connected.
    """
    try:
        from cron.blueprint_catalog import CATALOG, blueprint_catalog_entry

        deliver_options = None
        try:
            from cron.scheduler import cron_delivery_targets

            platforms = [t["id"] for t in cron_delivery_targets() if t.get("id")]
            deliver_options = ["origin", "local", *platforms]
        except Exception:
            _log.debug("cron_delivery_targets unavailable; using static deliver options", exc_info=True)

        entries = []
        for r in CATALOG:
            entry = blueprint_catalog_entry(r)
            if deliver_options:
                for f in entry.get("fields", []):
                    if f.get("name") == "deliver":
                        f["options"] = deliver_options
            entries.append(entry)
        return {"blueprints": entries}
    except Exception as e:
        _log.exception("GET /api/cron/blueprints failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/cron/blueprints/instantiate")
async def instantiate_blueprint(body: AutomationBlueprintInstantiate, profile: str = "default"):
    """Fill a blueprint's slots and create the cron job (form-submit path)."""
    try:
        from cron.blueprint_catalog import fill_blueprint, get_blueprint, BlueprintFillError

        blueprint = get_blueprint(body.blueprint)
        if blueprint is None:
            raise HTTPException(status_code=404, detail=f"Unknown blueprint: {body.blueprint}")
        try:
            spec = fill_blueprint(blueprint, body.values)
        except BlueprintFillError as exc:
            # Field-level validation error — 422 so the form can show it inline.
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # Blueprint-created jobs deliver to the dashboard's configured target by
        # default; the form's deliver slot overrides via spec["deliver"].
        spec.pop("origin", None)
        # create_job does per-profile file I/O — keep it off the event loop
        # like the sibling cron endpoints (partial avoids **spec keys ever
        # colliding with the wrapper's own parameters).
        _create = functools.partial(_call_cron_for_profile, profile, "create_job", **spec)
        created = await _run_cron_dashboard_io(_create)
        # Same contract as the other dashboard mutations: reconcile the
        # profile-scoped provider (best-effort; fail-closed for external
        # providers on a multi-profile dashboard). Off the event loop —
        # a Chronos reconcile does file I/O plus NAS network calls.
        await _run_cron_dashboard_io(_notify_cron_provider_for_profile, profile)
        return created
    except HTTPException:
        raise
    except Exception as e:
        _raise_if_cron_registration_error(e)
        _log.exception("POST /api/cron/blueprints/instantiate failed")
        raise HTTPException(status_code=400, detail=str(e))
