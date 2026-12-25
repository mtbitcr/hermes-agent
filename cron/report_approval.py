"""The owner's approval of one dated Project report: the private receipt format.

Facts m2-r20, producer A. Only the signed-in owner's explicit action on
``POST /api/cron/jobs`` mints an :class:`OwnerApproval`; ``cron.jobs.create_job``
then saves exactly one receipt with the job, in the optional top-level map
``report_approvals`` beside ``jobs`` in the profile's ``cron/jobs.json``::

    {"jobs": [...], "updated_at": "...",
     "report_approvals": {"<job id>": {"receipt": {...}, "superseded": false}}}

The receipt never changes. Only the store sets ``superseded`` (permanently) when
the approved definition of its job changes; an entry leaves the map only with
its job. Nothing here is ever copied into a job, a response, a log or an error.
:func:`lookup_report_approval` is card 2's bounded, read-only, checked read.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Iterable, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

SCHEMA_VERSION = 1
STEP = "project_steward_snapshot"
MAP_KEY = "report_approvals"
ENTRY_FIELDS = frozenset({"receipt", "superseded"})
RECEIPT_FIELDS = (
    "schema_version", "job_id", "namespace", "actor", "profile", "approver_ref",
    "project_id", "slug", "project_created_at", "saved_at", "run_at", "step",
    "required", "definition_sha256",
)
# The approved job definition (facts point 12); "repeat.times" is the one
# field kept from the repeat object.
DEFINITION_FIELDS = (
    "id", "created_at", "project", "name", "prompt", "schedule", "repeat.times",
    "deliver", "origin", "skills", "skill", "model", "provider", "model_snapshot",
    "provider_snapshot", "base_url", "script", "no_agent", "monitor_script",
    "monitor_url", "context_from", "enabled_toolsets", "max_turns", "workdir",
    "attach_to_session",
)
# Never set through a public update: the map, its control fields, the date,
# the replay metadata, the ID, and the create-only action.
RESERVED_UPDATE_FIELDS = frozenset({
    "id", "created_at", "idempotency", MAP_KEY, "receipt", "superseded",
    "approve_project_report",
})
MAX_STORE_BYTES = 16 * 1024 * 1024
REFUSAL = "The owner approval could not be accepted."
_HEX64 = re.compile(r"[0-9a-f]{64}")
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


class _Absent:
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "ABSENT"


ABSENT = _Absent()  # the store holds no map at all (old files keep that form)


# --------------------------------------------------------------------------
# Canonical JSON and the two digests (point 12).
# --------------------------------------------------------------------------


def _check_plain(value: Any) -> None:
    if value is None or isinstance(value, (bool, str)):
        if isinstance(value, str) and "\x00" in value:
            return  # NUL is valid JSON text; it is hashed exactly as stored
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_plain(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("ambiguous key")
            _check_plain(item)
        return
    raise ValueError("ambiguous value")


def canonical_json(value: Any) -> str:
    """Compact, sorted UTF-8 JSON (``ensure_ascii=False``); ambiguous input raises."""
    _check_plain(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _unique_pairs(pairs):
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _no_constant(_name):
    raise ValueError("nonfinite number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite number")
    return value


def strict_loads(text: str) -> Any:
    """Parse JSON refusing duplicate keys, NaN/Infinity and overflowing numbers."""
    return json.loads(
        text, object_pairs_hook=_unique_pairs, parse_constant=_no_constant,
        parse_float=_finite_float,
    )


def _identity_text(value: Any) -> str:
    if not isinstance(value, str) or not value or "\x00" in value or value != value.strip():
        raise ValueError("ambiguous identity")
    return value


def approver_ref(provider: Any, user_id: Any) -> str:
    """Lowercase SHA-256 of the ordered ``[provider, user_id]`` pair."""
    return sha256_digest([_identity_text(provider), _identity_text(user_id)])


def definition_object(job: Dict[str, Any]) -> Dict[str, Any]:
    """The approved definition fields of a stored job; absent fields stay absent."""
    if not isinstance(job, dict) or not isinstance(job.get("id"), str):
        raise ValueError("ambiguous job")
    out: Dict[str, Any] = {}
    for field in DEFINITION_FIELDS:
        if field == "repeat.times":
            if "repeat" in job:
                repeat = job["repeat"]
                if not isinstance(repeat, dict):
                    raise ValueError("ambiguous repeat")
                out["repeat"] = {"times": repeat["times"]} if "times" in repeat else {}
            continue
        if field in job:
            if field == "schedule" and not isinstance(job[field], dict):
                raise ValueError("ambiguous schedule")
            out[field] = copy.deepcopy(job[field])
    return out


def definition_digest(job: Dict[str, Any]) -> str:
    return sha256_digest(definition_object(job))


def _aware_iso(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or "\x00" in value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.isoformat() != value:
        return None
    return parsed


# --------------------------------------------------------------------------
# The grant: what only the protected owner action can mint (points 9 and 10).
# --------------------------------------------------------------------------

_MINT = object()


class OwnerApproval:
    """One verified owner approval, bound to an exact Project, owner and profile.

    Minted only by :func:`grant_owner_approval` after the served route checked
    the signed-in owner and M4 checked the Project. Never built from client
    data; ``create_job`` refuses anything else.
    """

    __slots__ = (
        "actor", "profile", "approver_ref", "namespace", "project_id", "slug",
        "project_created_at", "lifecycle_revision", "_recheck",
    )

    def __init__(self, token: object = None, **values: Any) -> None:
        if token is not _MINT:
            raise TypeError("an owner approval is minted only by the owner action")
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("an owner approval is immutable")

    def __repr__(self) -> str:
        return "OwnerApproval(<private>)"

    def recheck(self, saved_at: datetime) -> None:
        """Recheck the exact selection and revision at the protected save."""
        self._recheck(saved_at)

    def replay_binding(self) -> Dict[str, Any]:
        """What an exact retry must repeat: action, owner, profile, Project, step."""
        return {
            "action": "approve_project_report", "actor": self.actor, "profile": self.profile,
            "approver_ref": self.approver_ref, "namespace": self.namespace,
            "project_id": self.project_id, "slug": self.slug,
            "project_created_at": self.project_created_at,
            "lifecycle_revision": self.lifecycle_revision, "step": STEP, "required": True,
        }


def grant_owner_approval(
    *, actor: Any, profile: Any, provider: Any, user_id: Any, namespace: Any,
    project_id: Any, slug: Any, project_created_at: Any, lifecycle_revision: Any,
    recheck: Callable[[datetime], None],
) -> OwnerApproval:
    """Mint the grant from server-verified values only; any doubt raises ValueError."""
    for value in (actor, profile, namespace, project_id, slug):
        _identity_text(value)
    if type(project_created_at) is not int or project_created_at <= 0:
        raise ValueError("ambiguous Project creation time")
    if type(lifecycle_revision) is not int or lifecycle_revision < 0:
        raise ValueError("ambiguous lifecycle revision")
    if not callable(recheck):
        raise ValueError("the protected save needs a recheck")
    return OwnerApproval(
        _MINT, actor=actor, profile=profile, approver_ref=approver_ref(provider, user_id),
        namespace=namespace, project_id=project_id, slug=slug,
        project_created_at=project_created_at, lifecycle_revision=lifecycle_revision,
        _recheck=recheck,
    )


def require_grant(value: Any) -> OwnerApproval:
    if type(value) is not OwnerApproval:
        raise ValueError(REFUSAL)
    return value


def new_entry(grant: OwnerApproval, row: Dict[str, Any]) -> Dict[str, Any]:
    """The one receipt for the stored row ``row``, with a false mark."""
    grant = require_grant(grant)
    schedule = row.get("schedule")
    if (
        row.get("project") != grant.slug
        or not isinstance(schedule, dict)
        or schedule.get("kind") != "once"
        or _aware_iso(row.get("created_at")) is None
        or _aware_iso(schedule.get("run_at")) is None
    ):
        raise ValueError(REFUSAL)
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "job_id": row["id"],
        "namespace": grant.namespace,
        "actor": grant.actor,
        "profile": grant.profile,
        "approver_ref": grant.approver_ref,
        "project_id": grant.project_id,
        "slug": grant.slug,
        "project_created_at": grant.project_created_at,
        "saved_at": row["created_at"],
        "run_at": schedule["run_at"],
        "step": STEP,
        "required": True,
        "definition_sha256": definition_digest(row),
    }
    return {"receipt": receipt, "superseded": False}


# --------------------------------------------------------------------------
# The store's map on every write (points 13 and 14).
# --------------------------------------------------------------------------


def _well_formed(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and set(entry) == ENTRY_FIELDS
        and isinstance(entry["receipt"], dict)
        and type(entry["superseded"]) is bool
    )


def _marked(entry: Any, row: Dict[str, Any], ambiguous: bool) -> Any:
    if not _well_formed(entry) or entry["superseded"]:
        return copy.deepcopy(entry)  # kept verbatim; the checked read refuses it
    try:
        same = not ambiguous and definition_digest(row) == entry["receipt"].get("definition_sha256")
    except ValueError:
        same = False
    if same:
        return copy.deepcopy(entry)
    return {"receipt": copy.deepcopy(entry["receipt"]), "superseded": True}


def merged_map(
    disk_map: Any,
    jobs: Iterable[Any],
    *,
    removed_ids: Optional[Collection[str]] = None,
    new_entries: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Any:
    """The map to write beside ``jobs``: the authoritative map read from disk,
    without entries of removed or absent jobs, the permanent mark set for each
    job whose approved definition changed, plus the new entries of this write.
    ``ABSENT`` stays absent; a malformed map is kept verbatim and takes no new
    receipt; an existing receipt is never replaced (ValueError)."""
    if disk_map is ABSENT and not new_entries:
        return ABSENT
    if disk_map is not ABSENT and not isinstance(disk_map, dict):
        if new_entries:
            raise ValueError("the stored report approvals are malformed")
        return copy.deepcopy(disk_map)
    rows: Dict[str, Dict[str, Any]] = {}
    repeated = set()
    for job in jobs:
        if isinstance(job, dict) and isinstance(job.get("id"), str):
            if job["id"] in rows:
                repeated.add(job["id"])
            rows[job["id"]] = job
    removed = {str(i) for i in (removed_ids or ()) if i}
    out: Dict[str, Any] = {}
    for key, entry in ({} if disk_map is ABSENT else disk_map).items():
        if key in removed or key not in rows:
            continue  # intentional removal, retention, or orphan authority
        out[key] = _marked(entry, rows[key], key in repeated)
    for key, entry in (new_entries or {}).items():
        if key in out or key not in rows or key in repeated or not _well_formed(entry):
            raise ValueError("a report approval cannot be replaced or stored without its job")
        out[key] = copy.deepcopy(entry)
    return out


def map_from_payload(data: Any) -> Any:
    """The map held by a parsed jobs.json payload, or ``ABSENT``."""
    if isinstance(data, dict) and MAP_KEY in data:
        return data[MAP_KEY]
    return ABSENT


# --------------------------------------------------------------------------
# Reads: the M4 scope's receipt and card 2's checked lookup (points 15, 16).
# --------------------------------------------------------------------------


def stored_receipt(jobs_file: Path, job_id: Any) -> Optional[Dict[str, Any]]:
    """The receipt saved with ``job_id`` in ``jobs_file``, read only.

    None when the store, its map or the job's entry is absent (an old job,
    read under its normal rules). Raises when the evidence cannot be read
    (an unprovable scope); creates and repairs nothing.
    """
    try:
        with open(jobs_file, "rb") as handle:
            raw = handle.read(MAX_STORE_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > MAX_STORE_BYTES:
        raise ValueError("the job store is too large to check")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        data = json.loads(raw.decode("utf-8-sig"), strict=False)
    approvals = map_from_payload(data)
    if approvals is ABSENT:
        return None
    if not isinstance(approvals, dict):
        raise ValueError("the stored report approvals are malformed")
    if not isinstance(job_id, str) or job_id not in approvals:
        return None
    entry = approvals[job_id]
    if not _well_formed(entry):
        raise ValueError("the stored report approval is malformed")
    receipt = entry["receipt"]
    if (
        not isinstance(receipt.get("saved_at"), str)
        or not isinstance(receipt.get("slug"), str)
        or not isinstance(receipt.get("project_id"), str)
        or type(receipt.get("project_created_at")) is not int
    ):
        raise ValueError("the stored report approval is malformed")
    return copy.deepcopy(receipt)


@dataclass(frozen=True)
class ReportApprovalProof:
    """The checked values card 2 needs to recompute card 1's binding.

    ``saved_at_epoch`` is ``datetime.fromisoformat(saved_at).timestamp()``,
    the scope's ``saved_at``; ``namespace`` is the job's profile.
    """

    job_id: str
    namespace: str
    actor: str
    profile: str
    project_id: str
    slug: str
    project_created_at: int
    saved_at: str
    saved_at_epoch: float
    run_at: str
    step: str
    required: bool
    definition_sha256: str


def _stamp(path: Path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


@contextlib.contextmanager
def _not_busy(lock_file: Path):
    """Yield False when a writer holds the store's lock; never creates it."""
    try:
        handle = open(lock_file, "rb")
    except FileNotFoundError:
        yield True
        return
    try:
        if fcntl is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError:
                yield False
                return
        try:
            yield True
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _checked_receipt(receipt: Any, job: Dict[str, Any], profile: str, job_id: str) -> bool:
    if not isinstance(receipt, dict) or tuple(sorted(receipt)) != tuple(sorted(RECEIPT_FIELDS)):
        return False
    texts = ("namespace", "actor", "profile", "project_id", "slug", "job_id")
    if any(not isinstance(receipt[k], str) or not receipt[k] or "\x00" in receipt[k] for k in texts):
        return False
    saved = _aware_iso(receipt["saved_at"])
    schedule = job.get("schedule")
    repeat = job.get("repeat")
    return (
        type(receipt["schema_version"]) is int
        and receipt["schema_version"] == SCHEMA_VERSION
        and receipt["job_id"] == job_id
        and receipt["namespace"] == profile
        and isinstance(receipt["approver_ref"], str)
        and _HEX64.fullmatch(receipt["approver_ref"]) is not None
        and type(receipt["project_created_at"]) is int
        and saved is not None
        and 0 < receipt["project_created_at"] <= saved.timestamp() - 1
        and receipt["saved_at"] == job.get("created_at")
        and isinstance(schedule, dict)
        and schedule.get("kind") == "once"
        and _aware_iso(receipt["run_at"]) is not None
        and receipt["run_at"] == schedule.get("run_at")
        and isinstance(repeat, dict)
        and type(repeat.get("times")) is int
        and repeat.get("times") == 1
        and job.get("no_agent") is not True
        and job.get("project") == receipt["slug"]
        and receipt["step"] == STEP
        and receipt["required"] is True
        and isinstance(receipt["definition_sha256"], str)
        and receipt["definition_sha256"] == definition_digest(job)
    )


def lookup_report_approval(profile: Any, job_id: Any) -> Optional[ReportApprovalProof]:
    """Card 2's bounded, read-only lookup of one job's approval evidence.

    Returns the checked proof only for one consistent job in ``profile``'s
    store whose receipt is exact, unsuperseded and matches the stored
    definition, the current owner, the live Project and its original creation
    time; None on any doubt (missing, malformed, conflicting, busy or
    changing). Never creates, repairs or rewrites a store.
    """
    try:
        from hermes_cli import owner_workspace
        from hermes_cli import profiles as profiles_mod

        if not isinstance(profile, str) or not isinstance(job_id, str):
            return None
        if not _JOB_ID.fullmatch(job_id):
            return None
        profiles_mod.validate_profile_name(profile)
        if profiles_mod.normalize_profile_name(profile) != profile or not profiles_mod.profile_exists(profile):
            return None
        cron_dir = Path(profiles_mod.get_profile_dir(profile)) / "cron"
        jobs_file = cron_dir / "jobs.json"
        with _not_busy(cron_dir / ".jobs.lock") as free:
            if not free:
                return None
            before = _stamp(jobs_file)
            if before is None or before[1] > MAX_STORE_BYTES:
                return None
            with open(jobs_file, "rb") as handle:
                raw = handle.read(MAX_STORE_BYTES + 1)
            if _stamp(jobs_file) != before or len(raw) != before[1]:
                return None
        data = strict_loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            return None
        approvals = data.get(MAP_KEY)
        if not isinstance(approvals, dict):
            return None
        matches = [j for j in data["jobs"] if isinstance(j, dict) and j.get("id") == job_id]
        if len(matches) != 1:
            return None
        job = matches[0]
        entry = approvals.get(job_id)
        if not _well_formed(entry) or entry["superseded"] is not False:
            return None
        receipt = entry["receipt"]
        if not _checked_receipt(receipt, job, profile, job_id):
            return None
        saved_epoch = datetime.fromisoformat(receipt["saved_at"]).timestamp()
        if not owner_workspace.verify_report_approval_owner(
            actor=receipt["actor"], profile=receipt["profile"],
            project_id=receipt["project_id"], slug=receipt["slug"],
            project_created_at=receipt["project_created_at"], saved_at=saved_epoch,
        ):
            return None
        if _stamp(jobs_file) != before:
            return None  # the evidence changed while it was checked
        return ReportApprovalProof(
            job_id=job_id, namespace=receipt["namespace"], actor=receipt["actor"],
            profile=receipt["profile"], project_id=receipt["project_id"],
            slug=receipt["slug"], project_created_at=receipt["project_created_at"],
            saved_at=receipt["saved_at"], saved_at_epoch=saved_epoch,
            run_at=receipt["run_at"], step=receipt["step"], required=True,
            definition_sha256=receipt["definition_sha256"],
        )
    except Exception:  # uncertainty returns no proof
        return None
