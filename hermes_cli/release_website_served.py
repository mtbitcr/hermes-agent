"""Read-only reader of the website's main and live refs, the quality check on main and the served version marker (release card 2)."""
import http.client
import json
import re
import ssl
import time

from hermes_cli.kanban_delivery_github import GitHubTransport

# Copied, not imported: the receipt checker and the ledger are dormant modules. A test pins every value equal to theirs.
REPOSITORY = "mtbitcr/raphael-first-project"
ORIGIN = "https://raphael.agentsbridge.net"
MAIN_REF, LIVE_REF, CHECK_NAME = "refs/heads/main", "refs/heads/live", "quality"
_CONCLUSIONS = frozenset({"success", "failure", "cancelled", "skipped", "neutral", "timed_out", "action_required", "stale",
                          "startup_failure"})
_HOST, _PATH, _TIMEOUT, _MAX_BODY = "raphael.agentsbridge.net", "/version.json", 10, 1024
_HEADERS = {"Accept": "application/json", "Cache-Control": "no-cache", "User-Agent": "hermes-release-website-reader"}
_SHA, _DEPLOYMENT = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{8}")
_MEDIA_TYPE = re.compile(r"application/json(?:\s*;\s*charset=utf-8)?", re.IGNORECASE)
_monotonic = time.monotonic


class _Stop(Exception):
    """One failed marker read; its only argument is the fixed reason code, never text from a reply."""


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_sha(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None and value != "0" * 40


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _open_marker():
    # Built as the GitHub transport builds its connection: verified certificate and host name, no redirect, no proxy.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    return http.client.HTTPSConnection(_HOST, 443, timeout=_TIMEOUT, context=context)


def _no_duplicates(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _body(response):
    """At most _MAX_BODY bytes, read in chunks, each started before the deadline."""
    deadline, body = _monotonic() + _TIMEOUT, b""
    while True:
        if _monotonic() >= deadline:
            raise TimeoutError
        chunk = response.read1(_MAX_BODY + 1 - len(body))
        if not chunk:
            break
        body += chunk
        if len(body) > _MAX_BODY:
            raise _Stop("served_invalid_marker")
    if response.length:
        raise http.client.IncompleteRead(body, response.length)
    return body


def _identity(body):
    try:
        marker = json.loads(body.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError):
        raise _Stop("served_invalid_marker") from None
    if not isinstance(marker, dict) or set(marker) != {"commit", "deployment"}:
        raise _Stop("served_invalid_marker")
    commit, deployment = marker["commit"], marker["deployment"]
    if not _is_sha(commit) or not isinstance(deployment, str) or not _DEPLOYMENT.fullmatch(deployment):
        raise _Stop("served_invalid_marker")
    return commit, deployment


def _sample():
    """One bounded GET of the marker on a connection of its own: (commit, deployment), or _Stop with the reason."""
    connection = None
    try:
        connection = _open_marker()
        connection.request("GET", _PATH, headers=_HEADERS)
        response = connection.getresponse()
        if response.status != 200:
            raise _Stop("served_http_status")
        if not _MEDIA_TYPE.fullmatch((response.getheader("Content-Type") or "").strip()):
            raise _Stop("served_invalid_marker")
        return _identity(_body(response))
    except _Stop:
        raise
    except TimeoutError:
        raise _Stop("served_timeout") from None
    except Exception:
        raise _Stop("served_unavailable") from None
    finally:
        if connection is not None:
            connection.close()


def _served(key):
    first, last = _sample(), _sample()  # the second read is not made once the first failed
    if first[0] == last[0] and first[1] != last[1]:
        raise _Stop("served_deployment_changed")
    return {"attempt": key, "source": "public-version-json", "at": _utc_now(), "origin": ORIGIN,
            "heads": list(dict.fromkeys((first[0], last[0]))), "deployment": last[1], "build": last[1]}


def _ref(transport, key, name, ref):
    """The record of one ref as GitHub holds it now, stamped when the read completed; None for a ref not read validly."""
    if transport is None:
        return None
    try:
        head = transport.branch_head(name)
    except Exception:
        return None
    if not _is_sha(head):
        return None
    return {"attempt": key, "source": f"github-ref-{name}", "at": _utc_now(), "repository": REPOSITORY, "ref": ref, "head": head}


def _quality(transport, head):
    """{name, head, conclusion} of the one run chosen for the head, or None unless that run is complete and known."""
    try:
        answer = transport.request("GET", f"/repos/{REPOSITORY}/commits/{head}/check-runs", facts=True,
                                   query={"filter": "latest", "check_name": CHECK_NAME, "per_page": 100})
        data = answer["data"]
        if answer["status"] != 200 or answer["next_page"] is not False or not isinstance(data, dict):
            return None
        rows, count = data.get("check_runs"), data.get("total_count")
        if not (isinstance(rows, list) and _is_int(count) and 0 <= count <= 100 and count == len(rows)
                and all(isinstance(row, dict) and _is_int(row.get("id")) for row in rows)
                and len({row["id"] for row in rows}) == len(rows)):
            return None
        runs = [row for row in rows if row.get("name") == CHECK_NAME]
        if len(runs) > 1:
            suites = [(row.get("check_suite") or {}).get("id") for row in runs]
            if not all(_is_int(suite) and suite > 0 for suite in suites):
                return None
            runs = [row for row, suite in zip(runs, suites) if suite == max(suites)]
        if len(runs) != 1:
            return None
        run = runs[0]
        if run.get("head_sha") != head or run.get("status") != "completed" or run.get("conclusion") not in _CONCLUSIONS:
            return None
        return {"name": CHECK_NAME, "head": head, "conclusion": run["conclusion"]}
    except Exception:
        return None


def observe(attempt):
    """The main, live and served records of one attempt, each None under a fixed reason when its read fails. operation is
    always None: nothing here reads the hosting account."""
    reasons = {"operation": "hosting_read_disabled"}
    result = {"main": None, "live": None, "served": None, "operation": None, "reasons": reasons, "incomplete": True}
    parts = attempt.split("|") if isinstance(attempt, str) else []
    if not (len(parts) == 3 and parts[:2] == [REPOSITORY, ORIGIN] and _is_sha(parts[2])):
        reasons["attempt"] = "invalid_target_or_attempt"
        return result
    try:
        transport = GitHubTransport("read_checks", REPOSITORY)
    except Exception:
        transport = None
    result["main"], result["live"] = _ref(transport, attempt, "main", MAIN_REF), _ref(transport, attempt, "live", LIVE_REF)
    reasons.update({slot: f"{slot}_unavailable" for slot in ("main", "live") if result[slot] is None})
    if result["main"] is not None:
        result["main"]["quality"] = _quality(transport, result["main"]["head"])
        if result["main"]["quality"] is None:
            reasons["quality"] = "quality_unavailable"
    try:
        result["served"] = _served(attempt)
    except _Stop as stop:
        reasons["served"] = stop.args[0]
    return result
