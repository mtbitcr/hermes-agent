"""A non-retryable 4xx (rejected OAuth token, bad key) must reach UI clients with the
classifier's verdict: without ``failure_reason`` the desktop error card read a 401 as a
retryable "Provider error" and offered Retry instead of a re-login."""
from __future__ import annotations

import pytest

from agent.error_classifier import classify_api_error
from agent.error_surface import LAYER_AUTH, build_error_surface_from_result
from agent.turn_recovery import nonretryable_client_error_result


class _Rejected(Exception):
    status_code = 401

    def __init__(self) -> None:
        super().__init__("HTTP 401: User not found.")


class _Agent:
    log_prefix = ""
    verbose = False

    def _summarize_api_error(self, error):
        return str(error)

    def __getattr__(self, name):  # status/persist/print helpers the terminal path calls
        return lambda *args, **kwargs: None


def test_nonretryable_401_result_classifies_as_auth_for_the_ui():
    error = _Rejected()
    classified = classify_api_error(error, provider="nous", model="m")
    result = nonretryable_client_error_result(
        _Agent(), error, classified, status_code=401, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=1, approx_tokens=10, provider="nous",
        base_url="https://inference-api.nousresearch.com/v1", model="m",
    )
    assert result["failure_reason"] == classified.reason.value
    assert result["failure_retryable"] is classified.retryable is False

    surface = build_error_surface_from_result(result, provider="nous", model="m")
    assert surface["layer"] == LAYER_AUTH
    assert surface["retryable"] is False
    assert surface["auth_kind"] == "oauth"


# --- Provider organization-access refusal: the terminal result tells a Kanban worker to wait ---

CODE = "oauth_not_allowed_for_organization"
MESSAGE = "OAuth authentication is currently not allowed for this organization."


def _body(*, error_type="permission_error", code=CODE, message=MESSAGE):
    return {
        "type": "error",
        "error": {"type": error_type, "message": message, "details": {"error_code": code}},
        "request_id": "req_1",
    }


class _Refused(Exception):
    def __init__(self, status_code=403, body=None, message=MESSAGE, response=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.response = response


class _Response:
    def __init__(self, payload=None, raises=None):
        self._payload, self._raises = payload, raises

    def json(self):
        if self._raises:
            raise self._raises
        return self._payload


def _terminal(error, *, provider="anthropic", status_code=None, model="claude-sonnet-5"):
    classified = classify_api_error(error, provider=provider, model=model)
    status = getattr(error, "status_code", None) if status_code is None else status_code
    result = nonretryable_client_error_result(
        _Agent(), error, classified, status_code=status, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=1, approx_tokens=10, provider=provider,
        base_url="https://api.anthropic.com", model=model,
    )
    return classified, result


def test_matched_refusal_result_carries_the_wait_signal_and_keeps_the_verdict():
    error = _Refused(body=_body())
    classified, result = _terminal(error)

    assert result["kanban_provider_wait"] is True
    assert result["failed"] is True
    assert result["failure_reason"] == classified.reason.value == "auth"
    assert result["failure_retryable"] is classified.retryable is False
    assert result["error"] == result["final_response"] == str(error)

    # The verdict and the UI surface stay those of a plain 403 without the signal.
    plain_classified, plain = _terminal(_Refused(body=_body(code="other_code")))
    assert plain_classified.reason == classified.reason
    assert {k: v for k, v in result.items() if k != "kanban_provider_wait"} == {
        k: v for k, v in plain.items() if k != "kanban_provider_wait"
    }
    assert build_error_surface_from_result(result, provider="anthropic", model="m")["retryable"] is False


@pytest.mark.parametrize(
    "message",
    ["Something else entirely", "", "key limit exceeded: spending limit reached", "组织不允许 ☃"],
    ids=["other-text", "empty-text", "billing-looking-text", "multibyte-text"],
)
def test_message_text_does_not_decide_the_match(message):
    _, result = _terminal(_Refused(body=_body(message=message), message=message))
    assert result["kanban_provider_wait"] is True


def test_the_same_message_without_the_code_gives_no_signal():
    body = {"type": "error", "error": {"type": "permission_error", "message": MESSAGE}}
    _, result = _terminal(_Refused(body=body))
    assert result["kanban_provider_wait"] is False
    assert result["failure_reason"] == "auth"


def test_the_code_in_the_message_alone_gives_no_signal():
    body = {"type": "error", "error": {"type": "permission_error", "message": CODE}}
    _, result = _terminal(_Refused(body=body, message=CODE))
    assert result["kanban_provider_wait"] is False


def test_response_json_is_read_when_the_exception_carries_no_body():
    _, result = _terminal(_Refused(body=None, response=_Response(_body())))
    assert result["kanban_provider_wait"] is True


def test_body_found_on_the_cause_chain_matches():
    inner = _Refused(body=_body())
    outer = _Refused(body=None)
    outer.__cause__ = inner
    _, result = _terminal(outer)
    assert result["kanban_provider_wait"] is True


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(_Refused(body=None), id="no-body"),
        pytest.param(_Refused(body={}), id="empty-body"),
        pytest.param(_Refused(body="not a dict"), id="string-body"),
        pytest.param(_Refused(body=[_body()]), id="list-body"),
        pytest.param(_Refused(body=None, response=_Response(raises=ValueError("bad json"))), id="json-read-raises"),
        pytest.param(_Refused(body=None, response=_Response(["x"])), id="json-not-a-dict"),
        pytest.param(_Refused(body=None, response=_Response(None)), id="json-null"),
        pytest.param(_Refused(body={"error": None}), id="error-null"),
        pytest.param(_Refused(body={"error": "permission_error"}), id="error-string"),
        pytest.param(_Refused(body={"error": [_body()["error"]]}), id="error-list"),
        pytest.param(_Refused(body={"type": "permission_error"}), id="error-missing"),
        pytest.param(
            _Refused(body={"error": {"type": "permission_error", "details": None}}), id="details-null"
        ),
        pytest.param(
            _Refused(body={"error": {"type": "permission_error", "details": CODE}}), id="details-string"
        ),
        pytest.param(
            _Refused(body={"error": {"type": "permission_error", "details": [{"error_code": CODE}]}}),
            id="details-list",
        ),
        pytest.param(_Refused(body={"error": {"type": "permission_error"}}), id="details-missing"),
        pytest.param(_Refused(body=_body(code="oauth_not_allowed")), id="code-prefix-only"),
        pytest.param(_Refused(body=_body(code=CODE.upper())), id="code-uppercase"),
        pytest.param(_Refused(body=_body(code=f" {CODE} ")), id="code-padded"),
        pytest.param(_Refused(body=_body(code=CODE + "\x00")), id="code-nul-suffix"),
        pytest.param(_Refused(body=_body(code="oauth_not_allowed_for_organizatión")), id="code-multibyte"),
        pytest.param(_Refused(body=_body(code="")), id="code-empty"),
        pytest.param(_Refused(body=_body(code=None)), id="code-null"),
        pytest.param(_Refused(body=_body(code=403)), id="code-int"),
        pytest.param(_Refused(body=_body(code=[CODE])), id="code-list"),
        pytest.param(_Refused(body=_body(code="rate_limit_exceeded")), id="code-unknown"),
        pytest.param(_Refused(body=_body(error_type="invalid_request_error")), id="type-other"),
        pytest.param(_Refused(body=_body(error_type="Permission_Error")), id="type-case"),
        pytest.param(_Refused(body=_body(error_type=" permission_error")), id="type-padded"),
        pytest.param(_Refused(body=_body(error_type="permission_error\x00")), id="type-nul-suffix"),
        pytest.param(_Refused(body=_body(error_type=None)), id="type-null"),
        pytest.param(_Refused(body=_body(error_type="")), id="type-empty"),
        pytest.param(
            _Refused(body={"error_code": CODE, "error": {"type": "permission_error"}}), id="code-top-level"
        ),
        pytest.param(
            _Refused(body={"error": {"type": "permission_error", "error_code": CODE}}), id="code-in-error"
        ),
        pytest.param(
            _Refused(body={"error": {"type": "permission_error", "code": CODE}}), id="code-as-error-code"
        ),
        pytest.param(
            _Refused(body={"error": {"type": "permission_error", "details": {"code": CODE}}}),
            id="code-under-the-wrong-details-key",
        ),
        pytest.param(
            _Refused(body={"type": "permission_error", "details": {"error_code": CODE}}),
            id="type-and-details-at-top-level",
        ),
        pytest.param(
            _Refused(body={"error": {"details": {"error_code": CODE}}, "type": "permission_error"}),
            id="type-outside-error",
        ),
    ],
)
def test_malformed_or_partial_bodies_keep_the_current_path(error):
    classified, result = _terminal(error)
    assert result["kanban_provider_wait"] is False
    assert result["failure_reason"] == classified.reason.value
    assert result["failure_retryable"] is False


@pytest.mark.parametrize("provider", ["openrouter", "Anthropic", " anthropic", "anthropic-oauth", "", None])
def test_another_provider_with_the_same_response_gives_no_signal(provider):
    _, result = _terminal(_Refused(body=_body()), provider=provider)
    assert result.get("kanban_provider_wait") is not True


@pytest.mark.parametrize("status", [400, 401, 402, 404, 429, 500, 503, 529])
def test_another_status_with_the_same_response_gives_no_signal(status):
    error = _Refused(status_code=status, body=_body())
    classified = classify_api_error(error, provider="anthropic", model="m")
    result = nonretryable_client_error_result(
        _Agent(), error, classified, status_code=status, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=1, approx_tokens=10, provider="anthropic",
        base_url="https://api.anthropic.com", model="m",
    )
    assert result.get("kanban_provider_wait") is not True


@pytest.mark.parametrize(
    "status, body, message",
    [
        pytest.param(
            401,
            {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}},
            "invalid x-api-key",
            id="wrong-key-401",
        ),
        pytest.param(
            401,
            {"type": "error", "error": {"type": "authentication_error", "message": "OAuth token has been revoked."}},
            "OAuth token has been revoked.",
            id="revoked-oauth-401",
        ),
        pytest.param(
            403,
            {"type": "error", "error": {"type": "permission_error", "message": "OAuth token has been revoked."}},
            "OAuth token has been revoked.",
            id="revoked-oauth-403",
        ),
        pytest.param(
            403,
            {"type": "error", "error": {"type": "permission_error", "message": "Permission denied."}},
            "Permission denied.",
            id="generic-403",
        ),
        pytest.param(
            400,
            {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "Your organization is on hold."},
            },
            "Your organization is on hold.",
            id="organization-on-hold-400",
        ),
        pytest.param(
            400,
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error", "message": "Your organization is on hold.",
                    "details": {"error_code": "organization_on_hold"},
                },
            },
            "Your organization is on hold.",
            id="organization-on-hold-400-with-details",
        ),
    ],
)
def test_credential_and_hold_errors_keep_their_current_result(status, body, message):
    error = _Refused(status_code=status, body=body, message=message)
    classified = classify_api_error(error, provider="anthropic", model="m")
    result = nonretryable_client_error_result(
        _Agent(), error, classified, status_code=status, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=1, approx_tokens=10, provider="anthropic",
        base_url="https://api.anthropic.com", model="m",
    )
    assert result.get("kanban_provider_wait") is not True
    assert result["failure_reason"] == classified.reason.value
    assert result["failure_retryable"] is bool(classified.retryable)
    assert result["failed"] is True


def test_signal_rides_the_billing_and_content_policy_results_only_when_matched():
    from agent.error_classifier import ClassifiedError, FailoverReason

    for reason in (FailoverReason.billing, FailoverReason.content_policy_blocked):
        for body, expected in ((_body(), True), (_body(code="other_code"), False)):
            error = _Refused(body=body)
            classified = ClassifiedError(reason=reason, status_code=403, provider="anthropic", message="m", retryable=False)
            result = nonretryable_client_error_result(
                _Agent(), error, classified, status_code=403, api_kwargs=None, api_messages=[], messages=[],
                conversation_history=None, api_call_count=1, approx_tokens=10, provider="anthropic",
                base_url="https://api.anthropic.com", model="m",
            )
            assert result.get("kanban_provider_wait", False) is expected, (reason, expected)
