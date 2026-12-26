"""Turn-end guard for kanban workers, which must end with ``kanban_complete`` or
``kanban_block``. Some models narrate the next step and stop with no tool calls;
Hermes treats that as a clean exit → ``rc=0`` → dispatcher ``protocol_violation``.
Policy-only: return a bounded synthetic nudge so the loop continues instead of exiting.
``kanban_work_ended`` also tells the dispatcher what an exited worker left behind.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Collection, Iterable, Iterator, Optional

from agent.delegation_context import is_dispatcher_owned_worker_context
from agent.message_sanitization import tool_call_id_variants, tool_result_id_variants
# The guard takes the two tags from tools/tool_result_storage.py, which names only those two,
# and holds its own copy of the texts of the forms.
from tools.tool_result_storage import PERSISTED_OUTPUT_CLOSING_TAG, PERSISTED_OUTPUT_TAG


_TERMINAL_KANBAN_TOOLS = frozenset({"kanban_complete", "kanban_block"})
# These hand the card over only when the board accepted the call.
_HANDOVER_KANBAN_TOOLS = frozenset({
    "kanban_review_findings", "kanban_request_changes", "kanban_request_review",
    "kanban_offer_design_options", "kanban_ask_owner",
})
# What the executor writes in the place of a result when a call failed or never ran.
_EXECUTOR_TEXTS = (
    "Error executing tool", "Error: Invalid JSON arguments",
    "[Tool execution cancelled", "[Tool execution skipped", "Skipped: ",
)
# What the platform writes in the place of an old result (agent/context_compressor.py), one line for
# each form: the marker of a duplicate; the marker of a cleared result; a summary, which starts with
# the name of a tool, and that can be another tool than the one that was called; the stub that a full
# compaction leaves of a long result. The guard may open no file, and a first import of the writers
# opens files, so this is its own copy of their texts, as is the next one.
_REWRITTEN_RESULT = re.compile(
    r"\[Duplicate tool output — same content as a more recent call\]"
    r"|\[Old tool output cleared to save context space\]"
    r"|\[[\w.:-]+\] "
    r"|\[[\w.:-]+ output demoted at compaction "
)
# The line that the repair of broken JSON arguments puts in front of a result (run_agent.py). For a
# call without a result it stands alone, without the line break.
_CORRUPTION_MARKER_LINE = (
    "[hermes-agent: tool call arguments were corrupted in this session and "
    "have been dropped to keep the conversation alive. See issue #15236.]\n"
)

_DEFAULT_MAX_ATTEMPTS = 2

_SUCCESS_START = '{"ok": true'
# Accepted limit a: a saved result whose saved path holds a line like the preview line (a line of
# the form 'Preview (first N chars):') still gets the reminder. The owner accepted this limit on
# 2026-11-26. It ends when the publisher (tools/tool_result_storage.py) gives its format under names.
# Accepted limit b: an empty saved path can suppress the reminder, because the path part of the
# pattern (non-greedy, DOTALL) then spans the following header text. The owner accepted this limit
# on 2026-11-26. It ends when the
# publisher (tools/tool_result_storage.py) gives its format under names.
_FORM_ONE_HEAD = re.compile(
    re.escape(PERSISTED_OUTPUT_TAG) + r"\n"
    r"(?:(?!Full output saved to: )[^\n]+\n)*"
    r"Full output saved to: .+?"
    r"\n\nPreview \(first (?P<count>[0-9]+) chars\):\n",
    re.DOTALL,
)
_FORM_ONE_END = "\n" + PERSISTED_OUTPUT_CLOSING_TAG
_FORM_ONE_ELLIPSIS = "\n..."
_FORM_TWO_NOTICE = re.compile(
    r"\n\n\[Truncated: tool response was (?P<count>[1-9][0-9]{0,2}(?:,[0-9]{3})*) chars\. "
    r"Full output could not be saved to sandbox\.\]\Z"
)


def kanban_stop_nudge_enabled() -> bool:
    """On when ``HERMES_KANBAN_TASK`` is set, unless ``HERMES_KANBAN_STOP_NUDGE`` disables it."""
    if (os.environ.get("HERMES_KANBAN_STOP_NUDGE") or "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    return bool((os.environ.get("HERMES_KANBAN_TASK") or "").strip())


def _tool_call_name(tc: Any) -> str:
    """Tool name from a dict or object tool call (``function.name`` first, then ``name``)."""
    if isinstance(tc, dict):
        fn = tc.get("function")
        return str((fn.get("name") if isinstance(fn, dict) else tc.get("name")) or "")
    fn = getattr(tc, "function", None)
    return str((getattr(fn, "name", "") if fn is not None else getattr(tc, "name", "")) or "")


def _replaced_result_starts_with_success(content: str) -> bool:
    """True when ``content`` is a result the tool publisher replaced with a preview and the
    result's first characters are a success. Form one: tagged block with a saved-output line
    (the path is opaque and may hold newlines), then ``Preview (first N chars):`` after a blank
    line, the N-char preview, an optional ``...`` line and the closing tag. Form two: result
    start, then the publisher's truncation notice as the very end of the text, with an original
    count that is at least the preview length."""
    head = _FORM_ONE_HEAD.match(content)
    if head is not None:
        tail = content[head.end():]
        if not tail.endswith(_FORM_ONE_END):
            return False
        body = tail[: -len(_FORM_ONE_END)]
        if head["count"] == str(len(body)):
            preview = body
        elif body.endswith(_FORM_ONE_ELLIPSIS) and head["count"] == str(len(body) - len(_FORM_ONE_ELLIPSIS)):
            preview = body[: -len(_FORM_ONE_ELLIPSIS)]
        else:
            return False
        return preview.startswith(_SUCCESS_START)
    notice = _FORM_TWO_NOTICE.search(content)
    if notice is None:
        return False
    preview = content[: notice.start()]
    # Accepted limit c: an impossible inline character count in a malformed result can suppress
    # the reminder. The owner accepted this limit on 2026-11-26. It ends when the publisher
    # (tools/tool_result_storage.py) gives its format under names.
    return int(notice["count"].replace(",", "")) >= len(preview) and preview.startswith(_SUCCESS_START)


def _leading_object(content: Any) -> dict:
    """The JSON object at the start of a result, else ``{}``. The executor can add a notice behind
    the tool's own JSON (a repeated refusal gets one), so the whole text need not be JSON."""
    try:
        data = json.JSONDecoder().raw_decode(content.lstrip())[0] if isinstance(content, str) else None
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _accepted(content: Any) -> bool:
    """True for the board tools' success form (``{"ok": true, ...}``), not their error form.
    A result over 100,000 chars is replaced by the tool publisher with a preview, which is not
    complete JSON; it counts as a success when the replaced form starts with the success form."""
    data = _leading_object(content)
    if data:
        return data.get("ok") is True and "error" not in data
    return isinstance(content, str) and _replaced_result_starts_with_success(content)


def _calls_with_results(messages: Iterable[dict] | None) -> Iterator[tuple[str, Any]]:
    """Each tool call as ``(name, result)``, with ``None`` for a call that has no result.
    Ids repeat, so a result is matched only with the calls of the assistant row before it. A live
    row holds the tool in ``name``, a stored one in ``tool_name``; a row can lack that or its id."""
    waiting: list[tuple[str, frozenset[str]]] = []
    for msg in filter(lambda m: isinstance(m, dict), messages or ()):
        if msg.get("role") == "assistant":
            yield from ((name, None) for name, _ids in waiting)
            waiting = [(_tool_call_name(tc), tool_call_id_variants(tc)) for tc in msg.get("tool_calls") or []]
        elif msg.get("role") == "tool":
            name = str(msg.get("name") or msg.get("tool_name") or "")
            ids = tool_result_id_variants(msg.get("tool_call_id"))
            call = max(waiting, key=lambda c: (bool(c[1] & ids), c[0] == name), default=None)
            if call is not None and (call[1] & ids or call[0] == name or not name):
                waiting.remove(call)
                name = name or call[0]
            yield name, msg.get("content")
    yield from ((name, None) for name, _ids in waiting)


def kanban_work_ended(
    messages: Iterable[dict] | None,
    unless_refused: Collection[str],
    if_accepted: Collection[str],
    executor_texts: tuple[str, ...] = (),
) -> bool:
    """The one rule by which the reminder and the dispatcher's exit evidence read a worker's calls.
    A call of ``unless_refused`` ends the work also with an unclear result or none, but not with the
    tools' error form or a text that starts like one of ``executor_texts``. The dispatcher gives no
    such texts, because a timeout does not say whether the board was written. A call of
    ``if_accepted`` ends the work only with a success.

    A result that the platform has rewritten counts as refused, although its text is gone: only a
    result of at least 200 characters is rewritten, and an accepted answer of these tools is shorter.
    Known limit: it can reach that length when the platform has put a budget notice behind it."""
    for name, result in _calls_with_results(messages):
        if isinstance(result, str):
            result = result.removeprefix(_CORRUPTION_MARKER_LINE)
        if name in if_accepted and _accepted(result):
            return True
        if name in unless_refused and "error" not in _leading_object(result):
            if not (isinstance(result, str) and (result.startswith(executor_texts) or _REWRITTEN_RESULT.match(result))):
                return True
    return False


def session_called_kanban_terminal(messages: Iterable[dict] | None) -> bool:
    """True if a call in this conversation ended the work: a terminal kanban tool that was not
    refused, or a tool that hands the card over and whose result is a success."""
    return kanban_work_ended(messages, _TERMINAL_KANBAN_TOOLS, _HANDOVER_KANBAN_TOOLS, _EXECUTOR_TEXTS)


def build_kanban_stop_nudge(
    *,
    messages: Iterable[dict] | None = None,
    attempts: int = 0,
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    task_id: Optional[str] = None,
) -> Optional[str]:
    """Synthetic follow-up when a kanban worker exits without a terminal tool; ``None`` when
    the guard should not fire (not a kanban worker, already completed/blocked, budget exhausted)."""
    if (
        not kanban_stop_nudge_enabled()
        or attempts >= max_attempts
        or session_called_kanban_terminal(messages)
    ):
        return None

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip() or "this task"
    stop = "OR `kanban_block(reason=...)` if you are blocked."
    # A model calls each tool it reads about, so only a caller that has the question tool reads its name.
    # This is the rule of the tool's own check, whose module opens files when it is imported.
    # A conversation with no rows is no real turn and keeps the text that every caller gets.
    if messages and is_dispatcher_owned_worker_context():
        stop = (
            "OR `kanban_ask_owner(question=..., choices=[...], words=...)` if you need an answer "
            "from the owner, OR `kanban_block(reason=...)` if anything else blocks you."
        )
    return (
        "[System: You are a Hermes kanban worker. A plain-text reply is NOT a "
        "terminal state for the board.\n\n"
        f"Task `{tid}` is still `running`. Ending now without a board tool "
        "causes a protocol violation (clean exit with no "
        "`kanban_complete` / `kanban_block`).\n\n"
        "Do this immediately in your next response — do not narrate intent:\n"
        "1. Finish any remaining deliverable (write the required file(s) now).\n"
        "2. Call `kanban_complete(summary=..., artifacts=[...])` if the work "
        f"is done, {stop}\n\n"
        "Never end a turn with only a promise of future action. Repeated "
        "protocol violations will block this task and require manual intervention.]"
    )


__all__ = [
    "build_kanban_stop_nudge", "kanban_stop_nudge_enabled", "kanban_work_ended", "session_called_kanban_terminal",
]
