"""The compressor's summary call must reach the provider with the real ``call_llm``.

The compressor passes ``latency_info`` (a dict for timings) to ``call_llm``.
Only the provider client is replaced here; ``call_llm`` itself is the real one.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.auxiliary_client import call_llm
from agent.context_compressor import ContextCompressor, SUMMARY_PREFIX

SUMMARY_TEXT = "STAND-IN SUMMARY: refactored parser é中"


def _provider_client(text=SUMMARY_TEXT):
    client = MagicMock()
    client.base_url = "https://provider.invalid/v1"
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=text, tool_calls=None),
            finish_reason="stop",
        )],
        usage=None,
        model="stand-in-model",
    )
    return client


def _patch_provider(client):
    return (
        patch(
            "agent.auxiliary_client._resolve_task_provider_model",
            return_value=("custom", "stand-in-model", None, None, None),
        ),
        patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(client, "stand-in-model"),
        ),
    )


def _compressor():
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        return ContextCompressor(
            model="test/model",
            quiet_mode=True,
            tail_mode="legacy",
            protect_first_n=1,
            protect_last_n=2,
            provider="test",
        )


def _conversation(exchanges=8):
    msgs = [{"role": "system", "content": "system prompt"}]
    for i in range(exchanges):
        msgs.append({"role": "user", "content": f"question {i}"})
        msgs.append({"role": "assistant", "content": f"answer {i} " + "z" * 200})
    return msgs


def test_compress_uses_real_call_llm_and_summary_reaches_conversation():
    client = _provider_client()
    p1, p2 = _patch_provider(client)
    with p1, p2:
        result = _compressor().compress(_conversation(), force=True)

    assert client.chat.completions.create.call_count == 1
    joined = "\n".join(str(m.get("content")) for m in result)
    assert SUMMARY_TEXT in joined
    assert SUMMARY_PREFIX in joined
    assert len(result) < len(_conversation())
    sent = client.chat.completions.create.call_args.kwargs
    assert "latency_info" not in sent
    assert sent["messages"][0]["role"] == "user"


def test_latency_info_is_optional_and_defaults_to_none():
    client = _provider_client()
    p1, p2 = _patch_provider(client)
    with p1, p2:
        omitted = call_llm(task="compression", messages=[{"role": "user", "content": "hi"}])
        explicit = call_llm(
            task="compression", messages=[{"role": "user", "content": "hi"}], latency_info=None,
        )
    assert omitted.choices[0].message.content == SUMMARY_TEXT
    assert explicit.choices[0].message.content == SUMMARY_TEXT


def test_call_llm_leaves_latency_info_unchanged():
    empty = {}
    filled = {"prompt_build_ms": 7}
    client = _provider_client()
    p1, p2 = _patch_provider(client)
    with p1, p2:
        call_llm(task="compression", messages=[{"role": "user", "content": "hi"}], latency_info=empty)
        call_llm(task="compression", messages=[{"role": "user", "content": "hi"}], latency_info=filled)
    assert empty == {}
    assert filled == {"prompt_build_ms": 7}


def test_provider_request_identical_with_and_without_latency_info():
    sent = []
    for extra in ({}, {"latency_info": {}}, {"latency_info": None}):
        client = _provider_client()
        p1, p2 = _patch_provider(client)
        with p1, p2:
            call_llm(
                task="compression",
                messages=[{"role": "user", "content": "hi é中"}],
                **extra,
            )
        assert client.chat.completions.create.call_count == 1
        sent.append(client.chat.completions.create.call_args.kwargs)
    assert sent[0] == sent[1] == sent[2]
    assert "latency_info" not in sent[0]
