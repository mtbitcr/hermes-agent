"""'Thinking off' on the native Anthropic Messages wire.

Adaptive Claude models (4.6+) think by DEFAULT.  Omitting the ``thinking``
parameter is therefore NOT a disable — it leaves the upstream default in
place and the model keeps thinking, which is exactly what a user who turned
thinking off is trying to stop paying for.  The disable has to be sent:

    thinking: {"type": "disabled"}

Reasoning-mandatory families (claude-fable) reject that with an HTTP 400
("Thinking is mandatory for this model"), so they keep the omission — a
silently-ignored disable is a much better failure than a dead turn.

Legacy manual-thinking Claude (<= 4.5) needs no disable at all: thinking is
opt-in there via ``budget_tokens``, so sending nothing already means off.

Sibling contract on the chat_completions wire: hermes-agent#90412.
"""

from __future__ import annotations

import pytest

from agent.anthropic_adapter import build_anthropic_kwargs

MESSAGES = [{"role": "user", "content": "hello"}]

# Portal ids and their bare Anthropic equivalents: the disable verdict is a
# property of the model family, not of which route serves it.
ADAPTIVE_DISABLEABLE = [
    "anthropic/claude-opus-5",
    "anthropic/claude-sonnet-5",
    "anthropic/claude-opus-4.8",
    "anthropic/claude-opus-4.7",
    "anthropic/claude-opus-4.6",
    "anthropic/claude-sonnet-4.6",
    "claude-opus-4-6",
]

# Opus 5.5 is reasoning-mandatory. Its id reaches the adapter with a hyphen or
# a dot, with or without the Portal prefix.
OPUS_55_SPELLINGS = [
    "claude-opus-5-5",
    "claude-opus-5.5",
    "anthropic/claude-opus-5-5",
    "anthropic/claude-opus-5.5",
]

# Sonnet 5.5 is reasoning-mandatory too, in both spellings. Plain Sonnet 5 is
# not, so it keeps receiving the disable.
SONNET_55_SPELLINGS = [
    "claude-sonnet-5-5",
    "claude-sonnet-5.5",
]


def _kwargs(model: str, reasoning_config: dict | None, **extra):
    return build_anthropic_kwargs(
        model=model,
        messages=MESSAGES,
        tools=None,
        max_tokens=4096,
        reasoning_config=reasoning_config,
        **extra,
    )


class TestThinkingOffIsSentExplicitly:
    @pytest.mark.parametrize("model", ADAPTIVE_DISABLEABLE)
    def test_adaptive_models_receive_an_explicit_disable(self, model: str) -> None:
        """The whole point: omission would leave thinking ON for these."""
        kwargs = _kwargs(model, {"enabled": False})
        assert kwargs["thinking"] == {"type": "disabled"}

    @pytest.mark.parametrize("model", ADAPTIVE_DISABLEABLE)
    def test_disable_carries_no_effort_dial(self, model: str) -> None:
        """``output_config.effort`` describes how hard to think — meaningless
        alongside a disable, and it is what the enable path sets."""
        kwargs = _kwargs(model, {"enabled": False, "effort": "high"})
        assert kwargs["thinking"] == {"type": "disabled"}
        assert "output_config" not in kwargs

    def test_mandatory_thinking_models_keep_the_omission(self) -> None:
        """claude-fable answers a disable with HTTP 400, so don't send one."""
        kwargs = _kwargs("anthropic/claude-fable-5", {"enabled": False})
        assert "thinking" not in kwargs

    @pytest.mark.parametrize("model", OPUS_55_SPELLINGS)
    def test_opus_5_5_is_mandatory_thinking_in_every_spelling(self, model: str) -> None:
        """Opus 5.5 400s on the disable too; dot and hyphen ids are one family."""
        kwargs = _kwargs(model, {"enabled": False})
        assert "thinking" not in kwargs
        assert "output_config" not in kwargs

    @pytest.mark.parametrize("model", OPUS_55_SPELLINGS)
    def test_opus_5_5_omits_the_disable_with_dots_preserved(self, model: str) -> None:
        """``preserve_dots`` keeps ``claude-opus-5.5`` on the wire; the verdict
        must not depend on the hyphen normalization having happened."""
        kwargs = _kwargs(model, {"enabled": False}, preserve_dots=True)
        assert "thinking" not in kwargs

    def test_opus_5_5_omits_the_disable_on_the_portal_route(self) -> None:
        """Nous Portal keeps the ``anthropic/`` prefix and the dot verbatim."""
        kwargs = _kwargs(
            "anthropic/claude-opus-5.5",
            {"enabled": False},
            base_url="https://inference-api.nousresearch.com/v1",
        )
        assert kwargs["model"] == "anthropic/claude-opus-5.5"
        assert "thinking" not in kwargs

    @pytest.mark.parametrize("preserve_dots", [False, True])
    def test_opus_5_0_still_receives_the_disable(self, preserve_dots: bool) -> None:
        """The 5.0 / 5.5 boundary: plain Opus 5 is NOT mandatory-thinking."""
        for model in ("claude-opus-5", "anthropic/claude-opus-5"):
            kwargs = _kwargs(model, {"enabled": False}, preserve_dots=preserve_dots)
            assert kwargs["thinking"] == {"type": "disabled"}, model

    @pytest.mark.parametrize("preserve_dots", [False, True])
    @pytest.mark.parametrize("model", SONNET_55_SPELLINGS)
    def test_sonnet_5_5_omits_the_disable_while_sonnet_5_0_keeps_it(
        self, model: str, preserve_dots: bool
    ) -> None:
        """Sonnet 5.5 400s on the disable, so a thinking-off request on it
        carries no ``thinking`` field at all; the same request on plain
        Sonnet 5 still sends the disable."""
        kwargs = _kwargs(model, {"enabled": False}, preserve_dots=preserve_dots)
        assert "thinking" not in kwargs
        older = _kwargs(
            "claude-sonnet-5", {"enabled": False}, preserve_dots=preserve_dots
        )
        assert older["thinking"] == {"type": "disabled"}

    def test_legacy_manual_thinking_models_keep_the_omission(self) -> None:
        """Pre-4.6 thinking is opt-in via budget_tokens: absence IS off."""
        kwargs = _kwargs("claude-sonnet-4-5", {"enabled": False})
        assert "thinking" not in kwargs

    def test_haiku_keeps_the_omission(self) -> None:
        """Haiku is legacy-manual, so absence already means off."""
        kwargs = _kwargs("anthropic/claude-haiku-4.5", {"enabled": False})
        assert "thinking" not in kwargs

    def test_kimi_keeps_its_documented_omission(self) -> None:
        """Kimi speaks the adaptive contract but is out of scope here (#13848)."""
        kwargs = _kwargs(
            "kimi-k2.5", {"enabled": False}, base_url="https://api.kimi.com/coding"
        )
        assert "thinking" not in kwargs


class TestEnablePathIsUnchanged:
    """The disable branch must not disturb the thinking-ON contract."""

    def test_adaptive_enable_still_sends_adaptive_plus_effort(self) -> None:
        kwargs = _kwargs("anthropic/claude-opus-5", {"enabled": True, "effort": "high"})
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "high"}

    def test_mandatory_model_still_thinks_when_asked_to(self) -> None:
        kwargs = _kwargs("anthropic/claude-fable-5", {"enabled": True, "effort": "max"})
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "max"}

    @pytest.mark.parametrize("model", OPUS_55_SPELLINGS)
    def test_opus_5_5_enable_path_is_the_adaptive_contract(self, model: str) -> None:
        """Only the disable branch changed: max and xhigh still map verbatim
        and the caller's max_tokens is untouched."""
        kwargs = _kwargs(model, {"enabled": True, "effort": "max"})
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "max"}
        kwargs = _kwargs(model, {"enabled": True, "effort": "xhigh"})
        assert kwargs["output_config"] == {"effort": "xhigh"}
        assert kwargs["max_tokens"] == 4096

    def test_legacy_enable_still_sends_budget_tokens(self) -> None:
        kwargs = _kwargs("claude-sonnet-4-5", {"enabled": True, "effort": "high"})
        assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 16000}

    def test_haiku_still_never_gets_thinking_on_the_enable_path(self) -> None:
        kwargs = _kwargs("anthropic/claude-haiku-4.5", {"enabled": True, "effort": "high"})
        assert "thinking" not in kwargs

    def test_no_reasoning_config_sends_no_thinking_field(self) -> None:
        assert "thinking" not in _kwargs("anthropic/claude-opus-5", None)


class TestDisableVerdictHelper:
    """``_accepts_thinking_disable`` is the single source of the verdict."""

    def test_verdict_matches_the_mandatory_flag_the_catalog_publishes(self) -> None:
        from agent.anthropic_adapter import _accepts_thinking_disable

        # Portal catalog: reasoning.mandatory is true for fable, false for these.
        assert _accepts_thinking_disable("anthropic/claude-opus-5") is True
        assert _accepts_thinking_disable("anthropic/claude-sonnet-5") is True
        assert _accepts_thinking_disable("anthropic/claude-fable-5") is False
        for model in OPUS_55_SPELLINGS:
            assert _accepts_thinking_disable(model) is False, model

    def test_non_claude_models_are_left_alone(self) -> None:
        from agent.anthropic_adapter import _accepts_thinking_disable

        for model in ("minimax-m2.7", "qwen3-max", "kimi-k2.5"):
            assert _accepts_thinking_disable(model) is False, model

    def test_unknown_claude_releases_default_to_disableable(self) -> None:
        """Mirrors _supports_adaptive_thinking: new Claude gets the modern
        contract without a code change."""
        from agent.anthropic_adapter import _accepts_thinking_disable

        assert _accepts_thinking_disable("anthropic/claude-opus-6") is True


# Opus 5.6 and Sonnet 5.6 answer ``thinking: {"type": "disabled"}`` (and
# ``between_tools``) with HTTP 400, so a thinking-off request carries no field.
MODELS_56 = [
    f"{prefix}claude-{family}-5{sep}6"
    for family in ("opus", "sonnet")
    for sep in ("-", ".")
    for prefix in ("", "anthropic/")
]
# The older 5.0 models still accept the disable.
OLDER_MODELS = ["claude-opus-5", "claude-sonnet-5"]


class _AgentStandIn:
    """Minimal agent surface _reasoning_config_for_wire needs."""

    def __init__(self, reasoning_config, ephemeral_off=False):
        self.reasoning_config = reasoning_config
        self._ephemeral_reasoning_off = ephemeral_off


class TestFiveSixModelsNeverGetTheDisable:
    @pytest.mark.parametrize("preserve_dots", [False, True])
    @pytest.mark.parametrize("model", MODELS_56)
    def test_thinking_off_sends_no_thinking_and_no_output_config(
        self, model: str, preserve_dots: bool
    ) -> None:
        for cfg in (
            {"enabled": False},
            {"enabled": False, "effort": "high"},
            {"enabled": False, "effort": "none"},
        ):
            kwargs = _kwargs(model, cfg, preserve_dots=preserve_dots)
            assert "thinking" not in kwargs, (model, cfg)
            assert "output_config" not in kwargs, (model, cfg)

    def test_mixed_case_id_is_the_same_family(self) -> None:
        kwargs = _kwargs("Claude-Opus-5-6", {"enabled": False})
        assert "thinking" not in kwargs

    @pytest.mark.parametrize("model", MODELS_56)
    def test_thinking_off_on_the_portal_route_keeps_the_id_and_omits_the_field(
        self, model: str
    ) -> None:
        kwargs = _kwargs(
            model,
            {"enabled": False},
            base_url="https://inference-api.nousresearch.com/v1",
        )
        assert "thinking" not in kwargs

    @pytest.mark.parametrize("preserve_dots", [False, True])
    @pytest.mark.parametrize("model", MODELS_56)
    def test_thinking_on_is_still_adaptive_with_the_requested_effort(
        self, model: str, preserve_dots: bool
    ) -> None:
        for effort in ("low", "high", "xhigh", "max"):
            kwargs = _kwargs(
                model, {"enabled": True, "effort": effort}, preserve_dots=preserve_dots
            )
            assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
            assert kwargs["output_config"] == {"effort": effort}

    @pytest.mark.parametrize("model", MODELS_56)
    def test_no_reasoning_config_sends_no_thinking_field(self, model: str) -> None:
        assert "thinking" not in _kwargs(model, None)

    @pytest.mark.parametrize("model", MODELS_56)
    def test_verdict_helper_refuses_the_disable(self, model: str) -> None:
        from agent.anthropic_adapter import _accepts_thinking_disable

        assert _accepts_thinking_disable(model) is False

    @pytest.mark.parametrize("model", MODELS_56)
    def test_later_try_after_a_cut_off_answer_sends_no_thinking(self, model: str) -> None:
        """The one-shot thinking-off flag turns a thinking-ON config into a
        disable; for the 5.6 models that must still leave the field out."""
        from agent.chat_completion_helpers import _reasoning_config_for_wire

        agent = _AgentStandIn({"enabled": True, "effort": "high"}, ephemeral_off=True)
        cfg = _reasoning_config_for_wire(agent)
        assert cfg["enabled"] is False
        kwargs = _kwargs(model, cfg)
        assert "thinking" not in kwargs
        assert "output_config" not in kwargs

    @pytest.mark.parametrize("model", MODELS_56)
    def test_after_the_one_shot_flag_is_spent_thinking_is_adaptive_again(
        self, model: str
    ) -> None:
        from agent.chat_completion_helpers import _reasoning_config_for_wire

        agent = _AgentStandIn({"enabled": True, "effort": "high"}, ephemeral_off=True)
        _reasoning_config_for_wire(agent)
        kwargs = _kwargs(model, _reasoning_config_for_wire(agent))
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "high"}


class TestOlderModelsKeepTheDisable:
    @pytest.mark.parametrize("preserve_dots", [False, True])
    @pytest.mark.parametrize("model", OLDER_MODELS)
    def test_first_try_still_sends_the_disable(
        self, model: str, preserve_dots: bool
    ) -> None:
        kwargs = _kwargs(model, {"enabled": False}, preserve_dots=preserve_dots)
        assert kwargs["thinking"] == {"type": "disabled"}
        assert "output_config" not in kwargs

    @pytest.mark.parametrize("model", OLDER_MODELS)
    def test_later_try_still_sends_the_disable(self, model: str) -> None:
        from agent.chat_completion_helpers import _reasoning_config_for_wire

        agent = _AgentStandIn({"enabled": True, "effort": "high"}, ephemeral_off=True)
        kwargs = _kwargs(model, _reasoning_config_for_wire(agent))
        assert kwargs["thinking"] == {"type": "disabled"}

    @pytest.mark.parametrize("model", OLDER_MODELS)
    def test_thinking_on_is_unchanged(self, model: str) -> None:
        kwargs = _kwargs(model, {"enabled": True, "effort": "high"})
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "high"}
