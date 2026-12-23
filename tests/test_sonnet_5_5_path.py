"""Claude Sonnet 5.5 goes through adaptive thinking only.

The API rejects budget_tokens and thinking={"type": "disabled"} on this model with a 400,
so the agent must never build the fixed-budget request for it. These tests build the agent
options offline; no API call is made.
"""

import pytest

from sequora.agent import SequenceAnalysisAgent
from sequora.presets import ALL_PRESETS, get_preset

SONNET_5_5 = "claude-sonnet-5-5"


def _options(**kwargs):
    return SequenceAnalysisAgent(**kwargs)._build_options()


def test_defaults_to_adaptive_thinking_at_high_effort():
    opts = _options(model=SONNET_5_5)
    assert opts.thinking == {"type": "adaptive"}
    assert opts.max_thinking_tokens is None
    assert opts.effort == "high"
    assert opts.env["CLAUDE_CODE_EFFORT_LEVEL"] == "high"


def test_legacy_thinking_budget_is_ignored():
    opts = _options(model=SONNET_5_5, max_thinking_tokens=10000, thinking_budget=5000)
    assert opts.thinking == {"type": "adaptive"}
    assert opts.max_thinking_tokens is None


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_effort_levels_accepted(effort):
    opts = _options(model=SONNET_5_5, reasoning_effort=effort)
    assert opts.effort == effort
    assert opts.env["CLAUDE_CODE_EFFORT_LEVEL"] == effort


def test_unknown_effort_rejected():
    with pytest.raises(ValueError):
        SequenceAnalysisAgent(model=SONNET_5_5, reasoning_effort="extreme")


def test_thinking_cannot_be_disabled():
    with pytest.raises(ValueError, match="adaptive thinking"):
        SequenceAnalysisAgent(model=SONNET_5_5, enable_thinking=False)


def test_no_silent_model_fallback():
    assert _options(model=SONNET_5_5).fallback_model is None


def test_sonnet_4_6_is_unchanged():
    opts = _options(model="claude-sonnet-4-6")
    assert opts.effort == "medium"
    assert opts.thinking == {"type": "adaptive"}
    with pytest.raises(ValueError):
        SequenceAnalysisAgent(model="claude-sonnet-4-6", reasoning_effort="xhigh")


def test_default_preset_is_sonnet_5_5_on_the_adaptive_path():
    kwargs = get_preset("balanced_sonnet").to_kwargs()
    assert kwargs["model"] == SONNET_5_5
    assert kwargs["reasoning_effort"] == "high"
    agent = SequenceAnalysisAgent(**{k: v for k, v in kwargs.items() if k != "thinking_budget"})
    assert agent._build_options().thinking == {"type": "adaptive"}
    # The paper's setup stays available unchanged.
    paper = get_preset("paper_sonnet_4_6").to_kwargs()
    assert paper["model"] == "claude-sonnet-4-6" and "reasoning_effort" not in paper


def test_every_sonnet_preset_uses_sonnet_5_5_except_the_paper_one():
    for name, preset in ALL_PRESETS.items():
        models = {preset.model, preset.actor_model, preset.critic_model} - {None}
        sonnets = {m for m in models if "sonnet" in m}
        if name == "paper_sonnet_4_6":
            assert sonnets == {"claude-sonnet-4-6"}
        else:
            assert sonnets <= {SONNET_5_5}, (name, sonnets)


def test_default_agent_and_critic_build_valid_sonnet_5_5_options():
    from sequora.critic_agent import CriticAgent
    assert SequenceAnalysisAgent().model == SONNET_5_5
    critic = CriticAgent()._build_options()
    assert critic.model == SONNET_5_5
    assert critic.thinking == {"type": "adaptive"} and critic.max_thinking_tokens is None


def test_actor_critic_presets_pass_effort_to_the_actor():
    kwargs = get_preset("cost_optimized_ac").to_kwargs()
    assert kwargs["actor_model"] == SONNET_5_5
    assert kwargs["enable_thinking"] is True and kwargs["reasoning_effort"] == "high"


def test_cost_estimate_uses_sonnet_5_5_prices():
    from sequora.api import estimate_analysis_cost

    sequence = "M" * 400
    new = estimate_analysis_cost(sequence, model=SONNET_5_5)
    old = estimate_analysis_cost(sequence, model="claude-sonnet-4-6")
    # $2/$10 against $3/$15 per MTok, same token assumptions
    assert new["estimated_cost_usd"] == pytest.approx(old["estimated_cost_usd"] * 2 / 3, abs=2e-3)
    assert get_preset("balanced_sonnet").estimate_cost(400)["estimated_cost_usd"] > 0
