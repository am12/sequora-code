"""
Model Configuration Presets for Sequora

This module provides pre-configured model setups optimized for different
use cases: speed, cost, quality, or balance.

Usage:
    from sequora.presets import COST_OPTIMIZED_ACTOR_CRITIC
    from sequora import interpret_sequence_actor_critic

    result = interpret_sequence_actor_critic(
        sequence="ATGC...",
        **COST_OPTIMIZED_ACTOR_CRITIC.to_kwargs()
    )
"""

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any

from .agent import LOCAL_SERVER_MODULES


@dataclass
class ModelPreset:
    """Configuration preset for Sequora analysis."""

    name: str
    description: str

    # Single-agent mode
    model: Optional[str] = None
    max_turns: int = 25

    # Actor-critic mode
    actor_model: Optional[str] = None
    critic_model: Optional[str] = None
    critic_max_turns: int = 10

    # Performance
    enable_thinking: bool = True
    thinking_budget: Optional[int] = None
    reasoning_effort: Optional[str] = None  # adaptive-thinking models only

    # Cost estimates (USD per ~400 aa protein)
    estimated_cost_single: float = 0.0
    estimated_cost_actor_critic: float = 0.0
    estimated_time_minutes: str = ""

    # Mode
    mode: str = "single"  # "single" or "actor_critic"
    verification_mode: Optional[str] = None

    paper_protocol: bool = False

    def to_kwargs(self) -> Dict[str, Any]:
        """Convert preset to API kwargs."""
        if self.mode == "single":
            kwargs = {
                "model": self.model,
                "max_turns": self.max_turns,
                "enable_thinking": self.enable_thinking,
                "thinking_budget": self.thinking_budget,
            }
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            if self.paper_protocol:
                kwargs["mcp_servers_subset"] = list(LOCAL_SERVER_MODULES)
            return kwargs
        else:  # actor_critic
            kwargs = {
                "max_turns": self.max_turns,
                "critic_max_turns": self.critic_max_turns,
                "enable_thinking": self.enable_thinking,
                "thinking_budget": self.thinking_budget,
            }
            # Only include model params if they differ
            if self.actor_model:
                kwargs["actor_model"] = self.actor_model
            if self.critic_model:
                kwargs["critic_model"] = self.critic_model
            if self.model and not (self.actor_model or self.critic_model):
                kwargs["model"] = self.model
            if self.verification_mode:
                kwargs["verification_mode"] = self.verification_mode
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            return kwargs

    def estimate_cost(self, sequence_length: int = 400) -> Dict[str, Any]:
        """
        Estimate analysis cost for given sequence length.

        Args:
            sequence_length: Length of sequence in amino acids or nucleotides

        Returns:
            Dict with estimated_cost_usd, time_range
        """
        if self.verification_mode == "bounded":
            return {"estimated_cost_usd": None, "time_range": "Not yet benchmarked",
                    "mode": self.mode, "sequence_length": sequence_length,
                    "default_model_budget_usd": 0.75}
        # Scale cost linearly with sequence length (rough approximation)
        scale_factor = sequence_length / 400.0

        if self.mode == "single":
            cost = self.estimated_cost_single * scale_factor
        else:
            cost = self.estimated_cost_actor_critic * scale_factor

        return {
            "estimated_cost_usd": round(cost, 3),
            "time_range": self.estimated_time_minutes,
            "mode": self.mode,
            "sequence_length": sequence_length,
        }


# =============================================================================
# SINGLE-AGENT PRESETS
# Costs are rough USD per analysis, from a few runs on the examples/ sequences
# unless noted; they vary with the sequence and the question.
# =============================================================================

BALANCED_SONNET = ModelPreset(
    name="Sonnet 5.5",
    description="Claude Sonnet 5.5 with adaptive thinking at high effort. The default.",
    model="claude-sonnet-5-5",
    max_turns=25,
    enable_thinking=True,
    reasoning_effort="high",
    estimated_cost_single=0.17,   # mean over 249 human chr7 proteins
    estimated_time_minutes="1-4",
    mode="single",
)

PAPER_SONNET_4_6 = ModelPreset(
    name="Sonnet 4.6 (paper)",
    paper_protocol=True,
    description="Claude Sonnet 4.6 at medium effort, the setup behind the paper's results and "
                "the only one with validated confidence calibration.",
    model="claude-sonnet-4-6",
    max_turns=25,
    enable_thinking=True,
    thinking_budget=5000,
    estimated_cost_single=0.35,
    estimated_time_minutes="2-4",
    mode="single",
)

FAST_HAIKU = ModelPreset(
    name="Haiku 4.5",
    description="Claude Haiku 4.5 without extended thinking. Fastest and cheapest, for quick looks.",
    model="claude-haiku-4-5",
    max_turns=15,
    enable_thinking=False,
    estimated_cost_single=0.08,
    estimated_time_minutes="1-2",
    mode="single",
)


# =============================================================================
# ACTOR-CRITIC PRESETS
# =============================================================================

COST_OPTIMIZED_ACTOR_CRITIC = ModelPreset(
    name="Sonnet 5.5 + Haiku critic",
    description="Sonnet 5.5 analyzes; Haiku 4.5 reviews each claim against the tool evidence "
                "and adjusts confidence.",
    actor_model="claude-sonnet-5-5",
    critic_model="claude-haiku-4-5",
    max_turns=20,
    critic_max_turns=8,
    enable_thinking=True,
    reasoning_effort="high",
    estimated_cost_actor_critic=0.22,
    estimated_time_minutes="1-7",
    mode="actor_critic",
)

BALANCED_ACTOR_CRITIC = ModelPreset(
    name="Sonnet 5.5 + Sonnet critic",
    description="Sonnet 5.5 analyzes and a second Sonnet 5.5 reviews the claims.",
    actor_model="claude-sonnet-5-5",
    critic_model="claude-sonnet-5-5",
    max_turns=25,
    critic_max_turns=10,
    enable_thinking=True,
    reasoning_effort="high",
    estimated_cost_actor_critic=0.25,
    estimated_time_minutes="1-4",
    mode="actor_critic",
)

EFFICIENT_ACTOR_CRITIC = ModelPreset(
    name="Bounded Sonnet 5.5 + Haiku auditor",
    description="Experimental: evidence hooks, one Haiku audit, and at most one bounded repair.",
    actor_model="claude-sonnet-5-5", critic_model="claude-haiku-4-5",
    # Sonnet 5.5 cannot run without thinking; low effort keeps the actor cheap instead.
    max_turns=12, critic_max_turns=1, enable_thinking=True, reasoning_effort="low",
    mode="actor_critic", verification_mode="bounded",
    estimated_time_minutes="Not yet benchmarked",
)


# =============================================================================
# PRESET REGISTRY
# =============================================================================

ALL_PRESETS = {
    # Single-agent
    "balanced_sonnet": BALANCED_SONNET,
    "paper_sonnet_4_6": PAPER_SONNET_4_6,
    "fast_haiku": FAST_HAIKU,

    # Actor-critic
    "cost_optimized_ac": COST_OPTIMIZED_ACTOR_CRITIC,
    "balanced_ac": BALANCED_ACTOR_CRITIC,
    "efficient_ac": EFFICIENT_ACTOR_CRITIC,
}


def get_preset(name: str) -> ModelPreset:
    """
    Get preset by name.

    Args:
        name: Preset name (e.g., "cost_optimized_ac", "balanced_sonnet")

    Returns:
        ModelPreset instance

    Raises:
        ValueError: If preset name not found
    """
    if name not in ALL_PRESETS:
        available = ", ".join(ALL_PRESETS.keys())
        raise ValueError(f"Unknown preset '{name}'. Available: {available}")

    return ALL_PRESETS[name]


def list_presets() -> Dict[str, str]:
    """
    List all available presets with descriptions.

    Returns:
        Dict mapping preset name to description
    """
    return {
        name: preset.description
        for name, preset in ALL_PRESETS.items()
    }


def compare_presets() -> str:
    """
    Generate comparison table of all presets.

    Returns:
        Formatted table string
    """
    lines = []
    lines.append("=" * 100)
    lines.append(f"{'Preset':<30} {'Mode':<15} {'Cost (400aa)':<15} {'Time':<10} {'Description':<30}")
    lines.append("=" * 100)

    for name, preset in ALL_PRESETS.items():
        cost = preset.estimate_cost()["estimated_cost_usd"]
        price = "unmeasured" if cost is None else f"${cost:.3f}"
        lines.append(
            f"{preset.name:<30} {preset.mode:<15} {price:<15} {preset.estimated_time_minutes:<10} {preset.description[:40]}"
        )

    lines.append("=" * 100)

    return "\n".join(lines)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_recommended_preset(
    priority: str = "balanced",
    use_critic: bool = False
) -> ModelPreset:
    """
    Get recommended preset based on priorities.

    Args:
        priority: "speed", "cost", "quality", or "balanced"
        use_critic: Whether to use actor-critic mode

    Returns:
        Recommended ModelPreset
    """
    if use_critic:
        if priority == "speed":
            return FAST_HAIKU  # Actually faster without critic
        elif priority == "cost":
            return COST_OPTIMIZED_ACTOR_CRITIC
        elif priority == "quality":
            return BALANCED_ACTOR_CRITIC  # Highest quality available
        else:  # balanced
            return BALANCED_ACTOR_CRITIC
    else:
        if priority == "speed":
            return FAST_HAIKU
        elif priority == "cost":
            return FAST_HAIKU
        elif priority == "quality":
            return BALANCED_SONNET  # Highest quality available
        else:  # balanced
            return BALANCED_SONNET


if __name__ == "__main__":
    # Demo: Print comparison table
    print("\nSequora Model Presets\n")
    print(compare_presets())

    print("\n\nExample Usage:\n")
    print("from sequora.presets import COST_OPTIMIZED_ACTOR_CRITIC")
    print("from sequora import interpret_sequence_actor_critic\n")
    print("result = interpret_sequence_actor_critic(")
    print('    sequence="ATGC...",')
    print("    **COST_OPTIMIZED_ACTOR_CRITIC.to_kwargs()")
    print(")")
