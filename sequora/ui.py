"""
UI Wrapper for Sequora - Simplified interface for frontend integration

This module provides a clean, user-friendly API for building UIs around Sequora.
It handles preset selection, cost estimation, and result formatting.

Example:
    from sequora.ui import UIWrapper, AnalysisConfig

    ui = UIWrapper()

    # Get available presets
    presets = ui.list_presets()

    # Estimate cost
    estimate = ui.estimate_cost(sequence, preset_name="cost_optimized_ac")

    # Run analysis
    result = ui.analyze(sequence, preset_name="balanced_sonnet",
                        context="Identify this gene")

    # Format for display
    formatted = ui.format_result(result)
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict

from .api import (
    interpret_sequence,
    interpret_sequence_actor_critic,
    estimate_analysis_cost,
)
from .presets import (
    ModelPreset,
    ALL_PRESETS,
    get_preset,
    list_presets,
    get_recommended_preset,
)


@dataclass
class AnalysisConfig:
    """User-friendly analysis configuration."""

    preset_name: str
    sequence: str
    context: Optional[str] = None
    custom_params: Optional[Dict[str, Any]] = None


class UIWrapper:
    """
    Simplified UI wrapper for Sequora analysis.

    This class provides a clean interface for frontend applications,
    handling all the complexity of model selection and configuration.
    """

    def __init__(self):
        """Initialize UI wrapper."""
        self.presets = ALL_PRESETS

    def list_presets(self) -> List[Dict[str, Any]]:
        """
        Get list of all available presets with metadata.

        Returns:
            List of preset dictionaries with:
                - name: Preset name
                - description: User-friendly description
                - mode: "single" or "actor_critic"
                - estimated_cost: Cost for 400aa protein
                - time_range: Expected time
        """
        result = []
        for preset_key, preset in self.presets.items():
            cost = preset.estimate_cost()["estimated_cost_usd"]

            result.append({
                "key": preset_key,
                "name": preset.name,
                "description": preset.description,
                "mode": preset.mode,
                "estimated_cost_usd": cost,
                "time_range": preset.estimated_time_minutes,
            })

        return result

    def get_preset_details(self, preset_name: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific preset.

        Args:
            preset_name: Preset key (e.g., "cost_optimized_ac")

        Returns:
            Dict with preset details including model configuration
        """
        preset = get_preset(preset_name)

        return {
            "name": preset.name,
            "description": preset.description,
            "mode": preset.mode,
            "models": {
                "actor": preset.actor_model or preset.model,
                "critic": preset.critic_model if preset.mode == "actor_critic" else None,
            },
            "configuration": {
                "max_turns": preset.max_turns,
                "critic_max_turns": preset.critic_max_turns if preset.mode == "actor_critic" else None,
                "enable_thinking": preset.enable_thinking,
                "thinking_budget": preset.thinking_budget,
            },
            "performance": {
                "estimated_cost_usd": preset.estimate_cost()["estimated_cost_usd"],
                "time_range": preset.estimated_time_minutes,
            },
        }

    def estimate_cost(
        self,
        sequence: str,
        preset_name: str = "balanced_sonnet",
    ) -> Dict[str, Any]:
        """
        Estimate cost and time for analysis before running.

        Args:
            sequence: DNA or protein sequence
            preset_name: Preset to use

        Returns:
            Dict with:
                - estimated_cost_usd: Estimated cost
                - time_range: Expected time
                - sequence_length: Input length
                - preset_name: Preset being used
        """
        preset = get_preset(preset_name)
        estimate = preset.estimate_cost(len(sequence))

        return {
            "estimated_cost_usd": estimate["estimated_cost_usd"],
            "time_range": estimate["time_range"],
            "sequence_length": estimate["sequence_length"],
            "preset_name": preset_name,
            "preset_display_name": preset.name,
        }

    def analyze(
        self,
        sequence: str,
        preset_name: str = "balanced_sonnet",
        context: Optional[str] = None,
        custom_params: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run sequence analysis with specified preset.

        Args:
            sequence: DNA or protein sequence
            preset_name: Preset to use (e.g., "balanced_sonnet", "cost_optimized_ac")
            context: Optional analysis context/instructions
            custom_params: Optional dict to override preset parameters

        Returns:
            Analysis results dict

        Example:
            >>> ui = UIWrapper()
            >>> result = ui.analyze("ATGC...", preset_name="cost_optimized_ac",
            ...                     context="Identify this gene")
        """
        preset = get_preset(preset_name)

        # Get preset kwargs
        kwargs = preset.to_kwargs()

        # Override with custom params if provided
        if custom_params:
            kwargs.update(custom_params)

        if timeout is not None:
            kwargs["timeout"] = timeout

        # Run analysis based on mode
        if preset.mode == "single":
            result = interpret_sequence(
                sequence=sequence,
                context=context,
                **kwargs,
            )
        else:  # actor_critic
            result = interpret_sequence_actor_critic(
                sequence=sequence,
                context=context,
                **kwargs,
            )

        # Add metadata
        result["preset_used"] = preset_name
        result["preset_display_name"] = preset.name

        return result

    def format_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format analysis result for UI display.

        Converts raw API response into a clean, structured format
        optimized for frontend rendering.

        Args:
            result: Raw result from analyze()

        Returns:
            Formatted result dict with:
                - summary: Main findings text
                - claims: Structured claims list
                - confidence: Overall confidence score
                - metadata: Analysis metadata
        """
        # Handle both single-agent and actor-critic results
        if "actor" in result:
            # Actor-critic mode
            return self._format_actor_critic_result(result)
        else:
            # Single-agent mode
            return self._format_single_result(result)

    def _format_single_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Format single-agent result."""
        return {
            "summary": result.get("summary", ""),
            "claims": [
                {
                    "type": claim.get("claim_type", "UNKNOWN"),
                    "statement": claim.get("statement", ""),
                    "confidence": claim.get("confidence", 0.0),
                    "evidence_count": len(claim.get("evidence", [])),
                }
                for claim in result.get("claims", [])
            ],
            "confidence": result.get("mean_confidence", 0.0),
            "metadata": {
                "processing_time": result.get("processing_time", 0),
                "tools_called": result.get("total_tools_called", 0),
                "preset_used": result.get("preset_used", "unknown"),
            },
        }

    def _format_actor_critic_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Format actor-critic result."""
        actor_data = result.get("actor", {})
        critic_data = result.get("critic", {})
        calibrated_data = result.get("calibrated", {})

        # Use calibrated claims if available, otherwise actor claims
        claims_source = calibrated_data if calibrated_data else actor_data

        return {
            "summary": claims_source.get("summary", actor_data.get("summary", "")),
            "claims": [
                {
                    "type": claim.get("claim_type", "UNKNOWN"),
                    "statement": claim.get("statement", ""),
                    "confidence": claim.get("confidence", 0.0),
                    "evidence_count": len(claim.get("evidence", [])),
                    "verified": claim.get("verified", False),
                    "verification_status": claim.get("verification_status", "not_checked"),
                    "evidence_warnings": claim.get("evidence_warnings", []),
                }
                for claim in claims_source.get("claims", [])
            ],
            "confidence": claims_source.get("mean_confidence", actor_data.get("mean_confidence", 0.0)),
            "quality_score": critic_data.get("overall_quality"),
            "metadata": {
                "processing_time": result.get("total_processing_time", 0),
                "tools_called": actor_data.get("total_tools_called", 0),
                "preset_used": result.get("preset_used", "unknown"),
                "critic_verified": bool(claims_source.get("claims")) and all(
                    c.get("verified", False) for c in claims_source.get("claims", [])),
                "verification_status": critic_data.get("verification_status", "not_checked"),
                "total_cost_usd": result.get("total_cost_usd"),
                "claims_with_concerns": critic_data.get("claims_with_concerns", 0),
            },
        }

    def recommend_preset(
        self,
        priority: str = "balanced",
        use_critic: bool = False,
    ) -> str:
        """
        Get recommended preset based on user priorities.

        Args:
            priority: "speed", "cost", "quality", or "balanced"
            use_critic: Whether to use actor-critic mode

        Returns:
            Preset key (e.g., "cost_optimized_ac")
        """
        preset = get_recommended_preset(priority=priority, use_critic=use_critic)

        # Find the key for this preset
        for key, p in self.presets.items():
            if p.name == preset.name:
                return key

        return "balanced_sonnet"  # Fallback


# Convenience function for quick analysis
def quick_analyze(
    sequence: str,
    preset: str = "balanced_sonnet",
    context: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Quick analysis with minimal configuration.

    Args:
        sequence: DNA or protein sequence
        preset: Preset name (default: "balanced_sonnet")
        context: Optional context/instructions

    Returns:
        Formatted analysis result

    Example:
        >>> from sequora.ui import quick_analyze
        >>> result = quick_analyze("ATGC...", preset="fast_haiku")
        >>> print(result["summary"])
    """
    ui = UIWrapper()
    raw_result = ui.analyze(sequence, preset_name=preset, context=context)
    return ui.format_result(raw_result)


if __name__ == "__main__":
    # Demo usage
    print("Sequora UI Wrapper\n")

    ui = UIWrapper()

    print("Available Presets:")
    print("=" * 80)
    for preset in ui.list_presets():
        cost = preset['estimated_cost_usd']
        price = "unmeasured" if cost is None else f"${cost:.3f}"
        print(f"{preset['name']:<35} {price:<10} {preset['time_range']:<12} {preset['mode']}")

    print("\n\nExample Usage:\n")
    print("from sequora.ui import UIWrapper\n")
    print("ui = UIWrapper()")
    print('result = ui.analyze("ATGC...", preset_name="cost_optimized_ac")')
    print("formatted = ui.format_result(result)")
