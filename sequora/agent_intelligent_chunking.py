"""
Patch for intelligent scratchpad chunking.

This module provides an enhanced version of SequenceAnalysisAgent with
automatic chunking decisions based on sequence length and context budget.

Key improvements:
1. "auto" mode for intelligent chunking (default)
2. Configurable threshold (default: 50% of context)
3. Backward compatible with boolean use_scratchpad
4. Logging of chunking decisions
"""
from typing import Optional, Union
import warnings
import logging

from .agent import SequenceAnalysisAgent as BaseAgent

logger = logging.getLogger(__name__)


class SequenceAnalysisAgentWithIntelligentChunking(BaseAgent):
    """
    Enhanced SequenceAnalysisAgent with intelligent scratchpad chunking.

    Automatically determines when to use scratchpad mode based on sequence
    length and available context budget.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-5-5",
        enable_thinking: bool = True,
        thinking_budget: int = 10000,
        max_turns: int = 15,
        use_scratchpad: Union[bool, str] = "auto",  # ENHANCED: Now accepts "auto", "always", "never"
        scratchpad_threshold: float = 0.50,  # NEW: Configurable threshold (50% of context)
        scratchpad_overlap: int = 0,
        chunk_strategy: str = "dynamic",
        system_prompt: Optional[str] = None
    ):
        """
        Initialize agent with intelligent scratchpad chunking.

        Uses MCP-only architecture for all tool access.

        Args:
            api_key: Anthropic API key
            model: Claude model to use
            enable_thinking: Enable extended thinking
            thinking_budget: Token budget for thinking
            max_turns: Maximum conversation turns
            use_scratchpad: Scratchpad mode (ENHANCED)
                - "auto" (default): Automatically determine based on sequence length
                - "always": Force chunking (for testing)
                - "never": Disable chunking
                - True/False: Backward compatible (maps to "always"/"never")
            scratchpad_threshold: Ratio of context to trigger chunking (default: 0.50)
                Higher = more aggressive (chunk less often)
                Lower = more conservative (chunk more often)
            scratchpad_overlap: Character overlap between chunks
            chunk_strategy: Chunking strategy ("dynamic", "codon")
            system_prompt: Custom system prompt
        """
        # Handle backward compatibility
        if isinstance(use_scratchpad, bool):
            warnings.warn(
                "Boolean use_scratchpad is deprecated. "
                "Use 'auto', 'always', or 'never' instead. "
                "Mapping: True → 'always', False → 'never'",
                DeprecationWarning,
                stacklevel=2
            )
            scratchpad_mode = "always" if use_scratchpad else "never"
            # Pass False to parent to prevent premature chunking
            parent_scratchpad = False
        else:
            if use_scratchpad not in {"auto", "always", "never"}:
                raise ValueError(
                    f"use_scratchpad must be 'auto', 'always', 'never', True, or False. "
                    f"Got: {use_scratchpad}"
                )
            scratchpad_mode = use_scratchpad
            # Parent gets False, we handle the logic
            parent_scratchpad = False

        # Initialize parent (MCP-only architecture)
        super().__init__(
            api_key=api_key,
            model=model,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
            max_turns=max_turns,
            use_scratchpad=parent_scratchpad,
            scratchpad_overlap=scratchpad_overlap,
            chunk_strategy=chunk_strategy,
            system_prompt=system_prompt
        )

        # Store our enhanced configuration
        self.scratchpad_mode = scratchpad_mode
        self.scratchpad_threshold = scratchpad_threshold

        logger.info(
            f"Initialized agent with intelligent chunking: "
            f"mode={scratchpad_mode}, threshold={scratchpad_threshold:.0%}"
        )

    def analyze_sequence(
        self,
        sequence: str,
        context: Optional[str] = None
    ):
        """
        Analyze sequence with intelligent chunking decision.

        Automatically determines whether to use scratchpad mode based on:
        1. Scratchpad mode setting (auto/always/never)
        2. Sequence length vs context budget
        3. Configured threshold

        Args:
            sequence: DNA, RNA, or protein sequence
            context: Optional context information

        Returns:
            InterpretationResult with claims and analysis
        """
        import time
        start_time = time.time()

        # Clean sequence
        sequence = self._clean_sequence(sequence)

        # Calculate context usage
        sequence_length = len(sequence)
        estimated_tokens = sequence_length / 3.5  # Conservative estimate
        available_tokens = self.context_budget.available_for_sequence
        usage_pct = 100 * estimated_tokens / available_tokens

        # Intelligent chunking decision
        should_chunk = self._determine_chunking(sequence)

        # Log decision
        if should_chunk:
            logger.info(
                f"Sequence: {sequence_length:,} chars "
                f"(~{estimated_tokens:,.0f} tokens, {usage_pct:.1f}% of context) "
                f"→ Using scratchpad mode (exceeds {self.scratchpad_threshold:.0%} threshold)"
            )
        else:
            logger.info(
                f"Sequence: {sequence_length:,} chars "
                f"(~{estimated_tokens:,.0f} tokens, {usage_pct:.1f}% of context) "
                f"→ Direct analysis (within {self.scratchpad_threshold:.0%} threshold)"
            )

        # Route to appropriate analysis method
        if should_chunk:
            return self._analyze_with_scratchpad(sequence, context, start_time)
        else:
            return self._analyze_single_sequence(sequence, context, start_time)

    def _determine_chunking(self, sequence: str) -> bool:
        """
        Determine whether to chunk this sequence.

        Args:
            sequence: The sequence to evaluate

        Returns:
            True if sequence should be chunked
        """
        if self.scratchpad_mode == "always":
            return True
        elif self.scratchpad_mode == "never":
            return False
        else:  # "auto"
            # Use intelligent threshold-based decision
            return self.chunker.should_chunk(
                sequence,
                threshold_ratio=self.scratchpad_threshold
            )

    def get_chunking_info(self) -> dict:
        """
        Get information about current chunking configuration.

        Returns:
            Dictionary with chunking parameters and thresholds
        """
        max_chunk_size = self.context_budget.calculate_max_chunk_size()
        threshold_chars = int(max_chunk_size * self.scratchpad_threshold)

        return {
            "mode": self.scratchpad_mode,
            "threshold_ratio": self.scratchpad_threshold,
            "available_context_tokens": self.context_budget.available_for_sequence,
            "max_chunk_size_chars": max_chunk_size,
            "chunking_threshold_chars": threshold_chars,
            "chunking_threshold_aa": threshold_chars,  # For proteins
            "will_chunk_if_exceeds": f"{threshold_chars:,} characters / amino acids"
        }


# Convenience function
def create_agent_with_intelligent_chunking(
    model: str = "claude-sonnet-5-5",
    enable_thinking: bool = True,
    thinking_budget: int = 10000,
    scratchpad_mode: str = "auto",
    scratchpad_threshold: float = 0.50,
    **kwargs
) -> SequenceAnalysisAgentWithIntelligentChunking:
    """
    Create agent with intelligent chunking (convenience function).

    Args:
        model: Claude model to use
        enable_thinking: Enable extended thinking
        thinking_budget: Thinking token budget
        scratchpad_mode: "auto" (default), "always", or "never"
        scratchpad_threshold: Context ratio to trigger chunking (default: 0.50)
        **kwargs: Additional arguments passed to agent

    Returns:
        SequenceAnalysisAgentWithIntelligentChunking instance

    Example:
        >>> agent = create_agent_with_intelligent_chunking(
        ...     scratchpad_mode="auto",
        ...     scratchpad_threshold=0.50  # 50% of context
        ... )
        >>> agent.get_chunking_info()
        {'threshold_chars': 310457, ...}
    """
    return SequenceAnalysisAgentWithIntelligentChunking(
        model=model,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget,
        use_scratchpad=scratchpad_mode,
        scratchpad_threshold=scratchpad_threshold,
        **kwargs
    )


if __name__ == "__main__":
    # Demo: Show chunking behavior for different sequence lengths
    print("="*70)
    print("INTELLIGENT CHUNKING DEMONSTRATION")
    print("="*70)

    agent = create_agent_with_intelligent_chunking(
        model="claude-sonnet-5-5",
        scratchpad_mode="auto",
        scratchpad_threshold=0.50
        # Note: Uses MCP-only architecture with real tools
    )

    # Get configuration
    info = agent.get_chunking_info()
    print(f"\nConfiguration:")
    print(f"  Mode: {info['mode']}")
    print(f"  Threshold: {info['threshold_ratio']:.0%} of context")
    print(f"  Will chunk if exceeds: {info['chunking_threshold_chars']:,} characters")

    # Test sequences
    test_cases = [
        ("Tiny peptide", 10),
        ("Small protein", 100),
        ("Typical protein", 500),
        ("Large protein", 2_000),
        ("Very large protein", 10_000),
        ("Huge protein (Titin-like)", 35_000),
        ("Extreme protein", 100_000),
        ("Mega protein (exceeds threshold)", 500_000),
    ]

    print(f"\n{'Protein Type':<35} {'Length':>10} {'% Context':>10} {'Action':<10}")
    print("-"*70)

    for name, length in test_cases:
        seq = "M" * length  # Mock sequence
        should_chunk = agent._determine_chunking(seq)
        pct = 100 * length / info['chunking_threshold_chars']
        action = "CHUNK" if should_chunk else "Direct"
        print(f"{name:<35} {length:>10,} {pct:>9.2f}% {action:<10}")

    print("\n" + "="*70)
    print("Note: Chunking only activates for sequences >310k amino acids!")
    print("="*70)
