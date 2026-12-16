"""
Sequora's Python API: analyze one sequence, or many, with a preset or a model.

    from sequora import analyze_sequence

    result = analyze_sequence("ATGCGATCGATCG...", context="Identify this gene")
    print(result["summary"])
"""

import os
import asyncio
import logging
import time
from typing import Optional, Dict, Any

from .agent import DEFAULT_MODEL, SequenceAnalysisAgent, analyze_sequence_sync
from .keys import load_keys
from .critic_agent import CriticAgent

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _format_actor_output(result):
    """Convert InterpretationResult to API-friendly dict."""
    return {
        "sequence_length": result.sequence_length,
        "claims": [
            {
                "claim_type": claim.claim_type.value,
                "statement": claim.statement,
                "confidence": claim.confidence,
                "evidence": [
                    {
                        "type": ev.evidence_type.value,
                        "source": ev.source,
                        "source_id": ev.source_id,
                        "description": ev.description
                    }
                    for ev in claim.evidence
                ]
            }
            for claim in result.claims
        ],
        "summary": result.summary,
        "mean_confidence": result.mean_confidence,
        "confidence_calibration": getattr(result, "confidence_calibration", None),
        "processing_time": result.processing_time,
        "references": [
            {
                "type": ref.evidence_type.value,
                "source": ref.source,
                "source_id": ref.source_id,
                "description": ref.description
            }
            for ref in result.references
        ],
        "tool_calls": [
            {
                "tool": tc.tool_name,
                "success": tc.success,
                # input_params and error are kept: without them a caller cannot
                # tell WHY a tool failed or what it was asked, which is the whole
                # diagnostic payload when a run goes wrong.
                "input_params": tc.input_params,
                "error": tc.error,
                "summary": tc.result_summary,
            }
            for tc in result.tool_calls
        ],
        "total_tools_called": result.total_tools_called,
        "total_cost_usd": result.total_cost_usd,
        "num_turns": getattr(result, "num_turns", None),
        # Completeness signal. agent.py sets execution_status from the SDK's
        # ResultMessage.subtype, which is "error_max_turns" when the turn budget
        # cut the run short. This dict previously dropped it, so a TRUNCATED
        # single-agent run returned claims and a summary that looked complete and
        # no caller could tell (actor_critic.py already gates on it). A truncated
        # run's missing tool calls are an artifact of the budget, not a result.
        "execution_status": getattr(result, "execution_status", "unknown"),
        "truncated": getattr(result, "execution_status", "success") not in (
            "success", "unknown"
        ),
    }


def _build_tool_summary(tool_calls, max_tools=15):
    """Build a compact tool-usage summary for the critic."""
    lines = [
        "- %s: %s %s" % (tc.tool_name, 'OK' if tc.success else 'FAIL', tc.result_summary)
        for tc in tool_calls[:max_tools]
    ]
    if len(tool_calls) > max_tools:
        lines.append("... and %d more tools" % (len(tool_calls) - max_tools))
    return "\n".join(lines) if lines else "No tools were called."


def _qc_from_actor_result(result):
    """Basic QC signals derived from actor output."""
    total_tools = result.total_tools_called
    failed_tools = sum(1 for tc in result.tool_calls if not tc.success)
    claims_without_evidence = [
        i for i, c in enumerate(result.claims, 1) if not c.evidence
    ]
    return {
        "total_tools_called": total_tools,
        "failed_tools": failed_tools,
        "successful_tools": total_tools - failed_tools,
        "no_successful_tools": total_tools > 0 and failed_tools == total_tools,
        "no_tools_called": total_tools == 0,
        "total_claims": len(result.claims),
        "claims_without_evidence": claims_without_evidence,
        "no_claims": len(result.claims) == 0,
    }


def interpret_sequence(
    sequence,
    context=None,
    model=DEFAULT_MODEL,
    max_turns=25,
    api_key=None,
    use_mock_tools=False,
    enable_thinking=True,
    thinking_budget=None,
    timeout=None,
    **kwargs
):
    """
    Interpret a DNA/protein sequence using the Claude Agent SDK.

    The agent reaches Sequora's 75 tools through six MCP servers. It needs
    ANTHROPIC_API_KEY, from the environment or ~/.keys/anthropic.key.

    Args:
        sequence: DNA or protein sequence string
        context: Optional context/instruction about the sequence
            (e.g., "Analyze function", "Predict pathogenicity", "Identify gene")
        model: Claude model to use (default: claude-sonnet-5-5)
        max_turns: Maximum conversation turns (default: 25)

    Returns:
        Dict with:
            - sequence_length: Length of input sequence
            - claims: List of structured claims with evidence
            - summary: Natural language summary with citations
            - mean_confidence: Average confidence score
            - processing_time: Analysis duration in seconds
            - references: All evidence sources cited
            - tool_calls: Structured tool usage information

    Raises:
        RuntimeError: If Claude Code CLI is not installed
        ValueError: If ANTHROPIC_API_KEY is not set

    Example:
        >>> result = interpret_sequence(
        ...     sequence="ATGCGATCG...",
        ...     context="Identify this protein and predict its function"
        ... )
        >>> print(result["summary"])
        This sequence encodes p53 tumor suppressor [UniProt:P04637]...
    """
    # Validate API key
    load_keys()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable not set. "
            "Please set it to your Anthropic API key."
        )

    # Run analysis
    result = analyze_sequence_sync(
        sequence=sequence,
        context=context,
        model=model,
        max_turns=max_turns,
        api_key=api_key,
        use_mock_tools=use_mock_tools,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget,
        timeout=timeout,
        **kwargs
    )

    return _format_actor_output(result)


async def interpret_sequence_async(
    sequence,
    context=None,
    model=DEFAULT_MODEL,
    max_turns=25,
    api_key=None,
    use_mock_tools=False,
    enable_thinking=True,
    thinking_budget=None,
    **kwargs
):
    """
    Async version of interpret_sequence.

    Use this when running in an async context for better performance,
    especially when analyzing multiple sequences.

    Args:
        sequence: DNA or protein sequence string
        context: Optional context/instruction about the sequence
        model: Claude model to use
        max_turns: Maximum conversation turns

    Returns:
        Dict with claims, summary, and analysis metadata
    """
    load_keys()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ValueError("ANTHROPIC_API_KEY environment variable not set.")

    async with SequenceAnalysisAgent(
        model=model,
        max_turns=max_turns,
        api_key=api_key,
        use_mock_tools=use_mock_tools,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget,
        **kwargs
    ) as agent:
        result = await agent.analyze_sequence_async(sequence, context)

    return _format_actor_output(result)


def _format_critic_output(critic_result):
    """Convert CriticOutput to API-friendly dict."""
    return {
        "claim_verifications": [
            {
                "claim_statement": v.claim_statement,
                "original_confidence": v.original_confidence,
                "recommended_confidence": v.recommended_confidence,
                "evidence_quality_score": v.evidence_quality_score,
                "consistency_score": v.consistency_score,
                "confidence_assessment": v.confidence_assessment,
                "concerns": v.concerns,
                "strengths": v.strengths,
                "rationale": v.rationale,
            }
            for v in critic_result.claim_verifications
        ],
        "overall_quality": critic_result.overall_quality,
        "total_claims_verified": critic_result.total_claims_verified,
        "claims_with_concerns": critic_result.claims_with_concerns,
        "safety_flags": critic_result.safety_flags,
        "summary": critic_result.summary,
        "reasoning_trace": critic_result.reasoning_trace,
        "processing_time": critic_result.processing_time,
        "total_cost_usd": critic_result.total_cost_usd,
        "verification_status": critic_result.verification_status,
        "error": critic_result.error,
    }


def _apply_critic_calibration(actor_result, critic_result):
    """Apply critic recommended confidences to actor claims."""
    recommended = {v.claim_id: v for v in critic_result.claim_verifications}
    calibrated_claims = []
    for claim in actor_result.claims:
        match = recommended.get(claim.claim_hash) if critic_result.verification_status == "completed" else None
        rec_conf = match.recommended_confidence if match else claim.confidence
        calibrated_claims.append({
            "claim_type": claim.claim_type.value,
            "statement": claim.statement,
            "original_confidence": claim.confidence,
            "recommended_confidence": rec_conf,
            "confidence": rec_conf,
            "confidence_delta": rec_conf - claim.confidence,
            "evidence_count": len(claim.evidence),
            "evidence": claim.to_dict()["evidence"],
            "verification_status": "reviewed" if match else "not_checked",
            "verified": False,
        })
    mean_conf = (
        sum(c["recommended_confidence"] for c in calibrated_claims) / len(calibrated_claims)
        if calibrated_claims else 0.0
    )
    return {
        "claims": calibrated_claims,
        "mean_confidence": mean_conf,
        "confidence_calibration": {
            "status": "skipped",
            "reason": "critic_scores_not_validated",
            "method": "critic_recommendation",
        },
    }


def interpret_sequence_actor_critic(
    sequence,
    context=None,
    model=DEFAULT_MODEL,
    actor_model=None,
    critic_model=None,
    max_turns=25,
    critic_max_turns=10,
    api_key=None,
    use_mock_tools=False,
    enable_thinking=True,
    thinking_budget=None,
    timeout=None,
    verification_mode=None,
    verification_policy=None,
    repair_model=None,
    **kwargs
):
    """
    Run full actor-critic pipeline: actor analysis + critic verification.

    Args:
        sequence: DNA or protein sequence
        context: Analysis context/instructions
        model: Default model for both actor and critic (backward compatibility)
        actor_model: Model for actor (overrides 'model' if provided)
        critic_model: Model for critic (overrides 'model' if provided)
        max_turns: Maximum turns for actor
        critic_max_turns: Maximum turns for the legacy critic (unused in bounded mode)
        verification_mode: "bounded" selects an independent evidence audit and optional repair
        verification_policy: VerificationPolicy or dict of spend, time and tool limits
        repair_model: Optional repair worker (defaults to the bounded auditor model)
        timeout: End-to-end deadline, including actor, critic and repair

    Example:
        # Cost-optimized: Sonnet actor + Haiku critic
        result = interpret_sequence_actor_critic(
            sequence="ATGC...",
            actor_model="claude-sonnet-5-5",
            critic_model="claude-haiku-4-5"
        )
    """
    return asyncio.run(interpret_sequence_actor_critic_async(
        sequence, context=context, model=model, actor_model=actor_model,
        critic_model=critic_model, max_turns=max_turns, critic_max_turns=critic_max_turns,
        api_key=api_key, use_mock_tools=use_mock_tools, enable_thinking=enable_thinking,
        thinking_budget=thinking_budget, timeout=timeout, verification_mode=verification_mode,
        verification_policy=verification_policy, repair_model=repair_model, **kwargs))


async def interpret_sequence_actor_critic_async(
    sequence,
    context=None,
    model=DEFAULT_MODEL,
    actor_model=None,
    critic_model=None,
    max_turns=25,
    critic_max_turns=10,
    api_key=None,
    use_mock_tools=False,
    enable_thinking=True,
    thinking_budget=None,
    timeout=None,
    verification_mode=None,
    verification_policy=None,
    repair_model=None,
    **kwargs
):
    """
    Async actor-critic pipeline with independent model configuration.

    Args:
        sequence: DNA or protein sequence
        context: Analysis context/instructions
        model: Default model for both actor and critic (backward compatibility)
        actor_model: Model for actor (overrides 'model' if provided)
        critic_model: Model for critic (overrides 'model' if provided)
        max_turns: Maximum turns for actor
        critic_max_turns: Maximum turns for the legacy critic (unused in bounded mode)
        verification_mode: "bounded" selects an independent evidence audit and optional repair
        verification_policy: VerificationPolicy or dict of spend, time and tool limits
        repair_model: Optional repair worker (defaults to the bounded auditor model)
        timeout: End-to-end deadline, including actor, critic and repair

    Example:
        # Cost-optimized: Sonnet actor + Haiku critic
        result = await interpret_sequence_actor_critic_async(
            sequence="ATGC...",
            actor_model="claude-sonnet-5-5",
            critic_model="claude-haiku-4-5"
        )
    """
    if api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = api_key
    if verification_mode == "bounded":
        from dataclasses import replace
        from .actor_critic import run_efficient_actor_critic
        from .verification import VerificationPolicy
        policy = verification_policy or VerificationPolicy()
        if isinstance(policy, dict):
            policy = VerificationPolicy(**policy)
        if timeout is not None:
            policy = replace(policy, timeout=timeout)
        return await run_efficient_actor_critic(
            sequence, context=context, actor_model=actor_model or model,
            critic_model=critic_model or "claude-haiku-4-5",
            max_turns=max_turns, verification_policy=policy, repair_model=repair_model,
            api_key=api_key, enable_thinking=enable_thinking, thinking_budget=thinking_budget, **kwargs)
    if verification_mode is not None:
        raise ValueError("Unknown verification_mode")
    load_keys()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ValueError("ANTHROPIC_API_KEY environment variable not set.")

    # Resolve model parameters
    final_actor_model = actor_model or model
    final_critic_model = critic_model or model

    started = time.monotonic()
    async with asyncio.timeout(timeout):
        async with SequenceAnalysisAgent(
            model=final_actor_model,
            max_turns=max_turns,
            api_key=api_key,
            use_mock_tools=use_mock_tools,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
            **kwargs
        ) as actor:
            async with CriticAgent(
                model=final_critic_model,
                max_turns=critic_max_turns,
            ) as critic:
                actor_result = await actor.analyze_sequence_async(sequence, context)
                tool_summary = _build_tool_summary(actor_result.tool_calls)
                critic_result = await critic.verify_analysis(
                    actor_claims=actor_result.claims,
                    actor_tool_outputs=tool_summary,
                    sequence=sequence,
                    context=context,
                )

    return {
        "actor": _format_actor_output(actor_result),
        "critic": _format_critic_output(critic_result),
        "calibrated": _apply_critic_calibration(actor_result, critic_result),
        "qc": _qc_from_actor_result(actor_result),
        "total_processing_time": time.monotonic() - started,
        "total_cost_usd": (actor_result.total_cost_usd + critic_result.total_cost_usd
                           if actor_result.total_cost_usd is not None and critic_result.total_cost_usd is not None
                           else None),
    }


# =============================================================================
# PRESET API
# =============================================================================

def analyze_sequence(
    sequence,
    preset="balanced_sonnet",
    context=None,
    estimate_only=False,
    **overrides,
):
    """
    Analyze one sequence with a preset: the main way to run Sequora.

    This is the RECOMMENDED interface for all sequence analysis. All modes
    (single-agent, actor-critic) are accessed through presets, providing a
    consistent, user-friendly API.

    Args:
        sequence: DNA or protein sequence string
        preset: Preset name (default: "balanced_sonnet", Claude Sonnet 5.5).
            See sequora.presets.list_presets() for the others.
        context: Optional analysis context/instructions
        estimate_only: If True, return cost estimate without running analysis
        **overrides: Override any preset parameter (advanced usage)
            Single-agent analysis runs the deterministic confidence postprocessor
            after synthesis by default. Set calibrate_confidence=False for raw
            scores. The confidence_calibration result field records original
            scores and reasons for retaining unsupported claims unchanged.

    Returns:
        Analysis results dict (or cost estimate if estimate_only=True)

    Examples:
        # Simple analysis with Sonnet
        >>> result = analyze_sequence("ATGC...", preset="balanced_sonnet")

        # Cost-optimized actor-critic (Sonnet + Haiku)
        >>> result = analyze_sequence("ATGC...", preset="cost_optimized_ac")

        # With custom context
        >>> result = analyze_sequence("ATGC...", preset="balanced_sonnet",
        ...                          context="Identify this gene")

        # Estimate cost first
        >>> cost = analyze_sequence("ATGC...", preset="cost_optimized_ac",
        ...                         estimate_only=True)
        >>> print("Cost: $%.2f" % cost['estimated_cost_usd'])

        # Override preset parameters (advanced)
        >>> result = analyze_sequence("ATGC...", preset="balanced_sonnet",
        ...                          max_turns=30)  # Custom override

    Presets (sequora.presets.list_presets() describes each):
        - balanced_sonnet: Claude Sonnet 5.5, the default
        - fast_haiku: Claude Haiku 4.5, fastest and cheapest
        - cost_optimized_ac: Sonnet 5.5 with a Haiku 4.5 critic
        - balanced_ac: Sonnet 5.5 with a Sonnet 5.5 critic
        - efficient_ac: Sonnet 5.5 with a bounded Haiku 4.5 audit (experimental)
        - paper_sonnet_4_6: Claude Sonnet 4.6, the paper's setup, with calibrated confidence

    Note:
        This function automatically determines whether to use single-agent or
        actor-critic mode based on the preset. Users don't need to know which
        underlying function to call.
    """
    from .presets import get_preset

    # Validate API key
    load_keys()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable not set. "
            "Please set it to your Anthropic API key."
        )

    # Get preset configuration
    try:
        preset_obj = get_preset(preset)
    except ValueError as e:
        # Provide helpful error message
        from .presets import ALL_PRESETS
        available = ", ".join(ALL_PRESETS.keys())
        raise ValueError("Unknown preset '%s'. Available presets: %s" % (preset, available))

    # Handle cost estimation
    if estimate_only:
        return preset_obj.estimate_cost(len(sequence))

    # Get preset kwargs and apply overrides
    kwargs = preset_obj.to_kwargs()
    kwargs.update(overrides)

    # Run analysis based on mode (automatically determined by preset)
    if preset_obj.mode == "single":
        result = interpret_sequence(sequence, context=context, **kwargs)
    else:  # actor_critic
        result = interpret_sequence_actor_critic(sequence, context=context, **kwargs)

    # Add preset metadata to result
    result["preset_used"] = preset
    result["preset_display_name"] = preset_obj.name

    return result


# =============================================================================
# COST ESTIMATION
# =============================================================================

def estimate_cost(
    sequence,
    preset="balanced_sonnet",
):
    """
    Estimate cost and time for sequence analysis - Preset-based interface.

    This is a convenience wrapper around analyze_sequence(estimate_only=True).

    Args:
        sequence: DNA or protein sequence
        preset: Preset name (e.g., "balanced_sonnet", "cost_optimized_ac")

    Returns:
        Dict with:
            - estimated_cost_usd: Estimated cost in USD
            - time_range: Expected time range
            - sequence_length: Input sequence length
            - mode: Analysis mode ("single" or "actor_critic")

    Example:
        >>> cost = estimate_cost("ATGC..." * 100, preset="cost_optimized_ac")
        >>> print("Cost: $%.2f" % cost['estimated_cost_usd'])
    """
    return analyze_sequence(sequence, preset=preset, estimate_only=True)


def estimate_analysis_cost(
    sequence,
    mode="single",
    model=DEFAULT_MODEL,
    actor_model=None,
    critic_model=None,
):
    """
    Estimate cost and time for sequence analysis BEFORE running.

    Args:
        sequence: DNA or protein sequence
        mode: "single" or "actor_critic"
        model: Model for single-agent mode (or default for actor-critic)
        actor_model: Model for actor (actor-critic mode)
        critic_model: Model for critic (actor-critic mode)

    Returns:
        Dict with:
            - estimated_cost_usd: Estimated cost in USD
            - time_range: Expected time range (e.g., "2-4 min")
            - sequence_length: Input sequence length
            - mode: Analysis mode
            - models: Model(s) being used

    Example:
        >>> estimate = estimate_analysis_cost("ATGC..." * 100, mode="actor_critic",
        ...                                    actor_model="claude-sonnet-5-5",
        ...                                    critic_model="claude-haiku-4-5")
        >>> print("Estimated cost: $%.2f" % estimate['estimated_cost_usd'])
    """
    sequence_length = len(sequence)

    # Anthropic list prices, USD per 1000 tokens
    MODEL_COSTS_PER_1K_TOKENS = {
        "claude-haiku-4-5": {"input": 0.001, "output": 0.005},
        "claude-haiku-4-5-20251001": {"input": 0.001, "output": 0.005},
        "claude-sonnet-4-6": {"input": 0.003, "output": 0.015},
        "claude-sonnet-5-5": {"input": 0.002, "output": 0.010},
    }

    # Estimate token usage
    # Sequence: ~1.2 tokens per character
    # System prompt: ~2500 tokens
    # Tool outputs: ~5000 tokens (average for protein analysis)
    # Response: ~1500 tokens
    sequence_tokens = int(sequence_length * 1.2)
    base_input_tokens = 2500 + sequence_tokens + 5000
    base_output_tokens = 1500

    def calculate_model_cost(model_name, input_tokens, output_tokens):
        """Calculate cost for a model."""
        if model_name not in MODEL_COSTS_PER_1K_TOKENS:
            # Default to Sonnet pricing
            model_name = DEFAULT_MODEL

        costs = MODEL_COSTS_PER_1K_TOKENS[model_name]
        input_cost = (input_tokens / 1000) * costs["input"]
        output_cost = (output_tokens / 1000) * costs["output"]
        return input_cost + output_cost

    # Calculate costs based on mode
    if mode == "single":
        final_model = model
        estimated_cost = calculate_model_cost(final_model, base_input_tokens, base_output_tokens)
        models_used = [final_model]

        # Estimate time (based on empirical data)
        if "haiku" in final_model.lower():
            time_range = "1-2 min"
        else:  # sonnet
            time_range = "2-4 min"

    else:  # actor_critic
        final_actor_model = actor_model or model
        final_critic_model = critic_model or model

        # Actor cost
        actor_cost = calculate_model_cost(final_actor_model, base_input_tokens, base_output_tokens)

        # Critic cost (smaller input, mostly reviewing claims)
        critic_input_tokens = 3000 + sequence_tokens  # Sequence + claims to verify
        critic_output_tokens = 800
        critic_cost = calculate_model_cost(final_critic_model, critic_input_tokens, critic_output_tokens)

        estimated_cost = actor_cost + critic_cost
        models_used = [final_actor_model, final_critic_model]

        # Estimate time
        if "haiku" in final_critic_model.lower():
            time_range = "3-5 min"
        else:  # sonnet actor
            time_range = "4-7 min"

    return {
        "estimated_cost_usd": round(estimated_cost, 3),
        "time_range": time_range,
        "sequence_length": sequence_length,
        "mode": mode,
        "models": models_used,
        "breakdown": {
            "sequence_tokens": sequence_tokens,
            "total_input_tokens": base_input_tokens if mode == "single" else base_input_tokens + critic_input_tokens,
            "total_output_tokens": base_output_tokens if mode == "single" else base_output_tokens + critic_output_tokens,
        }
    }


def interpret_and_report(
    sequence,
    output_file=None,
    **kwargs
):
    """
    Interpret sequence and generate a markdown report.

    Args:
        sequence: DNA/protein sequence
        output_file: Optional path to save report
        **kwargs: Additional arguments passed to interpret_sequence

    Returns:
        Markdown report string
    """
    result = interpret_sequence(sequence, **kwargs)

    lines = [
        "# Sequora Sequence Analysis Report",
        "",
        "**Sequence Length:** %d residues" % result['sequence_length'],
        "**Confidence:** %.1f%%" % (result['mean_confidence'] * 100),
        "**Processing Time:** %.1fs" % result['processing_time'],
        "**Tools Used:** %d" % result['total_tools_called'],
        "",
        "## Summary",
        "",
        result["summary"],
        "",
        "## Key Findings",
        ""
    ]

    for i, claim in enumerate(result["claims"][:10], 1):
        lines.append("%d. **%s** (confidence: %.1f%%)" % (i, claim['statement'], claim['confidence'] * 100))
        if claim['evidence']:
            for ev in claim['evidence'][:2]:
                lines.append("   - %s: %s" % (ev['source'], ev['source_id']))
        lines.append("")

    lines.extend([
        "## Tool Usage",
        ""
    ])

    for tc in result["tool_calls"][:15]:
        status = "OK" if tc["success"] else "FAIL"
        lines.append("- `%s`: [%s] %s" % (tc['tool'], status, tc['summary']))

    lines.extend([
        "",
        "## References",
        ""
    ])

    for i, ref in enumerate(result["references"][:20], 1):
        lines.append("%d. %s: %s - %s" % (i, ref['source'], ref['source_id'], ref['description']))

    lines.extend([
        "",
        "---",
        "*Generated by Sequora*"
    ])

    report = "\n".join(lines)

    if output_file:
        with open(output_file, 'w') as f:
            f.write(report)
        logger.info("Report saved to: %s" % output_file)

    return report


async def analyze_batch(
    sequences: list,
    context=None,
    model=DEFAULT_MODEL,
    max_concurrent=3,
):
    """
    Analyze multiple sequences with controlled concurrency.

    Args:
        sequences: List of sequence strings or (sequence, context) tuples
        context: Default context for all sequences (if not specified per-sequence)
        model: Claude model to use
        max_concurrent: Maximum concurrent analyses

    Returns:
        List of result dicts in same order as input sequences
    """
    import asyncio

    semaphore = asyncio.Semaphore(max_concurrent)

    async def analyze_one(seq_input):
        async with semaphore:
            if isinstance(seq_input, tuple):
                seq, ctx = seq_input
            else:
                seq, ctx = seq_input, context
            return await interpret_sequence_async(seq, context=ctx, model=model)

    tasks = [analyze_one(seq) for seq in sequences]
    return await asyncio.gather(*tasks, return_exceptions=True)
