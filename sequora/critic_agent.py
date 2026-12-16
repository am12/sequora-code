"""
Critic agent for Sequora's actor-critic presets.

The critic verifies actor's analysis claims through:
- Evidence quality assessment
- Cross-reference validation
- Logical consistency checking
- Safety concern flagging

Uses Claude Agent SDK like SequenceAnalysisAgent for consistency.
"""

import os
import time
import logging
import math
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ThinkingBlock,
    ResultMessage,
)

from .schemas.claims import Claim, Evidence, EvidenceType, ClaimType
from .agent import _MODEL_FALLBACKS, DEFAULT_MODEL, claude_cli_path, thinking_options
from .config import CLAUDE_EFFORT

logger = logging.getLogger(__name__)


# Critic's system prompt - focused on verification, not analysis
CRITIC_PROMPT = (Path(__file__).parent / "critic_system_prompt.txt").read_text(encoding="utf-8")


@dataclass
class ClaimVerification:
    """Verification result for a single claim."""
    claim_statement: str
    original_confidence: float
    evidence_quality_score: float  # 0.0-1.0
    consistency_score: float        # 0.0-1.0
    confidence_assessment: str      # "appropriate", "overconfident", "underconfident"
    recommended_confidence: float   # What it should be
    concerns: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    rationale: str = ""
    claim_id: str = ""


@dataclass
class CriticOutput:
    """Complete output from critic's verification."""
    claim_verifications: List[ClaimVerification]
    overall_quality: float          # 0.0-1.0
    total_claims_verified: int
    claims_with_concerns: int
    safety_flags: List[str]
    summary: str
    reasoning_trace: str            # Full critic thinking
    thinking_blocks: List[str]      # Individual thinking blocks
    processing_time: float
    total_cost_usd: Optional[float] = None
    _raw_response: str = ""         # Raw model response for debugging
    verification_status: str = "completed"
    error: Optional[str] = None


class CriticAgent:
    """
    Verification agent for actor-critic framework.

    Reviews actor's sequence analysis for:
    - Evidence quality
    - Logical consistency
    - Appropriate confidence calibration
    - Safety concerns

    Example:
        async with CriticAgent() as critic:
            result = await critic.verify_analysis(
                actor_claims=actor_output.claims,
                actor_tool_outputs=actor_output.tool_results,
                sequence=sequence,
            )
            print(result.summary)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_turns: int = 5,  # Critic needs fewer turns than actor (reduced from 10)
        max_thinking_tokens: int = 2000,  # Reduced from 5000 for speed
        permission_mode: str = "acceptEdits",
        cwd: Optional[str] = None,
        fast_mode: bool = False,  # If True, use minimal thinking
        fallback_model: Optional[str] = None,
    ):
        """
        Initialize the critic agent.

        Args:
            model: Claude model to use (default: claude-sonnet-5-5)
            max_turns: Maximum conversation turns (default: 10)
            max_thinking_tokens: Token budget for thinking (default: 5000)
            permission_mode: Permission mode (default: acceptEdits)
            cwd: Working directory (default: sequora root)
            fallback_model: Model to use if primary is unavailable.
                Defaults to the registered fallback for the primary model.
        """
        self.model = model
        self.fallback_model = fallback_model
        self.max_turns = max_turns
        self.permission_mode = permission_mode
        self.cwd = cwd or str(Path(__file__).parent.parent.absolute())
        self.fast_mode = fast_mode

        # Adjust thinking tokens based on mode
        if fast_mode:
            self.max_thinking_tokens = 0  # Minimal thinking for speed
        else:
            self.max_thinking_tokens = max_thinking_tokens

        # Will be set when context manager enters
        self._client: Optional[ClaudeSDKClient] = None

        logger.info(f"CriticAgent initialized: model={model}, max_turns={max_turns}, fast_mode={fast_mode}")

    def _build_options(self) -> ClaudeAgentOptions:
        """Build ClaudeAgentOptions for critic (no MCP tools needed)."""
        thinking = thinking_options(self.model, max_thinking_tokens=self.max_thinking_tokens)
        effective_fallback = (
            self.fallback_model
            if self.fallback_model is not None
            else _MODEL_FALLBACKS.get(self.model)
        )

        return ClaudeAgentOptions(
            model=self.model,
            fallback_model=effective_fallback,
            max_turns=self.max_turns,
            **thinking,
            permission_mode=self.permission_mode,
            cwd=self.cwd,
            cli_path=claude_cli_path(),
            # Plain system prompt — critic does pure text reasoning, no tools needed
            system_prompt=CRITIC_PROMPT,
            mcp_servers={},
            tools=[],
            allowed_tools=[],
            env={"CLAUDE_CODE_EFFORT_LEVEL": thinking.get("effort") or CLAUDE_EFFORT},
        )

    async def __aenter__(self):
        """Async context manager entry."""
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable not set. "
                "Set it to your Anthropic API key before creating critic."
            )
        self._client = ClaudeSDKClient(options=self._build_options())
        await self._client.connect()
        logger.info("CriticAgent connected to Claude Agent SDK")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self._client:
            await self._client.disconnect()
            logger.info("CriticAgent disconnected")
        self._client = None

    async def verify_analysis(
        self,
        actor_claims: List[Claim],
        actor_tool_outputs: str,  # Summary of tools used
        sequence: str,
        context: Optional[str] = None,
    ) -> CriticOutput:
        """
        Verify actor's analysis claims.

        Args:
            actor_claims: Claims produced by actor
            actor_tool_outputs: Summary of actor's tool usage
            sequence: Original sequence analyzed
            context: User's original context/instruction

        Returns:
            CriticOutput with verification results
        """
        if not self._client:
            raise RuntimeError("CriticAgent not connected. Use 'async with CriticAgent() as critic:'")

        start_time = time.time()
        total_cost_usd: Optional[float] = None
        execution_failed = False
        # Pilot-instrumentation addition (2026-08-17) -- see matching comment in
        # agent.py; raw usage dicts for cost cross-checking, not otherwise surfaced.
        usage: Optional[dict] = None
        model_usage: Optional[dict] = None

        # Build verification prompt
        prompt = self._build_verification_prompt(
            actor_claims,
            actor_tool_outputs,
            sequence,
            context,
        )

        logger.info(f"Verifying {len(actor_claims)} claims from actor...")

        # Send query
        await self._client.query(prompt)

        # Collect response
        final_chunks = []
        thinking_blocks = []

        async for message in self._client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        final_chunks.append(block.text)
                    elif isinstance(block, ThinkingBlock):
                        thinking_blocks.append(block.thinking)
            elif isinstance(message, ResultMessage):
                logger.info("Verification complete: %s turns, cost=%s", message.num_turns, message.total_cost_usd)
                execution_failed = bool(getattr(message, "is_error", False)) or getattr(message, "subtype", "success") != "success"
                total_cost_usd = message.total_cost_usd
                usage = message.usage
                model_usage = message.model_usage

        final_text = "\n".join(final_chunks).strip()

        # Log the raw response for debugging
        if len(final_text) < 100:
            logger.warning(f"Critic response very short ({len(final_text)} chars): {final_text}")
        else:
            logger.debug(f"Critic raw response ({len(final_text)} chars): {final_text[:500]}...")

        # Parse verification response
        verification_output = self._parse_verification_response(
            "" if execution_failed else final_text,
            actor_claims,
            thinking_blocks,
        )

        verification_output.processing_time = time.time() - start_time
        verification_output.total_cost_usd = total_cost_usd
        verification_output.usage = usage
        verification_output.model_usage = model_usage

        # Store raw response for debugging (accessible via attribute)
        verification_output._raw_response = final_text

        return verification_output

    def _build_verification_prompt(
        self,
        actor_claims: List[Claim],
        actor_tool_outputs: str,
        sequence: str,
        context: Optional[str],
    ) -> str:
        """Build prompt for critic to verify actor's analysis."""

        prompt_parts = [
            "# Verification Task",
            "",
            "You are verifying a sequence analysis performed by an autonomous bioinformatics agent.",
            "",
            "## Original Task",
            f"**Sequence:** {len(sequence)} residues",
            f"**Context:** {context or 'General sequence analysis'}",
            "",
            "## Actor's Analysis",
            f"**Number of claims:** {len(actor_claims)}",
            "",
            "### Claims to Verify",
            "",
        ]

        for i, claim in enumerate(actor_claims, 1):
            evidence_summary = ", ".join([
                f"{e.evidence_type.value}({e.source}:{e.source_id}): {e.description}"
                for e in claim.evidence
            ])

            prompt_parts.extend([
                f"**Claim {i}:**",
                f"- **Claim ID:** {claim.claim_hash}",
                f"- **Type:** {claim.claim_type.value}",
                f"- **Statement:** {claim.statement}",
                f"- **Confidence:** {claim.confidence:.2f}",
                f"- **Evidence ({len(claim.evidence)} sources):** {evidence_summary}",
                "",
            ])

        prompt_parts.extend([
            "## Actor's Tool Usage",
            "",
            actor_tool_outputs,
            "",
            "## Your Task",
            "",
            "Verify each claim by assessing:",
            "1. Evidence quality (are the sources appropriate and strong?)",
            "2. Consistency (do sources agree? any contradictions?)",
            "3. Confidence calibration (does confidence match evidence strength?)",
            "4. Safety concerns (any high-stakes predictions?)",
            "",
            "Provide verification results in JSON format as specified in your instructions.",
        ])

        return "\n".join(prompt_parts)

    def _parse_verification_response(
        self,
        response_text: str,
        original_claims: List[Claim],
        thinking_blocks: List[str],
    ) -> CriticOutput:
        """Parse critic's verification response into structured output."""
        import json
        import re

        logger.debug(f"Parsing critic response ({len(response_text)} chars)")

        # Helper function to extract balanced JSON from text
        def extract_balanced_json(text: str) -> Optional[str]:
            """Extract the largest balanced JSON object from text."""
            # Find potential starting points for JSON objects
            starts = [i for i, c in enumerate(text) if c == '{']

            for start in starts:
                depth = 0
                in_string = False
                escape_next = False

                for i, c in enumerate(text[start:], start):
                    if escape_next:
                        escape_next = False
                        continue
                    if c == '\\':
                        escape_next = True
                        continue
                    if c == '"' and not escape_next:
                        in_string = not in_string
                        continue
                    if in_string:
                        continue
                    if c == '{':
                        depth += 1
                    elif c == '}':
                        depth -= 1
                        if depth == 0:
                            candidate = text[start:i+1]
                            # Check if it's our verification JSON
                            if '"claim_verifications"' in candidate or '"overall_quality"' in candidate:
                                return candidate
                            break
            return None

        # Try to extract JSON from code block first
        json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
        json_str = None

        if json_match:
            json_str = extract_balanced_json(json_match.group(1))
            logger.debug(f"Found JSON in code block: {json_str[:200] if json_str else 'None'}...")

        if not json_str:
            # Try to find JSON anywhere in the response
            json_str = extract_balanced_json(response_text)
            logger.debug(f"Found JSON in response: {json_str[:200] if json_str else 'None'}...")

        verifications = []
        status, error = "completed", None
        overall_quality, safety_flags, summary = 0.0, [], "Verification incomplete."

        def score(value):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid verification score")
            return float(value)

        def strings(value):
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError("Expected string list")
            return value

        try:
            if not json_str:
                raise ValueError("No verification JSON")
            data = json.loads(json_str)
            rows = data["claim_verifications"]
            if not isinstance(rows, list) or len(rows) != len(original_claims):
                raise ValueError("Incomplete claim coverage")
            remaining = list(original_claims)
            for row in rows:
                candidates = [c for c in remaining if c.statement == row["claim_statement"]]
                if len(candidates) != 1:
                    raise ValueError("Unknown or ambiguous claim")
                claim = candidates[0]
                remaining.remove(claim)
                v = row["verification"]
                assessment = v["confidence_assessment"]
                if assessment not in {"appropriate", "overconfident", "underconfident"}:
                    raise ValueError("Unknown confidence assessment")
                if not isinstance(row["rationale"], str):
                    raise ValueError("Missing rationale")
                verifications.append(ClaimVerification(
                    claim_statement=claim.statement, original_confidence=claim.confidence,
                    evidence_quality_score=score(v["evidence_quality_score"]),
                    consistency_score=score(v["consistency_score"]),
                    confidence_assessment=assessment,
                    recommended_confidence=score(v["recommended_confidence"]),
                    concerns=strings(v["concerns"]), strengths=strings(v["strengths"]),
                    rationale=row["rationale"], claim_id=claim.claim_hash,
                ))
            overall_quality = score(data["overall_quality"])
            safety_flags = strings(data["safety_flags"])
            summary = data["summary"]
            if not isinstance(summary, str):
                raise ValueError("Missing verification summary")
        except (ValueError, KeyError, TypeError, AttributeError):
            verifications = []
            status, error = "failed", "Invalid or incomplete critic output"
            overall_quality, safety_flags, summary = 0.0, [], error

        return CriticOutput(
            claim_verifications=verifications, overall_quality=overall_quality,
            total_claims_verified=len(verifications),
            claims_with_concerns=sum(bool(v.concerns) for v in verifications),
            safety_flags=safety_flags, summary=summary,
            reasoning_trace="\n\n".join(thinking_blocks) if thinking_blocks else response_text,
            thinking_blocks=thinking_blocks, processing_time=0.0,
            verification_status=status, error=error,
        )
