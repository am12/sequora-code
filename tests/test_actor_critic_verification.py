"""Offline behavioral regressions for critic review and tool-output handling."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from sequora.agent import SequenceAnalysisAgent, ToolUsageTracker
from sequora.api import _apply_critic_calibration, _format_critic_output
from sequora.critic_agent import CriticAgent
from sequora.schemas.claims import Claim, ClaimType, Evidence, EvidenceType
from sequora.ui import UIWrapper
from sequora.verification import claim_id, normalize_tool_response


def supported_claim(statement="A supported annotation"):
    return Claim(
        ClaimType.FUNCTION,
        statement,
        0.8,
        "test",
        [
            Evidence(
                EvidenceType.DATABASE_ANNOTATION,
                "UniProt",
                "P12345",
                "Source annotation",
            )
        ],
    )

def test_invalid_critic_response_never_verifies_claims():
    result = CriticAgent()._parse_verification_response(
        "not JSON", [supported_claim()], []
    )
    assert result.total_claims_verified == 0
    assert result.verification_status == "failed"

def test_critic_rejects_out_of_range_confidence():
    claim = supported_claim()
    payload = {
        "overall_quality": 0.8,
        "claim_verifications": [
            {
                "claim_statement": claim.statement,
                "original_confidence": 0.8,
                "verification": {
                    "evidence_quality_score": 0.8,
                    "consistency_score": 0.8,
                    "confidence_assessment": "appropriate",
                    "recommended_confidence": 1.8,
                    "concerns": [],
                    "strengths": [],
                },
                "rationale": "Review",
            }
        ],
        "safety_flags": [],
        "summary": "Review",
    }
    result = CriticAgent()._parse_verification_response(
        json.dumps(payload), [claim], []
    )
    assert result.total_claims_verified == 0

def test_ui_retains_confidence_evidence_and_failed_review_status():
    claim = supported_claim()
    critic = CriticAgent()._parse_verification_response("not JSON", [claim], [])
    result = UIWrapper._format_actor_critic_result(
        None,
        {
            "actor": {"claims": [claim.to_dict()]},
            "critic": _format_critic_output(critic),
            "calibrated": _apply_critic_calibration(
                SimpleNamespace(claims=[claim]), critic
            ),
        },
    )
    assert result["claims"][0]["confidence"] == 0.8
    assert result["claims"][0]["evidence_count"] == 1
    assert result["claims"][0]["verified"] is False
    assert result["metadata"]["critic_verified"] is False

def test_mcp_error_envelope_is_not_successful_evidence():
    agent = SequenceAnalysisAgent()
    agent._tracker = ToolUsageTracker()
    agent._tracker.add_tool_use("mcp__test__lookup", {}, "call_1")
    asyncio.run(
        agent._post_tool_use_hook(
            {
                "tool_name": "mcp__test__lookup",
                "tool_use_id": "call_1",
                "tool_response": {
                    "content": [{"type": "text", "text": "lookup failed"}],
                    "isError": True,
                },
            },
            None,
            None,
        )
    )
    assert agent._tracker.tool_calls[0].success is False

def verdict_payload(claims, status="supported"):
    return {
        "verdicts": [
            {
                "claim_id": claim_id(c, i),
                "status": status,
                "reason": "Matches the captured annotation",
                "evidence_ids": ["e1"],
                "evidence_quotes": [
                    {"evidence_id": "e1", "quote": "P12345: A supported annotation"}
                ],
            }
            for i, c in enumerate(claims)
        ],
        "follow_up": "Correct the flagged claim only",
    }

@pytest.mark.parametrize(
    "response",
    [
        {"isError": True, "content": [{"type": "text", "text": "failure"}]},
        {
            "structuredContent": None,
            "content": [{"type": "text", "text": '{"success": false}'}],
        },
        [{"type": "text", "text": '{"error": "timeout"}'}],
        {"structuredContent": {"success": False}},
        '{"is_error": true}',
    ],
)
def test_all_error_envelopes_fail_closed(response):
    assert normalize_tool_response(response)[0] is False

def output_for(claims, cost=0.1):
    return SimpleNamespace(
        claims=claims,
        sequence_length=4,
        summary="Test summary",
        mean_confidence=0.8,
        processing_time=0.1,
        references=[],
        tool_calls=[],
        total_tools_called=0,
        total_cost_usd=cost,
        execution_status="success",
    )

def test_legacy_timeout_covers_critic_and_cleans_up(monkeypatch):
    import sequora.api as api

    closed = []

    class Actor:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append("actor")

        async def analyze_sequence_async(self, *args):
            return output_for([supported_claim()])

    class Critic(Actor):
        async def __aexit__(self, *args):
            closed.append("critic")

        async def verify_analysis(self, **kwargs):
            await asyncio.sleep(1)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(api, "SequenceAnalysisAgent", Actor)
    monkeypatch.setattr(api, "CriticAgent", Critic)
    with pytest.raises(TimeoutError):
        api.interpret_sequence_actor_critic("AAAA", timeout=0.01)
    assert closed == ["critic", "actor"]


def test_cutoff_exception_blocks_tool():
    """A guard that raises must deny the tool, never let it through."""
    class Guard:
        def pre_tool_use(self, *args):
            raise RuntimeError("broken guard")

    agent = SequenceAnalysisAgent()
    agent.cutoff_guard = Guard()
    result = asyncio.run(
        agent._pre_tool_use_hook({"tool_name": "mcp__test__lookup"}, None, None)
    )
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
