"""A critic is a setting, not a different kind of result.

Running with a critic must deliver the same keys as running without one, so a
caller never has to branch on which mode produced the result.
"""
import pytest

from sequora.api import _format_actor_output, _merge_actor_critic
from sequora.critic_agent import ClaimVerification, CriticOutput
from sequora.schemas.claims import (
    Claim,
    ClaimType,
    Evidence,
    EvidenceType,
    InterpretationResult,
)


def actor_result():
    evidence = Evidence(EvidenceType.DATABASE_ANNOTATION, "UniProt", "P12345", "Annotation")
    claims = [
        Claim(ClaimType.FUNCTION, "An ATP-dependent RNA helicase.", 0.80, "actor", [evidence]),
        Claim(ClaimType.DOMAIN, "Has a DEAD-box core.", 0.90, "actor", [evidence]),
    ]
    result = InterpretationResult(
        input_sequence="M" * 40, sequence_length=40, claims=claims,
        summary="A delivered summary.", agents_used=["actor"], total_evidence_sources=1,
        processing_time=12.0, mean_confidence=0.85, min_agreement_ratio=1.0, references=[],
    )
    result.total_cost_usd = 0.20
    result.execution_status = "success"
    return result


def critic_result(actor, recommended=(0.65, 0.90)):
    verifications = [
        ClaimVerification(
            claim_statement=claim.statement,
            original_confidence=claim.confidence,
            evidence_quality_score=0.7,
            consistency_score=0.8,
            confidence_assessment="overconfident" if rec < claim.confidence else "appropriate",
            recommended_confidence=rec,
            claim_id=claim.claim_hash,
        )
        for claim, rec in zip(actor.claims, recommended)
    ]
    return CriticOutput(
        claim_verifications=verifications, overall_quality=0.8,
        total_claims_verified=len(verifications), claims_with_concerns=1,
        safety_flags=[], summary="A critic summary.", reasoning_trace="",
        thinking_blocks=[], processing_time=5.0, total_cost_usd=0.05,
    )


def test_reviewed_result_has_every_key_an_unreviewed_one_has():
    actor = actor_result()
    plain = _format_actor_output(actor)
    reviewed = _merge_actor_critic(actor, critic_result(actor), elapsed=20.0)

    assert not set(plain) - set(reviewed)


def test_summary_and_claims_are_delivered_at_the_top_level():
    actor = actor_result()
    reviewed = _merge_actor_critic(actor, critic_result(actor), elapsed=20.0)

    assert reviewed["summary"] == "A delivered summary."
    assert len(reviewed["claims"]) == 2


def test_top_level_claims_carry_the_critics_confidences():
    actor = actor_result()
    reviewed = _merge_actor_critic(actor, critic_result(actor), elapsed=20.0)

    assert [c["confidence"] for c in reviewed["claims"]] == [0.65, 0.90]
    assert [c["original_confidence"] for c in reviewed["claims"]] == [0.80, 0.90]
    assert reviewed["claims"][0]["confidence_delta"] == pytest.approx(-0.15)



def test_the_unreviewed_analysis_stays_available_for_audit():
    actor = actor_result()
    reviewed = _merge_actor_critic(actor, critic_result(actor), elapsed=20.0)

    assert [c["confidence"] for c in reviewed["actor"]["claims"]] == [0.80, 0.90]
    assert reviewed["critic"]["total_claims_verified"] == 2


def test_cost_sums_actor_and_critic_and_survives_unknown_spend():
    actor = actor_result()
    assert _merge_actor_critic(actor, critic_result(actor), 20.0)["total_cost_usd"] == 0.25

    unknown = critic_result(actor)
    unknown.total_cost_usd = None
    assert _merge_actor_critic(actor, unknown, 20.0)["total_cost_usd"] is None


def test_completeness_signals_come_from_the_actor():
    actor = actor_result()
    actor.execution_status = "error_max_turns"
    reviewed = _merge_actor_critic(actor, critic_result(actor), elapsed=20.0)

    assert reviewed["truncated"] is True
    assert reviewed["execution_status"] == "error_max_turns"
