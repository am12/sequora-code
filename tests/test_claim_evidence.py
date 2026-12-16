"""Offline regression tests for evidence-backed structured claim output."""
import json

import pytest

from sequora.agent import SequenceAnalysisAgent
from sequora.schemas.claims import Claim, ClaimType, ConsensusClaim, Evidence, EvidenceType


def supported_claim():
    return Claim(ClaimType.FUNCTION, "A supported annotation", 0.8, "test", [
        Evidence(EvidenceType.DATABASE_ANNOTATION, "UniProt", "P04637", "Reviewed annotation")
    ])


@pytest.mark.parametrize("evidence", [[], None, [{}]])
def test_claim_requires_evidence_objects(evidence):
    with pytest.raises(ValueError):
        Claim(ClaimType.FUNCTION, "Unsupported annotation", 0.8, "test", evidence)


@pytest.mark.parametrize("field,value", [("source", ""), ("source_id", ""), ("description", " ")])
def test_evidence_requires_source_identifier_and_description(field, value):
    values = dict(evidence_type=EvidenceType.LITERATURE, source="PubMed", source_id="12345", description="Supporting study")
    values[field] = value
    with pytest.raises(ValueError):
        Evidence(**values)


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf")])
def test_claim_rejects_invalid_confidence(confidence):
    valid = supported_claim()
    with pytest.raises(ValueError):
        Claim(valid.claim_type, valid.statement, confidence, valid.agent_id, valid.evidence)


def test_mutation_cannot_serialize_an_unsupported_claim():
    claim = supported_claim()
    claim.evidence.clear()
    with pytest.raises(ValueError):
        claim.to_dict()


def test_consensus_requires_evidence():
    with pytest.raises(ValueError):
        ConsensusClaim(ClaimType.FUNCTION, "Unsupported consensus", 0.8, ["test"], 1.0, [], [])


def test_parser_preserves_supported_claims_and_discards_invalid_siblings():
    valid = supported_claim().to_dict()
    unsupported = dict(valid, statement="Unsupported", evidence=[])
    malformed = dict(valid, statement="Malformed", evidence=[{"evidence_type": "NOT_A_TYPE"}])
    missing_source = dict(valid, statement="Missing source", evidence=[{"description": "No identifier"}])
    null_evidence = dict(valid, statement="Null evidence", evidence=None)
    bad_confidence = dict(valid, statement="Invalid confidence", confidence=1.5)
    response = json.dumps({"claims": [unsupported, malformed, valid, missing_source, null_evidence, bad_confidence, None], "summary": "Annotation", "mean_confidence": 0.99})
    claims, summary, confidence = SequenceAnalysisAgent._parse_claims_response(None, response)
    assert len(claims) == 1
    assert claims[0].statement == valid["statement"]
    assert claims[0].evidence[0].evidence_type == EvidenceType.DATABASE_ANNOTATION
    assert confidence == 0.8
    assert summary == "Annotation"


def test_parser_returns_no_claims_when_all_evidence_is_invalid():
    claims, _, confidence = SequenceAnalysisAgent._parse_claims_response(None, json.dumps({"claims": [{"claim_type": "FUNCTION", "evidence": []}]}))
    assert claims == []
    assert confidence == 0.0


def test_parser_preserves_serialized_evidence_type():
    claim = supported_claim().to_dict()
    claim["evidence"][0]["type"] = "literature"
    claims, _, _ = SequenceAnalysisAgent._parse_claims_response(None, json.dumps({"claims": [claim]}))
    assert claims[0].evidence[0].evidence_type == EvidenceType.LITERATURE
