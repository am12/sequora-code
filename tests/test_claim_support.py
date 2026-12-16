"""Evidence support is a separate probability event from biological truth."""

import copy
from types import SimpleNamespace

import pytest

from sequora.claim_support import ClaimSupportJudge
from sequora.pairwise import evidence_packet


def example():
    packet = evidence_packet([{"tool": "homology", "success": True, "data": {"query_coverage": 23.1}}],
                             [{"tool": "homology", "success": True, "data": {"query_coverage": 90.0}}])
    packet["claims"] = [{"claim_id": "C1", "candidate": "A", "statement": "The reported coverage is 23.1%.",
                          "gold": "supported", "kind": "hidden_test_label", "source_ref": "A1:/data"}]
    answer = {"assessments": [{"claim_id": "C1", "verdict": "supported", "reason": "The numeric record agrees.",
                                "probabilities": {"supported": .98, "contradicted": .01, "not_established": .01},
                                "evidence_refs": ["A1:/data/query_coverage"]}]}
    return packet, answer


def judge():
    return ClaimSupportJudge(SimpleNamespace(), "test", (3,15))


def test_gold_and_construction_metadata_never_enter_prompt():
    packet, _ = example()
    view = judge().prompt_packet(packet)
    assert set(view["claims"][0]) == {"claim_id", "candidate", "statement"}
    assert "gold" not in view["claims"][0]


def test_valid_claim_is_cited_but_wrong_candidate_is_rejected():
    packet, answer = example()
    result = judge().validate_decision(answer, packet)
    assert '23.1' in result["assessments"][0]["evidence_quotes"][0]["quote"]
    answer["assessments"][0]["evidence_refs"] = ["B1:/data/query_coverage"]
    with pytest.raises(ValueError, match="wrong candidate"):
        judge().validate_decision(answer, packet)


@pytest.mark.parametrize("fault", ["sum", "verdict", "duplicate", "missing", "missing_citation"])
def test_probability_and_completeness_contracts(fault):
    packet, answer = example()
    if fault == "sum": answer["assessments"][0]["probabilities"]["supported"] = .5
    elif fault == "verdict": answer["assessments"][0]["verdict"] = "contradicted"
    elif fault == "duplicate": answer["assessments"] *= 2
    elif fault == "missing": answer["assessments"] = []
    else: answer["assessments"][0]["evidence_refs"] = []
    with pytest.raises(ValueError): judge().validate_decision(answer, packet)


def test_not_established_does_not_require_an_invented_citation():
    packet, answer = example()
    a = answer["assessments"][0]
    a.update(verdict="not_established", probabilities={"supported": .01, "contradicted": .01, "not_established": .98}, evidence_refs=[])
    assert judge().validate_decision(answer, packet)["assessments"][0]["verdict"] == "not_established"
