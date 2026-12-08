"""Forecasts and functional evidence have distinct claims and attribution."""

import copy
from types import SimpleNamespace

import pytest

from sequora.direct_forecast import DirectForecastCritic
from sequora.pairwise import evidence_packet


def example():
    packet = evidence_packet(
        [{"tool": "homology", "success": True, "data": {"title": "Chaperone family"}}],
        [{"tool": "homology", "success": True, "data": {"title": "Kinase family"}}],
    )
    payload = {"probability_a": .58, "discriminating_evidence": True,
               "evidence_basis": "functional_prior", "reason": "A weak relative prior favors A.",
               "missing_information": "An expression assay", "unsupported_actor_claims": [],
               "candidate_claims": [
                   {"candidate": c, "level": "family", "statement": name,
                    "limitation": "Function does not establish transcript regulation.",
                    "evidence_refs": [c+"1:/data"]}
                   for c,name in (("A", "Chaperone family"), ("B", "Kinase family"))]}
    return packet, payload


def judge():
    return DirectForecastCritic(SimpleNamespace(), "test", (3,15))


def test_weak_forecast_survives_without_a_strong_claim():
    packet, payload = example()
    result = judge().validate_decision(payload, packet)
    assert result["probability_a"] == .58
    assert result["status"] == "abstained"
    assert len(result["candidate_claims"]) == 2
    assert all(c["level"] == "family" for c in result["candidate_claims"])


def test_each_functional_claim_must_cite_its_own_candidate():
    packet, payload = example()
    payload["candidate_claims"][0]["evidence_refs"] = ["B1:/data"]
    with pytest.raises(ValueError, match="wrong candidate"):
        judge().validate_decision(payload, packet)


def test_verbosity_is_a_style_warning_not_lost_scientific_data():
    packet, payload = example()
    payload["candidate_claims"][0]["limitation"] = "Evidence remains limited. "*30
    result = judge().validate_decision(payload, packet)
    assert result["probability_a"] == .58
    assert "A_limitation_exceeds_requested_length" in result["style_warnings"]


@pytest.mark.parametrize("change", ["duplicate", "no_citation", "invalid_level", "empty_statement"])
def test_incomplete_or_overstated_claim_contracts_rejected(change):
    packet, payload = example()
    if change == "duplicate":
        payload["candidate_claims"][1] = copy.deepcopy(payload["candidate_claims"][0])
    elif change == "no_citation":
        payload["candidate_claims"][0]["evidence_refs"] = []
    elif change == "invalid_level":
        payload["candidate_claims"][0]["level"] = "experimentally_proven_function"
    else:
        payload["candidate_claims"][0]["statement"] = ""
    with pytest.raises(ValueError):
        judge().validate_decision(payload, packet)
