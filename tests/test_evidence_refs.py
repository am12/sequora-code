"""Source-pointer resolution keeps quotation generation out of the model."""

import copy
import asyncio
import json
from types import SimpleNamespace

import pytest

from sequora.evidence_refs import ReferencePairCritic, reference_view, source_index, validate_reference_decision, resolve_source_reference
from sequora.pairwise import evidence_packet


def packet():
    return evidence_packet(
        [{"tool": "homology", "success": True, "data": {"title": "HSP70", "identity": 83.1}}],
        [{"tool": "domain", "success": True, "data": {"title": "Kinase", "evalue": 1e-9}}],
    )


def decision(p):
    return {"probability_a": .7, "discriminating_evidence": True,
            "evidence_basis": "functional_prior", "reason": "A weak functional prior.",
            "missing_information": "Expression context", "unsupported_actor_claims": [],
            "evidence_refs": list(source_index(p))}


def test_short_protein_names_get_exact_programmatic_citations():
    p = packet(); result = validate_reference_decision(decision(p), p)
    assert result["final_choice"] == "A"
    for quote in result["evidence_quotes"]:
        source = next(r for r in p["evidence"] if r["evidence_id"] == quote["evidence_id"])
        assert quote["quote"] in source["excerpt"]
    assert "HSP70" in result["evidence_quotes"][0]["quote"]


def test_candidate_attribution_and_failed_sources_still_enforced():
    p = packet(); d = decision(p)
    d["evidence_refs"] = [r for r in d["evidence_refs"] if r.startswith("A")]
    with pytest.raises(ValueError, match="both candidates"):
        validate_reference_decision(d, p)
    d = decision(p); p["evidence"][1]["success"] = False
    with pytest.raises(ValueError, match="failed evidence"):
        validate_reference_decision(d, p)


def test_invented_and_duplicate_references_fail():
    p = packet(); d = decision(p)
    d["evidence_refs"].append("A1:/data/not_a_real_field")
    with pytest.raises(ValueError, match="Unknown"):
        validate_reference_decision(d, p)
    d = decision(p); d["evidence_refs"] *= 2
    with pytest.raises(ValueError, match="unique"):
        validate_reference_decision(d, p)


def test_view_preserves_entire_source_data_and_input_is_immutable():
    p = packet(); before = copy.deepcopy(p)
    view = reference_view(p)
    assert p == before
    for r, original in zip(view["evidence"], p["evidence"]):
        assert r["data"] == json.loads(original["excerpt"])["data"]
        assert r["candidate"] == original["candidate"]


def test_large_evidence_splits_into_bounded_verbatim_fragments():
    data = {"hits": [{"title": "Protein domain " + str(i), "description": "x"*200} for i in range(10)]}
    p = evidence_packet([{"tool": "homology", "success": True, "data": data}], [])
    index = source_index(p)
    assert len(index) == 10
    assert all(8 <= len(r["quote"]) <= 900 for r in index.values())
    assert len({r["path"] for r in index.values()}) == 10
    assert all(r["quote"] in p["evidence"][0]["excerpt"] for r in index.values())


def test_reference_model_contract_and_invalid_payload_retention():
    p = packet(); submitted = decision(p); requests = []

    class Messages:
        async def count_tokens(self, **kwargs):
            return SimpleNamespace(input_tokens=100)

        async def create(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(stop_reason="tool_use",
                                   usage=SimpleNamespace(model_dump=lambda: {"input_tokens": 100, "output_tokens": 100}),
                                   content=[SimpleNamespace(type="tool_use", name="submit_pair_assessment", input=submitted)])

    critic = ReferencePairCritic(SimpleNamespace(messages=Messages()), "test", (3,15))
    result = asyncio.run(critic.assess(p, budget_usd=.1))
    assert result.status == "completed"
    assert "evidence_refs" in requests[0]["tools"][0]["input_schema"]["required"]
    assert "citable_refs" in requests[0]["messages"][0]["content"]
    assert result.decision["evidence_quotes"]
    submitted["evidence_refs"] = ["invented"]
    result = asyncio.run(critic.assess(p, budget_usd=.1))
    assert result.status == "failed"
    assert result.cost_usd > 0
    assert result.submitted_decision["evidence_refs"] == ["invented"]
    assert result.decision == {}


def test_real_child_path_need_not_be_one_of_suggested_chunks():
    p = evidence_packet([{"tool": "domain", "success": True, "data": {"hits": [{"name": "Kinase", "evalue": 1e-9}]}}], [])
    ref = "A1:/data/hits/0"
    assert ref not in source_index(p)
    resolved = resolve_source_reference(ref, p)
    assert resolved["value"]["name"] == "Kinase"
    assert resolved["quote"] in p["evidence"][0]["excerpt"]


@pytest.mark.parametrize("path", ["/data/hits/-1", "/data/hits/00", "/data/hits/9", "/tool", "/data/no~2such"])
def test_pointer_does_not_accept_nonexistent_or_ambiguous_locations(path):
    p = evidence_packet([{"tool": "domain", "success": True, "data": {"hits": [{"name": "Kinase"}]}}], [])
    with pytest.raises(ValueError):
        resolve_source_reference("A1:"+path, p)
