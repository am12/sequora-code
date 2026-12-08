"""Runtime claim calibrator (artifact schema 3): features, policy and monotone map."""
import math
import re
from pathlib import Path

import pytest

from sequora.claim_calibration import (CLASS_NAMES, NOT_EVIDENCE, TOOL_CLASS, ClaimCalibrator, claim_features,
                                         claim_kind, evidence_profile, model_family, review_mode, tool_class)

SERVERS = Path(__file__).resolve().parents[1] / "sequora_mcp/servers"
NS = {"GO:0003674": "molecular_function", "GO:0005515": "molecular_function", "GO:0008150": "biological_process",
      "GO:0005634": "cellular_component"}


def registered_tools():
    names = set()
    for path in SERVERS.glob("*_server*.py"):
        text = path.read_text()
        names.update(re.findall(r"@mcp\.tool\(\)\s*\n\s*(?:async\s+)?def\s+(\w+)", text))
    return names


def test_every_registered_tool_has_one_evidence_class():
    tools = registered_tools()
    assert len(tools) >= 70
    missing = sorted(t for t in tools if t not in TOOL_CLASS and t not in NOT_EVIDENCE)
    assert not missing, missing
    assert set(TOOL_CLASS.values()) <= set(CLASS_NAMES)


def test_unknown_and_builtin_tools():
    assert tool_class("ToolSearch") is None and tool_class("Read") is None
    assert tool_class("brand_new_tool") == "other"
    assert tool_class("predict_missense_pathogenicity") == "predictor"


def test_profile_counts_only_successful_evidence_and_failure_rate():
    calls = [dict(tool="mcp__sequence-search__mmseqs_protein", success=False),
             dict(tool="mcp__protein-analysis__search_uniprot", success=True),
             dict(tool="Read", success=True)]
    p = evidence_profile(calls)
    assert p["classes"] == ["database_lookup"] and p["attempted"] == 2 and p["failure_rate"] == 0.5
    none = evidence_profile([dict(tool="ToolSearch", success=True)])
    assert none["classes"] == [] and none["failure_rate"] == 0.0


def test_go_namespace_decides_kind_but_not_for_variant_claims():
    assert claim_kind(dict(claim_type="binding_site", statement="binds X (GO:0005515)"), NS)[0] == "function"
    assert claim_kind(dict(claim_type="function", statement="GO_TERMS: GO:0005515, GO:0003674"), NS)[0] == "function"
    assert claim_kind(dict(claim_type="process", statement="GO:0005515 and GO:0005634"), NS)[0] == "process"
    assert claim_kind(dict(claim_type="pathogenicity", statement="CLASSIFICATION: BENIGN; GO:0005634"), NS)[0] == "pathogenicity"
    assert claim_kind(dict(claim_type="function", statement="GO:9999999"), NS)[0] == "function"


def test_model_and_review_normalization():
    assert model_family("claude-haiku-4-5-20251001") == "claude-haiku-4-5"
    assert model_family(None) == "unknown"
    assert review_mode(None) == "none" and review_mode("claude-sonnet-4-6") == "critic:sonnet"


def features(kind="function", model="claude-sonnet-4-6", review="none", calls=()):
    return claim_features(dict(claim_type=kind, statement="x", evidence=[dict(source="UniProt", source_id="P1")]),
                          profile=evidence_profile(list(calls)), model=model, review=review)


def calibrator(**kw):
    base = dict(intercept=-0.5, slope=0.8, offsets={"kind:function": 0.2, "ev:none": -0.3},
                slope_terms={"kind:function": -0.1}, supported=dict(kind=["function"], model=["claude-sonnet-4-6"],
                                                                      review=["none"]))
    base.update(kw)
    return ClaimCalibrator(**base)


def test_identity_map_and_monotonicity():
    identity = ClaimCalibrator(intercept=0.0, slope=1.0, supported=dict(kind=["function"], model=["claude-sonnet-4-6"]))
    f = features()
    for p in (0.01, 0.3, 0.5, 0.9):
        assert identity.calibrate(p, dict(f, x={})) == pytest.approx(p, abs=1e-12)
    c = calibrator()
    values = [c.calibrate(p, f) for p in (0.0, 0.2, 0.5, 0.8, 0.95, 1.0)]
    assert all(b > a for a, b in zip(values, values[1:]))
    assert all(0 < v < 1 for v in values)


def test_policy_keeps_raw_for_unsupported_kind_model_and_optionally_review():
    c = calibrator()
    assert c.apply(0.9, features(kind="interaction")) == (0.9, "claim_kind_not_supported")
    assert c.apply(0.9, features(model="claude-opus-9"))[1] == "model_not_validated"
    assert c.apply(0.9, features(review="critic:sonnet"))[1] is None
    strict = calibrator(allow_unseen_reviews=False)
    assert strict.apply(0.9, features(review="critic:sonnet")) == (0.9, "review_mode_not_validated")
    q, why = c.apply(0.9, features())
    assert why is None and q != 0.9


def test_validation_and_round_trip():
    with pytest.raises(ValueError):
        calibrator(slope=0.0)
    with pytest.raises(ValueError):
        calibrator(offsets={"kind:x": math.nan})
    with pytest.raises(ValueError):
        calibrator(slope_terms={"ev:none": 0.1})
    with pytest.raises(ValueError):
        calibrator().calibrate(1.5, features())
    c = calibrator()
    assert ClaimCalibrator.from_dict(c.to_dict()) == c


# ---------------------------------------------------------------- postprocessor integration

import asyncio
import gzip
import json

from sequora.confidence_postprocessor import _load_claim_bundle, apply_confidence_calibration
from sequora.schemas.claims import (Claim, ClaimType, Evidence, EvidenceType, InterpretationResult,
                                      ToolCall)


def agent_result(claims, model="claude-sonnet-4-6", tools=(("mcp__protein-analysis__search_uniprot", True),),
                 summary="Synthesis"):
    r = InterpretationResult("MPEPTIDE", 8, claims, summary, ["sequence_analysis_agent"], 1, 0.01,
                             sum(c.confidence for c in claims) / len(claims) if claims else 0.0, 1.0,
                             [e for c in claims for e in c.evidence])
    r.tool_calls = [ToolCall(name, {}, ok, "") for name, ok in tools]
    r.model_usage = {model: {}}
    r.execution_status = "success"
    return r


def make_claim(statement, kind, confidence):
    return Claim(kind, statement, confidence, "sequence_analysis_agent",
                 [Evidence(EvidenceType.DATABASE_ANNOTATION, "UniProt", "P12345", "annotation")])


def run(r, **kw):
    kw.setdefault("model", "claude-sonnet-4-6")
    return apply_confidence_calibration(r, system_prompt="any prompt", **kw)


def test_installed_artifact_scope_and_provenance():
    bundle, head, checksum = _load_claim_bundle()
    assert bundle["schema_version"] == 3 and len(checksum) == 64
    assert head.supported["model"] == ["claude-sonnet-4-6"]          # Amendment 1: Haiku stays raw
    assert "gene_identity" not in head.supported["kind"]              # protocol rule 2 (QA harm)
    assert {"function", "process", "localization", "pathogenicity"} <= set(head.supported["kind"])
    assert head.allow_unseen_models is False and head.slope > 0
    assert bundle["go_namespaces"]["GO:0005634"] == "cellular_component"
    assert bundle["amendments"][0]["id"] == 1 and len(bundle["protocol_sha256"]) == 64


def test_every_supported_claim_is_mapped_and_others_keep_raw_scores():
    claims = [make_claim("Nucleus (GO:0005634)", ClaimType.FUNCTION, 0.9),
              make_claim("CLASSIFICATION: PATHOGENIC", ClaimType.PATHOGENICITY, 0.9),
              make_claim("This is human TP53 (P04637)", ClaimType.GENE_IDENTITY, 0.95),
              make_claim("Contains a zinc finger", ClaimType.DOMAIN, 0.7)]
    r = run(agent_result(claims))
    audit = r.confidence_calibration
    assert audit["schema_version"] == 3 and audit["status"] == "partial" and audit["review"] == "none"
    kinds = [c["kind"] for c in audit["claims"]]
    assert kinds[0] == "localization"                                  # GO namespace beats agent label
    assert [c["status"] for c in audit["claims"]] == ["applied", "applied", "skipped", "skipped"]
    assert r.claims[2].confidence == 0.95 and r.claims[3].confidence == 0.7
    assert r.claims[0].confidence != 0.9 and r.claims[1].confidence != 0.9
    assert r.mean_confidence == pytest.approx(sum(c.confidence for c in r.claims) / 4)
    assert [c["raw_confidence"] for c in audit["claims"]] == [0.9, 0.9, 0.95, 0.7]


def test_haiku_incomplete_runs_and_mismatched_usage_keep_raw():
    claim = lambda: [make_claim("Nucleus (GO:0005634)", ClaimType.LOCALIZATION, 0.9)]
    haiku = run(agent_result(claim(), model="claude-haiku-4-5-20251001"), model="claude-haiku-4-5-20251001")
    assert haiku.claims[0].confidence == 0.9 and haiku.confidence_calibration["claims"][0]["reason"] == "model_not_validated"
    failed = agent_result(claim()); failed.execution_status = "max_turns"
    assert run(failed).confidence_calibration["reason"] == "incomplete_execution"
    other = agent_result(claim(), model="claude-opus-9")
    assert run(other).confidence_calibration["reason"] == "model_usage_mismatch"


def test_idempotent_disabled_and_single_answer_summary_synchronized():
    r = agent_result([make_claim("CLASSIFICATION: BENIGN", ClaimType.PATHOGENICITY, 0.85)],
                     summary="CLASSIFICATION: BENIGN\nCONFIDENCE: 0.85")
    run(r)
    once = r.claims[0].confidence
    run(r)
    assert r.claims[0].confidence == once
    assert f"CONFIDENCE: {format(once, '.8g')}" in r.summary
    assert r.confidence_calibration["original_summary"].endswith("0.85")
    off = run(agent_result([make_claim("CLASSIFICATION: BENIGN", ClaimType.PATHOGENICITY, 0.85)]), enabled=False)
    assert off.claims[0].confidence == 0.85 and off.confidence_calibration["reason"] == "disabled"


def test_review_mode_changes_the_map_but_not_monotonicity():
    def score(p, review):
        return run(agent_result([make_claim("Nucleus (GO:0005634)", ClaimType.LOCALIZATION, p)]),
                   review=review).claims[0].confidence
    for review in (None, "claude-haiku-4-5-20251001", "claude-sonnet-4-6"):
        values = [score(p, review) for p in (0.3, 0.6, 0.9)]
        assert values == sorted(values)
    assert score(0.9, None) != score(0.9, "claude-haiku-4-5-20251001")
