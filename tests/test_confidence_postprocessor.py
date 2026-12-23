"""Default completion-hook regression tests; no API or MCP calls."""
from copy import deepcopy
import json

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

from sequora.agent import SYSTEM_PROMPT, SequenceAnalysisAgent
from sequora.api import _format_actor_output, interpret_sequence_async
from sequora.confidence_postprocessor import apply_confidence_calibration, _load_bundle, study_prompt_sha256
from sequora.schemas.claims import Claim, ClaimType, Evidence, EvidenceType, InterpretationResult


@pytest.fixture(autouse=True)
def compatible_test_artifact(monkeypatch):
    """Exercise the GO-only fallback head (used when no schema-3 artifact is installed) with a
    compatible artifact; the schema-3 path is tested in test_claim_calibration.py."""
    from sequora import confidence_postprocessor as module
    from sequora.small_calibration import SmallConfidenceHead
    monkeypatch.setattr(module, '_load_claim_bundle', lambda: None)
    bundle,_,checksum=_load_bundle();bundle=deepcopy(bundle)
    head=SmallConfidenceHead(mode='family',slope=.8,intercept=-.2,offsets={'variant':.3},families=('ontology','variant','experimental'))
    bundle.update(schema_version=2,reasoning_effort='medium',head=head.to_dict())
    bundle['study_system_prompt_sha256']=study_prompt_sha256(SYSTEM_PROMPT)
    monkeypatch.setattr(module,'_load_bundle',lambda:(bundle,head,checksum))


def claim(statement="Nuclear localization (GO:0005634)", kind=ClaimType.LOCALIZATION, confidence=.8):
    return Claim(kind, statement, confidence, "sequence_analysis_agent", [
        Evidence(EvidenceType.DATABASE_ANNOTATION, "UniProt", "P12345", "Source annotation")])


def result(claims=None):
    claims = claims if claims is not None else [claim()]
    r = InterpretationResult("MPEPTIDE", 8, claims, "Original synthesis", ["sequence_analysis_agent"],
                             1, 0.01, sum(c.confidence for c in claims)/len(claims) if claims else 0.,
                             1., [e for c in claims for e in c.evidence])
    r.model_usage = {"claude-sonnet-4-6": {}}
    r.execution_status = "success"
    return r


def process(r, **kwargs):
    kwargs.setdefault('reasoning_effort','medium')
    return apply_confidence_calibration(r, model="claude-sonnet-4-6", system_prompt=SYSTEM_PROMPT, **kwargs)


def test_prompt_drift_keeps_raw_scores(monkeypatch):
    from sequora import confidence_postprocessor as module
    bundle,head,checksum=_load_bundle();bundle=deepcopy(bundle);bundle['study_system_prompt_sha256']='obsolete'
    monkeypatch.setattr(module,'_load_bundle',lambda:(bundle,head,checksum))
    r=result();process(r)
    assert r.claims[0].confidence==.8
    assert r.confidence_calibration['reason']=='prompt_changed_since_study'


def test_scores_change_but_claims_evidence_and_synthesis_are_preserved():
    r = result([claim(), claim("R24C is pathogenic", ClaimType.PATHOGENICITY, .9)])
    before = deepcopy(r.to_json())
    process(r)
    assert r.confidence_calibration["applied_claims"] == 2
    assert r.mean_confidence == pytest.approx(sum(c.confidence for c in r.claims)/2)
    assert [c.confidence for c in r.claims] != [.8, .9]
    after = r.to_json()
    for old, new in zip(before["claims"], after["claims"]):
        assert {k:v for k,v in old.items() if k != "confidence"} == {k:v for k,v in new.items() if k != "confidence"}
    assert after["summary"] == before["summary"]
    assert after["references"] == before["references"]
    assert [c["raw_confidence"] for c in r.confidence_calibration["claims"]] == [.8, .9]
    assert _format_actor_output(r)["confidence_calibration"] == after["confidence_calibration"]
    json.dumps(after, allow_nan=False)


def test_idempotent_and_parser_stays_raw():
    r = result()
    process(r)
    before = deepcopy(r.to_json())
    process(r)
    assert r.to_json() == before
    parsed, _, _ = SequenceAnalysisAgent._parse_claims_response(None, json.dumps({"claims":[claim().to_dict()]}))
    assert parsed[0].confidence == .8


@pytest.mark.parametrize("statement,kind,reason", [
    ("GO:0005634 and GO:0006355", ClaimType.FUNCTION, "multiple_go_terms"),
    ("GO:9999999", ClaimType.FUNCTION, "unknown_go_term"),
    ("Not localized to GO:0005634", ClaimType.LOCALIZATION, "ambiguous_or_negative_assertion"),
    ("No evidence that R24C is pathogenic", ClaimType.PATHOGENICITY, "ambiguous_or_negative_assertion"),
    ("Pathogenic versus benign remains possible", ClaimType.PATHOGENICITY, "ambiguous_variant_classification"),
    ("A pathogenic variant was used as control", ClaimType.PATHOGENICITY, "ambiguous_variant_classification"),
    ("Contains a zinc finger", ClaimType.DOMAIN, "unsupported_claim_type"),
])
def test_unsupported_claims_keep_their_scores(statement, kind, reason):
    r = result([claim(statement, kind)])
    process(r)
    assert r.claims[0].confidence == .8
    assert r.confidence_calibration["claims"][0]["reason"] == reason


@pytest.mark.parametrize("change,kwargs,reason", [
    ({}, {"enabled":False}, "disabled"),
    ({}, {"task_mode":"qa"}, "lookup_raw_fallback"),
    ({}, {"standard_prompt":False}, "custom_prompt_not_validated"),
    ({"execution_status":"error_max_turns"}, {}, "incomplete_execution"),
    ({"model_usage":None}, {}, "model_usage_unrecorded"),
    ({"model_usage":{"claude-sonnet-4-5":{}}}, {}, "model_not_validated"),
    ({"model_usage":{"claude-sonnet-4-6":{}, "claude-haiku-4-5":{}}}, {}, "model_not_validated"),
])
def test_population_and_explicit_opt_out(change, kwargs, reason):
    r = result()
    for k,v in change.items():
        setattr(r, k, v)
    process(r, **kwargs)
    assert r.claims[0].confidence == .8
    assert r.confidence_calibration["reason"] == reason


def test_empty_result_and_partial_application():
    empty = result([])
    process(empty)
    assert empty.confidence_calibration["reason"] == "no_claims"
    r = result([claim(), claim("Contains a domain", ClaimType.DOMAIN, .7)])
    process(r)
    assert r.confidence_calibration["status"] == "partial"
    assert r.claims[1].confidence == .7
    assert r.mean_confidence == pytest.approx((r.claims[0].confidence+.7)/2)


def test_missing_artifact_returns_raw_with_explicit_reason(monkeypatch):
    import sequora.confidence_postprocessor as module
    def missing():
        raise FileNotFoundError("fixture")
    monkeypatch.setattr(module, "_load_bundle", missing)
    r = result()
    process(r)
    assert r.confidence_calibration["reason"] == "artifact_unavailable"
    assert r.claims[0].confidence == .8


class FakeClient:
    calls = 0

    async def query(self, prompt):
        type(self).calls += 1

    async def receive_response(self):
        yield AssistantMessage([TextBlock(json.dumps({"claims":[claim().to_dict()], "summary":"Synthesis"}))], "claude-sonnet-4-6")
        yield ResultMessage("success", 1, 1, False, 1, "fixture", total_cost_usd=0.,
                            usage={}, model_usage={"claude-sonnet-4-6":{}})


@pytest.fixture
def offline_client(monkeypatch):
    FakeClient.calls = 0
    async def enter(self):
        self._client = FakeClient()
        return self
    async def leave(self, *_):
        self._client = None
    monkeypatch.setattr(SequenceAnalysisAgent, "__aenter__", enter)
    monkeypatch.setattr(SequenceAnalysisAgent, "__aexit__", leave)


@pytest.mark.asyncio
async def test_default_hook_runs_after_synthesis_in_public_async_api(offline_client):
    output = await interpret_sequence_async("MPEPTIDE", model="claude-sonnet-4-6")
    assert output["confidence_calibration"]["status"] == "applied"
    assert output["claims"][0]["confidence"] != .8
    assert output["mean_confidence"] == output["claims"][0]["confidence"]
    assert output["summary"] == "Synthesis"
    assert FakeClient.calls == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_sync_clone_preserves_default_and_opt_out(offline_client, enabled):
    agent = SequenceAnalysisAgent(model="claude-sonnet-4-6", calibrate_confidence=enabled)
    output = agent.analyze_sequence_sync("MPEPTIDE")
    assert (output.claims[0].confidence != .8) == enabled
    assert output.confidence_calibration["enabled"] is enabled
    assert FakeClient.calls == 1


def test_artifact_has_frozen_head_and_go_namespaces():
    bundle, head, checksum = _load_bundle()
    assert len(bundle["head_source_sha256"])==64
    assert bundle["go_namespaces"]["GO:0005634"] == "cellular_component"
    assert bundle["go_namespaces"]["GO:0006355"] == "biological_process"
    if bundle['schema_version']==1:
        assert head.raw_families == ("lookup",)
    else:
        assert bundle['reasoning_effort']=='medium'
        assert bundle['models']==['claude-sonnet-4-6']
        assert 'lookup' not in head.families
        assert head.slope>0
    assert len(checksum) == 64


def test_explicit_summary_scores_stay_consistent_and_original_is_retained():
    c=claim('This protein localizes to the nucleus',confidence=.8)
    c.evidence[0].description='GO:0005634 nucleus annotation'
    r=result([c]);r.summary='Localization prediction. GO_SCORES: {"GO:0005634": 0.8}'
    original=r.summary;process(r)
    scores=json.loads(r.summary.split('GO_SCORES:',1)[1])
    assert scores['GO:0005634']==r.claims[0].confidence
    assert r.confidence_calibration['original_summary']==original


@pytest.mark.parametrize("enabled", [True, False])
def test_unified_preset_api_propagates_calibration(offline_client, monkeypatch, enabled):
    from sequora.api import analyze_sequence
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-key")
    output = analyze_sequence("MPEPTIDE", preset="paper_sonnet_4_6", calibrate_confidence=enabled)
    assert (output["claims"][0]["confidence"] != .8) == enabled
    assert output["confidence_calibration"]["enabled"] is enabled
    assert FakeClient.calls == 1


def test_critic_recommendations_are_not_marked_statistically_calibrated():
    from types import SimpleNamespace
    from sequora.api import _apply_critic_calibration
    r = result()
    process(r)
    critic = SimpleNamespace(verification_status="completed", claim_verifications=[
        SimpleNamespace(claim_id=r.claims[0].claim_hash, recommended_confidence=.6)])
    delivered = _apply_critic_calibration(r, critic)
    assert delivered["claims"][0]["confidence"] == .6
    assert delivered["confidence_calibration"]["reason"] == "critic_scores_not_validated"
