"""Offline behavioral regressions for actor/critic evidence handling."""

import asyncio
import json
from types import SimpleNamespace

from sequora.agent import SequenceAnalysisAgent, ToolUsageTracker
from sequora.api import _apply_critic_calibration, _format_critic_output
from sequora.critic_agent import CriticAgent
from sequora.schemas.claims import Claim, ClaimType, Evidence, EvidenceType
from sequora.ui import UIWrapper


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


import pytest
from sequora.actor_critic import (
    VerificationRunError,
    review_and_repair,
    run_bounded_actor,
    run_efficient_actor_critic,
)
from sequora.verification import (
    AuditResult,
    EvidenceAuditor,
    EvidenceLedger,
    VerificationPolicy,
    claim_id,
    has_identifier,
    normalize_tool_response,
    parse_audit,
)


def ledger_with_evidence(success=True):
    ledger = EvidenceLedger(max_calls=2)
    ledger.pre_tool_use("mcp__test__lookup", {"id": "P12345"}, "call_1")
    ledger.record(
        "mcp__test__lookup",
        "call_1",
        {
            "success": success,
            "data": "P12345: A supported annotation",
        },
    )
    return ledger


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


def test_hook_budget_duplicate_and_source_matching():
    ledger = ledger_with_evidence()
    denied = ledger.pre_tool_use("mcp__test__lookup", {"id": "P12345"}, "duplicate")
    assert denied["permissionDecision"] == "deny"
    assert "reuse" in denied["permissionDecisionReason"]
    assert ledger.attempted == 1
    assert ledger.pre_tool_use("mcp__test__lookup", {"id": "Q12345"}, "new") == {}
    assert (
        ledger.pre_tool_use("mcp__test__lookup", {"id": "X12345"}, "third")[
            "permissionDecision"
        ]
        == "deny"
    )
    assert not has_identifier("XP12345 P123456", "P12345")
    assert has_identifier("sp|P12345| annotation", "P12345")
    assert ledger.issues([supported_claim()]) == {}
    assert ledger.pre_tool_use("Bash", {}, "shell")["permissionDecision"] == "deny"


def test_cutoff_filtered_output_is_the_only_auditor_evidence():
    class Guard:
        async def post_tool_use(self, *args):
            return {
                "updatedMCPToolOutput": {"success": False, "error": "withheld"},
                "additionalContext": "Cutoff restricted",
            }

    agent = SequenceAnalysisAgent(verification_ledger=EvidenceLedger())
    agent.cutoff_guard = Guard()
    result = asyncio.run(
        agent._post_tool_use_hook(
            {
                "tool_name": "mcp__test__lookup",
                "tool_use_id": "x",
                "tool_response": {"data": "POST_CUTOFF P12345"},
            },
            None,
            None,
        )
    )
    assert "POST_CUTOFF" not in json.dumps(agent.verification_ledger.records)
    assert agent.verification_ledger.records[0]["success"] is False
    assert "Cutoff restricted" in result["hookSpecificOutput"]["additionalContext"]
    assert "Tool failed" in result["hookSpecificOutput"]["additionalContext"]


def test_cutoff_exception_blocks_tool():
    class Guard:
        def pre_tool_use(self, *args):
            raise RuntimeError("broken guard")

    agent = SequenceAnalysisAgent(verification_ledger=EvidenceLedger())
    agent.cutoff_guard = Guard()
    result = asyncio.run(
        agent._pre_tool_use_hook({"tool_name": "mcp__test__lookup"}, None, None)
    )
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert agent.verification_ledger.attempted == 0


@pytest.mark.parametrize(
    "mutation", ["omit", "wrong_id", "wrong_evidence", "no_evidence", "duplicate"]
)
def test_invalid_audit_cannot_be_accepted(mutation):
    claims = [supported_claim()]
    payload = verdict_payload(claims)
    if mutation == "omit":
        payload["verdicts"] = []
    elif mutation == "duplicate":
        payload["verdicts"] *= 2
    else:
        payload["verdicts"][0][
            {
                "wrong_id": "claim_id",
                "wrong_evidence": "evidence_ids",
                "no_evidence": "evidence_ids",
            }[mutation]
        ] = {"wrong_id": "wrong", "wrong_evidence": ["e999"], "no_evidence": []}[
            mutation
        ]
    with pytest.raises(ValueError):
        parse_audit(payload, claims, ledger_with_evidence())


def test_audit_rejects_failed_evidence_and_downgrades_missing_source():
    claims = [supported_claim()]
    with pytest.raises(ValueError):
        parse_audit(verdict_payload(claims), claims, ledger_with_evidence(False))
    claims[0].evidence.append(
        Evidence(EvidenceType.DATABASE_ANNOTATION, "UniProt", "Q99999", "Missing")
    )
    result = parse_audit(verdict_payload(claims), claims, ledger_with_evidence())
    assert result.verdicts[0]["status"] == "insufficient_evidence"


@pytest.mark.parametrize(
    "settings",
    [
        {"max_budget_usd": float("nan")},
        {"timeout": 0},
        {"max_tool_calls": -1},
        {"audit_budget_usd": 1},
        {"repair_max_turns": True},
        {"enable_repair": "false"},
    ],
)
def test_invalid_policy_rejected(settings):
    with pytest.raises(ValueError):
        VerificationPolicy(**settings)


class FakeMessages:
    def __init__(self, payload, stop_reason="tool_use", error=False):
        self.calls = 0
        self.payload, self.stop_reason, self.error = payload, stop_reason, error

    async def count_tokens(self, **kwargs):
        return SimpleNamespace(input_tokens=1000)

    async def create(self, **kwargs):
        self.calls += 1
        assert kwargs["tool_choice"]["name"] == "submit_audit"
        assert kwargs["tools"][0]["strict"] is True
        # An injected client keeps its own API version, so no sampling parameter is sent.
        assert "temperature" not in kwargs and "extra_body" not in kwargs
        if self.error:
            raise RuntimeError("request failed")
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[
                SimpleNamespace(
                    type="tool_use", name="submit_audit", input=self.payload
                )
            ],
            usage=SimpleNamespace(
                model_dump=lambda: {"input_tokens": 1000, "output_tokens": 200}
            ),
        )


def test_auditor_reserves_budget_and_fails_closed_on_truncation():
    claims = [supported_claim()]
    messages = FakeMessages(verdict_payload(claims), stop_reason="max_tokens")
    auditor = EvidenceAuditor(client=SimpleNamespace(messages=messages))
    skipped = asyncio.run(
        auditor.audit(claims, ledger_with_evidence(), budget_usd=0.001)
    )
    assert skipped.status == "skipped" and messages.calls == 0
    failed = asyncio.run(auditor.audit(claims, ledger_with_evidence()))
    assert failed.status == "failed" and failed.cost_usd == pytest.approx(0.002)
    assert "stop_reason=max_tokens" in failed.error and failed.usage["output_tokens"] == 200
    messages.error = True
    failed = asyncio.run(auditor.audit(claims, ledger_with_evidence()))
    assert failed.cost_usd is None and messages.calls == 2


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


class ActorFactory:
    """Test-only actor stand-in; production always uses real SDK/MCP calls."""

    def __init__(self, outputs, fail_tools=False):
        self.outputs, self.calls, self.fail_tools = outputs, [], fail_tools

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        output = self.outputs[len(self.calls) - 1]
        fail_tools = self.fail_tools

        class Actor:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def analyze_sequence_async(self, *args):
                ledger = kwargs["verification_ledger"]
                if not ledger.records:
                    ledger.pre_tool_use("mcp__test__lookup", {}, "call_1")
                    ledger.record(
                        "mcp__test__lookup",
                        "call_1",
                        {
                            "success": not fail_tools,
                            "data": "P12345: A supported annotation",
                        },
                    )
                return output

        return Actor()


class FixedAuditor:
    def __init__(self, status="supported", fail=False):
        self.status, self.fail, self.calls = status, fail, 0

    async def audit(self, claims, ledger, *args, **kwargs):
        self.calls += 1
        if self.fail:
            return AuditResult("failed", cost_usd=None)
        result = parse_audit(verdict_payload(claims, self.status), claims, ledger)
        result.cost_usd = 0.002
        return result


def test_supported_claim_uses_one_actor_and_one_cheap_audit():
    factory, auditor = ActorFactory([output_for([supported_claim()])]), FixedAuditor()
    result = asyncio.run(
        run_efficient_actor_critic("AAAA", actor_factory=factory, auditor=auditor)
    )
    assert len(factory.calls) == 1 and auditor.calls == 1
    assert result["calibrated"]["claims"][0]["verified"] is True
    assert result["total_cost_usd"] == pytest.approx(0.102)
    assert result["qc"]["total_tools_called"] == 1
    assert result["repair"]["attempted"] is False


def test_flagged_claim_runs_one_bounded_repair_without_false_verification():
    initial, corrected = supported_claim("Wrong initial statement"), supported_claim()
    factory = ActorFactory([output_for([initial]), output_for([corrected], 0.05)])
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA",
            actor_factory=factory,
            auditor=FixedAuditor("contradicted"),
            repair_model="claude-haiku-4-5-20251001",
        )
    )
    assert result["status"] == "revised_not_reaudited"
    assert len(factory.calls) == 2 and factory.calls[1]["max_turns"] == 4
    assert factory.calls[1]["verification_ledger"].max_calls == 2
    assert factory.calls[1]["model"] == "claude-haiku-4-5-20251001"
    assert factory.calls[1]["max_budget_usd"] == pytest.approx(0.648)
    assert result["total_cost_usd"] == pytest.approx(0.152)
    assert result["calibrated"]["claims"][0]["statement"] == corrected.statement
    assert result["calibrated"]["claims"][0]["verified"] is False


def test_ungrounded_repair_retains_original_and_flags():
    original, bad = supported_claim(), supported_claim("New unsupported statement")
    bad.evidence[0].source_id = "Q99999"
    factory = ActorFactory([output_for([original]), output_for([bad])])
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA", actor_factory=factory, auditor=FixedAuditor("insufficient_evidence")
        )
    )
    assert result["status"] == "repair_rejected"
    assert result["calibrated"]["claims"][0]["statement"] == original.statement
    assert result["calibrated"]["claims"][0]["verified"] is False


def test_unknown_audit_spend_stops_repair_and_remains_unknown():
    factory = ActorFactory([output_for([supported_claim()])])
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA", actor_factory=factory, auditor=FixedAuditor(fail=True)
        )
    )
    assert result["total_cost_usd"] is None and result["budget"]["cost_known"] is False
    assert len(factory.calls) == 1 and result["status"] == "audit_unavailable"


def test_infrastructure_failure_stops_before_auditor():
    auditor = FixedAuditor()
    with pytest.raises(VerificationRunError) as exc:
        asyncio.run(
            run_efficient_actor_critic(
                "AAAA",
                actor_factory=ActorFactory(
                    [output_for([supported_claim()])], fail_tools=True
                ),
                auditor=auditor,
            )
        )
    assert exc.value.to_dict()["code"] == "tool_infrastructure_failure"
    assert auditor.calls == 0


def test_experimental_preset_does_not_claim_free_cost():
    from sequora.presets import get_preset, compare_presets

    ui = UIWrapper()
    assert get_preset("efficient_ac").to_kwargs()["verification_mode"] == "bounded"
    assert get_preset("efficient_ac").estimate_cost()["estimated_cost_usd"] is None
    assert (
        ui.get_preset_details("efficient_ac")["performance"]["estimated_cost_usd"]
        is None
    )
    assert (
        next(p for p in ui.list_presets() if p["key"] == "efficient_ac")[
            "estimated_cost_usd"
        ]
        is None
    )
    assert "unmeasured" in compare_presets()


def test_fabricated_quote_cannot_verify_claim():
    claims = [supported_claim()]
    payload = verdict_payload(claims)
    payload["verdicts"][0]["evidence_quotes"][0][
        "quote"
    ] = "Annotation invented from model memory"
    result = parse_audit(payload, claims, ledger_with_evidence())
    assert result.verdicts[0]["status"] == "insufficient_evidence"
    assert result.verdicts[0]["evidence_quotes"] == []


def test_supported_claim_cannot_be_changed_during_other_claim_repair():
    first, second = supported_claim(), supported_claim("Uncertain second claim")
    changed_first = supported_claim()
    changed_first.confidence = 0.99
    factory = ActorFactory(
        [
            output_for([first, second]),
            output_for([changed_first, supported_claim("Revised second claim")]),
        ]
    )

    class MixedAuditor:
        async def audit(self, claims, ledger, *args, **kwargs):
            payload = verdict_payload(claims)
            payload["verdicts"][1]["status"] = "insufficient_evidence"
            return parse_audit(payload, claims, ledger)

    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA", actor_factory=factory, auditor=MixedAuditor()
        )
    )
    assert result["status"] == "revised_not_reaudited"
    # The repair's 0.99 must not replace the supported claim's own score; the delivered
    # value is that score after the deterministic confidence calibration.
    audit = result["calibrated"]["confidence_calibration"]
    assert audit["claims"][0]["raw_confidence"] == 0.8
    assert result["calibrated"]["claims"][0]["confidence"] == audit["claims"][0]["confidence"]
    assert result["calibrated"]["claims"][0]["verified"] is True


def test_abstention_does_not_pay_for_auditor():
    auditor = FixedAuditor()
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA", actor_factory=ActorFactory([output_for([])]), auditor=auditor
        )
    )
    assert auditor.calls == 0
    assert result["status"] == "abstained"
    assert result["total_cost_usd"] == pytest.approx(0.1)


def test_repair_disabled_preserves_flags():
    factory = ActorFactory([output_for([supported_claim()])])
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA",
            actor_factory=factory,
            auditor=FixedAuditor("insufficient_evidence"),
            verification_policy={"enable_repair": False},
        )
    )
    assert len(factory.calls) == 1
    assert result["status"] == "needs_review"
    assert result["repair"]["reason"] == "disabled"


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


def test_bounded_timeout_covers_audit_and_prevents_repair():
    class SlowAuditor:
        async def audit(self, *args, **kwargs):
            await asyncio.sleep(1)

    factory = ActorFactory([output_for([supported_claim()])])
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA",
            actor_factory=factory,
            auditor=SlowAuditor(),
            verification_policy={"timeout": 0.01},
        )
    )
    assert result["status"] == "audit_unavailable"
    assert len(factory.calls) == 1
    assert result["total_cost_usd"] is None


def test_unknown_actor_spend_skips_auditor():
    auditor = FixedAuditor()
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA",
            actor_factory=ActorFactory([output_for([supported_claim()], cost=None)]),
            auditor=auditor,
        )
    )
    assert auditor.calls == 0
    assert result["total_cost_usd"] is None
    assert result["status"] == "audit_unavailable"


def test_actor_budget_overshoot_is_reported_and_stops_more_spend():
    auditor = FixedAuditor()
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA",
            actor_factory=ActorFactory([output_for([supported_claim()], cost=0.9)]),
            auditor=auditor,
        )
    )
    assert auditor.calls == 0
    assert result["budget"]["exceeded"] is True
    assert result["total_cost_usd"] == pytest.approx(0.9)


def test_original_claim_ids_join_audit_and_delivered_output():
    result = asyncio.run(
        run_efficient_actor_critic(
            "AAAA",
            actor_factory=ActorFactory([output_for([supported_claim()])]),
            auditor=FixedAuditor(),
        )
    )
    assert (
        result["actor"]["claims"][0]["claim_id"]
        == result["critic"]["claim_verifications"][0]["claim_id"]
        == result["calibrated"]["claims"][0]["claim_id"]
    )


def test_equal_homology_hits_feed_species_ambiguity_to_actor_and_auditor():
    ledger = EvidenceLedger()
    data = {
        "success": True,
        "data": {
            "hits": [
                {
                    "scientific_name": name,
                    "hsps": [
                        {
                            "identity_percent": 100,
                            "query_coverage": 100,
                            "bit_score": 314,
                        }
                    ],
                }
                for name in ["Homo sapiens", "Pan paniscus"]
            ]
        },
    }
    output = ledger.record("mcp__test__homology", "tie", data)
    assert "multiple species" in output["additionalContext"]
    assert (
        "species of origin"
        in ledger.packet([supported_claim()])["tool_evidence"][0]["warnings"][0]
    )
    data["data"]["hits"][1]["hsps"][0]["identity_percent"] = 95
    ledger.record("mcp__test__homology", "not_tied", data)
    assert ledger.records[1]["warnings"] == []


def test_two_reviews_share_one_unchanged_actor_stage():
    initial, corrected = supported_claim("Wrong initial statement"), supported_claim()
    factory = ActorFactory([output_for([initial]), output_for([corrected], 0.05)])
    stage = asyncio.run(run_bounded_actor("AAAA", actor_factory=factory))
    records_before = list(stage.ledger.records)
    kept = asyncio.run(review_and_repair(stage, auditor=FixedAuditor("supported")))
    revised = asyncio.run(review_and_repair(
        stage, auditor=FixedAuditor("contradicted"), repair_model="claude-haiku-4-5-20251001"))
    assert len(factory.calls) == 2  # one actor, one repair worker; no second actor
    assert stage.ledger.records == records_before and stage.initial.claims == [initial]
    assert kept["calibrated"]["claims"][0]["statement"] == initial.statement
    assert revised["calibrated"]["claims"][0]["statement"] == corrected.statement
    assert kept["actor"] == revised["actor"]
    # Each review is charged the actor once plus its own audit/repair.
    assert kept["total_cost_usd"] == pytest.approx(0.102)
    assert revised["total_cost_usd"] == pytest.approx(0.152)


def test_standalone_pipeline_equals_actor_stage_plus_review():
    factory = ActorFactory([output_for([supported_claim()])])
    combined = asyncio.run(run_efficient_actor_critic(
        "AAAA", actor_factory=factory, auditor=FixedAuditor()))
    factory = ActorFactory([output_for([supported_claim()])])
    stage = asyncio.run(run_bounded_actor("AAAA", actor_factory=factory))
    staged = asyncio.run(review_and_repair(stage, auditor=FixedAuditor()))
    for key in ["actor", "calibrated", "status", "repair", "cost_breakdown", "total_cost_usd"]:
        assert combined[key] == staged[key], key


def test_own_client_pins_api_version_and_temperature_for_accepting_models(monkeypatch):
    import anthropic
    seen = {}

    class Client:
        def __init__(self, **kwargs):
            seen["init"] = kwargs
            self.messages = FakeMessages(verdict_payload([supported_claim()]))
            original = self.messages.create

            async def create(**kw):
                seen["create"] = kw
                return await original(**{k: v for k, v in kw.items() if k != "extra_body"})
            self.messages.create = create

        async def close(self):
            pass

    monkeypatch.setattr(anthropic, "AsyncAnthropic", Client)
    claims = [supported_claim()]
    for model, pinned in [("claude-haiku-4-5-20251001", True), ("claude-sonnet-4-6", True),
                          ("claude-sonnet-5-5", False)]:
        seen.clear()
        auditor = EvidenceAuditor(model, rates=(1.0, 5.0))
        result = asyncio.run(auditor.audit(claims, ledger_with_evidence()))
        assert result.status == "completed", model
        headers = seen["init"].get("default_headers", {})
        assert (headers.get("anthropic-version") == "2023-06-01") is pinned
        assert (seen["create"].get("extra_body") == {"temperature": 0}) is pinned
