"""Bounded actor -> independent auditor -> optional repair orchestration."""

import asyncio
import copy
import json
import time
from dataclasses import asdict, dataclass, field

from .agent import SequenceAnalysisAgent
from .verification import (
    AuditResult,
    EvidenceAuditor,
    EvidenceLedger,
    VerificationPolicy,
    claim_id,
)


class VerificationRunError(RuntimeError):
    def __init__(self, code, details):
        self.code, self.details = code, details
        super().__init__(code)

    def to_dict(self):
        return {"code": self.code, "details": self.details}


REPAIR_SYSTEM = """You are a scientific correction agent. Repair only the claims flagged by the
independent auditor. Reuse supplied successful evidence. Do not redo the whole analysis.
Use only the allowed number of targeted MCP checks. Return replacements ONLY for flagged claims;
the orchestrator preserves supported claims, so omit them from your response. Correct or qualify
unsupported claims. Include at most two replacements per flagged claim. Tool failures are missing evidence, not biological negatives.
Use only captured evidence and obey the original task and knowledge cutoff. Return the full
replacement claims and their summary in the requested JSON schema. Do not invent citations or probabilities."""


def _cost_sum(*values):
    return sum(values) if all(v is not None for v in values) else None


EVIDENCE_POLICY_NOTE = (
    "\n\nEvidence audit policy: use tools to check material claims. "
    "Cite source IDs actually returned by successful tools. Keep only claims relevant to the task. "
    "If a tool fails, try at most one applicable alternative, then state the evidence gap. "
    "Reflect tool warnings and source ambiguity in relevant claims. "
    "Respect hook feedback and finish within the tool budget."
)


@dataclass
class ActorStage:
    """A finished actor run that one or more reviews can share unchanged."""

    sequence: object
    context: object
    initial: object
    ledger: EvidenceLedger
    policy: VerificationPolicy
    factory: object
    kwargs: dict
    actor_seconds: float
    started: float = field(default_factory=time.monotonic)
    actor_model: str = "claude-sonnet-5-5"
    calibrate: bool = True


def _policy(verification_policy):
    policy = verification_policy or VerificationPolicy()
    if isinstance(policy, dict):
        policy = VerificationPolicy(**policy)
    if not isinstance(policy, VerificationPolicy):
        raise TypeError(
            "verification_policy must be VerificationPolicy or a configuration dict"
        )
    return policy


async def run_efficient_actor_critic(
    sequence,
    context=None,
    actor_model="claude-sonnet-5-5",
    critic_model="claude-haiku-4-5",
    max_turns=12,
    verification_policy=None,
    repair_model=None,
    actor_factory=None,
    auditor=None,
    **actor_kwargs,
):
    """Run the opt-in policy. Factories are internal seams for offline tests.

    Spend limits cover model tokens; SDK dollar limits may overshoot by an in-flight
    request. Unknown spend prevents repair. No model is called from per-tool hooks.
    """
    stage = await run_bounded_actor(
        sequence, context, actor_model=actor_model, max_turns=max_turns,
        verification_policy=verification_policy, actor_factory=actor_factory,
        **actor_kwargs,
    )
    return await review_and_repair(
        stage, critic_model=critic_model, repair_model=repair_model, auditor=auditor
    )


async def run_bounded_actor(
    sequence,
    context=None,
    actor_model="claude-sonnet-5-5",
    max_turns=12,
    verification_policy=None,
    actor_factory=None,
    policy_note=EVIDENCE_POLICY_NOTE,
    **actor_kwargs,
):
    """Run only the actor with its evidence ledger; review it with review_and_repair.

    Separating the stages lets several reviews (e.g. Haiku and Sonnet critics) judge
    the identical actor output and evidence, which is the paired comparison.
    """
    policy = _policy(verification_policy)
    factory = actor_factory or SequenceAnalysisAgent
    started = time.monotonic()
    deadline = started + policy.timeout
    ledger = EvidenceLedger(max_calls=policy.max_tool_calls)
    kwargs = dict(actor_kwargs)
    prompt = kwargs.get("system_prompt")
    if prompt is None:
        from .agent import SYSTEM_PROMPT

        prompt = SYSTEM_PROMPT
    kwargs["system_prompt"] = prompt + policy_note
    # These controls belong to the orchestrator, not to legacy **kwargs.
    for key in ("verification_ledger", "max_budget_usd", "timeout"):
        if key in kwargs:
            raise ValueError(f"Configure {key} through verification_policy")
    # Confidence calibration runs once, on each review's delivered output (review_and_repair).
    # The actor and repair workers stay raw so every review starts from the same scores.
    calibrate = kwargs.pop("calibrate_confidence", True)
    kwargs["calibrate_confidence"] = False
    actor_budget = (policy.max_budget_usd - policy.audit_budget_usd) * 0.75
    async with asyncio.timeout(max(0, deadline - time.monotonic())):
        async with factory(
            model=actor_model,
            max_turns=max_turns,
            max_budget_usd=actor_budget,
            verification_ledger=ledger,
            **kwargs,
        ) as actor:
            initial = await actor.analyze_sequence_async(sequence, context)
    if getattr(initial, "execution_status", "success") != "success":
        raise VerificationRunError(
            "actor_incomplete",
            {
                "status": initial.execution_status,
                "model_cost_usd": initial.total_cost_usd,
            },
        )
    failed = sum(not r["success"] for r in ledger.records)
    if ledger.records and failed > len(ledger.records) / 2:
        raise VerificationRunError(
            "tool_infrastructure_failure",
            {
                "failed_tools": failed,
                "total_tools": len(ledger.records),
                "model_cost_usd": initial.total_cost_usd,
            },
        )
    return ActorStage(
        sequence=sequence, context=context, initial=initial, ledger=ledger,
        policy=policy, factory=factory, kwargs=kwargs,
        actor_seconds=time.monotonic() - started, started=started,
        actor_model=actor_model, calibrate=calibrate,
    )


def _calibrate_delivered(stage, final, delivered, critic_model):
    """Write calibrated scores into the delivered output, after audit verdicts were matched
    on raw scores. A copy is calibrated, so the actor stage stays raw for other reviews."""
    from .confidence_postprocessor import apply_confidence_calibration

    scored = copy.copy(final)
    scored.claims = [copy.copy(c) for c in final.claims]
    scored.confidence_calibration = None
    apply_confidence_calibration(
        scored, model=stage.actor_model, system_prompt=stage.kwargs.get("system_prompt", ""),
        standard_prompt=False, enabled=stage.calibrate, review=critic_model,
    )
    for claim, formatted in zip(scored.claims, delivered["claims"]):
        formatted["confidence"] = claim.confidence
    delivered.update(summary=scored.summary, mean_confidence=scored.mean_confidence,
                     confidence_calibration=scored.confidence_calibration)


async def review_and_repair(
    stage,
    critic_model="claude-haiku-4-5",
    repair_model=None,
    auditor=None,
    audit_budget_usd=None,
):
    """Audit a finished actor stage and repair disputed claims; the stage is not modified.

    Each review gets the time and spend a standalone run would have left after the
    actor, so reviews of one stage do not compete for the deadline. audit_budget_usd
    overrides the policy's audit allowance (a Sonnet critic needs more than Haiku).
    """
    from .api import _format_actor_output, _qc_from_actor_result

    sequence, context, initial = stage.sequence, stage.context, stage.initial
    ledger, policy, factory, kwargs = stage.ledger, stage.policy, stage.factory, stage.kwargs
    auditor = auditor or EvidenceAuditor(critic_model)
    review_started = time.monotonic()
    deadline = review_started + max(0.0, policy.timeout - stage.actor_seconds)
    final = initial
    audit = AuditResult("not_needed")
    repair_cost = 0.0
    repair = {"attempted": False, "accepted": False, "reason": "not_needed"}
    status = "abstained" if not initial.claims else "completed"
    remaining = (
        None
        if initial.total_cost_usd is None
        else policy.max_budget_usd - initial.total_cost_usd
    )
    if initial.claims and remaining is not None and remaining > 0:
        try:
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                audit = await auditor.audit(
                    initial.claims,
                    ledger,
                    context,
                    budget_usd=min(audit_budget_usd or policy.audit_budget_usd, remaining),
                    max_tokens=policy.audit_max_tokens,
                )
        except TimeoutError:
            audit = AuditResult(
                "failed", cost_usd=None, error="Audit deadline exceeded"
            )
        except Exception as exc:
            audit = AuditResult(
                "failed", cost_usd=None, error=f"Audit failed ({type(exc).__name__})"
            )
    elif initial.claims:
        audit = AuditResult("skipped", error="Actor spend unknown or budget exhausted")
    if initial.claims and audit.status != "completed":
        status = "audit_unavailable"
    disputed = [v for v in audit.verdicts if v["status"] != "supported"]
    spent = _cost_sum(initial.total_cost_usd, audit.cost_usd)
    remaining = 0 if spent is None else policy.max_budget_usd - spent
    if disputed:
        status = "needs_review"
        repair["reason"] = (
            "disabled" if not policy.enable_repair else "budget_or_deadline"
        )
    if (
        disputed
        and policy.enable_repair
        and remaining > 0.02
        and time.monotonic() < deadline
    ):
        repair_ledger = EvidenceLedger(
            max_calls=policy.repair_tool_calls,
            records=list(ledger.records),
            _completed=dict(ledger._completed),
        )
        repair_kwargs = dict(kwargs)
        repair_kwargs.update(
            system_prompt=REPAIR_SYSTEM, enable_thinking=False, thinking_budget=0
        )
        repair_context = json.dumps(
            {
                "original_task": context,
                "original": ledger.packet(initial.claims, context),
                "audit": audit.verdicts,
                "replace_only_claim_ids": [v["claim_id"] for v in disputed],
                "requested_follow_up": audit.follow_up,
            },
            ensure_ascii=False,
        )
        if len(repair_context) <= 40000:
            repair["attempted"] = True
            repair_cost = None
            try:
                async with asyncio.timeout(max(0, deadline - time.monotonic())):
                    async with factory(
                        model=repair_model or critic_model,
                        max_turns=policy.repair_max_turns,
                        max_budget_usd=remaining,
                        verification_ledger=repair_ledger,
                        **repair_kwargs,
                    ) as worker:
                        candidate = await worker.analyze_sequence_async(
                            sequence, repair_context
                        )
                repair_cost = candidate.total_cost_usd
                old_supported = [
                    c
                    for i, c in enumerate(initial.claims)
                    if any(
                        v["claim_id"] == claim_id(c, i) and v["status"] == "supported"
                        for v in audit.verdicts
                    )
                ]
                supported_hashes = {c.claim_hash for c in old_supported}
                replacements = [
                    c for c in candidate.claims if c.claim_hash not in supported_hashes
                ]
                disputed_types = {
                    c.claim_type
                    for i, c in enumerate(initial.claims)
                    if any(v["claim_id"] == claim_id(c, i) for v in disputed)
                }
                unchanged = all(
                    any(c.to_dict() == old.to_dict() for old in initial.claims)
                    for c in replacements
                )
                new_records = repair_ledger.records[len(ledger.records) :]
                if (
                    new_records
                    and sum(not r["success"] for r in new_records)
                    > len(new_records) / 2
                ):
                    raise VerificationRunError(
                        "tool_infrastructure_failure",
                        {
                            "phase": "repair",
                            "model_cost_usd": _cost_sum(
                                initial.total_cost_usd, audit.cost_usd, repair_cost
                            ),
                        },
                    )
                if (
                    replacements
                    and len(replacements) <= 2 * len(disputed)
                    and not unchanged
                    and getattr(candidate, "execution_status", "success") == "success"
                    and not repair_ledger.issues(replacements)
                    and all(c.claim_type in disputed_types for c in replacements)
                ):
                    final = copy.copy(candidate)
                    final.claims = old_supported + replacements
                    final.references = [e for c in final.claims for e in c.evidence]
                    final.mean_confidence = sum(
                        c.confidence for c in final.claims
                    ) / len(final.claims)
                    final.total_evidence_sources = len(
                        {(e.source, e.source_id) for e in final.references}
                    )
                    final.summary = "\n".join(c.statement for c in final.claims)
                    repair.update(
                        accepted=True,
                        reason="revised_claims_require_no_missing_source_ids",
                    )
                    status = "revised_not_reaudited"
                else:
                    repair["reason"] = (
                        "Invalid, ungrounded or incomplete revision; retained original with audit flags"
                    )
                    status = "repair_rejected"
                ledger = repair_ledger
            except VerificationRunError:
                raise
            except Exception as exc:
                repair["reason"] = (
                    f"Repair failed ({type(exc).__name__}); retained original with audit flags"
                )
                status = "repair_failed"
            finally:
                ledger = repair_ledger
        else:
            repair["reason"] = "Repair input exceeds limit"
    if final is not initial:
        # A repair may combine original and replacement claims; its copied audit
        # describes the candidate before that merge.
        final.confidence_calibration = None
    delivered = _format_actor_output(final)
    original_verdicts = {v["claim_id"]: v for v in audit.verdicts}
    # Never transfer an audit to a changed claim, or to changed evidence/confidence.
    for index, (c, formatted) in enumerate(zip(final.claims, delivered["claims"])):
        matches = [
            (i, old)
            for i, old in enumerate(initial.claims)
            if old.to_dict() == c.to_dict()
        ]
        verdict = (
            original_verdicts.get(claim_id(matches[0][1], matches[0][0]))
            if len(matches) == 1
            else None
        )
        formatted["claim_id"] = (
            claim_id(matches[0][1], matches[0][0])
            if len(matches) == 1
            else f"r{index + 1}-{c.claim_hash}"
        )
        formatted["verification_status"] = (
            verdict["status"] if verdict else "not_checked"
        )
        formatted["verified"] = bool(verdict and verdict["status"] == "supported")
        formatted["audit_reason"] = (
            verdict["reason"]
            if verdict
            else "No completed audit for this claim version"
        )
        formatted["evidence_count"] = len(c.evidence)
        formatted["evidence_warnings"] = sorted(
            {
                warning
                for record in ledger.claim_records(c)
                for warning in record.get("warnings", [])
            }
        )
    _calibrate_delivered(stage, final, delivered, critic_model)
    total_cost = _cost_sum(initial.total_cost_usd, audit.cost_usd, repair_cost)
    qc = _qc_from_actor_result(final)
    qc.update(
        tool_count_scope="MCP evidence calls across actor and repair",
        total_tools_called=len(ledger.records),
        failed_tools=sum(not r["success"] for r in ledger.records),
        successful_tools=sum(r["success"] for r in ledger.records),
        no_tools_called=not ledger.records,
        no_successful_tools=not any(r["success"] for r in ledger.records),
    )
    original = _format_actor_output(initial)
    for i, (claim, formatted) in enumerate(zip(initial.claims, original["claims"])):
        formatted["claim_id"] = claim_id(claim, i)
    return {
        "actor": original,
        "calibrated": delivered,
        "critic": {
            "verification_status": audit.status,
            "claim_verifications": audit.verdicts,
            "total_cost_usd": audit.cost_usd,
            "usage": audit.usage,
            "error": audit.error,
            "raw_decision": audit.raw_decision,
            "claims_with_concerns": len(disputed),
            "summary": audit.follow_up,
            "total_claims_verified": sum(
                v["status"] == "supported" for v in audit.verdicts
            ),
        },
        "status": status,
        "repair": repair,
        "evidence": ledger.records,
        "qc": qc,
        "total_processing_time": stage.actor_seconds + time.monotonic() - review_started,
        "total_cost_usd": total_cost,
        "cost_breakdown": {
            "actor": initial.total_cost_usd,
            "auditor": audit.cost_usd,
            "repair": repair_cost,
        },
        "budget": {
            "limit_usd": policy.max_budget_usd,
            "cost_known": total_cost is not None,
            "exceeded": (
                None if total_cost is None else total_cost > policy.max_budget_usd
            ),
            "scope": "model tokens; SDK limits may overshoot by one in-flight request",
        },
        "verification_policy": asdict(policy),
    }
