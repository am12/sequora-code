"""Default, zero-call confidence reassignment after synthesis.

When the schema-3 general calibrator (data/claim_calibration.json.gz) is installed, every
claim is mapped by claim kind, evidence classes obtained, actor model and review mode, under
the artifact's applicability policy; otherwise the older GO-only head applies. Neither
establishes calibration for task types absent from its training data. The original scores
and every applicability decision are kept in the result's audit record.
"""
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json
import logging
import re

from .claim_calibration import ClaimCalibrator, claim_features, evidence_profile, model_family, review_mode
from .general_calibration import GeneralCalibrationHead
from .small_calibration import SmallConfidenceHead,go_claim_bindings

logger = logging.getLogger(__name__)

# The calibration study ran while Sequora was still called GenEx, and the system prompt
# it recorded differs from today's only in that name. The comparison maps the name back,
# so any other change to the prompt still turns calibration off.
_NAME_DURING_STUDY = ("Sequora", "GenEx")


def study_prompt_sha256(system_prompt):
    """SHA-256 of ``system_prompt`` as the calibration study would have recorded it."""
    return hashlib.sha256(system_prompt.replace(*_NAME_DURING_STUDY).encode()).hexdigest()


@lru_cache(maxsize=1)
def _load_bundle():
    raw = files("sequora").joinpath("data/confidence_calibration.json.gz").read_bytes()
    bundle = json.loads(gzip.decompress(raw))
    if bundle["schema_version"] == 2:
        return bundle, SmallConfidenceHead.from_dict(bundle["head"]), hashlib.sha256(raw).hexdigest()
    if bundle["schema_version"] != 1:
        raise ValueError("Unsupported confidence artifact schema")
    head = GeneralCalibrationHead.from_dict(bundle["head"])
    if head.mode != "context":
        raise ValueError("Default postprocessor requires a context head")
    return bundle, head, hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def _load_claim_bundle():
    """The schema-3 general claim calibrator, or None when it is not installed."""
    path = files("sequora").joinpath("data/claim_calibration.json.gz")
    try:
        raw = path.read_bytes()
    except (FileNotFoundError, OSError):
        return None
    bundle = json.loads(gzip.decompress(raw))
    if bundle.get("schema_version") != 3:
        raise ValueError("Unsupported claim calibrator schema")
    return bundle, ClaimCalibrator.from_dict(bundle["head"]), hashlib.sha256(raw).hexdigest()


def _apply_general(result, loaded, *, model, system_prompt, task_mode, standard_prompt, reasoning_effort, review):
    """Schema-3 path: every claim, any preset; raw confidence kept wherever the policy says so."""
    bundle, head, checksum = loaded
    original = [claim.confidence for claim in result.claims]
    usage = getattr(result, "model_usage", None)
    actual = sorted(usage) if isinstance(usage, dict) else []
    mode = review_mode(review)
    audit = dict(schema_version=3, enabled=True, status="skipped", method="general_claim_calibrator",
                 artifact_id=bundle["artifact_id"], artifact_sha256=checksum, scope=bundle.get("scope"),
                 original_mean_confidence=result.mean_confidence, model=model, actual_models=actual,
                 review=mode, task_mode=task_mode, standard_prompt=standard_prompt,
                 reasoning_effort=reasoning_effort,
                 prompt_sha256=hashlib.sha256(system_prompt.encode()).hexdigest(), claims=[])
    reason = None
    if getattr(result, "execution_status", None) != "success":
        reason = "incomplete_execution"
    elif review is None and actual and model_family(model) not in {model_family(m) for m in actual}:
        # Reviewed outputs carry the actor model by contract; a repair worker's usage differs.
        reason = "model_usage_mismatch"
    profile = evidence_profile(result.tool_calls)
    audit["evidence_classes"] = profile["classes"]
    audit["tool_failure_rate"] = profile["failure_rate"]
    updated = []
    for index, (claim, raw) in enumerate(zip(result.claims, original)):
        features = claim_features(claim, profile=profile, model=model, review=mode,
                                  go_namespaces=bundle["go_namespaces"])
        value, why = (raw, reason) if reason else head.apply(raw, features)
        updated.append(value)
        audit["claims"].append(dict(index=index, claim_id=claim.claim_hash, raw_confidence=raw, confidence=value,
                                    kind=features["kind"], agent_kind=features["agent_kind"],
                                    status="applied" if why is None else "skipped", reason=why))
    applied = sum(c["status"] == "applied" for c in audit["claims"])
    audit.update(applied_claims=applied, skipped_claims=len(original) - applied,
                 status=("applied" if applied == len(original) else "partial") if applied else "skipped",
                 reason=reason or ("no_claims" if not original else None))
    for claim, value in zip(result.claims, updated):
        claim.confidence = value
    if applied:
        result.mean_confidence = sum(updated) / len(updated)
        _sync_summary(result, updated, audit)
    result.confidence_calibration = audit
    return result


def _sync_summary(result, updated, audit):
    """Keep explicit machine-readable summary scores consistent; prose is never edited."""
    original_summary = result.summary
    bindings = go_claim_bindings([c.to_dict() for c in result.claims], result.summary)
    markers = list(re.finditer(r'\bGO_SCORES:\s*', result.summary))
    if bindings and len(markers) == 1:
        start = markers[0].end()
        try:
            scores, end = json.JSONDecoder().raw_decode(result.summary[start:])
            if isinstance(scores, dict):
                for i, term in bindings.items():
                    if term in scores:
                        scores[term] = updated[i]
                result.summary = result.summary[:start] + json.dumps(scores, sort_keys=True) + result.summary[start + end:]
        except ValueError:
            pass
    if len(result.claims) == 1 and audit["claims"][0]["status"] == "applied":
        result.summary = re.sub(r'(?m)^(\s*CONFIDENCE:\s*)[01](?:\.\d+)?\s*$',
                                lambda m: m[1] + format(updated[0], '.8g'), result.summary)
    if result.summary != original_summary:
        audit["original_summary"] = original_summary


def _claim_scope(claim, namespaces, *, experimental=False, go_term=None):
    """Conservative structural adapter; never infer a GO aspect from claim type."""
    statement = claim.statement
    kind = claim.claim_type.value
    terms = {go_term} if go_term else set(re.findall(r"\bGO:\d{7}\b", statement))
    leading = re.split(r'(?<=[.!?])\s+|;',statement,maxsplit=1)[0]
    if kind == "pathogenicity":
        terms=set()  # GO IDs in a pathogenicity explanation are not GO predictions.
        direct=list(re.finditer(r'(?:^\s*CLASSIFICATION:\s*|\bis(?: classified as| predicted to be| predicted)?\s+)(?:likely\s+)?(pathogenic|benign)\b',leading,re.I))
        if len(direct)==1 and not re.search(r'\b(?:not|no evidence|cannot|uncertain|unclear|if|whether|VUS)\b',leading[:direct[0].start()],re.I):
            return "variant",direct[0][1].lower(),None
    if experimental and kind == "function":
        labels = re.findall(r"\bCLASSIFICATION:\s*(FUNCTIONAL|IMPAIRED)\b", statement, re.I)
        if len(labels)==1 and re.match(r"^\s*CLASSIFICATION:",statement,re.I):
            return "experimental",labels[0].lower(),None
    if re.search(r"\b(?:not|no evidence|no GO:|unlikely|cannot|insufficient|VUS)\b", leading, re.I):
        return None, None, "ambiguous_or_negative_assertion"
    if terms:
        if len(terms) != 1:
            return None, None, "multiple_go_terms"
        term = next(iter(terms))
        if term not in namespaces:
            return None, None, "unknown_go_term"
        return "ontology", namespaces[term], None
    if kind == "pathogenicity":
        labels = set(re.findall(r"\b(pathogenic|benign)\b", statement.lower()))
        if len(labels) == 1:
            label = next(iter(labels))
            # A mention in prose is insufficient: require an affirmative classification.
            if re.search(r"(?:^\s*|\b(?:is|classified as|classification:|predicted to be|predicted)\s+)(?:likely\s+)?" + label + r"\b", statement, re.I):
                return "variant", label, None
        return None, None, "ambiguous_variant_classification"
    if experimental and kind == "function":
        labels = re.findall(r"\bCLASSIFICATION:\s*(FUNCTIONAL|IMPAIRED)\b", statement, re.I)
        if len(labels) == 1:
            return "experimental", labels[0].lower(), None
    return None, None, "unsupported_claim_type"


def apply_confidence_calibration(result, *, model, system_prompt, task_mode="analysis", enabled=True,
                                 standard_prompt=True, reasoning_effort=None, review=None):
    """Rewrite only claim scores and their mean, retaining a serialized audit.

    Repeated application to the same completed result is a no-op. Call this
    before returning the result, never inside the parser or a tool callback.
    review: critic model id when the result is an actor-critic delivered output.
    With the schema-3 artifact, unsupported claim kinds and unvalidated models keep
    raw scores; with the GO-only head, custom-prompt scores also stay raw.
    """
    if result.confidence_calibration is not None:
        return result
    if enabled:
        try:
            loaded = _load_claim_bundle()
        except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Claim calibrator unavailable (%s); trying the GO-only head", type(exc).__name__)
            loaded = None
        if loaded is not None:
            return _apply_general(result, loaded, model=model, system_prompt=system_prompt, task_mode=task_mode,
                                  standard_prompt=standard_prompt, reasoning_effort=reasoning_effort, review=review)
    original = [claim.confidence for claim in result.claims]
    audit = dict(schema_version=1, enabled=enabled, status="skipped", method="task_context",
                 original_mean_confidence=result.mean_confidence, model=model,
                 prompt_sha256=hashlib.sha256(system_prompt.encode()).hexdigest(), claims=[])
    reason = None
    if not enabled:
        reason = "disabled"
    elif getattr(result, "execution_status", None) != "success":
        reason = "incomplete_execution"
    elif not standard_prompt:
        reason = "custom_prompt_not_validated"
    elif task_mode == "qa":
        reason = "lookup_raw_fallback"
    usage = getattr(result, "model_usage", None)
    actual_models = sorted(usage) if isinstance(usage, dict) else []
    audit["actual_models"] = actual_models
    bundle = head = None
    if reason is None:
        try:
            bundle, head, checksum = _load_bundle()
            audit.update(artifact_id=bundle["artifact_id"], artifact_sha256=checksum,
                         validation=bundle["validation"],
                         prompt_matches_study=study_prompt_sha256(system_prompt) == bundle["study_system_prompt_sha256"])
            if bundle["schema_version"] == 2:
                audit.update(schema_version=2,method="small_monotone_logistic",reasoning_effort=reasoning_effort)
            if not actual_models:
                reason = "model_usage_unrecorded"
            elif len(actual_models) != 1 or actual_models[0] not in bundle["models"]:
                reason = "model_not_validated"
            elif not audit["prompt_matches_study"]:
                reason = "prompt_changed_since_study"
            elif bundle["schema_version"] == 2 and reasoning_effort != bundle["reasoning_effort"]:
                reason = "reasoning_effort_not_validated"
        except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Confidence artifact unavailable (%s); retaining raw scores", type(exc).__name__)
            reason = "artifact_unavailable"
    bindings=go_claim_bindings([c.to_dict() for c in result.claims],result.summary) if bundle and bundle['schema_version']==2 else {}
    updated = []
    for index, (claim, raw) in enumerate(zip(result.claims, original)):
        family = subtype = None
        claim_reason = reason
        calibrated = raw
        if claim_reason is None:
            family, subtype, claim_reason = _claim_scope(claim, bundle["go_namespaces"], experimental=bundle["schema_version"] == 2,go_term=bindings.get(index))
            if family is not None:
                if isinstance(head, SmallConfidenceHead):
                    if family not in head.families:
                        claim_reason = "insufficient_calibration_support"
                    else:
                        calibrated = head.calibrate(raw, family)
                else:
                    calibrated = head.calibrate(raw, family=family, subtype=subtype, evidence={}, scope=head.scope)
        updated.append(calibrated)
        audit["claims"].append(dict(index=index, claim_id=claim.claim_hash, raw_confidence=raw,
                                    confidence=calibrated, family=family, subtype=subtype,
                                    go_term=bindings.get(index),
                                    status="applied" if claim_reason is None else "skipped",
                                    reason=claim_reason))
    applied = sum(c["status"] == "applied" for c in audit["claims"])
    audit.update(applied_claims=applied, skipped_claims=len(original)-applied,
                 status=("applied" if applied == len(original) else "partial") if applied else "skipped",
                 reason=reason or ("no_claims" if not original else None))
    # Commit only after every calculation succeeds; no partially rewritten result.
    for claim, value in zip(result.claims, updated):
        claim.confidence = value
    if applied:
        result.mean_confidence = sum(updated) / len(updated)
    if applied and bundle['schema_version']==2:
        # Synchronize only explicit machine-readable summary scores, never prose.
        original_summary=result.summary
        markers=list(re.finditer(r'\bGO_SCORES:\s*',result.summary))
        if len(markers)==1:
            start=markers[0].end()
            try:
                scores,end=json.JSONDecoder().raw_decode(result.summary[start:])
                if isinstance(scores,dict):
                    for i,term in bindings.items():
                        if term in scores:scores[term]=updated[i]
                    result.summary=result.summary[:start]+json.dumps(scores,sort_keys=True)+result.summary[start+end:]
            except ValueError:pass
        if len(result.claims)==1 and audit['claims'][0]['family'] in ('variant','experimental'):
            result.summary=re.sub(r'(?m)^(\s*CONFIDENCE:\s*)[01](?:\.\d+)?\s*$',
                lambda m:m[1]+format(updated[0],'.8g'),result.summary)
        if result.summary!=original_summary:audit['original_summary']=original_summary
    result.confidence_calibration = audit
    return result
