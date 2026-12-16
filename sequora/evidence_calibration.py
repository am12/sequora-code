"""Small, explicit evidence-aware confidence head and deterministic GO finalizer.

Fitting lives in the benchmark. Application requires a matching frozen evidence
scope. Raw claims remain intact; the return value is a separate calibrated view.
Only JSON and the Python standard library are required at inference time.
"""
from dataclasses import asdict, dataclass
import math

from .calibration import _probability


def logit(value):
    p = min(1 - 1e-6, max(1e-6, _probability(value)))
    return math.log(p) - math.log1p(-p)


@dataclass(frozen=True)
class EvidenceConfidenceModel:
    scope: str
    features: tuple[str, ...]
    coefficients: tuple[float, ...]
    intercept: float
    schema_version: int = 1

    def __post_init__(self):
        if not isinstance(self.scope, str) or not self.scope.strip() or self.schema_version != 1:
            raise ValueError("Valid evidence scope and schema required")
        if len(self.features) != len(self.coefficients) or len(set(self.features)) != len(self.features):
            raise ValueError("Unique feature names must match coefficients")
        if any(not isinstance(f, str) or not f for f in self.features):
            raise ValueError("Feature names must be nonempty strings")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (*self.coefficients, self.intercept)):
            raise ValueError("Finite model parameters required")

    def score(self, raw_confidence, evidence, *, scope):
        if scope != self.scope:
            raise ValueError("Evidence scope mismatch")
        if set(evidence) != set(self.features):
            raise ValueError("Evidence feature schema mismatch")
        values = [evidence[k] for k in self.features]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Finite evidence features required")
        z = logit(raw_confidence) + self.intercept + sum(c*v for c,v in zip(self.coefficients, values))
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value["features"] = tuple(value["features"])
        value["coefficients"] = tuple(value["coefficients"])
        return cls(**value)


def finalize_report(candidates, model, controller, *, score_id, scope, allow_backoff=False):
    """Select the most specific passing node per fixed claim chain, then dedup.

    Candidate chains must be generated before looking at correctness labels.
    Each candidate has claim_id, term, distance, raw_confidence and evidence.
    The caller must bind score_id to both this model and the chain policy.
    """
    grouped = {}
    for candidate in candidates:
        distance = candidate["distance"]
        if type(distance) is not int or distance < 0:
            raise ValueError("Nonnegative integer chain distance required")
        if not allow_backoff and distance:
            continue
        p = model.score(candidate["raw_confidence"], candidate["evidence"], scope=scope)
        if controller.retain(p, score_id=score_id, scope=scope):
            grouped.setdefault(candidate["claim_id"], []).append((distance, candidate["term"], p, candidate))
    unique = {}
    for chain in grouped.values():
        _, term, probability, candidate = min(chain, key=lambda row: (row[0], row[1]))
        if term not in unique or probability > unique[term]["confidence"]:
            unique[term] = dict(term=term, confidence=probability, raw_confidence=candidate["raw_confidence"],
                                original_claim=candidate["claim_id"], ancestor_steps=candidate["distance"])
    return sorted(unique.values(), key=lambda row: (-row["confidence"], row["term"]))
