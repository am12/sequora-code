"""Deterministic evidence/claim calibration primitives (research; not auto-loaded).

Every input describes the SAME canonical assertion as the probability returned.
Native scores are not assumed to be probabilities. Scope and target checks belong
to explicit, versioned adapters; no description-text matching is performed here.
"""
from dataclasses import dataclass
import math
from typing import Iterable


def bounded_score(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Expected a numeric score, not a category or bool')
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Score must be finite and in [0,1]')
    return float(value)


def logit(value: float) -> float:
    p = min(1 - 1e-6, max(1e-6, bounded_score(value)))
    return math.log(p) - math.log1p(-p)


@dataclass(frozen=True)
class SourceHead:
    """Two coefficients for one versioned source × biological endpoint."""
    source: str
    endpoint: str
    intercept: float
    slope: float

    def __post_init__(self):
        if not self.source or not self.endpoint:
            raise ValueError('Explicit source and endpoint are required')
        if not all(math.isfinite(v) for v in (self.intercept, self.slope)) or self.slope <= 0:
            raise ValueError('Finite coefficients and a positive slope are required')

    def predict(self, score: float, *, source: str, endpoint: str) -> float:
        if source != self.source or endpoint != self.endpoint:
            raise ValueError('Head scope does not match source and endpoint')
        z = self.intercept + self.slope * logit(score)
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


@dataclass(frozen=True)
class SourceSupport:
    """Probability for an assertion using a specific evidence unit.

    unit_id identifies underlying evidence, not a retrieval/citation occurrence.
    dependence_group merges sources known to share information. These groups are
    a conservative weighting convention, not an assertion of independence.
    """
    target: str
    endpoint: str
    assertion: str
    source: str
    unit_id: str
    dependence_group: str
    probability: float

    def __post_init__(self):
        if not all((self.target, self.endpoint, self.assertion, self.source,
                    self.unit_id, self.dependence_group)):
            raise ValueError('Incomplete evidence provenance')
        bounded_score(self.probability)


def pool_support(supports: Iterable[SourceSupport]) -> dict:
    """Duplicate-invariant equal-group linear pool with auditable contributions.

    The returned pool_score is NOT certified calibrated. An independently fitted
    endpoint-specific aggregate head and validation are needed before deployment.
    Empty, conflicting or mixed-assertion inputs fail explicitly.
    """
    units = {}
    event = None
    for s in supports:
        key = (s.target, s.endpoint, s.assertion)
        if event is not None and key != event:
            raise ValueError('Cannot combine different targets, endpoints or assertions')
        event = key
        if s.unit_id in units and units[s.unit_id] != s:
            raise ValueError('Conflicting duplicate evidence unit')
        units[s.unit_id] = s
    if not units:
        raise ValueError('No calibrated source support; retain original confidence')
    groups = {}
    for s in units.values():
        groups.setdefault(s.dependence_group, []).append(s)
    contributions = []
    for group, members in sorted(groups.items()):
        weight = 1 / (len(groups) * len(members))
        for s in sorted(members, key=lambda x: x.unit_id):
            contributions.append(dict(unit_id=s.unit_id, source=s.source,
                dependence_group=group, probability=s.probability, weight=weight,
                contribution=weight * s.probability))
    return dict(target=event[0], endpoint=event[1], assertion=event[2],
        pool_score=math.fsum(c['contribution'] for c in contributions),
        evidence_units=len(units), dependence_groups=len(groups),
        contributions=contributions)
