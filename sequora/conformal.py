"""Dependency-free split conformal sets for binary correctness, grouped by report.

The score model must be frozen before calibration. Coverage requires exchangeable
groups and applies to the declared label definition, not to biological truth or
precision among selected claims. See https://arxiv.org/abs/2107.07511.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
from typing import Optional

from .calibration import _probability


def nonconformity(probability, label):
    p = _probability(probability)
    if type(label) is not int or label not in (0, 1):
        raise ValueError("Correctness label must be integer zero or one")
    return 1 - p if label else p


@dataclass(frozen=True)
class GroupedConformalCalibrator:
    alpha: float
    threshold: Optional[float]  # None is the infinite, vacuous threshold in JSON.
    n_groups: int
    score_id: str
    scope: str
    unit: str = "report"
    schema_version: int = 1

    def __post_init__(self):
        if not 0 < _probability(self.alpha) < 1:
            raise ValueError("alpha must be strictly between zero and one")
        if type(self.n_groups) is not int or self.n_groups < 1:
            raise ValueError("At least one calibration group is required")
        if self.threshold is not None:
            _probability(self.threshold)
        if any(not isinstance(v, str) or not v.strip()
               for v in (self.score_id, self.scope, self.unit)):
            raise ValueError("Score identity, scope and group unit are required")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported conformal artifact schema")
        # Decimal avoids 1-alpha rounding changing the rank at exact boundaries.
        if self.rank > self.n_groups and self.threshold is not None:
            raise ValueError("Insufficient groups require a vacuous threshold")

    @property
    def rank(self):
        return int((Decimal(self.n_groups + 1) * (1 - Decimal(str(self.alpha))))
                   .to_integral_value(rounding=ROUND_CEILING))

    @classmethod
    def fit(cls, groups, *, alpha, score_id, scope, fitted_groups=(), unit="report"):
        """groups maps unique IDs to sequences of (probability, binary label).

        Each group contributes its maximum score, including zero for an empty
        eligible report. Explicit fitting IDs allow callers to reject leakage.
        """
        if not isinstance(groups, dict) or not groups:
            raise ValueError("Calibration groups must be a nonempty mapping")
        if any(not isinstance(g, str) or not g for g in groups):
            raise ValueError("Nonempty group IDs are required")
        if set(groups) & set(fitted_groups):
            raise ValueError("Fitting and conformal groups overlap")
        scores = sorted(max((nonconformity(p, y) for p, y in values), default=0.0)
                        for values in groups.values())
        draft = cls(alpha, None, len(scores), score_id, scope, unit)
        threshold = scores[draft.rank - 1] if draft.rank <= len(scores) else None
        return cls(alpha, threshold, len(scores), score_id, scope, unit)

    def prediction_set(self, probability, *, score_id, scope):
        if (score_id, scope) != (self.score_id, self.scope):
            raise ValueError("Conformal score identity or scope mismatch")
        p = _probability(probability)
        if self.threshold is None:
            return (0, 1)
        return tuple(y for y in (0, 1) if nonconformity(p, y) <= self.threshold)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError("Conformal artifact must be an object")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise ValueError("Malformed conformal artifact") from exc
