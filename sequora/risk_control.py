"""One-sided factuality filtering and conformal control of bounded report loss.

Inference is deterministic and uses no ML dependencies. Risk control targets an
expectation over exchangeable calibration and future groups, not a per-report
precision certificate. For nonmonotone losses use a suffix-maximum envelope.
Reference: https://arxiv.org/abs/2208.02814.
"""
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
import math

from .calibration import _probability


def _scope(score_id, scope):
    if any(not isinstance(v, str) or not v.strip() for v in (score_id, scope)):
        raise ValueError("A frozen score identity and scope are required")


def suffix_maximum(values):
    output = [0.0] * len(values)
    maximum = 0.0
    for index in range(len(values)-1, -1, -1):
        maximum = max(maximum, _probability(values[index]))
        output[index] = maximum
    return output


@dataclass(frozen=True)
class FactualityFilter:
    alpha: float
    threshold: float | None
    n_groups: int
    score_id: str
    scope: str

    def __post_init__(self):
        _scope(self.score_id, self.scope)
        if not 0 < _probability(self.alpha) < 1 or type(self.n_groups) is not int or self.n_groups < 1:
            raise ValueError("Valid alpha and positive group count required")
        if self.threshold is not None and (isinstance(self.threshold, bool) or
                not isinstance(self.threshold, (int,float)) or not math.isfinite(self.threshold) or not -1 <= self.threshold <= 1):
            raise ValueError("Invalid factuality threshold")

    @classmethod
    def fit(cls, groups, *, alpha, score_id, scope, fitting_groups=()):
        if not groups or set(groups) & set(fitting_groups):
            raise ValueError("Need disjoint nonempty calibration groups")
        scores = []
        for values in groups.values():
            incorrect = []
            for p, label in values:
                _probability(p)
                if type(label) is not int or label not in (0,1):
                    raise ValueError("Binary correctness labels required")
                if label == 0: incorrect.append(p)
            scores.append(max(incorrect, default=-1.0))
        n = len(scores)
        if not 0 < _probability(alpha) < 1: raise ValueError("Invalid alpha")
        rank = int((Decimal(n+1)*(1-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
        threshold = sorted(scores)[rank-1] if rank <= n else None
        return cls(alpha,threshold,n,score_id,scope)

    def retain(self, probability, *, score_id, scope):
        if (score_id,scope) != (self.score_id,self.scope): raise ValueError("Scope mismatch")
        p = _probability(probability)
        # Strict inequality excludes calibration ties conservatively.
        return self.threshold is not None and p > self.threshold

    def to_dict(self): return asdict(self)


@dataclass(frozen=True)
class RiskController:
    alpha: float
    threshold: float
    n_groups: int
    corrected_empirical_risk: float
    score_id: str
    scope: str
    loss: str = "suffix_envelope_report_fdp"
    guarantee: str = "expected_loss_over_exchangeable_calibration_and_future_groups"

    def __post_init__(self):
        _scope(self.score_id,self.scope)
        if not 0 < _probability(self.alpha) < 1: raise ValueError("Invalid alpha")
        _probability(self.threshold); _probability(self.corrected_empirical_risk)
        if type(self.n_groups) is not int or self.n_groups < 1: raise ValueError("Positive group count required")

    @classmethod
    def fit(cls, group_losses, thresholds, *, alpha, score_id, scope, fitting_groups=()):
        if not group_losses or set(group_losses) & set(fitting_groups):
            raise ValueError("Need disjoint nonempty calibration groups")
        grid = tuple(_probability(t) for t in thresholds)
        if not grid or grid != tuple(sorted(set(grid))) or grid[-1] != 1:
            raise ValueError("Increasing grid must end at the all-abstain threshold 1")
        if not 0 < _probability(alpha) < 1: raise ValueError("Invalid alpha")
        envelopes=[]
        for losses in group_losses.values():
            if len(losses)!=len(grid) or losses[-1]!=0:
                raise ValueError("Loss curves must match the grid and end with zero loss")
            envelopes.append(suffix_maximum(losses))
        n=len(envelopes)
        corrected=[(sum(curve[j] for curve in envelopes)+1)/(n+1) for j in range(len(grid))]
        selected=next((j for j,risk in enumerate(corrected) if risk<=alpha),len(grid)-1)
        # If no finite-sample bound passes, all abstention has known zero loss.
        bound=corrected[selected] if corrected[selected]<=alpha else 0.0
        return cls(alpha,grid[selected],n,bound,score_id,scope)

    def retain(self, probability, *, score_id, scope):
        if (score_id,scope)!=(self.score_id,self.scope): raise ValueError("Scope mismatch")
        return _probability(probability)>self.threshold

    def to_dict(self): return asdict(self)
