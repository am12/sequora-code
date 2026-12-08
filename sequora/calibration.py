"""Explicit, task-scoped post-hoc confidence mapping with no inference dependencies.

The target is correctness of a fixed prediction, not a new class prediction.
Artifacts remain opt-in: fitting and evaluation live in the calibration benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Optional


def _probability(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Confidence must be a finite number in [0, 1]")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Confidence must be a finite number in [0, 1]")
    return value


@dataclass(frozen=True)
class ConfidenceCalibrator:
    """A JSON-serializable mapping, scoped to task, model and evidence policy.

    Supply the same scope at application time; a mismatch raises ValueError.
    Store the return value separately from raw confidence. This class neither
    rewrites claims nor changes model/tool selection. ``validated=False`` means
    the artifact is exploratory, not approved for automatic deployment.
    """

    task: str
    model: str
    score_definition: str
    evidence_policy: str
    method: str = "logit_shift"
    scale: float = 1.0
    offset: float = 0.0
    constant: Optional[float] = None
    n_groups: int = 0
    n_rows: int = 0
    validated: bool = False
    schema_version: int = 1

    def __post_init__(self):
        for value in (
            self.task,
            self.model,
            self.score_definition,
            self.evidence_policy,
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("A nonempty calibration scope is required")
        if self.schema_version != 1 or self.method not in {
            "raw",
            "prior",
            "temperature",
            "logit_shift",
        }:
            raise ValueError("Unsupported calibration artifact")
        if (
            any(
                isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                for v in (self.scale, self.offset)
            )
            or self.scale < 0
        ):
            raise ValueError(
                "Calibration parameters must be finite; scale must be nonnegative"
            )
        if self.method == "prior":
            _probability(self.constant)
        elif self.constant is not None:
            raise ValueError("Only a prior mapping may contain a constant")
        if self.method == "raw" and (self.scale != 1 or self.offset != 0):
            raise ValueError("Raw mapping must be the identity")
        if self.method == "logit_shift" and self.scale != 1:
            raise ValueError("Logit shift must have unit scale")
        if self.method == "temperature" and (self.offset != 0 or self.scale <= 0):
            raise ValueError(
                "Temperature mapping requires positive scale and zero offset"
            )
        if any(type(v) is not int or v < 0 for v in (self.n_rows, self.n_groups)):
            raise ValueError("Training counts must be nonnegative integers")
        if self.n_groups > self.n_rows or type(self.validated) is not bool:
            raise ValueError("Invalid training metadata")

    def calibrate(
        self,
        confidence: float,
        *,
        task: str,
        model: str,
        score_definition: str,
        evidence_policy: str,
    ) -> float:
        if (task, model, score_definition, evidence_policy) != (
            self.task,
            self.model,
            self.score_definition,
            self.evidence_policy,
        ):
            raise ValueError(
                "Calibration scope mismatch; fit or validate a matching scheme"
            )
        p = _probability(confidence)
        if self.method == "raw":
            return p
        if self.method == "prior":
            return float(self.constant)
        p = min(1 - 1e-6, max(1e-6, p))
        z = self.scale * (math.log(p) - math.log1p(-p)) + self.offset
        if z >= 0:
            return 1 / (1 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1 + ez)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "ConfidenceCalibrator":
        # JSON only: no executable pickle deserialization.
        if not isinstance(payload, dict):
            raise ValueError("Calibration artifact must be an object")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise ValueError("Malformed calibration artifact") from exc
