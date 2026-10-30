"""Structured, machine-readable agent outputs. Every record serializes to plain JSON."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

from . import DISCLAIMER, __version__
from .labels import CLASSES

QUALITY_STATUSES = ("PASS", "WARN", "FAIL", "ERROR")
RELIABILITY = ("reliable", "degraded", "unassessable")
DECISIONS = ("AUTO TRIAGE", "REFER", "RE-IMAGE")


@dataclass
class CheckResult:
    name: str
    value: float                 # primary metric for this check
    warn: float                  # thresholds (direction given by `higher_is_worse`)
    fail: float
    higher_is_worse: bool
    severity: float              # 0 = fine, 1 = at/over fail threshold
    flag: str                    # "ok" | "warn" | "fail"
    extras: dict = field(default_factory=dict)


@dataclass
class QualityReport:
    image_id: str
    status: str
    quality_score: Optional[float]
    checks: dict                 # name -> CheckResult (as dict)
    reasons: list
    elapsed_ms: float
    agent: str = "image_quality"
    version: str = __version__

    def validate(self) -> "QualityReport":
        assert self.status in QUALITY_STATUSES, self.status
        if self.status != "ERROR":
            assert self.quality_score is not None and 0.0 <= self.quality_score <= 1.0
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DiagnosisResult:
    image_id: str
    model: str
    checkpoint_sha256: str
    tta: bool
    predicted_class: str
    confidence: float
    probabilities: dict          # class -> prob, in CLASSES order
    top2: list
    margin: float
    entropy: float
    agent: str = "diagnosis"
    version: str = __version__

    @classmethod
    def from_probs(cls, image_id, probs, model, checkpoint_sha256, tta) -> "DiagnosisResult":
        probs = [float(p) for p in probs]
        assert len(probs) == len(CLASSES)
        order = sorted(range(len(CLASSES)), key=lambda i: -probs[i])
        top, second = order[0], order[1]
        entropy = -sum(p * math.log(p) for p in probs if p > 0)
        return cls(
            image_id=image_id, model=model, checkpoint_sha256=checkpoint_sha256, tta=tta,
            predicted_class=CLASSES[top], confidence=probs[top],
            probabilities={c: probs[i] for i, c in enumerate(CLASSES)},
            top2=[[CLASSES[top], probs[top]], [CLASSES[second], probs[second]]],
            margin=probs[top] - probs[second], entropy=entropy,
        )

    def validate(self) -> "DiagnosisResult":
        assert list(self.probabilities) == CLASSES
        assert abs(sum(self.probabilities.values()) - 1.0) < 1e-3
        assert self.predicted_class in CLASSES
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CaseRecord:
    image_id: str
    quality: dict
    diagnosis: Optional[dict]
    reliability: str
    provisional_decision: Optional[str]
    decision_reasons: list
    ground_truth: Optional[str] = None
    disclaimer: str = DISCLAIMER

    def validate(self) -> "CaseRecord":
        assert self.reliability in RELIABILITY
        assert self.provisional_decision is None or self.provisional_decision in DECISIONS
        return self

    def to_dict(self) -> dict:
        return asdict(self)
