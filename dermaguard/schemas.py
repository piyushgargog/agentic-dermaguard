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


# ---------------------------------------------------------------------------
# Level 2: the four new agents (contract in docs/LEVEL2_AGENTS.md).
# ---------------------------------------------------------------------------

SUSPICION_LEVELS = ("LOW", "MODERATE", "HIGH", "UNKNOWN")
RISK_LEVELS = ("LOW", "ELEVATED", "HIGH", "UNKNOWN")
SAFETY_LEVELS = ("OK", "CAUTION", "VETO")
# Exact decision codes the organizers' CSV expects (internal DECISIONS use spaces/hyphens).
CSV_DECISION = {"AUTO TRIAGE": "AUTO_TRIAGE", "REFER": "REFER", "RE-IMAGE": "RE_IMAGE"}


@dataclass
class LesionReport:
    """A3 Lesion Analysis Agent: hand-crafted visual cues (ABCD-style) from the image."""
    image_id: str
    features: dict              # e.g. asymmetry, border_irregularity, color_variation, n_colors, area_frac
    suspicion_score: Optional[float]   # 0 = benign-looking, 1 = highly suspicious; None if unreliable
    suspicion_level: str        # SUSPICION_LEVELS
    reliability_flags: list     # e.g. "segmentation_failed", "lesion_touches_border", "hair_occlusion"
    reasons: list               # plain-language evidence
    agent: str = "lesion_analysis"
    version: str = __version__

    def validate(self) -> "LesionReport":
        assert self.suspicion_level in SUSPICION_LEVELS, self.suspicion_level
        assert self.suspicion_score is None or 0.0 <= self.suspicion_score <= 1.0
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ContextReport:
    """A4 Reasoning / Context Agent: age, sex and lesion location; missing fields flagged."""
    image_id: str
    age: Optional[float]
    sex: Optional[str]
    localization: Optional[str]
    missing_fields: list        # subset of ["age", "sex", "localization"]
    risk_score: Optional[float] # prior P(high-risk class | context) estimated on TRAIN only
    risk_indicator: str         # RISK_LEVELS
    evidence: list              # plain-language context evidence
    agent: str = "context"
    version: str = __version__

    def validate(self) -> "ContextReport":
        assert self.risk_indicator in RISK_LEVELS, self.risk_indicator
        assert self.risk_score is None or 0.0 <= self.risk_score <= 1.0
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SafetyReport:
    """A5 Safety Agent: looks for conflicts or unsafe automatic decisions across A1-A4."""
    image_id: str
    level: str                  # SAFETY_LEVELS; VETO blocks AUTO TRIAGE
    veto: bool
    triggers: list              # machine-readable trigger codes, e.g. "lesion_suspicion_vs_benign_prediction"
    justification: list         # plain-language explanation per trigger
    agent: str = "safety"
    version: str = __version__

    def validate(self) -> "SafetyReport":
        assert self.level in SAFETY_LEVELS, self.level
        assert self.veto == (self.level == "VETO")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FinalDecision:
    """A6 Coordinator Agent: final label, triage decision and a traceable rationale."""
    image_id: str
    prediction: str             # one of CLASSES (always present when a diagnosis exists)
    decision: str               # DECISIONS
    rationale: list             # ordered, plain-language steps of the decision policy
    trace: dict                 # which rule fired and the agent outputs it used
    agent: str = "coordinator"
    version: str = __version__

    def validate(self) -> "FinalDecision":
        assert self.decision in DECISIONS, self.decision
        assert self.prediction in CLASSES, self.prediction
        return self

    def csv_row(self) -> dict:
        return {"image_id": self.image_id, "prediction": self.prediction,
                "decision": CSV_DECISION[self.decision]}

    def to_dict(self) -> dict:
        return asdict(self)
