"""Orchestrator: combines the Image Quality and Diagnosis agents into one CaseRecord.

Level 1 rules (docs/PLAN.md section 10, issue #4):
  quality FAIL or ERROR, or no diagnosis -> reliability="unassessable",
      provisional_decision="RE-IMAGE". The diagnosis is still kept on the
      record and still evaluated, so metrics cover every val image.
  quality WARN -> reliability="degraded", provisional_decision=None
  quality PASS -> reliability="reliable", provisional_decision=None

AUTO TRIAGE / REFER stay None in Level 1. triage_policy() below is the
Level 2 stub.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .schemas import CaseRecord, DiagnosisResult, QualityReport


def _quality_dict(quality) -> dict:
    """Accept a QualityReport or its dict form; return a validated dict.
    Dict inputs are rebuilt as a QualityReport and validated, so an invalid
    report (e.g. PASS with quality_score=None) can never slip through."""
    if isinstance(quality, QualityReport):
        return quality.validate().to_dict()
    if isinstance(quality, dict):
        fields = {f for f in QualityReport.__dataclass_fields__}
        return QualityReport(**{k: v for k, v in quality.items() if k in fields}).validate().to_dict()
    raise TypeError(f"quality must be QualityReport or dict, got {type(quality).__name__}")


def _diagnosis_dict(diagnosis) -> Optional[dict]:
    if diagnosis is None:
        return None
    if isinstance(diagnosis, DiagnosisResult):
        return diagnosis.validate().to_dict()
    if isinstance(diagnosis, dict):
        fields = {f for f in DiagnosisResult.__dataclass_fields__}
        return DiagnosisResult(**{k: v for k, v in diagnosis.items() if k in fields}).validate().to_dict()
    raise TypeError(f"diagnosis must be DiagnosisResult, dict or None, got {type(diagnosis).__name__}")


def missing_quality(image_id: str, reason: str = "No quality report was produced for this image") -> dict:
    """An explicit ERROR quality dict, so a missing report is never dropped silently."""
    return QualityReport(
        image_id=image_id, status="ERROR", quality_score=None, checks={},
        reasons=[reason], elapsed_ms=0.0,
    ).validate().to_dict()


def combine(quality, diagnosis, ground_truth: Optional[str] = None, policy=None) -> CaseRecord:
    """Combine one image's agent outputs into a CaseRecord.

    Level 1 (no policy): reliability from the quality status; provisional
    decision is RE-IMAGE for unassessable cases, else None.
    Level 2 (a fitted dermaguard.triage.TriagePolicy passed as `policy`):
    provisional_decision and decision_reasons come from TriagePolicy.decide()
    (RE-IMAGE / REFER / AUTO TRIAGE); reliability still follows Level 1.
    The image_id is taken from the agent outputs (they must agree when both
    are present).
    """
    q = _quality_dict(quality)
    d = _diagnosis_dict(diagnosis)
    if d is not None:
        assert d.get("image_id", q["image_id"]) == q["image_id"], "quality/diagnosis image_id mismatch"
    image_id = q["image_id"]
    status = q["status"]
    reasons = list(q.get("reasons") or [])

    if d is None or status in ("FAIL", "ERROR"):
        reliability, decision = "unassessable", "RE-IMAGE"
        if d is None:
            reasons = reasons + ["No diagnosis result is available for this image."]
    elif status == "WARN":
        reliability, decision = "degraded", None
    else:  # PASS
        reliability, decision = "reliable", None

    if policy is not None:
        decision, reasons, _numbers = policy.decide(q, d)

    return CaseRecord(
        image_id=image_id, quality=q, diagnosis=d, reliability=reliability,
        provisional_decision=decision, decision_reasons=list(reasons),
        ground_truth=ground_truth,
    ).validate()


def triage_policy(quality, diagnosis, policy=None):
    """Level 2 stub (docs/PLAN.md section 14, issue #7).

    Level 2 logic, once a policy has been fitted on val with lesion-grouped
    cross-fitting (scripts/10_fit_triage.py) - no invented clinical thresholds:
      quality FAIL/ERROR or no diagnosis            -> RE-IMAGE
      P(high-risk = mel+bcc+akiec) >= tau_risk
        (a stricter, scaled-down tau when WARN)     -> REFER
      top-2 margin < tau_margin (uncertain)         -> REFER
      otherwise                                     -> AUTO TRIAGE

    In Level 1, with no fitted policy supplied, this returns (None, [], {}):
    no AUTO TRIAGE / REFER decision is made. When a fitted
    dermaguard.triage.TriagePolicy is passed as `policy`, it delegates to
    TriagePolicy.decide() and returns (decision, reasons, numbers).
    """
    if policy is None:
        return None, [], {}
    return policy.decide(_quality_dict(quality), _diagnosis_dict(diagnosis))


def load_quality_jsonl(path) -> dict:
    """Read a val_quality.jsonl (one QualityReport dict per line) -> image_id -> dict."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                assert rec["image_id"] not in out, f"duplicate quality report for {rec['image_id']}"
                out[rec["image_id"]] = _quality_dict(rec)
    return out


def combine_many(image_ids, quality_by_id: dict, diagnosis_by_id: dict,
                 ground_truth_by_id: Optional[dict] = None, policy=None) -> list[CaseRecord]:
    """Combine a whole split, in the given order. Missing quality reports become
    ERROR records and missing diagnoses stay None; nothing is dropped. With a
    fitted `policy`, every record also gets its Level 2 triage decision."""
    ground_truth_by_id = ground_truth_by_id or {}
    records = []
    for image_id in image_ids:
        quality = quality_by_id.get(image_id) or missing_quality(image_id)
        diagnosis = diagnosis_by_id.get(image_id)
        records.append(combine(quality, diagnosis, ground_truth_by_id.get(image_id), policy=policy))
    return records
