"""A5 Safety Agent: reviews A1-A4 for conflicts or unsafe automatic decisions.

A VETO blocks AUTO TRIAGE (the Coordinator then refers the case). Every trigger has a code and a
plain-language justification. Parameters live in configs/safety_policy.json and are fit on eval
with lesion-grouped cross-fitting (scripts/18_fit_safety.py); none is hand-picked.

Triggers (contract: docs/LEVEL2_AGENTS.md):
  model_disagreement           ensemble members predict different classes (no parameter).
                               On eval, AUTO TRIAGE cases with any disagreement were 71% correct
                               vs 96% overall.
  low_confidence               top-2 margin of the final probabilities < tau_margin.
  lesion_suspicion_vs_benign   A3 suspicion HIGH while the predicted class is benign.
  context_risk_vs_benign       A4 risk HIGH, predicted class benign, and calibrated P(high-risk)
                               at least context_margin x the referral threshold.
  degraded_image_borderline    A1 WARN with calibrated P(high-risk) at least 0.5 x the threshold
                               (CAUTION: the triage policy already lowers the threshold on WARN).
  unreliable_lesion_evidence   A3 could not analyze the lesion (CAUTION only).
  conformal_high_risk_not_excluded
                               the prediction is benign but the 95% conformal prediction set also
                               contains mel, bcc or akiec (dermaguard/conformal.py): malignancy cannot
                               be ruled out at that level.
  epistemic_uncertainty        ensemble mutual information >= tau_mi (dermaguard/uncertainty.py): the
                               models disagree in a graded way, not just on the top class.
  evidence_conflict            Dempster-Shafer conflict K between A2, A3 and A4 >= tau_conflict while the
                               prediction is benign (dermaguard/evidence.py).
  unstable_prediction          the predicted class switches under at least tau_flip of the small,
                               clinically neutral perturbations (dermaguard/robustness.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..io import PROJECT_ROOT
from ..labels import CLASS_NAMES, CLASSES, HIGH_RISK
from ..schemas import SafetyReport

DEFAULT_SAFETY = PROJECT_ROOT / "configs" / "safety_policy.json"


@dataclass
class SafetyPolicy:
    tau_margin: float = 0.0          # 0 disables the low-confidence trigger
    context_margin: float = 0.5      # fraction of the referral threshold for the context trigger
    use_disagreement: bool = True
    use_conformal: bool = True       # needs a fitted configs/conformal.json
    tau_flip: float = 0.0            # min share of perturbations that switch the class; 0 = off
    tau_mi: float = 0.0              # epistemic uncertainty (ensemble mutual information, nats); 0 = off
    tau_conflict: float = 0.0        # Dempster-Shafer conflict K between A2, A3, A4; 0 = off

    @classmethod
    def load(cls, path=DEFAULT_SAFETY) -> "SafetyPolicy":
        p = Path(path)
        return cls(**json.loads(p.read_text())["policy"]) if p.exists() else cls()

    def to_dict(self) -> dict:
        return asdict(self)


class SafetyAgent:
    def __init__(self, triage_policy, policy: Optional[SafetyPolicy] = None):
        self.triage = triage_policy          # dermaguard.triage.TriagePolicy (calibration + threshold)
        self.policy = policy or SafetyPolicy.load()

    def review(self, quality: dict, diagnosis: Optional[dict], members: Optional[list] = None,
               lesion: Optional[dict] = None, context: Optional[dict] = None,
               conformal: Optional[dict] = None, stability: Optional[dict] = None,
               uncertainty: Optional[dict] = None, evidence: Optional[dict] = None) -> SafetyReport:
        image_id = quality.get("image_id", "unknown")
        triggers, why, caution = [], [], []
        if diagnosis is None:  # nothing to automate; the Coordinator re-images
            return SafetyReport(image_id, "OK", False, [], ["No diagnosis to review."]).validate()

        raw = np.array([[diagnosis["probabilities"][c] for c in CLASSES]], dtype=float)
        p = self.triage.calibrated(raw)[0]
        hr_idx = [CLASSES.index(c) for c in CLASSES if c in HIGH_RISK]
        p_high = float(p[hr_idx].sum())
        thr = self.triage.tau_risk * (self.triage.warn_risk_scale if quality.get("status") == "WARN" else 1.0)
        pred = diagnosis["predicted_class"]
        benign = pred not in HIGH_RISK
        top2 = np.sort(raw[0])[-2:]
        margin = float(top2[1] - top2[0])

        if self.policy.use_disagreement and members and len({m["predicted_class"] for m in members}) > 1:
            votes = ", ".join(f"{m['model']} → {m['predicted_class']}" for m in members)
            triggers.append("model_disagreement")
            why.append(f"The diagnosis models disagree ({votes}), so the label is uncertain.")
        if self.policy.tau_margin and margin < self.policy.tau_margin:
            triggers.append("low_confidence")
            why.append(f"Low confidence: the top two classes differ by only {margin:.2f} "
                       f"(veto below {self.policy.tau_margin:.2f}).")
        if lesion and lesion.get("suspicion_level") == "HIGH" and benign:
            triggers.append("lesion_suspicion_vs_benign")
            why.append(f"Lesion analysis finds HIGH visual suspicion (score {lesion.get('suspicion_score'):.2f}) "
                       f"but the model predicts a benign class ({CLASS_NAMES[pred]}).")
        if (context and context.get("risk_indicator") == "HIGH" and benign
                and p_high >= self.policy.context_margin * thr):
            triggers.append("context_risk_vs_benign")
            why.append(f"Patient context indicates HIGH risk while the model predicts {CLASS_NAMES[pred]} "
                       f"with P(malignant or pre-malignant) {p_high:.2f} close to the threshold {thr:.2f}.")
        if self.policy.use_conformal and conformal and benign and conformal.get("contains_high_risk"):
            hr_in = [c for c in conformal["set"] if c in HIGH_RISK]
            triggers.append("conformal_high_risk_not_excluded")
            why.append(f"The {round(100 * conformal['coverage_target'])}% conformal prediction set "
                       f"{{{', '.join(conformal['set'])}}} still contains {', '.join(hr_in)}: "
                       "malignancy cannot be ruled out at that confidence level.")
        if self.policy.tau_mi and uncertainty and uncertainty.get("epistemic", 0) >= self.policy.tau_mi:
            triggers.append("epistemic_uncertainty")
            why.append(f"High epistemic uncertainty: the ensemble's mutual information is "
                       f"{uncertainty['epistemic']:.3f} nats (veto at {self.policy.tau_mi:.3f}); the models "
                       "lack knowledge for this kind of image.")
        if (self.policy.tau_conflict and evidence and benign
                and evidence.get("conflict", 0) >= self.policy.tau_conflict):
            worst = max(evidence.get("pairwise_conflict", {}).items(), key=lambda kv: kv[1], default=("", 0))
            triggers.append("evidence_conflict")
            why.append(f"The agents' evidence conflicts (Dempster-Shafer K = {evidence['conflict']:.2f}, "
                       f"veto at {self.policy.tau_conflict:.2f}; strongest between {worst[0]}): a benign "
                       "prediction is not consistent with the lesion and context evidence.")
        # tau_flip is stored rounded (1/6 -> 0.1667), so compare at the same precision: one switch in six fires
        if self.policy.tau_flip and stability and round(stability.get("flip_rate", 0), 4) >= self.policy.tau_flip:
            triggers.append("unstable_prediction")
            why.append(f"The diagnosis changes under small, neutral image changes "
                       f"({', '.join(stability.get('switched_under') or [])}): the prediction is unstable.")
        if quality.get("status") == "WARN" and p_high >= 0.5 * thr:
            caution.append("degraded_image_borderline")
            why.append(f"Image quality is WARN and P(malignant or pre-malignant) {p_high:.2f} is borderline.")
        if lesion is not None and lesion.get("suspicion_level") == "UNKNOWN":
            caution.append("unreliable_lesion_evidence")
            why.append("Lesion analysis could not assess this image: "
                       + ", ".join(lesion.get("reliability_flags") or ["no reason given"]) + ".")

        if triggers:
            level = "VETO"
        elif caution:
            level = "CAUTION"
        else:
            level = "OK"
            why.append("No conflict between image quality, diagnosis, lesion evidence and context.")
        return SafetyReport(image_id, level, level == "VETO", triggers + caution, why).validate()
