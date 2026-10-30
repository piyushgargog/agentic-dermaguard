"""Level 2 triage policy: combines the Quality and Diagnosis agents into one decision.

  quality FAIL/ERROR (or no diagnosis)          -> RE-IMAGE
  P(high-risk) >= tau_risk (scaled down on WARN) -> REFER
  top-2 margin < tau_margin (uncertain)          -> REFER
  otherwise                                      -> AUTO TRIAGE

P(high-risk) is the temperature-scaled probability mass on labels.HIGH_RISK.
tau_risk is fit on validation data to meet a team-declared sensitivity target
(scripts/10_fit_triage.py). That target is a prototype design choice, not a
clinical standard.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .calibration import apply_temperature
from .io import PROJECT_ROOT
from .labels import CLASS_NAMES, CLASSES, HIGH_RISK

DEFAULT_POLICY = PROJECT_ROOT / "configs" / "triage_policy.json"
HIGH_RISK_IDX = [CLASSES.index(c) for c in CLASSES if c in HIGH_RISK]


@dataclass
class TriagePolicy:
    tau_risk: float
    temperature: float = 1.0
    tau_margin: float = 0.0        # 0 disables the uncertainty rule
    warn_risk_scale: float = 0.5   # tau_risk multiplier when image quality is WARN
    target_sensitivity: Optional[float] = None

    @classmethod
    def load(cls, path=DEFAULT_POLICY) -> "TriagePolicy":
        d = json.loads(Path(path).read_text())["policy"]
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    def calibrated(self, probs: np.ndarray) -> np.ndarray:
        return apply_temperature(np.atleast_2d(probs), self.temperature)

    def decide_arrays(self, status: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Vectorized decisions. status: quality status per row; probs: raw (N, 7) probs
        in CLASSES order, NaN rows where no diagnosis exists."""
        status = np.asarray(status)
        no_dx = np.isnan(probs).any(1)
        p = self.calibrated(np.nan_to_num(probs, nan=1.0 / len(CLASSES)))
        p_high = p[:, HIGH_RISK_IDX].sum(1)
        top2 = np.sort(p, 1)[:, -2:]
        margin = top2[:, 1] - top2[:, 0]
        thr = np.where(status == "WARN", self.tau_risk * self.warn_risk_scale, self.tau_risk)
        out = np.full(len(status), "AUTO TRIAGE", dtype=object)
        out[(p_high >= thr) | (margin < self.tau_margin)] = "REFER"
        out[np.isin(status, ["FAIL", "ERROR"]) | no_dx] = "RE-IMAGE"
        return out

    def decide(self, quality: dict, diagnosis: Optional[dict]) -> tuple[str, list, dict]:
        """Single case. Returns (decision, plain-language reasons, numbers used)."""
        status = quality.get("status", "ERROR")
        q_reasons = quality.get("reasons", [])
        if status in ("FAIL", "ERROR") or diagnosis is None:
            head = ("Image could not be assessed" if status == "ERROR" or diagnosis is None
                    else "Image quality is too poor for a reliable diagnosis")
            return "RE-IMAGE", [f"{head}; please retake the image."] + q_reasons, {"quality_status": status}

        raw = np.array([[diagnosis["probabilities"][c] for c in CLASSES]], dtype=float)
        decision = self.decide_arrays(np.array([status]), raw)[0]
        p = self.calibrated(raw)[0]
        p_high = float(p[HIGH_RISK_IDX].sum())
        order = np.argsort(-p)
        top, second = CLASSES[order[0]], CLASSES[order[1]]
        margin = float(p[order[0]] - p[order[1]])
        thr = self.tau_risk * (self.warn_risk_scale if status == "WARN" else 1.0)
        numbers = {"quality_status": status, "p_high_risk": round(p_high, 4), "threshold": round(thr, 4),
                   "top_class": top, "top_prob": round(float(p[order[0]]), 4), "margin": round(margin, 4),
                   "temperature": self.temperature,
                   # Bayes decision rule: refer iff P >= C_FP / (C_FP + C_FN), so the threshold
                   # implies a missed malignancy costs (1 - tau) / tau unnecessary referrals.
                   "implied_cost_ratio": round((1 - thr) / thr, 2) if thr > 0 else None}

        reasons = []
        if decision == "REFER" and p_high >= thr:
            reasons.append(f"Calibrated probability of a malignant or pre-malignant lesion (melanoma, BCC, AKIEC) is "
                           f"{p_high:.2f}, at or above the referral threshold {thr:.2f}.")
        elif decision == "REFER":
            reasons.append(f"Diagnosis is uncertain (calibrated): {CLASS_NAMES[top]} {p[order[0]]:.2f} vs "
                           f"{CLASS_NAMES[second]} {p[order[1]]:.2f} (margin {margin:.2f} < {self.tau_margin:.2f}).")
        else:
            reasons.append(f"Low risk: most likely {CLASS_NAMES[top]} (calibrated {p[order[0]]:.2f}); probability of a "
                           f"malignant or pre-malignant lesion {p_high:.2f} is below the threshold {thr:.2f}.")
        if status == "WARN":
            reasons.append(f"Image quality is WARN, so the referral threshold is lowered "
                           f"(x{self.warn_risk_scale}): " + "; ".join(q_reasons))
        return decision, reasons, numbers
