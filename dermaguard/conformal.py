"""Split conformal prediction sets for the Diagnosis Agent (Vovk et al.; Angelopoulos & Bates 2021).

Nonconformity score s = 1 - p_true on a calibration set of n labelled images; q = the
ceil((n+1)(1-alpha))/n empirical quantile. The prediction set {c : 1 - p_c <= q} then contains
the true class with probability >= 1 - alpha **on average over images exchangeable with the
calibration data** (marginal coverage; distribution-free, finite-sample). It is not a per-class
or per-patient guarantee, and the hidden set must resemble eval for it to hold.

Use in the system: when the predicted class is benign but the 1-alpha set also contains a
high-risk class (mel, bcc, akiec), the Safety Agent cannot rule out malignancy at that level and
vetoes AUTO TRIAGE. On eval (alpha 0.05, lesion-grouped cross-fitting) coverage was 0.947 and the
mean set size 1.22.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .io import PROJECT_ROOT
from .labels import CLASSES, HIGH_RISK

DEFAULT_CONFORMAL = PROJECT_ROOT / "configs" / "conformal.json"


def fit_qhat(probs: np.ndarray, y: np.ndarray, alpha: float) -> float:
    s = 1.0 - probs[np.arange(len(y)), y]
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def prediction_set(probs, qhat: float) -> list[str]:
    probs = np.asarray(probs, dtype=float)
    return [c for c, p in zip(CLASSES, probs) if 1.0 - p <= qhat]


class ConformalSet:
    def __init__(self, qhat: float, alpha: float):
        self.qhat, self.alpha = qhat, alpha

    @classmethod
    def load(cls, path=DEFAULT_CONFORMAL):
        p = Path(path)
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return cls(d["qhat"], d["alpha"])

    def assess(self, probabilities: dict) -> dict:
        probs = [probabilities[c] for c in CLASSES]
        s = prediction_set(probs, self.qhat)
        return {"alpha": self.alpha, "coverage_target": 1 - self.alpha, "set": s, "size": len(s),
                "contains_high_risk": any(c in HIGH_RISK for c in s)}
