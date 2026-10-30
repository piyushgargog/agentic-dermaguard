"""Uncertainty decomposition for the ensemble (Depeweg et al. 2018; Lakshminarayanan et al. 2017).

For M ensemble members with class distributions p_m and mean p̄:
  total      H[p̄]                     how uncertain the averaged prediction is
  aleatoric  (1/M) Σ_m H[p_m]          uncertainty every member shares: the image itself is ambiguous
  epistemic  H[p̄] - (1/M) Σ_m H[p_m]  = mutual information I(y; m): the members disagree, so the
                                       models lack knowledge for this kind of image
All in nats; epistemic >= 0 by Jensen's inequality.

On eval (B0 + ConvNeXt-T + B3, TTA), epistemic MI separated wrong from right predictions with
AUROC 0.849 (mean 0.163 vs 0.046), versus 0.746 for the binary "members disagree" rule. Used as a
veto, though, its fitted threshold missed the AUTO TRIAGE accuracy target out-of-fold (0.9685 vs
0.97), while the top-2 margin generalized (0.9795), so the Safety Agent vetoes on the margin and
the report shows the epistemic / aleatoric split as an explanation. The tau_mi trigger remains
available (configs/safety_policy.json, default off).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0)
    return -(p * np.log(p)).sum(-1)


def decompose(member_probs) -> dict:
    """member_probs: (M, C) array-like of per-model probabilities for one image."""
    P = np.asarray(member_probs, dtype=float)
    total = float(_entropy(P.mean(0)))
    aleatoric = float(_entropy(P).mean())
    return {"total": round(total, 4), "aleatoric": round(aleatoric, 4),
            "epistemic": round(max(0.0, total - aleatoric), 4), "n_models": int(P.shape[0])}


def decompose_batch(M: np.ndarray) -> dict:
    """M: (n_models, n_images, C). Vectorized version for evaluation scripts."""
    total = _entropy(M.mean(0))
    aleatoric = _entropy(M).mean(0)
    return {"total": total, "aleatoric": aleatoric, "epistemic": np.maximum(0.0, total - aleatoric)}
