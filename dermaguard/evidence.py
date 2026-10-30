"""Evidence concordance engine: Dempster-Shafer fusion of A2, A3 and A4 (Shafer 1976).

Frame of discernment {H = high-risk (mel, bcc, akiec), B = benign}. Each agent gives a basic belief
assignment from its score s in [0, 1] (A2: calibrated P(high-risk); A3: lesion suspicion score;
A4: context risk score), discounted by a reliability r in [0, 1]:

    m({H}) = r·s     m({B}) = r·(1 - s)     m(Θ) = 1 - r      (Θ = "don't know")

r is not hand-picked: it is the source's measured discriminative power on eval, r = 2·AUC - 1
(the Gini coefficient of its score for high-risk vs benign), stored in configs/evidence.json.
A source that is missing or flagged unreliable contributes only m(Θ) = 1, so missing metadata
becomes ignorance instead of invented evidence.

Dempster's rule combines the sources; the **conflict K** = Σ m₁(H)m₂(B) + m₁(B)m₂(H) measures how
strongly they contradict each other (0 = full agreement, near 1 = flat contradiction). The Safety
Agent uses K as a conflict trigger (threshold fit out-of-fold); the report shows belief and
plausibility of H, and the pairwise conflicts that explain *which* agents disagree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .io import PROJECT_ROOT

DEFAULT_EVIDENCE = PROJECT_ROOT / "configs" / "evidence.json"


def bba(score: Optional[float], reliability: float) -> tuple[float, float, float]:
    """(m_H, m_B, m_Theta) for one source; None score -> total ignorance."""
    if score is None or reliability <= 0:
        return 0.0, 0.0, 1.0
    r = min(1.0, reliability)
    s = min(1.0, max(0.0, float(score)))
    return r * s, r * (1 - s), 1 - r


def combine(m1, m2) -> tuple[tuple[float, float, float], float]:
    """Dempster's rule on the binary frame. Returns (combined masses, conflict K)."""
    h1, b1, t1 = m1
    h2, b2, t2 = m2
    k = h1 * b2 + b1 * h2
    if k >= 1.0 - 1e-12:  # total contradiction: Dempster's rule is undefined; report it as such
        return (0.0, 0.0, 1.0), 1.0
    h = (h1 * h2 + h1 * t2 + t1 * h2) / (1 - k)
    b = (b1 * b2 + b1 * t2 + t1 * b2) / (1 - k)
    return (h, b, 1 - h - b), k


class EvidenceFusion:
    def __init__(self, reliability: dict):
        self.r = reliability  # {"A2": r2, "A3": r3, "A4": r4}

    @classmethod
    def load(cls, path=DEFAULT_EVIDENCE) -> Optional["EvidenceFusion"]:
        p = Path(path)
        return cls(json.loads(p.read_text())["reliability"]) if p.exists() else None

    def fuse(self, p_high: Optional[float], lesion: Optional[dict], context: Optional[dict]) -> dict:
        a3 = None if not lesion or lesion.get("suspicion_level") == "UNKNOWN" else lesion.get("suspicion_score")
        a4 = None if not context or context.get("risk_indicator") == "UNKNOWN" else context.get("risk_score")
        sources = {"A2": bba(p_high, self.r.get("A2", 0)), "A3": bba(a3, self.r.get("A3", 0)),
                   "A4": bba(a4, self.r.get("A4", 0))}
        names = list(sources)
        pairwise = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                _, k = combine(sources[names[i]], sources[names[j]])
                pairwise[f"{names[i]}-{names[j]}"] = round(k, 4)
        m, conflict = sources["A2"], 0.0
        for n in names[1:]:
            m, k = combine(m, sources[n])
            conflict = 1 - (1 - conflict) * (1 - k)  # total conflict mass across the sequential steps
        h, b, t = m
        return {"belief_high_risk": round(h, 4), "plausibility_high_risk": round(h + t, 4),
                "belief_benign": round(b, 4), "ignorance": round(t, 4), "conflict": round(conflict, 4),
                "pairwise_conflict": pairwise,
                "sources": {n: {"m_high": round(v[0], 4), "m_benign": round(v[1], 4), "m_unknown": round(v[2], 4)}
                            for n, v in sources.items()},
                "concordance": round(1 - conflict, 4)}
