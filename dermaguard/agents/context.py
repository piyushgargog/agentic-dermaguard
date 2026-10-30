"""A4 Reasoning / Context Agent (Level 2, issue #54; contract in
docs/LEVEL2_AGENTS.md).

Reads the case metadata - age, sex, localization - and estimates a
contextual prior: P(high-risk class | age band, site), where high-risk is
{mel, bcc, akiec}. The prior comes from the TRAIN split only, fitted by
scripts/16_fit_context_prior.py into configs/context_prior.json. The agent
never learns from eval or hidden data, and never changes a prediction: its
output feeds the A5 safety review (trigger: context HIGH vs a benign
prediction) and the A6 coordinator's rationale.

Missing-data rules (never impute silently):
  "unknown", "" and NaN count as missing and are listed in missing_fields.
  In the train split that is sex "unknown" x43, localization "unknown"
  x182 and age NaN in 0.6% of rows. A missing field simply drops out of
  the prior lookup (fallback chain below); it is never filled with a
  guessed value. If all three fields are missing the report is UNKNOWN
  with risk_score None.

Prior and parameters (all fit on train, all stored in the prior file):
  Age bands: [0,30) [30,45) [45,60) [60,75) [75,inf) - five bands wide
    enough that most (band, site) cells hold enough cases to estimate.
  Smoothing: Laplace-style shrinkage toward the marginal with
    alpha = 20 pseudo-cases: score = (hr + alpha * marginal) / (n + alpha),
    applied identically to the (band, site) cells and to the band-only and
    site-only fallback tables.
  Fallback chain: (band, site) -> band only -> site only -> marginal.
  Risk cut-offs: percentiles of the train risk_score distribution -
    LOW below p50, ELEVATED from p50 to p85, HIGH at or above p85.
"""

import json
import math
from pathlib import Path
from typing import Optional

from ..schemas import ContextReport

PRIOR_PATH = Path(__file__).resolve().parents[2] / "configs" / "context_prior.json"

AGE_BANDS = [(0, 30), (30, 45), (45, 60), (60, 75), (75, float("inf"))]
ALPHA = 20.0
_MISSING_STRINGS = {"", "unknown", "nan", "none"}


def age_band(age: float) -> int:
    for i, (lo, hi) in enumerate(AGE_BANDS):
        if lo <= age < hi:
            return i
    return len(AGE_BANDS) - 1


def band_label(idx: int) -> str:
    lo, hi = AGE_BANDS[idx]
    return f"{int(lo)}+" if hi == float("inf") else f"{int(lo)}-{int(hi) - 1}"


def _clean_str(value) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().lower()
    return None if s in _MISSING_STRINGS else s


def _clean_age(value) -> Optional[float]:
    if value is None:
        return None
    try:
        age = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(age) or age < 0:
        return None
    return age


def score_with_tables(prior: dict, band: int | None, site: str | None):
    """The fallback chain over a prior dict: (band, site) -> band -> site ->
    marginal. Returns (score, cell_or_None, matched_on)."""
    if band is not None and site is not None:
        cell = prior["cells"].get(f"{band}|{site}")
        if cell:
            return cell["score"], cell, "age band and site"
    if band is not None:
        cell = prior["by_band"].get(str(band))
        if cell:
            return cell["score"], cell, "age band"
    if site is not None:
        cell = prior["by_site"].get(site)
        if cell:
            return cell["score"], cell, "site"
    return prior["marginal"], None, "overall"


class ContextAgent:
    """Assessable with no arguments (loads configs/context_prior.json),
    which is how dermaguard.pipeline.SixAgentSystem wires it in."""

    def __init__(self, prior_path=None, prior: dict | None = None):
        if prior is None:
            path = Path(prior_path) if prior_path else PRIOR_PATH
            prior = json.loads(path.read_text(encoding="utf-8"))
        self.prior = prior
        self.marginal = float(prior["marginal"])
        self.cells = prior["cells"]            # "band|site" -> {n, high_risk, score}
        self.by_band = prior["by_band"]        # "band" -> {...}
        self.by_site = prior["by_site"]        # "site" -> {...}
        self.cut_low, self.cut_high = prior["cutoffs"]["p50"], prior["cutoffs"]["p85"]

    def _score(self, band: int | None, site: str | None):
        return score_with_tables(self.prior, band, site)

    def assess(self, image_id: str, metadata: dict | None) -> ContextReport:
        md = metadata or {}
        age = _clean_age(md.get("age"))
        sex = _clean_str(md.get("sex"))
        site = _clean_str(md.get("localization"))

        missing = [name for name, v in
                   (("age", age), ("sex", sex), ("localization", site)) if v is None]

        if len(missing) == 3:
            return ContextReport(
                image_id=image_id, age=None, sex=None, localization=None,
                missing_fields=missing, risk_score=None, risk_indicator="UNKNOWN",
                evidence=["No usable context: age, sex and localization are all "
                          "missing, so no prior is applied."]).validate()

        band = age_band(age) if age is not None else None
        score, cell, matched_on = self._score(band, site)
        indicator = ("HIGH" if score >= self.cut_high
                     else "ELEVATED" if score >= self.cut_low else "LOW")

        evidence = []
        if cell is not None:
            share = cell["high_risk"] / cell["n"] if cell["n"] else 0.0
            who = []
            if age is not None:
                who.append(f"Age {age:g} (band {band_label(band)})")
            if site is not None:
                who.append(site)
            evidence.append(
                f"{' · '.join(who) if who else 'Overall'}: high-risk share "
                f"{share:.0%} vs {self.marginal:.0%} overall in training data "
                f"(prior by {matched_on}, n={cell['n']})")
        else:
            evidence.append(
                f"No matching context cell; overall training high-risk share "
                f"{self.marginal:.0%} used as the prior")
        if missing:
            evidence.append(f"Not recorded (counted as missing, not imputed): "
                            f"{', '.join(missing)}")

        return ContextReport(
            image_id=image_id, age=age, sex=sex, localization=site,
            missing_fields=missing, risk_score=round(float(score), 4),
            risk_indicator=indicator, evidence=evidence).validate()
