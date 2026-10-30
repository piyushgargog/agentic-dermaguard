"""Fit the A4 Context Agent's prior on the TRAIN split only (issue #54).

Computes P(high-risk | age band, site) with Laplace-style shrinkage toward
the marginal (alpha = 20 pseudo-cases), the band-only and site-only
fallback tables, and the risk cut-offs (p50 / p85 of the train risk_score
distribution). Writes configs/context_prior.json - the only file the
ContextAgent reads at inference time.

Also runs the fitted agent over the EVAL split (metadata only; the agent
never sees labels) -> outputs/context/val_context.jsonl, and reports the
honest quality measure of this agent: the AUC of risk_score for
high-risk vs benign on eval, in outputs/context/val_context_summary.json.

Usage:
  python scripts/16_fit_context_prior.py [--train data/splits/train.csv]
      [--eval data/splits/val.csv] [--out configs/context_prior.json]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dermaguard.agents.context import AGE_BANDS, ALPHA, age_band
from dermaguard.labels import HIGH_RISK


def _smoothed(hr: int, n: int, marginal: float) -> float:
    return (hr + ALPHA * marginal) / (n + ALPHA)


def fit_prior(train: pd.DataFrame) -> dict:
    df = train.copy()
    df["is_hr"] = df["label"].isin(HIGH_RISK)
    marginal = float(df["is_hr"].mean())

    aged = df.dropna(subset=["age"]).copy()
    aged["band"] = aged["age"].map(age_band)
    sited = df[df["localization"].notna() & (df["localization"] != "unknown")].copy()

    by_band = {}
    for key, g in aged.groupby("band"):
        n, hr = len(g), int(g["is_hr"].sum())
        by_band[str(int(key))] = {"n": n, "high_risk": hr,
                                  "score": round(_smoothed(hr, n, marginal), 4)}
    by_site = {}
    for key, g in sited.groupby("localization"):
        n, hr = len(g), int(g["is_hr"].sum())
        by_site[str(key)] = {"n": n, "high_risk": hr,
                             "score": round(_smoothed(hr, n, marginal), 4)}

    both = aged[aged["localization"].notna() & (aged["localization"] != "unknown")]
    cells = {}
    for (band, site), g in both.groupby(["band", "localization"]):
        n, hr = len(g), int(g["is_hr"].sum())
        cells[f"{int(band)}|{site}"] = {"n": n, "high_risk": hr,
                                        "score": round(_smoothed(hr, n, marginal), 4)}

    prior = {
        "kind": "context_prior",
        "fit_on": "train split only",
        "alpha": ALPHA,
        "age_bands": [[lo, (None if hi == float("inf") else hi)] for lo, hi in AGE_BANDS],
        "marginal": round(marginal, 4),
        "cells": cells, "by_band": by_band, "by_site": by_site,
    }

    # Cut-offs: percentiles of the train scores under the same fallback
    # chain the agent uses at inference time.
    from dermaguard.agents.context import _clean_age, _clean_str, score_with_tables
    scores = []
    for _, row in df.iterrows():
        age = _clean_age(row.get("age"))
        site = _clean_str(row.get("localization"))
        sex = _clean_str(row.get("sex"))
        if age is None and site is None and sex is None:
            continue  # all missing -> the agent reports UNKNOWN, no score
        band = age_band(age) if age is not None else None
        s, _, _ = score_with_tables(prior, band, site)
        scores.append(s)
    p50, p85 = (float(np.percentile(scores, q)) for q in (50, 85))
    prior["cutoffs"] = {"p50": round(p50, 4), "p85": round(p85, 4)}
    prior["train_rows"] = int(len(df))
    return prior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data/splits/train.csv"))
    ap.add_argument("--eval", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--out", default=str(ROOT / "configs/context_prior.json"))
    args = ap.parse_args()

    train = pd.read_csv(args.train)
    prior = fit_prior(train)
    Path(args.out).write_text(json.dumps(prior, indent=2), encoding="utf-8")
    print(f"wrote {args.out}: marginal={prior['marginal']}, "
          f"cells={len(prior['cells'])}, cutoffs p50={prior['cutoffs']['p50']} "
          f"p85={prior['cutoffs']['p85']} (fit on {prior['train_rows']} train rows)")

    # Eval pass: agent outputs + the honest AUC of risk_score.
    from dermaguard.agents.context import ContextAgent
    from sklearn.metrics import roc_auc_score
    agent = ContextAgent(prior=prior)
    ev = pd.read_csv(args.eval)
    out_dir = ROOT / "outputs/context"
    out_dir.mkdir(parents=True, exist_ok=True)
    y, s = [], []
    with open(out_dir / "val_context.jsonl", "w", encoding="utf-8") as f:
        for _, row in ev.iterrows():
            rep = agent.assess(row["image_id"], {"age": row.get("age"), "sex": row.get("sex"),
                                                 "localization": row.get("localization")})
            f.write(json.dumps(rep.to_dict()) + "\n")
            if rep.risk_score is not None:
                y.append(1 if row["label"] in HIGH_RISK else 0)
                s.append(rep.risk_score)
    auc = float(roc_auc_score(y, s)) if len(set(y)) == 2 else None
    summary = {"eval_rows": int(len(ev)), "scored_rows": len(s),
               "risk_score_auc_high_risk_vs_benign": (round(auc, 4) if auc is not None else None),
               "note": "AUC of the A4 prior alone on eval; context is a weak prior, "
                       "not a classifier - it feeds the safety review, never the prediction."}
    (out_dir / "val_context_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"eval: {summary['eval_rows']} rows -> outputs/context/val_context.jsonl; "
          f"risk_score AUC (high-risk vs benign) = {summary['risk_score_auc_high_risk_vs_benign']}")


if __name__ == "__main__":
    main()
