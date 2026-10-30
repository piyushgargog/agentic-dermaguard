"""Fit the A3 lesion suspicion model on the TRAIN split only (issue #53).

Extracts ABCD features for every train image whose segmentation is reliable,
fits a plain logistic regression to the high-risk label (dx in {mel, bcc,
akiec}) and saves everything the agent needs to configs/lesion_model.json:
coefficients, intercept, train feature means/stds (for standardisation),
train score percentiles (the LOW/MODERATE/HIGH cut points) and train feature
percentiles (for the agent's plain-language reasons).

Nothing here touches val or the hidden set. The AUC printed at the end is
IN-SAMPLE (train) and is labelled as such; the honest out-of-sample measure
comes from scripts/16_run_lesion.py on val.

The split CSV needs image_id + path columns and the diagnosis in a `label`
column (the repo's normalized splits) or a `dx` column of the same CSV, or
in a separate --labels CSV (image_id, dx/label).

  python scripts/15_fit_lesion_model.py --split data/splits/train.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.agents.lesion import FEATURES, segment_lesion, mask_features  # noqa: E402
from dermaguard.io import load_rgb, to_work_array  # noqa: E402
from dermaguard.labels import HIGH_RISK  # noqa: E402


def label_column(df: pd.DataFrame) -> str | None:
    """The diagnosis column: the repo's normalized splits (scripts/01) call
    it `label`; a raw HAM-style CSV calls it `dx`. Accept either."""
    for col in ("dx", "label"):
        if col in df.columns:
            return col
    return None


def extract(path) -> dict | None:
    """ABCD features of one image; None when the segmentation is unreliable or the file unreadable."""
    try:
        rgb = to_work_array(load_rgb(path))
        mask, fov, info = segment_lesion(rgb)
        if not (0.01 <= info["area_frac"] <= 0.80):
            return None
        return mask_features(rgb, mask, fov)
    except Exception:
        return None


def load_labels(split: Path, labels: Path | None) -> pd.DataFrame:
    df = pd.read_csv(split)
    if label_column(df) is None:
        if labels is None:
            raise SystemExit("split CSV has no 'dx' or 'label' column; "
                             "pass --labels with image_id and dx/label")
        lab = pd.read_csv(labels)
        df = df.merge(lab, on="image_id", how="left")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/splits/train.csv")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default="configs/lesion_model.json")
    ap.add_argument("--workers", type=int, default=1, help="processes for feature extraction (result unchanged)")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression

    df = load_labels(ROOT / args.split, Path(args.labels) if args.labels else None)
    lab_col = label_column(df)
    paths = df["path"].tolist()
    if args.workers > 1:  # same features, same order: Pool.map preserves it
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            feats_all = pool.map(extract, paths, chunksize=16)
    else:
        feats_all = [extract(p) for p in paths]
    rows = [(f, str(lab) in HIGH_RISK) for f, lab in zip(feats_all, df[lab_col]) if f is not None]
    skipped = len(paths) - len(rows)
    if len(rows) < 50:
        raise SystemExit(f"only {len(rows)} usable train images — not fitting on that")

    X = np.array([[f[name] for name in FEATURES] for f, _ in rows], dtype=float)
    y = np.array([1 if pos else 0 for _, pos in rows])
    means, stds = X.mean(axis=0), X.std(axis=0)
    stds[stds == 0] = 1.0
    clf = LogisticRegression(max_iter=1000)
    clf.fit((X - means) / stds, y)
    scores = clf.predict_proba((X - means) / stds)[:, 1]

    from sklearn.metrics import roc_auc_score
    model = {
        "features": list(FEATURES),
        "coefficients": [float(c) for c in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
        "feature_means": [float(v) for v in means],
        "feature_stds": [float(v) for v in stds],
        "level_percentiles": {"p50": float(np.percentile(scores, 50)),
                              "p90": float(np.percentile(scores, 90))},
        "feature_percentiles": {name: {"p50": float(np.percentile(X[:, i], 50)),
                                       "p90": float(np.percentile(X[:, i], 90))}
                                for i, name in enumerate(FEATURES)},
        "fitted_on": {"split": args.split, "n_used": len(rows), "n_skipped": skipped,
                      "n_high_risk": int(y.sum())},
        "note": "Logistic regression on ABCD features, TRAIN split only. "
                "Experimental image-analysis score, not a diagnosis.",
    }
    out = ROOT / args.out
    out.write_text(json.dumps(model, indent=2))
    print(f"fitted on {len(rows)} train images ({skipped} skipped: unreliable "
          f"segmentation or unreadable), {int(y.sum())} high-risk")
    print(f"IN-SAMPLE train AUC {roc_auc_score(y, scores):.3f} (optimistic; the "
          f"honest measure is scripts/16 on val)")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
