"""Run the A3 lesion agent over a split (issue #53, item 7).

Writes one LesionReport JSON per line (default outputs/lesion/val_lesion.jsonl)
for the Safety agent (A5). When the split carries labels (`label` column of
the normalized splits, or `dx`, or --labels image_id,dx/label), also prints
the honest out-of-sample measure of this
agent: AUC of suspicion_score for high-risk vs the rest over the images that
received a score, plus the coverage (how many images got a score at all).
Unscored images are excluded from the AUC and reported, never silently
dropped.

  python scripts/16_run_lesion.py --split data/splits/val.csv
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

from dermaguard.agents.lesion import LesionAnalysisAgent  # noqa: E402
from dermaguard.agents.quality import ImageQualityAgent  # noqa: E402
from dermaguard.labels import HIGH_RISK  # noqa: E402


def label_column(df: pd.DataFrame) -> str | None:
    """The diagnosis column: normalized splits (scripts/01) call it `label`;
    a raw HAM-style CSV calls it `dx`. Accept either."""
    for col in ("dx", "label"):
        if col in df.columns:
            return col
    return None


def rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC, exact, no dependency on sklearn being importable."""
    order = np.argsort(s)
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


_AGENTS = None


def _init_agents() -> None:
    global _AGENTS
    _AGENTS = (ImageQualityAgent(thresholds_path=ROOT / "configs/quality_thresholds.json"), LesionAnalysisAgent())


def analyze(item) -> dict:
    image_id, path = item
    quality, agent = _AGENTS
    return agent.analyze(image_id, path, quality=quality.assess(image_id, path)).to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/splits/val.csv")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default="outputs/lesion/val_lesion.jsonl")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (result unchanged)")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / args.split)
    if label_column(df) is None and args.labels:
        df = df.merge(pd.read_csv(args.labels), on="image_id", how="left")
    lab_col = label_column(df)

    items = list(zip(df["image_id"].astype(str), df["path"]))
    if args.workers > 1:  # Pool.map preserves the order, so the output is identical
        from multiprocessing import Pool
        with Pool(args.workers, initializer=_init_agents) as pool:
            reports = pool.map(analyze, items, chunksize=8)
    else:
        _init_agents()
        reports = [analyze(it) for it in items]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    scored_y, scored_s, n = [], [], 0
    with out.open("w") as fh:
        for rep, (_, row) in zip(reports, df.iterrows()):
            fh.write(json.dumps(rep) + "\n")
            n += 1
            if rep["suspicion_score"] is not None and lab_col is not None \
                    and isinstance(row.get(lab_col), str):
                scored_y.append(1 if row[lab_col] in HIGH_RISK else 0)
                scored_s.append(rep["suspicion_score"])
    print(f"wrote {n} lesion reports to {out}")
    if len(set(scored_y)) == 2:
        print(f"coverage: {len(scored_y)}/{n} images received a score")
        print(f"eval AUC (high-risk vs rest, scored images only): "
              f"{rank_auc(np.array(scored_y), np.array(scored_s)):.3f}")
    elif lab_col is not None:
        print("AUC not computed: labels missing or a single class among scored images")


if __name__ == "__main__":
    main()
