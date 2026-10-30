"""Average the per-image probabilities of several Diagnosis Agent runs (equal weights).

Inputs are val_probs.csv files from scripts/05 (same image ids, CLASSES order). Both the
plain p_* and the tta_p_* streams are averaged. Equal weights are fixed up front, so no
weight is tuned on val. The output keeps the scripts/05 column contract, so 07/08/13 run
on it unchanged.

Usage:
  python scripts/14_ensemble_probs.py --probs runs/effb0_s42/val_probs.csv runs/convnext_t_s42/val_probs.csv \
      --out runs/ens_b0_cnxt/val_probs.csv
"""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dermaguard.labels import CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="two or more val_probs.csv files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if len(args.probs) < 2:
        raise SystemExit("need at least two probability files")

    frames = [pd.read_csv(p).set_index("image_id") for p in args.probs]
    ids = frames[0].index
    for p, f in zip(args.probs, frames):
        if set(f.index) != set(ids) or f.index.duplicated().any():
            raise SystemExit(f"{p}: image ids differ from {args.probs[0]}")
    frames = [f.loc[ids] for f in frames]

    out = pd.DataFrame(index=ids)
    out["model"] = "+".join(str(f["model"].iloc[0]) for f in frames)
    out["checkpoint_sha256"] = hashlib.sha256(
        "|".join(str(f["checkpoint_sha256"].iloc[0]) for f in frames).encode()).hexdigest()
    for prefix, pred in (("p_", "pred"), ("tta_p_", "tta_pred")):
        P = np.mean([f[[prefix + c for c in CLASSES]].to_numpy(float) for f in frames], axis=0)
        for i, c in enumerate(CLASSES):
            out[prefix + c] = P[:, i]
        out[pred] = [CLASSES[i] for i in P.argmax(1)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} rows) from {len(frames)} runs: {out['model'].iloc[0]}")


if __name__ == "__main__":
    main()
