"""Class-prior correction for the Diagnosis Agent: argmax(log p + b) instead of argmax(p).

The fine-tuned model inherits the train prior (~67% nv), so minority classes (mel, akiec,
df) are under-predicted. A 7-vector of log-offsets b is fit to maximize macro F1.

Honest estimate: b is fit with lesion-grouped 2-fold cross-fitting on val (the organizers'
dev set), and each fold is adjusted with the b fit on the other fold. The written
probabilities file is that out-of-fold adjustment, so scripts/07-08 measure it without
in-sample optimism. The deployed b (fit on all of val) goes to configs/class_bias.json
for the hidden set.

Usage:
  python scripts/13_fit_class_bias.py --probs runs/effb0_s42/val_probs.csv --tta \
      --out runs/effb0_s42/val_probs_biascorr.csv
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from dermaguard.labels import CLASS_TO_IDX, CLASSES

GRID = np.round(np.arange(-3.0, 3.01, 0.1), 2)
EPS = 1e-7


def adjust(P, b):
    z = np.log(np.clip(P, EPS, 1.0)) + b
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def macro_f1(y, P, b):
    return f1_score(y, (np.log(np.clip(P, EPS, 1.0)) + b).argmax(1), average="macro",
                    labels=list(range(len(CLASSES))), zero_division=0)


def fit_bias(P, y, passes=3):
    """Coordinate ascent on macro F1; b[nv] is the reference and stays 0."""
    b = np.zeros(len(CLASSES))
    ref = CLASSES.index("nv")
    best = macro_f1(y, P, b)
    for _ in range(passes):
        for k in range(len(CLASSES)):
            if k == ref:
                continue
            for g in GRID:
                trial = b.copy()
                trial[k] = g
                s = macro_f1(y, P, trial)
                if s > best + 1e-9:
                    best, b = s, trial
    return b, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="val_probs.csv from scripts/05")
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--tta", action="store_true", help="start from the tta_p_* columns")
    ap.add_argument("--out", required=True, help="adjusted probs CSV (same columns as scripts/05)")
    ap.add_argument("--bias-out", default=str(ROOT / "configs/class_bias.json"))
    args = ap.parse_args()

    src = pd.read_csv(args.probs)
    split = pd.read_csv(args.split)[["image_id", "label", "lesion_id"]]
    df = src.merge(split, on="image_id", how="inner", validate="one_to_one")
    assert len(df) == len(src), "probs and split ids differ"
    prefix = "tta_p_" if args.tta else "p_"
    P = df[[prefix + c for c in CLASSES]].to_numpy(float)
    y = df["label"].map(CLASS_TO_IDX).to_numpy()
    fold = df["lesion_id"].astype(str).map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2).to_numpy()

    oof = np.empty_like(P)
    folds = []
    for k in (0, 1):
        b, s_in = fit_bias(P[fold != k], y[fold != k])
        oof[fold == k] = adjust(P[fold == k], b)
        folds.append({"fold": k, "bias": dict(zip(CLASSES, b.round(2).tolist())), "fit_macro_f1": round(s_in, 4)})
        print(f"fold {k}: b={np.round(b, 2).tolist()}")
    b_all, _ = fit_bias(P, y)

    def report(Q):
        pred = Q.argmax(1)
        return {"accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))}

    before, after = report(P), report(oof)
    print(f"before ({prefix}): " + "  ".join(f"{k}={v:.4f}" for k, v in before.items()))
    print("after  (out-of-fold): " + "  ".join(f"{k}={v:.4f}" for k, v in after.items()))

    out = src[["image_id", "model", "checkpoint_sha256"]].copy()
    out = out.set_index("image_id").loc[df["image_id"]].reset_index()
    out["model"] = out["model"] + ("+tta" if args.tta else "") + "+biascorr_oof"
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = oof[:, i]
    out["pred"] = [CLASSES[i] for i in oof.argmax(1)]
    for i, c in enumerate(CLASSES):  # keep the column contract of scripts/05
        out[f"tta_p_{c}"] = oof[:, i]
    out["tta_pred"] = out["pred"]
    out.to_csv(args.out, index=False)
    Path(args.bias_out).write_text(json.dumps({
        "bias": dict(zip(CLASSES, b_all.round(2).tolist())), "tta": args.tta, "objective": "macro_f1",
        "fit_on": args.split, "probs": args.probs, "folds": folds,
        "oof_before": before, "oof_after": after,
        "note": "Fit on the organizers' dev set (eval). Reported numbers are out-of-fold (lesion-grouped 2-fold)."},
        indent=2))
    print(f"wrote {args.out} and {args.bias_out}")


if __name__ == "__main__":
    main()
