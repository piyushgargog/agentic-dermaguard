"""Run the counterfactual robustness probe on every eval image (CPU-friendly, resumable).

Output: outputs/robustness/val_stability.csv with image_id, reference_class, flip_rate,
switched_under, max_total_variation. Used by scripts/18_fit_safety.py (--stability) to measure
whether unstable predictions are less accurate, and to fit the Safety trigger out-of-fold.

Usage:
  python scripts/19_stability_eval.py --runs runs/effb0_s42 runs/convnext_t_s42 runs/effb3_s42
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from dermaguard.data import load_split
from dermaguard.ensemble import EnsembleDiagnosisAgent
from dermaguard.io import load_rgb
from dermaguard.robustness import probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--class-bias", default=str(ROOT / "configs/class_bias.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/robustness/val_stability.csv"))
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu (the serving device) or cuda to speed the probe up; "
                                                    "float results can differ slightly between the two")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    # The bias file was fit on the TTA stream; the probe deliberately runs single views, so the
    # bias is applied as a fixed class-prior shift (the same vector) on that stream.
    ens = EnsembleDiagnosisAgent(args.runs, class_bias_path=None, tta=True, device=args.device)
    import json
    import numpy as np
    from dermaguard.labels import CLASSES
    ens.bias = np.array([json.loads(Path(args.class_bias).read_text())["bias"][c] for c in CLASSES])

    df = load_split(args.split)
    if args.limit:
        df = df.head(args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out)["image_id"]) if out.exists() else set()
    t0, n = time.time(), 0
    for r in df.itertuples(index=False):
        if r.image_id in done:
            continue
        res = probe(ens, load_rgb(r.path))
        row = {"image_id": r.image_id, "reference_class": res["reference_class"], "flip_rate": res["flip_rate"],
               "switched_under": "|".join(res["switched_under"]), "max_total_variation": res["max_total_variation"]}
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        n += 1
        if n % 50 == 0:
            print(f"{n} images, {(time.time() - t0) / n:.2f}s/image", flush=True)
    print(f"done: {n} new rows -> {out}")


if __name__ == "__main__":
    main()
