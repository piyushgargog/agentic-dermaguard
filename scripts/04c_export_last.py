"""Deadline fallback: export the latest per-epoch checkpoint (last.pt) as model.pt.

Use only when the fixed-recipe run cannot finish before the submission deadline.
The epoch is chosen by the clock, never by val score, and the cut-off is recorded
in meta["selection"] so the report can disclose it.

Usage:
  python scripts/04c_export_last.py --run <runs>/effb0_s42 --config configs/train_effb0.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from dermaguard.agents.diagnosis import sha256_file
from dermaguard.labels import CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing last.pt")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads(Path(args.config).read_text())
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    done = ck["epoch"] + 1
    meta = {"model": cfg["model"], "img_size": cfg["img_size"], "classes": CLASSES,
            "epochs": cfg["epochs"], "seed": cfg["seed"],
            "selection": f"time_cutoff_epoch_{done}_of_{cfg['epochs']}"}
    final = run / "model.pt"
    if final.exists():
        raise SystemExit(f"{final} already exists (the full run finished); use it instead")
    torch.save({"state_dict": ck["state_dict"], "meta": meta}, final)
    sha = sha256_file(final)
    (run / "model.sha256").write_text(sha + "\n")
    try:
        import pandas as pd
        pd.DataFrame(ck["log"]).to_csv(run / "train_log.csv", index=False)
    except Exception as e:
        print("train_log.csv not written:", e)
    print(f"exported epoch {done}/{cfg['epochs']} -> {final} sha256={sha}")


if __name__ == "__main__":
    main()
