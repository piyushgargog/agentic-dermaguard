"""Run the trained Diagnosis Agent on a split; write per-image probabilities.

Output CSV columns: image_id, model, checkpoint_sha256, p_<class>..., pred,
tta_p_<class>..., tta_pred   (class order = dermaguard.labels.CLASSES)
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from dermaguard.agents.diagnosis import DiagnosisAgent
from dermaguard.data import LesionDataset, build_cache, cache_short_side, load_split
from dermaguard.labels import CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing model.pt")
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--image-dirs", nargs="+", required=True)
    ap.add_argument("--cache", default=str(ROOT / "data/cache"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    agent = DiagnosisAgent.load(Path(args.run) / "model.pt")
    df = build_cache(load_split(args.split, args.image_dirs), args.cache, args.workers,
                     cache_short_side(agent.meta["img_size"]))
    dl = torch.utils.data.DataLoader(LesionDataset(df, agent.transform), batch_size=128,
                                     num_workers=args.workers, shuffle=False)
    plain, tta = [], []
    for x, _ in dl:
        plain.append(agent.predict_batch(x, tta=False))
        tta.append(agent.predict_batch(x, tta=True))
    plain, tta = torch.cat(plain).numpy(), torch.cat(tta).numpy()

    out = pd.DataFrame({"image_id": df["image_id"], "model": agent.meta["model"], "checkpoint_sha256": agent.sha})
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = plain[:, i]
    out["pred"] = [CLASSES[i] for i in plain.argmax(1)]
    for i, c in enumerate(CLASSES):
        out[f"tta_p_{c}"] = tta[:, i]
    out["tta_pred"] = [CLASSES[i] for i in tta.argmax(1)]

    dest = Path(args.out or Path(args.run) / f"{Path(args.split).stem}_probs.csv")
    out.to_csv(dest, index=False)
    print(f"wrote {dest} ({len(out)} rows)")
    if "label" in df.columns:
        acc = (out["pred"] == df["label"].values).mean()
        print(f"quick sanity acc={acc:.4f} (full metrics: scripts/08)")


if __name__ == "__main__":
    main()
