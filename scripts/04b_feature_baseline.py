"""CPU fallback for the Diagnosis Agent: frozen EfficientNet-B0 features + class-weighted
logistic regression. Used only if no GPU run produced val_probs.csv by 17:30.

Fixed recipe, fit on train only; val is predicted once. Output has the same columns as
scripts/05_predict_diagnosis.py (TTA columns average the 4 flip views' probabilities).

Example:
  python scripts/04b_feature_baseline.py --image-dirs data/raw --out runs
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dermaguard.agents.diagnosis import sha256_file
from dermaguard.data import LesionDataset, build_cache, build_transforms, load_split
from dermaguard.labels import CLASSES

RUN_NAME = "effb0_frozen_lr"


def extract(model, df, img_size, workers, flips):
    dl = torch.utils.data.DataLoader(LesionDataset(df, build_transforms(img_size, False)),
                                     batch_size=64, num_workers=workers, shuffle=False)
    views = [[] for _ in flips]
    with torch.no_grad():
        for x, _ in dl:
            for v, f in zip(views, flips):
                v.append(model(f(x)).numpy())
    return [np.concatenate(v) for v in views]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=str(ROOT / "data/splits/train.csv"))
    ap.add_argument("--val-csv", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--image-dirs", nargs="+", required=True)
    ap.add_argument("--cache", default=str(ROOT / "data/cache"))
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--class-weight-power", type=float, default=0.5)
    args = ap.parse_args()

    import timm

    torch.manual_seed(42)
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).eval()
    train_df = build_cache(load_split(args.train_csv, args.image_dirs), args.cache, args.workers)
    val_df = build_cache(load_split(args.val_csv, args.image_dirs), args.cache, args.workers)
    print(f"train={len(train_df)} val={len(val_df)}")

    ident = [lambda x: x]
    flips = ident + [lambda x: x.flip(3), lambda x: x.flip(2), lambda x: x.flip(2).flip(3)]
    (x_tr,) = extract(model, train_df, args.img_size, args.workers, ident)
    x_va = extract(model, val_df, args.img_size, args.workers, flips)

    # Same sqrt inverse-frequency weighting as the fine-tuned recipe (configs/train_effb0.json)
    y = train_df["y"].to_numpy()
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = (counts.max() / np.maximum(counts, 1)) ** args.class_weight_power
    w = w / w.mean()
    scaler = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=args.C, max_iter=2000, class_weight=dict(enumerate(w)))
    clf.fit(scaler.transform(x_tr), y)
    assert list(clf.classes_) == list(range(len(CLASSES)))

    run_dir = Path(args.out) / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "model.pkl"
    with open(ckpt, "wb") as f:
        pickle.dump({"scaler": scaler, "clf": clf, "backbone": "efficientnet_b0",
                     "img_size": args.img_size, "classes": CLASSES}, f)
    sha = sha256_file(ckpt)
    (run_dir / "model.sha256").write_text(sha + "\n")
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    probs = [clf.predict_proba(scaler.transform(v)) for v in x_va]
    plain, tta = probs[0], np.mean(probs, axis=0)
    out = pd.DataFrame({"image_id": val_df["image_id"], "model": RUN_NAME, "checkpoint_sha256": sha})
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = plain[:, i]
    out["pred"] = [CLASSES[i] for i in plain.argmax(1)]
    for i, c in enumerate(CLASSES):
        out[f"tta_p_{c}"] = tta[:, i]
    out["tta_pred"] = [CLASSES[i] for i in tta.argmax(1)]
    dest = run_dir / f"{Path(args.val_csv).stem}_probs.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest} ({len(out)} rows) sha256={sha}")


if __name__ == "__main__":
    main()
