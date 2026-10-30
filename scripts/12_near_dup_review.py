"""Review the audit's near-duplicate flags and test a tighter rule (Track C, #15).

The data audit (scripts/01) flagged hundreds of val images as dHash<=4
near-duplicates of train images even though the splits are lesion-disjoint —
the 64-bit dHash is probably too coarse for dermoscopy (shared dark vignette
+ centred lesion layout). This script makes that judgement possible:

  1. Recomputes MD5 + 64-bit dHash for a train and a val split and lists
     every cross-split pair at Hamming <= --max-distance (the audit rule).
  2. Samples --pairs of them (seeded, spread across distances) and saves a
     side-by-side montage per pair for human review.
  3. Scores every sampled pair with the tighter rule from
     dermaguard.duplicates (256-bit dHash <= 26 AND colour-histogram
     correlation >= 0.90) and reports how many audit flags survive it.

Outputs (under --out-dir):
  pairs.csv     one row per sampled pair + a blank human_verdict column
  pair_NN.jpg   side-by-side montages (val | train) with both ids labelled
  summary.json  totals: cross pairs, flagged val images, tight-rule survivors

The human fills human_verdict (real / not-a-duplicate) after looking at the
montages; the script itself never claims two images show the same lesion.

Usage:
  python scripts/12_near_dup_review.py --train-csv data/splits/train.csv \
      --val-csv data/splits/val.csv --image-dirs <raw dir> --pairs 20
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from dermaguard.data import index_images
from dermaguard.duplicates import (classify_pair_tight, fingerprint,
                                   fingerprint_tight, hamming)
from dermaguard.io import load_rgb


def load_rows(csv_path, image_dirs):
    df = pd.read_csv(csv_path)
    if "path" in df.columns and not image_dirs:
        return list(zip(df["image_id"].astype(str), df["path"].astype(str)))
    index = index_images(image_dirs or [ROOT / "data" / "raw"])
    missing = [i for i in df["image_id"].astype(str) if i not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not found, e.g. {missing[:5]}")
    return [(str(i), index[str(i)]) for i in df["image_id"]]


def _fp(job):
    image_id, path = job
    try:
        return image_id, path, fingerprint(path)
    except Exception:
        return image_id, path, None


def _fp_tight(job):
    image_id, path = job
    return image_id, fingerprint_tight(path)


def save_pair_montage(val_job, train_job, dist, out_path, thumb_w=300, thumb_h=225):
    canvas = Image.new("RGB", (2 * thumb_w, thumb_h + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (image_id, path) in enumerate((val_job, train_job)):
        try:
            img = load_rgb(path)
            img.thumbnail((thumb_w, thumb_h))
            canvas.paste(img, (k * thumb_w, 22))
        except Exception:
            pass
        draw.text((k * thumb_w + 4, 5), f"{'VAL' if k == 0 else 'TRAIN'} {image_id}", fill="black")
    draw.text((4, thumb_h + 6 - 16), "", fill="black")
    canvas.save(out_path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=str(ROOT / "data/splits/train.csv"))
    ap.add_argument("--val-csv", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--image-dirs", nargs="+")
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--max-distance", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/quality/near_dup_review"))
    args = ap.parse_args()

    train_rows = load_rows(Path(args.train_csv), args.image_dirs)
    val_rows = load_rows(Path(args.val_csv), args.image_dirs)
    print(f"train={len(train_rows)} val={len(val_rows)}")
    with ProcessPoolExecutor(args.workers) as ex:
        train_fps = {i: fp for i, _, fp in ex.map(_fp, train_rows, chunksize=32) if fp}
        val_fps = [(i, p, fp) for i, p, fp in ex.map(_fp, val_rows, chunksize=32) if fp]
    path_by_id = {**dict(train_rows), **dict(val_rows)}

    cross = []
    for vid, _, vfp in val_fps:
        for tid, tfp in train_fps.items():
            d = hamming(vfp["dhash"], tfp["dhash"])
            if vfp["md5"] == tfp["md5"] or d <= args.max_distance:
                cross.append({"val_id": vid, "train_id": tid,
                              "relation": "exact" if vfp["md5"] == tfp["md5"] else "near",
                              "hamming64": 0 if vfp["md5"] == tfp["md5"] else d})
    flagged_val = len({c["val_id"] for c in cross})
    print(f"audit rule (dHash<= {args.max_distance}): {len(cross)} cross pairs, "
          f"{flagged_val} val images flagged")

    rng = np.random.default_rng(args.seed)
    cross.sort(key=lambda c: (c["hamming64"], c["val_id"]))
    if len(cross) > args.pairs:  # spread the sample across the distance range
        idx = np.linspace(0, len(cross) - 1, args.pairs).round().astype(int)
        sample = [cross[i] for i in sorted(set(idx.tolist()))]
    else:
        sample = cross
    rng.shuffle(sample)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = {(c["val_id"], path_by_id[c["val_id"]]) for c in sample}
    jobs |= {(c["train_id"], path_by_id[c["train_id"]]) for c in sample}
    with ProcessPoolExecutor(args.workers) as ex:
        tight = dict(ex.map(_fp_tight, sorted(jobs), chunksize=8))

    rows, survivors = [], 0
    for n, c in enumerate(sample):
        t = classify_pair_tight(tight[c["val_id"]], tight[c["train_id"]])
        survivors += t["relation"] != "distinct"
        save_pair_montage((c["val_id"], path_by_id[c["val_id"]]),
                          (c["train_id"], path_by_id[c["train_id"]]),
                          c["hamming64"], out_dir / f"pair_{n:02d}.jpg")
        rows.append({**c, "hamming256": t["hamming256"], "hist_corr": t["hist_corr"],
                     "tight_relation": t["relation"], "human_verdict": ""})
    pd.DataFrame(rows).to_csv(out_dir / "pairs.csv", index=False)
    summary = {"audit_rule": f"64-bit dHash <= {args.max_distance} (or exact MD5)",
               "cross_pairs": len(cross), "val_images_flagged": flagged_val,
               "pairs_sampled": len(rows), "tight_survivors_in_sample": survivors,
               "tight_rule": "MD5 exact, else 256-bit dHash <= 26 AND colour-hist corr >= 0.90"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir}/pairs.csv, pair_*.jpg, summary.json — "
          "fill human_verdict in pairs.csv after viewing the montages")


if __name__ == "__main__":
    main()
