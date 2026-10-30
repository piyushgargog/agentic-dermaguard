"""Run the Image Quality Agent on a split with frozen thresholds (Track C, #3).

Thresholds come from configs/quality_thresholds.json (calibrated on train by
scripts/02 and frozen before this script is run on val). This script fits and
tunes nothing; it only measures.

Outputs (in --out-dir):
  <split>_quality.jsonl  one QualityReport.to_dict() per line, ERROR included
  <split>_quality.csv    flat: image_id,status,quality_score,<check>_value,<check>_flag,...
and prints PASS/WARN/FAIL/ERROR counts.

Usage:
  python scripts/06_run_quality.py --split data/splits/val.csv --workers 12
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from dermaguard.agents.quality import METRICS, ImageQualityAgent
from dermaguard.data import index_images
from dermaguard.io import PROJECT_ROOT

_AGENT = None


def _init(thresholds):
    global _AGENT
    _AGENT = ImageQualityAgent(thresholds=thresholds)


def _assess_one(job):
    image_id, path = job
    return _AGENT.assess(image_id, path).to_dict()


def load_rows(split, image_dirs):
    df = pd.read_csv(split)
    if "image_id" not in df.columns:
        raise KeyError(f"{split}: no image_id column (columns: {list(df.columns)})")
    if image_dirs:
        index = index_images(image_dirs)
    elif "path" in df.columns:
        return list(zip(df["image_id"].astype(str), df["path"].astype(str)))
    else:
        index = index_images([ROOT / "data" / "raw"])
        if not index:
            raise FileNotFoundError(
                "split CSV has no path column and no images were found under "
                "data/raw; pass --image-dirs <dir> [<dir> ...]")
    missing = [i for i in df["image_id"].astype(str) if i not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not found, e.g. {missing[:5]}")
    return [(str(i), index[str(i)]) for i in df["image_id"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--image-dirs", nargs="+", help="defaults to the split's path column, else data/raw")
    ap.add_argument("--thresholds", default=str(PROJECT_ROOT / "configs/quality_thresholds.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/quality"))
    args = ap.parse_args()

    import hashlib
    raw = Path(args.thresholds).read_bytes()
    print(f"thresholds: {args.thresholds} sha256={hashlib.sha256(raw).hexdigest()[:16]} "
          "(frozen; this run fits/tunes nothing)")
    thresholds = json.loads(raw)["thresholds"]
    rows = load_rows(Path(args.split), args.image_dirs)
    print(f"{Path(args.split).name}: {len(rows)} images, workers={args.workers}")

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(thresholds,)) as ex:
        reports = list(ex.map(_assess_one, rows, chunksize=32))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.split).stem
    jsonl_path = out_dir / f"{stem}_quality.jsonl"
    with open(jsonl_path, "w") as f:
        for r in reports:
            f.write(json.dumps(r) + "\n")

    flat = []
    for r in reports:
        row = {"image_id": r["image_id"], "status": r["status"],
               "quality_score": r["quality_score"]}
        for name in METRICS:
            check = r["checks"].get(name) or {}
            row[f"{name}_value"] = check.get("value")
            row[f"{name}_flag"] = check.get("flag")
        flat.append(row)
    csv_path = out_dir / f"{stem}_quality.csv"
    pd.DataFrame(flat).to_csv(csv_path, index=False)

    counts = Counter(r["status"] for r in reports)
    print(" ".join(f"{s}: {counts.get(s, 0)}" for s in ("PASS", "WARN", "FAIL", "ERROR")))
    print(f"total: {len(reports)}")
    print(f"wrote {jsonl_path} and {csv_path}")


if __name__ == "__main__":
    main()
