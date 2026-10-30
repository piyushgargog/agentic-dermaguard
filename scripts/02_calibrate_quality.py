"""Calibrate Image Quality Agent thresholds on the TRAIN split only (Track C, #3).

Runs dermaguard.agents.quality.compute_metrics on every train image with a
process pool, then proposes thresholds as percentiles of the train distribution:

  higher-is-worse metric (METRICS[name] is True):  warn = p95, fail = p99
  lower-is-worse  metric (METRICS[name] is False): warn = p5,  fail = p1

Outputs (all under outputs/quality/, git-ignored except the thresholds JSON):
  outputs/quality/train_metrics.csv        one row per image + error column
  outputs/quality/figures/<metric>_hist.png  histogram with warn/fail lines
  outputs/quality/montages/<metric>_worst24.jpg  24 worst images per metric
  configs/quality_thresholds.json          proposed (frozen) thresholds

Human step (issue #3, deliverable 2): review the montages. Adjust a threshold
only with a written reason appended to the "notes" field of the JSON.

Nothing is fitted on validation data. No quality "accuracy" is claimed: there
is no quality ground truth; this script reports distributions only.

Usage:
  python scripts/02_calibrate_quality.py --split data/splits/train.csv --workers 12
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

from dermaguard.agents.quality import METRICS, compute_metrics
from dermaguard.data import index_images
from dermaguard.io import load_rgb, to_work_array

METRIC_COLS = ["blur", "exposure_dark", "pct_dark", "exposure_bright",
               "glare", "hair", "fov", "mean_L"]
PERCENTILES = (1, 5, 50, 95, 99)


def load_rows(split, image_dirs):
    """Return [(image_id, path)] from a split CSV produced by scripts/01.

    Uses the CSV's own `path` column when present; otherwise resolves ids
    against --image-dirs (default: data/raw).
    """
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


def _metrics_one(job):
    image_id, path = job
    try:
        m = compute_metrics(to_work_array(load_rgb(path)))
        return {"image_id": image_id, **{k: float(m[k]) for k in METRIC_COLS}, "error": None}
    except Exception as e:  # unreadable image: recorded, excluded from percentiles
        return {"image_id": image_id, **{k: None for k in METRIC_COLS},
                "error": f"{type(e).__name__}: {e}"}


def propose_thresholds(values, higher_is_worse):
    """Percentile rule from the issue; returns (warn, fail, percentiles, note)."""
    p = {q: float(np.percentile(values, q)) for q in PERCENTILES}
    if higher_is_worse:
        warn, fail = p[95], p[99]
    else:
        warn, fail = p[5], p[1]
    note = None
    spread = p[99] - p[1]
    if higher_is_worse and fail <= warn:  # degenerate distribution (e.g. glare p99 == 0)
        if warn <= 0 and p[99] <= 0:
            # Every train value is 0: warn = 0 would flag even a perfect image
            # (the agent flags value >= warn), so floor both thresholds.
            warn, fail = 0.1, 1.0
            note = ("degenerate distribution (all train values 0, p95 = p99 = 0); "
                    "warn/fail floored to 0.1/1.0 so a zero value is not flagged")
        else:
            step = 0.1 * spread if spread > 0 else max(0.05 * abs(warn), 1.0)
            fail = warn + step
            note = (f"degenerate distribution (warn == fail == {warn:.4f}); "
                    f"fail set to warn + {step:.4f} as a floor")
    if not higher_is_worse and fail >= warn:
        step = 0.1 * spread if spread > 0 else max(0.05 * abs(warn), 1.0)
        fail = warn - step
        note = (f"degenerate distribution (warn == fail == {warn:.4f}); "
                f"fail set to warn - {step:.4f} as a floor")
    warn, fail = round(warn, 4), round(fail, 4)
    if higher_is_worse and fail <= warn:  # rounding collapsed the gap again
        fail = round(warn + 0.0001, 4)
    if not higher_is_worse and fail >= warn:
        fail = round(warn - 0.0001, 4)
    return warn, fail, p, note


def save_histogram(values, name, warn, fail, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(values, bins=50, color="#4C78A8", alpha=0.85)
    ax.axvline(warn, color="orange", lw=2, label=f"warn = {warn:.4g}")
    ax.axvline(fail, color="red", lw=2, label=f"fail = {fail:.4g}")
    ax.set_title(f"{name} — train distribution (n={len(values)})")
    ax.set_xlabel(name)
    ax.set_ylabel("images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def save_montage(worst, name, out_path, cols=6, thumb_w=200, thumb_h=150):
    """worst: [(image_id, path, value)] already sorted worst-first (max 24)."""
    from PIL import Image, ImageDraw

    rows = max(1, -(-len(worst) // cols))
    label_h = 18
    canvas = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (image_id, path, value) in enumerate(worst):
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + label_h)
        try:
            img = load_rgb(path)
            img.thumbnail((thumb_w, thumb_h))
            canvas.paste(img, (x, y))
        except Exception:
            pass
        draw.text((x + 3, y + thumb_h + 3), f"{image_id} {value:.3g}", fill="black")
    canvas.save(out_path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=str(ROOT / "data/splits/train.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--image-dirs", nargs="+", help="defaults to the split's path column, else data/raw")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/quality"))
    ap.add_argument("--thresholds-out", default=str(ROOT / "configs/quality_thresholds.json"))
    args = ap.parse_args()

    rows = load_rows(Path(args.split), args.image_dirs)
    print(f"{Path(args.split).name}: {len(rows)} images, workers={args.workers}")
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(_metrics_one, rows, chunksize=32))
    df = pd.DataFrame(results, columns=["image_id", *METRIC_COLS, "error"])
    out_dir = Path(args.out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "montages").mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "train_metrics.csv", index=False)

    ok = df[df["error"].isna()]
    n_err = len(df) - len(ok)
    print(f"measured {len(ok)} images ({n_err} unreadable, excluded from percentiles)")
    if len(ok) == 0:
        raise SystemExit("no readable images; cannot calibrate")

    path_by_id = dict(rows)
    thresholds, percentiles, adjustments = {}, {}, []
    for name, hiw in METRICS.items():
        values = ok[name].dropna().to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        warn, fail, p, note = propose_thresholds(values, hiw)
        thresholds[name] = {"warn": warn, "fail": fail}
        percentiles[name] = {f"p{q}": round(v, 4) for q, v in p.items()}
        if note:
            adjustments.append(f"{name}: {note}")
        save_histogram(values, name, warn, fail, out_dir / "figures" / f"{name}_hist.png")
        worst_df = ok.sort_values(name, ascending=not hiw).head(24)
        worst = [(r.image_id, path_by_id[r.image_id], float(getattr(r, name)))
                 for r in worst_df.itertuples()]
        save_montage(worst, name, out_dir / "montages" / f"{name}_worst24.jpg")
        print(f"  {name:<16} warn={warn:.4g} fail={fail:.4g} "
              f"({'higher' if hiw else 'lower'} is worse)")

    notes = (
        "Thresholds proposed by scripts/02_calibrate_quality.py from TRAIN-split "
        "percentiles only (higher-is-worse: warn=p95, fail=p99; lower-is-worse: "
        "warn=p5, fail=p1). No validation data was used and no quality accuracy "
        "is claimed (no quality ground truth exists). "
        "HUMAN REVIEW PENDING: inspect outputs/quality/montages/ and adjust a "
        "threshold only with a written reason appended here. Adjustments made "
        "by the script itself: " + ("; ".join(adjustments) if adjustments else "none."))
    payload = {
        "thresholds": thresholds,
        "calibration": {
            "split": Path(args.split).stem,
            "n": int(len(ok)),
            "n_total": int(len(df)),
            "n_errors": int(n_err),
            "percentiles": percentiles,
        },
        "notes": notes,
    }
    Path(args.thresholds_out).write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_dir / 'train_metrics.csv'}, figures/, montages/, {args.thresholds_out}")


if __name__ == "__main__":
    main()
