"""Synthetic degradation sanity test for the Image Quality Agent (Track C, #3).

Takes --n train images that PASS with the frozen thresholds, applies known
degradations (Gaussian blur sigma in {1,2,3,5}, gamma 0.4 and 2.5, synthetic
specular glare blobs, drawn dark hair lines) and reports, per degradation
level, every metric's mean plus the WARN/FAIL catch rates.

Expectations checked on the measured numbers (printed, never assumed):
  - the blur metric falls monotonically as sigma grows
  - FAIL fires on sigma >= 3 and on both gamma extremes

Output: outputs/quality/synthetic_report.csv (one row per degradation level).
This measures sensitivity to synthetic degradations only; it is not a
quality-accuracy claim (no quality ground truth exists).

Usage:
  python scripts/03_quality_synthetic_test.py --n 200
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
from scipy import ndimage as ndi

from dermaguard.agents.quality import METRICS, ImageQualityAgent, compute_metrics
from dermaguard.data import index_images
from dermaguard.io import PROJECT_ROOT, load_rgb, to_work_array

LEVELS = ["clean", "blur_s1", "blur_s2", "blur_s3", "blur_s5",
          "gamma_0.4", "gamma_2.5", "glare", "hair"]


def degrade_blur(rgb, sigma):
    return np.clip(ndi.gaussian_filter(rgb, sigma=(sigma, sigma, 0)),
                   0, 1).astype(np.float32)


def degrade_gamma(rgb, gamma):
    """pixel' = pixel ** gamma (gamma > 1 darkens, gamma < 1 brightens)."""
    return np.clip(rgb ** gamma, 0, 1).astype(np.float32)


def degrade_glare(rgb, rng):
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    mask = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(3, 7))):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(15, 60)
        mask = np.maximum(mask, ((yy - cy) ** 2 + (xx - cx) ** 2) < r * r)
    mask = ndi.gaussian_filter(mask, sigma=8)
    a = (np.clip(mask, 0, 1) * 0.95)[..., None]
    return np.clip(rgb * (1 - a) + a, 0, 1).astype(np.float32)  # blend to white


def degrade_hair(rgb, rng):
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    h, w = rgb.shape[:2]
    for _ in range(int(rng.integers(6, 13))):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        ang, ln = rng.uniform(0, 2 * np.pi), rng.uniform(80, 300)
        xm, ym = x0 + 0.5 * ln * np.cos(ang + 0.3), y0 + 0.5 * ln * np.sin(ang + 0.3)
        x1, y1 = x0 + ln * np.cos(ang), y0 + ln * np.sin(ang)
        draw.line([(x0, y0), (xm, ym), (x1, y1)], fill=(20, 15, 10),
                  width=int(rng.integers(2, 5)))
    return (np.asarray(img, dtype=np.float32) / 255.0)


def make_variants(rgb, seed, image_id):
    import zlib
    rng = np.random.default_rng((seed, zlib.crc32(image_id.encode())))
    return {
        "clean": rgb,
        "blur_s1": degrade_blur(rgb, 1),
        "blur_s2": degrade_blur(rgb, 2),
        "blur_s3": degrade_blur(rgb, 3),
        "blur_s5": degrade_blur(rgb, 5),
        "gamma_0.4": degrade_gamma(rgb, 0.4),
        "gamma_2.5": degrade_gamma(rgb, 2.5),
        "glare": degrade_glare(rgb, rng),
        "hair": degrade_hair(rgb, rng),
    }


_AGENT = None
_SEED = 42


def _init(thresholds, seed):
    global _AGENT, _SEED
    _AGENT = ImageQualityAgent(thresholds=thresholds)
    _SEED = seed


def _test_one(job):
    image_id, path = job
    try:
        rgb = to_work_array(load_rgb(path))
    except Exception:
        return []
    out = []
    for level, arr in make_variants(rgb, _SEED, image_id).items():
        rep = _AGENT.assess_array(image_id, arr)
        m = compute_metrics(arr)
        out.append({"image_id": image_id, "degradation": level, "status": rep.status,
                    "quality_score": rep.quality_score,
                    **{k: float(m[k]) for k in METRICS}})
    return out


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
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default=str(ROOT / "data/splits/train.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-dirs", nargs="+", help="defaults to the split's path column, else data/raw")
    ap.add_argument("--thresholds", default=str(PROJECT_ROOT / "configs/quality_thresholds.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/quality/synthetic_report.csv"))
    args = ap.parse_args()

    thresholds = json.loads(Path(args.thresholds).read_text())["thresholds"]
    agent = ImageQualityAgent(thresholds=thresholds)
    rows = load_rows(Path(args.split), args.image_dirs)
    order = np.random.default_rng(args.seed).permutation(len(rows))
    rows = [rows[i] for i in order]

    print(f"selecting {args.n} PASS images from {Path(args.split).name} ...")
    chosen = []
    for image_id, path in rows:
        if agent.assess(image_id, path).status == "PASS":
            chosen.append((image_id, path))
            if len(chosen) >= args.n:
                break
    print(f"selected {len(chosen)} PASS images")
    if not chosen:
        raise SystemExit("no PASS images found; run scripts/02 first and check thresholds")

    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(thresholds, args.seed)) as ex:
        per_image = list(ex.map(_test_one, chosen, chunksize=4))
    detail = pd.DataFrame([r for rows_ in per_image for r in rows_])
    if detail.empty:
        raise SystemExit("all selected images failed to load in workers")

    report = []
    for level in LEVELS:
        d = detail[detail["degradation"] == level]
        if d.empty:
            continue
        row = {"degradation": level, "n_images": int(len(d)),
               "n_pass": int((d["status"] == "PASS").sum()),
               "n_warn": int((d["status"] == "WARN").sum()),
               "n_fail": int((d["status"] == "FAIL").sum()),
               "warn_or_fail_rate_pct": round(100.0 * (d["status"] != "PASS").mean(), 2),
               "fail_rate_pct": round(100.0 * (d["status"] == "FAIL").mean(), 2),
               "mean_quality_score": round(float(d["quality_score"].mean()), 4)}
        for k in METRICS:
            row[f"mean_{k}"] = round(float(d[k].mean()), 4)
        report.append(row)
    rep = pd.DataFrame(report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(args.out, index=False)
    print(rep.to_string(index=False))

    blur_means = [float(rep.loc[rep["degradation"] == lv, "mean_blur"].iloc[0])
                  for lv in ("clean", "blur_s1", "blur_s2", "blur_s3", "blur_s5")]
    mono = all(a > b for a, b in zip(blur_means, blur_means[1:]))
    fail_at = {lv: float(rep.loc[rep["degradation"] == lv, "fail_rate_pct"].iloc[0])
               for lv in ("blur_s3", "blur_s5", "gamma_0.4", "gamma_2.5")}
    print("\nEXPECTATION CHECKS (measured on synthetic degradations only):")
    print(f"  blur metric monotonic in sigma: {mono}  means={['%.1f' % v for v in blur_means]}")
    for lv, v in fail_at.items():
        print(f"  FAIL fires on {lv}: {v > 0}  (fail rate {v}%)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
