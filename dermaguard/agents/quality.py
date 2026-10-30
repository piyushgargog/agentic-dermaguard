"""Image Quality Agent: deterministic, explainable image-quality checks.

Each check yields one scalar metric. Thresholds are NOT hand-picked: they are
calibrated as percentiles of the training-set distribution (scripts/02) and frozen
in configs/quality_thresholds.json before the agent is run on validation data.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..io import PROJECT_ROOT, fov_mask, load_rgb, to_work_array
from ..schemas import CheckResult, QualityReport

DEFAULT_THRESHOLDS = PROJECT_ROOT / "configs" / "quality_thresholds.json"

# Detector constants (pixel-level definitions, not decision thresholds).
GLARE_V_MIN = 0.94        # HSV value above which a pixel may be specular
GLARE_S_MAX = 0.12        # ...and saturation below which it is near-white
GLARE_KERNEL = 15         # white top-hat element: highlights are small, local bright spots
GLARE_RESPONSE = 0.10     # top-hat response (0-1) above local background counted as glare
DARK_L = 5.0              # L* below which a pixel is crushed
BRIGHT_L = 95.0           # L* above which a pixel is clipped
HAIR_KERNEL = 15          # black-hat structuring element size (px at 600x450)
HAIR_RESPONSE = 0.10      # black-hat response (0-1 intensity) counted as hair

# Direction of each metric: True if larger values mean worse quality.
# Exposure is two-sided, so it is split into dark/bright components.
METRICS = {
    "blur": False,             # Laplacian variance: low = blurry
    "exposure_dark": False,    # mean L* (0-100) in FOV: low = under-exposed
    "exposure_bright": True,   # % clipped-bright pixels in FOV
    "glare": True,             # fraction of FOV covered by specular highlights
    "hair": True,              # fraction of FOV covered by hair-like structures
    "fov": False,              # usable fraction of the frame
}

# Short, actionable retake advice per check (Track C round 2, #15). Appended to
# the reasons of every WARN/FAIL check so a RE-IMAGE decision tells the user
# exactly how to fix the image. Longer step-by-step guidance lives in
# dermaguard/agents/retake.py.
RETAKE_ADVICE = {
    "blur": "Retake advice: hold the dermoscope steady, tap to refocus on the lesion, and retake.",
    "exposure_dark": "Retake advice: adjust lighting — use the dermoscope's full illumination or add room light — and retake.",
    "exposure_bright": "Retake advice: adjust lighting — reduce the light or angle it away so nothing is blown out to white — and retake.",
    "glare": "Retake advice: use immersion fluid or polarized mode, or change the light angle, to remove the glare.",
    "hair": "Retake advice: clip, part or wet the hair so it does not cover the lesion, then retake.",
    "fov": "Retake advice: center the lesion and press the scope flat against the skin so the full circle is visible.",
}

REASON_TEMPLATES = {
    "blur": "Image appears out of focus (Laplacian variance {v:.1f}; {lvl} threshold {t:.1f})",
    "exposure_dark": "Under-exposed: mean lightness L* {v:.1f} ({lvl} threshold {t:.1f})",
    "exposure_bright": "Over-exposed: {v:.1f}% of field of view is clipped to white ({lvl} threshold {t:.1f}%)",
    "glare": "Specular glare covers {v:.2f}% of field of view ({lvl} threshold {t:.2f}%)",
    "hair": "Hair/occluding structures cover {v:.1f}% of field of view ({lvl} threshold {t:.1f}%)",
    "fov": "Only {v:.1f}% of the frame is usable; dermoscope vignette/obstruction ({lvl} threshold {t:.1f}%)",
}


def _rgb_to_lab_l(rgb: np.ndarray) -> np.ndarray:
    """CIE L* (0-100) from sRGB in [0, 1]."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    f = np.where(y > 0.008856, np.cbrt(y), 7.787 * y + 16 / 116)
    return 116 * f - 16


def compute_metrics(rgb: np.ndarray) -> dict:
    """Raw quality metrics for one image (float32 RGB in [0,1] at WORK_SIZE)."""
    mask = fov_mask(rgb)
    n_fov = max(int(mask.sum()), 1)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    # Blur: variance of Laplacian inside an eroded FOV (avoids the vignette edge).
    lap = ndi.laplace(gray * 255.0)
    inner = ndi.binary_erosion(mask, iterations=5)
    blur = float(lap[inner].var()) if inner.any() else 0.0

    # Exposure.
    L = _rgb_to_lab_l(rgb)[mask]
    pct_dark = 100.0 * float((L < DARK_L).mean())
    pct_bright = 100.0 * float((L > BRIGHT_L).mean())

    # Glare: bright, desaturated pixels that also stand out from their neighbourhood (white
    # top-hat), so uniformly pale skin is not counted; opened to remove speckle.
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    tophat = gray - ndi.grey_opening(gray, size=(GLARE_KERNEL, GLARE_KERNEL))
    glare_px = (mx > GLARE_V_MIN) & (sat < GLARE_S_MAX) & (tophat > GLARE_RESPONSE) & mask
    glare_px = ndi.binary_opening(glare_px, structure=np.ones((3, 3), bool))
    glare = 100.0 * glare_px.sum() / n_fov

    # Hair: morphological black-hat picks thin dark structures (DullRazor-style).
    blackhat = ndi.grey_closing(gray, size=(HAIR_KERNEL, HAIR_KERNEL)) - gray
    hair = 100.0 * float(((blackhat > HAIR_RESPONSE) & mask).sum()) / n_fov

    fov = 100.0 * mask.mean()

    return {
        "blur": blur,
        "exposure_dark": float(L.mean()) if L.size else 0.0,
        "pct_dark": pct_dark,
        "exposure_bright": pct_bright,
        "glare": float(glare),
        "hair": hair,
        "fov": float(fov),
        "mean_L": float(L.mean()) if L.size else 0.0,
    }


def _severity(value, warn, fail, higher_is_worse) -> float:
    if not higher_is_worse:
        value, warn, fail = -value, -warn, -fail
    if value <= warn:
        return 0.0
    if value >= fail or fail == warn:
        return 1.0
    return float((value - warn) / (fail - warn))


def _flag(value, warn, fail, higher_is_worse) -> str:
    worse = (lambda a, b: a >= b) if higher_is_worse else (lambda a, b: a <= b)
    if worse(value, fail):
        return "fail"
    if worse(value, warn):
        return "warn"
    return "ok"


class ImageQualityAgent:
    def __init__(self, thresholds: dict | None = None, thresholds_path: Path = DEFAULT_THRESHOLDS):
        if thresholds is None:
            thresholds = json.loads(Path(thresholds_path).read_text())["thresholds"]
        missing = set(METRICS) - set(thresholds)
        if missing:
            raise ValueError(f"Thresholds missing for checks: {sorted(missing)}")
        self.thresholds = thresholds

    def assess_array(self, image_id: str, rgb: np.ndarray, t0: float | None = None) -> QualityReport:
        t0 = time.perf_counter() if t0 is None else t0
        m = compute_metrics(rgb)
        checks, reasons, severities = {}, [], []
        for name, hiw in METRICS.items():
            thr = self.thresholds[name]
            v = m[name]
            sev = _severity(v, thr["warn"], thr["fail"], hiw)
            flag = _flag(v, thr["warn"], thr["fail"], hiw)
            extras = {"mean_L": m["mean_L"], "pct_dark": m["pct_dark"]} if name.startswith("exposure") else {}
            checks[name] = CheckResult(name, v, thr["warn"], thr["fail"], hiw, sev, flag, extras).__dict__
            severities.append(sev)
            if flag != "ok":
                t = thr[flag]
                reasons.append(REASON_TEMPLATES[name].format(v=v, lvl=flag.upper(), t=t))
                reasons.append(RETAKE_ADVICE[name])
        flags = [c["flag"] for c in checks.values()]
        status = "FAIL" if "fail" in flags else "WARN" if "warn" in flags else "PASS"
        if not reasons:
            reasons.append("All quality checks within the training-set normal range")
        return QualityReport(
            image_id=image_id, status=status, quality_score=round(1.0 - max(severities), 4),
            checks=checks, reasons=reasons,
            elapsed_ms=round(1000 * (time.perf_counter() - t0), 1),
        ).validate()

    def assess(self, image_id: str, path) -> QualityReport:
        t0 = time.perf_counter()
        try:
            rgb = to_work_array(load_rgb(path))
        except Exception as e:  # unreadable/corrupt file -> explicit ERROR, never dropped
            return QualityReport(
                image_id=image_id, status="ERROR", quality_score=None, checks={},
                reasons=[f"Image could not be read: {type(e).__name__}: {e}"],
                elapsed_ms=round(1000 * (time.perf_counter() - t0), 1),
            ).validate()
        return self.assess_array(image_id, rgb, t0)
