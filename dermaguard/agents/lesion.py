"""A3 Lesion Analysis Agent: hand-crafted ABCD-style features from the image.

Contract: docs/LEVEL2_AGENTS.md (#52), issue #53. Output: schemas.LesionReport.
The agent segments the lesion inside the field of view, measures the features
below, and — only when a model fitted on the TRAIN split exists
(configs/lesion_model.json, produced by scripts/15_fit_lesion_model.py) —
turns them into a suspicion score: a logistic-regression estimate of
P(high-risk class: mel/bcc/akiec) from image features alone. It is an
experimental image-analysis score, NOT a diagnosis, and it is reported with
its own honest measure (eval AUC for high-risk vs the rest, printed by
scripts/16_run_lesion.py) separately from the diagnosis ensemble's metrics.

Feature table (every feature the report carries):

| feature            | formula / method                                   | range    | what it means |
|--------------------|----------------------------------------------------|----------|---------------|
| asymmetry          | mean XOR area after flipping the mask about both   | 0..1     | ABCD "A": lesions |
|                    | principal axes, divided by lesion area             |          | asymmetric in    |
|                    |                                                    |          | shape/colour are |
|                    |                                                    |          | more concerning  |
| border_irregularity| compactness = perimeter^2 / (4 * pi * area)        | >= 1     | ABCD "B": 1.0 is |
|                    | (perimeter = area - eroded area)                   |          | a perfect circle;|
|                    |                                                    |          | jagged borders   |
|                    |                                                    |          | score higher     |
| radial_roughness   | std / mean of centroid-to-boundary distances       | >= 0     | border waviness  |
|                    |                                                    |          | beyond overall   |
|                    |                                                    |          | compactness      |
| color_variation    | mean of the std of L*, a*, b* inside the lesion    | >= 0     | ABCD "C": many   |
|                    | (CIE Lab units)                                    |          | shades spread    |
| n_colors           | how many of the 6 dermoscopic colours (white, red, | 0..6     | ABCD "C": more   |
|                    | light brown, dark brown, blue-gray, black) cover   |          | distinct colours |
|                    | >= 5% of the lesion (nearest reference colour)     |          | is more atypical |
| area_frac          | lesion pixels / FOV pixels                         | 0..1     | lesion size in   |
|                    |                                                    |          | the field of view|
| eccentricity       | sqrt(1 - lambda_min / lambda_max) of the mask's    | 0..<1    | elongation: 0 is |
|                    | second central moments                             |          | round, ~1 a line |
| diameter_px        | equivalent-circle diameter and max boundary span,  | px       | ABCD "D" in      |
|                    | in pixels at the 600x450 work size                 |          | pixels only: no  |
| diameter_mm        | always None — the images carry no scale reference, | None     | millimetres      |
|                    | so a millimetre diameter would be invented         |          | cannot be stated |
| contour            | outer boundary of the chosen mask (boundary        | list of  | explainability   |
|                    | tracing), evenly subsampled to at most 64 points,  | [x, y]   | (#75): the web   |
|                    | as [x, y] pairs normalized to [0, 1] of the image; | or None  | report draws it  |
|                    | None when there is no usable mask                  |          | over the image   |

Segmentation: blurred L* -> Otsu inside the FOV -> lesion is the darker side
(if that side's area is implausible, the brighter side is tried and the more
plausible one kept) -> largest component that does not mostly touch the
border -> fill holes. Segmentation is declared failed when the lesion covers
< 1% or > 80% of the FOV.

Reliability (contract): if any reliability flag is present the score is
suppressed — suspicion_score None, level UNKNOWN — because a number computed
from a lesion we cannot see whole, or through heavy hair/glare, would be
false precision. Flags: segmentation_failed, image_unreadable,
lesion_touches_border, hair_occlusion / glare_occlusion (A1 check at FAIL
severity), model_not_fitted (features still reported; no score exists yet).

Limitations, stated plainly: Otsu segmentation is a heuristic and fails on
low-contrast lesions; the six-colour test uses fixed reference colours, not a
learned palette; features are computed at a fixed 600x450 working size. The
fitted score is only as good as its train fit and is never tuned on eval.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from ..io import fov_mask, load_rgb, to_work_array
from ..schemas import LesionReport


def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0..1 float) -> CIE L*a*b* (D65). Implemented locally: the project
    does not depend on scikit-image, and this conversion is standard math."""
    arr = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = arr @ np.array([[0.4124, 0.3576, 0.1805],
                          [0.2126, 0.7152, 0.0722],
                          [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])          # D65 white point
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold: the between-bin split maximising between-class
    variance (the standard formulation, splits fall between histogram bins
    so no bin is counted in both classes)."""
    hist, edges = np.histogram(values, bins=bins)
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    w_below = np.cumsum(hist)                       # class 0: bins <= i
    w_above = np.cumsum(hist[::-1])[::-1]           # class 1: bins >= i
    mu_below = np.cumsum(hist * centers)
    mu_above = np.cumsum((hist * centers)[::-1])[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        m_below = np.where(w_below > 0, mu_below / np.maximum(w_below, 1), 0)
        m_above = np.where(w_above > 0, mu_above / np.maximum(w_above, 1), 0)
        between = w_below[:-1] * w_above[1:] * (m_below[:-1] - m_above[1:]) ** 2
    return float(centers[int(np.nanargmax(between))])


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL = ROOT / "configs" / "lesion_model.json"

# Feature order used by the fitted logistic model (scripts/15 writes the same).
FEATURES = ("asymmetry", "border_irregularity", "radial_roughness",
            "color_variation", "n_colors", "area_frac", "eccentricity")

MIN_AREA_FRAC, MAX_AREA_FRAC = 0.01, 0.80     # segmentation plausibility band
BORDER_TOUCH_FRAC = 0.02                      # >2% of lesion edge on the FOV rim
COLOR_MIN_FRAC = 0.05                         # a colour needs 5% of the lesion
# Reference colours for the six dermoscopic colours (RGB, 0-255) — fixed,
# documented approximations, not a learned palette.
DERM_COLORS = {
    "white": (240, 240, 240), "red": (165, 40, 35),
    "light_brown": (180, 130, 80), "dark_brown": (100, 65, 35),
    "blue_gray": (110, 125, 145), "black": (30, 30, 30),
}


def segment_lesion(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (lesion mask, FOV mask, info) at the work size.

    info carries the area fraction and whether the chosen component mostly
    touches the border (its rim pixels are the majority of its perimeter).
    """
    fov = fov_mask(rgb)
    lab = rgb2lab(rgb)
    lightness = ndi.gaussian_filter(lab[..., 0], sigma=2.0)
    inside = lightness[fov]
    thr = otsu_threshold(inside) if inside.size else 0.0

    def candidate(mask: np.ndarray) -> tuple[np.ndarray, float]:
        mask = mask & fov
        labels, n = ndi.label(mask)
        if n == 0:
            return mask, 0.0
        sizes = ndi.sum_labels(mask, labels, index=range(1, n + 1))
        order = np.argsort(-sizes)
        rim = _rim_mask(fov)
        rejected_touch = 0.0
        for idx in order:
            comp = labels == idx + 1
            perim = comp & ~ndi.binary_erosion(comp)
            touches = float((perim & rim).sum()) / max(float(perim.sum()), 1.0)
            if touches < 0.5:                      # not mostly border: take it
                # A larger rim-dominated component was rejected above: it was
                # very likely the lesion running off-frame, so propagate its
                # border contact — the chosen fragment must not be scored as
                # if it were the whole lesion.
                return ndi.binary_fill_holes(comp) & fov, max(touches, rejected_touch)
            rejected_touch = max(rejected_touch, touches)
        largest = labels == order[0] + 1           # everything touches: largest
        perim = largest & ~ndi.binary_erosion(largest)
        touches = float((perim & rim).sum()) / max(float(perim.sum()), 1.0)
        return ndi.binary_fill_holes(largest) & fov, touches

    dark, t_dark = candidate(lightness <= thr)
    frac = float(dark.sum()) / max(float(fov.sum()), 1.0)
    info = {"area_frac": frac, "border_touch_frac": t_dark}
    if not (MIN_AREA_FRAC <= frac <= MAX_AREA_FRAC):
        bright, t_bright = candidate(lightness > thr)
        frac_b = float(bright.sum()) / max(float(fov.sum()), 1.0)
        if _plausibility(frac_b) < _plausibility(frac):
            return bright, fov, {"area_frac": frac_b, "border_touch_frac": t_bright}
    return dark, fov, info


def _plausibility(frac: float) -> float:
    """Distance outside the plausible band (0 when inside it)."""
    return max(MIN_AREA_FRAC - frac, 0.0) + max(frac - MAX_AREA_FRAC, 0.0)


def _rim_mask(fov: np.ndarray) -> np.ndarray:
    """FOV pixels adjacent to outside-the-FOV or to the image edge."""
    eroded = ndi.binary_erosion(fov, border_value=0)
    return fov & ~eroded


def mask_features(rgb: np.ndarray, mask: np.ndarray, fov: np.ndarray) -> dict:
    """ABCD-style features of one lesion mask. Pure geometry/colour math."""
    area = float(mask.sum())
    lab = rgb2lab(rgb)
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()

    # Asymmetry about both principal axes THROUGH THE CENTROID: place the
    # mask's bounding box on a canvas with the centroid at its centre, then
    # rotate about that centre and flip both ways (flipping the raw image
    # would mirror about the image centre instead — an off-centre symmetric
    # lesion would score as maximally asymmetric).
    mu20 = float(((xs - cx) ** 2).mean())
    mu02 = float(((ys - cy) ** 2).mean())
    mu11 = float(((xs - cx) * (ys - cy)).mean())
    theta = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = mask[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    side = 2 * max(crop.shape) + 2
    canvas = np.zeros((side, side), dtype=np.uint8)
    oy, ox = side // 2 - int(round(cy - y0)), side // 2 - int(round(cx - x0))
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    rotated = ndi.rotate(canvas, -math.degrees(theta), reshape=False, order=0) > 0
    ra = float(rotated.sum()) or area
    asym = float(np.clip(0.5 * (np.logical_xor(rotated, np.fliplr(rotated)).sum() / ra
                                + np.logical_xor(rotated, np.flipud(rotated)).sum() / ra), 0, 1))

    eroded = ndi.binary_erosion(mask)
    perimeter = area - float(eroded.sum())
    compactness = float(perimeter ** 2 / (4 * math.pi * area)) if area else 0.0
    boundary = mask & ~eroded
    by, bx = np.nonzero(boundary)
    dists = np.hypot(by - cy, bx - cx)
    roughness = float(dists.std() / dists.mean()) if dists.size and dists.mean() else 0.0

    vals = lab[mask]
    stds = vals.std(axis=0)
    pixels = (rgb[mask] * 255).astype(np.float64)
    refs = np.array(list(DERM_COLORS.values()), dtype=np.float64)
    nearest = np.argmin(((pixels[:, None, :] - refs[None]) ** 2).sum(axis=2), axis=1)
    colors = [name for i, name in enumerate(DERM_COLORS)
              if float((nearest == i).mean()) >= COLOR_MIN_FRAC]

    cov = np.array([[mu20, mu11], [mu11, mu02]])
    eig = np.clip(np.linalg.eigvalsh(cov), 0, None)
    ecc = float(math.sqrt(1 - eig[0] / eig[1])) if eig[1] > 0 else 0.0
    if len(by) > 400:                              # cap the pairwise span cost
        sel = np.linspace(0, len(by) - 1, 400).astype(int)
        by, bx = by[sel], bx[sel]
    span = float(np.hypot(by[:, None] - by[None], bx[:, None] - bx[None]).max()) if len(by) else 0.0

    return {
        "asymmetry": round(asym, 4),
        "border_irregularity": round(compactness, 4),
        "radial_roughness": round(roughness, 4),
        "color_variation": round(float(stds.mean()), 4),
        "color_std_L": round(float(stds[0]), 4),
        "color_std_a": round(float(stds[1]), 4),
        "color_std_b": round(float(stds[2]), 4),
        "n_colors": len(colors),
        "colors_present": colors,
        "area_frac": round(area / max(float(fov.sum()), 1.0), 4),
        "eccentricity": round(ecc, 4),
        "diameter_px": round(max(math.sqrt(4 * area / math.pi), span), 1),
        "diameter_mm": None,                       # no scale reference exists
    }


def _trace_boundary(mask: np.ndarray) -> list[tuple[int, int]]:
    """Ordered outer boundary of a binary mask (Moore-neighbour tracing).

    Starts at the topmost-then-leftmost mask pixel and walks the outer edge.
    Implemented locally: the project depends on neither scikit-image nor
    OpenCV. Lesion masks are filled blobs, so the simple stop rule (back at
    the start pixel) is sufficient."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    start = (int(ys.min()), int(xs[ys == ys.min()].min()))
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    boundary = [start]
    p, back = start, 6                       # entered start from the west
    while True:
        step = None
        for k in range(1, 9):
            d = (back + k) % 8
            q = (p[0] + dirs[d][0], p[1] + dirs[d][1])
            if 0 <= q[0] < h and 0 <= q[1] < w and mask[q]:
                step = (q, d)
                break
        if step is None:
            break                            # isolated single pixel
        q, d = step
        if q == start and len(boundary) > 1:
            break
        boundary.append(q)
        back = (d + 4) % 8                   # direction from q back to p
        p = q
    return boundary


def mask_contour(mask: np.ndarray, max_points: int = 64) -> list | None:
    """The mask's outer boundary as a polygon for the report (#75):
    [[x, y], ...] with coordinates normalized to [0, 1] of the image frame
    (pixel centres), evenly subsampled to at most max_points points.
    None when the mask is empty or too small to outline (< 3 points)."""
    if mask is None or not mask.any():
        return None
    ring = _trace_boundary(mask)
    if len(ring) < 3:
        return None
    if len(ring) > max_points:
        idx = np.unique(np.linspace(0, len(ring) - 1, max_points).round().astype(int))
        ring = [ring[i] for i in idx]
    h, w = mask.shape
    return [[round((x + 0.5) / w, 4), round((y + 0.5) / h, 4)] for y, x in ring]


class LesionAnalysisAgent:
    """A3: ABCD features + train-fitted suspicion score + reliability flags."""

    def __init__(self, model_path=DEFAULT_MODEL):
        self.model = None
        path = Path(model_path) if model_path else None
        if path is not None and path.exists():
            self.model = json.loads(path.read_text())

    # -- scoring -------------------------------------------------------------
    def _score(self, feats: dict) -> float:
        m = self.model
        logit = float(m["intercept"])
        for i, name in enumerate(m["features"]):
            std = m["feature_stds"][i] or 1.0
            logit += m["coefficients"][i] * (float(feats[name]) - m["feature_means"][i]) / std
        return 1.0 / (1.0 + math.exp(-logit))

    def _level(self, score: float) -> str:
        p = self.model["level_percentiles"]
        return "HIGH" if score >= p["p90"] else "MODERATE" if score >= p["p50"] else "LOW"

    def _percentile_note(self, name: str, value: float) -> Optional[str]:
        pct = (self.model or {}).get("feature_percentiles", {}).get(name)
        if not pct:
            return None
        if value >= pct["p90"]:
            return "higher than 90% of training lesions"
        if value >= pct["p50"]:
            return "above the training median"
        return "below the training median"

    # -- main entry ------------------------------------------------------------
    def analyze(self, image_id: str, path, quality=None) -> LesionReport:
        flags: list[str] = []
        reasons: list[str] = []
        try:
            rgb = to_work_array(load_rgb(path))
        except Exception:
            return LesionReport(image_id, {"contour": None}, None, "UNKNOWN",
                                ["image_unreadable"],
                                ["The image could not be read, so no lesion "
                                 "features were measured."]).validate()

        mask, fov, info = segment_lesion(rgb)
        area_frac = info["area_frac"]
        if not (MIN_AREA_FRAC <= area_frac <= MAX_AREA_FRAC):
            flags.append("segmentation_failed")
        if info["border_touch_frac"] > BORDER_TOUCH_FRAC:
            flags.append("lesion_touches_border")

        q = quality.to_dict() if hasattr(quality, "to_dict") else (quality or {})
        checks = q.get("checks", {}) if isinstance(q, dict) else {}
        for check, flag in (("hair", "hair_occlusion"), ("glare", "glare_occlusion")):
            if checks.get(check, {}).get("flag") == "fail":
                flags.append(flag)

        feats: dict = {}
        if "segmentation_failed" not in flags:
            feats = mask_features(rgb, mask, fov)
            # Explainability (#75): the outline of exactly the mask the
            # features above were measured on. Not a model feature — the
            # fitted score never reads it, so scores are unchanged.
            feats["contour"] = mask_contour(mask)
        else:
            feats = {"contour": None}        # no usable mask -> no outline

        score: Optional[float] = None
        level = "UNKNOWN"
        if feats and self.model is None:
            flags.append("model_not_fitted")
            reasons.append("Features were measured, but no suspicion model has "
                           "been fitted yet (scripts/15_fit_lesion_model.py, "
                           "train split only), so no score is reported.")
        if feats and self.model is not None and not flags:
            score = round(self._score(feats), 4)
            level = self._level(score)
            reasons.append(f"Suspicion {level} (score {score:.2f}): logistic model "
                           "on ABCD features, fitted on the train split only.")
            for name, label in (("asymmetry", "Asymmetry"),
                                ("border_irregularity", "Border irregularity"),
                                ("color_variation", "Colour variation")):
                note = self._percentile_note(name, feats[name])
                if note:
                    reasons.append(f"{label} {feats[name]} — {note}.")
            if feats["n_colors"] >= 3:
                reasons.append(f"{feats['n_colors']} dermoscopic colours present "
                               f"({', '.join(feats['colors_present'])}).")
        if "segmentation_failed" in flags:
            reasons.append(f"Segmentation is not trustworthy here (lesion covers "
                           f"{area_frac:.0%} of the field of view), so no features "
                           "or score are reported.")
        if "lesion_touches_border" in flags:
            reasons.append("The lesion runs off the edge of the field of view, so "
                           "its full shape cannot be measured.")
        if "hair_occlusion" in flags or "glare_occlusion" in flags:
            reasons.append("Heavy hair/glare over the lesion (quality agent) makes "
                           "feature extraction unreliable.")
        if score is None and level == "UNKNOWN" and feats:
            reasons.append("Score withheld (level UNKNOWN): reliability flags "
                           "present — see reliability_flags.")
        return LesionReport(image_id, feats, score, level, flags, reasons).validate()
