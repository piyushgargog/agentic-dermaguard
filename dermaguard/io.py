"""Image loading and field-of-view (FOV) masking shared by both agents."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# All quality metrics are computed at this resolution so thresholds are comparable
# across images (HAM10000 is natively 600x450).
WORK_SIZE = (600, 450)
# A pixel is "vignette black" if its brightest channel is below this (0-255).
VIGNETTE_MAX = 20


def load_rgb(path) -> Image.Image:
    """Open an image fully (forces decode so corrupt files fail here) as RGB."""
    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


def to_work_array(img: Image.Image) -> np.ndarray:
    if img.size != WORK_SIZE:
        img = img.resize(WORK_SIZE, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def fov_mask(rgb: np.ndarray) -> np.ndarray:
    """True where the pixel is inside the usable field of view.

    The dermoscope vignette is the set of near-black regions connected to the image
    border; dark lesion pixels in the interior are kept.
    """
    dark = rgb.max(axis=2) < VIGNETTE_MAX / 255.0
    labels, n = ndi.label(dark)
    if n == 0:
        return np.ones(dark.shape, bool)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border > 0]
    vignette = np.isin(labels, border)
    return ~vignette
