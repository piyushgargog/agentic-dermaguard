"""Image loading and field-of-view (FOV) masking shared by both agents."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# All quality metrics are computed at this resolution so thresholds are comparable
# across images (HAM10000 is natively 600x450).
WORK_SIZE = (600, 450)
# A pixel is "vignette black" if its brightest channel is below this (0-255).
VIGNETTE_MAX = 20


# Modes whose samples are wider than 8 bits. Converting them with
# Image.convert("RGB") keeps only the low byte (a mid-grey 32896 becomes
# 255), so they are scaled by their full range instead (issue #98).
_WIDE_MODES = {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}


def _is_adobe_cmyk_jpeg(im: Image.Image) -> bool:
    """True for Adobe-authored CMYK JPEGs, whose channel values are stored
    inverted (the APP14 'Adobe' marker). Pillow does not undo that inversion,
    so a plain convert("RGB") renders them as near-black (issue #98)."""
    if im.format != "JPEG" or im.mode != "CMYK":
        return False
    return any(seg == "APP14" and data.startswith(b"Adobe")
               for seg, data in getattr(im, "applist", []))


def _scale_wide_to_8bit(im: Image.Image) -> Image.Image:
    """Scale a >8-bit grayscale image to 8-bit by its full sample range.

    uint16 samples divide by 257 (65535 -> 255 exactly); int32 samples are
    assumed to hold a 16-bit range and clip to it; float samples are assumed
    to be in [0, 1]. Anything else falls back to Pillow's conversion."""
    arr = np.asarray(im)
    if arr.dtype == np.uint16:
        out = (arr // 257).astype(np.uint8)
    elif arr.dtype == np.int32:
        out = (np.clip(arr, 0, 65535) // 257).astype(np.uint8)
    elif arr.dtype == np.float32:
        out = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    else:
        return im.convert("L")
    return Image.fromarray(out, "L")


def to_rgb8(im: Image.Image, adobe_cmyk: bool = False) -> Image.Image:
    """Normalize any Pillow image to 8-bit RGB without corrupting samples:
    CMYK converts with the Adobe inversion undone for Adobe JPEGs (the
    caller detects that on the opened file — a transposed copy no longer
    carries the format/marker); >8-bit modes are scaled by range, never
    truncated to their low byte."""
    if im.mode == "RGB":
        return im.copy()  # detach from the caller's (about to close) file
    if im.mode in _WIDE_MODES:
        return _scale_wide_to_8bit(im).convert("RGB")
    if im.mode == "CMYK":
        if adobe_cmyk:
            arr = 255 - np.asarray(im, dtype=np.uint8)
            im = Image.fromarray(arr, "CMYK")
        return im.convert("RGB")
    return im.convert("RGB")


def load_rgb(path) -> Image.Image:
    """Open an image fully (forces decode so corrupt files fail here) as RGB.

    EXIF orientation is applied before anything measures the pixels, so a
    sideways phone photo is processed in its displayed orientation and
    dimensions (issue #98)."""
    with Image.open(path) as im:
        im.load()
        adobe_cmyk = _is_adobe_cmyk_jpeg(im)
        # Transpose ONLY when an Orientation tag other than 1 is present
        # (issue #98): for the overwhelming majority of images (all of
        # HAM10000) this is an identity and the pixels pass through untouched.
        orientation = im.getexif().get(274)  # 0x0112 Orientation
        oriented = ImageOps.exif_transpose(im) if orientation not in (None, 1) else im
        return to_rgb8(oriented, adobe_cmyk=adobe_cmyk)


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
