"""Counterfactual robustness probe for the Diagnosis Agent.

Re-runs the ensemble on small, clinically neutral changes of the same image and measures whether
the predicted class holds. This is not image quality (A1 asks "is the photo usable?"); it asks
"would the diagnosis survive a slightly different photo of the same lesion?". An unstable
prediction is a reliability signal for the Safety Agent. Stability under these changes is not
evidence of clinical validity.

Perturbations stay within normal photographic variation and avoid hue shifts, because lesion
colour is diagnostic: brightness ±8%, contrast ±8%, zoom ±8% (centre crop / reflect pad).
Each view runs without TTA (5x cheaper) and with the deployed class bias; the reference is the
unperturbed view through the same path, so only the perturbation differs.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance

from .labels import CLASSES

PERTURBATIONS = ("brightness+8%", "brightness-8%", "contrast+8%", "contrast-8%", "zoom_in_8%", "zoom_out_8%")


def _zoom(img: Image.Image, factor: float) -> Image.Image:
    w, h = img.size
    if factor > 1:  # zoom in: centre crop, resize back
        cw, ch = round(w / factor), round(h / factor)
        left, top = (w - cw) // 2, (h - ch) // 2
        return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BICUBIC)
    small = img.resize((round(w * factor), round(h * factor)), Image.BICUBIC)
    arr = np.asarray(small)
    pw, ph = w - arr.shape[1], h - arr.shape[0]
    arr = np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="reflect")
    return Image.fromarray(arr)


def perturb(img: Image.Image, name: str) -> Image.Image:
    if name.startswith("brightness"):
        return ImageEnhance.Brightness(img).enhance(1.08 if "+" in name else 0.92)
    if name.startswith("contrast"):
        return ImageEnhance.Contrast(img).enhance(1.08 if "+" in name else 0.92)
    if name == "zoom_in_8%":
        return _zoom(img, 1.08)
    if name == "zoom_out_8%":
        return _zoom(img, 1 / 1.08)
    raise ValueError(name)


def probe(ensemble, image: Image.Image) -> dict:
    """ensemble: dermaguard.ensemble.EnsembleDiagnosisAgent. image: original PIL RGB."""
    base, _ = ensemble.predict_probs(image, tta=False)
    ref = int(base.argmax())
    views = {}
    for name in PERTURBATIONS:
        p, _ = ensemble.predict_probs(perturb(image, name), tta=False)
        views[name] = p
    switched = [n for n, p in views.items() if int(p.argmax()) != ref]
    tv = max(0.5 * float(np.abs(p - base).sum()) for p in views.values())
    return {
        "reference_class": CLASSES[ref],
        "flip_rate": len(switched) / len(PERTURBATIONS),
        "switched_under": switched,
        "switched_to": {n: CLASSES[int(views[n].argmax())] for n in switched},
        "max_total_variation": round(tv, 4),
        "stable": not switched,
    }
