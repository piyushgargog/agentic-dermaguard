"""Tests for A3 v2 (issue #110): multi-channel segmentation coverage and
the three dermoscopy cues (blue-white veil, pigment network, globules).

Synthetic fixtures only:
  * a lesion whose L* sits between two skin tones under split lighting —
    the L*-only segmentation comes back rim-flagged/withheld, the a*
    channel separates the lesion cleanly and v2 scores it
  * a blue-gray lesion -> blue_white_veil near 1; a dark brown one -> near 0
  * a lesion with five drawn dark dots -> globule_count counts them; a
    uniform lesion -> 0
  * a crosshatch (reticular) lesion -> pigment_network well above a
    uniform lesion, which has no strong internal texture and reads 0
  * the dark-frame fixture: the background skin must never be promoted to
    "the lesion" by the multi-channel rescue (background-signature guard)

Run:  python -m unittest tests.test_lesion_v2 -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.agents.lesion import FEATURES, LesionAnalysisAgent  # noqa: E402

SKIN = (222, 184, 148)
DARK = (88, 56, 36)


def _save(img: Image.Image, name: str) -> Path:
    path = Path(tempfile.mkdtemp()) / name
    img.save(path)
    return path


def split_lighting_lesion() -> Path:
    """Dark skin (L* 41) on 88% of the frame, light skin (L* 86) on the
    rest; the lesion (L* 63, a* 33) sits between them in lightness, so the
    L* Otsu split cannot isolate it, but a* separates it cleanly."""
    img = Image.new("RGB", (600, 450), (120, 92, 68))
    d = ImageDraw.Draw(img)
    d.rectangle([528, 0, 599, 449], fill=(240, 210, 180))
    d.ellipse([240, 180, 360, 270], fill=(215, 130, 130))  # centre (300, 225)
    return _save(img, "split.png")


def veil_lesion() -> Path:
    img = Image.new("RGB", (600, 450), SKIN)
    ImageDraw.Draw(img).ellipse([225, 150, 375, 300], fill=(110, 125, 145))
    return _save(img, "veil.jpg")


def round_lesion() -> Path:
    img = Image.new("RGB", (600, 450), SKIN)
    ImageDraw.Draw(img).ellipse([225, 150, 375, 300], fill=DARK)
    return _save(img, "round.jpg")


def globule_lesion() -> Path:
    img = Image.new("RGB", (600, 450), SKIN)
    d = ImageDraw.Draw(img)
    d.ellipse([200, 125, 400, 325], fill=(150, 105, 70))
    for x, y in [(250, 180), (320, 170), (290, 240), (350, 260), (240, 270)]:
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(25, 25, 25))
    return _save(img, "globules.jpg")


def network_lesion() -> Path:
    img = Image.new("RGB", (600, 450), SKIN)
    d = ImageDraw.Draw(img)
    d.ellipse([200, 125, 400, 325], fill=(170, 125, 85))
    for x in range(215, 400, 18):
        d.line([x, 125, x, 325], fill=(90, 60, 35), width=3)
    for y in range(140, 325, 18):
        d.line([200, y, 400, y], fill=(90, 60, 35), width=3)
    return _save(img, "network.jpg")


def uniform_lesion() -> Path:
    img = Image.new("RGB", (600, 450), SKIN)
    ImageDraw.Draw(img).ellipse([200, 125, 400, 325], fill=(170, 125, 85))
    return _save(img, "uniform.jpg")


def frame_image() -> Path:
    img = Image.new("RGB", (600, 450), SKIN)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 599, 29], fill=DARK)
    d.rectangle([0, 420, 599, 449], fill=DARK)
    d.rectangle([0, 0, 29, 449], fill=DARK)
    d.rectangle([570, 0, 599, 449], fill=DARK)
    d.ellipse([255, 180, 345, 270], fill=DARK)
    return _save(img, "frame.jpg")


def fake_model(tmp: Path) -> Path:
    model = {
        "features": list(FEATURES),
        "coefficients": [0.0] * len(FEATURES),
        "intercept": 0.0,
        "feature_means": [0.0] * len(FEATURES),
        "feature_stds": [1.0] * len(FEATURES),
        "level_percentiles": {"p50": 0.4, "p90": 0.9},
        "feature_percentiles": {},
        "fitted_on": {"split": "synthetic", "n_used": 0, "n_skipped": 0,
                      "n_high_risk": 0},
    }
    path = tmp / "lesion_model.json"
    path.write_text(json.dumps(model))
    return path


def _legacy_v1_mask(rgb):
    """The v1 segmentation construction, replicated from primitives: blurred
    L*, Otsu, dark side then bright side, largest component that is not
    mostly on the rim, fill holes. No closing anywhere."""
    from scipy import ndimage as ndi

    from dermaguard.agents.lesion import _rim_mask, otsu_threshold, rgb2lab

    lab = rgb2lab(rgb)
    fov = lab[..., 0] > 8.0
    work = ndi.gaussian_filter(lab[..., 0].copy(), sigma=2.0)
    inside = work[fov]
    thr = otsu_threshold(inside) if inside.size else 0.0

    def candidate(raw0):
        raw = raw0 & fov
        labels, n = ndi.label(raw)
        if n == 0:
            return raw, 0.0
        rim = _rim_mask(fov)
        sizes = ndi.sum(raw, labels, index=np.arange(1, n + 1))
        order = np.argsort(-sizes)
        fallback = int(order[0]) + 1
        for idx in order:
            lab_id = int(idx) + 1
            comp = labels == lab_id
            per = int(comp.sum())
            rim_share = float((comp & rim).sum()) / per if per else 0.0
            if rim_share < 0.5:
                mask = ndi.binary_fill_holes(comp)
                return mask, float(mask.sum()) / float(fov.sum())
            fallback = lab_id
        mask = ndi.binary_fill_holes(labels == fallback)
        return mask, float(mask.sum()) / float(fov.sum())

    primary, area = candidate(work <= thr)
    if 0.01 <= area <= 0.80:
        return primary
    return candidate(work > thr)[0]


class LesionV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.no_model = LesionAnalysisAgent(model_path=Path("does-not-exist.json"))

    def test_multichannel_rescue_scores_split_lighting_lesion(self):
        rep = self.no_model.analyze("split", split_lighting_lesion())
        self.assertNotIn("segmentation_failed", rep.reliability_flags)
        self.assertNotIn("lesion_touches_border", rep.reliability_flags)
        self.assertTrue(rep.features)
        # the drawn ellipse is pi*60*45 / (600*450) = 0.0314 of the frame
        self.assertAlmostEqual(rep.features["area_frac"], 0.0314, delta=0.01)

    def test_blue_white_veil(self):
        veil = self.no_model.analyze("veil", veil_lesion())
        self.assertGreater(veil.features["blue_white_veil"], 0.9)
        plain = self.no_model.analyze("round", round_lesion())
        self.assertLess(plain.features["blue_white_veil"], 0.05)

    def test_globule_count(self):
        dotted = self.no_model.analyze("globules", globule_lesion())
        self.assertGreaterEqual(dotted.features["globule_count"], 4)
        uniform = self.no_model.analyze("uniform", uniform_lesion())
        self.assertEqual(uniform.features["globule_count"], 0)

    def test_pigment_network(self):
        net = self.no_model.analyze("network", network_lesion())
        self.assertGreater(net.features["pigment_network"], 0.4)
        uniform = self.no_model.analyze("uniform", uniform_lesion())
        self.assertLess(uniform.features["pigment_network"], 0.05)

    def test_background_is_never_the_lesion(self):
        tmp = Path(tempfile.mkdtemp())
        agent = LesionAnalysisAgent(model_path=fake_model(tmp))
        rep = agent.analyze("frame", frame_image())
        self.assertIn("lesion_touches_border", rep.reliability_flags)
        self.assertIsNone(rep.suspicion_score)

    def test_primary_path_is_byte_identical_to_v1(self):
        """PR #115 review: closing applies only to the a*/b* rescue
        candidates, so any image v1 could segment keeps its exact v1 mask —
        and therefore its exact score with the shipped model."""
        from dermaguard.agents.lesion import segment_lesion
        from dermaguard.io import load_rgb, to_work_array

        for fixture in (round_lesion, veil_lesion, globule_lesion):
            rgb = to_work_array(load_rgb(fixture()))
            mask, _, _ = segment_lesion(rgb)
            self.assertTrue(np.array_equal(mask, _legacy_v1_mask(rgb)),
                            fixture.__name__)

    def test_new_cues_are_model_features_and_score(self):
        for name in ("blue_white_veil", "pigment_network", "globule_count"):
            self.assertIn(name, FEATURES)
        tmp = Path(tempfile.mkdtemp())
        agent = LesionAnalysisAgent(model_path=fake_model(tmp))
        rep = agent.analyze("round", round_lesion())
        self.assertAlmostEqual(rep.suspicion_score, 0.5, places=3)  # sigmoid(0)
        for name in ("blue_white_veil", "pigment_network", "globule_count"):
            self.assertIn(name, rep.features)


if __name__ == "__main__":
    unittest.main()
