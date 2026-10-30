"""Tests for the A3 Lesion Analysis Agent (issue #53).

Synthetic fixtures only — no dataset, no fitted model file needed:
  * a symmetric round lesion -> low asymmetry, compactness near 1
  * an irregular multi-coloured lesion -> higher asymmetry/compactness,
    more colours than the round one
  * a blank image -> segmentation_failed, score None, level UNKNOWN
  * a corrupt file -> image_unreadable, UNKNOWN
  * a lesion running off the edge -> lesion_touches_border, score withheld
  * a fake fitted model (known coefficients) -> exact sigmoid score + levels
  * an A1 report with hair at FAIL -> hair_occlusion flag, score withheld

Run:  python -m unittest tests.test_lesion -v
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


def round_lesion() -> Path:
    rng = np.random.default_rng(2)
    base = np.zeros((450, 600, 3), dtype=np.int16) + np.array(SKIN)
    base += rng.integers(-4, 5, base.shape)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    ImageDraw.Draw(img).ellipse([225, 150, 375, 300], fill=DARK)  # r=75 circle
    return _save(img, "round.jpg")


def irregular_lesion() -> Path:
    rng = np.random.default_rng(3)
    base = np.zeros((450, 600, 3), dtype=np.int16) + np.array(SKIN)
    base += rng.integers(-4, 5, base.shape)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # jagged star-ish blob in dark brown, with a red patch and a black core
    pts = []
    for k in range(14):
        ang = 2 * np.pi * k / 14
        r = 95 if k % 2 == 0 else 45
        pts.append((300 + r * np.cos(ang), 225 + 0.8 * r * np.sin(ang)))
    d.polygon(pts, fill=DARK)
    d.ellipse([300, 190, 350, 240], fill=(165, 40, 35))
    d.ellipse([255, 235, 290, 265], fill=(25, 25, 25))
    return _save(img, "irregular.jpg")


def blank_image() -> Path:
    return _save(Image.new("RGB", (600, 450), SKIN), "blank.jpg")


def edge_lesion() -> Path:
    img = Image.new("RGB", (600, 450), SKIN)
    ImageDraw.Draw(img).ellipse([545, 165, 665, 285], fill=DARK)  # off right edge
    return _save(img, "edge.jpg")


def fake_model(tmp: Path, intercept=0.0, coef=None) -> Path:
    model = {
        "features": list(FEATURES),
        "coefficients": coef if coef is not None else [0.0] * len(FEATURES),
        "intercept": intercept,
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


class LesionAgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.no_model = LesionAnalysisAgent(model_path=Path("does-not-exist.json"))
        cls.round = cls.no_model.analyze("round", round_lesion())
        cls.irregular = cls.no_model.analyze("irregular", irregular_lesion())

    def test_round_lesion_low_asymmetry_and_compactness(self):
        f = self.round.features
        self.assertTrue(f, "features must be measured for a clean round lesion")
        self.assertLess(f["asymmetry"], 0.08)
        self.assertLess(f["border_irregularity"], 1.35)
        self.assertAlmostEqual(f["area_frac"], np.pi * 75 ** 2 / (600 * 450), delta=0.02)
        self.assertIsNone(f["diameter_mm"])  # no scale -> never invented

    def test_irregular_scores_higher_than_round(self):
        self.assertGreater(self.irregular.features["asymmetry"],
                           self.round.features["asymmetry"])
        self.assertGreater(self.irregular.features["border_irregularity"],
                           self.round.features["border_irregularity"])
        self.assertGreater(self.irregular.features["n_colors"],
                           self.round.features["n_colors"])

    def test_no_model_means_no_score_but_features_present(self):
        self.assertIn("model_not_fitted", self.round.reliability_flags)
        self.assertIsNone(self.round.suspicion_score)
        self.assertEqual(self.round.suspicion_level, "UNKNOWN")

    def test_blank_image_segmentation_failed(self):
        rep = self.no_model.analyze("blank", blank_image())
        self.assertIn("segmentation_failed", rep.reliability_flags)
        # #75: the only feature key on failure is the (empty) contour slot.
        self.assertEqual(rep.features, {"contour": None})
        self.assertIsNone(rep.suspicion_score)
        self.assertEqual(rep.suspicion_level, "UNKNOWN")

    def test_corrupt_file_is_unknown_not_crash(self):
        path = Path(tempfile.mkdtemp()) / "bad.jpg"
        path.write_bytes(b"this is not an image")
        rep = self.no_model.analyze("bad", path)
        self.assertIn("image_unreadable", rep.reliability_flags)
        self.assertEqual(rep.suspicion_level, "UNKNOWN")

    def test_border_touch_withholds_score(self):
        tmp = Path(tempfile.mkdtemp())
        agent = LesionAnalysisAgent(model_path=fake_model(tmp))
        rep = agent.analyze("edge", edge_lesion())
        self.assertIn("lesion_touches_border", rep.reliability_flags)
        self.assertIsNone(rep.suspicion_score)
        self.assertEqual(rep.suspicion_level, "UNKNOWN")

    def test_fake_model_exact_score_and_levels(self):
        tmp = Path(tempfile.mkdtemp())
        agent = LesionAnalysisAgent(model_path=fake_model(tmp, intercept=0.0))
        rep = agent.analyze("round", round_lesion())
        self.assertAlmostEqual(rep.suspicion_score, 0.5, places=3)  # sigmoid(0)
        self.assertEqual(rep.suspicion_level, "MODERATE")            # 0.4 <= .5 < .9
        hot = LesionAnalysisAgent(model_path=fake_model(tmp, intercept=3.0))
        rep = hot.analyze("round", round_lesion())
        self.assertEqual(rep.suspicion_level, "HIGH")                # sigmoid(3) > .9

    def test_hair_fail_from_quality_withholds_score(self):
        tmp = Path(tempfile.mkdtemp())
        agent = LesionAnalysisAgent(model_path=fake_model(tmp))
        quality = {"status": "FAIL",
                   "checks": {"hair": {"flag": "fail"}, "glare": {"flag": "ok"}}}
        rep = agent.analyze("round", round_lesion(), quality=quality)
        self.assertIn("hair_occlusion", rep.reliability_flags)
        self.assertIsNone(rep.suspicion_score)

    def test_contour_bbox_matches_ellipse(self):
        # Issue #75: the round fixture is the ellipse [225,150]-[375,300] in a
        # 600x450 image; the contour's bounding box must match it to ±3%.
        contour = self.round.features.get("contour")
        self.assertIsNotNone(contour)
        self.assertLessEqual(len(contour), 64)
        xs = [p[0] for p in contour]
        ys = [p[1] for p in contour]
        for got, want in ((min(xs), 225 / 600), (max(xs), 375 / 600),
                          (min(ys), 150 / 450), (max(ys), 300 / 450)):
            self.assertAlmostEqual(got, want, delta=max(0.03 * want, 0.01))
        for x, y in contour:
            self.assertTrue(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)

    def test_contour_none_without_mask_and_score_unchanged(self):
        from dermaguard.agents.lesion import FEATURES, mask_contour

        self.assertIsNone(mask_contour(np.zeros((10, 10), dtype=bool)))
        tiny = np.zeros((10, 10), dtype=bool)
        tiny[5, 5] = True
        self.assertIsNone(mask_contour(tiny))          # < 3 points: no polygon
        blank = self.no_model.analyze("blank", blank_image())
        self.assertIsNone(blank.features["contour"])   # no mask -> None, never invented
        self.assertNotIn("contour", FEATURES)          # not a model feature
        tmp = Path(tempfile.mkdtemp())
        agent = LesionAnalysisAgent(model_path=fake_model(tmp, intercept=0.0))
        rep = agent.analyze("round", round_lesion())
        self.assertAlmostEqual(rep.suspicion_score, 0.5, places=3)  # unchanged by #75
        self.assertIsNotNone(rep.features["contour"])

    def test_off_center_symmetric_lesion_stays_low_asymmetry(self):
        # Regression: flips/rotation must be about the lesion centroid, not
        # the image centre — an off-centre circle is still a circle.
        img = Image.new("RGB", (600, 450), SKIN)
        ImageDraw.Draw(img).ellipse([60, 40, 180, 160], fill=DARK)  # centre (120, 100)
        rep = self.no_model.analyze("offcenter", _save(img, "offcenter.jpg"))
        self.assertLess(rep.features["asymmetry"], 0.08)

    def test_rejected_rim_component_propagates_border_flag(self):
        # A dark frame (rim-dominated, rejected as the lesion) plus a small
        # interior circle (chosen): the frame's border contact must still
        # flag the case, so the fragment is never scored as a whole lesion.
        img = Image.new("RGB", (600, 450), SKIN)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 599, 29], fill=DARK)
        d.rectangle([0, 420, 599, 449], fill=DARK)
        d.rectangle([0, 0, 29, 449], fill=DARK)
        d.rectangle([570, 0, 599, 449], fill=DARK)
        d.ellipse([255, 180, 345, 270], fill=DARK)
        tmp = Path(tempfile.mkdtemp())
        agent = LesionAnalysisAgent(model_path=fake_model(tmp))
        rep = agent.analyze("frame", _save(img, "frame.jpg"))
        self.assertIn("lesion_touches_border", rep.reliability_flags)
        self.assertIsNone(rep.suspicion_score)

    def test_scripts_accept_normalized_label_column(self):
        # The repo's normalized splits carry the diagnosis in `label`
        # (scripts/01), not `dx`: the fit script must not demand --labels.
        import importlib.util

        import pandas as pd

        csv = Path(tempfile.mkdtemp()) / "train.csv"
        csv.write_text("image_id,label,path\nISIC_1,mel,x.jpg\n")
        spec = importlib.util.spec_from_file_location(
            "fit15", ROOT / "scripts" / "15_fit_lesion_model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        df = mod.load_labels(csv, None)
        self.assertEqual(mod.label_column(df), "label")
        self.assertEqual(df["label"].iloc[0], "mel")
        self.assertEqual(len(df), 1)

    def test_report_validates_against_schema(self):
        rep = self.round.validate()
        self.assertIn(rep.suspicion_level, ("LOW", "MODERATE", "HIGH", "UNKNOWN"))
        self.assertEqual(rep.to_dict()["agent"], "lesion_analysis")


if __name__ == "__main__":
    unittest.main()
