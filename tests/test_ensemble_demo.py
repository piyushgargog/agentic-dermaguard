"""Tests for the ensemble demo (issue #35): probability averaging, the
agree/disagree view, mock fallback and corrupt-upload handling.

Fake agents stand in for real checkpoints (no torch, no *.pt needed): each
returns a fixed DiagnosisResult, so the ensemble maths can be checked
exactly. All images are synthetic fixtures.

Run:  python -m unittest tests.test_ensemble_demo -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import demo  # noqa: E402
from dermaguard.labels import CLASSES  # noqa: E402
from dermaguard.schemas import DiagnosisResult  # noqa: E402
from tests.test_track_c_quality import make_image  # noqa: E402

THRESHOLDS = {
    "blur": {"warn": 100.0, "fail": 10.0},
    "exposure_dark": {"warn": 20.0, "fail": 10.0},
    "exposure_bright": {"warn": 50.0, "fail": 90.0},
    "glare": {"warn": 50.0, "fail": 90.0},
    "hair": {"warn": 99.0, "fail": 99.9},
    "fov": {"warn": 50.0, "fail": 10.0},
}


class FakeAgent:
    """Minimal DiagnosisAgent stand-in with fixed output probabilities."""

    def __init__(self, arch, probs):
        self.meta = {"model": arch, "img_size": 224}
        self._probs = np.asarray(probs, dtype=float)

    def predict(self, image_id, path, tta=False):
        return DiagnosisResult.from_probs(image_id, self._probs, self.meta["model"],
                                          "fake", False)


def probs_for(top_class, top_p=0.6):
    p = np.full(len(CLASSES), (1.0 - top_p) / (len(CLASSES) - 1))
    p[CLASSES.index(top_class)] = top_p
    return p


def entry(label, agent):
    return {"label": label, "path": Path("runs/x/model.pt"), "agent": agent}


class EnsembleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.img = self.tmp / "case.jpg"
        make_image(self.img, np.random.default_rng(9))
        self.thr = self.tmp / "quality_thresholds.json"
        self.thr.write_text(json.dumps({"thresholds": THRESHOLDS}))
        # Averaging is tested without the deployed class-bias correction.
        self._bias = demo.CLASS_BIAS_PATH
        demo.CLASS_BIAS_PATH = self.tmp / "no_class_bias.json"

    def tearDown(self):
        demo.CLASS_BIAS_PATH = self._bias

    def test_average_and_agreement(self):
        a = entry("effb0 (tf_efficientnet_b0)", FakeAgent("tf_efficientnet_b0", probs_for("nv", 0.6)))
        b = entry("convnext (convnext_tiny)", FakeAgent("convnext_tiny", probs_for("nv", 0.8)))
        result = demo.run_pipeline(self.img, thresholds_path=self.thr, agents=[a, b])
        self.assertFalse(result["mock_diagnosis"])
        self.assertTrue(result["agreement"])
        self.assertEqual(len(result["models"]), 2)
        expected = (probs_for("nv", 0.6) + probs_for("nv", 0.8)) / 2
        got = np.array([result["diagnosis"]["probabilities"][c] for c in CLASSES])
        np.testing.assert_allclose(got, expected, atol=1e-6)
        self.assertEqual(result["top3"][0][0], "nv")
        # Grad-CAM target is the ConvNeXt member (its fake model raises inside
        # the best-effort block, which must not break the pipeline).
        self.assertIn("convnext", result["gradcam_model"].lower())

    def test_disagreement_flagged(self):
        a = entry("effb0 (tf_efficientnet_b0)", FakeAgent("tf_efficientnet_b0", probs_for("nv")))
        b = entry("convnext (convnext_tiny)", FakeAgent("convnext_tiny", probs_for("mel")))
        result = demo.run_pipeline(self.img, thresholds_path=self.thr, agents=[a, b])
        self.assertFalse(result["agreement"])
        self.assertEqual({r["top1"][0] for r in result["models"]}, {"nv", "mel"})

    def test_mock_fallback_when_no_agents(self):
        from unittest import mock

        with mock.patch.object(demo, "find_models", return_value=[]):
            result = demo.run_pipeline(self.img, thresholds_path=self.thr)
        self.assertTrue(result["mock_diagnosis"])
        self.assertEqual(len(result["top3"]), 3)
        self.assertEqual(len(result["models"]), 1)

    def test_corrupt_upload_error_reimage_no_models(self):
        bad = self.tmp / "broken.jpg"
        bad.write_bytes(b"this is not a jpeg")
        a = entry("effb0 (tf_efficientnet_b0)", FakeAgent("tf_efficientnet_b0", probs_for("nv")))
        result = demo.run_pipeline(bad, thresholds_path=self.thr, agents=[a])
        self.assertEqual(result["quality"]["status"], "ERROR")
        self.assertEqual(result["decision"], "RE-IMAGE")
        self.assertIsNone(result["diagnosis"])
        self.assertEqual(result["models"], [])


if __name__ == "__main__":
    unittest.main()
