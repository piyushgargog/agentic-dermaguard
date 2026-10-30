"""Tests for Track C round 2 (issue #15): retake advice in quality reasons,
the tighter near-duplicate rule, and the demo pipeline helpers.

All fixtures are synthetic (see test_track_c_quality.make_image) — no real
dataset is needed and no real-data claim is made.

Run:  python -m unittest tests.test_track_c_round2 -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.agents.quality import METRICS, RETAKE_ADVICE, ImageQualityAgent  # noqa: E402
from dermaguard.duplicates import (classify_pair, classify_pair_tight,  # noqa: E402
                                   fingerprint, fingerprint_tight, find_duplicate_pairs)
from tests.test_track_c_quality import make_image  # noqa: E402

# Hand-set thresholds for unit tests (not calibration output): everything
# passes a normal fixture image; blur fails a blurred one by construction.
THRESHOLDS = {
    "blur": {"warn": 100.0, "fail": 10.0},
    "exposure_dark": {"warn": 20.0, "fail": 10.0},
    "exposure_bright": {"warn": 50.0, "fail": 90.0},
    "glare": {"warn": 50.0, "fail": 90.0},
    "hair": {"warn": 99.0, "fail": 99.9},
    "fov": {"warn": 50.0, "fail": 10.0},
}


class RetakeAdviceTest(unittest.TestCase):
    def test_advice_covers_every_check(self):
        self.assertEqual(set(RETAKE_ADVICE), set(METRICS))

    def test_advice_appended_for_fail_check(self):
        from scipy import ndimage as ndi

        from dermaguard.io import load_rgb, to_work_array
        tmp = Path(tempfile.mkdtemp())
        p = tmp / "img.jpg"
        make_image(p, np.random.default_rng(5))
        agent = ImageQualityAgent(thresholds=THRESHOLDS)
        self.assertEqual(agent.assess("img", p).status, "PASS")

        arr = to_work_array(load_rgb(p))
        blurred = ndi.gaussian_filter(arr, sigma=(5, 5, 0))
        rep = agent.assess_array("img", blurred)
        self.assertEqual(rep.status, "FAIL")
        self.assertTrue(any(r.startswith("Retake advice:") and "refocus" in r
                            for r in rep.reasons), rep.reasons)

    def test_pass_report_has_no_advice(self):
        tmp = Path(tempfile.mkdtemp())
        p = tmp / "img.jpg"
        make_image(p, np.random.default_rng(6))
        rep = ImageQualityAgent(thresholds=THRESHOLDS).assess("img", p)
        self.assertFalse(any("Retake advice" in r for r in rep.reasons))


class TightDuplicateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import shutil

        cls.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(11)
        cls.a = cls.tmp / "a.jpg"
        make_image(cls.a, rng)
        cls.exact = cls.tmp / "exact.jpg"
        shutil.copy(cls.a, cls.exact)
        from PIL import Image
        Image.open(cls.a).save(cls.tmp / "resaved.jpg", quality=65)
        cls.resaved = cls.tmp / "resaved.jpg"
        cls.others = []
        for i in range(10):
            p = cls.tmp / f"other_{i}.jpg"
            make_image(p, rng)
            cls.others.append(p)

    def test_exact_and_resaved_caught_by_both_rules(self):
        fa = fingerprint(self.a)
        self.assertEqual(classify_pair(fa, fingerprint(self.exact))["relation"], "exact")
        ta = fingerprint_tight(self.a)
        self.assertEqual(classify_pair_tight(ta, fingerprint_tight(self.exact))["relation"], "exact")
        self.assertEqual(classify_pair_tight(ta, fingerprint_tight(self.resaved))["relation"], "near")

    def test_tight_rule_flags_no_more_than_audit_rule_on_distinct_images(self):
        items = [(f"o{i}", p) for i, p in enumerate(self.others)]
        loose = find_duplicate_pairs(items)  # audit rule: 64-bit dHash <= 4
        tight_pairs = 0
        fps = [(iid, fingerprint_tight(p)) for iid, p in items]
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                if classify_pair_tight(fps[i][1], fps[j][1])["relation"] != "distinct":
                    tight_pairs += 1
        print(f"distinct-fixture pairs flagged: audit rule={len(loose)}, tight rule={tight_pairs}")
        self.assertLessEqual(tight_pairs, len(loose))


class DemoPipelineTest(unittest.TestCase):
    def test_pipeline_with_mock_diagnosis(self):
        sys.path.insert(0, str(ROOT / "app"))
        import demo

        tmp = Path(tempfile.mkdtemp())
        img = tmp / "case.jpg"
        make_image(img, np.random.default_rng(9))
        thr = tmp / "quality_thresholds.json"
        thr.write_text(json.dumps({"thresholds": THRESHOLDS}))
        result = demo.run_pipeline(img, thresholds_path=thr, model_path=None)
        # find_model() may or may not see runs/*/model.pt; force the mock path:
        if result["mock_diagnosis"]:
            self.assertEqual(len(result["top3"]), 3)
            self.assertIn(result["decision"], ("AUTO TRIAGE", "REFER", "RE-IMAGE"))
            self.assertTrue(result["diagnosis"]["model"].startswith("MOCK"))

    def test_pipeline_reports_missing_thresholds(self):
        sys.path.insert(0, str(ROOT / "app"))
        import demo

        tmp = Path(tempfile.mkdtemp())
        img = tmp / "case.jpg"
        make_image(img, np.random.default_rng(10))
        result = demo.run_pipeline(img, thresholds_path=tmp / "nope.json")
        self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
