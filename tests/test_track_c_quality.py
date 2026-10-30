"""End-to-end tests for the Track C quality scripts (issue #3).

Builds a small synthetic fixture of dermoscopic-like images (textured disc on
a dark vignette) in a temp dir — no real dataset needed — then runs
scripts/02, 03 and 06 as subprocesses exactly as documented and checks the
contracts from the issue:

  02 -> configs JSON with thresholds for every METRICS check, train_metrics.csv,
        histograms and montages; warn/fail ordered by metric direction.
  03 -> synthetic_report.csv with one row per degradation level and a blur
        metric that falls from clean to sigma=5.
  06 -> <split>_quality.jsonl with one line per split row (a corrupt file is
        an ERROR line, never dropped) and the flat CSV columns.

Run:  python -m unittest tests.test_track_c_quality -v
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.agents.quality import METRICS  # noqa: E402

N_TRAIN, N_VAL = 30, 8


def make_image(path, rng, vignette=True):
    """Textured skin-like image: noisy base + darker lesion disc + vignette."""
    h, w = 450, 600
    base = rng.normal(0.55, 0.08, (h, w, 3)).astype(np.float32)
    base[..., 0] += 0.12  # reddish skin tone
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx, r = h // 2, w // 2, int(rng.integers(50, 110))
    lesion = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
    base[lesion] *= rng.uniform(0.45, 0.7)
    if vignette:
        edge = np.maximum(np.abs(yy - cy) / (h / 2), np.abs(xx - cx) / (w / 2))
        base[edge > 0.97] = 0.0
    Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8)).save(path, quality=92)


def write_split(rows, csv_path):
    pd.DataFrame(rows, columns=["image_id", "label", "lesion_id", "path"]).to_csv(csv_path, index=False)


class TrackCQualityScriptsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="dermaguard_trackc_"))
        rng = np.random.default_rng(7)
        img_dir = cls.tmp / "images"
        img_dir.mkdir()

        def rows(prefix, n, start):
            out = []
            for i in range(n):
                iid = f"IMG_{prefix}{i:03d}"
                p = img_dir / f"{iid}.jpg"
                make_image(p, rng)
                out.append((iid, "nv", f"LES_{start + i}", str(p)))
            return out

        cls.train_csv = cls.tmp / "train.csv"
        cls.val_csv = cls.tmp / "val.csv"
        write_split(rows("T", N_TRAIN, 0), cls.train_csv)
        val_rows = rows("V", N_VAL, 1000)
        corrupt = cls.tmp / "images" / "IMG_VBAD.jpg"
        corrupt.write_text("this is not a jpeg")
        val_rows.append(("IMG_VBAD", "nv", "LES_BAD", str(corrupt)))
        write_split(val_rows, cls.val_csv)

        cls.out_dir = cls.tmp / "outputs" / "quality"
        cls.thresholds = cls.tmp / "quality_thresholds.json"
        cls.run_script("02_calibrate_quality.py",
                       "--split", str(cls.train_csv), "--workers", "2",
                       "--out-dir", str(cls.out_dir),
                       "--thresholds-out", str(cls.thresholds))
        cls.run_script("03_quality_synthetic_test.py",
                       "--n", "10", "--split", str(cls.train_csv), "--workers", "2",
                       "--thresholds", str(cls.thresholds),
                       "--out", str(cls.out_dir / "synthetic_report.csv"))
        cls.run_script("06_run_quality.py",
                       "--split", str(cls.val_csv), "--workers", "2",
                       "--thresholds", str(cls.thresholds),
                       "--out-dir", str(cls.out_dir))

    @classmethod
    def run_script(cls, name, *argv):
        cmd = [sys.executable, str(ROOT / "scripts" / name), *argv]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if proc.returncode != 0:
            raise AssertionError(f"{name} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        cls.last_stdout = proc.stdout

    def test_thresholds_contract(self):
        payload = json.loads(self.thresholds.read_text())
        self.assertEqual(set(payload["thresholds"]), set(METRICS))
        self.assertEqual(payload["calibration"]["n"], N_TRAIN)
        self.assertIn("percentiles", payload["calibration"])
        for name, hiw in METRICS.items():
            t = payload["thresholds"][name]
            if hiw:
                self.assertGreaterEqual(t["fail"], t["warn"], name)
            else:
                self.assertLessEqual(t["fail"], t["warn"], name)

    def test_calibration_outputs(self):
        metrics = pd.read_csv(self.out_dir / "train_metrics.csv")
        self.assertEqual(len(metrics), N_TRAIN)
        for name in METRICS:
            self.assertTrue((self.out_dir / "figures" / f"{name}_hist.png").exists(), name)
            self.assertTrue((self.out_dir / "montages" / f"{name}_worst24.jpg").exists(), name)

    def test_synthetic_report(self):
        rep = pd.read_csv(self.out_dir / "synthetic_report.csv")
        self.assertEqual(set(rep["degradation"]),
                         {"clean", "blur_s1", "blur_s2", "blur_s3", "blur_s5",
                          "gamma_0.4", "gamma_2.5", "glare", "hair"})
        blur = rep.set_index("degradation")["mean_blur"]
        self.assertGreater(blur["clean"], blur["blur_s5"])
        self.assertEqual(int(rep.set_index("degradation").loc["clean", "n_images"]), 10)

    def test_val_run_outputs(self):
        lines = (self.out_dir / "val_quality.jsonl").read_text().strip().splitlines()
        self.assertEqual(len(lines), N_VAL + 1)  # corrupt row kept as ERROR
        statuses = [json.loads(l)["status"] for l in lines]
        self.assertIn("ERROR", statuses)
        flat = pd.read_csv(self.out_dir / "val_quality.csv")
        for col in ("image_id", "status", "quality_score", "blur_value", "blur_flag",
                    "fov_value", "fov_flag"):
            self.assertIn(col, flat.columns)


class TestTiedThresholds(unittest.TestCase):
    """A big tie at the percentile (most glare values 0, most fov values 100) must not
    flag every image: the agent flags value >= warn (<= when lower is worse)."""

    def test_tied_distributions_flag_near_target(self):
        import importlib
        sys.path.insert(0, str(ROOT / "scripts"))
        cal = importlib.import_module("02_calibrate_quality")
        rng = np.random.default_rng(0)
        cases = [(np.r_[np.zeros(7580), rng.uniform(0.1, 5, 235)], True),
                 (np.r_[np.full(7500, 100.0), rng.uniform(40, 99, 315)], False),
                 (np.zeros(500), True), (np.full(500, 100.0), False)]
        for values, hiw in cases:
            warn, fail, _, _ = cal.propose_thresholds(values, hiw)
            self.assertLessEqual(cal.flag_rate(values, warn, hiw), 10.0, (warn, hiw))
            self.assertGreater((fail - warn) * (1 if hiw else -1), 0, (warn, fail, hiw))


if __name__ == "__main__":
    unittest.main()
