"""QA tests for the web app (issue #38): FastAPI TestClient over web.server.

Deterministic and self-contained: the quality agent and triage policy are
the REAL ones (frozen configs), while the diagnosis ensemble is a fake that
returns uniform probabilities — no torch, no checkpoints, no dataset and no
network needed. Image fixtures are synthetic (tests.test_track_c_quality).

Covers the issue's matrix: health 200; analyze returns quality + diagnosis
+ decision; a bad file returns 415; an oversize file returns 413 — plus the
edge cases from the checklist (empty file, corrupt jpg, tiny 50x50, PNG with
alpha, two uploads in a row, filename traversal, decompression-bomb header),
the dashboard structure served in the page (intake, worklist, run summary,
agent chain, theme button, footer, privacy dialog), the run summary and the
audit chain endpoints, and the security/privacy headers. Two regression tests pin bugs found in QA:
  * /api/info returned 500 (KeyError) when agents were not loaded -> 503.
  * An image whose header declares huge dimensions crashed analyze with an
    uncaught PIL DecompressionBombError -> 413.

Needs: pip install -r requirements-web.txt + httpx (TestClient transport).
Run:  python -m unittest tests.test_web -v
"""

import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.labels import CLASSES  # noqa: E402
from dermaguard.schemas import DiagnosisResult  # noqa: E402
from tests.test_track_c_quality import make_image  # noqa: E402

try:
    from fastapi.testclient import TestClient

    from web import server
    HAS_WEB = True
except ImportError:  # web extras not installed: skip, never fail the suite
    HAS_WEB = False


class _FakeMember:
    meta = {"model": "fake-net", "img_size": 224, "epochs": 1, "selection": "test"}
    sha = "fake-sha"


class _FakeEnsemble:
    """Diagnosis stand-in with the surface web.server uses."""

    name = "fake-ensemble"
    agents = [_FakeMember()]
    explain_agent = None

    def predict(self, image_id, path):
        probs = np.full(len(CLASSES), 1.0 / len(CLASSES))
        return DiagnosisResult.from_probs(image_id, probs, self.name, "fake", False), []


def _jpeg_bytes(path: Path) -> bytes:
    return path.read_bytes()


@unittest.skipUnless(HAS_WEB, "fastapi/httpx not installed (requirements-web.txt)")
class WebAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile

        cls.tmp = Path(tempfile.mkdtemp())
        cls.img = cls.tmp / "lesion.jpg"
        make_image(cls.img, np.random.default_rng(4))
        cls.client = TestClient(server.app, raise_server_exceptions=False)

    def setUp(self):
        self._saved_state = dict(server.STATE)
        from dermaguard.agents.quality import ImageQualityAgent
        from dermaguard.triage import TriagePolicy

        from dermaguard.pipeline import SixAgentSystem

        system = SixAgentSystem(runs=None, diagnosis=_FakeEnsemble(), robustness=False)
        server.STATE["system"] = system
        server.STATE["quality"], server.STATE["diagnosis"], server.STATE["policy"] = (
            system.quality, system.diagnosis, system.triage)

    def tearDown(self):
        server.STATE.clear()
        server.STATE.update(self._saved_state)

    def analyze(self, name, data, ctype="image/jpeg"):
        return self.client.post("/api/analyze", files={"file": (name, data, ctype)})

    def test_analyze_includes_a3_contour_field(self):
        # Issue #75: the A3 block carries the segmentation contour to the client:
        # a polygon of [x, y] points in [0, 1] (<= 64), or None when there is no
        # usable mask. Never absent, never fabricated.
        resp = self.analyze("lesion.jpg", _jpeg_bytes(self.img))
        self.assertEqual(resp.status_code, 200)
        features = resp.json()["agents"]["A3_lesion"]["features"]
        self.assertIn("contour", features)
        contour = features["contour"]
        if contour is not None:
            self.assertLessEqual(len(contour), 64)
            for x, y in contour:
                self.assertTrue(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)

    # -- basics -------------------------------------------------------------
    def test_health_200(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["agents_loaded"])

    def test_info_structure(self):
        r = self.client.get("/api/info")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body["classes"]), len(CLASSES))
        self.assertEqual(body["ensemble"], "fake-ensemble")
        self.assertIn("disclaimer", body)

    def test_info_503_when_agents_not_loaded(self):
        server.STATE.clear()
        r = self.client.get("/api/info")
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("Traceback", r.text)

    def test_unknown_route_404_and_wrong_method_405(self):
        self.assertEqual(self.client.get("/api/nope").status_code, 404)
        self.assertEqual(self.client.get("/api/analyze").status_code, 405)

    # -- dashboard structure + headers ---------------------------------------
    def test_index_serves_dashboard_structure(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        for anchor in ("intake", "case-id", "age", "sex", "site", "run-btn", "cases", "r-chain",
                       "r-agents", "theme-btn", "privacy-dialog"):
            self.assertIn(f'id="{anchor}"', r.text, f"missing dashboard element: {anchor}")
        self.assertNotIn('style="', r.text, "inline styles are blocked by the CSP")
        self.assertEqual(r.headers["x-frame-options"], "DENY")
        self.assertIn("content-security-policy", r.headers)
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")

    def test_static_assets_served(self):
        for asset in ("/static/clinical.css", "/static/theme.js", "/static/app.js",
                      "/static/fonts/inter-variable.woff2"):
            self.assertEqual(self.client.get(asset).status_code, 200, asset)

    # -- analyze: happy paths ------------------------------------------------
    def test_analyze_returns_quality_diagnosis_decision(self):
        r = self.analyze("lesion.jpg", _jpeg_bytes(self.img))
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn(body["quality"]["status"], ("PASS", "WARN", "FAIL"))
        self.assertIn(body["diagnosis"]["predicted_class"], CLASSES)
        self.assertEqual(len(body["diagnosis"]["ranked"]), len(CLASSES))
        self.assertIn(body["triage"]["decision"],
                      ("AUTO TRIAGE", "REFER", "RE-IMAGE"))
        self.assertTrue(body["disclaimer"])

    def test_analyze_png_with_alpha(self):
        buf = io.BytesIO()
        Image.new("RGBA", (300, 300), (200, 160, 130, 128)).save(buf, format="PNG")
        r = self.analyze("alpha.png", buf.getvalue(), "image/png")
        self.assertEqual(r.status_code, 200)

    def test_analyze_tiny_50x50(self):
        buf = io.BytesIO()
        Image.new("RGB", (50, 50), (200, 160, 130)).save(buf, format="JPEG")
        r = self.analyze("tiny.jpg", buf.getvalue())
        self.assertEqual(r.status_code, 200)

    def test_two_uploads_in_a_row_and_repeat_determinism(self):
        data = _jpeg_bytes(self.img)
        first = self.analyze("a.jpg", data)
        second = self.analyze("b.jpg", data)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        repeat = self.analyze("a.jpg", data)
        self.assertEqual(repeat.json()["quality"]["status"],
                         first.json()["quality"]["status"])
        self.assertEqual(repeat.json()["diagnosis"]["predicted_class"],
                         first.json()["diagnosis"]["predicted_class"])

    # -- analyze: edge cases --------------------------------------------------
    def test_non_image_file_415(self):
        r = self.analyze("notes.txt", b"plain text, not an image", "text/plain")
        self.assertEqual(r.status_code, 415)
        self.assertNotIn("Traceback", r.text)

    def test_corrupt_jpg_415(self):
        r = self.analyze("broken.jpg", b"\xff\xd8\xff\xe0" + b"garbage" * 32)
        self.assertEqual(r.status_code, 415)

    def test_unsupported_format_gif_415(self):
        buf = io.BytesIO()
        Image.new("RGB", (60, 60), (10, 20, 30)).save(buf, format="GIF")
        r = self.analyze("anim.gif", buf.getvalue(), "image/gif")
        self.assertEqual(r.status_code, 415)
        self.assertIn("GIF", r.json()["detail"])

    def test_empty_file_400(self):
        r = self.analyze("empty.jpg", b"")
        self.assertEqual(r.status_code, 400)

    def test_missing_file_field_422(self):
        r = self.client.post("/api/analyze", files={})
        self.assertEqual(r.status_code, 422)

    def test_oversize_413(self):
        with mock.patch.object(server, "MAX_BYTES", 1024):
            r = self.analyze("big.jpg", _jpeg_bytes(self.img))
        self.assertEqual(r.status_code, 413)

    def test_default_size_limit_is_15mb(self):
        self.assertEqual(server.MAX_BYTES, 15 * 1024 * 1024)

    def test_decompression_bomb_header_413_not_500(self):
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 10_000):
            r = self.analyze("bomb.jpg", _jpeg_bytes(self.img))
        self.assertEqual(r.status_code, 413)
        self.assertNotIn("Traceback", r.text)

    # -- privacy ---------------------------------------------------------------
    def test_filename_traversal_is_sanitized(self):
        r = self.analyze("../../evil.jpg", _jpeg_bytes(self.img))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["filename"], "evil.jpg")
        self.assertNotIn("..", r.json()["filename"])

    def test_responses_do_not_leak_server_paths(self):
        r = self.analyze("lesion.jpg", _jpeg_bytes(self.img))
        self.assertNotIn("/tmp", r.text)
        self.assertNotIn("Traceback", r.text)


    # -- run summary -----------------------------------------------------------
    SUB = ("image_id,prediction,decision\nA,nv,AUTO_TRIAGE\nB,mel,AUTO_TRIAGE\n"
           "C,nv,REFER\nD,bcc,RE_IMAGE\n")

    def summary(self, sub, labels=None):
        files = {"submission": ("submission.csv", sub.encode(), "text/csv")}
        if labels is not None:
            files["labels"] = ("labels.csv", labels.encode(), "text/csv")
        return self.client.post("/api/run-summary", files=files)

    def test_run_summary_counts_without_labels(self):
        r = self.summary(self.SUB)
        self.assertEqual(r.status_code, 200)
        s = r.json()
        self.assertTrue(s["valid"])
        self.assertFalse(s["labelled"])
        self.assertEqual(s["decisions"], {"AUTO_TRIAGE": 2, "REFER": 1, "RE_IMAGE": 1})
        self.assertEqual(s["high_risk_predicted_auto"], 1)  # B: mel auto-triaged

    def test_run_summary_with_labels_matches_report_math(self):
        s = self.summary(self.SUB, "image_id,label\nA,nv\nB,nv\nC,mel\nD,bcc\n").json()
        self.assertTrue(s["labelled"])
        self.assertEqual(s["accuracy"], 0.5)
        self.assertEqual(s["auto_triage"], {"n": 2, "correct": 1, "incorrect": 1})
        self.assertEqual(s["high_risk_auto_triaged"], 0)  # C is mel but REFER
        self.assertEqual(s["n_high_risk"], 2)
        self.assertEqual(len(s["confusion_matrix"]), len(CLASSES))
        self.assertEqual(s["per_class_errors"]["nv"]["top_confusion"], "mel")  # B: nv predicted mel
        self.assertIsNone(s["per_class_errors"]["bcc"]["top_confusion"])

    def test_run_summary_reports_format_problems(self):
        s = self.summary("image_id,prediction,decision\nA,xyz,MAYBE\nA,nv,REFER\n").json()
        self.assertFalse(s["valid"])
        self.assertTrue(any("xyz" in p for p in s["problems"]))
        self.assertTrue(any("MAYBE" in p for p in s["problems"]))
        self.assertTrue(any("duplicate" in p for p in s["problems"]))
        self.assertFalse(self.summary("id,pred\nA,nv\n").json()["valid"])

    def test_run_summary_unlabelled_ids_and_bad_labels_csv(self):
        s = self.summary(self.SUB, "image_id,label\nA,nv\n").json()
        self.assertFalse(s["labelled"])
        self.assertIn("no label", s["problems"][0])
        self.assertEqual(self.summary(self.SUB, "image_id,foo\nA,nv\n").status_code, 422)

    def test_run_summary_works_before_agents_load(self):
        server.STATE.clear()
        self.assertEqual(self.summary(self.SUB).status_code, 200)

    def test_run_summary_empty_file_400(self):
        self.assertEqual(self.summary("").status_code, 400)

    # -- audit chain -------------------------------------------------------------
    def test_analyze_appends_to_audit_chain_and_verifies(self):
        from dermaguard.audit import AuditChain, system_fingerprint

        server.STATE["audit"] = AuditChain(None, system_fingerprint(["fake-sha"]))
        first = self.analyze("a.jpg", _jpeg_bytes(self.img)).json()["audit"]
        second = self.analyze("b.jpg", _jpeg_bytes(self.img)).json()["audit"]
        self.assertEqual(second["prev"], first["hash"])
        self.assertEqual(second["seq"], 1)
        a = self.client.get("/api/audit").json()
        self.assertTrue(a["enabled"] and a["ok"])
        self.assertEqual(a["n"], 2)
        server.STATE["audit"].entries[0]["decision"] = "AUTO_TRIAGE" if first["decision"] != "AUTO_TRIAGE" else "REFER"
        self.assertFalse(self.client.get("/api/audit").json()["ok"])

    # -- capacity planner (#86) ---------------------------------------------
    def test_operating_curve_200_with_file(self):
        curve = self.tmp / "risk_coverage.csv"
        curve.write_text("tau_margin,coverage,selective_risk,n,refer_rate,auto_high_risk\n"
                         "0.0,0.6,0.02,100,0.33,1\n0.04,0.55,0.015,100,0.38,0\n")
        with mock.patch.object(server, "CURVE_FILES", [curve]):
            r = self.client.get("/api/operating-curve")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body["points"]), 2)
        self.assertEqual(body["deployed"]["point"]["tau_margin"], 0.0)  # configs/safety_policy.json
        self.assertIn("does not change the deployed policy", body["note"])
        self.assertNotIn(str(self.tmp), r.text)

    def test_operating_curve_404_without_file(self):
        with mock.patch.object(server, "CURVE_FILES", [self.tmp / "missing.csv"]):
            r = self.client.get("/api/operating-curve")
        self.assertEqual(r.status_code, 404)
        self.assertNotIn("Traceback", r.text)

    def test_audit_disabled_without_chain(self):
        server.STATE.pop("audit", None)
        self.assertIsNone(self.analyze("a.jpg", _jpeg_bytes(self.img)).json()["audit"])
        self.assertEqual(self.client.get("/api/audit").json(), {"enabled": False})

if __name__ == "__main__":
    unittest.main()
