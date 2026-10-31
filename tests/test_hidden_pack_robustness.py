"""Issue #98: pack robustness — macOS zip artefacts, metadata ids with
extensions, duplicate stems, EXIF orientation, CMYK and 16-bit images.

Every fixture is built in a temp dir; nothing here needs the data pack.
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.data import index_images, is_os_junk, normalize_image_id  # noqa: E402
from dermaguard.io import load_rgb  # noqa: E402


def _load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save(img, path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, **kw)
    return path


def _close(px, want, tol=8):
    return all(abs(int(a) - b) <= tol for a, b in zip(px, want))


class TestOsJunkAndIndexing(unittest.TestCase):
    def test_junk_names(self):
        for junk in ("__MACOSX/ISIC_001.jpg", "pack/__MACOSX/._ISIC_001.jpg",
                     "pack/.DS_Store", "pack/._ISIC_001.jpg", "pack/.hidden.jpg",
                     "pack/Thumbs.db", "pack/desktop.ini"):
            self.assertTrue(is_os_junk(junk), junk)
        for real in ("pack/ISIC_001.jpg", "ISIC_002.png"):
            self.assertFalse(is_os_junk(real), real)

    def test_index_skips_macos_artefacts(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = Image.new("RGB", (8, 8), (200, 100, 50))
            _save(img, tmp / "ISIC_001.jpg")
            _save(img, tmp / "__MACOSX" / "ISIC_001.jpg")
            _save(img, tmp / "__MACOSX" / "._ISIC_001.jpg")
            _save(img, tmp / "._ISIC_001.jpg")
            (tmp / ".DS_Store").write_bytes(b"junk")
            (tmp / "Thumbs.db").write_bytes(b"junk")
            (tmp / "desktop.ini").write_bytes(b"junk")
            index = index_images([tmp])
            self.assertEqual(list(index), ["ISIC_001"])
            self.assertNotIn("__MACOSX", index["ISIC_001"])

    def test_uppercase_extensions_and_nested_folders_found(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = Image.new("RGB", (8, 8), (10, 20, 30))
            _save(img, tmp / "a" / "b" / "ISIC_010.JPG")
            _save(img, tmp / "c" / "ISIC_011.JPEG")
            _save(img, tmp / "ISIC_012.PNG")
            index = index_images([tmp])
            self.assertEqual(set(index), {"ISIC_010", "ISIC_011", "ISIC_012"})

    def test_duplicate_stems_raise_not_silent_merge(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _save(Image.new("RGB", (8, 8), (255, 0, 0)), tmp / "a" / "ISIC_001.jpg")
            _save(Image.new("RGB", (8, 8), (0, 0, 255)), tmp / "b" / "ISIC_001.jpg")
            with self.assertRaises(ValueError) as cm:
                index_images([tmp])
            self.assertIn("ISIC_001", str(cm.exception))

    def test_same_dir_listed_twice_is_not_a_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = _save(Image.new("RGB", (8, 8)), tmp / "ISIC_001.jpg")
            self.assertEqual(index_images([tmp, tmp]), {"ISIC_001": str(p)})

    def test_duplicate_message_lists_both_paths(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pa = _save(Image.new("RGB", (8, 8), (255, 0, 0)), tmp / "a" / "ISIC_001.jpg")
            pb = _save(Image.new("RGB", (8, 8), (0, 0, 255)), tmp / "b" / "ISIC_001.png")
            with self.assertRaises(ValueError) as cm:
                index_images([tmp])
            self.assertIn(str(pa), str(cm.exception))
            self.assertIn(str(pb), str(cm.exception))


class TestNormalizeImageId(unittest.TestCase):
    def test_extensions_and_paths(self):
        cases = {
            "ISIC_001": "ISIC_001",
            "ISIC_001.jpg": "ISIC_001",
            "ISIC_001.JPG": "ISIC_001",
            "ISIC_001.tiff": "ISIC_001",
            "images/ISIC_001.png": "ISIC_001",
            "images\\ISIC_001.jpeg": "ISIC_001",
            "  ISIC_001.jpg  ": "ISIC_001",
            "my.image.name.jpg": "my.image.name",
            "ISIC_001.tar": "ISIC_001.tar",  # non-image suffix: not mangled
            "": "",
        }
        for raw, want in cases.items():
            self.assertEqual(normalize_image_id(raw), want, raw)


class TestMetadataIdMatching(unittest.TestCase):
    def _csv(self, tmp, rows):
        p = tmp / "metadata.csv"
        p.write_text("image_id,age,sex,localization\n" + "\n".join(rows) + "\n",
                     encoding="utf-8")
        return p

    def test_ids_with_extensions_match_file_stems(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            run_hidden = _load_script("run_hidden_robust", "12_run_hidden.py")
            csv_path = self._csv(tmp, ["ISIC_001.jpg,55,male,back",
                                       "images/ISIC_002.JPG,40,female,arm",
                                       " ISIC_003.png ,22,female,leg"])
            index = {"ISIC_001": "/x/ISIC_001.jpg", "ISIC_002": "/x/ISIC_002.jpg",
                     "ISIC_003": "/x/ISIC_003.png"}
            by_id = run_hidden.load_metadata(csv_path, index)
            self.assertEqual(set(by_id), {"ISIC_001", "ISIC_002", "ISIC_003"})
            self.assertEqual(by_id["ISIC_001"]["age"], "55")

    def test_ids_duplicated_after_normalization_are_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            run_hidden = _load_script("run_hidden_robust2", "12_run_hidden.py")
            csv_path = self._csv(tmp, ["ISIC_001,55,male,back",
                                       "ISIC_001.jpg,40,female,arm"])
            with self.assertRaises(SystemExit) as cm:
                run_hidden.load_metadata(csv_path, {"ISIC_001": "/x/ISIC_001.jpg"})
            self.assertIn("duplicate", str(cm.exception))

    def test_genuine_mismatch_still_errors(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            run_hidden = _load_script("run_hidden_robust3", "12_run_hidden.py")
            csv_path = self._csv(tmp, ["ISIC_999.jpg,55,male,back"])
            with self.assertRaises(SystemExit) as cm:
                run_hidden.load_metadata(csv_path, {"ISIC_001": "/x/ISIC_001.jpg"})
            self.assertIn("do not match", str(cm.exception))


class TestImageModes(unittest.TestCase):
    def test_exif_orientation_is_applied(self):
        with tempfile.TemporaryDirectory() as td:
            # Stored 40x20, red top / blue bottom; EXIF 6 = rotate 90 CW to
            # display, so the loaded image is 20x40 with blue on the left.
            img = Image.new("RGB", (40, 20), (255, 0, 0))
            for x in range(40):
                for y in range(10, 20):
                    img.putpixel((x, y), (0, 0, 255))
            exif = Image.Exif()
            exif[274] = 6
            p = _save(img, Path(td) / "sideways.jpg", exif=exif, quality=100)
            out = load_rgb(p)
            self.assertEqual(out.size, (20, 40))
            self.assertTrue(_close(out.getpixel((2, 20)), (0, 0, 255)))
            self.assertTrue(_close(out.getpixel((17, 20)), (255, 0, 0)))

    def test_no_exif_keeps_dimensions(self):
        with tempfile.TemporaryDirectory() as td:
            p = _save(Image.new("RGB", (40, 20), (10, 20, 30)),
                      Path(td) / "plain.jpg", quality=100)
            out = load_rgb(p)
            self.assertEqual(out.size, (40, 20))
            self.assertTrue(_close(out.getpixel((0, 0)), (10, 20, 30), tol=4))

    def test_cmyk_tiff_converts_correctly(self):
        with tempfile.TemporaryDirectory() as td:
            rgb = Image.new("RGB", (3, 1))
            rgb.putdata([(255, 0, 0), (0, 255, 0), (30, 120, 200)])
            p = Path(td) / "cmyk.tif"
            rgb.convert("CMYK").save(p)
            self.assertEqual(list(load_rgb(p).getdata()),
                             [(255, 0, 0), (0, 255, 0), (30, 120, 200)])

    def test_adobe_cmyk_jpeg_is_not_rendered_black(self):
        with tempfile.TemporaryDirectory() as td:
            # Adobe CMYK JPEGs store inverted values under an APP14 marker;
            # a naive convert("RGB") renders saturated colours as black.
            inverted = np.array(
                [[[255, 0, 0, 255], [0, 255, 0, 255], [255, 255, 255, 255]]],
                dtype=np.uint8)
            p = Path(td) / "adobe.jpg"
            Image.fromarray(inverted, "CMYK").save(p, quality=100, subsampling=0)
            px = list(load_rgb(p).getdata())
            self.assertTrue(_close(px[0], (255, 0, 0), tol=10), px)
            self.assertTrue(_close(px[1], (0, 255, 0), tol=10), px)
            self.assertTrue(_close(px[2], (255, 255, 255), tol=10), px)

    def test_16bit_grayscale_scales_by_range_not_low_byte(self):
        with tempfile.TemporaryDirectory() as td:
            vals = np.array([[0, 32896, 65535]], dtype=np.uint16)  # 0, ~50%, 100%
            p = Path(td) / "wide.png"
            Image.fromarray(vals, mode="I;16").save(p)
            got = [px[0] for px in load_rgb(p).getdata()]
            self.assertEqual(got[0], 0)
            self.assertEqual(got[2], 255)
            # the naive convert("RGB") gives 255 for the mid value
            self.assertLessEqual(abs(got[1] - 128), 1, got)

    def test_palette_and_rgba_still_load(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p1 = _save(Image.new("RGB", (6, 6), (1, 2, 3)).convert("P"), tmp / "pal.png")
            p2 = _save(Image.new("RGBA", (6, 6), (9, 8, 7, 128)), tmp / "rgba.png")
            self.assertEqual(load_rgb(p1).mode, "RGB")
            self.assertEqual(load_rgb(p2).mode, "RGB")

    def test_modes_load_as_h_w_3_uint8(self):
        # Issue #98's shape contract: grayscale, RGBA PNG, CMYK JPEG and
        # 16-bit PNG all come out of load_rgb as (H, W, 3) uint8 RGB.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            paths = [
                _save(Image.new("L", (10, 7), 128), tmp / "gray.png"),
                _save(Image.new("RGBA", (10, 7), (1, 2, 3, 200)), tmp / "rgba.png"),
                _save(Image.new("RGB", (10, 7), (200, 30, 30)).convert("CMYK"),
                      tmp / "cmyk.jpg"),
                _save(Image.fromarray(np.full((7, 10), 32896, dtype=np.uint16),
                                       mode="I;16"), tmp / "wide.png"),
            ]
            for p in paths:
                arr = np.asarray(load_rgb(p))
                self.assertEqual(arr.shape, (7, 10, 3), p.name)
                self.assertEqual(arr.dtype, np.uint8, p.name)

    def test_no_exif_is_pixel_identical_to_plain_convert(self):
        with tempfile.TemporaryDirectory() as td:
            p = _save(Image.new("RGB", (12, 9), (12, 120, 200)), Path(td) / "plain.png")
            with Image.open(p) as im:
                expected = np.asarray(im.convert("RGB"))
            self.assertTrue(np.array_equal(np.asarray(load_rgb(p)), expected))


class _FakeMember:
    name = "fake-b0"
    classes = None


class _FakeEnsemble:
    """Same stand-in shape as tests/test_web.py: uniform probabilities, so
    the pipeline's decision is driven by the real A1/A3/A4/A5/A6 code."""

    name = "fake-ensemble"
    agents = [_FakeMember()]
    explain_agent = None

    def predict(self, image_id, path):
        from dermaguard.labels import CLASSES
        from dermaguard.schemas import DiagnosisResult
        probs = np.full(len(CLASSES), 1.0 / len(CLASSES))
        return DiagnosisResult.from_probs(image_id, probs, self.name, "fake", False), []


class TestCorruptFilesEndToEnd(unittest.TestCase):
    def test_zero_byte_and_truncated_give_re_image_and_csv_validates(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            imgs = tmp / "imgs"
            _save(Image.new("RGB", (60, 45), (190, 120, 90)), imgs / "GOOD1.jpg")
            (imgs / "EMPTY1.jpg").parent.mkdir(parents=True, exist_ok=True)
            (imgs / "EMPTY1.jpg").write_bytes(b"")
            good_bytes = (imgs / "GOOD1.jpg").read_bytes()
            (imgs / "TRUNC1.jpg").write_bytes(good_bytes[:40])  # truncated JPEG

            run_hidden = _load_script("run_hidden_corrupt", "12_run_hidden.py")
            from dermaguard.data import index_images
            from dermaguard.pipeline import SixAgentSystem
            index = index_images([imgs])
            self.assertEqual(set(index), {"GOOD1", "EMPTY1", "TRUNC1"})
            system = SixAgentSystem(runs=None, diagnosis=_FakeEnsemble(), robustness=False)
            records = run_hidden.run_hidden_system(index, system)
            by_id = {r["image_id"]: r for r in records}
            self.assertEqual(by_id["EMPTY1"]["csv_row"]["decision"], "RE_IMAGE")
            self.assertEqual(by_id["TRUNC1"]["csv_row"]["decision"], "RE_IMAGE")
            self.assertIn("GOOD1", by_id)  # the run completes for the good image too
            paths = run_hidden.write_submission(records, tmp / "out")
            problems = run_hidden.validate_submission(paths["submission"],
                                                       expected_ids=set(index))
            self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
