"""Issue #60: Level 2 hidden-set runner — metadata id verification,
submission.csv format, validator, manifest. The SixAgentSystem is faked
(records shaped exactly like pipeline.SixAgentSystem.analyze output);
checkpoint-level behaviour is covered by the pipeline's own tests."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.labels import CLASSES


def _load():
    spec = importlib.util.spec_from_file_location("run_hidden_l2", ROOT / "scripts/12_run_hidden.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeSystem:
    """analyze() shaped like SixAgentSystem: full record + csv_row with the
    CSV decision mapping (AUTO_TRIAGE / REFER / RE_IMAGE)."""

    def __init__(self, bad_ids=()):
        self.bad_ids = set(bad_ids)
        self.seen_metadata = {}

    def analyze(self, image_id, path, metadata=None):
        self.seen_metadata[image_id] = metadata
        if image_id in self.bad_ids:
            pred, decision = None, "RE_IMAGE"
        elif image_id.endswith("1"):
            pred, decision = "mel", "REFER"
        else:
            pred, decision = "nv", "AUTO_TRIAGE"
        return {"image_id": image_id,
                "A2_diagnosis": ({"predicted_class": pred} if pred else None),
                "A6_final": {"decision": decision},
                "csv_row": {"image_id": image_id, "prediction": pred, "decision": decision}}


def _index(n=5):
    return {f"IMG_{i:04d}": f"/imgs/IMG_{i:04d}.jpg" for i in range(n)}


def test_metadata_verification(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    idx = _index(3)
    good = tmp / "meta.csv"
    with open(good, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "age", "sex"])
        for i in idx:
            w.writerow([i, 50, "female"])
    meta = mod.load_metadata(good, idx)
    assert set(meta) == set(idx) and meta["IMG_0000"] == {"age": "50", "sex": "female"}

    bad = tmp / "meta_bad.csv"
    with open(bad, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id"])
        w.writerow(["IMG_0000"])
        w.writerow(["IMG_9999"])
    try:
        mod.load_metadata(bad, idx)
        raise AssertionError("mismatched metadata must be a hard error")
    except SystemExit:
        pass


def test_system_run_submission_and_validation(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    idx = _index(10)
    system = FakeSystem()
    records = mod.run_hidden_system(idx, system, {i: {"age": "50"} for i in idx})
    assert len(records) == 10
    assert system.seen_metadata["IMG_0000"] == {"age": "50"}  # metadata flows through

    paths = mod.write_submission(records, tmp / "out")
    lines = Path(paths["submission"]).read_text().splitlines()
    assert lines[0] == "image_id,predicted_label,decision"  # the organizers' exact header
    assert Path(paths["submission"]).name == "health_submission.csv"
    assert {ln.split(",")[2] for ln in lines[1:]} <= {"AUTO-TRIAGE", "REFER", "RE-IMAGE"}
    assert len(lines) == 11
    assert mod.validate_submission(paths["submission"], expected_ids=set(idx),
                                   expected_count=10) == []

    manifest = mod.build_manifest("level2-system", [], 10, 1.5,
                                  paths["submission"], [], ROOT / "configs")
    assert manifest["n_images"] == 10 and manifest["submission_sha256"]
    assert manifest["configs"]["triage_policy.json"]  # real config hashed


def test_validator_catches_problems(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    # a failed diagnosis leaves prediction empty -> validator must flag it
    idx = _index(4)
    records = mod.run_hidden_system(idx, FakeSystem(bad_ids={"IMG_0002"}))
    paths = mod.write_submission(records, tmp / "out")
    problems = mod.validate_submission(paths["submission"], expected_ids=set(idx),
                                       expected_count=4)
    assert any("IMG_0002" in p and "predicted_label" in p for p in problems), problems
    # wrong count and wrong id set are also caught
    problems = mod.validate_submission(paths["submission"], expected_ids={"X"},
                                       expected_count=200)
    assert len(problems) >= 2


def test_metadata_schema_tolerance(tmp_path=None):
    """Issue #82: aliased columns + M/F + ISIC site names normalize to the
    canonical A4 fields; an unknown column is ignored (and reported); the
    image_id verification still hard-fails on a mismatched id set."""
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    idx = _index(3)
    aliased = tmp / "meta_aliased.csv"
    with open(aliased, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Image_ID", "Age", "gender", "site", "notes"])
        w.writerow(["IMG_0000", 72, "M", "Posterior Torso", "x"])
        w.writerow(["IMG_0001", 40, "f", "ANTERIOR_TORSO", "y"])
        w.writerow(["IMG_0002", 55, "?", "head/neck", "z"])
    meta = mod.load_metadata(aliased, idx)
    assert meta["IMG_0000"] == {"age": "72", "sex": "male", "localization": "back"}
    assert meta["IMG_0001"] == {"age": "40", "sex": "female", "localization": "trunk"}
    # unrecognized sex -> 'unknown' (A4 treats it as missing); head/neck has
    # no unambiguous HAM equivalent, stays unmatched for band fallback
    assert meta["IMG_0002"]["sex"] == "unknown"
    assert meta["IMG_0002"]["localization"] == "head/neck"
    assert "notes" not in meta["IMG_0000"]  # unknown column dropped

    # age_approx + anatom_site_general variants
    variant = tmp / "meta_variant.csv"
    with open(variant, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "age_approx", "Sex", "anatom_site_general"])
        for i in idx:
            w.writerow([i, 60, "Female", "Lower_Extremity"])
    meta = mod.load_metadata(variant, idx)
    assert meta["IMG_0000"] == {"age": "60", "sex": "female",
                                "localization": "lower extremity"}

    # canonical input is byte-for-byte the same behaviour as before #82
    good = tmp / "meta_canonical.csv"
    with open(good, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "age", "sex", "localization"])
        for i in idx:
            w.writerow([i, 50, "female", "back"])
    meta = mod.load_metadata(good, idx)
    assert meta["IMG_0000"] == {"age": "50", "sex": "female", "localization": "back"}

    # id verification unchanged: aliased headers do not soften a mismatch
    bad = tmp / "meta_aliased_bad.csv"
    with open(bad, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Image_ID", "Age", "gender", "site"])
        w.writerow(["IMG_0000", 50, "M", "back"])
        w.writerow(["IMG_9999", 50, "M", "back"])
    try:
        mod.load_metadata(bad, idx)
        raise AssertionError("mismatched metadata must stay a hard error")
    except SystemExit:
        pass


def test_metadata_excel_bom_and_duplicate_field_columns(tmp_path=None):
    """An Excel-saved CSV starts with a UTF-8 BOM (the first header would read
    '\ufeffimage_id'); two columns for one field keep the first non-empty value."""
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    idx = _index(2)
    p = tmp / "meta_bom.csv"
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "sex", "gender", "localization"])
        w.writerow(["IMG_0000", "", "F", "back"])
        w.writerow(["IMG_0001", "male", "", "face"])
    meta = mod.load_metadata(p, idx)
    assert meta["IMG_0000"]["sex"] == "female"
    assert meta["IMG_0001"]["sex"] == "male"


if __name__ == "__main__":
    test_metadata_verification()
    test_system_run_submission_and_validation()
    test_validator_catches_problems()
    test_metadata_schema_tolerance()
    test_metadata_excel_bom_and_duplicate_field_columns()
    print("all Level 2 hidden-set tests passed")
