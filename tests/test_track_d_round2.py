"""Track D round 2 (issue #16): triage in the pipeline, 08 triage section +
polished summary, and the hidden-set runner. Runs without pytest too:

  python tests/test_track_d_round2.py
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dermaguard.labels import CLASSES
from dermaguard.orchestrator import combine
from dermaguard.schemas import DiagnosisResult, QualityReport
from dermaguard.triage import TriagePolicy

POLICY = TriagePolicy(tau_risk=0.30, temperature=1.0, tau_margin=0.0, warn_risk_scale=0.5)


def quality(image_id, status="PASS"):
    return QualityReport(image_id=image_id, status=status,
                         quality_score=None if status == "ERROR" else 0.9,
                         checks={}, reasons=[f"fake {status}"], elapsed_ms=1.0)


def diagnosis(image_id, cls="nv", conf=0.9):
    probs = [(1 - conf) / 6.0] * len(CLASSES)
    probs[CLASSES.index(cls)] = conf
    return DiagnosisResult.from_probs(image_id, probs, "efficientnet_b0", "fakesha", False)


def test_combine_with_policy_decisions():
    # High-risk mass 0.9 >= tau 0.30 -> REFER, with triage reasons.
    r = combine(quality("a"), diagnosis("a", "mel", 0.9), policy=POLICY)
    assert r.provisional_decision == "REFER" and "malignant" in r.decision_reasons[0]
    assert r.reliability == "reliable"  # Level 1 reliability is unchanged
    # Low-risk confident -> AUTO TRIAGE.
    r = combine(quality("a"), diagnosis("a", "nv", 0.95), policy=POLICY)
    assert r.provisional_decision == "AUTO TRIAGE"
    # FAIL quality -> RE-IMAGE through the policy as well.
    r = combine(quality("a", "FAIL"), diagnosis("a", "nv", 0.95), policy=POLICY)
    assert r.provisional_decision == "RE-IMAGE" and r.reliability == "unassessable"
    # Without a policy the Level 1 behaviour is untouched.
    r = combine(quality("a"), diagnosis("a", "mel", 0.9))
    assert r.provisional_decision is None


def _fake_inputs(tmp: Path, n_per_class=3):
    """Same shape as tests/test_track_d.py fakes, statuses cycling, checks set."""
    rows, probs_rows, quality_lines = [], [], []
    rng = np.random.default_rng(0)
    statuses = ["PASS", "WARN", "FAIL", "PASS"]
    k = 0
    for ci, cls in enumerate(CLASSES):
        for _ in range(n_per_class):
            image_id = f"ISIC_{k:07d}"
            lesion_idx = k // 2
            rows.append({"image_id": image_id, "label": cls, "lesion_id": f"HAM_{lesion_idx:05d}",
                         "lesion_in_train": lesion_idx % 4 == 0})
            p = rng.random(len(CLASSES)) * 0.2
            p[ci] += 0.8
            p = p / p.sum()
            probs_rows.append({"image_id": image_id, "model": "efficientnet_b0",
                               "checkpoint_sha256": "fakesha",
                               **{f"p_{c}": float(p[i]) for i, c in enumerate(CLASSES)},
                               "pred": CLASSES[int(p.argmax())],
                               **{f"tta_p_{c}": float(p[i]) for i, c in enumerate(CLASSES)},
                               "tta_pred": CLASSES[int(p.argmax())]})
            status = statuses[k % len(statuses)]
            checks = {"blur": {"name": "blur", "value": 1.0, "warn": 0.5, "fail": 0.2,
                               "higher_is_worse": False, "severity": 0.0,
                               "flag": "warn" if status == "WARN" else "ok", "extras": {}}}
            quality_lines.append(json.dumps(QualityReport(
                image_id=image_id, status=status,
                quality_score=None if status == "ERROR" else 0.8,
                checks=checks, reasons=["fake"], elapsed_ms=1.0).to_dict()))
            k += 1
    split = tmp / "val.csv"
    pd.DataFrame(rows).to_csv(split, index=False)
    probs = tmp / "val_probs.csv"
    pd.DataFrame(probs_rows).to_csv(probs, index=False)
    quality_path = tmp / "val_quality.jsonl"
    quality_path.write_text("\n".join(quality_lines) + "\n")
    policy_path = tmp / "triage_policy.json"
    policy_path.write_text(json.dumps({"policy": POLICY.to_dict(), "fit_on": "fake"}))
    return split, probs, quality_path, policy_path, len(rows)


def test_pipeline_with_policy_and_triage_section(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    split, probs, quality_path, policy_path, n = _fake_inputs(tmp)
    py = sys.executable

    def run(*argv):
        subprocess.run([py, *argv], check=True, cwd=ROOT, capture_output=True, text=True)

    cases = tmp / "agent_outputs.jsonl"
    run("scripts/07_orchestrate.py", "--probs", str(probs), "--quality", str(quality_path),
        "--split", str(split), "--out", str(cases), "--policy", str(policy_path),
        "--expected-count", str(n))
    records = [json.loads(l) for l in cases.read_text().splitlines()]
    assert len(records) == n
    assert all(r["provisional_decision"] in ("AUTO TRIAGE", "REFER", "RE-IMAGE") for r in records)
    assert any(r["provisional_decision"] == "REFER" for r in records)  # high-risk classes

    # Fake scripts/10 report so the OOF join is exercised too.
    triage_dir = tmp / "triage"
    triage_dir.mkdir()
    (triage_dir / "triage_report.json").write_text(json.dumps({"oof": {
        "n": n, "high_risk_sensitivity": 0.97, "referral_rate": 0.4,
        "auto_triage_npv": 0.99, "missed_high_risk": 0}}))

    out_dir, summary = tmp / "metrics", tmp / "day1_summary.md"
    run("scripts/08_evaluate.py", "--cases", str(cases), "--split", str(split),
        "--out", str(out_dir), "--fig-dir", str(tmp / "figures"), "--summary", str(summary),
        "--bootstrap", "50", "--triage-report", str(triage_dir / "triage_report.json"))
    m = json.loads((out_dir / "metrics.json").read_text())
    t = m["triage"]
    assert t is not None and t["n_decided"] == n
    assert sum(t["decision_counts"].values()) == n
    assert t["oof_from_triage_report"]["auto_triage_npv"] == 0.99
    assert 0.0 <= t["referral_rate"] <= 1.0

    text = summary.read_text()
    for needle in ("## Headline: full val vs lesion-disjoint", "## Confusion matrix",
                   "## Quality agent - flag rates per check",
                   "## Diagnosis accuracy by quality status", "## Level 2 triage",
                   "AUTO TRIAGE NPV", "## Limitations"):
        assert needle in text, needle


def test_hidden_runner_with_fake_agents(tmp_path=None):
    import tempfile
    from PIL import Image
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_hidden", ROOT / "scripts/12_run_hidden.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img_dir = tmp / "images"
    img_dir.mkdir()
    index = {}
    for i in range(6):
        p = img_dir / f"HID_{i:04d}.jpg"
        Image.new("RGB", (32, 32), (200, 180, 160)).save(p)
        index[p.stem] = str(p)
    bad = img_dir / "HID_BAD.jpg"
    bad.write_bytes(b"not an image")
    index[bad.stem] = str(bad)

    class FakeQuality:
        def assess(self, image_id, path):
            try:
                Image.open(path).verify()
            except Exception as e:
                return QualityReport(image_id=image_id, status="ERROR", quality_score=None,
                                     checks={}, reasons=[f"unreadable: {e}"], elapsed_ms=0.5)
            return quality(image_id)

    class FakeDiagnosis:
        def predict(self, image_id, path, tta=False):
            Image.open(path).verify()  # like the real agent: unreadable image raises
            return diagnosis(image_id, "mel" if image_id.endswith("1") else "nv", 0.9)

    records = mod.run_hidden(index, FakeQuality(), FakeDiagnosis(), policy=POLICY)
    assert len(records) == len(index) == 7  # nothing dropped, corrupt file included
    by_id = {r["image_id"]: r for r in records}
    assert by_id["HID_BAD"]["quality"]["status"] == "ERROR"
    assert by_id["HID_BAD"]["diagnosis"] is None  # failed diagnosis stays null, never invented
    assert by_id["HID_BAD"]["provisional_decision"] == "RE-IMAGE"
    assert by_id["HID_0001"]["provisional_decision"] == "REFER"  # mel at 0.9
    assert by_id["HID_0000"]["provisional_decision"] == "AUTO TRIAGE"
    assert all(r["ground_truth"] is None for r in records)

    paths = mod.write_outputs(records, tmp / "out")
    pred_rows = [json.loads(l) for l in Path(paths["predictions"]).read_text().splitlines()]
    assert len(pred_rows) == 7
    assert pred_rows[0]["probabilities"] is None or set(pred_rows[0]["probabilities"]) == set(CLASSES)
    csv_text = Path(paths["predictions_csv"]).read_text()
    assert csv_text.count("\n") == 8  # header + 7 rows


def _load_script(name, filename):
    import importlib.util
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hidden_ensemble_and_class_bias(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load_script("run_hidden_ens", "12_run_hidden.py")
    from dermaguard.schemas import DiagnosisResult

    class ProbsAgent:
        def __init__(self, probs, model):
            self._probs, self._model, self.seen_tta = probs, model, []
        def predict(self, image_id, path, tta=False):
            self.seen_tta.append(tta)
            return DiagnosisResult.from_probs(image_id, self._probs, self._model,
                                              "a" * 64, tta)

    pa = [0.05, 0.05, 0.10, 0.05, 0.60, 0.10, 0.05]   # mel-heavy
    pb = [0.10, 0.10, 0.10, 0.10, 0.10, 0.40, 0.10]   # nv-heavy
    A, B = ProbsAgent(pa, "effb0"), ProbsAgent(pb, "effb0")
    idx = {"IMG1": "unused.jpg"}

    class Q:
        def assess(self, image_id, path):
            return quality(image_id)

    # equal-weight average: (mel .35, nv .25) -> mel still wins
    rec = mod.run_hidden(idx, Q(), [A, B])[0]
    probs = rec["diagnosis"]["probabilities"]
    for i, c in enumerate(CLASSES):
        assert abs(probs[c] - (pa[i] + pb[i]) / 2) < 1e-9
    assert rec["diagnosis"]["predicted_class"] == "mel"
    assert rec["diagnosis"]["model"].endswith("+ensemble")

    # class bias: push nv up by +1.0 in log space -> nv wins after correction
    bias = [0.0] * len(CLASSES)
    bias[CLASSES.index("nv")] = 1.0
    rec2 = mod.run_hidden(idx, Q(), [A, B], class_bias=bias)[0]
    assert rec2["diagnosis"]["predicted_class"] == "nv"
    assert rec2["diagnosis"]["model"].endswith("+biascorr")
    expected = mod.adjust_probs([(pa[i] + pb[i]) / 2 for i in range(len(CLASSES))], bias)
    for i, c in enumerate(CLASSES):
        assert abs(rec2["diagnosis"]["probabilities"][c] - expected[i]) < 1e-9

    # adjust_probs must match scripts/13's adjust exactly (same stream math)
    s13 = _load_script("fit_bias", "13_fit_class_bias.py")
    import numpy as np
    P = np.array([[0.05, 0.05, 0.10, 0.05, 0.60, 0.10, 0.05]])
    ref = s13.adjust(P, np.array(bias))[0]
    got = mod.adjust_probs(list(P[0]), bias)
    assert max(abs(ref[i] - got[i]) for i in range(len(CLASSES))) < 1e-12

    # load_class_bias: order + tta flag + validation
    good = tmp / "bias.json"
    good.write_text(json.dumps({"bias": {c: 0.1 * i for i, c in enumerate(CLASSES)},
                                "tta": True}))
    vec, tta_flag = mod.load_class_bias(good)
    assert tta_flag is True and vec == [0.1 * i for i in range(len(CLASSES))]
    bad = tmp / "bias_bad.json"
    bad.write_text(json.dumps({"bias": {"nv": 0.0}}))
    try:
        mod.load_class_bias(bad)
        raise AssertionError("incomplete bias file must be rejected")
    except ValueError:
        pass


def test_hidden_ensemble_matches_val_probs_pipeline():
    """Issue #34: on 50 val images (labels dropped) the ensemble runner's
    output must match the val_probs pipeline. Both ensemble members serve
    the recorded val_probs rows, so the averaged output must reproduce the
    pipeline's probabilities and predictions exactly."""
    import csv as _csv
    mod = _load_script("run_hidden_vp", "12_run_hidden.py")
    from dermaguard.schemas import DiagnosisResult

    probs_csv = ROOT / "runs/effb0_s42/val_probs.csv"
    if not probs_csv.exists():
        print("  (skipped: runs/effb0_s42/val_probs.csv not present locally)")
        return
    with open(probs_csv) as f:
        rows = list(_csv.DictReader(f))[:50]
    by_id = {r["image_id"]: r for r in rows}

    class CsvAgent:
        def predict(self, image_id, path, tta=False):
            r = by_id[image_id]
            return DiagnosisResult.from_probs(
                image_id, [float(r[f"p_{c}"]) for c in CLASSES],
                r["model"], r["checkpoint_sha256"], tta)

    class Q:
        def assess(self, image_id, path):
            return quality(image_id)

    index = {r["image_id"]: f"unused/{r['image_id']}.jpg" for r in rows}
    records = mod.run_hidden(index, Q(), [CsvAgent(), CsvAgent()])
    assert len(records) == 50
    for rec in records:
        src = by_id[rec["image_id"]]
        assert rec["diagnosis"]["predicted_class"] == src["pred"], rec["image_id"]
        for c in CLASSES:
            assert abs(rec["diagnosis"]["probabilities"][c] - float(src[f"p_{c}"])) < 1e-6
        assert rec["ground_truth"] is None  # labels dropped, as on event day


def test_form_values_counting():
    """The L1 web-form values (scripts/09 on main, #32): total/correct from
    the confusion matrix, re-image from FAIL/ERROR quality cases."""
    s09 = _load_script("submit09", "09_submit.py")
    metrics = {"full": {"confusion_matrix": [[3, 1], [1, 5]]},
               "meta": {"model": "m", "checkpoint_sha256": "x"}}
    cases = [{"quality": {"status": "PASS"}}, {"quality": {"status": "FAIL"}},
             {"quality": {"status": "WARN"}}, {"quality": {"status": "ERROR"}}]
    v = s09.form_values(metrics, cases)
    assert v["total_cases"] == 10 and v["correct_predictions"] == 8
    assert v["incorrect_predictions"] == 2 and v["quality_reimage_count"] == 2, v


if __name__ == "__main__":
    test_combine_with_policy_decisions()
    test_pipeline_with_policy_and_triage_section()
    test_hidden_runner_with_fake_agents()
    test_hidden_ensemble_and_class_bias()
    test_hidden_ensemble_matches_val_probs_pipeline()
    test_form_values_counting()
    print("all Track D round-2 tests passed")
