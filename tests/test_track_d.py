"""Track D tests: orchestrator rules, metrics sanity, and an end-to-end run of
scripts 07 -> 08 -> 09 --dry-run on small fake inputs (issue #4 asks for the
pipeline to be tested on fake inputs before the real ones arrive).

Runs under pytest, or directly:  python tests/test_track_d.py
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
from dermaguard.metrics import classification_metrics, evaluate
from dermaguard.orchestrator import combine, combine_many, triage_policy
from dermaguard.schemas import DiagnosisResult, QualityReport


def quality(status, image_id="x"):
    return QualityReport(image_id=image_id, status=status,
                         quality_score=None if status == "ERROR" else 0.9,
                         checks={}, reasons=[f"fake {status}"], elapsed_ms=1.0).to_dict()


def diagnosis(cls="nv", conf=0.9, image_id="x"):
    probs = [(1 - conf) / 6.0] * len(CLASSES)
    probs[CLASSES.index(cls)] = conf
    return DiagnosisResult.from_probs(image_id, probs, "efficientnet_b0", "fakesha", False).to_dict()


def test_combine_rules():
    r = combine(quality("PASS"), diagnosis())
    assert (r.reliability, r.provisional_decision) == ("reliable", None)
    r = combine(quality("WARN"), diagnosis())
    assert (r.reliability, r.provisional_decision) == ("degraded", None)
    for status in ("FAIL", "ERROR"):
        r = combine(quality(status), diagnosis())
        assert (r.reliability, r.provisional_decision) == ("unassessable", "RE-IMAGE")
        assert r.diagnosis is not None  # diagnosis is kept and still evaluated
    r = combine(quality("PASS"), None)
    assert (r.reliability, r.provisional_decision) == ("unassessable", "RE-IMAGE")
    assert r.diagnosis is None
    r.validate()


def test_combine_many_missing_quality_becomes_error():
    # An image with no quality report at all is preserved, as an ERROR case.
    records = combine_many(["a", "b"], {"a": quality("PASS", "a")},
                           {"a": diagnosis(image_id="a"), "b": diagnosis(image_id="b")})
    assert len(records) == 2
    missing = records[1]
    assert missing.image_id == "b" and missing.quality["status"] == "ERROR"
    assert (missing.reliability, missing.provisional_decision) == ("unassessable", "RE-IMAGE")
    missing.validate()


def test_triage_stub_returns_no_decision():
    assert triage_policy(quality("PASS"), diagnosis()) == (None, [], {})


def test_metrics_perfect_predictions():
    y = np.repeat(np.arange(len(CLASSES)), 4)
    probs = np.full((len(y), len(CLASSES)), 0.02)
    probs[np.arange(len(y)), y] = 0.88
    probs = probs / probs.sum(1, keepdims=True)
    m = classification_metrics(y, probs)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["melanoma"]["sensitivity"] == 1.0 and m["high_risk"]["sensitivity"] == 1.0
    assert sum(sum(row) for row in m["confusion_matrix"]) == len(y)
    labels = [CLASSES[i] for i in y]
    groups = [f"lesion_{i % 5}" for i in range(len(y))]
    m2 = evaluate(labels, probs, groups=groups, n_resamples=50)
    ci = m2["bootstrap_95ci"]["accuracy"]
    assert ci["ci_low"] <= 1.0 <= ci["ci_high"]


def _write_fake_inputs(tmp: Path, n_per_class=3):
    rows, probs_rows, quality_lines = [], [], []
    rng = np.random.default_rng(0)
    statuses = ["PASS", "WARN", "FAIL", "PASS"]
    k = 0
    for ci, cls in enumerate(CLASSES):
        for j in range(n_per_class):
            image_id = f"ISIC_{k:07d}"
            lesion_idx = k // 2  # two images share a lesion; membership is per-lesion
            rows.append({"image_id": image_id, "label": cls,
                         "lesion_id": f"HAM_{lesion_idx:05d}",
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
            quality_lines.append(json.dumps(
                QualityReport(image_id=image_id, status=status, quality_score=0.8,
                              checks={}, reasons=["fake"], elapsed_ms=1.0).to_dict()))
            k += 1
    split = tmp / "val.csv"
    pd.DataFrame(rows).to_csv(split, index=False)
    probs = tmp / "val_probs.csv"
    pd.DataFrame(probs_rows).to_csv(probs, index=False)
    quality_path = tmp / "val_quality.jsonl"
    quality_path.write_text("\n".join(quality_lines) + "\n")
    return split, probs, quality_path, len(rows)


def test_end_to_end_scripts(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    split, probs, quality_path, n = _write_fake_inputs(tmp)
    py = sys.executable

    def run(*argv):
        subprocess.run([py, *argv], check=True, cwd=ROOT, capture_output=True, text=True)

    cases = tmp / "agent_outputs.jsonl"
    run("scripts/07_orchestrate.py", "--probs", str(probs), "--quality", str(quality_path),
        "--split", str(split), "--out", str(cases), "--expected-count", str(n))
    records = [json.loads(l) for l in cases.read_text().splitlines()]
    assert len(records) == n
    assert any(r["reliability"] == "unassessable" and r["provisional_decision"] == "RE-IMAGE"
               for r in records)

    out_dir = tmp / "metrics"
    summary = tmp / "day1_summary.md"
    run("scripts/08_evaluate.py", "--cases", str(cases), "--split", str(split),
        "--out", str(out_dir), "--fig-dir", str(tmp / "figures"), "--summary", str(summary),
        "--bootstrap", "50", "--probs", str(probs))
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["full"]["n"] == n
    assert metrics["baseline_all_nv"]["class"] == "nv"
    assert metrics["quality"]["status_counts"] and metrics["by_quality_status"]
    assert metrics["tta"] is not None and metrics["tta"]["n"] == n  # side-by-side via --probs
    assert "by_quality_check" in metrics
    split_df = pd.read_csv(split)
    expected_disjoint = int((split_df["lesion_in_train"] == False).sum())  # noqa: E712 - CSV bool column
    assert metrics["lesion_disjoint"] is not None and metrics["lesion_disjoint"]["n"] == expected_disjoint
    assert summary.exists() and "Day 1 summary" in summary.read_text()

    config = tmp / "api.json"
    config.write_text(json.dumps({"endpoint": "https://example.invalid/api", "team_id": "test-team",
                                  "timeout_s": 30, "max_retries": 3}))
    sub_dir = tmp / "submission"
    run("scripts/09_submit.py", "--dry-run", "--config", str(config),
        "--metrics", str(out_dir / "metrics.json"), "--out", str(sub_dir))
    payload = json.loads((sub_dir / "payload.json").read_text())
    assert payload["team_id"] == "test-team" and payload["n_val"] == n
    assert not (sub_dir / "response.json").exists()  # dry run sends nothing


if __name__ == "__main__":
    test_combine_rules()
    test_combine_many_missing_quality_becomes_error()
    test_triage_stub_returns_no_decision()
    test_metrics_perfect_predictions()
    test_end_to_end_scripts()
    print("all Track D tests passed")
