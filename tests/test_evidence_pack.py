"""Issue #105: evidence pack generator (scripts/21_evidence_pack.py).

Builds a 3-record synthetic run shaped exactly like
pipeline.SixAgentSystem.analyze output, written the way
scripts/12_run_hidden.py --system writes it (case_records.jsonl,
health_submission.csv, audit_chain.jsonl, manifest.json), then checks the
happy path, a tampered record caught by the audit self-check, a CSV
mismatch caught, and a record missing an agent block caught.
"""

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.audit import AuditChain


def _load():
    spec = importlib.util.spec_from_file_location(
        "evidence_pack", ROOT / "scripts/21_evidence_pack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record(image_id, kind):
    """One full SixAgentSystem-shaped record. kind: auto | refer | reimage."""
    base = {
        "image_id": image_id,
        "agents_available": {"A1_quality": True, "A2_diagnosis": True,
                             "A3_lesion": True, "A4_context": True,
                             "A5_safety": True, "A6_coordinator": True},
        "A1_quality": {"image_id": image_id, "status": "PASS",
                       "quality_score": 0.93,
                       "checks": {"blur": {"name": "blur", "value": 120.0,
                                           "warn": 60.0, "fail": 30.0,
                                           "higher_is_worse": False,
                                           "severity": 0.0, "flag": "ok",
                                           "extras": {}}},
                       "reasons": [], "elapsed_ms": 3.1,
                       "agent": "image_quality", "version": "test"},
        "A2_diagnosis": {"image_id": image_id, "model": "fake",
                         "checkpoint_sha256": "ab" * 32, "tta": True,
                         "predicted_class": "nv", "confidence": 0.81,
                         "probabilities": {"akiec": 0.01, "bcc": 0.02,
                                           "bkl": 0.05, "df": 0.01,
                                           "mel": 0.06, "nv": 0.81,
                                           "vasc": 0.04},
                         "top2": [["nv", 0.81], ["mel", 0.06]],
                         "margin": 0.75, "entropy": 0.72,
                         "agent": "diagnosis", "version": "test"},
        "A2_members": [],
        "A2_conformal": {"alpha": 0.05, "coverage_target": 0.95,
                         "set": ["nv"], "size": 1, "contains_high_risk": False},
        "A2_stability": {"reference_class": "nv", "flip_rate": 0.0,
                         "switched_under": [], "switched_to": {},
                         "max_total_variation": 0.01, "stable": True},
        "A2_uncertainty": {"total": 0.72, "aleatoric": 0.61,
                           "epistemic": 0.11, "n_models": 3},
        "evidence_fusion": None,
        "A3_lesion": {"image_id": image_id,
                      "features": {"asymmetry": 0.12, "n_colors": 2.0},
                      "suspicion_score": 0.18, "suspicion_level": "LOW",
                      "reliability_flags": [], "reasons": ["regular border"],
                      "agent": "lesion_analysis", "version": "test"},
        "A4_context": {"image_id": image_id, "age": 54.0, "sex": "female",
                       "localization": "back", "missing_fields": [],
                       "risk_score": 0.21, "risk_indicator": "LOW",
                       "evidence": ["age band 50-59"],
                       "agent": "context", "version": "test"},
        "A5_safety": {"image_id": image_id, "level": "OK", "veto": False,
                      "triggers": [],
                      "justification": ["No conflict between agents."],
                      "agent": "safety", "version": "test"},
        "A6_final": {"image_id": image_id, "prediction": "nv",
                     "decision": "AUTO TRIAGE",
                     "rationale": ["A1 Image Quality: PASS",
                                   "R4: below the referral threshold."],
                     "trace": {"quality_status": "PASS", "prediction": "nv",
                               "confidence": 0.81, "rule": "R4",
                               "p_high_risk": 0.09, "threshold": 0.142,
                               "rejected": {"RE-IMAGE": "image quality is PASS, usable for analysis",
                                            "REFER": "no safety veto and P(high-risk) below the threshold"}},
                     "agent": "coordinator", "version": "test"},
        "csv_row": {"image_id": image_id, "prediction": "nv",
                    "decision": "AUTO_TRIAGE"},
        "elapsed_ms": 42.0,
    }
    if kind == "refer":
        base["A2_diagnosis"]["predicted_class"] = "mel"
        base["A2_diagnosis"]["confidence"] = 0.62
        base["A2_diagnosis"]["probabilities"] = {
            "akiec": 0.03, "bcc": 0.09, "bkl": 0.02, "df": 0.01,
            "mel": 0.62, "nv": 0.21, "vasc": 0.02}
        base["A2_conformal"] = {"alpha": 0.05, "coverage_target": 0.95,
                                "set": ["mel", "nv"], "size": 2,
                                "contains_high_risk": True}
        base["A5_safety"] = {"image_id": image_id, "level": "VETO",
                             "veto": True,
                             "triggers": ["model_disagreement"],
                             "justification": ["The diagnosis models disagree."],
                             "agent": "safety", "version": "test"}
        base["A6_final"] = {"image_id": image_id, "prediction": "mel",
                            "decision": "REFER",
                            "rationale": ["A5 Safety: VETO - model_disagreement",
                                          "R2: the Safety Agent vetoed an automatic decision."],
                            "trace": {"quality_status": "PASS",
                                      "prediction": "mel", "confidence": 0.62,
                                      "safety_level": "VETO", "rule": "R2",
                                      "rejected": {"RE-IMAGE": "image quality is PASS, usable for analysis",
                                                   "AUTO TRIAGE": "the Safety Agent vetoed automation"}},
                            "agent": "coordinator", "version": "test"}
        base["csv_row"] = {"image_id": image_id, "prediction": "mel",
                           "decision": "REFER"}
    if kind == "reimage":
        base["A1_quality"]["status"] = "FAIL"
        base["A1_quality"]["quality_score"] = 0.31
        base["A1_quality"]["checks"] = {"blur": {"name": "blur", "value": 12.0,
                                                 "warn": 60.0, "fail": 30.0,
                                                 "higher_is_worse": False,
                                                 "severity": 1.0, "flag": "fail",
                                                 "extras": {}}}
        base["A1_quality"]["reasons"] = ["blur below the fail threshold"]
        base["A2_diagnosis"] = None
        base["A2_conformal"] = None
        base["A2_stability"] = None
        base["A2_uncertainty"] = None
        base["A3_lesion"] = {"image_id": image_id, "features": {},
                             "suspicion_score": None,
                             "suspicion_level": "UNKNOWN",
                             "reliability_flags": ["segmentation_failed"],
                             "reasons": [],
                             "agent": "lesion_analysis", "version": "test"}
        base["A4_context"]["age"] = None
        base["A4_context"]["missing_fields"] = ["age"]
        base["A5_safety"] = {"image_id": image_id, "level": "OK", "veto": False,
                             "triggers": [],
                             "justification": ["No diagnosis to review."],
                             "agent": "safety", "version": "test"}
        base["A6_final"] = {"image_id": image_id, "prediction": "nv",
                            "decision": "RE-IMAGE",
                            "rationale": ["A1 Image Quality: FAIL",
                                          "R1: the image is not usable, so a new image is requested."],
                            "trace": {"quality_status": "FAIL", "rule": "R1",
                                      "rejected": {"REFER": "the image must be retaken before any referral",
                                                   "AUTO TRIAGE": "an unusable image cannot be screened automatically"}},
                            "agent": "coordinator", "version": "test"}
        base["csv_row"] = {"image_id": image_id, "prediction": "nv",
                           "decision": "RE_IMAGE"}
    return base


def _build_run(tmp: Path) -> list[dict]:
    """Write the four run files for 3 records; returns the records."""
    records = [_record("IMG_0001", "auto"), _record("IMG_0002", "refer"),
               _record("IMG_0003", "reimage")]
    with open(tmp / "case_records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    official = {"AUTO_TRIAGE": "AUTO-TRIAGE", "REFER": "REFER",
                "RE_IMAGE": "RE-IMAGE"}
    with open(tmp / "health_submission.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "predicted_label", "decision"])
        for r in records:
            row = r["csv_row"]
            w.writerow([row["image_id"], row["prediction"] or "",
                        official[row["decision"]]])
    chain = AuditChain(tmp / "audit_chain.jsonl", {"sha256": "f" * 64})
    for r in records:
        chain.append(r, "a" * 64, None)
    submission_sha = hashlib.sha256(
        (tmp / "health_submission.csv").read_bytes()).hexdigest()
    manifest = {"kind": "hidden_submission_manifest", "mode": "level2-system",
                "created_utc": "2026-10-31T04:00:00Z", "n_images": 3,
                "runs": [{"run_dir": "runs/fake",
                          "checkpoint_sha256": "b" * 64}],
                "configs": {"triage_policy.json": "c" * 64},
                "submission_sha256": submission_sha,
                "audit": {"path": str(tmp / "audit_chain.jsonl"),
                          **chain.summary()}}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                       encoding="utf-8")
    return records


def _expect_failure(mod, tmp):
    try:
        mod.generate(tmp)
    except mod.EvidencePackError as e:
        return str(e)
    raise AssertionError("generate() must fail loudly on a broken run")


def test_happy_path(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    _build_run(tmp)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in tmp.iterdir() if p.is_file()}
    result = mod.generate(tmp)
    assert result["n_cases"] == 3
    evidence = tmp / "evidence"
    index = (evidence / "index.md").read_text(encoding="utf-8")
    assert "Merkle root" in index and "AUTO_TRIAGE: 1" in index
    assert "model_disagreement: 1" in index
    assert "A3 lesion scored: 2 of 3" in index
    assert "A4 age present: 2 of 3" in index
    assert "[case](cases/IMG_0002.md)" in index
    for image_id in ("IMG_0001", "IMG_0002", "IMG_0003"):
        assert (evidence / "cases" / f"{image_id}.md").exists()
    case = (evidence / "cases" / "IMG_0002.md").read_text(encoding="utf-8")
    order = [case.index(f"## {s}") for s in
             ("A1", "A2", "A3", "A4", "A5", "A6", "Submitted CSV row", "Audit entry")]
    assert order == sorted(order)  # fixed section order
    assert "IMG_0002,mel,REFER" in case
    assert "model_disagreement" in case and "R2" in case
    reimage = (evidence / "cases" / "IMG_0003.md").read_text(encoding="utf-8")
    assert "Failed checks:" in reimage and "blur" in reimage
    assert "IMG_0003,nv,RE-IMAGE" in reimage
    # read-only: the run's own files are byte-identical afterwards
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in tmp.iterdir() if p.is_file()}
    assert before == after


def test_tampered_record_caught(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    _build_run(tmp)
    lines = (tmp / "case_records.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["A5_safety"]["level"] = "OK"  # edited after the chain was written
    record["A5_safety"]["veto"] = False
    lines[1] = json.dumps(record)
    (tmp / "case_records.jsonl").write_text("\n".join(lines) + "\n",
                                            encoding="utf-8")
    message = _expect_failure(mod, tmp)
    assert "audit chain" in message, message
    assert not (tmp / "evidence").exists()  # no pack from a broken run


def test_csv_mismatch_caught(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    _build_run(tmp)
    text = (tmp / "health_submission.csv").read_text(encoding="utf-8")
    (tmp / "health_submission.csv").write_text(
        text.replace("IMG_0002,mel,REFER", "IMG_0002,mel,AUTO-TRIAGE"),
        encoding="utf-8")
    message = _expect_failure(mod, tmp)
    assert "IMG_0002" in message and "decision" in message, message


def test_missing_agent_block_caught(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    mod = _load()
    _build_run(tmp)
    lines = (tmp / "case_records.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    del record["A3_lesion"]
    lines[0] = json.dumps(record)
    (tmp / "case_records.jsonl").write_text("\n".join(lines) + "\n",
                                            encoding="utf-8")
    message = _expect_failure(mod, tmp)
    assert "A3_lesion" in message, message


if __name__ == "__main__":
    test_happy_path()
    test_tampered_record_caught()
    test_csv_mismatch_caught()
    test_missing_agent_block_caught()
    print("all evidence-pack tests passed")
