"""Event-day hidden-set runner (issue #16, item 5).

The organizers rank teams on a hidden set with NEW image ids, released on
event day. This script runs the full pipeline on a folder of images - no
labels, no split CSV:

  Image Quality Agent -> Diagnosis Agent -> orchestrator (+ Level 2 triage
  when a fitted policy is given) -> predictions file.

Usage:
  python scripts/12_run_hidden.py --images <dir> --run <model dir> \
      [--policy configs/triage_policy.json] [--tta] [--limit N] \
      [--out-dir outputs/hidden]

Outputs (in --out-dir):
  case_records.jsonl  one validated CaseRecord per image (ground_truth null)
  predictions.jsonl   one prediction row per image (organizer-facing)
  predictions.csv     the same rows as CSV

The organizers' exact predictions format is mapped in ONE place:
to_prediction_row(). If their schema differs, only that function changes.

Every image produces a record: an unreadable image becomes an ERROR quality
report with a null diagnosis and a RE-IMAGE decision; a failed diagnosis
likewise stays in the output as a null diagnosis. Timing is printed at the
end (total + seconds per image).
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.data import index_images
from dermaguard.labels import CLASSES
from dermaguard.orchestrator import combine


def to_prediction_row(record: dict) -> dict:
    """Organizer-facing prediction for one case. Single adapter for the
    hidden-set predictions format."""
    d = record.get("diagnosis")
    return {
        "image_id": record["image_id"],
        "predicted_class": d["predicted_class"] if d else None,
        "probabilities": ({c: round(float(d["probabilities"][c]), 6) for c in CLASSES} if d else None),
        "decision": record.get("provisional_decision"),
        "quality_status": record["quality"]["status"],
        "reliability": record["reliability"],
    }


def run_hidden(image_index: dict, quality_agent, diagnosis_agent, policy=None,
               tta: bool = False) -> list[dict]:
    """Run the pipeline over {image_id: path}. Agents are injected so the
    orchestration is testable without a checkpoint; main() passes the real
    agents. Returns validated CaseRecord dicts, one per image, sorted by id."""
    records = []
    for image_id in sorted(image_index):
        path = image_index[image_id]
        quality = quality_agent.assess(image_id, path)  # returns ERROR reports itself
        diagnosis = None
        try:
            diagnosis = diagnosis_agent.predict(image_id, path, tta=tta)
        except Exception as e:  # a failed diagnosis must not lose the case
            print(f"  WARNING: diagnosis failed for {image_id}: {type(e).__name__}: {e}")
        record = combine(quality, diagnosis, ground_truth=None, policy=policy)
        records.append(record.validate().to_dict())
    return records


def write_outputs(records: list[dict], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "case_records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    rows = [to_prediction_row(r) for r in records]
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "predicted_class"] + [f"p_{c}" for c in CLASSES]
                   + ["decision", "quality_status", "reliability"])
        for row in rows:
            probs = row["probabilities"] or {}
            w.writerow([row["image_id"], row["predicted_class"] or ""]
                       + [probs.get(c, "") for c in CLASSES]
                       + [row["decision"] or "", row["quality_status"], row["reliability"]])
    return {"records": out_dir / "case_records.jsonl", "predictions": out_dir / "predictions.jsonl",
            "predictions_csv": out_dir / "predictions.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="directory of hidden-set images (any layout)")
    ap.add_argument("--run", required=True, help="model run dir containing model.pt")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/hidden"))
    ap.add_argument("--policy", default=None,
                    help="fitted triage policy JSON (scripts/10 output); default: "
                         "configs/triage_policy.json when it exists")
    ap.add_argument("--quality-thresholds", default=str(ROOT / "configs/quality_thresholds.json"),
                    help="frozen Track C thresholds (scripts/02 output)")
    ap.add_argument("--tta", action="store_true", help="use test-time augmentation")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N images (smoke test)")
    args = ap.parse_args()

    image_index = index_images([args.images])
    if not image_index:
        raise SystemExit(f"no images found under {args.images}")
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit(f"--limit must be >= 1, got {args.limit}")
        image_index = dict(sorted(image_index.items())[:args.limit])
    print(f"{len(image_index)} images indexed under {args.images}")

    thresholds_path = Path(args.quality_thresholds)
    if not thresholds_path.exists():
        raise SystemExit(f"quality thresholds not found: {thresholds_path} "
                         "(run scripts/02_calibrate_quality.py first, or pass --quality-thresholds)")
    ckpt = Path(args.run) / "model.pt"
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt} (pass --run with the trained model dir)")

    from dermaguard.agents.diagnosis import DiagnosisAgent
    from dermaguard.agents.quality import ImageQualityAgent

    quality_agent = ImageQualityAgent(thresholds_path=thresholds_path)
    diagnosis_agent = DiagnosisAgent.load(ckpt)
    print(f"diagnosis model: {diagnosis_agent.meta['model']} (checkpoint sha256 {diagnosis_agent.sha[:12]}...)")

    policy = None
    if args.policy and not Path(args.policy).exists():
        raise SystemExit(f"triage policy not found: {args.policy} "
                         "(fit it with scripts/10_fit_triage.py, or omit --policy for Level 1 only)")
    policy_path = args.policy or (ROOT / "configs/triage_policy.json")
    if Path(policy_path).exists():
        from dermaguard.triage import TriagePolicy
        policy = TriagePolicy.load(policy_path)
        print(f"triage policy loaded: tau_risk={policy.tau_risk} temperature={policy.temperature} ({policy_path})")
        # The policy's T and tau_risk were fit on either plain or TTA probabilities; use the same.
        fit_tta = json.loads(Path(policy_path).read_text()).get("tta")
        if fit_tta is not None and bool(fit_tta) != args.tta:
            print(f"  NOTE: policy was fit with tta={fit_tta}; overriding --tta to match")
            args.tta = bool(fit_tta)
    else:
        print("no triage policy found - records will carry Level 1 decisions only")

    t0 = time.perf_counter()
    records = run_hidden(image_index, quality_agent, diagnosis_agent, policy=policy, tta=args.tta)
    elapsed = time.perf_counter() - t0
    paths = write_outputs(records, Path(args.out_dir))

    qual = Counter(r["quality"]["status"] for r in records)
    dec = Counter(r["provisional_decision"] for r in records)
    print(f"wrote {paths['records']} ({len(records)} CaseRecords)")
    print(f"wrote {paths['predictions']} + {paths['predictions_csv']}")
    print(f"  quality:   {dict(qual)}")
    print(f"  decisions: {dict(dec)}")
    print(f"  timing: {elapsed:.1f}s total, {elapsed / max(len(records), 1):.3f}s per image")


if __name__ == "__main__":
    main()
