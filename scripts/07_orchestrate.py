"""Orchestrate: join Track A probabilities + Track C quality reports into CaseRecords.

Inputs (defaults follow README / TASKS.md):
  --probs   runs/effb0_s42/val_probs.csv        (scripts/05 output, from Track A)
  --quality outputs/quality/val_quality.jsonl   (scripts/06 output, from Track C)
  --split   data/splits/val.csv                 (image_id, label, lesion_id, ...)
  --policy  configs/triage_policy.json          (optional, fitted by scripts/10;
            when given, provisional_decision + decision_reasons come from
            TriagePolicy.decide - Level 2 triage in the pipeline, issue #16)
Output:
  outputs/agent_outputs.jsonl - exactly one validated CaseRecord per val row,
  in split order. Missing quality reports become ERROR records and missing
  diagnoses stay null; a row is never dropped silently.

Usage:
  python scripts/07_orchestrate.py
  python scripts/07_orchestrate.py --probs <val_probs.csv> --quality <val_quality.jsonl>
  python scripts/07_orchestrate.py --policy configs/triage_policy.json
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from dermaguard.agents.diagnosis import results_from_probs_csv
from dermaguard.orchestrator import combine_many, load_quality_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", "--diagnosis", dest="probs",
                    default=str(ROOT / "runs/effb0_s42/val_probs.csv"))
    ap.add_argument("--quality", default=str(ROOT / "outputs/quality/val_quality.jsonl"))
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs/agent_outputs.jsonl"))
    ap.add_argument("--tta", action="store_true", help="use the tta_p_* probability columns")
    ap.add_argument("--policy", default=None,
                    help="fitted triage policy JSON (scripts/10 output); enables Level 2 decisions")
    ap.add_argument("--expected-count", type=int, default=None,
                    help="assert the output has exactly this many records (official val pack: 1942)")
    args = ap.parse_args()

    split = pd.read_csv(args.split)
    image_ids = split["image_id"].astype(str).tolist()
    assert len(set(image_ids)) == len(image_ids), "duplicate image_id in split"

    quality_by_id = load_quality_jsonl(args.quality)
    diagnosis_by_id = {k: v.to_dict() for k, v in results_from_probs_csv(args.probs, tta=args.tta).items()}
    # The event-day hidden set has no labels: records then carry ground_truth=None.
    ground_truth = dict(zip(image_ids, split["label"].astype(str))) if "label" in split else {}

    # Ids must match across the inputs: an id that is not in the split is a
    # hard error. A split id with no quality report / diagnosis is NOT dropped
    # (PLAN section 12): combine_many records it as an ERROR quality report /
    # null diagnosis, and the counts are printed below.
    split_ids = set(image_ids)
    for name, ids in (("quality", set(quality_by_id)), ("diagnosis", set(diagnosis_by_id))):
        extra = ids - split_ids
        assert not extra, f"{name} contains {len(extra)} ids outside the split, e.g. {sorted(extra)[:5]}"

    policy = None
    if args.policy:
        from dermaguard.triage import TriagePolicy
        policy = TriagePolicy.load(args.policy)
        fit_tta = json.loads(Path(args.policy).read_text()).get("tta")
        if fit_tta is not None and bool(fit_tta) != args.tta:
            raise SystemExit(f"policy was fit with tta={fit_tta} but --tta={args.tta}; "
                             "use the same probability stream (thresholds are not transferable)")
        print(f"triage policy: tau_risk={policy.tau_risk} temperature={policy.temperature} "
              f"tau_margin={policy.tau_margin} warn_scale={policy.warn_risk_scale} ({args.policy})")

    records = combine_many(image_ids, quality_by_id, diagnosis_by_id, ground_truth, policy=policy)
    for rec in records:
        rec.validate()
    if args.expected_count is not None:
        assert len(records) == args.expected_count, f"expected {args.expected_count} records, got {len(records)}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict()) + "\n")

    rel = Counter(r.reliability for r in records)
    qual = Counter(r.quality["status"] for r in records)
    if policy is not None:
        dec = Counter(r.provisional_decision for r in records)
        print(f"  decisions:   {dict(dec)}")
    missing_q = sum(1 for i in image_ids if i not in quality_by_id)
    missing_d = sum(1 for i in image_ids if i not in diagnosis_by_id)
    print(f"wrote {out} ({len(records)} CaseRecords, split rows: {len(image_ids)})")
    print(f"  reliability: {dict(rel)}")
    print(f"  quality:     {dict(qual)}")
    if missing_q or missing_d:
        print(f"  WARNING: {missing_q} images had no quality report (recorded as ERROR), "
              f"{missing_d} had no diagnosis (recorded as null)")


if __name__ == "__main__":
    main()
