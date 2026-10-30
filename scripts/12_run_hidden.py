"""Event-day hidden-set runner (issue #16, item 5; ensemble in issue #34).

The organizers rank teams on a hidden set with NEW image ids, released on
event day. This script runs the full pipeline on a folder of images - no
labels, no split CSV:

  Image Quality Agent -> Diagnosis Agent(s) -> orchestrator (+ Level 2 triage
  when a fitted policy is given) -> predictions file.

--run accepts SEVERAL model dirs: their probabilities are averaged with
equal weight (the same ensemble as scripts/14_ensemble_probs.py).
--class-bias configs/class_bias.json (scripts/13 output) applies the
class-prior correction as softmax(log p + b) to the ensemble probabilities,
in the same stream (TTA or plain) the bias was fit on - the bias file's own
"tta" flag decides the stream, exactly like the triage policy handling.

Usage:
  python scripts/12_run_hidden.py --images <dir> --run <model dir> [<model dir> ...] \
      [--class-bias configs/class_bias.json] \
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
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.data import index_images
from dermaguard.labels import CLASSES
from dermaguard.orchestrator import combine
from dermaguard.schemas import DiagnosisResult

_BIAS_EPS = 1e-7  # same clipping as scripts/13_fit_class_bias.adjust


def load_class_bias(path) -> tuple[list[float], bool]:
    """Load a scripts/13 class-bias file. Returns (bias vector in CLASSES
    order, tta flag recorded at fit time). Raises ValueError on a malformed
    file - a wrong bias silently applied would corrupt every prediction."""
    data = json.loads(Path(path).read_text())
    bias_map = data.get("bias")
    if not isinstance(bias_map, dict) or set(bias_map) != set(CLASSES):
        raise ValueError(
            f"class bias file {path} must contain a 'bias' object with exactly "
            f"the classes {CLASSES}")
    return [float(bias_map[c]) for c in CLASSES], bool(data.get("tta", False))


def adjust_probs(probs: list[float], bias: list[float]) -> list[float]:
    """softmax(log p + b) for one case - identical math to
    scripts/13_fit_class_bias.adjust."""
    z = [math.log(min(max(p, _BIAS_EPS), 1.0)) + b for p, b in zip(probs, bias)]
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def ensemble_diagnosis(agents: list, image_id: str, path, tta: bool,
                       class_bias: list[float] | None = None) -> DiagnosisResult:
    """Equal-weight probability average over the agents (the
    scripts/14_ensemble_probs.py ensemble), then the optional class-bias
    correction. A single agent with no bias returns its result unchanged."""
    results = [a.predict(image_id, path, tta=tta) for a in agents]
    if len(results) == 1 and class_bias is None:
        return results[0]
    probs = [sum(r.probabilities[c] for r in results) / len(results) for c in CLASSES]
    model = "+".join(r.model for r in results)
    sha = "+".join(r.checkpoint_sha256 for r in results)
    if len(results) > 1:
        model += "+ensemble"
    if class_bias is not None:
        probs = adjust_probs(probs, class_bias)
        model += "+biascorr"
    return DiagnosisResult.from_probs(image_id, probs, model, sha, tta).validate()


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
               tta: bool = False, class_bias: list[float] | None = None) -> list[dict]:
    """Run the pipeline over {image_id: path}. Agents are injected so the
    orchestration is testable without a checkpoint; main() passes the real
    agents. diagnosis_agent may be a single agent or a list (ensemble:
    equal-weight probability average, then the optional class bias).
    Returns validated CaseRecord dicts, one per image, sorted by id."""
    agents = diagnosis_agent if isinstance(diagnosis_agent, list) else [diagnosis_agent]
    records = []
    for image_id in sorted(image_index):
        path = image_index[image_id]
        quality = quality_agent.assess(image_id, path)  # returns ERROR reports itself
        diagnosis = None
        try:
            diagnosis = ensemble_diagnosis(agents, image_id, path, tta=tta,
                                           class_bias=class_bias)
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
    ap.add_argument("--run", required=True, nargs="+",
                    help="one or more model run dirs containing model.pt; several "
                         "dirs are ensembled by equal-weight probability averaging")
    ap.add_argument("--class-bias", default=None,
                    help="class-bias JSON from scripts/13 (configs/class_bias.json); "
                         "applied as log p + b in the stream it was fit on")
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
    ckpts = []
    for run_dir in args.run:
        ckpt = Path(run_dir) / "model.pt"
        if not ckpt.exists():
            raise SystemExit(f"checkpoint not found: {ckpt} (pass --run with trained model dirs)")
        ckpts.append(ckpt)

    class_bias, bias_tta = None, None
    if args.class_bias:
        if not Path(args.class_bias).exists():
            raise SystemExit(f"class bias file not found: {args.class_bias} "
                             "(fit it with scripts/13_fit_class_bias.py, or omit --class-bias)")
        class_bias, bias_tta = load_class_bias(args.class_bias)
        print(f"class bias loaded from {args.class_bias} (fit on tta={bias_tta} stream)")

    from dermaguard.agents.diagnosis import DiagnosisAgent
    from dermaguard.agents.quality import ImageQualityAgent

    quality_agent = ImageQualityAgent(thresholds_path=thresholds_path)
    diagnosis_agents = [DiagnosisAgent.load(c) for c in ckpts]
    for a in diagnosis_agents:
        print(f"diagnosis model: {a.meta['model']} (checkpoint sha256 {a.sha[:12]}...)")
    if len(diagnosis_agents) > 1:
        print(f"ensemble: equal-weight probability average over {len(diagnosis_agents)} runs")

    policy = None
    policy_tta = None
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
        policy_tta = None if fit_tta is None else bool(fit_tta)
        if fit_tta is not None and bool(fit_tta) != args.tta:
            print(f"  NOTE: policy was fit with tta={fit_tta}; overriding --tta to match")
            args.tta = bool(fit_tta)
    else:
        print("no triage policy found - records will carry Level 1 decisions only")

    if bias_tta is not None and bias_tta != args.tta:
        # The bias was fit on one stream; applying it to the other would
        # silently change every prediction. Same rule as the triage policy.
        if policy_tta is not None:
            raise SystemExit(
                f"stream conflict: triage policy was fit with tta={policy_tta} but the "
                f"class bias with tta={bias_tta}; refit one of them on the same stream")
        print(f"  NOTE: class bias was fit with tta={bias_tta}; overriding --tta to match")
        args.tta = bias_tta

    t0 = time.perf_counter()
    records = run_hidden(image_index, quality_agent, diagnosis_agents, policy=policy,
                         tta=args.tta, class_bias=class_bias)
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
