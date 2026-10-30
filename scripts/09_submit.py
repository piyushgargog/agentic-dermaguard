"""Level 1 form values: the four numbers the organizers' web form asks for.

The organizers collect Level 1 through a web form on the participant workspace
(c-thon.vercel.app, Health · Level 1), not an API, so nothing is sent from here and no
token is needed. This prints the values and writes them to outputs/submission/l1_form.json;
a team member types them into the form.

  total_cases            must equal the official eval count (1,942)
  correct_predictions    eval images whose predicted class matches the metadata dx
  incorrect_predictions  total_cases - correct_predictions
  quality_reimage_count  images the quality agent marked FAIL/ERROR (RE-IMAGE)

Usage:
  python scripts/09_submit.py
  python scripts/09_submit.py --metrics outputs/metrics/metrics.json --cases outputs/agent_outputs.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

OFFICIAL_EVAL_COUNT = 1942


def form_values(metrics: dict, cases: list) -> dict:
    cm = np.array(metrics["full"]["confusion_matrix"])
    total, correct = int(cm.sum()), int(np.trace(cm))
    reimage = sum(1 for c in cases if c["quality"]["status"] in ("FAIL", "ERROR"))
    return {"total_cases": total, "correct_predictions": correct,
            "incorrect_predictions": total - correct, "quality_reimage_count": reimage,
            "accuracy": round(correct / total, 4) if total else None,
            "model": metrics["meta"].get("model"),
            "checkpoint_sha256": metrics["meta"].get("checkpoint_sha256")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(ROOT / "outputs/metrics/metrics.json"))
    ap.add_argument("--cases", default=str(ROOT / "outputs/agent_outputs.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "outputs/submission"))
    ap.add_argument("--expected-total", type=int, default=OFFICIAL_EVAL_COUNT)
    args = ap.parse_args()

    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    with open(args.cases, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    v = form_values(metrics, cases)
    if v["total_cases"] != len(cases):
        raise SystemExit(f"metrics cover {v['total_cases']} cases but {args.cases} has {len(cases)}")
    if args.expected_total and v["total_cases"] != args.expected_total:
        raise SystemExit(f"total_cases is {v['total_cases']}, the form requires {args.expected_total}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "l1_form.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    print("Level 1 form values (type these into the web form; nothing is sent from here):")
    for k in ("total_cases", "correct_predictions", "incorrect_predictions", "quality_reimage_count"):
        print(f"  {k:24s} {v[k]}")
    print(f"  (accuracy {v['accuracy']}, model {v['model']})")
    print(f"wrote {out / 'l1_form.json'}")


if __name__ == "__main__":
    main()
