"""Level 2 report (issue #54; contract in docs/LEVEL2_AGENTS.md).

Consumes SixAgentSystem records (JSONL, one per case, as written by
scripts/12_run_hidden.py or the eval assembly) plus a labelled split CSV,
and reports - on eval now, on the hidden set if labels are released:

  correct / incorrect AUTO_TRIAGE (correct = AUTO_TRIAGE and the
  prediction matches the label), number of REFER and RE_IMAGE, accuracy,
  macro F1, the confusion matrix and class-wise errors.

Scoring follows the Day 2 brief: accuracy and macro F1 are computed on
`prediction` for every case; REFER / RE_IMAGE counts are reported and
inspected, not counted as correct or incorrect predictions.

Usage:
  python scripts/17_report_level2.py --records outputs/level2/val_records.jsonl \
      --split data/splits/val.csv [--out reports/level2_report.md]
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.labels import CLASSES


def load_records(path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def record_prediction_decision(record: dict) -> tuple[str | None, str]:
    """(prediction, decision) from a SixAgentSystem record. The prediction
    is A2's ensemble label (csv_row), the decision the coordinator's CSV
    decision; falls back to A6_final for records without a csv_row."""
    row = record.get("csv_row") or {}
    pred = row.get("prediction")
    if pred is None and record.get("A2_diagnosis"):
        pred = record["A2_diagnosis"]["predicted_class"]
    decision = row.get("decision")
    if decision is None:
        raw = (record.get("A6_final") or {}).get("decision", "")
        decision = {"AUTO TRIAGE": "AUTO_TRIAGE", "RE-IMAGE": "RE_IMAGE"}.get(raw, raw)
    return pred, decision


def build_report(records: list[dict], labels: dict) -> dict:
    ids = [r["image_id"] for r in records]
    assert len(ids) == len(set(ids)), "duplicate image_id in records"
    missing = [i for i in ids if i not in labels]
    assert not missing, f"records without labels in the split: {missing[:5]}"

    y_true, y_pred, decisions = [], [], []
    for r in records:
        pred, decision = record_prediction_decision(r)
        assert pred in CLASSES, f"{r['image_id']}: prediction {pred!r} not in the 7 classes"
        assert decision in ("AUTO_TRIAGE", "REFER", "RE_IMAGE"), \
            f"{r['image_id']}: decision {decision!r} not in the CSV decision set"
        y_true.append(labels[r["image_id"]])
        y_pred.append(pred)
        decisions.append(decision)

    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    auto = [i for i, d in enumerate(decisions) if d == "AUTO_TRIAGE"]
    auto_correct = sum(1 for i in auto if y_pred[i] == y_true[i])
    per_class_errors = {}
    for k, c in enumerate(CLASSES):
        support = int(cm[k].sum())
        errors = int(support - cm[k][k])
        off = cm[k].copy()
        off[k] = -1  # the most frequent wrong prediction, not the (usually larger) diagonal
        per_class_errors[c] = {"support": support, "errors": errors,
                               "recall": round(float(cm[k][k] / support), 4) if support else None,
                               "top_confusion": CLASSES[int(off.argmax())] if errors else None}
    return {
        "n": len(records),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro",
                                         labels=CLASSES, zero_division=0)), 4),
        "decisions": dict(Counter(decisions)),
        "auto_triage": {"n": len(auto), "correct": auto_correct,
                        "incorrect": len(auto) - auto_correct},
        "confusion_matrix": cm.tolist(),
        "per_class_errors": per_class_errors,
    }


def render_md(rep: dict, records_name: str, split_name: str) -> str:
    d = rep["decisions"]
    lines = [
        "# Level 2 report",
        "",
        f"Records: `{records_name}` · Labels: `{split_name}` · Cases: {rep['n']}",
        "",
        "## Headline (scored on prediction, per the Day 2 brief)",
        "",
        f"- Accuracy: **{rep['accuracy']}**",
        f"- Macro F1: **{rep['macro_f1']}**",
        "",
        "## Decisions",
        "",
        f"- AUTO_TRIAGE: {d.get('AUTO_TRIAGE', 0)} "
        f"(correct {rep['auto_triage']['correct']}, incorrect {rep['auto_triage']['incorrect']})",
        f"- REFER: {d.get('REFER', 0)}",
        f"- RE_IMAGE: {d.get('RE_IMAGE', 0)}",
        "",
        "## Confusion matrix (rows = true, columns = predicted)",
        "",
        "| true \\ pred | " + " | ".join(CLASSES) + " |",
        "|" + "---|" * (len(CLASSES) + 1),
    ]
    for c, row in zip(CLASSES, rep["confusion_matrix"]):
        lines.append(f"| {c} | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## Class-wise errors", "",
              "| Class | Support | Errors | Recall | Most confused with |",
              "|---|---|---|---|---|"]
    for c in CLASSES:
        e = rep["per_class_errors"][c]
        lines.append(f"| {c} | {e['support']} | {e['errors']} | {e['recall']} | "
                     f"{e['top_confusion'] or '-'} |")
    lines += ["", "> Research prototype. Not a clinically validated diagnostic device.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="SixAgentSystem records JSONL")
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"),
                    help="labelled split CSV (image_id,label)")
    ap.add_argument("--out", default=str(ROOT / "reports/level2_report.md"))
    args = ap.parse_args()

    labels = {}
    with open(args.split, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[row["image_id"]] = row["label"]
    records = load_records(args.records)
    rep = build_report(records, labels)
    md = render_md(rep, Path(args.records).name, Path(args.split).name)
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
