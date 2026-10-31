"""Run summary for a submission CSV: the numbers the Day 2 demo must show.

Without labels (the hidden set on the day): format checks, decision counts and the
predicted-class mix per decision. With a labels CSV (eval, or the hidden set if the
labels are released): correct / incorrect AUTO_TRIAGE, accuracy, macro F1, confusion
matrix and class-wise errors, computed by the same `build_report` as
scripts/17_report_level2.py, so the dashboard and the markdown report cannot disagree.
"""

from __future__ import annotations

import csv
import importlib.util
import io
from collections import Counter

from .io import PROJECT_ROOT
from .labels import CLASSES, HIGH_RISK

HEADER = ["image_id", "prediction", "decision"]
OFFICIAL_HEADER = ["image_id", "predicted_label", "decision"]  # the organizers' upload format
DECISIONS = ("AUTO_TRIAGE", "REFER", "RE_IMAGE")
OFFICIAL_DECISION = {"AUTO-TRIAGE": "AUTO_TRIAGE", "RE-IMAGE": "RE_IMAGE"}  # accepted, read internally


def _report17():
    spec = importlib.util.spec_from_file_location("report17", PROJECT_ROOT / "scripts" / "17_report_level2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_submission(text: str) -> tuple[list[dict], list[str]]:
    """Rows and format problems, with the same checks as scripts/12_run_hidden.py --validate."""
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    if not rows or rows[0] not in (HEADER, OFFICIAL_HEADER):
        return [], [f"header must be exactly {','.join(OFFICIAL_HEADER)} (or {','.join(HEADER)}), "
                    f"got {','.join(rows[0]) if rows else 'an empty file'}"]
    out, problems = [], []
    for r in rows[1:]:
        if not r:
            continue
        if len(r) != 3:
            problems.append(f"row {','.join(r)} does not have exactly 3 fields")
            continue
        if r[1] not in CLASSES:
            problems.append(f"{r[0]}: prediction {r[1]!r} is not one of the 7 class codes")
        r[2] = OFFICIAL_DECISION.get(r[2], r[2])
        if r[2] not in DECISIONS:
            problems.append(f"{r[0]}: decision {r[2]!r} is not one of {', '.join(DECISIONS)}")
        out.append({"image_id": r[0], "prediction": r[1], "decision": r[2]})
    ids = [r["image_id"] for r in out]
    if len(ids) != len(set(ids)):
        problems.append("duplicate image_id values")
    return out, problems


def parse_labels(text: str) -> dict:
    """image_id -> class code from a CSV with an image_id column and a `label` or `dx` column."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    col = next((c for c in ("label", "dx") if c in (reader.fieldnames or [])), None)
    if "image_id" not in (reader.fieldnames or []) or col is None:
        raise ValueError("the labels CSV needs an image_id column and a label (or dx) column")
    return {r["image_id"]: r[col] for r in reader}


def summarize(submission_text: str, labels_text: str | None = None) -> dict:
    rows, problems = parse_submission(submission_text)
    decisions = Counter(r["decision"] for r in rows)
    by_decision = {d: dict(Counter(r["prediction"] for r in rows if r["decision"] == d)) for d in DECISIONS}
    out = {
        "n": len(rows),
        "valid": not problems,
        "problems": problems[:20],
        "n_problems": len(problems),
        "decisions": {d: decisions.get(d, 0) for d in DECISIONS},
        "predictions_by_decision": by_decision,
        "high_risk_predicted_auto": sum(1 for r in rows if r["decision"] == "AUTO_TRIAGE"
                                        and r["prediction"] in HIGH_RISK),
        "classes": list(CLASSES),
        "labelled": False,
    }
    if labels_text is None or problems:
        return out
    labels = parse_labels(labels_text)
    missing = [r["image_id"] for r in rows if r["image_id"] not in labels]
    if missing:
        out["problems"] = [f"{len(missing)} submission ids have no label (first: {missing[0]})"]
        out["n_problems"] = 1
        return out
    records = [{"image_id": r["image_id"], "csv_row": r} for r in rows]
    out.update(_report17().build_report(records, labels))
    out["decisions"] = {d: out["decisions"].get(d, 0) for d in DECISIONS}
    out["high_risk_auto_triaged"] = sum(1 for r in rows if r["decision"] == "AUTO_TRIAGE"
                                        and labels[r["image_id"]] in HIGH_RISK)
    out["n_high_risk"] = sum(1 for r in rows if labels[r["image_id"]] in HIGH_RISK)
    out["labelled"] = True
    return out
