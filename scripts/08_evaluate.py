"""Evaluate: CaseRecords -> metrics.json, per_class.csv, figures, Day 1 summary.

Pure measurement (docs/PLAN.md section 9): nothing is fit on val here.
Reports the full val set and the lesion-disjoint subset (val rows whose
lesion_id never appears in train, taken from the split's lesion_in_train
column written by scripts/01), plus metrics stratified by quality status.

Usage:
  python scripts/08_evaluate.py
  python scripts/08_evaluate.py --cases outputs/agent_outputs.jsonl --split data/splits/val.csv
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dermaguard.labels import CLASSES, HIGH_RISK
from dermaguard.metrics import evaluate, quality_stratified


def load_cases(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def probs_of(cases):
    """(rows_with_diagnosis, probs (N,7) in CLASSES order, labels, statuses)."""
    rows, probs, labels, statuses = [], [], [], []
    for i, c in enumerate(cases):
        d = c.get("diagnosis")
        if d is None or c.get("ground_truth") is None:
            continue
        rows.append(i)
        probs.append([d["probabilities"][cls] for cls in CLASSES])
        labels.append(c["ground_truth"])
        statuses.append(c["quality"]["status"])
    return rows, np.array(probs, dtype=float), labels, statuses


def build_summary(m: dict) -> str:
    """Day 1 summary built ONLY from the metrics dict - no hand-typed numbers."""
    full, meta = m["full"], m["meta"]
    lines = [
        "# Agentic DermaGuard - Day 1 summary",
        "",
        "> Research prototype. Not a clinically validated diagnostic device.",
        "",
        f"- Model: {meta.get('model')} (checkpoint sha256: {meta.get('checkpoint_sha256')})",
        f"- Validation cases: {meta['n_cases']} "
        f"({meta['n_with_diagnosis']} with a diagnosis, {meta['n_without_diagnosis']} without)",
        f"- Quality: " + ", ".join(f"{k} {v}" for k, v in sorted(meta["quality_counts"].items())),
        f"- Reliability: " + ", ".join(f"{k} {v}" for k, v in sorted(meta["reliability_counts"].items())),
        "",
        "## Diagnosis metrics (full validation set)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {full['accuracy']:.4f} |",
        f"| Balanced accuracy | {full['balanced_accuracy']:.4f} |",
        f"| Macro F1 | {full['macro_f1']:.4f} |",
        f"| Weighted F1 | {full['weighted_f1']:.4f} |",
        f"| Macro ROC-AUC (one-vs-rest) | {full['roc_auc_macro']:.4f} |" if full["roc_auc_macro"] is not None else "| Macro ROC-AUC | n/a |",
        f"| Melanoma sensitivity | {full['melanoma']['sensitivity']:.4f} |" if full["melanoma"]["sensitivity"] is not None else "| Melanoma sensitivity | n/a |",
        f"| High-risk (mel+bcc+akiec) sensitivity | {full['high_risk']['sensitivity']:.4f} |" if full["high_risk"]["sensitivity"] is not None else "| High-risk sensitivity | n/a |",
        f"| ECE (calibration) | {full['ece']:.4f} |",
        f"| Brier score | {full['brier']:.4f} |",
    ]
    if "bootstrap_95ci" in full:
        b = full["bootstrap_95ci"]
        lines.append(f"| Accuracy 95% CI (lesion-clustered bootstrap) | [{b['accuracy']['ci_low']:.4f}, {b['accuracy']['ci_high']:.4f}] |")
        lines.append(f"| Macro F1 95% CI (lesion-clustered bootstrap) | [{b['macro_f1']['ci_low']:.4f}, {b['macro_f1']['ci_high']:.4f}] |")
    lines += [
        f"| Majority-class baseline ({full['majority_baseline']['class']}) macro F1 | {full['majority_baseline']['macro_f1']:.4f} |",
        "",
        "## Per-class (full validation set)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cls in CLASSES:
        pc = full["per_class"][cls]
        lines.append(f"| {cls} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |")
    if m.get("lesion_disjoint") is not None:
        d = m["lesion_disjoint"]
        lines += [
            "",
            "## Lesion-disjoint subset (lesion_id not in train)",
            "",
            f"n = {d['n']}: accuracy {d['accuracy']:.4f}, balanced accuracy {d['balanced_accuracy']:.4f}, "
            f"macro F1 {d['macro_f1']:.4f}.",
            "",
            "## Headline: full val vs lesion-disjoint",
            "",
            "| Metric | Full val | Lesion-disjoint |",
            "|---|---|---|",
            f"| n | {full['n']} | {d['n']} |",
            f"| Accuracy | {full['accuracy']:.4f} | {d['accuracy']:.4f} |",
            f"| Balanced accuracy | {full['balanced_accuracy']:.4f} | {d['balanced_accuracy']:.4f} |",
            f"| Macro F1 | {full['macro_f1']:.4f} | {d['macro_f1']:.4f} |",
            f"| Melanoma sensitivity | {full['melanoma']['sensitivity']:.4f} | {d['melanoma']['sensitivity']:.4f} |"
            if full["melanoma"]["sensitivity"] is not None and d["melanoma"]["sensitivity"] is not None
            else "| Melanoma sensitivity | n/a | n/a |",
        ]
    cm = full["confusion_matrix"]
    lines += ["", "## Confusion matrix (rows = true, columns = predicted)", "",
              "| true \\ pred | " + " | ".join(CLASSES) + " |",
              "|" + "---|" * (len(CLASSES) + 1)]
    for cls, row in zip(CLASSES, cm):
        lines.append(f"| {cls} | " + " | ".join(str(int(v)) for v in row) + " |")
    q = m.get("quality") or {}
    if q:
        lines += ["", "## Quality agent - flag rates per check", "",
                  "| Check | n | Warn rate | Fail rate | Flagged rate |",
                  "|---|---|---|---|---|"]
        for name, r in sorted((q.get("per_check_flag_rates") or {}).items()):
            lines.append(f"| {name} | {r['n']} | {r['warn_rate']:.3f} | {r['fail_rate']:.3f} | {r['flagged_rate']:.3f} |")
        if q.get("flag_rate_by_class"):
            lines += ["", "Flag rate by true class (status != PASS): " +
                      ", ".join(f"{k} {v:.3f}" for k, v in sorted(q["flag_rate_by_class"].items()) if v is not None)]
    bqs = m.get("by_quality_status") or {}
    if bqs:
        lines += ["", "## Diagnosis accuracy by quality status (agent agreement)", "",
                  "| Quality status | n | Accuracy | Macro F1 | Mean confidence |",
                  "|---|---|---|---|---|"]
        for status in ("PASS", "WARN", "FAIL", "ERROR"):
            s = bqs.get(status)
            if s and s["n"]:
                lines.append(f"| {status} | {s['n']} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} | {s['mean_confidence']:.4f} |")
    t = m.get("triage")
    if t:
        lines += ["", "## Level 2 triage", ""]
        if t.get("n_decided"):
            counts = ", ".join(f"{k} {v}" for k, v in sorted(t["decision_counts"].items()))
            lines += [
                f"- Decisions on val cases: {counts}",
                f"- Referral rate: {t['referral_rate']:.3f}; RE-IMAGE rate: {t['reimage_rate']:.3f}; "
                f"AUTO TRIAGE rate: {t['auto_triage_rate']:.3f}",
                f"- High-risk sensitivity (not auto-triaged): {t['high_risk_sensitivity']:.4f}"
                if t["high_risk_sensitivity"] is not None else "- High-risk sensitivity: n/a",
                f"- AUTO TRIAGE NPV on val: {t['auto_triage_npv']:.4f} (missed high-risk: {t['missed_high_risk']})"
                if t["auto_triage_npv"] is not None else "- AUTO TRIAGE NPV on val: n/a",
            ]
        oof = t.get("oof_from_triage_report")
        if oof:
            lines.append(
                f"- Out-of-fold (scripts/10, lesion-grouped cross-fitting): AUTO TRIAGE NPV "
                f"{oof['auto_triage_npv']:.4f}, high-risk sensitivity {oof['high_risk_sensitivity']:.4f}, "
                f"referral rate {oof['referral_rate']:.3f}, missed high-risk {oof['missed_high_risk']}"
                if oof["auto_triage_npv"] is not None else "- Out-of-fold triage report found, NPV n/a")
    lines += [
        "",
        "## Quality agent",
        "",
        "Quality results are descriptive only (counts and flag rates above, diagnosis "
        "metrics by quality status in metrics.json). No quality-agent accuracy is claimed, "
        "because no quality ground truth exists.",
        "",
        "## Limitations",
        "",
        "- Validation is a development set; the final ranking uses a hidden set with new image ids.",
        "- Splits are lesion-disjoint by design; the lesion-disjoint subset above is the stricter read.",
        "- This is a research prototype, not a clinically validated diagnostic device.",
        "",
    ]
    return "\n".join(lines)


def save_figures(m: dict, fig_dir: Path, probs, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(m["full"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="left")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (counts)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Reliability diagram: mean confidence vs accuracy in 15 equal-width bins.
    y = np.array([CLASSES.index(l) for l in labels])
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.minimum((conf * 15).astype(int), 14)
    xs, ys = [], []
    for b in range(15):
        mask = bins == b
        if mask.any():
            xs.append(float(conf[mask].mean()))
            ys.append(float((pred[mask] == y[mask]).mean()))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.plot(xs, ys, "o-", label="model")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_diagram.png", dpi=150)
    plt.close(fig)

    # One-vs-rest ROC curves.
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, cls in enumerate(CLASSES):
        y_bin = (y == i).astype(int)
        if 0 < y_bin.sum() < len(y):
            fpr, tpr, _ = roc_curve(y_bin, probs[:, i])
            ax.plot(fpr, tpr, label=cls)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curves (one-vs-rest)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_curves.png", dpi=150)
    plt.close(fig)


def by_quality_check(cases, rows, probs, labels) -> dict:
    """Diagnosis accuracy / macro F1 / mean confidence for each quality check's
    flagged (warn/fail) vs unflagged cases (PLAN section 9: metrics stratified
    by each flag, not only by overall status)."""
    from dermaguard.metrics import quality_stratified
    out = {}
    check_names = sorted({name for c in cases for name in (c["quality"].get("checks") or {})})
    for name in check_names:
        keep, groups = [], []
        for k, i in enumerate(rows):
            check = (cases[i]["quality"].get("checks") or {}).get(name) or {}
            flag = check.get("flag")
            if flag in ("warn", "fail"):
                keep.append(k)
                groups.append("flagged")
            elif flag == "ok":
                keep.append(k)
                groups.append("unflagged")
            # absent or unknown flag: the case is unassessed for this check and
            # is excluded from both groups (e.g. ERROR quality reports).
        empty = {"n": 0, "accuracy": None, "macro_f1": None, "mean_confidence": None}
        if keep:
            stats = quality_stratified(groups, [labels[k] for k in keep], probs[keep])
            # A check that flags no image (or every image) has only one group.
            out[name] = {"flagged": stats.get("flagged", dict(empty)),
                         "unflagged": stats.get("unflagged", dict(empty))}
        else:
            out[name] = {"flagged": dict(empty), "unflagged": dict(empty)}
    return out


def triage_summary(cases, triage_report_path=None) -> dict | None:
    """Level 2 triage section (issue #16): decision counts, referral rate,
    high-risk sensitivity and AUTO TRIAGE NPV - measured on these cases when
    they carry decisions (scripts/07 --policy), plus the out-of-fold numbers
    from scripts/10's triage_report.json when that file exists."""
    decided = [c for c in cases if c.get("provisional_decision")]
    # Level 1 alone only ever assigns RE-IMAGE (FAIL/ERROR / missing diagnosis).
    # AUTO TRIAGE / REFER can only come from a fitted policy, so the local
    # Level 2 stats are computed only when at least one such decision exists;
    # otherwise the cases carry no Level 2 result to measure.
    if not any(c["provisional_decision"] in ("AUTO TRIAGE", "REFER") for c in decided):
        decided = []
    report_oof = None
    if triage_report_path and Path(triage_report_path).exists():
        rep = json.loads(Path(triage_report_path).read_text())
        oof = rep.get("oof") or {}
        report_oof = {
            "source": str(triage_report_path),
            "n": oof.get("n"),
            "high_risk_sensitivity": oof.get("high_risk_sensitivity"),
            "referral_rate": oof.get("referral_rate"),
            "auto_triage_npv": oof.get("auto_triage_npv"),
            "missed_high_risk": oof.get("missed_high_risk"),
        }
    if not decided and report_oof is None:
        return None
    out = {"oof_from_triage_report": report_oof}
    if decided:
        counts = dict(Counter(c["provisional_decision"] for c in decided))
        n = len(decided)
        labelled = [c for c in decided if c.get("ground_truth") is not None]
        high = [c for c in labelled if c["ground_truth"] in HIGH_RISK]
        auto = [c for c in labelled if c["provisional_decision"] == "AUTO TRIAGE"]
        out.update({
            "n_decided": n,
            "decision_counts": counts,
            "referral_rate": counts.get("REFER", 0) / n,
            "reimage_rate": counts.get("RE-IMAGE", 0) / n,
            "auto_triage_rate": counts.get("AUTO TRIAGE", 0) / n,
            # A high-risk case counts as caught when it is NOT auto-triaged.
            "high_risk_sensitivity": (
                sum(1 for c in high if c["provisional_decision"] != "AUTO TRIAGE") / len(high)
                if high else None),
            "auto_triage_npv": (
                sum(1 for c in auto if c["ground_truth"] not in HIGH_RISK) / len(auto)
                if auto else None),
            "missed_high_risk": sum(1 for c in auto if c["ground_truth"] in HIGH_RISK),
        })
    return out


def quality_summary(cases) -> dict:
    """Descriptive quality stats (issue #4): status counts, per-check flag
    rates, and flag rate by true class. No quality accuracy is claimed."""
    status_counts = dict(Counter(c["quality"]["status"] for c in cases))
    checks: dict[str, Counter] = {}
    for c in cases:
        for name, check in (c["quality"].get("checks") or {}).items():
            checks.setdefault(name, Counter())[check.get("flag", "ok")] += 1
    per_check = {}
    for name, counts in sorted(checks.items()):
        total = sum(counts.values())
        per_check[name] = {
            "n": total,
            "warn_rate": counts.get("warn", 0) / total if total else None,
            "fail_rate": counts.get("fail", 0) / total if total else None,
            "flagged_rate": (counts.get("warn", 0) + counts.get("fail", 0)) / total if total else None,
        }
    by_class: dict[str, Counter] = {}
    for c in cases:
        label = c.get("ground_truth")
        if label is None:
            continue
        by_class.setdefault(label, Counter())["n"] += 1
        if c["quality"]["status"] != "PASS":
            by_class[label]["flagged"] += 1
    flag_by_class = {label: (cnt["flagged"] / cnt["n"] if cnt["n"] else None)
                     for label, cnt in sorted(by_class.items())}
    return {"status_counts": status_counts, "per_check_flag_rates": per_check,
            "flag_rate_by_class": flag_by_class}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(ROOT / "outputs/agent_outputs.jsonl"))
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs/metrics"))
    ap.add_argument("--fig-dir", default=str(ROOT / "outputs/figures"))
    ap.add_argument("--summary", default=str(ROOT / "reports/day1_summary.md"))
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples (0 = skip)")
    ap.add_argument("--probs", default=None,
                    help="val_probs.csv from scripts/05; when given, the TTA stream is "
                         "evaluated side-by-side with the stream stored in the cases")
    ap.add_argument("--triage-report", default=str(ROOT / "outputs/triage/triage_report.json"),
                    help="scripts/10 output; its out-of-fold AUTO TRIAGE NPV joins the triage section")
    args = ap.parse_args()

    cases = load_cases(args.cases)
    split = pd.read_csv(args.split).set_index("image_id")
    rows, probs, labels, statuses = probs_of(cases)
    if not rows:
        raise SystemExit("no cases with both a diagnosis and a ground truth - nothing to evaluate")

    # Lesion groups + disjoint mask, aligned to the evaluated rows.
    groups, disjoint = [], []
    for i in rows:
        image_id = cases[i]["image_id"]
        srow = split.loc[image_id] if image_id in split.index else {}
        lesion = srow.get("lesion_id") if hasattr(srow, "get") else None
        groups.append(str(lesion) if lesion is not None and not pd.isna(lesion) else image_id)
        in_train = srow.get("lesion_in_train") if hasattr(srow, "get") else None
        disjoint.append(bool(in_train) is False if in_train is not None and not pd.isna(in_train) else None)

    n_boot = args.bootstrap if args.bootstrap > 0 else None
    full = evaluate(labels, probs, groups=groups, n_resamples=n_boot or 1000) if n_boot else evaluate(labels, probs)

    # Sanity asserts (issue #4): confusion-matrix total and per-class support
    # must match the split for the evaluated rows.
    assert int(np.array(full["confusion_matrix"]).sum()) == len(labels)
    split_counts = Counter(split.loc[[cases[i]["image_id"] for i in rows], "label"]) if rows else Counter()
    for cls in CLASSES:
        assert full["per_class"][cls]["support"] == split_counts.get(cls, 0), cls

    # Trivial all-nv baseline (the majority class in HAM10000).
    nv_probs = np.zeros_like(probs)
    nv_probs[:, CLASSES.index("nv")] = 1.0
    from dermaguard.metrics import classification_metrics
    baseline_all_nv = classification_metrics(
        np.array([CLASSES.index(l) for l in labels]), nv_probs)
    baseline_all_nv["class"] = "nv"

    any_tta = any(c.get("diagnosis", {}).get("tta") for c in cases if c.get("diagnosis"))
    tta_metrics = full if any_tta else None
    if args.probs:
        # Side-by-side TTA comparison (PLAN section 9): evaluate the tta_p_*
        # stream from the predictions CSV for exactly the evaluated rows.
        from dermaguard.agents.diagnosis import results_from_probs_csv
        tta_by_id = results_from_probs_csv(args.probs, tta=True)
        keep, tta_probs = [], []
        for k, i in enumerate(rows):
            res = tta_by_id.get(cases[i]["image_id"])
            if res is not None:
                keep.append(k)
                tta_probs.append([res.probabilities[cls] for cls in CLASSES])
        if keep:
            tta_labels = [labels[k] for k in keep]
            tta_groups = [groups[k] for k in keep]
            tta_metrics = (evaluate(tta_labels, np.array(tta_probs, dtype=float),
                                    groups=tta_groups, n_resamples=n_boot or 1000)
                           if n_boot else evaluate(tta_labels, np.array(tta_probs, dtype=float)))
    metrics = {
        "meta": {
            "n_cases": len(cases),
            "n_with_diagnosis": len(rows),
            "n_without_diagnosis": len(cases) - len(rows),
            "model": next((c["diagnosis"]["model"] for c in cases if c.get("diagnosis")), None),
            "checkpoint_sha256": next((c["diagnosis"]["checkpoint_sha256"] for c in cases if c.get("diagnosis")), None),
            "quality_counts": dict(Counter(c["quality"]["status"] for c in cases)),
            "reliability_counts": dict(Counter(c["reliability"] for c in cases)),
        },
        "full": full,
        "lesion_disjoint": None,
        "tta": tta_metrics,
        "baseline_all_nv": baseline_all_nv,
        "quality": quality_summary(cases),
        "by_quality_status": quality_stratified(statuses, labels, probs),
        "by_quality_check": by_quality_check(cases, rows, probs, labels),
        "triage": triage_summary(cases, args.triage_report),
    }
    d_idx = [k for k, d in enumerate(disjoint) if d]
    if d_idx:
        sub_labels = [labels[k] for k in d_idx]
        sub_groups = [groups[k] for k in d_idx]
        metrics["lesion_disjoint"] = (evaluate(sub_labels, probs[d_idx], groups=sub_groups,
                                               n_resamples=n_boot or 1000) if n_boot
                                      else evaluate(sub_labels, probs[d_idx]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(metrics["full"]["per_class"]).T.rename_axis("class").to_csv(out / "per_class.csv")
    pd.DataFrame(metrics["by_quality_status"]).T.rename_axis("quality_status").to_csv(out / "quality_stratified.csv")
    save_figures(metrics, Path(args.fig_dir), probs, labels)
    if not args.no_summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(build_summary(metrics), encoding="utf-8")
        print(f"wrote {summary_path}")

    f = metrics["full"]
    print(f"wrote {out / 'metrics.json'}, {out / 'per_class.csv'}, figures in {args.fig_dir}")
    print(f"n={f['n']} accuracy={f['accuracy']:.4f} balanced={f['balanced_accuracy']:.4f} "
          f"macro_f1={f['macro_f1']:.4f} (majority baseline macro_f1={f['majority_baseline']['macro_f1']:.4f})")
    print(f"confusion matrix total={int(np.array(f['confusion_matrix']).sum())} (must equal n)")


if __name__ == "__main__":
    main()
