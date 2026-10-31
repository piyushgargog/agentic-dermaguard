"""Evidence pack for the organizers (issue #105).

The Level 2 brief says: "Keep per-image evidence and agent outputs;
organisers may ask to verify that all six agents operate." If they ask, the
answer has to be something a judge can read in minutes - not a 2 MB JSONL
file. This script turns one hidden run's outputs into plain markdown:

  <out-dir>/evidence/index.md            run summary (hashes from the
                                         manifest, decision counts, A5
                                         trigger counts, A3/A4 coverage,
                                         one row per image)
  <out-dir>/evidence/cases/<image_id>.md per-image A1-A6 evidence in a fixed
                                         section order, the submitted CSV row
                                         and the audit entry hash + prev

Inputs (all written by scripts/12_run_hidden.py --system into one out-dir):
case_records.jsonl, the submission CSV (health_submission.csv, or
submission.csv as 12_run_hidden.py names it), audit_chain.jsonl and
manifest.json.

The pack is only written when a self-check passes; it fails loudly
(exit 1, no pack) if any image lacks an A1-A6 block, if a record's CSV row
differs from the submitted CSV, or if the records and the audit chain
disagree (dermaguard/audit.py::verify). The script is read-only with respect
to the run: it never modifies the run's files, it only adds evidence/.

Usage:
  python scripts/21_evidence_pack.py --run-dir outputs/hidden
  python scripts/21_evidence_pack.py --run-dir outputs/hidden --out docs/evidence
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.audit import load as load_audit_chain
from dermaguard.audit import verify as verify_audit_chain

RECORDS_NAME = "case_records.jsonl"
AUDIT_NAME = "audit_chain.jsonl"
MANIFEST_NAME = "manifest.json"
SUBMISSION_NAMES = ("health_submission.csv", "submission.csv")
AGENT_KEYS = ("A1_quality", "A2_diagnosis", "A3_lesion", "A4_context",
              "A5_safety", "A6_final")


class EvidencePackError(Exception):
    """The self-check failed; str(error) lists every problem found."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_submission(run_dir: Path, explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise EvidencePackError(f"submission CSV not found: {p}")
        return p
    for name in SUBMISSION_NAMES:
        p = run_dir / name
        if p.exists():
            return p
    raise EvidencePackError(
        f"no submission CSV in {run_dir} (looked for "
        + ", ".join(SUBMISSION_NAMES) + "; pass --submission)")


def load_run(run_dir: Path, submission: str | None = None) -> dict:
    """Read the four run outputs. Records are sorted by image_id: that is the
    order 12_run_hidden.py ran them in, hence the audit chain's order."""
    run_dir = Path(run_dir)
    for name in (RECORDS_NAME, AUDIT_NAME, MANIFEST_NAME):
        if not (run_dir / name).exists():
            raise EvidencePackError(f"missing run file: {run_dir / name}")
    records = _read_jsonl(run_dir / RECORDS_NAME)
    records.sort(key=lambda r: r.get("image_id") or "")
    submission_path = find_submission(run_dir, submission)
    with open(submission_path, newline="", encoding="utf-8-sig") as f:
        rows = {}
        for row in csv.DictReader(f):
            # The organizers' header names the label column predicted_label;
            # older runs called it prediction. Normalize the key, keep the
            # values exactly as submitted.
            rows[row["image_id"]] = {
                "image_id": row["image_id"],
                "prediction": row.get("predicted_label", row.get("prediction")),
                "decision": row.get("decision"),
            }
    manifest = json.loads((run_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    return {"run_dir": run_dir, "records": records, "csv_rows": rows,
            "submission_path": submission_path,
            "audit_entries": load_audit_chain(run_dir / AUDIT_NAME),
            "manifest": manifest}


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------

def _norm_decision(value) -> str:
    """One comparable form for every spelling of a decision: the record's
    'AUTO TRIAGE', its csv_row's 'AUTO_TRIAGE' and a hyphenated CSV's
    'AUTO-TRIAGE' all normalize to 'AUTO-TRIAGE'."""
    return str(value or "").strip().upper().replace("_", "-").replace(" ", "-")


def self_check(run: dict) -> list[str]:
    problems: list[str] = []
    records, csv_rows = run["records"], run["csv_rows"]
    available = None
    for r in records:
        image_id = r.get("image_id") or "<no image_id>"
        if available is None and isinstance(r.get("agents_available"), dict):
            available = r["agents_available"]
        for key in AGENT_KEYS:
            if key not in r:
                problems.append(f"{image_id}: record has no {key} block")
        # A null block is only legitimate when the pipeline itself says so:
        # A2 null means the diagnosis failed (A6 then re-images), A3/A4 null
        # means the agent was not part of this system.
        if r.get("A1_quality") is None and "A1_quality" in r:
            problems.append(f"{image_id}: A1_quality block is empty")
        if r.get("A5_safety") is None and "A5_safety" in r:
            problems.append(f"{image_id}: A5_safety block is empty")
        if r.get("A6_final") is None and "A6_final" in r:
            problems.append(f"{image_id}: A6_final block is empty")
        if available:
            if available.get("A3_lesion") and r.get("A3_lesion") is None:
                problems.append(f"{image_id}: A3_lesion is empty although the "
                                "system reports the A3 agent as available")
            if available.get("A4_context") and r.get("A4_context") is None:
                problems.append(f"{image_id}: A4_context is empty although the "
                                "system reports the A4 agent as available")
        # The record's CSV row must be the row that was actually submitted.
        row = csv_rows.get(r.get("image_id"))
        if row is None:
            problems.append(f"{image_id}: no row in the submitted CSV")
            continue
        csv_row = r.get("csv_row") or {}
        if str(csv_row.get("prediction") or "") != str(row.get("prediction") or ""):
            problems.append(
                f"{image_id}: record prediction {csv_row.get('prediction')!r} "
                f"!= submitted CSV prediction {row.get('prediction')!r}")
        final = r.get("A6_final") or {}
        for label, value in (("csv_row", csv_row.get("decision")),
                             ("A6_final", final.get("decision"))):
            if value is not None and _norm_decision(value) != _norm_decision(row.get("decision")):
                problems.append(
                    f"{image_id}: {label} decision {value!r} != submitted CSV "
                    f"decision {row.get('decision')!r}")
    record_ids = {r.get("image_id") for r in records}
    for image_id in sorted(set(csv_rows) - record_ids):
        problems.append(f"{image_id}: row in the submitted CSV but no case record")
    # The audit chain must agree with the records, hash for hash.
    result = verify_audit_chain(run["audit_entries"], records)
    if not result["ok"]:
        problems.extend(f"audit chain: {p}" for p in result["problems"])
    return problems


# ---------------------------------------------------------------------------
# Rendering (plain markdown, no HTML, no images)
# ---------------------------------------------------------------------------

def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "not available"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _bullets(lines: list[str]) -> list[str]:
    return [f"- {line}" for line in lines] or ["- none"]


def render_case(record: dict, csv_row: dict, audit_entry: dict | None) -> str:
    image_id = record.get("image_id")
    out = [f"# Case {image_id}", ""]

    q = record.get("A1_quality") or {}
    out += ["## A1 Image Quality", f"- Status: {q.get('status', 'not available')}"]
    if q.get("quality_score") is not None:
        out.append(f"- Quality score: {_fmt(q['quality_score'])}")
    checks = q.get("checks") or {}
    failed = [c for c in checks.values() if c.get("flag") == "fail"]
    warned = [c for c in checks.values() if c.get("flag") == "warn"]
    if failed:
        out.append("- Failed checks:")
        for c in failed:
            out.append(f"  - {c.get('name')}: value {_fmt(c.get('value'))} "
                       f"(fail at {_fmt(c.get('fail'))})")
    else:
        out.append("- Failed checks: none")
    if warned:
        out.append("- Checks at warning level:")
        for c in warned:
            out.append(f"  - {c.get('name')}: value {_fmt(c.get('value'))} "
                       f"(warn at {_fmt(c.get('warn'))})")
    if q.get("reasons"):
        out.append("- Reasons:")
        out += [f"  - {r}" for r in q["reasons"]]
    out.append("")

    out.append("## A2 Diagnosis")
    d = record.get("A2_diagnosis")
    if d is None:
        out += ["- Diagnosis: not available (the diagnosis step failed for "
                "this image; A6 requests a new image)", ""]
    else:
        out.append(f"- Predicted class: {d.get('predicted_class')}")
        out.append(f"- Confidence: {_fmt(d.get('confidence'))}")
        probs = d.get("probabilities") or {}
        top3 = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        if top3:
            out.append("- Top 3 classes:")
            for rank, (cls, p) in enumerate(top3, 1):
                out.append(f"  {rank}. {cls} - {_fmt(p)}")
        conf = record.get("A2_conformal")
        if conf:
            members = ", ".join(conf.get("set") or [])
            pct = round(100 * conf["coverage_target"]) if conf.get("coverage_target") is not None else "?"
            out.append(f"- Conformal set ({pct}% coverage target): {{{members}}}")
            out.append(f"- Conformal set contains a high-risk class: "
                       f"{'yes' if conf.get('contains_high_risk') else 'no'}")
        else:
            out.append("- Conformal set: not available")
        unc = record.get("A2_uncertainty")
        if unc:
            out.append(f"- Uncertainty split (nats): total {_fmt(unc.get('total'))}, "
                       f"aleatoric {_fmt(unc.get('aleatoric'))}, "
                       f"epistemic {_fmt(unc.get('epistemic'))} "
                       f"({unc.get('n_models')} models)")
        else:
            out.append("- Uncertainty split: not available")
        stab = record.get("A2_stability")
        if stab:
            state = "stable" if stab.get("stable") else "unstable"
            out.append(f"- Stability: {state} (flip rate {_fmt(stab.get('flip_rate'))}; "
                       f"reference class {stab.get('reference_class')})")
            if stab.get("switched_under"):
                out.append(f"  - Prediction switched under: {', '.join(stab['switched_under'])}")
        else:
            out.append("- Stability: not available")
        out.append("")

    out.append("## A3 Lesion Analysis")
    les = record.get("A3_lesion")
    if les is None:
        out += ["- Lesion analysis: not available (A3 was not part of this run)", ""]
    else:
        out.append(f"- Suspicion level: {les.get('suspicion_level')}")
        out.append(f"- Suspicion score: {_fmt(les.get('suspicion_score'))}")
        flags = les.get("reliability_flags") or []
        out.append(f"- Reliability flags: {', '.join(flags) if flags else 'none'}")
        features = les.get("features") or {}
        if features:
            out.append("- Features:")
            for name in sorted(features):
                out.append(f"  - {name}: {_fmt(features[name])}")
        if les.get("reasons"):
            out.append("- Reasons:")
            out += [f"  - {r}" for r in les["reasons"]]
        out.append("")

    out.append("## A4 Context")
    ctx = record.get("A4_context")
    if ctx is None:
        out += ["- Context: not available (A4 was not part of this run)", ""]
    else:
        out.append(f"- Age: {_fmt(ctx.get('age'))}")
        out.append(f"- Sex: {_fmt(ctx.get('sex'))}")
        out.append(f"- Site: {_fmt(ctx.get('localization'))}")
        out.append(f"- Risk indicator: {ctx.get('risk_indicator')}")
        out.append(f"- Risk score: {_fmt(ctx.get('risk_score'))}")
        missing = ctx.get("missing_fields") or []
        out.append(f"- Missing fields: {', '.join(missing) if missing else 'none'}")
        if ctx.get("evidence"):
            out.append("- Evidence:")
            out += [f"  - {e}" for e in ctx["evidence"]]
        out.append("")

    s = record.get("A5_safety") or {}
    out += ["## A5 Safety", f"- Level: {s.get('level', 'not available')}"]
    if s.get("veto") is not None:
        out.append(f"- Veto: {'yes' if s['veto'] else 'no'}")
    triggers = s.get("triggers") or []
    out.append(f"- Triggers: {', '.join(triggers) if triggers else 'none'}")
    if s.get("justification"):
        out.append("- Justification:")
        out += [f"  - {j}" for j in s["justification"]]
    out.append("")

    fin = record.get("A6_final") or {}
    trace = fin.get("trace") or {}
    out += ["## A6 Coordinator Decision",
            f"- Decision: {fin.get('decision', 'not available')}",
            f"- Rule: {trace.get('rule', 'not available')}",
            f"- Prediction: {fin.get('prediction', 'not available')}"]
    if trace.get("p_high_risk") is not None:
        out.append(f"- P(high-risk): {_fmt(trace['p_high_risk'])} "
                   f"(referral threshold {_fmt(trace.get('threshold'))})")
    if fin.get("rationale"):
        out.append("- Rationale:")
        out += [f"  - {r}" for r in fin["rationale"]]
    rejected = trace.get("rejected") or {}
    if rejected:
        out.append("- Rejected alternatives:")
        for decision in sorted(rejected):
            out.append(f"  - {decision}: {rejected[decision]}")
    out.append("")

    out += ["## Submitted CSV row",
            f"`{csv_row.get('image_id')},{csv_row.get('prediction') or ''},"
            f"{csv_row.get('decision')}`", ""]

    out.append("## Audit entry")
    if audit_entry is None:
        out.append("- Not found in the audit chain")
    else:
        out.append(f"- Seq: {audit_entry.get('seq')}")
        out.append(f"- Hash: {audit_entry.get('hash')}")
        out.append(f"- Prev: {audit_entry.get('prev')}")
    out.append("")
    return "\n".join(out)


def render_index(run: dict) -> str:
    records, manifest = run["records"], run["manifest"]
    audit = manifest.get("audit") or {}
    out = ["# Evidence pack - hidden run", ""]
    out.append(f"- Run mode: {manifest.get('mode', 'not recorded')}")
    out.append(f"- Created (UTC): {manifest.get('created_utc', 'not recorded')}")
    commit = manifest.get("commit") or manifest.get("git_commit")
    out.append(f"- Commit: {commit if commit else 'not recorded in the manifest'}")
    out.append(f"- Images: {manifest.get('n_images', len(records))}")
    out.append("")
    out.append("## Checkpoints and configs (from the manifest)")
    for r in manifest.get("runs") or []:
        out.append(f"- Checkpoint {r.get('run_dir')}: {r.get('checkpoint_sha256')}")
    configs = manifest.get("configs") or {}
    for name in sorted(configs):
        out.append(f"- Config {name}: {configs[name]}")
    out.append(f"- Submission file: {run['submission_path'].name}")
    out.append(f"- Submission sha256: {manifest.get('submission_sha256')}")
    out.append(f"- Audit entries: {audit.get('n', len(run['audit_entries']))}")
    out.append(f"- Audit head: {audit.get('head')}")
    out.append(f"- Merkle root: {audit.get('merkle_root')}")
    out.append(f"- System sha256: {audit.get('system_sha256')}")
    out.append("")

    decisions = Counter((r.get("csv_row") or {}).get("decision") for r in records)
    out.append("## Decisions")
    for decision in sorted(decisions, key=str):
        out.append(f"- {decision}: {decisions[decision]}")
    out.append("")

    triggers = Counter()
    for r in records:
        triggers.update((r.get("A5_safety") or {}).get("triggers") or [])
    out.append("## A5 triggers (cases per trigger)")
    if triggers:
        for name in sorted(triggers):
            out.append(f"- {name}: {triggers[name]}")
    else:
        out.append("- none fired")
    out.append("")

    scored = sum(1 for r in records
                 if (r.get("A3_lesion") or {}).get("suspicion_score") is not None)
    unreliable = len(records) - scored
    out.append("## A3 and A4 coverage")
    out.append(f"- A3 lesion scored: {scored} of {len(records)}")
    out.append(f"- A3 unreliable / not scored: {unreliable}")
    for field in ("age", "sex", "localization"):
        have = sum(1 for r in records
                   if (r.get("A4_context") or {}).get(field) not in (None, "", "unknown"))
        label = "site" if field == "localization" else field
        out.append(f"- A4 {label} present: {have} of {len(records)}")
    out.append("")

    out.append("## Cases")
    out.append("| Image | Prediction | Decision | A1 | A5 | Case file |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for r in records:
        image_id = r.get("image_id")
        csv_row = r.get("csv_row") or {}
        out.append(f"| {image_id} | {csv_row.get('prediction') or ''} | "
                   f"{csv_row.get('decision') or ''} | "
                   f"{(r.get('A1_quality') or {}).get('status', '')} | "
                   f"{(r.get('A5_safety') or {}).get('level', '')} | "
                   f"[case](cases/{image_id}.md) |")
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def generate(run_dir, out_dir=None, submission=None) -> dict:
    """Self-check the run, then write evidence/index.md + evidence/cases/.
    Raises EvidencePackError (nothing written) when the check fails."""
    run = load_run(Path(run_dir), submission)
    problems = self_check(run)
    if problems:
        raise EvidencePackError(
            "evidence pack self-check failed:\n" + "\n".join(f"  - {p}" for p in problems))
    evidence_dir = Path(out_dir) if out_dir else run["run_dir"] / "evidence"
    cases_dir = evidence_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    by_id = {e.get("image_id"): e for e in run["audit_entries"]}
    for record in run["records"]:
        image_id = record["image_id"]
        text = render_case(record, run["csv_rows"][image_id], by_id.get(image_id))
        (cases_dir / f"{image_id}.md").write_text(text, encoding="utf-8")
    (evidence_dir / "index.md").write_text(render_index(run), encoding="utf-8")
    return {"evidence_dir": evidence_dir, "n_cases": len(run["records"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="the run's out-dir written by 12_run_hidden.py --system")
    ap.add_argument("--out", default=None,
                    help="evidence output dir (default: <run-dir>/evidence)")
    ap.add_argument("--submission", default=None,
                    help="submission CSV path (default: health_submission.csv or "
                         "submission.csv inside --run-dir)")
    args = ap.parse_args()
    try:
        result = generate(args.run_dir, args.out, args.submission)
    except EvidencePackError as e:
        print(str(e))
        raise SystemExit(1)
    print(f"evidence pack written: {result['evidence_dir']} "
          f"({result['n_cases']} cases, self-check PASS)")


if __name__ == "__main__":
    main()
