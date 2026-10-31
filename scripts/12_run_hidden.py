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

Level 2 event-day mode (issue #60; see docs/HIDDEN_RUNBOOK.md):
  python scripts/12_run_hidden.py --images data/hidden --metadata <metadata.csv> \
      --system --run runs/effb0_s42 runs/convnext_t_s42 runs/effb3_s42 \
      --expected-count 200
  -> outputs/hidden/health_submission.csv (image_id,predicted_label,decision),
     outputs/hidden/case_records.jsonl (full SixAgentSystem records),
     outputs/hidden/manifest.json (decision log); the submission is
     validated in-process and the command exits non-zero if it is invalid.
  python scripts/12_run_hidden.py --images data/hidden \
      --validate outputs/hidden/health_submission.csv --expected-count 200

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
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.audit import DECISION_CONFIGS, AuditChain, sha256_file, system_fingerprint
from dermaguard.data import index_images, normalize_image_id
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


# The organizers' upload format (c-thon.vercel.app/health/L2, "Rules the validator enforces"):
# file health_submission.csv, header image_id,predicted_label,decision, decision spelled
# AUTO-TRIAGE / RE-IMAGE / REFER. Internally the coordinator's csv_row keeps AUTO_TRIAGE /
# RE_IMAGE; only the submission file is written in the official spelling.
SUBMISSION_NAME = "health_submission.csv"
OFFICIAL_DECISION = {"AUTO_TRIAGE": "AUTO-TRIAGE", "REFER": "REFER", "RE_IMAGE": "RE-IMAGE"}
CSV_DECISIONS = tuple(OFFICIAL_DECISION.values())
SUBMISSION_HEADER = ["image_id", "predicted_label", "decision"]


# --- Metadata schema tolerance (issue #82) --------------------------------
# A4's ContextAgent reads exactly `age`, `sex`, `localization`. If the
# organizers' CSV names them differently or codes sex as M/F, every case
# would silently become context-UNKNOWN. load_metadata therefore normalizes
# column names (case-insensitive, trimmed, alias map) and values BEFORE the
# id verification, and prints a mapping/coverage report so a bad schema is
# loud, never silent. Ids themselves are stem-normalized before the
# verification (issue #98, dermaguard.data.normalize_image_id).
COLUMN_ALIASES = {
    "age": "age", "age_approx": "age", "patient_age": "age",
    "sex": "sex", "gender": "sex",
    "localization": "localization", "site": "localization",
    "location": "localization", "anatom_site_general": "localization",
    "anatom_site": "localization", "body_site": "localization",
}
SEX_VALUES = {"m": "male", "male": "male", "f": "female", "female": "female"}
# ISIC anatom_site_general names -> HAM names, ONLY where unambiguous
# (issue #82). Anything else stays unmatched after lower-casing and
# '_'->' ', and the context prior falls back by age band.
SITE_VALUE_MAP = {"posterior torso": "back", "anterior torso": "trunk"}


def _norm_sex(value) -> str:
    return SEX_VALUES.get(str(value or "").strip().lower(), "unknown")


def _norm_site(value) -> str:
    site = str(value or "").strip().lower().replace("_", " ")
    return SITE_VALUE_MAP.get(site, site)


def load_metadata(path, image_index: dict) -> dict:
    """Load the organizers' metadata CSV and verify its ids against the
    image files BOTH ways (issue #60, step 1). Returns {image_id: row dict}
    (row without the id column). A mismatch is a hard error: running with a
    partial or shifted id set would silently corrupt the submission.

    Column names and the sex/localization values are normalized first
    (issue #82, see COLUMN_ALIASES) and a mapping + coverage report is
    printed; a field with zero coverage prints a WARNING but does not
    abort — the run continues with that context field missing."""
    with open(path, newline="", encoding="utf-8-sig") as f:  # -sig: an Excel-saved CSV starts with a BOM
        reader = csv.DictReader(f)
        raw_fields = reader.fieldnames or []
        rows = list(reader)
    col_map, unmapped = {}, []
    for raw in raw_fields:
        key = str(raw or "").strip().lower()
        if key == "image_id":
            col_map[raw] = "image_id"
        elif key in COLUMN_ALIASES:
            col_map[raw] = COLUMN_ALIASES[key]
        else:
            unmapped.append(raw)
    if not rows or "image_id" not in col_map.values():
        raise SystemExit(f"metadata CSV {path} must have an image_id column")
    norm_rows = []
    for r in rows:
        nr = {}
        for k, v in r.items():  # two columns for one field (sex + gender): keep the first non-empty
            if k in col_map and not str(nr.get(col_map[k]) or "").strip():
                nr[col_map[k]] = v
        if "sex" in nr:
            nr["sex"] = _norm_sex(nr["sex"])
        if "localization" in nr:
            nr["localization"] = _norm_site(nr["localization"])
        norm_rows.append(nr)
    rows = norm_rows
    # Ids are normalized to file stems BEFORE the duplicate check and the
    # both-ways verification (issue #98): a pack whose metadata says
    # "ISIC_001.jpg" (or "images/ISIC_001.JPG") means the file ISIC_001.jpg,
    # and two rows that normalize to the same id are duplicates.
    n_normalized = 0
    for r in rows:
        normalized = normalize_image_id(r["image_id"])
        if normalized != str(r["image_id"]).strip():
            n_normalized += 1
        r["image_id"] = normalized
    print(f"metadata ids normalized: {n_normalized} of {len(rows)}")
    meta_ids = [r["image_id"] for r in rows]
    if len(meta_ids) != len(set(meta_ids)):
        raise SystemExit(f"metadata CSV {path} contains duplicate image_id values")
    file_ids, meta_set = set(image_index), set(meta_ids)
    if file_ids != meta_set:
        only_files = sorted(file_ids - meta_set)[:5]
        only_meta = sorted(meta_set - file_ids)[:5]
        raise SystemExit(
            f"metadata ids do not match image files: {len(file_ids)} files vs "
            f"{len(meta_set)} metadata rows; only in files: {only_files}; "
            f"only in metadata: {only_meta}")
    # Mapping + coverage report (issue #82): present = usable after
    # normalization (sex recognized, site non-empty/non-unknown, age numeric).
    def _present(field, row):
        v = row.get(field)
        if field == "age":
            try:
                float(v)
                return True
            except (TypeError, ValueError):
                return False
        return bool(v) and str(v).strip().lower() != "unknown"

    n = len(rows)
    coverage = {fld: sum(1 for r in rows if _present(fld, r))
                for fld in ("age", "sex", "localization")}
    mapped_desc = ", ".join(f"{raw}->{canon}" for raw, canon in col_map.items()
                            if canon != "image_id")
    print(f"metadata columns: {mapped_desc or '(none)'}; "
          f"unmapped: {unmapped}; coverage age {coverage['age']}/{n}, "
          f"sex {coverage['sex']}/{n}, site {coverage['localization']}/{n}")
    for fld, cnt in coverage.items():
        if cnt == 0:
            print(f"WARNING: metadata coverage for {fld} is 0/{n}: A4 context "
                  f"will be UNKNOWN for this field on every case (check the "
                  f"CSV schema; see COLUMN_ALIASES in 12_run_hidden.py)")
    return {r["image_id"]: {k: v for k, v in r.items() if k != "image_id"} for r in rows}


def run_hidden_system(image_index: dict, system, metadata_by_id: dict | None = None) -> list[dict]:
    """Level 2 mode: drive dermaguard.pipeline.SixAgentSystem per image.
    The system is injected so this is testable without checkpoints; main()
    passes the real SixAgentSystem. Every image yields one record."""
    records = []
    for image_id in sorted(image_index):
        meta = (metadata_by_id or {}).get(image_id)
        records.append(system.analyze(image_id, image_index[image_id], metadata=meta))
    return records


def write_submission(records: list[dict], out_dir: Path) -> dict:
    """Level 2 outputs: full case records + the organizers' health_submission.csv
    (header exactly image_id,prediction,decision, from each record's
    csv_row produced by the coordinator)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "case_records.jsonl"
    with open(records_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    submission_path = out_dir / SUBMISSION_NAME
    with open(submission_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SUBMISSION_HEADER)
        for r in records:
            row = r["csv_row"]
            w.writerow([row["image_id"], row["prediction"] or "", OFFICIAL_DECISION[row["decision"]]])
    return {"records": records_path, "submission": submission_path}


def write_audit(records: list[dict], image_index: dict, metadata_by_id: dict | None,
                run_dirs: list, out_dir: Path) -> dict:
    """Hash-chained audit trail of the run (dermaguard/audit.py): one entry per case binding the
    image bytes, metadata, full agent record, decision and the exact system. Returns its summary
    (head hash + Merkle root) for the manifest."""
    path = out_dir / "audit_chain.jsonl"
    path.unlink(missing_ok=True)  # a fresh chain per run
    chain = AuditChain(path, system_fingerprint([_sha256(Path(d) / "model.pt") for d in run_dirs]))
    for r in records:
        chain.append(r, sha256_file(image_index[r["image_id"]]), (metadata_by_id or {}).get(r["image_id"]))
    return {"path": str(path), **chain.summary()}


def validate_submission(submission_path, expected_ids: set | None = None,
                        expected_count: int | None = None) -> list[str]:
    """Issue #60 step 3 checks. Returns a list of problems (empty = valid):
    exact header, row count, unique ids, id set equals the image files,
    prediction in the 7 class codes, decision in the CSV decision set."""
    problems = []
    with open(submission_path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != SUBMISSION_HEADER:
        problems.append(f"header must be exactly {','.join(SUBMISSION_HEADER)}, "
                        f"got {rows[0] if rows else 'EMPTY FILE'}")
        return problems
    data = rows[1:]
    if expected_count is not None and len(data) != expected_count:
        problems.append(f"expected {expected_count} rows, found {len(data)}")
    ids = [r[0] for r in data if r]
    if len(ids) != len(set(ids)):
        problems.append("duplicate image_id values in submission")
    if expected_ids is not None and set(ids) != set(expected_ids):
        problems.append(f"id set differs from image files "
                        f"({len(set(ids))} submission vs {len(set(expected_ids))} files)")
    for r in data:
        if len(r) != 3:
            problems.append(f"row {r} does not have exactly 3 fields")
            continue
        if r[1] not in CLASSES:
            problems.append(f"{r[0]}: predicted_label {r[1]!r} is not one of the 7 class codes")
        if r[2] not in CSV_DECISIONS:
            problems.append(f"{r[0]}: decision {r[2]!r} not in {CSV_DECISIONS}")
    return problems


def _sha256(path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def build_manifest(mode: str, run_dirs: list, image_count: int, elapsed_s: float,
                   submission_path, validation_problems: list,
                   config_dir) -> dict:
    """Decision log (issue #60, step 6): exactly which models and configs
    produced the submission, with hashes, so the run is auditable."""
    runs = []
    for d in run_dirs:
        ckpt = Path(d) / "model.pt"
        runs.append({"run_dir": str(d), "checkpoint_sha256": _sha256(ckpt)})
    cfg = Path(config_dir)
    return {
        "kind": "hidden_submission_manifest",
        "mode": mode,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_images": image_count,
        "elapsed_s": round(elapsed_s, 2),
        "runs": runs,
        "configs": {name: _sha256(cfg / name) for name in DECISION_CONFIGS},
        "submission_csv": str(submission_path),
        "submission_sha256": _sha256(submission_path),
        "validation_problems": validation_problems,
        "rule": "no supervised retraining on hidden images; predictions are never used as labels",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="directory of hidden-set images (any layout)")
    ap.add_argument("--metadata", default=None,
                    help="organizers' metadata CSV; its image_id set must match the image files exactly")
    ap.add_argument("--system", action="store_true",
                    help="Level 2 mode: run dermaguard.pipeline.SixAgentSystem and write "
                         "health_submission.csv (image_id,predicted_label,decision) + full case records")
    ap.add_argument("--validate", default=None, metavar="CSV",
                    help="validate an existing health_submission.csv against the checks and exit")
    ap.add_argument("--expected-count", type=int, default=None,
                    help="expected row count for validation (200 on event day)")
    ap.add_argument("--run", nargs="+", default=[],
                    help="one or more model run dirs containing model.pt; several "
                         "dirs are ensembled by equal-weight probability averaging "
                         "(required unless --validate is used)")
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

    if args.validate:
        problems = validate_submission(args.validate, expected_ids=set(image_index),
                                       expected_count=args.expected_count)
        if problems:
            print("SUBMISSION INVALID:")
            for p in problems[:20]:
                print(f"  - {p}")
            raise SystemExit(1)
        print(f"submission valid: {args.validate}")
        return

    if not args.run:
        raise SystemExit("--run is required (one or more model run dirs)")

    metadata_by_id = None
    if args.metadata:
        if not Path(args.metadata).exists():
            raise SystemExit(f"metadata CSV not found: {args.metadata}")
        metadata_by_id = load_metadata(args.metadata, image_index)
        print(f"metadata verified: {len(metadata_by_id)} ids match the image files exactly")

    if args.system:
        for run_dir in args.run:
            if not (Path(run_dir) / "model.pt").exists():
                raise SystemExit(f"checkpoint not found: {Path(run_dir) / 'model.pt'} "
                                 "(pass --run with the trained model dirs)")
        from dermaguard.pipeline import SixAgentSystem
        system = SixAgentSystem(list(args.run))
        print(f"SixAgentSystem agents: {system.agents_available}")
        t0 = time.perf_counter()
        records = run_hidden_system(image_index, system, metadata_by_id)
        elapsed = time.perf_counter() - t0
        paths = write_submission(records, Path(args.out_dir))
        problems = validate_submission(paths["submission"], expected_ids=set(image_index),
                                       expected_count=args.expected_count)
        manifest = build_manifest("level2-system", list(args.run), len(records), elapsed,
                                  paths["submission"], problems, ROOT / "configs")
        manifest["audit"] = write_audit(records, image_index, metadata_by_id, list(args.run), Path(args.out_dir))
        manifest_path = Path(args.out_dir) / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        dec = Counter(r["csv_row"]["decision"] for r in records)
        print(f"wrote {paths['records']} ({len(records)} full case records)")
        print(f"wrote {paths['submission']} + {manifest_path}")
        print(f"  decisions: {dict(dec)}")
        print(f"  timing: {elapsed:.1f}s total, {elapsed / max(len(records), 1):.3f}s per image")
        print(f"  audit chain: {manifest['audit']['n']} entries, head {manifest['audit']['head'][:16]}..., "
              f"Merkle root {manifest['audit']['merkle_root']} (commit this before uploading)")
        if problems:
            print("SUBMISSION INVALID:")
            for p in problems[:20]:
                print(f"  - {p}")
            raise SystemExit(1)
        print("submission validation: PASS")
        return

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
