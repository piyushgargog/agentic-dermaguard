# Agentic DermaGuard

JAI 2026 Track 2 (Healthcare): multi-agent dermoscopic skin-lesion screening and triage on HAM10000.

> **Research prototype. Not a clinically validated diagnostic device.**

## Agents
| Agent | Role | Output |
|---|---|---|
| Image Quality Agent (`dermaguard/agents/quality.py`) | Blur, exposure, glare, hair and field-of-view checks. Thresholds are calibrated on the train distribution and frozen before val | `QualityReport`: PASS/WARN/FAIL/ERROR, score, per-check values, reasons |
| Diagnosis Agent (`dermaguard/agents/diagnosis.py`) | 7-class classifier (timm EfficientNet-B0, fine-tuned) | `DiagnosisResult`: class, probabilities, margin, entropy |
| Orchestrator (`dermaguard/orchestrator.py`) | Combines both into a `CaseRecord`. Level 2 adds AUTO TRIAGE / REFER / RE-IMAGE | `CaseRecord` |

Classes (fixed order, `dermaguard/labels.py`): `akiec, bcc, bkl, df, mel, nv, vasc`.

## Layout
```
dermaguard/   package (labels, schemas, io, data, agents/, orchestrator, metrics)
scripts/      01_audit_data → 02/03 quality calibration → 04/05 train+predict (GPU)
              → 06 quality on val → 07 orchestrate → 08 evaluate → 09 submit
configs/      training configs, frozen quality thresholds, api.example.json
data/raw/     organizer files (git-ignored, never modified)
data/splits/  normalized train.csv / val.csv / md5.csv (git-ignored)
runs/ outputs/ reports/
```

## Reproduce (Day 1)
```powershell
# local, CPU, no GPU needed
python scripts/01_audit_data.py --raw data/raw --out data/splits
python scripts/02_calibrate_quality.py --split data/splits/train.csv --workers 12
python scripts/03_quality_synthetic_test.py --n 200
# Kaggle/Colab GPU (see TASKS.md, track A)
python scripts/04_train_diagnosis.py --config configs/train_effb0.json --image-dirs <images> --out runs
python scripts/05_predict_diagnosis.py --run runs/effb0_s42 --split data/splits/val.csv --image-dirs <images>
# local again
python scripts/06_run_quality.py --split data/splits/val.csv
python scripts/07_orchestrate.py
python scripts/08_evaluate.py
python scripts/09_submit.py --dry-run
```

## Level 2 triage in the pipeline (round 2)

```powershell
# fit the policy on val (lesion-grouped cross-fitting) -> configs/triage_policy.json
python scripts/10_fit_triage.py --probs runs/effb0_s42/val_probs.csv --quality outputs/quality/val_quality.jsonl --split data/splits/val.csv --target 0.95
# orchestrate WITH triage decisions on every record
python scripts/07_orchestrate.py --policy configs/triage_policy.json
# evaluate: metrics.json gains a "triage" section (decision counts, referral
# rate, high-risk sensitivity, AUTO TRIAGE NPV incl. the out-of-fold number
# from outputs/triage/triage_report.json)
python scripts/08_evaluate.py
```

## Event-day hidden set

The organizers rank teams on a hidden set with new image ids, released on
event day. One command runs the whole pipeline on a folder of images
(no labels, no split CSV needed):

```powershell
python scripts/12_run_hidden.py --images <hidden image dir> --run runs/effb0_s42 --policy configs/triage_policy.json
# smoke test first:  --limit 50   (prints total + per-image timing)
```

Prerequisites: `configs/quality_thresholds.json` (scripts/02, frozen) and
`<run>/model.pt` (Track A). Outputs in `outputs/hidden/`: `case_records.jsonl`
(full CaseRecords, ground_truth null), `predictions.jsonl` and
`predictions.csv` (organizer-facing format; the mapping lives in
`to_prediction_row()` in scripts/12_run_hidden.py). Unreadable images are
kept as ERROR / RE-IMAGE rows - nothing is dropped.

## Evaluation rules (to keep the val numbers honest)
- Fixed training recipe. The final-epoch checkpoint ships. No early stopping or checkpoint picking on val.
- Quality thresholds come from train-set percentiles and are frozen before the agent sees val.
- Metrics are reported on the full val set and on the lesion-disjoint val subset (`lesion_id` not in train).
- We do not claim Quality Agent accuracy, because no quality ground truth exists.
