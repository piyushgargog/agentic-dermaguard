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

## Evaluation rules (to keep the val numbers honest)
- Fixed training recipe. The final-epoch checkpoint ships. No early stopping or checkpoint picking on val.
- Quality thresholds come from train-set percentiles and are frozen before the agent sees val.
- Metrics are reported on the full val set and on the lesion-disjoint val subset (`lesion_id` not in train).
- We do not claim Quality Agent accuracy, because no quality ground truth exists.
