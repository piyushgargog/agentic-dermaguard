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
configs/      training configs, frozen quality thresholds, fitted triage policy and class bias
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
python scripts/09_submit.py   # prints the 4 Level 1 web-form values (nothing is sent)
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
# ensemble + class-prior correction (issue #34): several --run dirs are
# averaged with equal weight (as in scripts/14); --class-bias applies
# softmax(log p + b) in the stream the bias was fit on:
python scripts/12_run_hidden.py --images <hidden image dir> --run runs/effb0_s42 runs/convnext_s7 --class-bias configs/class_bias.json --policy configs/triage_policy.json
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

## Third-party components, datasets and AI assistance

Declared under the hackathon rules (T3, T6).

- **Dataset:** HAM10000 (Tschandl P., Rosendahl C., Kittler H., *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, Scientific Data 5, 180161, 2018; CC BY-NC 4.0), as released by the organizers in the participant pack: 7,762 training / 1,942 eval images (the problem statement listed 7,815 / 2,000; we report the counts we measured). Data is never committed to this repository.
- **Pretrained models:** ImageNet-pretrained EfficientNet-B0 / ConvNeXt-T weights loaded through `timm` and fine-tuned during the event.
- **Libraries:** PyTorch, torchvision, timm, NumPy, SciPy, pandas, Pillow, scikit-learn, matplotlib, requests, Streamlit.
- **Compute:** Google Colab (T4 GPU) for training; team laptops for everything else.
- **AI assistance:** team members used Claude Code (Anthropic) as an agentic coding assistant for writing, reviewing and debugging code. All code was reviewed, run and tested by the team, and every metric in this repository comes from our own runs on the organizer data.

## Web app

`web/` is a FastAPI backend (`web/server.py`) and a static clinician dashboard: case intake
(image, case ID, age, sex, site), a worklist with cases needing review first, and a report that
shows all six agents and which one decided (design rationale: `web/DESIGN.md`). The Inter font
file and `theme.js` come from [DocuLens](https://github.com/piyushgargog/DocuLens) (MIT, same author).
`POST /api/analyze` takes a dermoscopy image and returns the quality report, the ensemble
diagnosis (B0 + ConvNeXt-T + B3, TTA, class-bias correction), the triage decision with reasons, and
a Grad-CAM overlay. Uploaded images are never stored.

```powershell
pip install -r requirements-web.txt          # plus torch/torchvision
uvicorn web.server:app --port 8000           # needs runs/<name>/model.pt for each model
```

Docker: `docker build -t dermaguard .` then
`docker run -p 8000:8000 -v $PWD/runs:/app/runs:ro dermaguard`.
