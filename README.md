# Agentic DermaGuard

JAI 2026 Track 2 (Healthcare): six-agent dermoscopic skin-lesion screening and triage on HAM10000.

> **Research prototype. Not a clinically validated diagnostic device.**

Every image gets a 7-class prediction and exactly one disposition: `AUTO_TRIAGE`, `REFER` or
`RE_IMAGE`. The report says which agent decided, why the other two dispositions were rejected, and
every decision is written to a tamper-evident audit chain.

## Results (every number links to the report it comes from)

| | Value | Source |
|---|---|---|
| Level 1, eval accuracy / macro F1 / macro AUC (1,942 images) | 0.8852 / 0.8471 / 0.9782 | `reports/day1_summary.md` |
| Level 2, wrong AUTO_TRIAGE without → with the six agents (out-of-fold) | 49 → 22 | `reports/level2_ablation.md` |
| Level 2, AUTO_TRIAGE accuracy without → with (out-of-fold) | 0.961 → 0.981 | `reports/level2_ablation.md` |
| Level 2, hidden set scored by the organizers (200 images): accuracy | 0.8450 (169 / 200) | submission `outputs/hidden_v2/health_submission.csv`, manifest `reports/hidden_submission_manifest_v2.json` |
| End-to-end dry run, 200 label-free eval images (optimistic: eval was used for fitting) | see report | `reports/level2_dryrun_report.md` |
| Every parameter, its value and whether it is train-fit, OOF-fit or declared | | `docs/PARAMETERS.md` |

## The six agents

| # | Agent | Module | What it does |
|---|---|---|---|
| A1 | Image Quality | `dermaguard/agents/quality.py` | Blur, exposure, glare, hair, field of view against train-percentile thresholds → PASS / WARN / FAIL / ERROR with retake advice |
| A2 | Diagnosis | `dermaguard/ensemble.py` | EfficientNet-B0 + ConvNeXt-T + EfficientNet-B3, 4-view TTA, out-of-fold class-prior correction; calibrated high-risk probability, 95% conformal set, epistemic / aleatoric uncertainty, perturbation stability |
| A3 | Lesion Analysis | `dermaguard/agents/lesion.py` | Segments the lesion; ABCD features (asymmetry, border, colour, size); suspicion score fit on train; flags unreliable segmentations |
| A4 | Context | `dermaguard/agents/context.py` | Age, sex, site → smoothed prior P(high-risk) fit on train; missing fields are flagged, never imputed |
| A5 | Safety | `dermaguard/agents/safety.py` | Looks for conflicts between A1–A4 (model disagreement, conformal set, instability, lesion or context risk against a benign prediction) and vetoes AUTO_TRIAGE with a justification |
| A6 | Coordinator | `dermaguard/agents/coordinator.py` | Applies the rules below; records the deciding rule and the rejected alternatives |

`dermaguard/pipeline.py` (`SixAgentSystem`) runs them in order. The contract is in `docs/LEVEL2_AGENTS.md`.

| Rule | Condition | Decision |
|---|---|---|
| R1 | A1 FAIL / ERROR, or no diagnosis possible | `RE_IMAGE` |
| R2 | A5 safety veto | `REFER` |
| R3 | calibrated P(mel + bcc + akiec) ≥ 0.142 (halved on a WARN image) | `REFER` |
| R4 | otherwise | `AUTO_TRIAGE` |

The prediction is always A2's label, so accuracy and macro F1 are scored on every case. The
threshold 0.142 implies, by the Bayes decision rule, that a missed cancer is treated as about 6 times
as costly as an unnecessary referral.

**Maths layer** (each measured out-of-fold; negative results are kept in `reports/level2_ablation.md`):
temperature scaling (ECE 0.136 → 0.035), split conformal prediction (95% coverage, mean set size
1.22), uncertainty decomposition (epistemic MI flags errors with AUROC 0.849), Dempster–Shafer fusion of
A2/A3/A4 with reliabilities 2·AUC − 1 (shown as an evidence-concordance score), a perturbation stability
probe, and selective classification at a declared AUTO_TRIAGE accuracy of 0.97.

**Audit chain** (`dermaguard/audit.py`): each decision is hash-chained to its image bytes, metadata,
full six-agent record, checkpoints and configs (hashes only, no pixels or metadata values). The hidden
run's Merkle root is committed before upload; `scripts/20_verify_audit.py --tamper-demo` shows that a
single edited decision breaks the chain.

## Layout
```
dermaguard/   package: agents/ (quality, lesion, context, safety, coordinator), ensemble, pipeline,
              triage, conformal, uncertainty, evidence, robustness, audit, run_summary, metrics
scripts/      01 audit → 02/03 quality calibration → 04/05 train + predict (GPU) → 06–09 Level 1
              10/13/14 triage, class bias, ensemble → 12 hidden-set runner → 15/16 A3 fit + eval
              16_fit_context_prior → 17 Level 2 report → 18 safety fit + ablation → 19 stability → 20 audit verify
configs/      training configs and every fitted / declared decision parameter
web/          FastAPI backend + clinician dashboard (design: web/DESIGN.md)
reports/      committed results (Day 1, Level 2 ablation, dry run)
docs/         agent contract, parameters, hidden-set runbook, model card
data/ runs/ outputs/   git-ignored (organizer data, checkpoints, generated outputs)
```

## Reproduce

Day 1 (Level 1):
```powershell
python scripts/01_audit_data.py --raw data/raw --out data/splits
python scripts/02_calibrate_quality.py --split data/splits/train.csv --workers 12
python scripts/04_train_diagnosis.py --config configs/train_effb0.json --image-dirs <images> --out runs   # GPU (Colab)
python scripts/05_predict_diagnosis.py --run runs/effb0_s42 --split data/splits/val.csv --image-dirs <images>
python scripts/06_run_quality.py --split data/splits/val.csv
python scripts/07_orchestrate.py; python scripts/08_evaluate.py
python scripts/09_submit.py   # prints the 4 Level 1 form values (nothing is sent)
```

Level 2 fits (train-only for A3/A4, out-of-fold on eval for everything else):
```powershell
python scripts/15_fit_lesion_model.py --workers 14      # A3 on train
python scripts/16_run_lesion.py --workers 14            # A3 on eval -> outputs/lesion/val_lesion.jsonl
python scripts/16_fit_context_prior.py                  # A4 prior on train
python scripts/18_fit_safety.py --probs runs/ens3/val_probs_tta_biascorr.csv `
  --members runs/effb0_s42/val_probs.csv runs/convnext_t_s42/val_probs.csv runs/effb3_s42/val_probs.csv `
  --quality outputs/quality/val_quality.jsonl --stability outputs/robustness/val_stability.csv `
  --lesion outputs/lesion/val_lesion.jsonl --context outputs/context/val_context.jsonl --target 0.97
```

## Hidden set (event day)

Full procedure, timings and the two-operator check: `docs/HIDDEN_RUNBOOK.md`.
```powershell
python scripts/12_run_hidden.py --images data/hidden --metadata <metadata.csv> --system `
  --run runs/effb0_s42 runs/convnext_t_ft runs/effb3_s42 --expected-count 200
python scripts/20_verify_audit.py --chain outputs/hidden/audit_chain.jsonl `
  --records outputs/hidden/case_records.jsonl --images data/hidden
```
The submitted Level 2 system is the git tag `l2-final-submission` (commit `07a1bcf`): reproduce the submission from that tag, not from `main`, which has since moved on (A3 v2 code and refit configs). `runs/convnext_t_ft` is the fine-tuned ConvNeXt-T, sha256 `45af1e12404e21ab39b31341dd6f2ba919379bc8bf610eec4a9f215ae76d989e` (checkpoints are not in git).

Outputs in `outputs/hidden/`: `health_submission.csv` (`image_id,predicted_label,decision`, decisions `AUTO-TRIAGE` / `REFER` / `RE-IMAGE`, the organizers' upload format), `case_records.jsonl`
(all six agents per image), `audit_chain.jsonl`, and `manifest.json` (checkpoint and config hashes,
submission sha256, audit Merkle root). The metadata CSV is normalised first (column aliases, M/F,
ISIC site names, Excel BOM) and a coverage report is printed. Nothing is fitted on hidden images.

## Web app (clinician dashboard)

`web/server.py` (FastAPI) serves `web/static/`: case intake (image, case ID, age, sex, site), a
worklist with cases that need a human first, and a report that shows all six agents, which one
decided (the agent chain) and why the alternatives were rejected, with a Grad-CAM overlay.

| Endpoint | Purpose |
|---|---|
| `POST /api/analyze` | one case through all six agents, Grad-CAM, audit entry |
| `POST /api/run-summary` | a whole submission CSV (+ optional labels): decision counts, AUTO correct / incorrect, accuracy, macro F1, confusion matrix, class-wise errors |
| `GET /api/audit` | re-verifies every hash and link of the server's audit chain |
| `GET /api/health`, `GET /api/info` | status, models, policy |

```powershell
pip install -r requirements-web.txt          # plus torch/torchvision/timm
uvicorn web.server:app --port 8000           # needs runs/<name>/model.pt for each model
```
Uploads stay in memory and a temporary file; the audit chain keeps hashes only. The page loads nothing
from outside the server (CSP self-only); the Inter font is bundled under the SIL OFL
(`web/static/fonts/LICENSE.md`). Docker: `docker build -t dermaguard .` then
`docker run -p 8000:8000 -v $PWD/runs:/app/runs:ro dermaguard`. AWS deploy: `deploy/README.md`.

## Evaluation rules (to keep the numbers honest)
- Fixed training recipe; the final-epoch checkpoint ships. No early stopping or checkpoint picking on eval.
- Quality thresholds, the A3 model and the A4 prior are fit on train only.
- Bias, triage, conformal, evidence and safety parameters are fit on eval with lesion-grouped 2-fold
  cross-fitting and reported out-of-fold; targets (sensitivity 0.95, AUTO accuracy 0.97, α 0.05) are declared up front.
- No quality-agent accuracy is claimed: no quality ground truth exists.
- Nothing is fitted on, and no prediction is used as a label for, the hidden set.

## Limits
- HAM10000 only: dermoscopy from specific populations and devices; darker skin tones and phone photos are unmeasured.
- Melanoma sensitivity 0.7617 at the prediction level; the triage and safety layers are there to catch the misses.
- A3 and A4 are weak on their own (AUC 0.781 each); they act only through conflict vetoes and the concordance score.
- Epistemic MI and the Dempster–Shafer conflict are reported, not used as vetoes: their fitted thresholds did not help out-of-fold.

## What comes next
Open tasks, owners and deadlines are GitHub issues.
- Hidden run on 31 Oct, 10:00 AM, per the runbook (two operators, identical CSVs, Merkle root committed before upload).
- EfficientNet-B4 / ConvNeXt-S with EMA, measured out-of-fold before joining the ensemble; final models on train + eval (#48).
- Dashboard: batch intake and submission export (#83), referral capacity planner (#86), A3 outline (#75), printable reports (#85).

## Third-party components, datasets and AI assistance

Declared under the hackathon rules (T3, T6).

- **Dataset:** HAM10000 (Tschandl P., Rosendahl C., Kittler H., *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, Scientific Data 5, 180161, 2018; CC BY-NC 4.0), as released by the organizers in the participant pack: 7,762 training / 1,942 eval images (the problem statement listed 7,815 / 2,000; we report the counts we measured). Data is never committed to this repository.
- **Pretrained models:** ImageNet-pretrained EfficientNet-B0 / B3 and ConvNeXt-T weights loaded through `timm` and fine-tuned during the event.
- **Libraries:** PyTorch, torchvision, timm, NumPy, SciPy, pandas, Pillow, scikit-learn, matplotlib, requests, FastAPI, Uvicorn.
- **Font:** Inter (SIL Open Font License 1.1), bundled locally.
- **Compute:** Google Colab (T4 GPU) for training; team laptops and an AWS instance for everything else.
- **AI assistance:** team members used Claude Code (Anthropic) as an agentic coding assistant for writing, reviewing and debugging code. All code was reviewed, run and tested by the team, and every metric in this repository comes from our own runs on the organizer data.
