# Agentic DermaGuard — Day 1 (Level 1) Execution Plan

## Context
JAI 2026 Track 2. We need a working, reproducible two-agent prototype (Image Quality Agent + Diagnosis Agent). We run both on the 2,000 validation images, report baseline metrics and submit a Level 1 summary through the organizers' API by **20:00 today (30 Oct)**. The design must extend to AUTO TRIAGE / REFER / RE-IMAGE in Level 2. When this plan was written it was about **15:30**, which leaves roughly 4.5 h. Every decision below puts *a submitted, honest baseline* ahead of peak accuracy.

## 1. Repository & environment audit (verified)
| Item | Finding | Implication |
|---|---|---|
| Project dir | **Empty**. No git, no code, no data | Greenfield. Nothing existing to modify or reuse |
| Data | Not found on disk (Desktop/Downloads/Documents scanned). User confirms it **arrived with images + CSV including `lesion_id`** | Step 0: copy it into `data/raw/` untouched |
| GPU (local) | RTX 3060 Laptop, 6 GB, driver 581.80 / CUDA 13.0 | Usable later (L2 demo), **not used for Day 1 training** (user's choice: Kaggle/Colab) |
| CPU / RAM / disk | Ryzen 9 5900HX 8C/16T, 15.4 GB RAM, 36.8 GB free on C: | Quality agent runs comfortably on the local CPU with multiprocessing |
| Python | Global 3.14.7 only, no conda/uv | |
| Packages | torch **2.14.0+cpu**, numpy 2.5.3, scipy 1.18.1, pandas 3.0.6, pillow 12.3.0, scikit-learn 1.9.1, matplotlib 3.11.2, requests, tqdm. **No** torchvision, timm, opencv | Local work (quality agent, eval, submission) needs **zero installs** if the quality agent is written in numpy/scipy/PIL |
| Training compute | Kaggle (T4 16 GB / P100) or Colab T4 | Diagnosis training + val inference happen there |

**Confirmed requirements:** 7 classes; train on all 7,815; evaluate on 2,000 val; quality agent covers blur, exposure, glare and obstruction with explanations; API summary by 20:00; no CSV upload on Day 1.
**Pending from organizers:** API endpoint, auth, payload schema; whether metadata (age/sex/site) may be used as model input; what the Level 2 test set is.
**Assumptions (to verify):** labels use HAM10000 codes `akiec, bcc, bkl, df, mel, nv, vasc`. 7,815 + 2,000 = 9,815 = 10,015 − 200, so roughly 200 images may be held back for Level 2. HAM10000 has **no patient_id**, so `lesion_id` is the strongest leakage proxy available. Patient-level leakage cannot be fully ruled out.

## 2. Dataset inspection strategy (`scripts/01_audit_data.py`, local, ~2 min)
Outputs `outputs/audit/audit.json` and a console summary:
- Row counts (assert 7,815 / 2,000), class counts and percentages per split, unknown/missing labels, and duplicate `image_id`s.
- Every image file exists and decodes. Mode is RGB. Size distribution (HAM10000 is normally 600×450, so flag any deviation).
- **Leakage audit:**
  - `lesion_id` overlap between train and val: count of lesions and of val images affected.
  - Exact duplicates via MD5 across splits.
  - Near-duplicates via a 64-bit dHash written in numpy (Hamming distance ≤ 4).
  - Builds `val_clean_mask` = val images whose `lesion_id` never appears in train.
- Metadata: `dx_type`, age, sex and localization distributions plus missingness. Used for the audit only, never as model input unless organizers allow it.
- MD5 of every image is saved to `data/splits/md5.csv`. This lets Kaggle verify its copy is byte-identical (see §11).
- Reference only, not our split: the published HAM10000 counts (n=10,015) are nv 6705, mel 1113, bkl 1099, bcc 514, akiec 327, vasc 142, df 115. Expect ~67% nv, so accuracy alone is misleading. Lead with **macro F1 and balanced accuracy**.

## 3. Recommended approach & reasoning
**Diagnosis Agent: timm `efficientnet_b0` (ImageNet-pretrained), fine-tuned end-to-end at 224 px.** This is the primary Day 1 model.
- Why: it is fast (~0.4 GFLOPs), robust to fine-tune, and fits any free GPU. Expect ~10–15 min to train on a T4 (to be confirmed by timing epoch 1).
- **Secondary run (only if the primary is done by ~17:00): `convnext_tiny` @224.** It is usually stronger with transfer learning but costs ~3× more compute. It is reported as an extra result. The Level 1 submission uses the pre-declared primary unless the team explicitly chooses otherwise, and that choice must be disclosed because it is made on val.
- Rejected for Day 1: DenseNet121 (slower than B0 and no clear advantage), training from scratch, ViTs (data-hungry), WeightedRandomSampler (repeats the ~100 df/vasc images and overfits them), focal loss (one more hyperparameter with no time to tune it), LLM calls per image (cost, latency, no benefit).
- **Imbalance:** class-weighted cross-entropy with `w_c ∝ (n_max/n_c)^0.5`, normalized to mean 1, plus label smoothing 0.05. The square root avoids over-penalizing nv.
- **Model selection without contaminating val:** fixed recipe and fixed epoch count. **Ship the final-epoch checkpoint.** No early stopping or checkpoint picking on val. Val metrics are logged per epoch only for monitoring.

**Image Quality Agent: deterministic, explainable rules in numpy/scipy/PIL** (no opencv, so no install risk on Python 3.14). Every check works on a fixed 600×450 RGB working copy inside a **field-of-view mask** that excludes the black dermoscope vignette.
| Check | Metric | Reasoning |
|---|---|---|
| Blur | Variance of Laplacian (`scipy.ndimage.laplace`) on grayscale inside the FOV | Standard focus measure. Known confounder: smooth lesions read lower, so it is calibrated by percentile |
| Exposure | Mean L* (CIELAB) in the FOV, % pixels L*<5 (crushed), % L*>95 (clipped) | Separates under- and over-exposure |
| Glare | Fraction of FOV pixels with HSV V>0.94 and S<0.12, after a 3×3 opening to remove speckle | Specular highlights are bright and desaturated |
| Obstruction (hair) | Morphological black-hat (`grey_closing` − image, 15×15) thresholded, as a fraction of the FOV | DullRazor-style hair detection |
| Obstruction (vignette/FOV) | Fraction of the image that is near-black and connected to the border | Heavy dermoscope ring or tilted scope leaves too little usable area |

**Threshold calibration (no invented constants):**
1. Compute every metric on all 7,815 **train** images.
2. Set WARN at the 5th/95th percentile and FAIL at the 1st/99th (by direction).
3. Inspect montages of the top-24 images per check at each tier and adjust with a written reason.
4. Run a **synthetic degradation sanity test**: Gaussian blur σ∈{1,2,3,5}, gamma 0.4/2.5, injected specular blobs, and drawn hair lines on 200 clean train images. Confirm each metric moves monotonically and that FAIL catches the strong degradations.
5. **Freeze the thresholds** in `configs/quality_thresholds.json` before touching val.

**Score:** each check maps to a severity in [0, 1], piecewise-linear between its WARN and FAIL thresholds. `quality_score = 1 − max(severity)`, so the worst check dominates and the result is easy to explain. Status is FAIL if any check is at FAIL, WARN if any is at WARN, otherwise PASS. **We do not claim quality-agent accuracy**, because no quality ground truth exists. We report distributions, flag rates and sensitivity on the synthetic tests only.

## 4. Project folder structure
```
jai 2026 healthcare/
  README.md                      # how to reproduce, assumptions, disclaimer
  requirements.txt               # pinned: local (numpy/scipy/pandas/pillow/sklearn/matplotlib/requests)
  requirements-train.txt         # + torch/torchvision/timm (Kaggle)
  configs/
    train_effb0.json  train_convnext_t.json
    quality_thresholds.json      # frozen after calibration
    api.example.json             # endpoint/schema placeholders, NO secrets
  data/
    raw/                         # organizer files, read-only, never modified
    splits/ train.csv val.csv md5.csv   # normalized: image_id,path,label,lesion_id,...
  dermaguard/
    __init__.py  labels.py       # CLASSES (fixed order), code<->name, high_risk set
    schemas.py                   # dataclasses: QualityReport, DiagnosisResult, CaseRecord
    io.py                        # safe image loading, FOV mask
    data.py                      # Dataset + transforms
    agents/quality.py            # ImageQualityAgent.assess(img) -> QualityReport
    agents/diagnosis.py          # DiagnosisAgent.load(ckpt).predict(img|batch) -> DiagnosisResult
    orchestrator.py              # combine() -> CaseRecord (L1), triage policy stub (L2)
    metrics.py                   # classification, calibration, bootstrap CIs
  scripts/
    01_audit_data.py  02_calibrate_quality.py  03_quality_synthetic_test.py
    04_train_diagnosis.py  05_predict_diagnosis.py  06_run_quality.py
    07_orchestrate.py  08_evaluate.py  09_submit.py
  notebooks/kaggle_train.ipynb   # thin driver: calls scripts 04 + 05
  runs/<run_id>/                 # config.json, train_log.csv, model.pt, sha256, env.txt
  outputs/                       # audit/, quality/, predictions/, agent_outputs.jsonl, metrics/, figures/, submission/
  reports/day1_summary.md
```

## 5. Implementation sequence (ordered, with commands)
All local commands run in PowerShell from the project root with the existing global Python. No installs.

| # | Step | Command | Expected output |
|---|---|---|---|
| 0 | Place organizer data in `data/raw/` (copy, never move) | manual | `data/raw/...` |
| 1 | Skeleton, `labels.py`, `schemas.py`, `io.py` | — | importable package |
| 2 | Normalize CSVs + audit | `python scripts/01_audit_data.py --raw data/raw --out data/splits` | `train.csv`/`val.csv`/`md5.csv`, `outputs/audit/audit.json`, class table, lesion-overlap count |
| 3 | Kaggle setup (§11): upload CSVs + code zip, attach images, enable GPU + Internet | web UI | notebook sees data + code |
| 4 | Smoke test: 1 epoch on 512 images | `!python scripts/04_train_diagnosis.py --config configs/train_effb0.json --smoke` | loss decreases, s/epoch measured, no OOM |
| 5 | **Launch the primary training run (target ≤16:20)** | `!python scripts/04_train_diagnosis.py --config configs/train_effb0.json` | `runs/effb0_s42/model.pt`, `train_log.csv` |
| 6 | *(in parallel, local)* Quality agent + calibration | `python scripts/02_calibrate_quality.py --split data/splits/train.csv --workers 12` | `outputs/quality/train_metrics.csv`, histograms, montages, proposed thresholds |
| 7 | Synthetic sanity test, then freeze thresholds | `python scripts/03_quality_synthetic_test.py --n 200` | `outputs/quality/synthetic_report.csv` (metric vs degradation level, FAIL catch rate) |
| 8 | Val diagnosis inference (Kaggle, + hflip/vflip TTA as a separate column) | `!python scripts/05_predict_diagnosis.py --run runs/effb0_s42 --split val` | `val_probs.csv` (image_id, 7 probs, pred), download it + `model.pt` |
| 9 | Val quality (local) | `python scripts/06_run_quality.py --split data/splits/val.csv` | `outputs/quality/val_quality.jsonl` + `.csv` |
| 10 | Orchestrate | `python scripts/07_orchestrate.py --quality ... --diagnosis ...` | `outputs/agent_outputs.jsonl` (2,000 CaseRecords, schema-validated) |
| 11 | Evaluate | `python scripts/08_evaluate.py --cases outputs/agent_outputs.jsonl` | `outputs/metrics/metrics.json`, `per_class.csv`, confusion matrices, ROC, reliability diagram, quality-stratified table, `reports/day1_summary.md` |
| 12 | Submit (dry run, then live) | `python scripts/09_submit.py --dry-run` then `python scripts/09_submit.py` | `outputs/submission/payload.json`, `response.json` |

## 6. Scripts to create
All files are new. Nothing existing is modified. The ones listed in §4 are the full set. Key contracts:
- `04_train_diagnosis.py`:
  - Reads a config.
  - Pre-resizes images to a 256 px short side into a local cache (removes the JPEG-decode bottleneck on Kaggle's 4 vCPUs).
  - Trains and writes the run dir: config, per-epoch train loss and val monitoring metrics, final checkpoint, sha256, `pip freeze`.
  - Has `if __name__ == "__main__":` guards so it is safe on Windows as well.
- `05_predict_diagnosis.py`: loads the checkpoint and writes per-image probabilities in the fixed `CLASSES` order, plus a TTA variant.
- `08_evaluate.py`: never fits anything on val. Pure measurement.

## 7. Training configuration (`configs/train_effb0.json`)
`model=efficientnet_b0, pretrained=True, img=224, batch=64, epochs=15, opt=AdamW(lr=5e-4, wd=0.05), sched=cosine with 1 warmup epoch, loss=weighted CE (sqrt-inverse-freq) + label_smoothing 0.05, grad_clip=1.0, AMP fp16 + GradScaler (T4 has no bf16), seed=42, num_workers=4, cudnn.benchmark=True`
ConvNeXt-T variant: `lr=2e-4, drop_path=0.1, batch=64`, same otherwise.
**Train augmentation:**
- RandomResizedCrop(224, scale 0.6–1.0, ratio 0.75–1.33)
- Horizontal and vertical flips
- RandomRotation(180), since dermoscopy has no canonical orientation
- Mild ColorJitter (brightness 0.2, contrast 0.2, saturation 0.1, hue 0.02). Kept mild because color is diagnostic.

**Eval transform:** resize to 256 short side, center-crop 224, ImageNet normalization.

## 8. GPU memory & runtime
- T4 16 GB: B0 @224 bs64 with AMP uses ~4–5 GB, and ConvNeXt-T @224 bs64 ~8–10 GB. Both are safe. If OOM: halve the batch and scale lr ×0.5.
- Throughput is dataloader-bound on Kaggle (4 vCPUs). Hence the 256 px cache. Runtimes are estimates until the smoke test measures s/epoch. If s/epoch × 15 would end after 17:15, cut to 10 epochs **before** launching. Never cut mid-run.
- Kaggle limits: weekly GPU quota and a session that dies when idle. Keep the browser tab active, and checkpoint every epoch (resume supported).
- Local 6 GB RTX 3060 is unused today. In L2 it serves the demo (needs a CUDA torch venv, ~2.5 GB download, which we skip today).

## 9. Validation & benchmarking pipeline
**Diagnosis**, reported on (a) the full val set (the official number) and (b) the lesion-disjoint val subset, to show the leakage effect:
- Accuracy, **balanced accuracy, macro F1**, weighted F1
- Per-class precision, recall, F1 and support
- Confusion matrix (counts + row-normalized)
- One-vs-rest ROC-AUC per class + macro AUC
- **Melanoma sensitivity/specificity**, and sensitivity for the high-risk group {mel, bcc, akiec}
- Calibration: ECE (15 bins) + Brier + reliability diagram. Uncalibrated today, reported as-is.
- 95% CIs for accuracy and macro F1 via a **lesion-clustered bootstrap** (1,000 resamples)
- No TTA vs TTA reported side by side

**Quality:**
- Histogram per metric for train vs val
- % PASS/WARN/FAIL; per-check flag rates and co-occurrence
- Flag rate by class (a confounding check, e.g. hair or vignette by body site)
- **Diagnosis accuracy, macro F1 and mean confidence stratified by quality status and by each flag.** This is the measurable "agreement" between the agents.
- Montages of the worst cases per check
- Synthetic-degradation results

Stated plainly in the report: quality agent results are descriptive, not accuracy.

**Leakage/contamination:**
- lesion_id overlap
- MD5 and dHash cross-split duplicates
- Fixed recipe with no val-based selection
- Thresholds frozen on train before val
- The ConvNeXt comparison is disclosed as val-informed if it is used

## 10. Agent output schemas (dataclasses → JSON, one record per image)
```json
// QualityReport
{"agent":"image_quality","version":"0.1.0","image_id":"ISIC_0024306",
 "status":"PASS|WARN|FAIL|ERROR","quality_score":0.87,
 "checks":{"blur":{"value":212.4,"warn":<thr>,"fail":<thr>,"severity":0.0,"flag":"ok"},
           "exposure":{"mean_L":58.1,"pct_dark":0.2,"pct_bright":0.1,"severity":0.0,"flag":"ok"},
           "glare":{"frac":0.004,"severity":0.0,"flag":"ok"},
           "hair":{"frac":0.031,"severity":0.13,"flag":"ok"},
           "fov":{"usable_frac":0.81,"severity":0.0,"flag":"ok"}},
 "reasons":["Hair covers 3.1% of the field of view (warn ≥ <thr>)"],
 "elapsed_ms":41.2}
// DiagnosisResult
{"agent":"diagnosis","version":"0.1.0","image_id":"ISIC_0024306",
 "model":"efficientnet_b0","checkpoint_sha256":"…","tta":false,
 "predicted_class":"nv","confidence":0.91,
 "probabilities":{"akiec":…,"bcc":…,"bkl":…,"df":…,"mel":…,"nv":…,"vasc":…},
 "top2":[["nv",0.91],["mel",0.05]],"margin":0.86,"entropy":0.41}
// CaseRecord (orchestrator)
{"image_id":"…","quality":{…},"diagnosis":{…},
 "reliability":"reliable|degraded|unassessable",
 "provisional_decision":"RE-IMAGE|null","decision_reasons":["…"],
 "disclaimer":"Research prototype; not a clinically validated device."}
```
Orchestrator (L1): quality FAIL or ERROR leads to `reliability=unassessable`. Its `provisional_decision` is RE-IMAGE, but the diagnosis is **still computed and evaluated** so metrics cover all 2,000 images. AUTO TRIAGE / REFER stay `null` until Level 2.

## 11. Kaggle integration & API submission
**Kaggle (avoids uploading ~3 GB of images):**
1. Attach the public HAM10000 Kaggle dataset (`kmader/skin-cancer-mnist-ham10000`).
2. Upload a small private dataset containing `train.csv`, `val.csv`, `md5.csv` and the zipped `dermaguard/` + `scripts/` + `configs/`.
3. **The first notebook cell checks MD5 for all 9,815 images** against the organizer copies.
4. Any mismatch (organizers may have altered images) means: upload the organizer images themselves as the dataset. This is the fallback that adds ~20–40 min of upload time.

Enable GPU + Internet (phone-verified account) so timm weights can download. Pull back `model.pt`, `train_log.csv`, `val_probs.csv` and `env.txt`. Colab is the fallback, using the same scripts with Drive paths.

**API (`09_submit.py`):**
- Config comes from `configs/api.json` (git-ignored); the token comes from the env var `JAI_API_TOKEN`.
- An adapter maps our `metrics.json` + quality summary to the organizer schema once it is known.
- `--dry-run` writes `payload.json` only.
- The live call uses `requests` with a 30 s timeout and 3 retries with exponential backoff, only on 5xx/connection errors and never on 4xx.
- It logs the request (token redacted) and the response to `outputs/submission/`. The live submit runs **once**, after a human checks the payload.

Draft summary fields: team, model, checkpoint sha, n_val, accuracy, balanced_acc, macro_f1, weighted_f1, per-class P/R/F1, macro AUC, quality PASS/WARN/FAIL counts and per-check flag rates.

## 12. Error handling & reproducibility
- Unreadable or corrupt image: QualityReport `status=ERROR` with a reason, DiagnosisResult `null`, CaseRecord `unassessable`. Counted and reported, never dropped silently.
- Inputs are validated: label set, count assertions, `CLASSES` order shared through `labels.py`, and schema-validated output records.
- Determinism: seeds for Python, numpy and torch. We save the config, `pip freeze`, a code-zip hash and the checkpoint sha256 into each run. `cudnn.benchmark` stays on (speed over bitwise determinism, disclosed).
- `data/raw` is read-only by convention. Scripts write only under `data/splits`, `runs/`, `outputs/` and `reports/`. Secrets are never written to disk outside the git-ignored config.

## 13. Day 1 timeline (hard deadline 20:00, target submit 19:00)
| Time | Track A: Kaggle/model | Track B: local |
|---|---|---|
| 15:30–16:00 | Kaggle notebook, attach public dataset, GPU+Internet | Copy data, skeleton, `01_audit_data.py` |
| 16:00–16:20 | Upload CSVs + code, MD5 check, smoke test, **launch B0** | Quality agent `quality.py` |
| 16:20–17:15 | B0 trains → val inference. If done by 17:00, launch ConvNeXt-T | Calibrate on train, montages, synthetic test, **freeze thresholds**, run on val |
| 17:15–17:45 | Download outputs | Orchestrate → `agent_outputs.jsonl` |
| 17:45–18:30 | — | Evaluate, figures, `day1_summary.md` |
| 18:30–19:00 | — | Payload adapter, dry run, review, **submit** |
| 19:00–20:00 | Buffer / ConvNeXt result as an addendum | Buffer |

**Go/no-go gates:**
- 16:30: B0 training is not running → switch to Colab.
- 17:30: no trained model → frozen-feature fallback (§15).
- 19:15: not submitted → submit whatever metrics exist.

## 14. Level 2 roadmap (ranked by ROI)
1. **Triage policy in the orchestrator:**
   - RE-IMAGE if quality FAIL.
   - REFER if P(high-risk group) ≥ τ_risk, or the diagnosis is uncertain (margin < τ_u), or quality is WARN with a borderline high-risk probability.
   - Otherwise AUTO TRIAGE.
   - τ values are **chosen on val with lesion-grouped cross-fitting to meet a team-declared target** (e.g. high-risk sensitivity). That target is a prototype design choice, not a clinical standard. Report the referral rate vs sensitivity trade-off curve.
2. Temperature scaling, fit via lesion-grouped 2-fold cross-fitting on val (or on a train holdout), so confidence-based routing is meaningful.
3. Stronger model: ConvNeXt-T/EfficientNet-B3 at 320–384 px, TTA, and a 2–3 model ensemble. If organizers confirm a separate L2 test set, retrain on train+val with lesion-grouped CV.
4. Explanations: Grad-CAM overlay from the Diagnosis Agent, plus the quality agent's reasons in plain-language decision rationales.
5. Metadata fusion (age/sex/site), only if organizers allow it.
6. Minimal Streamlit demo on the local RTX 3060 for the panel (upload image → three-agent trace → decision). Only once 1–4 are done.

## 15. Risks & fallbacks
| Risk | Mitigation / fallback |
|---|---|
| Kaggle GPU quota, verification or Internet blocked | Colab T4 using the same scripts. Last resort: **frozen-feature baseline**: pip install CPU torchvision+timm in a local venv, extract B0 pooled features on CPU (~minutes for 9.8k images), multinomial logistic regression with class weights. A valid, honest baseline |
| Public Kaggle images ≠ organizer images | MD5 gate catches it, then upload the organizer images |
| Dataloader-bound slow training | 256 px pre-resize cache. Cut epochs before launch based on the smoke-test timing |
| Python 3.14 wheel gaps locally | Quality agent uses only numpy/scipy/PIL, which are already installed |
| Laplacian blur confounded by lesion texture | Percentile calibration + montage review. Documented as a known limitation |
| lesion_id leakage inflates val | Report the lesion-disjoint subset alongside, with CIs |
| API details arrive late or the schema differs | `payload.json` ready by 18:30. Adapter is a single mapping function |
| Overfitting to val via repeated tweaking | Fixed recipe, frozen thresholds, pre-declared primary model, disclosed deviations |

## Verification (end to end)
1. `01_audit_data.py` asserts 7,815 / 2,000, 7 classes, 0 unreadable (or lists them).
2. Kaggle MD5 cell reports 9,815/9,815 matches.
3. Smoke test: loss falls within the epoch, no OOM.
4. `07_orchestrate.py` validates 2,000 CaseRecords against the schemas, and the class order matches `labels.py`.
5. `08_evaluate.py` sanity checks: confusion-matrix total = 2,000, per-class support matches the audit, and macro F1 is well above the majority-class baseline (the trivial "all nv" macro F1 is computed and printed alongside).
6. Synthetic test: blur metric is monotonic in σ, and FAIL fires on σ≥3 and gamma extremes.
7. `09_submit.py --dry-run` payload is reviewed by a human before the live call. The response is saved.
