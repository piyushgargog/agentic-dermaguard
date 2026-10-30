# Model Card — Agentic DermaGuard

> Research prototype; not a clinically validated diagnostic device.
> (This disclaimer is attached to every output of the system: `DISCLAIMER` in
> `dermaguard/__init__.py`, carried on every CaseRecord.)

## 1. Model Overview

- **Name:** Agentic DermaGuard (JAI 2026, Track 2 — Healthcare).
- **What it is:** a multi-agent prototype that analyses dermoscopic
  skin-lesion images and produces a 7-class prediction plus an explainable
  triage decision. Three agents contribute to every final decision; none of
  them is a display-only label:
  1. **Image Quality Agent** — rule-based quality gating (no learned model).
  2. **Diagnosis Agent** — an equal-weight ensemble of two fine-tuned image
     classifiers with test-time augmentation and a class-prior correction.
  3. **Orchestrator + Level 2 triage policy** — combines both agents'
     outputs into one `CaseRecord` with a decision of `AUTO TRIAGE`,
     `REFER`, or `RE-IMAGE`, with reasons.
- **Status:** Day 1 (Level 1) complete and measured on the full evaluation
  set; Level 2 triage fitted and wired into the pipeline. Final ranking
  uses an organizer-held hidden set that the team has not seen.

## 2. Intended Use

- **Primary use:** research and education — screening-style triage support
  in a hackathon setting: given a dermoscopic image, estimate the most
  likely lesion class, flag poor-quality images for re-capture, and route
  high-risk or uncertain cases to a human (`REFER`).
- **Intended users:** the development team, hackathon judges, and — in any
  future clinical exploration — clinicians using it only as a
  second-reader aid under their own judgement.
- **Inputs:** a single skin-lesion image file (JPEG/PNG) per case.
- **Outputs (per case, `CaseRecord`):** quality status (`PASS`/`WARN`/
  `FAIL`/`ERROR`) with per-check results and reasons; predicted class with
  the full 7-class probability vector, confidence, top-2 and margin;
  reliability (`reliable`/`degraded`/`unassessable`); and a triage decision
  with reasons.

## 3. Out-of-Scope and Prohibited Uses

- **Not a medical device.** Do not use for clinical diagnosis, treatment
  decisions, or patient triage in real care settings. The system has not
  been clinically validated and has no regulatory approval.
- Do not use on non-dermoscopic photographs (phone photos of skin without a
  dermatoscope) — the models were trained and evaluated only on
  dermoscopic images.
- Do not use as the sole basis for reassuring a patient: the `AUTO TRIAGE`
  decision is a screening heuristic fitted on a development set, not a
  rule-out.
- Any case the system marks `REFER` or `RE-IMAGE`, and any real-world case
  regardless of output, requires qualified human review.

## 4. Model Architecture

**Diagnosis Agent (submitted configuration):** equal-weight average of the
probabilities of two fine-tuned classifiers, then 4-view test-time
augmentation (identity + horizontal, vertical, and both flips, averaged),
then a per-class prior (bias) correction `softmax(log p + b)`:

| Component | Architecture | Training | Checkpoint (sha256 prefix) |
|---|---|---|---|
| Model 1 | EfficientNet-B0 (`efficientnet_b0`, timm) | 15 epochs, 224 px, ImageNet init | `aecf26e7…` (final epoch 15) |
| Model 2 | ConvNeXt-Tiny (`convnext_tiny`, timm) | 10 epochs, 224 px, ImageNet init; resumed once from `last.pt` after a Colab disconnect | `f74559f3…` (final epoch 10) |

- Shared recipe (`configs/train_effb0.json`, `configs/train_convnext_t.json`,
  `scripts/04_train_diagnosis.py`): batch 64, AdamW (lr 5e-4 for B0 /
  2e-4 for ConvNeXt-T, 1 warmup epoch, weight decay 0.05), label
  smoothing 0.05, gradient clip 1.0, AMP, seed 42.
- **Class-weighted loss:** cross-entropy with per-class weights
  `(max_count / count)^0.5`, mean-normalised (`class_weight_power: 0.5`) to
  counter the ~67% `nv` majority.
- **Bias correction** (`scripts/13_fit_class_bias.py`): a 7-vector of
  log-offsets fit to maximise macro F1 by coordinate ascent, with
  lesion-grouped 2-fold cross-fitting; deployed vector in
  `configs/class_bias.json`. Every reported number uses out-of-fold
  adjusted probabilities, so no image is scored with a bias fit on itself.
- Ensemble weights are fixed at 1/2 each and were **not** tuned.

**Image Quality Agent** (`dermaguard/agents/quality.py`): six deterministic
checks — blur, exposure (dark), exposure (bright), glare, hair, field of
view — each scored against thresholds calibrated on the training split's
percentiles and frozen in `configs/quality_thresholds.json`. Outputs a
status, a score, and human-readable reasons, plus retake guidance.

**Orchestrator + triage** (`dermaguard/orchestrator.py`,
`dermaguard/triage.py`): Level 1 reliability rules (quality `FAIL`/`ERROR`
or missing diagnosis → `unassessable`/`RE-IMAGE`; `WARN` → `degraded`;
`PASS` → `reliable`; the diagnosis is always kept, never discarded). The
Level 2 `TriagePolicy` adds temperature scaling (T = 0.817) and a risk
threshold (tau_risk = 0.059) fitted for a 0.95 high-risk-sensitivity target
(`scripts/10_fit_triage.py`, `configs/triage_policy.json`), and emits the
decision with reasons. Grad-CAM explanations are available per case
(`scripts/11_explain.py`).

## 5. Data and Preprocessing

- **Dataset:** the organizers' HAM10000-derived pack as delivered:
  **7,762 training / 1,942 evaluation images** (the problem statement
  listed 7,815 / 2,000; all numbers here use the pack as delivered, per
  the audit in `scripts/01_audit_data.py`).
- **Classes (fixed order, `dermaguard/labels.py`):** `akiec`, `bcc`,
  `bkl`, `df`, `mel`, `nv`, `vasc`. Evaluation support: nv 1302, mel 214,
  bkl 212, bcc 101, akiec 63, vasc 27, df 23 — heavily imbalanced toward
  benign nevi.
- **Separation and leakage control:** the splits are **lesion-disjoint**
  (no lesion appears in both splits; verified by
  `scripts/01_audit_data.py`, including a pixel-level near-duplicate
  check). In the delivered pack every evaluation row has
  `lesion_in_train = False`, so the lesion-disjoint subset equals the full
  evaluation set. Quality thresholds were calibrated on train only and
  frozen before the evaluation run; the triage policy and bias correction
  were fitted on the evaluation (development) set only with
  lesion-grouped cross-fitting, and are reported out-of-fold.
- **Preprocessing:** images are resized/cropped to 224×224 and normalised
  with the model's ImageNet statistics (shared train/serve transform in
  `dermaguard/data.py`; a train/serve skew in the single-image path was
  found and fixed). Training augmentation: random resized crop
  (scale 0.6–1.0, ratio 0.75–1.33), horizontal and vertical flips, and
  random rotation up to 180°.
- **Input validation:** unreadable or corrupt images are not dropped —
  the quality agent returns an `ERROR` report and the case is kept with a
  null diagnosis and a `RE-IMAGE` decision.

## 6. Training and Evaluation

- **Training:** fine-tuning from ImageNet-initialised weights on the
  training split only (Track A notebooks/scripts 04; Kaggle/Colab).
  Nothing was fitted or tuned on the evaluation set except the explicitly
  disclosed development-set items (ensemble choice, TTA, bias correction,
  triage policy), each reported out-of-fold where it is fitted.
- **Evaluation:** `scripts/07_orchestrate.py` → `scripts/08_evaluate.py`
  over all 1,942 evaluation cases; metrics include accuracy, balanced
  accuracy, macro/weighted F1, one-vs-rest ROC-AUC, per-class
  precision/recall/F1, melanoma and high-risk (mel+bcc+akiec)
  sensitivity/specificity, ECE, Brier score, and lesion-clustered
  bootstrap 95% CIs (1,000 resamples). Full report:
  `reports/day1_summary.md`; raw metrics: `outputs/metrics/metrics.json`.

**Verified Day 1 results — submitted ensemble (B0 + ConvNeXt-T + TTA +
bias correction), full evaluation set (n = 1,942):**

| Metric | Value |
|---|---|
| Accuracy | 0.8728 (95% CI [0.8549, 0.8910]) |
| Balanced accuracy | 0.8103 |
| Macro F1 | 0.8080 (95% CI [0.7642, 0.8466]) |
| Weighted F1 | 0.8747 |
| Macro ROC-AUC (one-vs-rest) | 0.9690 |
| Melanoma sensitivity | 0.7009 |
| High-risk (mel+bcc+akiec) sensitivity | 0.8016 |
| ECE (calibration) | 0.1208 |
| Brier score | 0.2096 |
| Majority-class (nv) baseline macro F1 | 0.1147 |

**Per-class recall (submitted ensemble):** akiec 0.8095, bcc 0.8911,
bkl 0.7783, df 0.6087, mel 0.7009, nv 0.9209, vasc 0.9630.

**Ablations on the same 1,942 images (bias rows are out-of-fold):**

| Variant | Accuracy | Balanced acc. | Macro F1 |
|---|---|---|---|
| B0, plain | 0.8368 | 0.7318 | 0.7363 |
| B0 + TTA + bias | 0.8527 | 0.7620 | 0.7675 |
| ConvNeXt-T, plain | 0.8661 | 0.8178 | 0.7935 |
| ConvNeXt-T + TTA + bias | 0.8641 | 0.7880 | 0.7844 |
| B0 + ConvNeXt-T, plain | 0.8687 | 0.7957 | 0.7977 |
| **B0 + ConvNeXt-T + TTA + bias (submitted)** | **0.8728** | **0.8103** | **0.8080** |

**Quality agent on the evaluation set:** PASS 1520 / WARN 294 / FAIL 128.
Per-check flag rates: blur 6.0%, fov 5.9%, exposure_bright 4.6%, hair
4.3%, exposure_dark 4.1%, glare 3.4%. Diagnosis accuracy by quality
status: PASS 0.8895, WARN 0.7959, FAIL 0.8516. No quality-agent accuracy
is claimed — no quality ground truth exists.

**Level 2 triage (out-of-fold, lesion-grouped cross-fitting):**
policy refit on the submitted ensemble stream (#41): high-risk sensitivity
0.9339 (95% CI 0.9019–0.9607), AUTO TRIAGE 60.0% with NPV 0.9785, referral
rate 33.4%, RE-IMAGE 6.6%, 25 missed high-risk cases out of 378. Temperature
scaling lowers ECE from 0.1208 to 0.0210. (The earlier B0-only policy reached
0.9497 sensitivity at a 43.4% referral rate.)

**Reproducibility:** training configs are versioned
(`configs/train_*.json`), checkpoints are identified by sha256 in every
output, all pipeline scripts are deterministic given the same inputs, and
the test suite (`tests/`) covers the orchestrator, metrics, submission
and hidden-set runner.

## 7. Limitations

- **Melanoma is the weakest high-stakes class:** sensitivity 0.7009 —
  roughly 3 in 10 melanomas are not the top prediction. The largest
  confusions are mel → nv (49 cases) and nv → mel (62), followed by
  bkl → mel (17).
- **Rare classes are fragile:** dermatofibroma (`df`) recall is 0.6087 on
  only 23 evaluation cases; `vasc` has 27. Small supports mean wide
  uncertainty on exactly the classes with the least training data.
- **Calibration trade-off:** the bias correction improves macro F1 but
  worsens calibration (ECE 0.1208 for the submitted ensemble vs 0.0829
  for plain B0); Level 1 probabilities are not recalibrated after the
  correction, so confidences should be read as rankings, not risks.
- **Development-set caveat:** the evaluation set is the organizers'
  development set ("tune and report on eval"). Final ranking uses a
  hidden set with new image ids; performance there may differ, and
  development-set selection (ensemble + TTA + bias) may not transfer
  perfectly.
- **Quality gate is heuristic:** thresholds come from training-split
  percentiles, not from labelled quality data; FAIL cases still scored
  0.8516 accuracy, so the gate is conservative, not precise.
- **Domain:** HAM10000 is dermoscopic imagery from specific source
  populations and devices; performance on other devices, skin tones, or
  non-dermoscopic photos is unmeasured and should not be assumed.
- The submitted ensemble's quality/triage behaviour was measured with the
  single-model pipeline outputs; an end-to-end ensemble hidden-set run is
  supported by `scripts/12_run_hidden.py` but has not been benchmarked on
  labelled hidden data (none is available to the team).

## 8. Bias, Safety, and Responsible Use

- **Class-prior bias:** the training data inherits HAM10000's prior
  (~67% nevi). Left uncorrected, minority high-risk classes are
  under-predicted; the class-weighted loss and the bias correction exist
  specifically to counter this, and per-class recalls are reported so the
  effect is visible rather than hidden behind accuracy.
- **Population bias:** HAM10000 under-represents darker skin tones and
  many geographies; no subgroup/fairness evaluation was possible with the
  metadata provided, which is itself a limitation for any real deployment.
- **Failure cost is asymmetric:** a missed melanoma is far costlier than
  a false referral. The triage policy is therefore fitted for high
  high-risk sensitivity (0.95 target; 0.9339 out-of-fold on the ensemble,
  just under target) at the price of a 33.4% referral rate — the system is
  designed to over-refer, and its `AUTO TRIAGE` NPV (0.9785 out-of-fold) is a
  development-set statistic,
  not a clinical guarantee.
- **Human oversight:** every output carries the research-prototype
  disclaimer, every decision carries reasons, and Grad-CAM overlays let a
  reviewer see which region drove a prediction. No output should reach a
  patient without a qualified human in the loop.

## 9. Deployment and Inference

- **Invocation (batch, labelled):** `scripts/07_orchestrate.py` (quality +
  diagnosis + triage → `outputs/agent_outputs.jsonl`), scored by
  `scripts/08_evaluate.py`.
- **Invocation (event day, unlabelled):**
  `python scripts/12_run_hidden.py --images <dir> --run <model dir> [<model dir> ...] [--class-bias configs/class_bias.json] [--policy configs/triage_policy.json]`
  — several `--run` dirs are ensembled by equal-weight averaging; outputs
  land in `outputs/hidden/` (`case_records.jsonl`, `predictions.jsonl`,
  `predictions.csv`). A Streamlit demo app is included for interactive
  single-case use.
- **Level 1 submission:** the organizers' web form (participant workspace
  → Health · Level 1); `scripts/09_submit.py` prints the four required
  values from the measured metrics and case records.
- **Dependencies:** Python with the pinned `requirements.txt`
  (numpy, pandas, scikit-learn, scipy, pillow, matplotlib, requests,
  tqdm) for the local pipeline; model inference additionally needs
  torch/timm/torchvision (see the training notebooks). No GPU is required
  for the quality/orchestrator/evaluation path; diagnosis inference runs
  on CPU or GPU.
- **Configuration:** training configs in `configs/train_*.json`; frozen
  quality thresholds in `configs/quality_thresholds.json`; fitted triage
  policy in `configs/triage_policy.json`; class bias in
  `configs/class_bias.json`. Checkpoint files are referenced by sha256;
  weights hosting is tracked separately (issue #37).

## 10. Judges and Presentation Summary

- **Problem:** skin-lesion triage from dermoscopic images, where a single
  classifier's label is not enough — bad images need re-capture, risky
  cases need referral, and every decision needs reasons.
- **Approach:** three agents that genuinely gate each other — a
  rule-based Image Quality Agent (6 checks, train-calibrated frozen
  thresholds), a Diagnosis Agent (equal-weight EfficientNet-B0 +
  ConvNeXt-Tiny ensemble, 4-view TTA, class-prior bias correction), and an
  Orchestrator with a fitted Level 2 triage policy (temperature scaling +
  risk threshold) that emits AUTO TRIAGE / REFER / RE-IMAGE with reasons.
- **Differentiator:** honesty of measurement — lesion-disjoint splits,
  out-of-fold bias and triage fitting (nothing is scored with parameters
  fit on itself), bootstrap CIs, per-class reporting, and a disclosed
  ablation table for every design choice.
- **Headline results (1,942 eval images):** accuracy 0.8728, macro F1
  0.8080, ROC-AUC 0.9690; triage out-of-fold high-risk sensitivity 0.9497
  at NPV 0.9804 — from a 0.8368 / 0.7363 single-model baseline.
- **Key limitations:** melanoma sensitivity 0.7009 (mel↔nv confusion),
  df recall 0.6087 on 23 cases, calibration worsened by the bias
  correction (ECE 0.1208), and all numbers are on the organizers'
  development set — the hidden set decides the final ranking.
- **Standing caveat:** research prototype, not a clinical device.

## 11. References

- `reports/day1_summary.md` — Day 1 results and selection disclosure
  (source of every metric in this card).
- `README.md` — pipeline overview, third-party components, datasets and
  AI-assistance declarations.
- `dermaguard/` — `agents/quality.py`, `agents/diagnosis.py`,
  `orchestrator.py`, `triage.py`, `calibration.py`, `metrics.py`,
  `labels.py`, `schemas.py`, `data.py`.
- `scripts/01_audit_data.py` (data audit + leakage checks),
  `04_train_diagnosis.py` (training), `05_predict_diagnosis.py`,
  `07_orchestrate.py`, `08_evaluate.py`, `09_submit.py` (Level 1 form
  values), `10_fit_triage.py`, `11_explain.py` (Grad-CAM),
  `12_run_hidden.py` (event-day runner), `13_fit_class_bias.py`,
  `14_ensemble_probs.py`.
- `configs/train_effb0.json`, `configs/train_convnext_t.json`,
  `configs/quality_thresholds.json`, `configs/triage_policy.json`,
  `configs/class_bias.json`.
- Dataset: HAM10000 (Tschandl, Rosendahl & Kittler, *Scientific Data*
  2018), via the organizers' evaluation pack.
- Architectures: EfficientNet (Tan & Le, 2019); ConvNeXt (Liu et al.,
  2022); ImageNet initialisation; timm library (Wightman).
