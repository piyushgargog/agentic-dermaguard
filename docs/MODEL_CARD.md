# Model Card: Agentic DermaGuard

> Research prototype; not a clinically validated diagnostic device.
> (This disclaimer is attached to every output of the system: `DISCLAIMER` in
> `dermaguard/__init__.py`, carried on every case record and shown on the dashboard.)

Every number in this card is copied from a committed report: `reports/day1_summary.md` (Level 1),
`reports/level2_ablation.md` (Level 2, out-of-fold) and `docs/PARAMETERS.md` (every parameter and
its source). Nothing here is recomputed by hand.

## 1. Model Overview

- **Name:** Agentic DermaGuard (JAI 2026, Track 2: Healthcare).
- **What it is:** a six-agent system that analyses one dermoscopic image (plus age, sex and
  anatomical site when available) and returns a 7-class prediction and exactly one disposition:
  `AUTO_TRIAGE`, `REFER` or `RE_IMAGE`, with the reasons, the deciding rule and the rejected
  alternatives.
  1. **A1 Image Quality**: rule-based quality gate, six checks with train-calibrated thresholds.
  2. **A2 Diagnosis**: equal-weight ensemble of EfficientNet-B0, ConvNeXt-T and EfficientNet-B3,
     4-view TTA, out-of-fold class-prior correction, temperature-calibrated risk, 95% conformal set,
     uncertainty decomposition and a perturbation stability probe.
  3. **A3 Lesion Analysis**: segmentation + ABCD features (asymmetry, border, colour, size),
     logistic suspicion score fit on train.
  4. **A4 Context**: smoothed prior P(high-risk | age band, site) fit on train; missing fields are
     flagged, never imputed.
  5. **A5 Safety**: reviews A1–A4 for conflicts and vetoes AUTO_TRIAGE with a written justification.
  6. **A6 Coordinator**: applies the documented rules R1–R4 and records which rule decided.
- **Accountability layer:** every decision is appended to a tamper-evident hash chain
  (`dermaguard/audit.py`) that binds the image bytes, metadata, full agent record, checkpoints and
  configs; the run's Merkle root is committed before upload.
- **Status (31 Oct 2026):** Level 1 submitted (eval accuracy 0.8852, macro F1 0.8471). Level 2 six-agent
  system complete, fitted out-of-fold on eval, dry-run end to end on 200 label-free images. The
  organizer-held hidden set (200 images, 10:00 AM 31 Oct) decides the ranking.

## 2. Intended Use

- **Primary use:** research and education: screening-style triage support in a hackathon setting.
  Given a dermoscopic image, estimate the most likely lesion class, ask for a better image when the
  photo cannot be trusted, and route high-risk or uncertain cases to a human (`REFER`).
- **Intended users:** the development team, hackathon judges, and (in any future clinical
  exploration) clinicians using it only as a second-reader aid under their own judgement.
- **Inputs:** one skin-lesion image (JPEG/PNG) per case; optional age, sex, anatomical site.
- **Outputs per case:** A1 status with per-check values; A2 class, 7-class probabilities, conformal
  set, uncertainty split, stability; A3 features, suspicion score and reliability flags; A4 context
  risk and missing fields; A5 triggers and justification; A6 decision, rule, rationale, rejected
  alternatives; Grad-CAM overlay (dashboard); audit entry hash.

## 3. Out-of-Scope and Prohibited Uses

- **Not a medical device.** Do not use for clinical diagnosis, treatment decisions, or patient
  triage in real care settings. The system has not been clinically validated and has no regulatory
  approval.
- Do not use on non-dermoscopic photographs (phone photos without a dermatoscope): the models were
  trained and evaluated only on dermoscopic images.
- Do not use `AUTO_TRIAGE` to reassure a patient. It is a screening heuristic fitted on a development
  set, not a rule-out.
- Any case marked `REFER` or `RE_IMAGE`, and any real-world case regardless of output, requires
  qualified human review.

## 4. Model Architecture

**A2 Diagnosis (submitted configuration):** equal-weight average of three fine-tuned classifiers,
4-view test-time augmentation (identity, horizontal, vertical, both flips), then a per-class prior
correction `softmax(log p + b)`:

| Component | Architecture | Training | Checkpoint (sha256 prefix) |
|---|---|---|---|
| Model 1 | EfficientNet-B0 (`efficientnet_b0`, timm) | 15 epochs, 224 px, batch 64, lr 5e-4 | `aecf26e7…` (final epoch 15) |
| Model 2 | ConvNeXt-Tiny (`convnext_tiny`, timm) | 10 epochs, 224 px, batch 64, lr 2e-4, drop path 0.1; resumed once after a Colab disconnect | `f74559f3…` (final epoch 10) |
| Model 3 | EfficientNet-B3 (`efficientnet_b3`, timm) | 15 epochs, 300 px (cache 343 px), batch 32, lr 5e-4 | `9bc2d0fc…` (final epoch 15) |

- Shared recipe (`scripts/04_train_diagnosis.py`): AdamW, cosine schedule with 1 warm-up epoch,
  weight decay 0.05, label smoothing 0.05, class weights `(n_max / n_c)^0.5`, gradient clip 1.0, AMP,
  seed 42, **final epoch shipped** (no checkpoint picking on eval).
- **Bias correction** (`scripts/13_fit_class_bias.py`): 7 log-offsets fit for macro F1 with
  lesion-grouped 2-fold cross-fitting; every reported number uses out-of-fold adjusted probabilities.
- **Calibrated risk** (`dermaguard/triage.py`): temperature T = 0.616 (ECE 0.136 → 0.035 out-of-fold);
  referral threshold τ_risk = 0.142 on P(mel + bcc + akiec), fit for a declared 0.95 high-risk
  sensitivity. By the Bayes decision rule this threshold implies a missed-cancer : unnecessary-referral
  cost ratio of (1 − τ)/τ ≈ 6.
- **Split conformal prediction** (`dermaguard/conformal.py`): α = 0.05, qhat 0.8114; out-of-fold
  coverage 0.947 with mean set size 1.22.
- **Uncertainty decomposition** (`dermaguard/uncertainty.py`): total = aleatoric + epistemic (mutual
  information across the three models). Epistemic MI detects errors with AUROC 0.849; reported, not
  used as a veto (its fitted threshold missed the target out-of-fold).
- **Stability probe** (`dermaguard/robustness.py`): six clinically neutral perturbations (brightness,
  contrast, zoom ±8 %); 162 eval cases (8.3 %) switch class under at least one, and only 54 % of
  those are correct versus 88.5 % overall.

**A1 Image Quality** (`dermaguard/agents/quality.py`): blur, exposure (dark), exposure (bright),
glare, hair and field of view, scored against train-percentile thresholds frozen in
`configs/quality_thresholds.json`; PASS / WARN / FAIL / ERROR with reasons and retake advice.

**A3 Lesion Analysis** (`dermaguard/agents/lesion.py`): Otsu segmentation on CIELAB L*; seven ABCD
features; logistic regression fit on train (7,625 images). Eval AUC 0.781 on the 1,383 / 1,942 images
it scores; the rest are flagged unreliable (lesion touches the border, occlusion, implausible
segmentation) and never count as benign evidence.

**A4 Context** (`dermaguard/agents/context.py`): Laplace-smoothed prior (α = 20) over 5 age bands ×
site, fit on train (7,762 rows), with a band → site → marginal fallback chain. Eval AUC 0.781.

**Evidence fusion** (`dermaguard/evidence.py`): Dempster–Shafer combination of A2, A3 and A4 with
reliability r = 2·AUC − 1 per source (A2 0.9214, A3 0.5623, A4 0.5622). The conflict K is reported as
an evidence-concordance score; its veto threshold fit to 0 (off).

**A5 Safety** (`dermaguard/agents/safety.py`, `configs/safety_policy.json`): VETO triggers
`model_disagreement`, `conformal_high_risk_not_excluded`, `unstable_prediction`,
`lesion_suspicion_vs_benign`, `context_risk_vs_benign` (and `low_confidence`, `epistemic_uncertainty`,
`evidence_conflict`, all fit to off); CAUTION triggers `degraded_image_borderline`,
`unreliable_lesion_evidence`. Thresholds are fit on eval with lesion-grouped cross-fitting to maximise
AUTO_TRIAGE subject to AUTO_TRIAGE accuracy ≥ 0.97 (declared).

**A6 Coordinator** (`dermaguard/agents/coordinator.py`): R1 quality FAIL/ERROR or no diagnosis →
RE_IMAGE; R2 safety veto → REFER; R3 calibrated P(high-risk) ≥ τ_risk (halved on WARN) → REFER;
R4 otherwise → AUTO_TRIAGE. The prediction is always A2's label, so accuracy and macro F1 are scored
on every case.

## 5. Data and Preprocessing

- **Dataset:** the organizers' HAM10000-derived pack as delivered: **7,762 training / 1,942
  evaluation images** (the problem statement listed 7,815 / 2,000; all numbers use the pack as
  delivered, per `scripts/01_audit_data.py`). The hidden set comes with age, sex and site metadata.
- **Classes (fixed order, `dermaguard/labels.py`):** `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.
  Evaluation support: nv 1302, mel 214, bkl 212, bcc 101, akiec 63, vasc 27, df 23.
- **Separation and leakage control:** the splits are lesion-disjoint (verified by
  `scripts/01_audit_data.py`, including a pixel-level near-duplicate check). Quality thresholds,
  the A3 model and the A4 prior are fit on **train only**. The bias, triage, conformal and safety
  parameters are fit on eval (the organizers' development set) with lesion-grouped cross-fitting
  and reported **out-of-fold**. Nothing is ever fit on hidden images.
- **Preprocessing:** each model sees the same cached short-side resize as in training
  (`dermaguard/data.py`; a train/serve skew in the single-image path was found and fixed), then its
  own resize and centre crop and ImageNet normalisation. Training augmentation: random resized crop
  (0.6–1.0), flips, rotation ±180°, mild colour jitter.
- **Input validation:** unreadable images are never dropped: A1 returns `ERROR` and the case gets
  `RE_IMAGE`. Hidden metadata is normalised (column aliases, M/F, ISIC site names, Excel BOM) with a
  printed coverage report.

## 6. Training and Evaluation

**Level 1, submitted ensemble (B0 + ConvNeXt-T + B3 + TTA + out-of-fold bias), all 1,942 eval images:**

| Metric | Value |
|---|---|
| Accuracy | 0.8852 (95% CI 0.8678–0.9025, lesion-clustered bootstrap) |
| Balanced accuracy | 0.8477 |
| Macro F1 | 0.8471 (95% CI 0.8119–0.8756) |
| Weighted F1 | 0.8877 |
| Macro ROC-AUC (one-vs-rest) | 0.9782 |
| Melanoma sensitivity | 0.7617 |
| High-risk (mel + bcc + akiec) sensitivity | 0.8439 |
| ECE / Brier | 0.1363 / 0.1953 |
| Majority-class (nv) baseline macro F1 | 0.1147 |

Per-class recall: akiec 0.8730, bcc 0.8614, bkl 0.7642, df 0.7826, mel 0.7617, nv 0.9278, vasc 0.9630.

**Ablation (same 1,942 images; bias rows out-of-fold):**

| Variant | Accuracy | Balanced acc. | Macro F1 |
|---|---|---|---|
| B0, plain | 0.8368 | 0.7318 | 0.7363 |
| ConvNeXt-T, plain | 0.8661 | 0.8178 | 0.7935 |
| B3, plain | 0.8507 | 0.7594 | 0.7654 |
| B0 + ConvNeXt-T + TTA + bias (first Level 1 version) | 0.8728 | 0.8103 | 0.8080 |
| B0 + ConvNeXt-T + B3, plain | 0.8738 | 0.8056 | 0.8111 |
| B0 + ConvNeXt-T + B3 + TTA | 0.8774 | 0.8063 | 0.8141 |
| **B0 + ConvNeXt-T + B3 + TTA + bias (submitted)** | **0.8852** | **0.8477** | **0.8471** |

Tried and not adopted: logistic-regression stacking, 8-view rotation TTA, one-parameter logit
adjustment (no gain), and two more ensemble members, EfficientNet-B4 (3 + B4: 0.8769 / 0.8180) and ConvNeXt-S
(3 + ConvNeXt-S: 0.8852 / 0.8354), both below the shipped 0.8852 / 0.8471 out-of-fold.
Metadata fusion into the 7-class prediction (train-fit multinomial prior over age band, sex and
site, weight and class bias chosen out-of-fold): nested OOF accuracy 0.8831 / macro F1 0.8446 versus
0.8852 / 0.8471 without it, so metadata is used only by A4 for triage, not for the prediction.

**Level 2, six agents, out-of-fold (lesion-grouped 2-fold, `reports/level2_ablation.md`):** the
prediction (and so accuracy / macro F1) is identical in every row; only the decision changes.

| Step | AUTO_TRIAGE | wrong AUTO | AUTO accuracy | REFER | RE_IMAGE |
|---|---|---|---|---|---|
| A1 + A2 + triage, no safety | 1244 | 49 | 0.9606 | 570 | 128 |
| + model disagreement | 1185 | 32 | 0.9730 | 629 | 128 |
| + conformal set (α 0.05) | 1181 | 32 | 0.9729 | 633 | 128 |
| + low confidence (fit) | 1178 | 30 | 0.9745 | 636 | 128 |
| + prediction instability (declared) | 1174 | 26 | 0.9779 | 640 | 128 |
| + A3 lesion analysis | 1165 | 25 | 0.9785 | 649 | 128 |
| **+ A4 context (final)** | **1155** | **22** | **0.9810** | **659** | **128** |

Triage alone (out-of-fold): high-risk sensitivity 0.958 (95% CI 0.930–0.980), AUTO_TRIAGE 63.0 %,
NPV 0.987. The end-to-end dry run on 200 label-free eval images is in
`reports/level2_dryrun_report.md`; it is optimistic because those images were used for fitting.

**Reproducibility:** configs are versioned; checkpoints and every decision config are identified by
sha256 in each hidden-run manifest and audit entry; the runner is deterministic (two runs give a
byte-identical `submission.csv`), and the runbook has a second operator reproduce the reference
sha256 on another machine before the hidden run; `tests/` covers every agent, the coordinator, the
hidden runner, the audit chain and the web app.

## 7. Limitations

- **Melanoma is the weakest high-stakes class:** sensitivity 0.7617; the largest confusions are
  nv → mel (63), mel → nv (42) and bkl → mel (22). The triage and safety layers exist because of
  this: no true high-risk case was auto-triaged in the 200-image dry run.
- **Rare classes are fragile:** df recall 0.7826 on 23 cases, vasc 0.9630 on 27; small supports mean
  wide uncertainty.
- **Calibration:** the bias correction worsens raw calibration (ECE 0.1363); the triage applies
  temperature scaling (ECE 0.035 out-of-fold), so read raw confidences as rankings.
- **Development-set caveat:** eval is the organizers' development set; every fitted parameter is
  reported out-of-fold, but the hidden set may still differ.
- **A3 / A4 are weak on their own** (AUC 0.781 each); they act only through conflict vetoes and the
  evidence-concordance score, never as a diagnosis.
- **Quality gate is heuristic:** thresholds come from train percentiles, not labelled quality data.
- **Domain:** HAM10000 dermoscopy from specific populations and devices; other devices, darker skin
  tones and non-dermoscopic photos are unmeasured.

## 8. Bias, Safety, and Responsible Use

- **Class-prior bias:** ~67 % nevi in training; class-weighted loss and the out-of-fold bias correction
  counter it, and per-class recalls are reported so the effect is visible.
- **Population bias:** HAM10000 under-represents darker skin tones; no subgroup evaluation was
  possible with the provided metadata.
- **Asymmetric failure cost:** the referral threshold implies a ~6 : 1 cost ratio for a missed
  cancer versus an unnecessary referral, and the safety layer trades 89 auto-triaged cases for 27 fewer
  wrong ones (49 → 22). The system is designed to over-refer.
- **Human oversight:** every output carries the disclaimer, the deciding rule and the rejected
  alternatives; Grad-CAM and the A3 features let a reviewer check the evidence; every decision is in a
  tamper-evident audit chain.
- **Privacy:** the web app keeps uploads only in memory and a temporary file; the audit chain stores
  hashes only (no pixels, no metadata values).

## 9. Deployment and Inference

- **Event day (unlabelled):** `docs/HIDDEN_RUNBOOK.md`.
  `python scripts/12_run_hidden.py --images <dir> --metadata <csv> --system --run runs/effb0_s42 runs/convnext_t_s42 runs/effb3_s42 --expected-count 200`
  writes `health_submission.csv` (`image_id,predicted_label,decision`, the organizers' format), `case_records.jsonl`, `audit_chain.jsonl`
  and `manifest.json` (checkpoint and config hashes, submission sha256, audit Merkle root), and
  validates the CSV. `scripts/20_verify_audit.py` re-verifies the chain before upload.
- **Clinician dashboard:** `uvicorn web.server:app`. Endpoints: `POST /api/analyze` (one case through all six
  agents, Grad-CAM, audit entry), `POST /api/run-summary` (accuracy, macro F1, confusion matrix,
  class-wise errors, AUTO correct / incorrect for a submission CSV), `GET /api/audit` (chain verification).
  CSP is self-only; no external resources. Docker: see `README.md`.
- **Hosted demo:** an AWS Ubuntu instance (`deploy/README.md`).
- **Configuration:** `configs/` holds every fitted or declared parameter; `docs/PARAMETERS.md`
  lists each with its value and source.

## 10. Judges and Presentation Summary

- **Problem:** a label is not enough for skin-cancer screening; bad images need re-capture, risky
  or uncertain cases need a human, and every decision needs reasons someone can check.
- **Approach:** six agents that gate each other (quality, a calibrated three-model ensemble, ABCD
  lesion analysis, metadata context, a safety reviewer, a rule-based coordinator), backed by a
  maths layer: conformal prediction, epistemic/aleatoric uncertainty, Dempster–Shafer evidence
  fusion, a Bayes-optimal referral threshold, a perturbation stability probe, and selective
  classification at a declared AUTO_TRIAGE accuracy.
- **Differentiators:** honest measurement (everything fit on eval is reported out-of-fold, with
  negative results kept), a tamper-evident audit chain for every decision, and a clinician dashboard
  that shows which agent decided and why the alternatives were rejected.
- **Headline results (1,942 eval images):** accuracy 0.8852, macro F1 0.8471, macro AUC 0.9782;
  out-of-fold, the six agents cut wrong AUTO_TRIAGE from 49 to 22 (AUTO accuracy 0.981).
- **Key limitations:** melanoma sensitivity 0.7617, small rare-class supports, development-set
  fitting; the hidden set decides.

## 11. What comes next


- **Event day:** run the hidden set exactly per the runbook (two operators, byte-identical CSVs),
  commit the manifest with the audit Merkle root, then upload.
- **Stronger diagnosis (#48):** EfficientNet-B4 and ConvNeXt-S with EMA on train only, evaluated
  out-of-fold before they can join the ensemble; final models on train + eval (allowed by the
  organizers) using the same recipe.
- **Dashboard:** batch intake and submission export (#83), referral capacity planner on the
  out-of-fold risk–coverage curve (#86), A3 segmentation outline (#75), printable reports (#85).
- **Beyond the hackathon:** subgroup evaluation by skin tone once suitable data exists, prospective
  validation with clinicians, and calibration monitoring on new devices.

## 12. References

- `reports/day1_summary.md`, `reports/level2_ablation.md`, `reports/level2_dryrun_report.md`,
  `docs/PARAMETERS.md`, `docs/LEVEL2_AGENTS.md`, `docs/HIDDEN_RUNBOOK.md`.
- Dataset: HAM10000 (Tschandl, Rosendahl & Kittler, *Scientific Data* 5, 180161, 2018).
- Architectures: EfficientNet (Tan & Le, 2019); ConvNeXt (Liu et al., 2022); timm (Wightman).
- Methods: temperature scaling (Guo et al., 2017); split conformal prediction (Vovk et al., 2005;
  Angelopoulos & Bates, 2021); uncertainty decomposition (Depeweg et al., 2018); deep ensembles
  (Lakshminarayanan et al., 2017); Dempster–Shafer theory (Shafer, 1976); selective classification
  (Geifman & El-Yaniv, 2017); Grad-CAM (Selvaraju et al., 2017).
