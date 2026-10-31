# Parameters: every number the system uses, and where it comes from

Evaluation feedback asked for attention to **parameters and features**. This file lists every
parameter, its value, its **source**, and the file it lives in. Sources:

- **Train-fit:** estimated from the 7,762 training images only.
- **OOF-fit:** fit on eval with lesion-grouped 2-fold cross-fitting. The reported metrics are out-of-fold, and the deployed value is refit on all of eval.
- **Declared:** a team design choice (a target), stated up front, not tuned to a metric.
- **Design constant:** a definition fixed by hand, checked by montage review and the synthetic test, not fit.
- **Convention:** a standard value from the library or literature.

Values below are copied from the config files on `main` at the Day 1 → Day 2 transition.

## A1 Image Quality Agent (`dermaguard/agents/quality.py`, `configs/quality_thresholds.json`)

| Parameter | Value | Source | Meaning |
|---|---|---|---|
| Working size | 600 × 450 | Design constant (`io.WORK_SIZE`) | Every metric is computed at the native HAM10000 size |
| Vignette cut-off | max RGB < 20/255 | Design constant (`io.VIGNETTE_MAX`) | Pixels counted as the black dermoscope ring |
| Dark / bright L* | < 5 / > 95 | Design constant | Crushed / clipped pixels |
| Glare pixel | HSV V > 0.94, S < 0.12, white top-hat (15 px) > 0.10 | Design constant | Bright, colourless, locally brighter (fixed after the montage showed pale skin) |
| Hair pixel | black-hat (15 px) > 0.10 | Design constant | Thin dark structures (DullRazor-style) |
| WARN threshold, each check | 5th / 95th train percentile | **Train-fit** | blur ≤ 22.75 · mean L* ≤ 52.36 · clipped ≥ 0.0101% · glare ≥ 0.0034% · hair ≥ 8.15% · FOV ≤ 99.78% |
| FAIL threshold, each check | 1st / 99th train percentile | **Train-fit** | blur ≤ 15.59 · mean L* ≤ 47.77 · clipped ≥ 0.542% · glare ≥ 0.0655% · hair ≥ 16.22% · FOV ≤ 94.21% |
| Tie rule | move a threshold that flags > 2× its target share to the first strictly worse value | Design rule | Prevents a tied value from flagging every image |

Frozen before any eval run. On eval: PASS 1,520 · WARN 294 · FAIL 128.

## A2 Diagnosis Agent (`configs/train_*.json`, `dermaguard/ensemble.py`, `configs/class_bias.json`)

Training (all models): AdamW, cosine schedule with 1 warm-up epoch, label smoothing 0.05,
class weights ∝ (n_max / n_c)^0.5 normalized to mean 1, gradient clip 1.0, fp16 AMP, seed 42,
**final epoch shipped** (no selection on eval). Augmentation: RandomResizedCrop (scale 0.6–1.0),
horizontal + vertical flips, rotation ±180°, mild colour jitter (brightness/contrast 0.2,
saturation 0.1, hue 0.02). All **Declared** before training. ImageNet init and normalization: **Convention**.

| Model | Input px | Batch | Epochs | LR | Weight decay | Drop path | EMA | Eval acc (plain) |
|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 224 | 64 | 15 | 5e-4 | 0.05 | 0 | — | 0.8368 |
| ConvNeXt-T | 224 | 64 | 10 (lowered before launch) | 2e-4 | 0.05 | 0.1 | — | 0.8661 |
| EfficientNet-B3 | 300 | 32 | 15 | 5e-4 | 0.05 | 0 | — | 0.8507 |
| EfficientNet-B4 | 380 | 16 | 12* | 4e-4 | 0.05 | 0.2 | 0.999 | 0.8584 (not adopted) |
| ConvNeXt-S | 288 | 32 | 12* | 1.5e-4 | 0.05 | 0.2 | 0.999 | 0.8584 (not adopted) |

\* set from smoke-test timing before launch.

B4 and ConvNeXt-S were tried as extra ensemble members (train only, out-of-fold with the class bias refit per variant) and
**not adopted**: 3 models + B4 gives accuracy 0.8769 / macro F1 0.8180, 3 + ConvNeXt-S 0.8852 / 0.8354, all five
0.8841 / 0.8224, against 0.8852 / 0.8471 for the shipped three.

| Parameter | Value | Source |
|---|---|---|
| Cache short side | 256 px (224 models), 343 px (B3) = max(256, size·256/224) | Design constant |
| Test-time augmentation | 4 views: identity, h-flip, v-flip, both | Declared (8-view was measured and not adopted) |
| Ensemble weights | equal (1/3 each) | Declared, not tuned |
| Class bias b (log-prior offsets) | akiec +1.1, bcc −0.3, bkl −0.5, df 0.0, mel −0.1, nv 0 (reference), vasc −3.0 | **OOF-fit** for macro F1 (grid −3…3, step 0.1). Every reported number uses the out-of-fold version |

Result: eval accuracy 0.8852, balanced accuracy 0.8477, macro F1 0.8471, macro AUC 0.9782.

## Triage policy (`dermaguard/triage.py`, `configs/triage_policy.json`)

| Parameter | Value | Source |
|---|---|---|
| High-risk group | mel, bcc, akiec | Declared (malignant / pre-malignant) |
| Target high-risk sensitivity | 0.95 | **Declared** (prototype choice, not a clinical standard) |
| Temperature T | 0.616 | **OOF-fit** (NLL); ECE 0.136 → 0.035 |
| Referral threshold τ_risk on calibrated P(high-risk) | 0.142 | **OOF-fit** to the target |
| WARN scale | 0.5 × τ_risk | Declared (be stricter on degraded images) |

Out-of-fold: sensitivity 0.958 (95% CI 0.930–0.980), AUTO TRIAGE 63.0%, NPV 0.987.

## A3 Lesion Analysis (`dermaguard/agents/lesion.py`, `configs/lesion_model.json`)

Segmentation: Otsu threshold on CIELAB L* inside the field of view; the largest component that is
not mostly on the image rim (a rejected rim component still flags `lesion_touches_border`).

| Parameter | Value | Source |
|---|---|---|
| Segmentation plausibility band | lesion area 1 %–80 % of the field of view, else no score | Design constant |
| Rim rule | a component whose perimeter is ≥ 50 % on the image rim is not taken as the lesion | Design constant |
| Features | asymmetry (centroid-centred flips about both principal axes), border irregularity, radial roughness, colour variation, number of colours, area fraction, eccentricity | Declared (ABCD rule) |
| Model | logistic regression on z-scored features, target high-risk (mel, bcc, akiec) | **Train-fit** (7,625 used, 137 skipped) |
| Coefficients | asymmetry +0.332, border −0.263, radial roughness +0.797, colour variation +0.645, n colours −0.151, area +0.168, eccentricity −0.403; intercept −1.641 | **Train-fit** |
| Suspicion levels | LOW < p50 0.143 ≤ MODERATE < p90 0.394 ≤ HIGH (percentiles of train scores) | **Train-fit** |
| Reliability flags | `lesion_touches_border`, hair/glare occlusion (from A1 FAIL), implausible segmentation → score withheld | Design rule |

Eval: AUC 0.781 on the 1,383 / 1,942 images it scored; the rest are flagged unreliable, and the
Safety agent treats that as a CAUTION, never as benign evidence. Border irregularity and radial
roughness are correlated, so their individual signs should not be read on their own; the sign
of asymmetry turned positive (as in the ABCD rule) once the asymmetry bug was fixed (#69).

## A4 Context (`dermaguard/agents/context.py`, `configs/context_prior.json`)

| Parameter | Value | Source |
|---|---|---|
| Prior | P(high-risk \| age band, site), Laplace-smoothed towards the marginal 0.194 | **Train-fit** (7,762 rows) |
| Smoothing α | 20 pseudo-cases | Declared |
| Age bands | 0–30, 30–45, 45–60, 60–75, 75+ | Declared |
| Fallback chain | (band, site) → band → site → marginal; missing fields are flagged, never imputed | Design rule |
| Levels | LOW < p50 0.1175 ≤ ELEVATED < p85 0.3865 ≤ HIGH | **Train-fit** |

Eval AUC 0.781.

## Evidence fusion (`dermaguard/evidence.py`, `configs/evidence.json`)

| Parameter | Value | Source |
|---|---|---|
| Source reliability r = 2·AUC − 1 | A2 0.9214, A3 0.5623, A4 0.5622 | **Eval-fit** (one number per source) |
| Conflict threshold τ_K | 0 (off) | **OOF-fit**: the target was already met, so K is reported as concordance, not used as a veto |

## A5 Safety Agent (`dermaguard/agents/safety.py`, `configs/safety_policy.json`)

| Parameter | Value | Source |
|---|---|---|
| Target AUTO TRIAGE accuracy | 0.97 | **Declared** |
| Model-disagreement veto | on | Design rule, no parameter |
| Conformal veto | on, α = 0.05, qhat 0.8114 (out-of-fold coverage 0.947, mean set size 1.22) | α **declared**, qhat **OOF-fit** |
| Low-confidence margin τ_margin | 0.0 (off) | **OOF-fit**: the other triggers met the target |
| Instability τ_flip | 1/6, stored 0.1667: the class switches under at least one of six perturbations (brightness ±8 %, contrast ±8 %, zoom ±8 %) | **Declared** (compared at 4 decimals since #90) |
| Epistemic MI τ_mi | 0 (off; reported) | **OOF-fit** missed the target out-of-fold (0.9685), so it is not used as a veto |
| Context margin | 0.5 × τ_risk | Declared |
| Degraded-borderline (CAUTION) | P(high-risk) ≥ 0.5 × threshold on WARN | Declared |

Out-of-fold, all six agents: incorrect AUTO TRIAGE 49 → 22, AUTO accuracy 0.961 → 0.981,
AUTO TRIAGE 1,244 → 1,155 (`reports/level2_ablation.md`).

## Audit chain (`dermaguard/audit.py`)
No tuned parameters. SHA-256 hash chain with GENESIS = 64 zeros; the system fingerprint covers the
checkpoints and the 8 decision configs listed in `DECISION_CONFIGS`.

## A6 Coordinator
No numeric parameters: it applies rules R1–R4 in order (`docs/LEVEL2_AGENTS.md`).
