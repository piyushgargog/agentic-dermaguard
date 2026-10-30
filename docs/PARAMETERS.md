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
| EfficientNet-B4 | 380 | 16 | 12* | 4e-4 | 0.05 | 0.2 | 0.999 | pending |
| ConvNeXt-S | 288 | 32 | 12* | 1.5e-4 | 0.05 | 0.2 | 0.999 | pending |

\* set from smoke-test timing before launch.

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

## A5 Safety Agent (`dermaguard/agents/safety.py`, `configs/safety_policy.json`)

| Parameter | Value | Source |
|---|---|---|
| Target AUTO TRIAGE accuracy | 0.97 | **Declared** |
| Model-disagreement veto | on | Design rule, no parameter (eval: AUTO cases with disagreement were 71% correct vs 96%) |
| Low-confidence margin τ_margin | 0.0 (off) | **OOF-fit**: disagreement alone met the target on all of eval |
| Context margin | 0.5 × τ_risk | Declared; refit once A4 lands |
| Degraded-borderline (CAUTION) | P(high-risk) ≥ 0.5 × threshold on WARN | Declared |

Out-of-fold: incorrect AUTO TRIAGE 49 → 30, AUTO accuracy 0.961 → 0.975.

## A3 Lesion Analysis / A4 Context (pending: #53, #54)
Their feature definitions, train-fit coefficients/priors and level cut-offs will be added here
when the agents land. The requirement: every number is train-fit or declared, never tuned on hidden data.

## A6 Coordinator
No numeric parameters: it applies rules R1–R4 in order (`docs/LEVEL2_AGENTS.md`).
