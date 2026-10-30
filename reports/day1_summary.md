# Agentic DermaGuard - Day 1 summary

> Research prototype. Not a clinically validated diagnostic device.

- Model: efficientnet_b0+convnext_tiny+efficientnet_b3+tta+biascorr_oof (checkpoint sha256: ab5868acf18a32b97087166ff36980433863dd90a5d15185ecd647f5169e195b)
- Validation cases: 1942 (1942 with a diagnosis, 0 without)
- Quality: FAIL 128, PASS 1520, WARN 294
- Reliability: degraded 294, reliable 1520, unassessable 128

## Model and selection disclosure

**Submitted Diagnosis Agent:** equal-weight average of three fine-tuned models, test-time augmentation (4 flips), then a per-class prior (bias) correction.

| Component | Recipe | Shipped checkpoint |
|---|---|---|
| EfficientNet-B0 (`configs/train_effb0.json`) | 15 epochs, 224 px, ImageNet init | final epoch 15, sha256 `aecf26e7...` |
| ConvNeXt-T (`configs/train_convnext_t.json`) | 10 epochs (lowered from 15 **before** launch for time), 224 px; resumed once from `last.pt` after a Colab disconnect | final epoch 10, sha256 `f74559f3...` |
| EfficientNet-B3 (`configs/train_effb3.json`) | 15 epochs, 300 px (cache 343 px short side), ImageNet init | final epoch 15, sha256 `9bc2d0fc...` |

What was chosen using the eval set (the organizers' development set, "tune and report on eval"):
- Ensembling the models and adding TTA. Ensemble weights are fixed at equal shares and were not tuned.
- The class-bias correction (`scripts/13_fit_class_bias.py`), fit by lesion-grouped 2-fold cross-fitting. **Every number in this report uses out-of-fold adjusted probabilities**, so no image is scored with a bias fit on itself.

Measured on the same 1,942 eval images (bias rows are out-of-fold):

| Variant | Accuracy | Balanced acc. | Macro F1 |
|---|---|---|---|
| B0, plain | 0.8368 | 0.7318 | 0.7363 |
| ConvNeXt-T, plain | 0.8661 | 0.8178 | 0.7935 |
| B3, plain | 0.8507 | 0.7594 | 0.7654 |
| B0 + ConvNeXt-T + TTA + bias (first Level 1 version) | 0.8728 | 0.8103 | 0.8080 |
| B0 + ConvNeXt-T + B3, plain | 0.8738 | 0.8056 | 0.8111 |
| B0 + ConvNeXt-T + B3 + TTA | 0.8774 | 0.8063 | 0.8141 |
| **B0 + ConvNeXt-T + B3 + TTA + bias (submitted)** | **0.8852** | **0.8477** | **0.8471** |

Tried and not adopted (measured, out-of-fold where applicable): stacking with logistic regression (no gain), 8-view rotation TTA (no gain on the ensemble), one-parameter logit adjustment (no gain).
The bias correction lowers calibration quality (raw ECE 0.136 below); the Level 2 triage applies temperature scaling, which brings ECE to 0.035 out-of-fold. The organizer pack has 7,762 train / 1,942 eval images (the problem statement listed 7,815 / 2,000); all numbers use the pack as delivered.

## Diagnosis metrics (full validation set)

| Metric | Value |
|---|---|
| Accuracy | 0.8852 |
| Balanced accuracy | 0.8477 |
| Macro F1 | 0.8471 |
| Weighted F1 | 0.8877 |
| Macro ROC-AUC (one-vs-rest) | 0.9782 |
| Melanoma sensitivity | 0.7617 |
| High-risk (mel+bcc+akiec) sensitivity | 0.8439 |
| ECE (calibration) | 0.1363 |
| Brier score | 0.1953 |
| Accuracy 95% CI (lesion-clustered bootstrap) | [0.8678, 0.9025] |
| Macro F1 95% CI (lesion-clustered bootstrap) | [0.8119, 0.8756] |
| Majority-class baseline (nv) macro F1 | 0.1147 |

## Per-class (full validation set)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| akiec | 0.7857 | 0.8730 | 0.8271 | 63 |
| bcc | 0.9255 | 0.8614 | 0.8923 | 101 |
| bkl | 0.7980 | 0.7642 | 0.7807 | 212 |
| df | 0.8571 | 0.7826 | 0.8182 | 23 |
| mel | 0.6318 | 0.7617 | 0.6907 | 214 |
| nv | 0.9512 | 0.9278 | 0.9393 | 1302 |
| vasc | 1.0000 | 0.9630 | 0.9811 | 27 |

## Lesion-disjoint subset (lesion_id not in train)

n = 1942: accuracy 0.8852, balanced accuracy 0.8477, macro F1 0.8471.

## Headline: full val vs lesion-disjoint

| Metric | Full val | Lesion-disjoint |
|---|---|---|
| n | 1942 | 1942 |
| Accuracy | 0.8852 | 0.8852 |
| Balanced accuracy | 0.8477 | 0.8477 |
| Macro F1 | 0.8471 | 0.8471 |
| Melanoma sensitivity | 0.7617 | 0.7617 |

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 55 | 1 | 4 | 0 | 3 | 0 | 0 |
| bcc | 4 | 87 | 5 | 0 | 2 | 3 | 0 |
| bkl | 8 | 2 | 162 | 2 | 22 | 16 | 0 |
| df | 0 | 0 | 0 | 18 | 4 | 1 | 0 |
| mel | 2 | 2 | 5 | 0 | 163 | 42 | 0 |
| nv | 1 | 2 | 27 | 1 | 63 | 1208 | 0 |
| vasc | 0 | 0 | 0 | 0 | 1 | 0 | 26 |

## Quality agent - flag rates per check

| Check | n | Warn rate | Fail rate | Flagged rate |
|---|---|---|---|---|
| blur | 1942 | 0.046 | 0.014 | 0.060 |
| exposure_bright | 1942 | 0.036 | 0.010 | 0.046 |
| exposure_dark | 1942 | 0.026 | 0.015 | 0.041 |
| fov | 1942 | 0.042 | 0.018 | 0.059 |
| glare | 1942 | 0.024 | 0.010 | 0.034 |
| hair | 1942 | 0.033 | 0.010 | 0.043 |

Flag rate by true class (status != PASS): akiec 0.222, bcc 0.277, bkl 0.217, df 0.130, mel 0.341, nv 0.193, vasc 0.259

## Diagnosis accuracy by quality status (agent agreement)

| Quality status | n | Accuracy | Macro F1 | Mean confidence |
|---|---|---|---|---|
| PASS | 1520 | 0.8993 | 0.8551 | 0.7597 |
| WARN | 294 | 0.8197 | 0.7787 | 0.7154 |
| FAIL | 128 | 0.8672 | 0.7565 | 0.7085 |

## Level 2 triage

- Out-of-fold (scripts/10, lesion-grouped cross-fitting): AUTO TRIAGE NPV 0.9785, high-risk sensitivity 0.9339, referral rate 0.334, missed high-risk 25

## Quality agent

Quality results are descriptive only (counts and flag rates above, diagnosis metrics by quality status in metrics.json). No quality-agent accuracy is claimed, because no quality ground truth exists.

## Limitations

- Validation is a development set; the final ranking uses a hidden set with new image ids.
- Splits are lesion-disjoint by design; the lesion-disjoint subset above is the stricter read.
- This is a research prototype, not a clinically validated diagnostic device.
