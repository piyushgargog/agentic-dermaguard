# Agentic DermaGuard - Day 1 summary

> Research prototype. Not a clinically validated diagnostic device.

- Model: efficientnet_b0+convnext_tiny+tta+biascorr_oof (checkpoint sha256: e4f9f1f0a16e3c804956246f7933675d4447e065e746be56add41d22926e51b0)
- Validation cases: 1942 (1942 with a diagnosis, 0 without)
- Quality: FAIL 128, PASS 1520, WARN 294
- Reliability: degraded 294, reliable 1520, unassessable 128

## Model and selection disclosure

**Submitted Diagnosis Agent:** equal-weight average of two fine-tuned models, test-time augmentation (4 flips), then a per-class prior (bias) correction.

| Component | Recipe | Shipped checkpoint |
|---|---|---|
| EfficientNet-B0 (`configs/train_effb0.json`) | 15 epochs, 224 px, ImageNet init | final epoch 15, sha256 `aecf26e7...` |
| ConvNeXt-T (`configs/train_convnext_t.json`) | 10 epochs (lowered from 15 **before** launch for time), 224 px, ImageNet init; resumed once from `last.pt` after a Colab disconnect | final epoch 10, sha256 `f74559f3...` |

What was chosen using the eval set (the organizers' development set, "tune and report on eval"):
- Ensembling the two models and adding TTA. The ensemble weights are fixed at 1/2 each and were not tuned.
- The class-bias correction (`scripts/13_fit_class_bias.py`). It is fit by lesion-grouped 2-fold cross-fitting, and **every number in this report uses out-of-fold adjusted probabilities**, so no image is scored with a bias fit on itself.

Measured on the same 1,942 eval images (bias rows are out-of-fold):

| Variant | Accuracy | Balanced acc. | Macro F1 |
|---|---|---|---|
| B0, plain | 0.8368 | 0.7318 | 0.7363 |
| B0 + TTA + bias | 0.8527 | 0.7620 | 0.7675 |
| ConvNeXt-T, plain | 0.8661 | 0.8178 | 0.7935 |
| ConvNeXt-T + TTA + bias | 0.8641 | 0.7880 | 0.7844 |
| B0 + ConvNeXt-T, plain | 0.8687 | 0.7957 | 0.7977 |
| **B0 + ConvNeXt-T + TTA + bias (submitted)** | **0.8728** | **0.8103** | **0.8080** |

The bias correction lowers calibration quality (ECE 0.12 below vs 0.08 for plain B0); probabilities are not recalibrated in Level 1. The organizer pack has 7,762 train / 1,942 eval images (the problem statement listed 7,815 / 2,000); all numbers use the pack as delivered.

## Diagnosis metrics (full validation set)

| Metric | Value |
|---|---|
| Accuracy | 0.8728 |
| Balanced accuracy | 0.8103 |
| Macro F1 | 0.8080 |
| Weighted F1 | 0.8747 |
| Macro ROC-AUC (one-vs-rest) | 0.9690 |
| Melanoma sensitivity | 0.7009 |
| High-risk (mel+bcc+akiec) sensitivity | 0.8016 |
| ECE (calibration) | 0.1208 |
| Brier score | 0.2096 |
| Accuracy 95% CI (lesion-clustered bootstrap) | [0.8549, 0.8910] |
| Macro F1 95% CI (lesion-clustered bootstrap) | [0.7642, 0.8466] |
| Majority-class baseline (nv) macro F1 | 0.1147 |

## Per-class (full validation set)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| akiec | 0.8226 | 0.8095 | 0.8160 | 63 |
| bcc | 0.8182 | 0.8911 | 0.8531 | 101 |
| bkl | 0.7399 | 0.7783 | 0.7586 | 212 |
| df | 0.7778 | 0.6087 | 0.6829 | 23 |
| mel | 0.6329 | 0.7009 | 0.6652 | 214 |
| nv | 0.9486 | 0.9209 | 0.9345 | 1302 |
| vasc | 0.9286 | 0.9630 | 0.9455 | 27 |

## Lesion-disjoint subset (lesion_id not in train)

n = 1942: accuracy 0.8728, balanced accuracy 0.8103, macro F1 0.8080.

## Headline: full val vs lesion-disjoint

| Metric | Full val | Lesion-disjoint |
|---|---|---|
| n | 1942 | 1942 |
| Accuracy | 0.8728 | 0.8728 |
| Balanced accuracy | 0.8103 | 0.8103 |
| Macro F1 | 0.8080 | 0.8080 |
| Melanoma sensitivity | 0.7009 | 0.7009 |

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 51 | 4 | 6 | 0 | 2 | 0 | 0 |
| bcc | 3 | 90 | 7 | 0 | 0 | 0 | 1 |
| bkl | 7 | 6 | 165 | 2 | 17 | 15 | 0 |
| df | 0 | 2 | 1 | 14 | 5 | 1 | 0 |
| mel | 0 | 3 | 12 | 0 | 150 | 49 | 0 |
| nv | 1 | 5 | 32 | 2 | 62 | 1199 | 1 |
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
| PASS | 1520 | 0.8895 | 0.8186 | 0.7623 |
| WARN | 294 | 0.7959 | 0.7364 | 0.7111 |
| FAIL | 128 | 0.8516 | 0.7420 | 0.7231 |

## Level 2 triage

- Out-of-fold (scripts/10, lesion-grouped cross-fitting): AUTO TRIAGE NPV 0.9804, high-risk sensitivity 0.9497, referral rate 0.434, missed high-risk 19

## Quality agent

Quality results are descriptive only (counts and flag rates above, diagnosis metrics by quality status in metrics.json). No quality-agent accuracy is claimed, because no quality ground truth exists.

## Limitations

- Validation is a development set; the final ranking uses a hidden set with new image ids.
- Splits are lesion-disjoint by design; the lesion-disjoint subset above is the stricter read.
- This is a research prototype, not a clinically validated diagnostic device.
