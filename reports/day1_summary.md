# Agentic DermaGuard - Day 1 summary

> Research prototype. Not a clinically validated diagnostic device.

- Model: efficientnet_b0 (checkpoint sha256: aecf26e79f36feb8d4d62550d628a3001fb50c1683fb352ccf9d89905c3fcc44)
- Validation cases: 1942 (1942 with a diagnosis, 0 without)
- Quality: FAIL 128, PASS 1520, WARN 294
- Reliability: degraded 294, reliable 1520, unassessable 128

## Diagnosis metrics (full validation set)

| Metric | Value |
|---|---|
| Accuracy | 0.8368 |
| Balanced accuracy | 0.7318 |
| Macro F1 | 0.7363 |
| Weighted F1 | 0.8371 |
| Macro ROC-AUC (one-vs-rest) | 0.9457 |
| Melanoma sensitivity | 0.5935 |
| High-risk (mel+bcc+akiec) sensitivity | 0.6878 |
| ECE (calibration) | 0.0829 |
| Brier score | 0.2469 |
| Accuracy 95% CI (lesion-clustered bootstrap) | [0.8168, 0.8563] |
| Macro F1 95% CI (lesion-clustered bootstrap) | [0.6962, 0.7737] |
| Majority-class baseline (nv) macro F1 | 0.1147 |

## Per-class (full validation set)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| akiec | 0.8824 | 0.4762 | 0.6186 | 63 |
| bcc | 0.7593 | 0.8119 | 0.7847 | 101 |
| bkl | 0.6440 | 0.7594 | 0.6970 | 212 |
| df | 0.6667 | 0.6087 | 0.6364 | 23 |
| mel | 0.5826 | 0.5935 | 0.5880 | 214 |
| nv | 0.9251 | 0.9101 | 0.9175 | 1302 |
| vasc | 0.8667 | 0.9630 | 0.9123 | 27 |

## Lesion-disjoint subset (lesion_id not in train)

n = 1942: accuracy 0.8368, balanced accuracy 0.7318, macro F1 0.7363.

## Headline: full val vs lesion-disjoint

| Metric | Full val | Lesion-disjoint |
|---|---|---|
| n | 1942 | 1942 |
| Accuracy | 0.8368 | 0.8368 |
| Balanced accuracy | 0.7318 | 0.7318 |
| Macro F1 | 0.7363 | 0.7363 |
| Melanoma sensitivity | 0.5935 | 0.5935 |

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 30 | 6 | 18 | 1 | 8 | 0 | 0 |
| bcc | 1 | 82 | 12 | 2 | 1 | 2 | 1 |
| bkl | 3 | 6 | 161 | 2 | 12 | 28 | 0 |
| df | 0 | 1 | 2 | 14 | 4 | 2 | 0 |
| mel | 0 | 5 | 18 | 0 | 127 | 64 | 0 |
| nv | 0 | 8 | 39 | 2 | 65 | 1185 | 3 |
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
| PASS | 1520 | 0.8520 | 0.7447 | 0.7887 |
| WARN | 294 | 0.7517 | 0.6642 | 0.7427 |
| FAIL | 128 | 0.8516 | 0.7225 | 0.7407 |

## Level 2 triage

- Decisions on val cases: AUTO TRIAGE 1094, RE-IMAGE 128, REFER 720
- Referral rate: 0.371; RE-IMAGE rate: 0.066; AUTO TRIAGE rate: 0.563
- High-risk sensitivity (not auto-triaged): 0.9524
- AUTO TRIAGE NPV on val: 0.9835 (missed high-risk: 18)
- Out-of-fold (scripts/10, lesion-grouped cross-fitting): AUTO TRIAGE NPV 0.9804, high-risk sensitivity 0.9497, referral rate 0.434, missed high-risk 19

## Quality agent

Quality results are descriptive only (counts and flag rates above, diagnosis metrics by quality status in metrics.json). No quality-agent accuracy is claimed, because no quality ground truth exists.

## Limitations

- Validation is a development set; the final ranking uses a hidden set with new image ids.
- Splits are lesion-disjoint by design; the lesion-disjoint subset above is the stricter read.
- This is a research prototype, not a clinically validated diagnostic device.
