# Level 2 report

Records: `val_records.jsonl` · Labels: `val.csv` · Cases: 1942

## Headline (scored on prediction, per the Day 2 brief)

- Accuracy: **0.8738**
- Macro F1: **0.8111**

## Decisions

- AUTO_TRIAGE: 1211 (correct 1180, incorrect 31)
- REFER: 603
- RE_IMAGE: 128

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 39 | 3 | 14 | 0 | 6 | 1 | 0 |
| bcc | 2 | 86 | 8 | 1 | 1 | 1 | 2 |
| bkl | 2 | 3 | 169 | 2 | 19 | 17 | 0 |
| df | 0 | 1 | 0 | 17 | 4 | 1 | 0 |
| mel | 0 | 2 | 10 | 0 | 160 | 42 | 0 |
| nv | 0 | 3 | 34 | 1 | 63 | 1200 | 1 |
| vasc | 0 | 0 | 0 | 0 | 1 | 0 | 26 |

## Class-wise errors

| Class | Support | Errors | Recall | Most confused with |
|---|---|---|---|---|
| akiec | 63 | 24 | 0.619 | - |
| bcc | 101 | 15 | 0.8515 | - |
| bkl | 212 | 43 | 0.7972 | - |
| df | 23 | 6 | 0.7391 | - |
| mel | 214 | 54 | 0.7477 | - |
| nv | 1302 | 102 | 0.9217 | - |
| vasc | 27 | 1 | 0.963 | - |

> Research prototype. Not a clinically validated diagnostic device.
