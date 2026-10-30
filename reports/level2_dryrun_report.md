> **Dry run, 31 Oct 04:22 (final main: A3 refit #69, instability fix #90, metadata #89, audit chain #88).**
> 200 eval images (stratified, seed 7) were copied to a separate folder with the labels removed and run
> through `scripts/12_run_hidden.py --system` exactly as on event day: all six agents loaded, metadata
> coverage age 200/200, sex 200/200, site 195/200, submission validation PASS, audit chain INTACT
> (Merkle root `f4c62165…`). submission.csv sha256 `dd7de3ff…` is the reference for the second
> operator (#78). Time 6.44 s/image because the CPU was shared with a Windows background service;
> the idle-machine figure is 1.98 s/image (00:26 run). Labels were joined only afterwards for scoring.
> **These images are part of eval, which was used to fit the class bias, triage, conformal and safety
> thresholds, so these numbers are optimistic; the out-of-fold estimates in `reports/day1_summary.md`
> and `reports/level2_ablation.md` are the honest ones.** No true high-risk case (mel, bcc, akiec; 41 here)
> was auto-triaged.

# Level 2 report

Records: `case_records.jsonl` · Labels: `val.csv` · Cases: 200

## Headline (scored on prediction, per the Day 2 brief)

- Accuracy: **0.9**
- Macro F1: **0.8591**

## Decisions

- AUTO_TRIAGE: 117 (correct 116, incorrect 1)
- REFER: 71
- RE_IMAGE: 12

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| bcc | 0 | 10 | 0 | 0 | 0 | 1 | 0 |
| bkl | 1 | 0 | 15 | 0 | 4 | 1 | 0 |
| df | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| mel | 0 | 0 | 0 | 0 | 19 | 4 | 0 |
| nv | 0 | 0 | 1 | 0 | 7 | 125 | 0 |
| vasc | 0 | 0 | 0 | 0 | 0 | 0 | 3 |

## Class-wise errors

| Class | Support | Errors | Recall | Most confused with |
|---|---|---|---|---|
| akiec | 7 | 0 | 1.0 | - |
| bcc | 11 | 1 | 0.9091 | nv |
| bkl | 21 | 6 | 0.7143 | mel |
| df | 2 | 1 | 0.5 | mel |
| mel | 23 | 4 | 0.8261 | nv |
| nv | 133 | 8 | 0.9398 | mel |
| vasc | 3 | 0 | 1.0 | - |

> Research prototype. Not a clinically validated diagnostic device.
