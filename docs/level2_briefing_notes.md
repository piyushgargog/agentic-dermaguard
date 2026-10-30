# Level 2 Briefing Notes (organizers, 30 Oct 2026, 18:00–20:00)

Owner: Track D (Vaibhav). Source: issue #34, item 1. Fill each field from
what the organizers actually say in the briefing — do not guess. The filled
version of this file is what gets posted as the comment on issue #34.

## To capture verbatim from the briefing

- **What Level 2 scores (the metric):** _TBC in briefing_
- **Inputs given to teams (hidden set? images only? size?):** _TBC in briefing_
- **Required output format (file type, columns/fields, naming):** _TBC in briefing_
- **Submission channel and deadline:** _TBC in briefing_
- **Are triage decisions (AUTO TRIAGE / REFER / RE-IMAGE) graded?** _TBC in briefing_
- **Are explanations / Grad-CAM graded?** _TBC in briefing_
- **Anything about calibration, quality agent, or ensemble use:** _TBC in briefing_
- **Rules restated (external data, pretrained models, AI assistance):** _TBC in briefing_

## What we already have ready for Level 2 (pre-briefing state)

- Triage policy fitted on the real val outputs (`configs/triage_policy.json`,
  T=0.817, tau_risk=0.059; out-of-fold high-risk sensitivity 0.9497, AUTO
  TRIAGE NPV 0.9804) and wired into the pipeline (`scripts/07 --policy`,
  issue #21, merged).
- Temperature calibration in the policy; class-prior bias correction
  (`scripts/13`, deployed bias in `configs/class_bias.json` — fit on the
  ensemble's TTA stream, already on main).
- Equal-weight ensemble of diagnosis runs (`scripts/14_ensemble_probs.py`)
  and the event-day runner now ensembles too:
  `scripts/12_run_hidden.py --run <dir> [<dir> ...] [--class-bias configs/class_bias.json]`.
- Grad-CAM explanations (`scripts/11_explain.py`, Track E).
- Level 1 measured baseline (single B0, non-TTA): accuracy 0.8368, macro F1
  0.7363, ROC-AUC 0.9457; TTA stream 0.8471 / 0.7546 (`reports/day1_summary.md`).

## Level 1 web-form submission status (issue #34, item 2)

- Level 1 is submitted on the web form at c-thon.vercel.app → Health ·
  Level 1 (team login) — no API. `scripts/09_submit.py` prints the 4 values
  from the metrics + case records (and writes `outputs/submission/l1_form.json`);
  they are never typed from memory.
- The team's current ensemble values (issue #34): total 1942 / correct
  1695 / incorrect 247 / re-image 128. They may improve before 20:00; the
  FINAL entry uses the numbers Piyush posts for the team, and the latest
  valid submission before 20:00 counts.
- After submitting: screenshot of "Your latest submission" goes on issue #34.
