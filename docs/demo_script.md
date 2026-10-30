# DermaGuard — Live Demo Script (Level 2, issue #61)

Five cases, each chosen so a **different agent drives the decision**. Total
running time ~7 minutes. Rule F6: every member explains their own agent —
the "explains" column is a speaking assignment, not a suggestion.

**Setup (before judges arrive)**
- Event laptop, repo at main, checkpoints under `runs/` (effb0, convnext_t,
  effb3 — the three ensemble members).
- Web app: `pip install -r requirements-web.txt`, then
  `uvicorn web.server:app --port 8000`, open http://127.0.0.1:8000.
  (Fallback: `streamlit run app/demo.py` shows the same pipeline minus the
  Level-2 agents; second fallback: the saved case outputs + screenshots.)
- Pick the five case images from the eval outputs on this machine
  (`outputs/` case records / val predictions): one FAIL-quality image, one
  where ensemble members disagree across the benign/high-risk line, one
  benign prediction whose conformal set contains a high-risk class, one
  clear high-risk, one clean PASS nevus. Verify each case behaves as
  scripted in rehearsal — twice (issue #61).
- Opening line (any member): "This is a research prototype for screening
  support — not a medical device. Watch what the agents do, not just what
  the model says."

---

## Case R1 — RE-IMAGE: the Quality Agent drives (explains: Arvind, A1 + A3)

- **Do:** upload the FAIL-quality photo (glare/hair/blur).
- **On screen:** quality FAIL with the failing checks named; decision
  RE-IMAGE; retake advice in plain words; A3 reports UNKNOWN with a
  reliability flag instead of inventing features from a ruined photo.
- **Say:** "The model never sees this photo. A confident answer from a bad
  photo is worse than no answer — so the first agent's job is to say no,
  and to say how to take the photo again."
- **Judge hook:** "Thresholds are train percentiles, not hand-picked — the
  glare check even caught pale skin once; the montage review is how we
  found and fixed that."

## Case R2a — REFER by safety veto: the Safety Agent drives (explains: Piyush, A5/A6)

- **Do:** upload the disagreement case.
- **On screen:** ensemble members split across benign vs high-risk; Safety
  VETO `model_disagreement_high_risk`; decision REFER despite a benign
  top-1 prediction.
- **Say:** "Left alone, the average would have auto-cleared this. On eval,
  auto-cleared cases with member disagreement were right only 71% of the
  time, against 96% when members agreed — so disagreement itself is a
  referral reason here. With the safety layer on, incorrect AUTO TRIAGE
  fell from 49 to 30 out-of-fold."

## Case R2b — REFER by conformal set: uncertainty drives (explains: Piyush, conformal)

- **Do:** upload the benign-prediction case whose conformal set contains a
  high-risk class.
- **On screen:** prediction benign, but the α = 0.05 prediction set still
  contains a high-risk class; AUTO TRIAGE vetoed → REFER.
- **Say:** "The set is a promise with a measured coverage — 0.947 on eval:
  the true class is in the set at least 95% of the time by construction.
  When the promise still includes melanoma, we don't auto-clear."

## Case R3 — REFER: calibrated risk drives (explains: Vaibhav, triage/calibration)

- **Do:** upload the clear high-risk photo.
- **On screen:** high calibrated P(high-risk) over the τ = 0.142 threshold;
  decision REFER; Grad-CAM overlay on the lesion.
- **Say:** "The threshold is applied to calibrated probabilities —
  temperature fitted out-of-fold took ECE from 0.136 to 0.035, so the
  number on screen means what it says. Overall the policy runs at
  sensitivity 0.958 and NPV 0.987 out-of-fold."

## Case R4 — AUTO TRIAGE: everything agrees (explains: Arvind, A3 + wrap-up)

- **Do:** upload the clean PASS nevus photo.
- **On screen:** quality PASS; A3 features measured (low asymmetry, compact
  border, one or two colours — read the actual values off the screen);
  members agree; conformal set excludes high-risk; decision AUTO TRIAGE.
- **Say:** "This is the only path to AUTO: a good photo, features that look
  boring, models that agree, and a set that excludes the dangerous classes.
  63% of eval cases end here, at NPV 0.987 — the rest are referred or
  re-imaged, by design."

## Closing (30 seconds, any member)

"Three models, six agents, and a coordinator whose rules fit on one slide.
The system is built to be argued with: every decision on screen carries the
agent reports that produced it. Its limits are on slide 10 of the deck —
development-split numbers, melanoma still the hardest class, and no
clinical validation. Questions on any agent — its owner is standing here."

---

## If something breaks live

1. Browser/app fails → switch to the fallback app (Streamlit demo) and say
   so plainly; the pipeline outputs are identical in structure.
2. Both apps fail → walk the saved case records (`outputs/`) for the same
   five cases; the decisions and agent reports are JSON, readable as-is.
3. Never improvise a number. Every figure in this script traces to
   docs/PARAMETERS.md or reports/day1_summary.md.
