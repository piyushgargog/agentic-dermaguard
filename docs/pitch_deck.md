# DermaGuard — Final Pitch Deck (Level 2)

10 slides. Every number in this deck comes from `reports/day1_summary.md`,
`docs/PARAMETERS.md`, `configs/conformal.json` / `dermaguard/conformal.py`, or
the issue tracker — no new numbers. DermaGuard is a research prototype for
skin-lesion screening support. It is **not a clinically validated diagnostic
device**, and nothing in this deck claims otherwise.

---

## Slide 1 — The problem

- A skin lesion is usually found late, or not photographed well enough to judge.
- A phone photo can be blurred, glaring, hair-covered or badly lit — and a
  model will still produce a confident-looking answer from it.
- Our claim: before any model speaks, the photo itself must pass inspection,
  and after it speaks, other agents must be able to overrule it.

**Agentic DermaGuard: a six-agent screening pipeline that checks the photo,
reads the lesion, cross-examines itself, and only then decides.**

---

## Slide 2 — Six agents, one coordinator

```
            photo
              |
        A1 Quality -------- FAIL/ERROR ------------------+
              | PASS/WARN                                  |
        A2 Diagnosis (3-model ensemble)                    |
        A3 Lesion Analysis (ABCD features)                 |
        A4 Context (age / sex / site priors)               |
              |                                            |
        A5 Safety (veto rules over A1–A4)                  |
              |                                            |
        A6 Coordinator — rules R1–R4, in order:            |
          R1 quality FAIL/ERROR -> RE-IMAGE <--------------+
          R2 safety VETO -> REFER
          R3 calibrated P(high-risk) >= threshold -> REFER
          R4 otherwise -> AUTO TRIAGE
```

Every agent emits a structured, validated report (schemas.py). Any agent can
stop the line; no agent's word is final on its own.

---

## Slide 3 — Data audit first (Day 1)

- Dataset as delivered: **7,762 train / 1,942 eval** images (the pack was
  smaller than the nominal 7,815 / 2,000 — stated, not hidden).
- Split audit: train/eval disjoint by lesion, no exact duplicates.
- Near-duplicate check: our first method (perceptual hash) falsely flagged
  **464** eval images; a pixel-level audit (32×24 thumbnail, MAD < 3.0)
  showed the true number is **0**. We kept the method that survived checking.
- Everything fitted later — quality thresholds, triage policy, class bias,
  safety policy, conformal quantile — is fitted on train or out-of-fold,
  never tuned on the set it is reported on.

---

## Slide 4 — A1 Quality Agent (the gate)

- Six checks per photo: blur, dark exposure, bright clipping, glare, hair,
  field of view. Thresholds are **train percentiles** (WARN at the 5th/95th,
  FAIL at the 1st/99th) — fitted, not guessed (docs/PARAMETERS.md).
- The glare check originally flagged pale skin; a montage review caught it,
  and the fix (white top-hat morphology) is in the shipped code.
- Day-1 eval run: **PASS 1,520 / WARN 294 / FAIL 128** — and diagnosis
  accuracy by quality status was **0.8895 on PASS vs 0.7959 on WARN**:
  photo quality measurably changes the answer, which is why the gate exists.
- A failed photo comes back with **retake advice** ("clip or wet the hair",
  "change the light angle"), not just a rejection.

---

## Slide 5 — A3 Lesion Analysis Agent (ABCD, hand-crafted features)

- Segments the lesion inside the field of view (Otsu on blurred L*), then
  measures what a dermatologist's ABCD rule looks at:
  **A**symmetry (flip-XOR about both principal axes), **B**order
  irregularity (compactness P²/4πA + radial roughness), **C**olour variation
  (Lab spread + how many of the 6 dermoscopic colours are present),
  **D**iameter in pixels — millimetres are never stated, because the images
  carry no scale reference.
- A logistic model on those features (fitted on **train only**) gives a
  suspicion score with LOW / MODERATE / HIGH levels by train percentiles.
- **Reliability before precision:** if segmentation fails, the lesion runs
  off the frame, or hair/glare is heavy, the agent reports **UNKNOWN and no
  score** rather than a number it cannot stand behind. Its honest measure —
  eval AUC for high-risk vs the rest — is produced by `scripts/16_run_lesion.py`
  on the eval split and reported with its coverage.

---

## Slide 6 — A2 Diagnosis: the 3-model ensemble (ablation)

| configuration (eval) | accuracy |
|---|---|
| EfficientNet-B0 alone | 0.8368 |
| EfficientNet-B3 alone | 0.8507 |
| ConvNeXt-Tiny alone | 0.8661 |
| **Ensemble: equal-weight average + 4-view TTA + out-of-fold class-prior bias** | **0.8852** |

- Ensemble: **accuracy 0.8852, balanced accuracy 0.8477, macro F1 0.8471,
  macro ROC-AUC 0.9782** (docs/PARAMETERS.md).
- Weights are equal and declared, not tuned. The class-prior bias is fitted
  out-of-fold; every reported number uses the out-of-fold version.
- Day-1 ablation (reports/day1_summary.md) showed each piece earning its
  place: TTA and bias correction each lifted the single-model scores before
  ensembling lifted them again.

---

## Slide 7 — Triage with calibration (A6 + policy)

- Probabilities are temperature-calibrated before any threshold is applied:
  **T = 0.616, fitted out-of-fold; ECE 0.136 → 0.035.**
- Referral threshold τ = 0.142 on calibrated P(high-risk), halved on
  WARN-quality images (stricter when the photo is degraded).
- Out-of-fold results: **high-risk sensitivity 0.958 (95% CI 0.930–0.980),
  AUTO TRIAGE rate 63.0%, NPV 0.987** — the system auto-clears only the
  cases where being wrong is least likely, and says so with a number.

---

## Slide 8 — A5 Safety Agent: the ablation that matters

- Safety reviews every case for conflicts: lesion suspicion HIGH vs a benign
  prediction, context risk HIGH vs benign, ensemble members disagreeing on
  benign vs high-risk, degraded image near the threshold, unreliable lesion
  evidence.
- Evidence for the disagreement veto: on eval, AUTO cases where members
  disagreed were **71% correct vs 96%** when they agreed.
- **Ablation (out-of-fold): incorrect AUTO TRIAGE 49 → 30 with the safety
  layer on; AUTO accuracy 0.961 → 0.975** (docs/PARAMETERS.md).
- The safety layer does not make the model smarter. It makes the system's
  mistakes rarer exactly where mistakes are expensive.

---

## Slide 9 — Uncertainty, stated three ways

- **Conformal prediction sets** (α = 0.05, q̂ = 0.8114): each diagnosis ships
  with a set of classes that contains the true class with ≥ 95% probability
  on exchangeable data; measured eval coverage **0.947** (lesion-grouped
  cross-fitting). If the prediction is benign but the set still contains a
  high-risk class, AUTO TRIAGE is vetoed.
- **Calibrated confidence:** temperature scaling (ECE 0.035) means a stated
  80% is wrong about 20% of the time — checked, not asserted.
- **Refusal as a feature:** quality FAIL → RE-IMAGE; unreliable lesion
  evidence → UNKNOWN; disagreement → REFER. The system has three distinct
  ways to say "I don't know", and uses all of them.

---

## Slide 10 — Limitations (we will say these before the judges ask)

- All headline numbers are on the **development eval split**; final ranking
  is on a hidden set we have not seen.
- Melanoma is the hardest class (Day-1 sensitivity 0.7009); the triage and
  safety layers exist partly because of that number.
- The quality agent has **no ground-truth quality labels** — we claim it
  separates photos usefully (accuracy by status), not that its labels are
  "correct".
- The A3 suspicion score is an experimental feature-based score, reported
  with its own AUC and coverage; it is not a diagnosis and never overrides
  the ensemble on its own.
- This is a screening-support research prototype. **Not a clinically
  validated diagnostic device.**

---

*Demo: see docs/demo_script.md — five cases, each driven by a different
agent. Rehearsed twice; every member explains their own agent (rule F6).*
