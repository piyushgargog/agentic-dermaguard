# Agentic DermaGuard — pitch deck outline (Level 2, #35)

5–6 slides. **Every number below comes from `reports/day1_summary.md` and
nowhere else.** Research prototype — not a clinically validated diagnostic
device (say this out loud on slide 1).

---

## Slide 1 — The problem

- Skin lesions are common; specialist time is scarce, so first-pass screening
  from a dermoscopic photo matters.
- But a photo can be unusable — blurred, badly lit, glare, hair covering the
  lesion — and a model will still happily "diagnose" it. Garbage in,
  confident garbage out.
- Our answer: an **agentic pipeline** that checks the photo first, diagnoses
  with an ensemble second, and routes the case third — and can say
  "retake the photo" instead of guessing.

*Speaker note: the dataset is HAM10000 as delivered by the organizers —
7,762 train / 1,942 eval images, 7 classes.*

## Slide 2 — The system: 3 agents + orchestrator

- **Quality Agent** — is this photo good enough to diagnose at all?
- **Diagnosis Agent** — an ensemble (EfficientNet-B0 + ConvNeXt-Tiny),
  equal-weight probability average, test-time augmentation, and an
  out-of-fold class-prior (bias) correction.
- **Triage** — turns quality + diagnosis into one routing decision:
  AUTO TRIAGE / REFER / RE-IMAGE, with plain-language reasons.
- An **orchestrator** runs the three in order and writes one auditable record
  per case; Grad-CAM shows where the ConvNeXt model looked.

*Diagram to draw: photo → Quality → (fail: retake advice, stop) → Ensemble
diagnosis → Triage → decision + Grad-CAM.*

## Slide 3 — The Quality Agent (Track C)

- Six checks per photo: blur, dark exposure, bright exposure, glare, hair,
  field of view — each scored against thresholds **calibrated on the 7,762
  training images and frozen** (percentile rule, never tuned on eval).
- Real bug found by montage review: the first glare check flagged pale skin.
  Fixed with a **white top-hat** glare detector (bright spots that stand out
  from their neighbourhood), then thresholds re-frozen.
- On the 1,942 eval images: **PASS 1,520 / WARN 294 / FAIL 128**.
- Every WARN/FAIL carries **retake advice** — exactly how to fix the photo —
  so a RE-IMAGE decision is actionable, not a dead end.
- Why it matters (from the report): diagnosis accuracy is **0.8895 on PASS
  images vs 0.7959 on WARN images**. Quality gating is measurable, not
  cosmetic.

## Slide 4 — Diagnosis results (from reports/day1_summary.md)

Submitted model: **B0 + ConvNeXt-T + TTA + out-of-fold bias correction**,
all numbers on the same 1,942 eval images, bias rows out-of-fold:

| Variant | Accuracy | Balanced acc. | Macro F1 |
|---|---|---|---|
| B0, plain | 0.8368 | 0.7318 | 0.7363 |
| ConvNeXt-T, plain | 0.8661 | 0.8178 | 0.7935 |
| B0 + ConvNeXt-T, plain | 0.8687 | 0.7957 | 0.7977 |
| **Ensemble + TTA + bias (submitted)** | **0.8728** | **0.8103** | **0.8080** |

- Macro ROC-AUC 0.9690 · weighted F1 0.8747 · accuracy 95% CI [0.8549, 0.8910]
- Melanoma sensitivity 0.7009 · high-risk (mel+bcc+akiec) sensitivity 0.8016
- The demo app shows this ensemble live: every checkpoint's top class side
  by side — judges can see the models agree or disagree — with the average
  as the diagnosis and Grad-CAM on ConvNeXt.

## Slide 5 — Triage + explainability

- Level-2 triage fitted out-of-fold (lesion-grouped cross-fitting):
  **AUTO TRIAGE NPV 0.9804**, **high-risk sensitivity 0.9497**, referral
  rate 0.434, 19 missed high-risk in cross-fitting — reported, not hidden.
- Policy by design: a failed photo is never auto-triaged (RE-IMAGE), a
  low-margin or high-risk-looking case is REFER — the system routes, it does
  not replace a clinician.
- Grad-CAM overlay per case shows the image region behind the ConvNeXt
  prediction, drawn on the same pixels the model saw.

## Slide 6 — Limitations (say them before the judges find them)

- Validation is a **development set**; final ranking uses a hidden set with
  new image ids.
- **Melanoma sensitivity is 0.7009** — one reason the triage layer refers
  aggressively instead of auto-clearing.
- The bias correction trades calibration for ranking: ECE 0.1208 vs 0.08 for
  plain B0; probabilities are not recalibrated in Level 1.
- No quality-agent accuracy is claimed — **no quality ground truth exists**;
  quality results are descriptive (counts, flag rates, accuracy-by-status).
- Research prototype. **Not a clinically validated diagnostic device.**
- Next: B3 joins the ensemble (the demo already loads every
  `runs/*/model.pt`), probability recalibration, prospective photo-quality
  ground truth.
