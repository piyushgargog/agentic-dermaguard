# Agentic DermaGuard — final pitch deck (issue #76)

Ten slides. **Every number is sourced** — the source file is named in each
slide's speaker notes, and `docs/number_sources.md` is the full ledger.
Wording rule (issue #76): this is a research prototype for screening triage.
Nothing here is "clinically validated" and the system does not "diagnose" —
it predicts a class and routes the case.

---

## Slide 1 — Problem: triage, not diagnosis

- A dermoscopy image arrives; a specialist cannot review every case first.
- The first question is not "what is this?" but "**how urgently must a human
  see this case, and is the photo even good enough to judge?**"
- DermaGuard answers that first question with six cooperating agents and a
  traceable decision: **AUTO_TRIAGE, REFER, or RE_IMAGE**.
- Data: the HAM10000 pack as delivered — 7,762 train / 1,942 eval images
  (the brief listed 7,815 / 2,000; we report the pack as delivered).

> Speaker notes — Sources: reports/day1_summary.md ("Model and selection
> disclosure": pack 7,762 train / 1,942 eval). Say explicitly: screening
> triage, research prototype, not a diagnostic device.

## Slide 2 — The six-agent chain

```
image ─▶ A1 Quality ─▶ A2 Diagnosis ─▶ A3 Lesion ─▶ A4 Context ─▶ A5 Safety ─▶ A6 Coordinator
         PASS/WARN/     7-class probs    ABCD features  age/sex/site   veto +        R1–R4 →
         FAIL +         + conformal set  + suspicion    risk prior     justification AUTO_TRIAGE /
         retake advice  + uncertainty    + reliability                              REFER / RE_IMAGE
                                          flags
```

- Each agent has one job, one report object, and named failure modes.
- A6 applies four rules in order — R1 quality → R2 safety veto → R3 risk →
  R4 auto — and records why the other dispositions were rejected.

> Speaker notes — Sources: docs/LEVEL2_AGENTS.md (contracts, rules R1–R4);
> the chain is also the dashboard's agent-chain strip (web/static/index.html).

## Slide 3 — A1 Quality: a bad photo never reaches a verdict

- Six checks at a fixed 600×450 working size: blur, dark exposure, clipped
  exposure, glare, hair, field of view.
- Thresholds are train percentiles (WARN 5th/95th, FAIL 1st/99th), frozen
  before any eval run.
- On eval: **PASS 1,520 · WARN 294 · FAIL 128**. A FAIL routes the case to
  RE_IMAGE with concrete retake advice, before any diagnosis is trusted.

> Speaker notes — Sources: reports/day1_summary.md (quality counts);
> docs/PARAMETERS.md (A1 table: percentile rule, frozen before eval).

## Slide 4 — A2 Diagnosis: ensemble, calibration, conformal

- Three models (EfficientNet-B0, ConvNeXt-T, EfficientNet-B3), equal-weight,
  4-view TTA, out-of-fold class-bias correction.
- Eval (1,942, out-of-fold): **accuracy 0.8852 · macro F1 0.8471 · macro
  AUC 0.9782**.
- Temperature scaling T = 0.616 brings ECE from 0.136 to 0.035 (out-of-fold).
- Conformal sets at alpha 0.05 (qhat 0.8114): the prediction ships with the
  set of classes it cannot exclude.

> Speaker notes — Sources: reports/day1_summary.md (metrics table);
> docs/PARAMETERS.md (T, ECE); configs/conformal.json (alpha, qhat).

## Slide 5 — A3/A4 evidence, fused honestly

- **A3 Lesion Analysis** measures ABCD features (asymmetry, border, colour)
  on its own segmentation — now with the outline drawn on the report image,
  so every feature is checkable at a glance (#75).
- **A4 Context** turns age/sex/site into a prior, and flags missing fields
  instead of guessing them.
- Agent-level measures on eval: A3 suspicion AUC **0.784** (1,431 of 1,942
  images scored; the rest flagged unreliable), A4 prior AUC **0.781**,
  epistemic-uncertainty (MI) error-detection AUROC **0.849**.
- Dempster–Shafer fusion of A2/A3/A4 is **reported as a concordance score —
  not used as a veto** (its fitted conflict threshold is 0: off).

> Speaker notes — Sources: reports/level2_ablation.md (agent-level measures
> + honest notes on the fusion). The outline is issue #75's PR.

## Slide 6 — A5 Safety + A6 rules: the ablation

Out-of-fold on eval; the prediction never changes — only the decision does:

| Step | AUTO_TRIAGE | incorrect | AUTO accuracy |
|---|---|---|---|
| A1+A2 + triage (no safety) | 1,244 | 49 | 0.9606 |
| + model disagreement | 1,185 | 32 | 0.9730 |
| + conformal set | 1,181 | 32 | 0.9729 |
| + low-confidence margin | 1,178 | 30 | 0.9745 |
| + A3 lesion analysis | 1,161 | 29 | 0.9750 |
| + A4 context | **1,153** | **27** | **0.9766** |

- Declared target: AUTO_TRIAGE accuracy ≥ 0.97 — met out-of-fold.
- Most-fired trigger: `unreliable_lesion_evidence` (511 firings).

> Speaker notes — Sources: reports/level2_ablation.md (full table, trigger
> counts, deployed policy). Note PARAMETERS.md's A5 section still shows the
> earlier A5-only fit (49 → 30); this slide uses the final six-agent fit.

## Slide 7 — Results on eval (1,942 cases)

Diagnosis agent (out-of-fold): accuracy **0.8852**, balanced accuracy
**0.8477**, macro F1 **0.8471**, macro AUC **0.9782**, melanoma sensitivity
**0.7617**, high-risk sensitivity **0.8439**, 95% CI for accuracy
**[0.8678, 0.9025]**.

Confusion matrix (rows = true, columns = predicted):

| true \ pred | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| akiec | 55 | 1 | 4 | 0 | 3 | 0 | 0 |
| bcc | 4 | 87 | 5 | 0 | 2 | 3 | 0 |
| bkl | 8 | 2 | 162 | 2 | 22 | 16 | 0 |
| df | 0 | 0 | 0 | 18 | 4 | 1 | 0 |
| mel | 2 | 2 | 5 | 0 | 163 | 42 | 0 |
| nv | 1 | 2 | 27 | 1 | 63 | 1208 | 0 |
| vasc | 0 | 0 | 0 | 0 | 1 | 0 | 26 |

- Read it honestly: the costly cell is visible — 42 melanomas predicted as
  nevus. That is exactly what the safety layer and the referral threshold
  exist to catch at decision level.
- Six-agent system, recorded run on the same 1,942: AUTO_TRIAGE 1,211
  (31 incorrect), REFER 603, RE_IMAGE 128.

> Speaker notes — Sources: reports/day1_summary.md (metrics, per-class
> table, confusion matrix); reports/level2_report.md (system decisions).

## Slide 8 — Live demo (next 3 minutes)

- The dashboard: upload → agent chain → decision with the rejected options
  and their reasons, the A3 outline on the image, Grad-CAM beside it.
- Dry run of the exact event-day path (200 label-free eval images through
  the hidden-run script): **1.98 s/image**, accuracy 0.9, macro F1 0.8591;
  decisions AUTO_TRIAGE 116 (115 correct), REFER 72, RE_IMAGE 12.
- Label, exactly as the report labels it: **optimistic — eval was used for
  fitting**; the out-of-fold numbers on slides 4, 6 and 7 are the honest
  estimates.

> Speaker notes — Sources: reports/level2_dryrun_report.md (all figures and
> the optimistic label, quoted). Script: docs/DEMO_SCRIPT.md.

## Slide 9 — Limits, and what we did not do

- **No hidden-set training or tuning.** Hidden data is touched only by the
  frozen pipeline at run time.
- MI (epistemic uncertainty) is reported, **not used as a veto** — its fitted
  threshold missed the target out-of-fold.
- The prediction-instability rule adds no gain on top of disagreement +
  conformal (its cases are already vetoed) — kept, and reported as such.
- Segmentation is a heuristic (Otsu on lightness): low-contrast lesions can
  fail it, and then A3 withholds its score rather than inventing one.
- All headline numbers are on the organizers' eval set, a development set —
  not an external clinical validation. This is not a diagnostic device.

> Speaker notes — Sources: reports/level2_ablation.md (honest notes);
> reports/day1_summary.md (disclosure); dermaguard/agents/lesion.py
> (limitations section).

## Slide 10 — Hidden-set result (fill in on the day)

- Hidden-set API score: __________
- Returned at: __________ (after 10:00)
- Cases run: __________
- Notes / surprises vs the eval estimates: __________

> Speaker notes — Deliberately blank (issue #76): the hidden score exists
> only after the 10:00 run. Do not project an expected value here.
