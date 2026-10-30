# Level 2: six-agent system (contract)

Day 2 brief: keep A1 + A2, add four specialized agents, integrate all six. Every image gets a
**diagnosis prediction and a triage decision**. Scored on hidden-set **accuracy and macro F1** of
`prediction`, plus the quality and explainability of the agents. REFER / RE_IMAGE counts are
inspected, not counted as correct.

Hidden test: 200 images at 10:00 AM on 31 Oct, no labels. **No supervised retraining on hidden
images.** Submission: one CSV, exactly one row per hidden image:
`image_id, prediction, decision` with `decision` in `AUTO_TRIAGE / REFER / RE_IMAGE`
(`FinalDecision.csv_row()` maps our internal names).

## Agents and interfaces

Every agent returns a dataclass from `dermaguard/schemas.py` (all JSON-serializable, `validate()`
before use). Agents never raise on bad input: they return an UNKNOWN/flagged report instead.

| # | Agent | Module | Call | Returns | Owner |
|---|---|---|---|---|---|
| A1 | Image Quality | `dermaguard/agents/quality.py` | `ImageQualityAgent.assess(image_id, path)` | `QualityReport` | done |
| A2 | Diagnosis | `dermaguard/ensemble.py` | `EnsembleDiagnosisAgent.predict(image_id, path)` | `DiagnosisResult` + per-model members | done |
| A3 | Lesion Analysis | `dermaguard/agents/lesion.py` | `LesionAnalysisAgent.analyze(image_id, path, quality=None)` | `LesionReport` | Arvind |
| A4 | Reasoning / Context | `dermaguard/agents/context.py` | `ContextAgent.assess(image_id, metadata: dict \| None)` | `ContextReport` | Vaibhav |
| A5 | Safety | `dermaguard/agents/safety.py` | `SafetyAgent.review(quality, diagnosis, members, lesion, context)` | `SafetyReport` | Piyush |
| A6 | Coordinator | `dermaguard/agents/coordinator.py` | `CoordinatorAgent.decide(quality, diagnosis, members, lesion, context, safety)` | `FinalDecision` | Piyush |

### A3 Lesion Analysis (image cues)
- Segment the lesion inside the field of view (e.g. Otsu on a blurred lightness channel, keep the
  largest component that does not mostly touch the border; reuse `dermaguard/io.fov_mask`).
- Features: **asymmetry** (mismatch after flipping the mask about its principal axes),
  **border irregularity** (compactness = perimeter² / (4π·area), plus contour roughness),
  **color variation** (std of L*a*b* inside the lesion; count of the six dermoscopic colors
  present), **area fraction**.
- `suspicion_score` in [0,1]: combine features with weights **fit on the train split only**
  (e.g. logistic regression to the high-risk label {mel, bcc, akiec}); levels by train percentiles.
- `reliability_flags`: segmentation failed or implausible size, lesion touches the image border,
  heavy hair or glare over the lesion (from the A1 report). If unreliable: score None, level UNKNOWN.

### A4 Reasoning / Context (metadata)
- Inputs: `age`, `sex`, `localization`. `"unknown"`, empty or NaN means **missing**: list it in
  `missing_fields`, never impute silently.
- `risk_score`: smoothed prior P(high-risk | age band, site) from the **train split only**
  (Laplace smoothing; fall back to the marginal for any missing field).
- `risk_indicator` LOW / ELEVATED / HIGH by train percentiles; UNKNOWN if all three are missing.
- `evidence`: e.g. "Age 72: high-risk lesions are 2.4× more common at this age in training data".

### A5 Safety (conflict review) — triggers
Each trigger has a code and a justification. `VETO` blocks AUTO_TRIAGE.
1. `lesion_suspicion_vs_benign_prediction`: A3 HIGH while A2 predicts a benign class.
2. `context_risk_vs_benign_prediction`: A4 HIGH and A2 benign with P(high-risk) within a margin
   of the triage threshold.
3. `model_disagreement_high_risk`: ensemble members disagree on benign vs high-risk.
4. `low_confidence`: top-2 margin below a threshold.
5. `degraded_image_borderline`: A1 WARN and P(high-risk) near the threshold.
6. `unreliable_lesion_evidence` (CAUTION only): A3 UNKNOWN.

Margins and thresholds are fit on eval with lesion-grouped cross-fitting (like the triage policy)
and **reported out-of-fold**; none is invented.

### A6 Coordinator — documented decision policy
Applied in order; the first rule that fires decides, and `trace` records it:
1. A1 FAIL or ERROR, or no diagnosis → **RE_IMAGE**.
2. A5 VETO → **REFER**.
3. Calibrated P(mel + bcc + akiec) ≥ threshold (`configs/triage_policy.json`, lowered on WARN)
   → **REFER**.
4. Otherwise → **AUTO_TRIAGE**.

`prediction` is always A2's ensemble label (the scored output), even when the decision is
RE_IMAGE or REFER. `rationale` lists, in order, every agent's headline and the rule that fired.

## Reporting (final demo)
On eval now, and on the hidden set if labels are released: correct / incorrect AUTO_TRIAGE
(correct = AUTO_TRIAGE and prediction matches the label), number of REFER and RE_IMAGE,
accuracy, macro F1, confusion matrix, class-wise errors.
