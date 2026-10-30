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
| A1 | Image Quality | `dermaguard/agents/quality.py` | `ImageQualityAgent.assess(image_id, path)` | `QualityReport` | done (Arvind) |
| A2 | Diagnosis | `dermaguard/ensemble.py` | `EnsembleDiagnosisAgent.predict(image_id, path)` | `DiagnosisResult` + per-model members (with probabilities) | done (Prateek, Piyush) |
| A3 | Lesion Analysis | `dermaguard/agents/lesion.py` | `LesionAnalysisAgent.analyze(image_id, path, quality=None)` | `LesionReport` | done (Arvind) |
| A4 | Reasoning / Context | `dermaguard/agents/context.py` | `ContextAgent.assess(image_id, metadata: dict \| None)` | `ContextReport` | done (Vaibhav) |
| A5 | Safety | `dermaguard/agents/safety.py` | `SafetyAgent.review(quality, diagnosis, members, lesion, context, conformal=None, stability=None, uncertainty=None, evidence=None)` | `SafetyReport` | done (Piyush) |
| A6 | Coordinator | `dermaguard/agents/coordinator.py` | `CoordinatorAgent.decide(quality, diagnosis, members, lesion, context, safety)` | `FinalDecision` | done (Piyush) |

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

### A5 Safety (conflict review): triggers
Each trigger has a code and a written justification. `VETO` blocks AUTO_TRIAGE (rule R2); `CAUTION`
is reported but does not block. Thresholds are in `configs/safety_policy.json`; how each was set
(declared or fit out-of-fold to maximise AUTO_TRIAGE at AUTO accuracy ≥ 0.97) is in `docs/PARAMETERS.md`.

| Code | Level | Fires when | Deployed |
|---|---|---|---|
| `model_disagreement` | VETO | the ensemble members disagree on the class | on |
| `conformal_high_risk_not_excluded` | VETO | benign prediction, but the 95% conformal set contains mel, bcc or akiec | on (α 0.05) |
| `unstable_prediction` | VETO | the class switches under at least one of six neutral perturbations | on (τ_flip 1/6) |
| `lesion_suspicion_vs_benign` | VETO | A3 HIGH while A2 predicts a benign class | on |
| `context_risk_vs_benign` | VETO | A4 HIGH, A2 benign, and calibrated P(high-risk) ≥ 0.5 × the referral threshold | on |
| `low_confidence` | VETO | top-2 margin below τ_margin | off (fit to 0) |
| `epistemic_uncertainty` | VETO | ensemble mutual information above τ_mi | off (reported only) |
| `evidence_conflict` | VETO | Dempster–Shafer conflict K between A2/A3/A4 above τ_K, benign prediction | off (shown as concordance) |
| `degraded_image_borderline` | CAUTION | A1 WARN and P(high-risk) ≥ 0.5 × threshold | on |
| `unreliable_lesion_evidence` | CAUTION | A3 could not analyse the lesion | on |

Supporting modules: `dermaguard/conformal.py`, `dermaguard/robustness.py`, `dermaguard/uncertainty.py`,
`dermaguard/evidence.py`. The ablation that justifies each trigger is `reports/level2_ablation.md`.

### A6 Coordinator — documented decision policy
Applied in order; the first rule that fires decides, and `trace` records it:
1. A1 FAIL or ERROR, or no diagnosis → **RE_IMAGE**.
2. A5 VETO → **REFER**.
3. Calibrated P(mel + bcc + akiec) ≥ threshold (`configs/triage_policy.json`, lowered on WARN)
   → **REFER**.
4. Otherwise → **AUTO_TRIAGE**.

`prediction` is always A2's ensemble label (the scored output), even when the decision is
RE_IMAGE or REFER; if no diagnosis is possible at all, the prediction is `nv` (the majority class) so
the CSV stays valid, and the record says the diagnosis failed. `rationale` lists, in order, every
agent's headline, the rule that fired and the Bayes cost ratio implied by the threshold;
`trace["rejected"]` says why each of the other two dispositions was not chosen.

### Audit chain
`dermaguard/audit.py` appends one hash-chained entry per decision (image, metadata, full record,
checkpoints and configs, all as SHA-256). `scripts/12_run_hidden.py --system` writes
`audit_chain.jsonl` and puts the Merkle root in `manifest.json`; `scripts/20_verify_audit.py` verifies it.

## Reporting (final demo)
Correct / incorrect AUTO_TRIAGE (correct = AUTO_TRIAGE and prediction matches the label), number
of REFER and RE_IMAGE, accuracy, macro F1, confusion matrix, class-wise errors:
- `scripts/17_report_level2.py --records <case_records.jsonl> --split <labels.csv>` writes it as markdown;
- the dashboard's **Run summary** (`POST /api/run-summary`) shows the same numbers, computed by the
  same function, for any `submission.csv` plus a labels CSV. Without labels (the hidden set) it shows
  the format check and the decision counts.
