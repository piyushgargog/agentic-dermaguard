# Rule F6 prep — explain your files (Track C)

Short, honest walkthroughs of `dermaguard/agents/quality.py`
and `dermaguard/agents/retake.py`, in the order a judge would
ask. Read the file top to bottom once; the notes below are the story.

## 1. `dermaguard/agents/quality.py` — "is this photo usable?"

- **Constants first**: per-check thresholds for the spec (glare brightness /
  saturation limits) and the white top-hat glare parameters
  (`GLARE_KERNEL = 15`, `GLARE_RESPONSE = 0.10`) — a highlight must stand out
  from a 15×15 neighbourhood, so uniformly pale skin is not glare.
- **`METRICS` table**: the six checks (blur, exposure_dark, exposure_bright,
  glare, hair, fov), each with a *direction* — for blur/fov a LOW value is
  bad; for the rest a HIGH value is bad. Direction is what lets one rule
  calibrate all six.
- **`compute_metrics(array)`**: pure numbers from pixels — Laplacian variance
  (blur), mean luminance percentiles (exposure), bright+desaturated+top-hat
  mask fraction (glare), dark thin-structure response (hair), non-black
  coverage of the circular field (fov).
- **`ImageQualityAgent.assess_array`**: compares each metric with the frozen
  thresholds → per-check PASS/WARN/FAIL flags, an overall status (worst flag
  wins; unreadable file = ERROR), a 0–1 quality score, and plain-language
  reasons. For every WARN/FAIL it also appends the matching line from
  **`RETAKE_ADVICE`** — one dict, one entry per check.
- **Where thresholds come from** (if asked): `scripts/02` computed the
  train-split percentiles (warn = the 5% tail, fail = the 1% tail, flipped
  for lower-is-worse) and froze them into `configs/quality_thresholds.json`.
  The agent never fits anything at run time.

*Likely question — "why percentiles, not hand-picked numbers?"* Because
"normal" is defined by the training photos themselves; a hand threshold
would be one person's guess, and the same rule works for all six checks.

## 2. `dermaguard/agents/retake.py` — "tell the user how to fix it"

- One job: long-form, plain-language retake guidance per check
  (`GUIDANCE` dict, an `ERROR_GUIDANCE` fallback for unreadable files, and
  `retake_guidance(report)` / `format_guidance()` helpers).
- Deliberately **quality-only**: light, angle, focus, hair, framing. It never
  mentions diseases or treatment — the quality layer must not drift into
  medical advice.
- The short version of the same advice lives in quality.py's
  `RETAKE_ADVICE` (goes into machine-readable reasons); this file is the
  human-length version for the UI/report.

*Likely question — "why two lengths?"* The JSONL pipeline needs one line per
reason; a person at a camera needs steps. Same source idea, two audiences.
