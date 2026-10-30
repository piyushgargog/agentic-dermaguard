# Rule F6 prep — explain your three files (Track C)

Short, honest walkthroughs of `dermaguard/agents/quality.py`,
`dermaguard/agents/retake.py` and `app/demo.py`, in the order a judge would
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

## 3. `app/demo.py` — "the whole pipeline, one upload"

- **Helpers import without streamlit** so they are unit-testable; streamlit
  is imported only inside `main()`.
- **`find_models()`**: every `runs/*/model.pt` (or `$DERMAGUARD_MODEL` for a
  single checkpoint). **`load_agents()`** loads each once and labels it
  `run-folder (backbone)`.
- **`run_pipeline()`**: quality first. ERROR quality (unreadable upload)
  short-circuits to RE-IMAGE *without opening any model*. Otherwise
  **`run_ensemble()`** predicts with every agent, averages probabilities
  with equal weights — the same recipe as the submitted model — and records
  each model's top-3 plus whether all top-1s **agree**.
- **Triage** is `TriagePolicy.decide(quality, ensemble diagnosis)` — the
  demo never invents its own routing.
- **Grad-CAM** runs on the ConvNeXt member (`_gradcam_entry`), drawn on the
  cache-preprocessed pixels the model actually saw, inside try/except:
  explanation is best-effort, never blocks a result.
- **Mock honesty**: only when *no* checkpoint exists does the demo use
  `mock_probs` (seeded by the image hash, so it is deterministic), and the
  UI banners it as MOCK. In `main()`, loaded agents are wrapped in
  `@st.cache_resource` so checkpoints load once per session, and uploads go
  to a temp dir — never into the repo.

*Likely question — "why average probabilities instead of voting?"* Averaging
keeps each model's confidence (a 0.51 vs 0.49 vote hides a near-tie), it is
what the evaluated submission does, and the agree/disagree view still shows
each model's own top class.
