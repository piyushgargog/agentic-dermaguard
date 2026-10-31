# Hidden-Set Runbook — Level 2, 31 Oct, 10:00 AM (200 images)

Owner: Track D (Vaibhav). Backup person: _fill in tonight_ (must be able to
run step 3 alone). Backup machine: the AWS server (the demo deploy) if the
laptop fails; the laptop if AWS fails. Source: issue #60.

**Official upload format** (c-thon.vercel.app/health/L2): file `health_submission.csv`, header
`image_id,predicted_label,decision`, decision `AUTO-TRIAGE` / `RE-IMAGE` / `REFER`, exactly 200 rows.
The runner writes exactly that; upload the file as the system produced it. Deadline 31 Oct 11:59 PM IST.

**Hard rules**
- `data/hidden/` is NEVER committed (it is git-ignored). The submission and
  the manifest are the only artifacts that leave the machine.
- **No supervised retraining on hidden images. Never use their predictions
  as labels.** (Brief rule.)
- Nothing is fitted, tuned, or threshold-adjusted on the hidden set. The
  run uses the frozen configs in `configs/` exactly as they are on `main`.

## 1. What runs

`scripts/12_run_hidden.py --system` drives `dermaguard/pipeline.py`'s
`SixAgentSystem` (A1 quality → A2 ensemble diagnosis with TTA + class bias,
conformal set, uncertainty and stability probe → A3 lesion analysis → A4
context from the metadata → evidence fusion → A5 safety → A6 coordinator)
over every image and writes:

- `outputs/hidden/health_submission.csv` — header exactly
  `image_id,prediction,decision`; decisions in `AUTO_TRIAGE` / `REFER` /
  `RE_IMAGE` (the coordinator's CSV mapping).
- `outputs/hidden/case_records.jsonl` — the full SixAgentSystem record per
  image (all agents' outputs + rationale).
- `outputs/hidden/audit_chain.jsonl` — one hash-chained audit entry per
  image (image, metadata, record, checkpoints and configs as SHA-256).
- `outputs/hidden/manifest.json` — the decision log: checkpoint and config
  hashes, submission sha256, and the audit chain's head and Merkle root.

The command validates the submission in-process (step 3 checks) and exits
non-zero if anything is invalid. Do not upload a file the command rejected.

## 2. Prerequisites (check tonight, not at 09:55)

- [ ] Repo on latest `main`; `git status` clean except ignored files.
- [ ] Python env with `requirements.txt` + torch/timm/torchvision
      (`requirements-train.txt`) installed; `python -c "import torch, timm"` passes.
- [ ] Checkpoints present, one `model.pt` per run dir:
      `runs/effb0_s42/`, `runs/convnext_t_s42/`, `runs/effb3_s42/`.
      (If B3 is not ready, run with the two available runs — the ensemble
      averages whatever `--run` lists; record the change in the manifest
      and tell Piyush BEFORE running, not after.)
- [ ] Configs present in `configs/` (all 8 are hashed into the manifest):
      `quality_thresholds.json`, `class_bias.json`, `triage_policy.json`,
      `conformal.json`, `safety_policy.json`, `lesion_model.json`,
      `context_prior.json`, `evidence.json`.
- [ ] Disk: the hidden pack + `outputs/hidden/` (records are ~10–20 KB per
      image → a few MB for 200).
- [ ] Organizers' upload link/API noted (announced on the day); team login
      works.
- [ ] Metadata schema tolerance (issue #82): the runner normalizes the
      metadata CSV before use — column names case-insensitively with
      aliases (`Age`/`age_approx`/`patient_age` → `age`, `gender` → `sex`,
      `site`/`location`/`anatom_site_general`/`anatom_site`/`body_site` →
      `localization`), sex values `M`/`F` → `male`/`female`, and ISIC site
      names to HAM names where unambiguous (`posterior torso` → `back`,
      `anterior torso` → `trunk`). At the start of every `--metadata` run
      the runner prints one report line, e.g. `metadata columns:
      Age->age, gender->sex, site->localization; unmapped: [...];
      coverage age 198/200, sex 200/200, site 187/200`, plus a loud
      `WARNING` line for any field with 0 coverage (the run continues —
      but if you see a warning, STOP and tell Piyush before submitting:
      it means A4 context is UNKNOWN everywhere). Read the report line
      on the 09:45 smoke run, not for the first time at 10:00.

## 3. Procedure (31 Oct)

**09:30 — receive and verify the pack**
```bash
# unzip the organizers' pack into data/hidden/ (images, any subfolder layout)
ls data/hidden | head
```
1. Put the images in `data/hidden/` and keep the organizers' metadata CSV
   (save its exact path for `--metadata`).
2. Count check happens inside the run command itself: `--metadata` makes
   the runner verify the metadata `image_id` set against the image files
   in both directions and stop on any mismatch. Do not bypass this.

**09:45 — smoke test on 10 images**
```bash
python scripts/12_run_hidden.py --images data/hidden --metadata <metadata.csv> \
    --system --run runs/effb0_s42 runs/convnext_t_s42 runs/effb3_s42 \
    --limit 10 --out-dir outputs/hidden_smoke
```
Check the smoke `health_submission.csv` by eye (10 rows, real class codes, sane
decisions) and note the per-image time it prints — multiply by 200 for the
full-run estimate.

**10:00 — the full run**
```bash
python scripts/12_run_hidden.py --images data/hidden --metadata <metadata.csv> \
    --system --run runs/effb0_s42 runs/convnext_t_s42 runs/effb3_s42 \
    --expected-count 200
```
Expected console end: `submission validation: PASS`, a decisions counter,
and timing. `--expected-count 200` makes the validator require exactly
200 rows.

**Immediately after — independent re-validation**
```bash
python scripts/12_run_hidden.py --images data/hidden \
    --validate outputs/hidden/health_submission.csv --expected-count 200
```
Checks (issue #60, step 3): header exactly `image_id,prediction,decision`;
exactly 200 rows; unique ids; id set identical to the image files;
prediction one of `akiec bcc bkl df mel nv vasc`; decision one of
`AUTO_TRIAGE REFER RE_IMAGE`. An image whose diagnosis failed (unreadable
file) gets `RE_IMAGE` with prediction `nv` (the majority class, so the CSV
stays valid) and its record says "Diagnosis failed": run
`grep -c "Diagnosis failed" outputs/hidden/case_records.jsonl` and tell
Piyush if it is not 0. Never hand-edit the CSV.

**Verify the audit chain**
```bash
python scripts/20_verify_audit.py --chain outputs/hidden/audit_chain.jsonl     --records outputs/hidden/case_records.jsonl --images data/hidden
```
It must print `AUDIT CHAIN INTACT`. Compare `sha256sum outputs/hidden/health_submission.csv`
with the second operator's (#78); upload only when both match. If it does
not print INTACT, STOP — do not upload, do not commit the manifest; find
the first bad entry it names and tell Piyush. For the live demo, the same
check with a forged decision: `python scripts/20_verify_audit.py --chain outputs/hidden/audit_chain.jsonl --tamper-demo`
(the edit is caught by the entry's hash, the next entry's link and the Merkle root).

**Decision log: commit it BEFORE the upload (step 6)**
```bash
cp outputs/hidden/manifest.json reports/hidden_submission_manifest.json
```
The manifest records: mode, timestamp, image count, elapsed time, every
run dir with its checkpoint sha256, sha256 of all 8 decision configs, the
submission's sha256, the validation result, and the audit chain's head and
Merkle root. Commit and push `reports/hidden_submission_manifest.json`
(hashes only, no data) **before** uploading: the commit time then proves
the submitted decisions were fixed before any score came back.

**Upload (when the organizers announce the link; Piyush confirms first)**
- Upload `outputs/hidden/health_submission.csv` via the announced link/API.
- Save the response (screenshot + any response file) next to the outputs;
  post the confirmation in the team chat and on issue #60.
- For the demo: open the dashboard's Run summary with the submission CSV
  (decision counts; with labels, if the organizers release them, every
  number the brief asks for).

## 4. Timing

- Runner overhead measured in the 30 Oct plumbing dry run: negligible
  (0.0002 s/image excluding model inference). Real per-image time is
  dominated by the ensemble: 3 models × TTA on CPU.
- Measured with the real `SixAgentSystem` (3 checkpoints, all six agents,
  stability probe) on the 200-image dry-run pack: **laptop CPU 1.98 s/image
  → 6 m 43 s for 200** (31 Oct 00:26, machine otherwise idle). With the CPU
  shared it took **6.44 s/image → 21 min** (04:22: a Windows background
  service was using ~6 cores). Before 10:00: pause Windows Update, close the
  browser and video calls (and any AI noise-cancel app), run nothing else.
  AWS: measured by Prateek on #79.
- Second operator's machine (2 cores, the section 7 reproduction of the
  real pack): **3.765 s/image → 12 m 33 s for 200** (31 Oct ~05:07–05:20).
  End to end from the pack landing on disk (~05:00) to the validated CSV
  (~05:20) was about 20 minutes.
- If the projected full run exceeds the slot on the laptop, run on AWS
  from the start — do not start on one machine and switch mid-run.

## 5. Troubleshooting

- **`metadata ids do not match image files`** — the pack changed after
  download or the wrong CSV was passed. Re-download, confirm the CSV is
  the one shipped with the images; never edit ids to force a match.
- **`checkpoint not found`** — a run dir lacks `model.pt`. Restore it from
  the run's Drive/AWS copy and check its sha against the manifest of the
  Day 1 runs; if it cannot be restored, drop that `--run` (see step 2)
  and record it.
- **A single image fails diagnosis** — it stays in the records with a null
  diagnosis and decision `RE_IMAGE`, but its submission row fails
  validation (empty prediction). Inspect the file (corrupt? wrong
  format?); if the organizers' file is genuinely unreadable, escalate to
  Piyush/organizers — do not invent a prediction.
- **Validation fails on count** — `--limit` left in the command, or the
  images folder has extra files (e.g. the metadata CSV inside
  `data/hidden/`). Move non-image files out and rerun.
- **Slow run / machine trouble** — switch to the backup machine, rerun
  from scratch (the run is idempotent; outputs are overwritten as a set).
  Never merge rows from two partial runs.
- **Upload link fails** — keep `health_submission.csv` + manifest + response
  evidence; retry per organizers' instructions; the latest valid
  submission is what counts.

## 6. Dry-run record (30 Oct, tonight)

Executed in Luna's environment, which has **no image files, no
checkpoints, and no torch** — so the model stages were stand-ins and the
real-model timing could not be measured there:

- Runner plumbing dry run over 200 eval ids (labels dropped; metadata CSV
  carried no label column): metadata verification passed, 200 full records
  written, `submission.csv` = header + exactly 200 rows, independent
  validation PASS. Diagnosis probabilities were the recorded `val_probs.csv`
  values and decisions came from the real `CoordinatorAgent` + fitted
  `TriagePolicy` — what this proves is the procedure (id match → run →
  format → validation → manifest), not model behaviour on images.
- Update (30 Oct, late): the Drive folder gained the ConvNeXt and B3
  deliverables, so all three checkpoints were downloaded and
  sha256-verified against their `model.sha256` files and the Day 1 report
  (effb0 `aecf26e7…`, convnext_t `f74559f3…`, effb3 `9bc2d0fc…`). The dry
  run was repeated with the real 3-model equal-weight ensemble
  probabilities: decisions AUTO_TRIAGE 151, REFER 49, RE_IMAGE 0,
  validation PASS, and the manifest now carries all three real checkpoint
  hashes. Still missing in that environment: the image files themselves
  and a torch install, so per-image model timing remains a laptop/AWS
  measurement.
- Manifest from that run: `reports/hidden_submission_manifest.json`
  (mode field states the stand-in nature explicitly). The event-day run
  overwrites it with the real one.
- Still to do tonight, on the laptop/AWS where the checkpoints live:
  the `--limit 10` and `--limit 50` smoke runs with the REAL
  SixAgentSystem + checkpoints, and the timing numbers in section 4.

## 7. Second-operator reproduction (issue #78)

**Reference** (Piyush's laptop, 31 Oct 04:22, final `main` after #69, #88, #89 and #90; full
`SixAgentSystem` on the 200-image dry-run pack, real images, all six agents):
`submission.csv` sha256
`dd7de3ff13526b097c6c9f09aabb22f9f2336b1b0660627614eb97aea230f03e`,
decisions AUTO_TRIAGE 117 / REFER 71 / RE_IMAGE 12, audit Merkle root
`f4c6216576152f72cb994bb204bca45997776090b3d1b10ff16d33acb5c0e5f3`.
(The 00:26 reference `9591604f…` is superseded: A3 and the instability rule changed since.)
If any agent or config changes again before 10 AM, Piyush reruns the pack and posts the new sha256 on #78.
The pack is `dermaguard_dryrun_pack.zip` (200 images + `metadata.csv`, no labels), shared by Piyush.

**Runner-only check (Vaibhav, 31 Oct ~03:55): passed, but it is NOT the
reproduction yet.** No images or torch were on that machine, so the model
stages replayed recorded probabilities (section 6). A1 quality, A3, A4 and
A5 did not see pixels, which is why its counts (151 / 49 / 0, sha256
`d672950f…`) differ from the reference. Two such runs were byte-identical,
which shows that the runner, CoordinatorAgent and TriagePolicy are
deterministic. It does not show that a second machine reproduces the real
system.

**Second-operator reproduction (Vaibhav, 31 Oct ~05:07–05:20): DONE —
exact match.** The exact runbook command was run on the real dry-run pack
in a fresh copy of the `main` state the reference was produced on, full
`SixAgentSystem`, all six agents. `submission.csv` sha256
`dd7de3ff13526b097c6c9f09aabb22f9f2336b1b0660627614eb97aea230f03e` —
byte-identical to the reference; decisions AUTO_TRIAGE 117 / REFER 71 /
RE_IMAGE 12; in-process submission validation PASS. The run's audit chain
was verified separately with `scripts/20_verify_audit.py`: 200 entries,
INTACT, Merkle root
`bfe3a1084664e783f816209621003ddca23704e4efdf819785b59fa95875d2e1`. (That
root is over this run's own chain, so it differs from the reference run's
root; the submission bytes are what must match, and they do.) Result also
posted on issue #78.

Lesson already applied: `case_records.jsonl` rationale text changes between
code versions (newer `main` adds the Bayes cost-ratio sentence), so **both
operators run fresh clones of the same `main` commit**, compare sha256, and
only then is the single CSV submitted. Nobody submits on their own.

## 8. Acceptance checklist (issue #60)

- [x] Runbook written (`docs/HIDDEN_RUNBOOK.md`) with the exact commands.
- [x] Runner supports `--metadata` id verification (both directions).
- [x] Runner `--system` mode uses `SixAgentSystem` and writes
      `health_submission.csv` + full case records + manifest.
- [x] Validator implements all step-3 checks, runnable standalone.
- [x] 200-image dry run of the procedure executed and validated (stand-in
      model stages — see section 6 for the exact scope).
- [ ] Real-model timing on AWS (#79).
- [x] Runner determinism on recorded probabilities (issue #78, sha256 d672950f…).
- [x] Real-model run on the laptop: validation PASS, audit chain INTACT, 1.98 s/image idle (00:26), 6.44 s/image with the CPU shared (04:22).
- [x] Second-operator reproduction of the real pack: sha256 equals dd7de3ff… (issue #78, 31 Oct ~05:20 — section 7).
- [x] Audit chain verified on a real run + tamper demo rehearsed
      (issue #87): INTACT, root matched the manifest, tampered decision
      detected at the entry, the next link, and the Merkle root.
- [ ] 31 Oct 10:00 AM: full run, audit verify (INTACT), manifest
      committed BEFORE upload, upload.

## 9. The hidden run (31 Oct)

Pack `health-hidden.zip` (200 images + `records.csv`, no labels; the leak check found 0 overlaps with train and
eval) landed at 10:01. The run used main `00d3c9a` and the three train-only checkpoints, after a 10-image smoke test.

- `health_submission.csv` sha256 `4cb5c15a752627018f3b2b1641ed6f9bab800e1d095601545148ad2fb4bc7408`, validation PASS.
- Decisions: AUTO-TRIAGE 118, REFER 65, RE-IMAGE 17. Metadata coverage: age 198/200, sex 198/200, site 194/200.
- Audit chain INTACT, Merkle root `b722f61fe52d368b772ed6ef9c58dcbd46bcc7f1c97db725bfa65c83042ca561`; the manifest
  (`reports/hidden_submission_manifest.json`) was committed before any upload. Timing 3.1 s per image (620.7 s).
- Per-image evidence for the organizers: `scripts/21_evidence_pack.py`; its index is `reports/hidden_evidence_index.md`.
- The score is computed by the organizers; we have no hidden labels. Our estimate stays the out-of-fold eval
  accuracy 0.885 and macro F1 0.847.
