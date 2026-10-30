# Day 1 task board (deadline 20:00, target submit 19:00)

Full technical plan: `docs/PLAN.md`. Each track has a GitHub issue with the exact spec (#1 to #4). Each track **owns** the files listed against it, so edit only those and pull often. **Workflow: branch, then PR to `main` only. No direct pushes, no force pushes.**

Status: ✅ written · ⬜ to do (by the track owner's agent)

## Track A: Model / Kaggle  (owner: @PrateekSharma8800, issue #2)
Owns: `scripts/04_train_diagnosis.py` ✅, `scripts/05_predict_diagnosis.py` ✅, `dermaguard/agents/diagnosis.py` ✅, `dermaguard/data.py` ✅, `notebooks/kaggle_train.ipynb` ⬜, `configs/train_*.json` ✅
1. **Now:** Kaggle account (phone-verified), new notebook with **GPU T4 + Internet ON**. Attach the public dataset `kmader/skin-cancer-mnist-ham10000`.
2. When Track B shares `train.csv`, `val.csv`, `md5.csv`: upload them plus a zip of this repo as a private Kaggle dataset.
3. MD5-check all 9,815 Kaggle images against `md5.csv`. **Any mismatch → upload the organizer images instead.**
4. Smoke test: `python scripts/04_train_diagnosis.py --config configs/train_effb0.json --image-dirs /kaggle/input/skin-cancer-mnist-ham10000 --cache /kaggle/working/cache --out /kaggle/working/runs --smoke`. Note s/epoch.
5. Full run (same command without `--smoke`). **Must be running by 16:30**, otherwise switch to Colab.
6. `python scripts/05_predict_diagnosis.py --run /kaggle/working/runs/effb0_s42 --image-dirs ... --cache /kaggle/working/cache`
7. Download `model.pt`, `model.sha256`, `train_log.csv`, `val_probs.csv`, `env.txt` and share them with Track D (not via git).
8. If B0 is done by 17:00: same steps with `configs/train_convnext_t.json` (extra result only).

## Track B: Data & leakage audit  (owner: @piyushgargog, issue #1)
Owns: `scripts/01_audit_data.py` ⬜, `data/`
1. **Now:** copy (don't move) the organizer images + CSV into `data/raw/`.
2. `python scripts/01_audit_data.py --raw data/raw --out data/splits`
3. **Blocker for Track A:** send `data/splits/train.csv`, `val.csv`, `md5.csv` to Track A immediately.
4. Check `outputs/audit/audit.json`: counts 7,815/2,000, 7 classes, unreadable files, **lesion_id overlap train↔val**, duplicates. Post the key numbers in the team chat.
5. Then help Track C review the quality montages.

## Track C: Image Quality Agent  (owner: @arvindkushwaha55, issue #3)
Owns: `dermaguard/agents/quality.py` ✅, `dermaguard/io.py` ✅, `scripts/02_calibrate_quality.py` ⬜, `scripts/03_quality_synthetic_test.py` ⬜, `scripts/06_run_quality.py` ⬜, `configs/quality_thresholds.json`
1. After Track B step 2: `python scripts/02_calibrate_quality.py --split data/splits/train.csv --workers 12`
2. Review the montages in `outputs/quality/montages/`. Do the flagged images really look blurry, dark, glary or hairy? Write any threshold adjustment and its reason into `configs/quality_thresholds.json` (`notes` field).
3. `python scripts/03_quality_synthetic_test.py --n 200`: blur metric should fall monotonically with σ, and FAIL should fire on strong degradations.
4. **Freeze thresholds (commit) BEFORE running on val.**
5. `python scripts/06_run_quality.py --split data/splits/val.csv` and give the outputs to Track D.

## Track D: Orchestrator, evaluation, submission  (owner: @vaibhavparmarog, issue #4)
Owns: `dermaguard/orchestrator.py` ⬜, `dermaguard/metrics.py` ⬜, `scripts/07_orchestrate.py` ⬜, `scripts/08_evaluate.py` ⬜, `scripts/09_submit.py` ⬜, `configs/api.json` (local only), `reports/day1_summary.md`
1. **Now:** get the API endpoint, auth and payload format from the organizers' WhatsApp group. Put the endpoint in `configs/api.json` (git-ignored) and the token in env var `JAI_API_TOKEN`.
2. When Track A's `val_probs.csv` and Track C's val quality output arrive: `python scripts/07_orchestrate.py`, then `python scripts/08_evaluate.py`
3. Write `reports/day1_summary.md` from `outputs/metrics/metrics.json`. Use **only measured numbers**, and include the lesion-disjoint subset.
4. `python scripts/09_submit.py --dry-run`. The whole team reviews `outputs/submission/payload.json`, then **one** live submit by 19:00.

## Gates
| Time | Check | If not met |
|---|---|---|
| 16:30 | B0 training running | Switch to Colab |
| 17:30 | `val_probs.csv` exists | Frozen-feature + logistic regression fallback on CPU |
| 18:30 | `payload.json` ready | Submit with whatever metrics exist |
| 19:15 | Submitted | Escalate, everyone on submission |

## Rules
- Never commit data, checkpoints or tokens (`.gitignore` handles it, but double-check `git status`).
- No tuning anything on val. Quality thresholds come from train. The model ships its final epoch.
- No invented clinical thresholds or unmeasured numbers in the report.
