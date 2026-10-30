# Number-source ledger (issue #76)

Every number spoken or shown in `docs/pitch_deck.md` and
`docs/DEMO_SCRIPT.md`, traced to its source. Rule: a number that is not in
this ledger does not go on a slide. All evaluation is on the organizers'
eval set (a development set) unless the row says otherwise; nothing here is
a hidden-set or clinical result.

| # | Value | What it measures | Source file | Section / where | Conditions |
|---|---|---|---|---|---|
| 1 | 7,762 train / 1,942 eval | Dataset size, pack as delivered (brief listed 7,815 / 2,000) | reports/day1_summary.md | "Model and selection disclosure" | Organizer pack as delivered |
| 2 | PASS 1,520 · WARN 294 · FAIL 128 | A1 quality outcomes on eval | reports/day1_summary.md | header counts | Frozen thresholds, applied to all 1,942 eval images |
| 3 | WARN = 5th/95th, FAIL = 1st/99th train percentiles | A1 threshold rule | docs/PARAMETERS.md | A1 table | Train-fit, frozen before any eval run |
| 4 | 0.8852 | Diagnosis accuracy, submitted 3-model ensemble | reports/day1_summary.md | variant table + metrics table | Eval 1,942, out-of-fold bias correction |
| 5 | 0.8477 | Balanced accuracy | reports/day1_summary.md | metrics table | Same as #4 |
| 6 | 0.8471 | Macro F1 | reports/day1_summary.md | metrics table | Same as #4 |
| 7 | 0.9782 | Macro ROC-AUC (one-vs-rest) | reports/day1_summary.md | metrics table | Same as #4 |
| 8 | 0.7617 | Melanoma sensitivity | reports/day1_summary.md | metrics table | Same as #4 |
| 9 | 0.8439 | High-risk (mel+bcc+akiec) sensitivity | reports/day1_summary.md | metrics table | Same as #4 |
| 10 | [0.8678, 0.9025] | 95% CI for accuracy | reports/day1_summary.md | metrics table | Lesion-clustered bootstrap |
| 11 | T = 0.616; ECE 0.136 → 0.035 | Temperature scaling effect | docs/PARAMETERS.md | Triage policy table | OOF-fit (NLL), out-of-fold ECE |
| 12 | alpha 0.05, qhat 0.8114 | Conformal set parameters | configs/conformal.json; reports/level2_ablation.md | config file; ablation footer | Lesion-grouped cross-fitting (per PARAMETERS.md) |
| 13 | tau_risk 0.142; sensitivity 0.958 (CI 0.930–0.980); AUTO 63.0%; NPV 0.987 | Triage policy behaviour | docs/PARAMETERS.md | Triage policy table | OOF-fit to the declared 0.95 sensitivity target |
| 14 | A3 AUC 0.784 | A3 suspicion score, high-risk vs rest | reports/level2_ablation.md | "Agent-level measures" | Eval; 1,431/1,942 images scored, rest flagged unreliable |
| 15 | A4 AUC 0.781 | A4 context prior | reports/level2_ablation.md | "Agent-level measures" | Eval |
| 16 | MI AUROC 0.849 | Epistemic uncertainty (MI) as error detector | reports/level2_ablation.md | "Agent-level measures" | Eval; MI is reported, not used as a veto |
| 17 | 49 → 27 wrong AUTO_TRIAGE; 0.9606 → 0.9766 AUTO accuracy | Six-agent safety ablation, first → final row | reports/level2_ablation.md | ablation table | Out-of-fold, lesion-grouped 2-fold cross-fitting; prediction fixed, only decisions change |
| 18 | Target ≥ 0.97 AUTO accuracy | Declared team target | reports/level2_ablation.md | header | Declared in advance, not fit |
| 19 | 511 firings | Most-fired safety trigger (`unreliable_lesion_evidence`) | reports/level2_ablation.md | "Safety triggers fired" | Final configuration, out-of-fold |
| 20 | AUTO 1,211 (31 incorrect) · REFER 603 · RE_IMAGE 128 | Six-agent system decisions, recorded run | reports/level2_report.md | "Decisions" | Same 1,942 eval cases; that run's prediction accuracy 0.8738 / macro F1 0.8111 (its own headline — not mixed with #4/#6) |
| 21 | Confusion matrix (slide 7) | Submitted ensemble, per-class predictions | reports/day1_summary.md | "Confusion matrix" | Eval 1,942, out-of-fold; copied cell-for-cell and machine-checked against the source |
| 22 | 1.98 s/image; accuracy 0.9; macro F1 0.8591; AUTO 116 (115 correct) · REFER 72 · RE_IMAGE 12 | End-to-end dry run of the event-day hidden-run path | reports/level2_dryrun_report.md | headline + decisions | 200 label-free eval images, labels joined afterwards. **Optimistic — eval was used for fitting** (the report's own label, quoted on slide 8) |
| 23 | DS conflict threshold fit to 0 (off) | Dempster–Shafer fusion is a reported concordance, not a veto | reports/level2_ablation.md | "Honest notes" | Target already met without it |
| 24 | Instability rule adds no AUTO gain | Prediction-instability veto assessment | reports/level2_ablation.md | "Honest notes" | Its cases are already vetoed by disagreement + conformal |

Deliberately NOT used:

- PARAMETERS.md's A5 row "49 → 30, 0.961 → 0.975" — the earlier A5-only fit,
  superseded by the final six-agent ablation (#17). The deck cites #17.
- Any A3 number from before the final fit (e.g. synthetic-fixture scores) —
  fixtures demonstrate behaviour, they are not results.
- A hidden-set score — does not exist until the 10:00 run; slide 10 is blank
  by design (issue #76).
