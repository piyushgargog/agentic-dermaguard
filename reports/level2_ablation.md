# Level 2: six-agent ablation (eval, out-of-fold)

Generated from `outputs/safety/safety_report.json` by the fit in `scripts/18_fit_safety.py`. Every row is
out-of-fold (lesion-grouped 2-fold cross-fitting). The prediction (and so accuracy 0.8852 / macro F1 0.8471) is the same
in every row; only the triage decision changes. Target: AUTO_TRIAGE accuracy >= 0.97 (declared).

| Step | AUTO_TRIAGE | correct | incorrect | AUTO accuracy | REFER | RE_IMAGE |
|---|---|---|---|---|---|---|
| A1+A2 + triage (no safety) | 1244 | 1195 | 49 | 0.9606 | 570 | 128 |
| + model disagreement | 1185 | 1153 | 32 | 0.9730 | 629 | 128 |
| + conformal set (alpha 0.05) | 1181 | 1149 | 32 | 0.9729 | 633 | 128 |
| + low confidence, top-2 margin (fit) | 1178 | 1148 | 30 | 0.9745 | 636 | 128 |
| + prediction instability (declared rule) | 1174 | 1148 | 26 | 0.9779 | 640 | 128 |
| + A3 lesion analysis | 1165 | 1140 | 25 | 0.9785 | 649 | 128 |
| + A4 context | 1155 | 1133 | 22 | 0.9810 | 659 | 128 |

Safety triggers fired (final configuration, out-of-fold):

- `unreliable_lesion_evidence`: 559
- `model_disagreement`: 373
- `degraded_image_borderline`: 174
- `conformal_high_risk_not_excluded`: 165
- `unstable_prediction`: 162
- `context_risk_vs_benign`: 57
- `lesion_suspicion_vs_benign`: 19

Deployed safety policy: `{"tau_margin": 0.0, "context_margin": 0.5, "use_disagreement": true, "use_conformal": true, "tau_flip": 0.1667, "tau_mi": 0.0, "tau_conflict": 0.0}`; conformal qhat 0.8114 (alpha 0.05).

Agent-level measures on eval: A2 ensemble macro AUC 0.978; A3 lesion suspicion AUC 0.781 (1,383/1,942 images scored;
the rest flagged unreliable); A4 context prior AUC 0.781; epistemic uncertainty (MI) error-detection AUROC 0.849;
prediction instability: 162 cases (8.3%) switch class under at least one small perturbation, 54% of them correct vs 88.5% overall.

Honest notes: the instability rule was declared as "switches under any one of the six perturbations" (tau_flip = 1/6), but a rounding bug (stored 0.1667 vs 1/6 = 0.16666...) made it require two switches until 31 Oct; the fixed comparison applies the declared rule and removes 4 more wrong AUTO_TRIAGE (26 -> 22) at the cost of 1 correct one. The Dempster-Shafer conflict threshold fit to 0 (off) because the target was already met, so the
fusion is reported as a concordance score, not used as a veto. Epistemic MI is reported, not used as a veto: its
fitted threshold missed the target out-of-fold, while the top-2 margin generalized.

![risk-coverage](../outputs/safety/risk_coverage.png) (regenerate with scripts/18; outputs are not committed).
