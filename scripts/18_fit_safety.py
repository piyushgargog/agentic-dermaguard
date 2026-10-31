"""Fit the A5 Safety Agent on eval with lesion-grouped cross-fitting; ablation + risk-coverage.

The six-agent decision (A1 quality, A2 ensemble, A3/A4 when their outputs are given, A5 safety,
A6 coordinator) is simulated on every eval image. Everything fit is fit on the other fold and
applied to this one, so every reported number is out-of-fold:
  - the conformal threshold qhat (alpha declared up front, default 0.05),
  - tau_margin (low confidence) and tau_flip (instability), chosen to **maximize the number of
    AUTO TRIAGE cases subject to AUTO TRIAGE accuracy >= --target** (selective classification:
    maximum coverage at a fixed selective risk).
The deployed policy is refit on all of eval -> configs/safety_policy.json, configs/conformal.json.

Outputs (outputs/safety/): safety_report.json (ablation table, trigger counts), val_oof_six_agent.csv,
risk_coverage.csv and risk_coverage.png.

Usage:
  python scripts/18_fit_safety.py --probs runs/ens3/val_probs_tta_biascorr.csv \
      --members runs/effb0_s42/val_probs.csv runs/convnext_t_s42/val_probs.csv runs/effb3_s42/val_probs.csv \
      --quality outputs/quality/val_quality.jsonl [--stability outputs/robustness/val_stability.csv] \
      [--lesion ...jsonl] [--context ...jsonl] --target 0.97
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dermaguard.agents.coordinator import CoordinatorAgent
from dermaguard.agents.safety import SafetyAgent, SafetyPolicy
from dermaguard.conformal import ConformalSet, fit_qhat
from dermaguard.labels import CLASSES
from dermaguard.triage import TriagePolicy
from dermaguard.uncertainty import decompose
from dermaguard.evidence import EvidenceFusion
from dermaguard.labels import HIGH_RISK
from sklearn.metrics import roc_auc_score

MARGINS = np.round(np.arange(0.0, 0.51, 0.02), 2)
MI_GRID = [0.0] + [round(x, 3) for x in np.arange(0.05, 0.61, 0.025)]
K_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
FLIP_RULE = round(1 / 6, 4)  # declared: unstable if the class switches under any perturbation
FLIPS = [0.0] + [round(k / 6, 4) for k in range(1, 7)]


def load_jsonl(path):
    if not path:
        return {}
    return {r["image_id"]: r for r in pd.read_json(path, lines=True).to_dict("records")}


def cases(args):
    split = pd.read_csv(args.split)
    probs = pd.read_csv(args.probs).set_index("image_id")
    members = [(pd.read_csv(m).set_index("image_id"), str(pd.read_csv(m, nrows=1)["model"].iloc[0]))
               for m in args.members]
    quality, lesion, context = load_jsonl(args.quality), load_jsonl(args.lesion), load_jsonl(args.context)
    stab = pd.read_csv(args.stability).set_index("image_id") if args.stability else None
    out = []
    for r in split.itertuples(index=False):
        p = probs.loc[r.image_id, [f"{args.prefix}{c}" for c in CLASSES]].to_numpy(float)
        dx = {"probabilities": dict(zip(CLASSES, p)), "predicted_class": CLASSES[int(p.argmax())],
              "confidence": float(p.max())}
        mp = [m.loc[r.image_id, [f"tta_p_{c}" for c in CLASSES]].to_numpy(float) for m, _ in members]
        mem = [{"model": name, "predicted_class": CLASSES[int(q.argmax())]} for q, (_, name) in zip(mp, members)]
        st = None
        if stab is not None and r.image_id in stab.index:
            row = stab.loc[r.image_id]
            st = {"flip_rate": float(row.flip_rate),
                  "switched_under": [] if pd.isna(row.switched_under) else str(row.switched_under).split("|")}
        out.append({"image_id": r.image_id, "label": r.label, "y": CLASSES.index(r.label), "group": str(r.lesion_id),
                    "probs": p, "quality": quality[r.image_id], "diagnosis": dx, "members": mem,
                    "lesion": lesion.get(r.image_id), "context": context.get(r.image_id), "stability": st,
                    "uncertainty": decompose(mp), "high": r.label in HIGH_RISK})
    return out


def p_high(triage, c):
    return triage.decide(c["quality"], c["diagnosis"])[2].get("p_high_risk") if c["quality"]["status"] not in ("FAIL", "ERROR") else None


def fusion_for(cs, triage):
    """Reliability r = 2*AUC - 1 of each source's score for high-risk vs benign, on these cases only."""
    def gini(scores, ys):
        pairs = [(s, y) for s, y in zip(scores, ys) if s is not None]
        if len({y for _, y in pairs}) < 2:
            return 0.0
        return max(0.0, 2 * roc_auc_score([y for _, y in pairs], [s for s, _ in pairs]) - 1)
    ys = [c["high"] for c in cs]
    a2 = [c["p_high"] for c in cs]
    a3 = [None if not c["lesion"] or c["lesion"].get("suspicion_level") == "UNKNOWN" else c["lesion"].get("suspicion_score") for c in cs]
    a4 = [None if not c["context"] or c["context"].get("risk_indicator") == "UNKNOWN" else c["context"].get("risk_score") for c in cs]
    return EvidenceFusion({"A2": gini(a2, ys), "A3": gini(a3, ys), "A4": gini(a4, ys)})


def run(cs, triage, sp, conf, use_a3=True, use_a4=True, fusion=None):
    safety, coord = SafetyAgent(triage, sp), CoordinatorAgent(triage)
    rows = []
    for c in cs:
        cf = conf.assess(c["diagnosis"]["probabilities"]) if conf else None
        lesion = c["lesion"] if use_a3 else None
        context = c["context"] if use_a4 else None
        ev = fusion.fuse(c["p_high"], lesion, context) if (fusion and (use_a3 or use_a4)) else None
        s = safety.review(c["quality"], c["diagnosis"], c["members"], lesion, context,
                          conformal=cf, stability=c["stability"], uncertainty=c["uncertainty"], evidence=ev).to_dict()
        f = coord.decide(c["quality"], c["diagnosis"], c["members"], lesion, context, s)
        rows.append({"image_id": c["image_id"], "label": c["label"], "prediction": f.prediction,
                     "decision": f.decision, "rule": f.trace["rule"], "triggers": "|".join(s["triggers"])})
    return pd.DataFrame(rows)


def summary(df):
    auto = df.decision == "AUTO TRIAGE"
    ok = df.prediction == df.label
    return {"n": len(df), "auto_triage": int(auto.sum()), "auto_correct": int((auto & ok).sum()),
            "auto_incorrect": int((auto & ~ok).sum()),
            "auto_accuracy": round(float(ok[auto].mean()), 4) if auto.any() else None,
            "refer": int((df.decision == "REFER").sum()), "re_image": int((df.decision == "RE-IMAGE").sum()),
            "accuracy_all": round(float(ok.mean()), 4)}


def conformal_for(cs, alpha):
    P = np.stack([c["probs"] for c in cs]); y = np.array([c["y"] for c in cs])
    return ConformalSet(fit_qhat(P, y, alpha), alpha)


def fit(cs, triage, target, base: dict, conf, use_flip: bool, use_mi: bool = False, agents=(True, True), fusion=None):
    """Max AUTO count s.t. AUTO accuracy >= target, jointly over tau_mi (if use_mi, else tau_margin)
    and the Dempster-Shafer conflict threshold (if A3/A4 evidence is in play). The instability
    trigger uses the declared FLIP_RULE, not a fitted value."""
    key, grid = ("tau_mi", MI_GRID) if use_mi else ("tau_margin", MARGINS)
    k_grid = K_GRID if (fusion and any(agents)) else [0.0]
    tf = FLIP_RULE if use_flip else 0.0
    best = None
    for tk in k_grid:
        # Scan from the least strict setting (0 = trigger off) towards stricter ones and stop at the first
        # that meets the target, which keeps the most automation. The margin vetoes more as tau grows;
        # MI vetoes more as tau shrinks, so the two grids are scanned in opposite directions.
        order = sorted(grid) if key == "tau_margin" else sorted(grid, key=lambda v: (v != 0, -v))
        for t in order:
            sp = SafetyPolicy(**{**base, key: float(t), "tau_conflict": float(tk), "tau_flip": tf})
            s = summary(run(cs, triage, sp, conf, *agents, fusion=fusion))
            if s["auto_accuracy"] is not None and s["auto_accuracy"] >= target:
                if best is None or s["auto_triage"] > best[0]:
                    best = (s["auto_triage"], float(t), float(tk))
                break
    if best is None:
        return {key: float(min(v for v in grid if v > 0)), "tau_conflict": 0.0, "tau_flip": tf}
    return {key: best[1], "tau_conflict": best[2], "tau_flip": tf}


def oof(cs, fold, triage, args, base, fit_params, use_conformal, use_flip, use_mi=False, agents=(True, True)):
    parts = []
    for k in (0, 1):
        tr = [c for c, f in zip(cs, fold) if f != k]
        te = [c for c, f in zip(cs, fold) if f == k]
        conf = conformal_for(tr, args.alpha) if use_conformal else None
        fusion = fusion_for(tr, triage) if any(agents) else None
        params = fit(tr, triage, args.target, base, conf, use_flip, use_mi, agents, fusion) if fit_params else {}
        if not fit_params and use_flip:
            params = {"tau_flip": FLIP_RULE}
        parts.append(run(te, triage, SafetyPolicy(**{**base, **params}), conf, *agents, fusion=fusion))
    return pd.concat(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="final (ensemble) probs; out-of-fold bias-adjusted")
    ap.add_argument("--prefix", default="tta_p_")
    ap.add_argument("--members", nargs="+", required=True, help="per-model val_probs.csv (tta_p_ columns)")
    ap.add_argument("--quality", required=True)
    ap.add_argument("--stability", help="outputs/robustness/val_stability.csv (scripts/19), optional")
    ap.add_argument("--lesion", help="A3 outputs (jsonl), optional")
    ap.add_argument("--context", help="A4 outputs (jsonl), optional")
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--triage-policy", default=str(ROOT / "configs/triage_policy.json"))
    ap.add_argument("--target", type=float, default=0.97, help="team-declared AUTO TRIAGE accuracy target")
    ap.add_argument("--alpha", type=float, default=0.05, help="conformal miscoverage, declared")
    ap.add_argument("--policy-out", default=str(ROOT / "configs/safety_policy.json"))
    ap.add_argument("--conformal-out", default=str(ROOT / "configs/conformal.json"))
    ap.add_argument("--report-dir", default=str(ROOT / "outputs/safety"))
    args = ap.parse_args()

    triage = TriagePolicy.load(args.triage_policy)
    cs = cases(args)
    for c in cs:
        c["p_high"] = p_high(triage, c)
    fold = np.array([int(hashlib.md5(c["group"].encode()).hexdigest(), 16) % 2 for c in cs])
    has_stab = args.stability is not None

    off = {"use_disagreement": False, "use_conformal": False, "tau_margin": 0.0, "tau_flip": 0.0}
    has_a3, has_a4 = bool(args.lesion), bool(args.context)
    on = {**off, "use_disagreement": True, "use_conformal": True}
    # (name, base policy, fit thresholds?, conformal?, instability?, epistemic MI?, (A3, A4))
    steps = [("A1+A2 + triage (no safety)", off, False, False, False, False, (False, False)),
             ("+ model disagreement", {**off, "use_disagreement": True}, False, False, False, False, (False, False)),
             ("+ conformal set (alpha %.2f)" % args.alpha, on, False, True, False, False, (False, False)),
             # Head-to-head on eval (out-of-fold, same target): the top-2 margin generalized best
             # (24 wrong AUTO at 97.95%) vs binary disagreement (32, 97.3%) and epistemic MI, whose
             # fitted threshold missed the target out-of-fold (96.85%). MI is therefore reported as
             # an explanation (epistemic vs aleatoric), not used as a veto; the margin is fit.
             ("+ low confidence, top-2 margin (fit)", on, True, True, False, False, (False, False))]
    if has_stab:
        steps.append(("+ prediction instability (declared rule)", on, True, True, True, False, (False, False)))
    if has_a3:
        steps.append(("+ A3 lesion analysis", on, True, True, has_stab, False, (True, False)))
    if has_a4:
        steps.append(("+ A4 context", on, True, True, has_stab, False, (has_a3, True)))
    ablation = []
    for name, base, fit_params, use_conf, use_flip, use_mi, agents in steps:
        df = oof(cs, fold, triage, args, base, fit_params, use_conf, use_flip, use_mi, agents)
        s = summary(df)
        ablation.append({"step": name, **s})
        print(f"{name:38s} AUTO {s['auto_triage']:5d}  correct {s['auto_correct']:5d}  incorrect {s['auto_incorrect']:3d}"
              f"  AUTO acc {s['auto_accuracy']}  REFER {s['refer']}  RE-IMAGE {s['re_image']}")
    final_df = df

    # Deployed policy on all of eval.
    base = steps[-1][1]
    final_agents = steps[-1][6]
    conf_all = conformal_for(cs, args.alpha)
    fusion_all = fusion_for(cs, triage) if any(final_agents) else None
    params = fit(cs, triage, args.target, base, conf_all, has_stab, False, final_agents, fusion_all)
    policy = SafetyPolicy(**{**base, **params})

    # Risk-coverage curve for the deployed configuration, sweeping the top-2 margin threshold
    # (0 = trigger off, i.e. the most automation).
    curve = []
    for tm in np.round(np.arange(0.0, 0.81, 0.04), 2):
        d = run(cs, triage, SafetyPolicy(**{**base, **params, "tau_margin": float(tm)}), conf_all, *final_agents,
                fusion=fusion_all)
        s = summary(d)
        # Extra columns feed the dashboard's capacity planner (GET /api/operating-curve).
        curve.append({"tau_margin": float(tm), "coverage": s["auto_triage"] / s["n"],
                      "selective_risk": 1 - s["auto_accuracy"] if s["auto_accuracy"] is not None else None,
                      "n": s["n"], "auto_triage": s["auto_triage"], "refer_rate": s["refer"] / s["n"],
                      "re_image_rate": s["re_image"] / s["n"],
                      "auto_high_risk": int(((d.decision == "AUTO TRIAGE") & d.label.isin(HIGH_RISK)).sum())})
    rep = Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curve).to_csv(rep / "risk_coverage.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        c = pd.DataFrame(curve)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(c.coverage, c.selective_risk, marker=".")
        ax.axhline(1 - args.target, ls="--", lw=1, color="grey")
        ax.set_xlabel("Coverage (share of cases AUTO TRIAGED)")
        ax.set_ylabel("Selective risk (AUTO TRIAGE error rate)")
        ax.set_title("Risk-coverage: sweeping the low-confidence veto (eval)")
        fig.tight_layout()
        fig.savefig(rep / "risk_coverage.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)

    final_df.to_csv(rep / "val_oof_six_agent.csv", index=False)
    trig = final_df.loc[final_df.triggers != "", "triggers"].str.split("|").explode().value_counts().to_dict()
    report = {"target_auto_accuracy": args.target, "conformal_alpha": args.alpha, "ablation_oof": ablation,
              "oof_trigger_counts": trig, "deployed_policy": policy.to_dict(), "deployed_qhat": conf_all.qhat,
              "agents_used": {"lesion": bool(args.lesion), "context": bool(args.context), "stability": has_stab},
              "note": "Every ablation row is out-of-fold (lesion-grouped 2-fold). Targets/alpha are declared."}
    (rep / "safety_report.json").write_text(json.dumps(report, indent=2))
    Path(args.policy_out).write_text(json.dumps({"policy": policy.to_dict(), "target_auto_accuracy": args.target,
                                                 "fit_on": args.split}, indent=2))
    if fusion_all is not None:
        Path(args.conformal_out).with_name("evidence.json").write_text(json.dumps(
            {"reliability": {k: round(v, 4) for k, v in fusion_all.r.items()},
             "method": "r = 2*AUC - 1 of each source's score for high-risk vs benign, fit on eval",
             "fit_on": args.split}, indent=2))
    Path(args.conformal_out).write_text(json.dumps({"qhat": conf_all.qhat, "alpha": args.alpha,
                                                    "fit_on": args.split, "probs": args.probs}, indent=2))
    print("trigger counts (final OOF):", trig)
    print(f"deployed: {policy.to_dict()} qhat={conf_all.qhat:.4f}")


if __name__ == "__main__":
    main()
