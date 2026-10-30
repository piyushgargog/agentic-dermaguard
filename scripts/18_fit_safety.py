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

MARGINS = np.round(np.arange(0.0, 0.51, 0.02), 2)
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
        mem = [{"model": name, "predicted_class": CLASSES[int(m.loc[r.image_id, [f"tta_p_{c}" for c in CLASSES]].to_numpy(float).argmax())]}
               for m, name in members]
        st = None
        if stab is not None and r.image_id in stab.index:
            row = stab.loc[r.image_id]
            st = {"flip_rate": float(row.flip_rate),
                  "switched_under": [] if pd.isna(row.switched_under) else str(row.switched_under).split("|")}
        out.append({"image_id": r.image_id, "label": r.label, "y": CLASSES.index(r.label), "group": str(r.lesion_id),
                    "probs": p, "quality": quality[r.image_id], "diagnosis": dx, "members": mem,
                    "lesion": lesion.get(r.image_id), "context": context.get(r.image_id), "stability": st})
    return out


def run(cs, triage, sp, conf):
    safety, coord = SafetyAgent(triage, sp), CoordinatorAgent(triage)
    rows = []
    for c in cs:
        cf = conf.assess(c["diagnosis"]["probabilities"]) if conf else None
        s = safety.review(c["quality"], c["diagnosis"], c["members"], c["lesion"], c["context"],
                          conformal=cf, stability=c["stability"]).to_dict()
        f = coord.decide(c["quality"], c["diagnosis"], c["members"], c["lesion"], c["context"], s)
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


def fit(cs, triage, target, base: dict, conf, use_flip: bool):
    """Max AUTO count s.t. AUTO accuracy >= target, over tau_margin (and tau_flip if available)."""
    best = None
    for tf in (FLIPS if use_flip else [0.0]):
        for tm in MARGINS:
            s = summary(run(cs, triage, SafetyPolicy(**{**base, "tau_margin": float(tm), "tau_flip": tf}), conf))
            if s["auto_accuracy"] is not None and s["auto_accuracy"] >= target:
                if best is None or s["auto_triage"] > best[0]:
                    best = (s["auto_triage"], float(tm), tf)
                break  # larger margins only remove more AUTO cases
    if best is None:
        return {"tau_margin": float(MARGINS[-1]), "tau_flip": FLIPS[1] if use_flip else 0.0}
    return {"tau_margin": best[1], "tau_flip": best[2]}


def oof(cs, fold, triage, args, base, fit_params, use_conformal, use_flip):
    parts = []
    for k in (0, 1):
        tr = [c for c, f in zip(cs, fold) if f != k]
        te = [c for c, f in zip(cs, fold) if f == k]
        conf = conformal_for(tr, args.alpha) if use_conformal else None
        params = fit(tr, triage, args.target, base, conf, use_flip) if fit_params else {}
        parts.append(run(te, triage, SafetyPolicy(**{**base, **params}), conf))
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
    fold = np.array([int(hashlib.md5(c["group"].encode()).hexdigest(), 16) % 2 for c in cs])
    has_stab = args.stability is not None

    off = {"use_disagreement": False, "use_conformal": False, "tau_margin": 0.0, "tau_flip": 0.0}
    steps = [("A1+A2 + triage (no safety)", off, False, False, False),
             ("+ model disagreement", {**off, "use_disagreement": True}, False, False, False),
             ("+ conformal set (alpha %.2f)" % args.alpha, {**off, "use_disagreement": True, "use_conformal": True}, False, True, False),
             ("+ low confidence (fit)", {**off, "use_disagreement": True, "use_conformal": True}, True, True, False)]
    if has_stab:
        steps.append(("+ prediction instability (fit)",
                      {**off, "use_disagreement": True, "use_conformal": True}, True, True, True))
    ablation = []
    for name, base, fit_params, use_conf, use_flip in steps:
        df = oof(cs, fold, triage, args, base, fit_params, use_conf, use_flip)
        s = summary(df)
        ablation.append({"step": name, **s})
        print(f"{name:38s} AUTO {s['auto_triage']:5d}  correct {s['auto_correct']:5d}  incorrect {s['auto_incorrect']:3d}"
              f"  AUTO acc {s['auto_accuracy']}  REFER {s['refer']}  RE-IMAGE {s['re_image']}")
    final_df = df

    # Deployed policy on all of eval.
    base = steps[-1][1]
    conf_all = conformal_for(cs, args.alpha)
    params = fit(cs, triage, args.target, base, conf_all, has_stab)
    policy = SafetyPolicy(**{**base, **params})

    # Risk-coverage curve for the deployed configuration, sweeping the low-confidence margin.
    curve = []
    for tm in np.round(np.arange(0.0, 0.81, 0.04), 2):
        s = summary(run(cs, triage, SafetyPolicy(**{**base, **params, "tau_margin": float(tm)}), conf_all))
        curve.append({"tau_margin": float(tm), "coverage": s["auto_triage"] / s["n"],
                      "selective_risk": 1 - s["auto_accuracy"] if s["auto_accuracy"] is not None else None})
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
        ax.set_title("Risk-coverage, deployed six-agent policy (eval)")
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
    Path(args.conformal_out).write_text(json.dumps({"qhat": conf_all.qhat, "alpha": args.alpha,
                                                    "fit_on": args.split, "probs": args.probs}, indent=2))
    print("trigger counts (final OOF):", trig)
    print(f"deployed: {policy.to_dict()} qhat={conf_all.qhat:.4f}")


if __name__ == "__main__":
    main()
