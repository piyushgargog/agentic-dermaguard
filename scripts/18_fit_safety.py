"""Fit the A5 Safety Agent's low-confidence threshold on eval, with lesion-grouped cross-fitting.

The six-agent decision (A1 quality, A2 ensemble, A5 safety, A6 coordinator; A3/A4 when their
outputs are given) is simulated on every eval image. For each of 2 lesion-grouped folds,
tau_margin is fit on the other fold as the smallest value whose AUTO TRIAGE accuracy reaches
--target, then applied to this fold, so every reported count is out-of-fold. The deployed
policy is refit on all of eval and written to configs/safety_policy.json.

Usage:
  python scripts/18_fit_safety.py --probs runs/ens3/val_probs_tta_biascorr.csv \
      --members runs/effb0_s42/val_probs.csv runs/convnext_t_s42/val_probs.csv runs/effb3_s42/val_probs.csv \
      --quality outputs/quality/val_quality.jsonl [--lesion ...jsonl] [--context ...jsonl] --target 0.97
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
from dermaguard.labels import CLASSES
from dermaguard.triage import TriagePolicy

GRID = np.round(np.arange(0.0, 0.51, 0.01), 2)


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
    out = []
    for r in split.itertuples(index=False):
        p = probs.loc[r.image_id, [f"{args.prefix}{c}" for c in CLASSES]].to_numpy(float)
        dx = {"probabilities": dict(zip(CLASSES, p)), "predicted_class": CLASSES[int(p.argmax())],
              "confidence": float(p.max())}
        mem = [{"model": name, "predicted_class": CLASSES[int(m.loc[r.image_id, [f"tta_p_{c}" for c in CLASSES]].to_numpy(float).argmax())]}
               for m, name in members]
        out.append({"image_id": r.image_id, "label": r.label, "group": str(r.lesion_id),
                    "quality": quality[r.image_id], "diagnosis": dx, "members": mem,
                    "lesion": lesion.get(r.image_id), "context": context.get(r.image_id)})
    return out


def run(cs, triage, sp):
    safety, coord = SafetyAgent(triage, sp), CoordinatorAgent(triage)
    rows = []
    for c in cs:
        s = safety.review(c["quality"], c["diagnosis"], c["members"], c["lesion"], c["context"]).to_dict()
        f = coord.decide(c["quality"], c["diagnosis"], c["members"], c["lesion"], c["context"], s)
        rows.append({"image_id": c["image_id"], "label": c["label"], "prediction": f.prediction,
                     "decision": f.decision, "rule": f.trace["rule"], "triggers": "|".join(s["triggers"])})
    return pd.DataFrame(rows)


def summary(df):
    auto = df.decision == "AUTO TRIAGE"
    ok = df.prediction == df.label
    return {"n": len(df), "auto_triage": int(auto.sum()), "auto_correct": int((auto & ok).sum()),
            "auto_incorrect": int((auto & ~ok).sum()),
            "auto_accuracy": float(ok[auto].mean()) if auto.any() else None,
            "refer": int((df.decision == "REFER").sum()), "re_image": int((df.decision == "RE-IMAGE").sum()),
            "accuracy_all": float(ok.mean())}


def fit_tau(cs, triage, target):
    for tau in GRID:
        s = summary(run(cs, triage, SafetyPolicy(tau_margin=float(tau))))
        if s["auto_accuracy"] is not None and s["auto_accuracy"] >= target:
            return float(tau)
    return float(GRID[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="final (ensemble) probs; out-of-fold bias-adjusted")
    ap.add_argument("--prefix", default="tta_p_")
    ap.add_argument("--members", nargs="+", required=True, help="per-model val_probs.csv (tta_p_ columns)")
    ap.add_argument("--quality", required=True)
    ap.add_argument("--lesion", help="A3 outputs (jsonl), optional")
    ap.add_argument("--context", help="A4 outputs (jsonl), optional")
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--triage-policy", default=str(ROOT / "configs/triage_policy.json"))
    ap.add_argument("--target", type=float, default=0.97, help="team-declared AUTO TRIAGE accuracy target")
    ap.add_argument("--policy-out", default=str(ROOT / "configs/safety_policy.json"))
    ap.add_argument("--report-dir", default=str(ROOT / "outputs/safety"))
    args = ap.parse_args()

    triage = TriagePolicy.load(args.triage_policy)
    cs = cases(args)
    fold = np.array([int(hashlib.md5(c["group"].encode()).hexdigest(), 16) % 2 for c in cs])
    base = summary(run(cs, triage, SafetyPolicy(tau_margin=0.0, use_disagreement=False)))
    oof, taus = [], []
    for k in (0, 1):
        tau = fit_tau([c for c, f in zip(cs, fold) if f != k], triage, args.target)
        taus.append(tau)
        oof.append(run([c for c, f in zip(cs, fold) if f == k], triage, SafetyPolicy(tau_margin=tau)))
        print(f"fold {k}: tau_margin={tau}")
    oof = pd.concat(oof)
    final_tau = fit_tau(cs, triage, args.target)

    rep = Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    oof.to_csv(rep / "val_oof_six_agent.csv", index=False)
    trig = oof.loc[oof.triggers != "", "triggers"].str.split("|").explode().value_counts().to_dict()
    report = {"target_auto_accuracy": args.target, "without_safety": base, "oof_with_safety": summary(oof),
              "oof_trigger_counts": trig, "fold_tau_margin": taus,
              "agents_used": {"lesion": bool(args.lesion), "context": bool(args.context)},
              "note": "Out-of-fold (lesion-grouped 2-fold). The target is a team design choice."}
    (rep / "safety_report.json").write_text(json.dumps(report, indent=2))
    Path(args.policy_out).write_text(json.dumps({"policy": SafetyPolicy(tau_margin=final_tau).to_dict(),
                                                 "target_auto_accuracy": args.target, "fit_on": args.split}, indent=2))
    print("without safety :", base)
    print("with safety OOF:", report["oof_with_safety"])
    print("trigger counts :", trig)
    print(f"deployed tau_margin={final_tau} -> {args.policy_out}")


if __name__ == "__main__":
    main()
