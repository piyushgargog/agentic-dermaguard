"""Fit the Level 2 triage policy on validation data with lesion-grouped cross-fitting.

For each of 2 lesion-grouped folds, temperature T and tau_risk are fit on the other
fold and applied to this one, so every reported number is out-of-fold. tau_risk is
the largest threshold whose high-risk sensitivity (high-risk cases NOT auto-triaged)
meets --target. The deployed policy is then refit on all of val.

Usage:
  python scripts/10_fit_triage.py --probs runs/effb0_s42/val_probs.csv \
      --quality outputs/quality/val_quality.jsonl --split data/splits/val.csv --target 0.95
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

from dermaguard.calibration import apply_temperature, ece, fit_temperature, nll
from dermaguard.labels import CLASS_TO_IDX, CLASSES, HIGH_RISK
from dermaguard.triage import HIGH_RISK_IDX, TriagePolicy

GRID = np.round(np.linspace(0.0, 1.0, 1001), 3)


def lesion_fold(key: str, k: int = 2) -> int:
    return int(hashlib.md5(str(key).encode()).hexdigest(), 16) % k


def load_inputs(args):
    split = pd.read_csv(args.split)
    probs = pd.read_csv(args.probs)
    prefix = "tta_p_" if args.tta else "p_"
    probs = probs[["image_id"] + [prefix + c for c in CLASSES]]
    probs.columns = ["image_id"] + CLASSES
    df = split.merge(probs, on="image_id", how="left", validate="one_to_one")
    if args.quality:
        q = pd.read_json(args.quality, lines=True)[["image_id", "status"]]
        df = df.merge(q, on="image_id", how="left", validate="one_to_one")
        df["status"] = df["status"].fillna("ERROR")
    else:
        print("WARNING: no --quality given; treating every image as PASS")
        df["status"] = "PASS"
    df["y"] = df["label"].map(CLASS_TO_IDX)
    df["high"] = df["label"].isin(HIGH_RISK)
    key = df["lesion_id"].where(df["lesion_id"].notna(), df["image_id"]) if "lesion_id" in df else df["image_id"]
    df["group"] = key.astype(str)
    df["fold"] = df["group"].map(lesion_fold)
    return df


def rates(dec: np.ndarray, high: np.ndarray) -> dict:
    n = len(dec)
    flagged = dec != "AUTO TRIAGE"
    auto = ~flagged
    return {
        "n": int(n),
        "high_risk_sensitivity": float(flagged[high].mean()) if high.any() else None,
        "referral_rate": float((dec == "REFER").mean()),
        "reimage_rate": float((dec == "RE-IMAGE").mean()),
        "auto_triage_rate": float(auto.mean()),
        "auto_triage_npv": float((~high[auto]).mean()) if auto.any() else None,
        "missed_high_risk": int((auto & high).sum()),
    }


def fit_policy(d: pd.DataFrame, args) -> TriagePolicy:
    """T on all rows with a diagnosis; tau_risk = largest grid value meeting the target."""
    P = d[CLASSES].to_numpy(float)
    ok = ~np.isnan(P).any(1)
    T = fit_temperature(P[ok], d["y"].to_numpy()[ok])
    best = 0.0
    for tau in GRID:
        pol = TriagePolicy(tau_risk=float(tau), temperature=T, tau_margin=args.tau_margin,
                           warn_risk_scale=args.warn_scale, target_sensitivity=args.target)
        dec = pol.decide_arrays(d["status"].to_numpy(), P)
        sens = rates(dec, d["high"].to_numpy())["high_risk_sensitivity"]
        if sens is not None and sens >= args.target:
            best = float(tau)
    return TriagePolicy(tau_risk=best, temperature=T, tau_margin=args.tau_margin,
                        warn_risk_scale=args.warn_scale, target_sensitivity=args.target)


def clustered_ci(df: pd.DataFrame, dec: np.ndarray, metric: str, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = df["group"].to_numpy()
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == g)[0] for g in range(len(uniq))]
    high = df["high"].to_numpy()
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        v = rates(dec[idx], high[idx])[metric]
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="val_probs.csv from scripts/05")
    ap.add_argument("--quality", help="val_quality.jsonl from scripts/06")
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--tta", action="store_true", help="use the tta_p_* columns")
    ap.add_argument("--target", type=float, default=0.95, help="team-declared high-risk sensitivity target")
    ap.add_argument("--tau-margin", type=float, default=0.0, help="uncertainty rule; 0 = off")
    ap.add_argument("--warn-scale", type=float, default=0.5)
    ap.add_argument("--policy-out", default=str(ROOT / "configs/triage_policy.json"))
    ap.add_argument("--report-dir", default=str(ROOT / "outputs/triage"))
    args = ap.parse_args()
    rep = Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)

    df = load_inputs(args)
    P = df[CLASSES].to_numpy(float)
    status, high = df["status"].to_numpy(), df["high"].to_numpy()
    print(f"{len(df)} cases, {int(high.sum())} high-risk, quality: {df['status'].value_counts().to_dict()}")

    # Out-of-fold decisions.
    oof = np.empty(len(df), dtype=object)
    oof_cal = np.full_like(P, np.nan)
    folds = []
    for k in (0, 1):
        tr, te = df["fold"] != k, df["fold"] == k
        pol = fit_policy(df[tr], args)
        oof[te.to_numpy()] = pol.decide_arrays(status[te], P[te])
        oof_cal[te.to_numpy()] = apply_temperature(P[te], pol.temperature)
        folds.append({"fold": k, "n_fit": int(tr.sum()), "n_eval": int(te.sum()), **pol.to_dict()})
        print(f"fold {k}: T={pol.temperature:.3f} tau_risk={pol.tau_risk:.3f}")

    ok = ~np.isnan(P).any(1)
    y = df["y"].to_numpy()
    calib = {"nll_raw": nll(P[ok], y[ok]), "nll_oof_scaled": nll(oof_cal[ok], y[ok]),
             "ece_raw": ece(P[ok], y[ok]), "ece_oof_scaled": ece(oof_cal[ok], y[ok])}
    summary = rates(oof, high)
    summary["ci95_high_risk_sensitivity"] = clustered_ci(df, oof, "high_risk_sensitivity")
    summary["ci95_referral_rate"] = clustered_ci(df, oof, "referral_rate")
    per_class = {c: {"n": int((df["label"] == c).sum()),
                     "not_auto_triaged": float((oof[df["label"] == c] != "AUTO TRIAGE").mean())}
                 for c in CLASSES if (df["label"] == c).any()}
    by_quality = {s: rates(oof[status == s], high[status == s]) for s in sorted(set(status))}
    lesion_disjoint = None
    if "lesion_in_train" in df and df["lesion_in_train"].notna().any():
        m = ~df["lesion_in_train"].astype(bool).to_numpy()
        lesion_disjoint = rates(oof[m], high[m])

    # Deployed policy: refit on all of val. The trade-off curve uses its temperature.
    final = fit_policy(df, args)
    curve = []
    for tau in GRID[::10]:
        pol = TriagePolicy(tau_risk=float(tau), temperature=final.temperature, tau_margin=args.tau_margin,
                           warn_risk_scale=args.warn_scale)
        r = rates(pol.decide_arrays(status, P), high)
        curve.append({"tau_risk": float(tau), **r})
    pd.DataFrame(curve).to_csv(rep / "tradeoff_curve.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        c = pd.DataFrame(curve)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(c["referral_rate"] + c["reimage_rate"], c["high_risk_sensitivity"], marker=".")
        ax.axhline(args.target, ls="--", lw=1, color="grey")
        ax.set_xlabel("Fraction of cases not auto-triaged (REFER + RE-IMAGE)")
        ax.set_ylabel("High-risk sensitivity")
        ax.set_title("Triage trade-off (val, in-sample curve)")
        fig.tight_layout()
        fig.savefig(rep / "tradeoff_curve.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)

    df_out = df[["image_id", "label", "status"]].assign(oof_decision=oof)
    df_out.to_csv(rep / "val_oof_decisions.csv", index=False)
    report = {"target_sensitivity": args.target, "note": "All metrics are out-of-fold (lesion-grouped 2-fold "
              "cross-fitting on val). The target is a prototype design choice, not a clinical standard.",
              "oof": summary, "oof_per_class": per_class, "oof_by_quality": by_quality,
              "oof_lesion_disjoint": lesion_disjoint, "calibration": calib, "folds": folds}
    (rep / "triage_report.json").write_text(json.dumps(report, indent=2))
    Path(args.policy_out).write_text(json.dumps({"policy": final.to_dict(), "fit_on": str(args.split),
                                                 "probs": str(args.probs), "tta": args.tta}, indent=2))

    print("\n=== TRIAGE (out-of-fold) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("  calibration:", {k: round(v, 4) for k, v in calib.items()})
    print(f"deployed policy: T={final.temperature:.3f} tau_risk={final.tau_risk:.3f} -> {args.policy_out}")


if __name__ == "__main__":
    main()
