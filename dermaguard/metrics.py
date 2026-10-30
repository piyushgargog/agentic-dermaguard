"""Evaluation metrics for the Diagnosis Agent (issue #4, docs/PLAN.md section 9).

Pure measurement: nothing is fit on validation data here. Reports accuracy,
balanced accuracy, macro/weighted F1, per-class precision/recall/F1, the
confusion matrix, one-vs-rest ROC-AUC, melanoma and high-risk sensitivity /
specificity, calibration (ECE + Brier, reusing dermaguard.calibration) and
lesion-clustered bootstrap 95% CIs for accuracy and macro F1. The trivial
majority-class baseline is always computed alongside, as a sanity floor.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

from .calibration import ece as _ece
from .labels import CLASS_TO_IDX, CLASSES, HIGH_RISK

N_CLASSES = len(CLASSES)
HIGH_RISK_IDX = [CLASSES.index(c) for c in CLASSES if c in HIGH_RISK]
MEL_IDX = CLASSES.index("mel")


def _binary_stats(y_true: np.ndarray, y_pred: np.ndarray, positive: set) -> dict:
    """Sensitivity / specificity treating `positive` (class indices) as one group."""
    true_pos = np.isin(y_true, list(positive))
    pred_pos = np.isin(y_pred, list(positive))
    tp = int((true_pos & pred_pos).sum())
    fn = int((true_pos & ~pred_pos).sum())
    tn = int((~true_pos & ~pred_pos).sum())
    fp = int((~true_pos & pred_pos).sum())
    return {
        "n_positive": int(true_pos.sum()),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
    }


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """All headline metrics for integer labels y_true and (N, 7) probabilities
    in CLASSES order."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    assert probs.ndim == 2 and probs.shape == (len(y_true), N_CLASSES)
    y_pred = probs.argmax(1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASSES)), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    row_totals = cm.sum(1, keepdims=True)
    cm_norm = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float), where=row_totals > 0)

    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    auc_per_class = {}
    for i, c in enumerate(CLASSES):
        # ROC-AUC is undefined for a class with no positives or no negatives.
        auc_per_class[c] = (float(roc_auc_score(onehot[:, i], probs[:, i]))
                            if 0 < onehot[:, i].sum() < len(y_true) else None)
    aucs = [v for v in auc_per_class.values() if v is not None]

    majority = int(np.bincount(y_true, minlength=N_CLASSES).argmax())
    majority_pred = np.full_like(y_true, majority)

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=list(range(N_CLASSES)), zero_division=0)),
        "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": np.round(cm_norm, 4).tolist(),
        "roc_auc_per_class": auc_per_class,
        "roc_auc_macro": float(np.mean(aucs)) if aucs else None,
        "melanoma": _binary_stats(y_true, y_pred, {MEL_IDX}),
        "high_risk": _binary_stats(y_true, y_pred, set(HIGH_RISK_IDX)),
        "ece": _ece(probs, y_true),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
        "mean_confidence": float(probs.max(1).mean()) if len(y_true) else None,
        "majority_baseline": {
            "class": CLASSES[majority],
            "accuracy": float(accuracy_score(y_true, majority_pred)),
            "macro_f1": float(f1_score(y_true, majority_pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
        },
    }


def lesion_clustered_bootstrap(y_true: np.ndarray, probs: np.ndarray, groups,
                               n_resamples: int = 1000, seed: int = 0) -> dict:
    """95% CIs for accuracy and macro F1, resampling whole lesion groups
    (lesion_id clusters) with replacement so near-identical images of one
    lesion never straddle the resample boundary."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    groups = np.asarray([str(g) for g in groups])
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inverse == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n_resamples):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        y_hat = probs[idx].argmax(1)
        accs.append(accuracy_score(y_true[idx], y_hat))
        f1s.append(f1_score(y_true[idx], y_hat, average="macro", labels=list(range(N_CLASSES)), zero_division=0))

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"ci_low": float(lo), "ci_high": float(hi)}

    return {
        "method": "lesion-clustered bootstrap",
        "n_resamples": n_resamples,
        "n_groups": int(len(uniq)),
        "accuracy": ci(accs),
        "macro_f1": ci(f1s),
    }


def evaluate(y_true_labels, probs: np.ndarray, groups=None, n_resamples: int = 1000) -> dict:
    """Full evaluation from ground-truth label strings + (N, 7) probabilities.
    Adds bootstrap CIs when lesion groups are given."""
    y_true = np.array([CLASS_TO_IDX[label] for label in y_true_labels], dtype=int)
    out = classification_metrics(y_true, np.asarray(probs, dtype=float))
    if groups is not None:
        out["bootstrap_95ci"] = lesion_clustered_bootstrap(y_true, np.asarray(probs, dtype=float),
                                                           groups, n_resamples=n_resamples)
    return out


def quality_stratified(statuses, y_true_labels, probs: np.ndarray) -> dict:
    """Diagnosis accuracy / macro F1 / mean confidence per quality status:
    the measurable agreement between the two agents (PLAN section 9)."""
    y_true = np.array([CLASS_TO_IDX[label] for label in y_true_labels], dtype=int)
    probs = np.asarray(probs, dtype=float)
    y_pred = probs.argmax(1)
    out = {}
    ordered = list(dict.fromkeys(["PASS", "WARN", "FAIL", "ERROR", *sorted(set(statuses))]))
    for status in ordered:
        m = np.array([s == status for s in statuses])
        if not m.any():
            out[status] = {"n": 0, "accuracy": None, "macro_f1": None, "mean_confidence": None}
            continue
        out[status] = {
            "n": int(m.sum()),
            "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
            "macro_f1": float(f1_score(y_true[m], y_pred[m], average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
            "mean_confidence": float(probs[m].max(1).mean()),
        }
    return out
