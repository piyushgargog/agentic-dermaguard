"""A5 Safety + A6 Coordinator: each trigger and each policy rule on hand-built inputs."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.agents.coordinator import CoordinatorAgent
from dermaguard.agents.safety import SafetyAgent, SafetyPolicy
from dermaguard.labels import CLASSES
from dermaguard.triage import TriagePolicy

TRIAGE = TriagePolicy(tau_risk=0.3, temperature=1.0, warn_risk_scale=0.5)


def dx(top, p_top, rest=None):
    probs = {c: (1 - p_top) / (len(CLASSES) - 1) for c in CLASSES}
    probs[top] = p_top
    if rest:
        probs.update(rest)
    s = sum(probs.values())
    probs = {c: v / s for c, v in probs.items()}
    pred = max(probs, key=probs.get)
    return {"probabilities": probs, "predicted_class": pred, "confidence": probs[pred]}


def q(status="PASS"):
    return {"image_id": "x", "status": status, "reasons": [f"{status} reason"]}


def agree(c):
    return [{"model": "a", "predicted_class": c}, {"model": "b", "predicted_class": c}]


def run(quality, d, members=None, lesion=None, context=None, policy=None):
    s = SafetyAgent(TRIAGE, policy or SafetyPolicy(tau_margin=0.0)).review(quality, d, members, lesion, context).to_dict()
    return s, CoordinatorAgent(TRIAGE).decide(quality, d, members, lesion, context, s)


def test_clear_benign_is_auto_triage():
    s, f = run(q(), dx("nv", 0.95), agree("nv"))
    assert s["level"] == "OK" and f.decision == "AUTO TRIAGE" and f.trace["rule"] == "R4"
    assert f.csv_row() == {"image_id": "x", "prediction": "nv", "decision": "AUTO_TRIAGE"}


def test_quality_fail_reimages_but_keeps_prediction():
    s, f = run(q("FAIL"), dx("mel", 0.9), agree("mel"))
    assert f.decision == "RE-IMAGE" and f.trace["rule"] == "R1" and f.prediction == "mel"
    assert f.csv_row()["decision"] == "RE_IMAGE"


def test_model_disagreement_vetoes():
    s, f = run(q(), dx("nv", 0.95), [{"model": "a", "predicted_class": "nv"}, {"model": "b", "predicted_class": "bkl"}])
    assert "model_disagreement" in s["triggers"] and s["veto"] and f.decision == "REFER" and f.trace["rule"] == "R2"


def test_lesion_suspicion_vs_benign_vetoes():
    lesion = {"suspicion_level": "HIGH", "suspicion_score": 0.9, "reliability_flags": []}
    s, f = run(q(), dx("nv", 0.95), agree("nv"), lesion=lesion)
    assert "lesion_suspicion_vs_benign" in s["triggers"] and f.decision == "REFER"


def test_context_risk_needs_borderline_probability():
    ctx = {"risk_indicator": "HIGH", "missing_fields": []}
    s, _ = run(q(), dx("nv", 0.97), agree("nv"), context=ctx)          # p_high tiny: no veto
    assert "context_risk_vs_benign" not in s["triggers"]
    s, f = run(q(), dx("nv", 0.70, {"mel": 0.2}), agree("nv"), context=ctx)  # p_high near threshold
    assert "context_risk_vs_benign" in s["triggers"] and f.decision == "REFER"


def test_low_confidence_trigger_respects_threshold():
    d = dx("nv", 0.45, {"bkl": 0.40})
    s, _ = run(q(), d, agree("nv"), policy=SafetyPolicy(tau_margin=0.1))
    assert "low_confidence" in s["triggers"]
    s, _ = run(q(), d, agree("nv"), policy=SafetyPolicy(tau_margin=0.0))
    assert "low_confidence" not in s["triggers"]


def test_high_risk_probability_refers_via_triage_rule():
    s, f = run(q(), dx("mel", 0.8), agree("mel"))
    assert s["level"] == "OK" and f.decision == "REFER" and f.trace["rule"] == "R3"


def test_unreliable_lesion_is_caution_only():
    lesion = {"suspicion_level": "UNKNOWN", "suspicion_score": None, "reliability_flags": ["segmentation_failed"]}
    s, f = run(q(), dx("nv", 0.95), agree("nv"), lesion=lesion)
    assert s["level"] == "CAUTION" and not s["veto"] and f.decision == "AUTO TRIAGE"


def test_rationale_traces_every_agent():
    lesion = {"suspicion_level": "LOW", "suspicion_score": 0.1, "reliability_flags": []}
    ctx = {"risk_indicator": "LOW", "missing_fields": ["age"]}
    _, f = run(q(), dx("nv", 0.95), agree("nv"), lesion=lesion, context=ctx)
    text = " ".join(f.rationale)
    for tag in ("A1", "A2", "A3", "A4", "A5", "R4"):
        assert tag in text, tag
    assert "missing age" in text


def test_one_switch_in_six_fires_the_declared_instability_rule():
    # Regression: tau_flip is stored as round(1/6, 4) = 0.1667 while one switch gives 1/6 = 0.16666...;
    # the raw comparison silently required two switches.
    policy = SafetyPolicy(tau_margin=0.0, tau_flip=round(1 / 6, 4))
    d = dx("nv", 0.95)
    one = {"flip_rate": 1 / 6, "switched_under": ["zoom_in_8%"]}
    s = SafetyAgent(TRIAGE, policy).review(q(), d, agree("nv"), None, None, stability=one).to_dict()
    assert "unstable_prediction" in s["triggers"] and s["veto"]
    none = {"flip_rate": 0.0, "switched_under": []}
    s = SafetyAgent(TRIAGE, policy).review(q(), d, agree("nv"), None, None, stability=none).to_dict()
    assert "unstable_prediction" not in s["triggers"]
