"""A6 Coordinator Agent: applies the documented decision policy to all agent outputs.

Policy (docs/LEVEL2_AGENTS.md), first matching rule decides:
  R1  A1 FAIL or ERROR, or no diagnosis       -> RE-IMAGE
  R2  A5 Safety VETO                          -> REFER
  R3  calibrated P(mel+bcc+akiec) >= threshold
      (configs/triage_policy.json; lowered when A1 is WARN) -> REFER
  R4  otherwise                               -> AUTO TRIAGE

The prediction is always A2's ensemble label (the scored output), whatever the decision.
`rationale` gives every agent's headline, then the rule that fired; `trace` keeps the numbers.
"""

from __future__ import annotations

from typing import Optional

from ..labels import CLASS_NAMES
from ..schemas import FinalDecision


class CoordinatorAgent:
    def __init__(self, triage_policy):
        self.triage = triage_policy

    def decide(self, quality: dict, diagnosis: Optional[dict], members: Optional[list] = None,
               lesion: Optional[dict] = None, context: Optional[dict] = None,
               safety: Optional[dict] = None) -> FinalDecision:
        image_id = quality.get("image_id", "unknown")
        status = quality.get("status", "ERROR")
        rationale = [f"A1 Image Quality: {status}" + (f" — {quality['reasons'][0]}" if quality.get("reasons") else "")]
        trace = {"quality_status": status}

        pred = diagnosis["predicted_class"] if diagnosis else None
        if diagnosis:
            rationale.append(f"A2 Diagnosis: {CLASS_NAMES[pred]} ({pred}) with probability {diagnosis['confidence']:.2f}"
                             + (f"; models: {', '.join(m['predicted_class'] for m in members)}" if members else ""))
            trace.update(prediction=pred, confidence=round(diagnosis["confidence"], 4))
        if lesion:
            score = lesion.get("suspicion_score")
            rationale.append(f"A3 Lesion Analysis: suspicion {lesion['suspicion_level']}"
                             + (f" ({score:.2f})" if score is not None else ""))
            trace["lesion_suspicion"] = lesion["suspicion_level"]
        if context:
            rationale.append(f"A4 Context: risk {context['risk_indicator']}"
                             + (f"; missing {', '.join(context['missing_fields'])}" if context.get("missing_fields") else ""))
            trace["context_risk"] = context["risk_indicator"]
        if safety:
            rationale.append(f"A5 Safety: {safety['level']}"
                             + (f" — {', '.join(safety['triggers'])}" if safety.get("triggers") else ""))
            trace["safety_level"] = safety["level"]

        if status in ("FAIL", "ERROR") or diagnosis is None:
            decision, rule = "RE-IMAGE", "R1"
            rationale.append("R1: the image is not usable, so a new image is requested.")
        elif safety and safety.get("veto"):
            decision, rule = "REFER", "R2"
            rationale.append("R2: the Safety Agent vetoed an automatic decision, so the case goes to an expert.")
        else:
            triage_decision, reasons, numbers = self.triage.decide(quality, diagnosis)
            trace.update({k: numbers[k] for k in ("p_high_risk", "threshold", "implied_cost_ratio") if k in numbers})
            if numbers.get("implied_cost_ratio"):
                rationale.append(f"Decision rule: the referral threshold {numbers['threshold']:.3f} is Bayes-optimal "
                                 f"when a missed malignancy costs {numbers['implied_cost_ratio']:.1f}x an "
                                 "unnecessary referral.")
            if triage_decision == "REFER":
                decision, rule = "REFER", "R3"
                rationale.append("R3: " + reasons[0])
            else:
                decision, rule = "AUTO TRIAGE", "R4"
                rationale.append("R4: " + reasons[0])
        trace["rule"] = rule
        # Question 7 of the audit: why the other two decisions were not chosen.
        rejected = {}
        if decision != "RE-IMAGE":
            rejected["RE-IMAGE"] = f"image quality is {status}, usable for analysis"
        if decision != "REFER":
            rejected["REFER"] = ("no safety veto and P(malignant or pre-malignant) below the referral threshold"
                                 if decision == "AUTO TRIAGE" else "the image must be retaken before any referral")
        if decision != "AUTO TRIAGE":
            rejected["AUTO TRIAGE"] = {"R1": "an unusable image cannot be screened automatically",
                                       "R2": "the Safety Agent vetoed automation",
                                       "R3": "the high-risk probability reached the referral threshold"}[rule]
        trace["rejected"] = rejected
        rationale.append("Not chosen: " + "; ".join(f"{d} ({r})" for d, r in rejected.items()) + ".")
        # RE-IMAGE without a diagnosis still needs a label for the CSV; use the least harmful default.
        prediction = pred or "nv"
        if pred is None:
            rationale.append("No diagnosis was available; the label defaults to nv and the case is re-imaged.")
        return FinalDecision(image_id, prediction, decision, rationale, trace).validate()
