"""The six-agent system in one place: used by the web app and the hidden-set runner.

  A1 quality ─┐
  A2 diagnosis├─► A5 safety (+ conformal set, robustness probe) ─► A6 coordinator
  A3 lesion ──┤
  A4 context ─┘

A1-A4 are independent; A5 reviews all of them; A6 applies the documented policy
(docs/LEVEL2_AGENTS.md). A3 and A4 are loaded when their modules exist (#53, #54); until then
the system runs without them and says so in the output.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from .agents.coordinator import CoordinatorAgent
from .agents.quality import ImageQualityAgent
from .agents.safety import SafetyAgent, SafetyPolicy
from .conformal import ConformalSet
from .ensemble import EnsembleDiagnosisAgent
from .io import PROJECT_ROOT, load_rgb
from .triage import TriagePolicy
from .uncertainty import decompose
from .evidence import EvidenceFusion

CONFIGS = PROJECT_ROOT / "configs"


def _optional_agent(module: str, cls: str):
    try:
        mod = __import__(f"dermaguard.agents.{module}", fromlist=[cls])
        return getattr(mod, cls)()
    except Exception:  # module not merged yet, or its config missing
        return None


class SixAgentSystem:
    def __init__(self, runs, device: Optional[str] = None, robustness: bool = True, diagnosis=None):
        self.quality = ImageQualityAgent(thresholds_path=CONFIGS / "quality_thresholds.json")
        # `diagnosis` lets tests inject a stand-in instead of loading checkpoints.
        self.diagnosis = diagnosis or EnsembleDiagnosisAgent(runs, CONFIGS / "class_bias.json", tta=True, device=device)
        self.triage = TriagePolicy.load(CONFIGS / "triage_policy.json")
        self.conformal = ConformalSet.load(CONFIGS / "conformal.json")
        self.evidence = EvidenceFusion.load(CONFIGS / "evidence.json")
        self.safety = SafetyAgent(self.triage, SafetyPolicy.load(CONFIGS / "safety_policy.json"))
        self.coordinator = CoordinatorAgent(self.triage)
        self.lesion = _optional_agent("lesion", "LesionAnalysisAgent")
        self.context = _optional_agent("context", "ContextAgent")
        self.robustness = robustness and self.safety.policy.tau_flip > 0

    @property
    def agents_available(self) -> dict:
        return {"A1_quality": True, "A2_diagnosis": True, "A3_lesion": self.lesion is not None,
                "A4_context": self.context is not None, "A5_safety": True, "A6_coordinator": True}

    def analyze(self, image_id: str, path, metadata: Optional[dict] = None) -> dict:
        t0 = time.perf_counter()
        path = Path(path)
        quality = self.quality.assess(image_id, path).to_dict()
        diagnosis, members = None, []
        try:
            dx, members = self.diagnosis.predict(image_id, path)
            diagnosis = dx.to_dict()
        except Exception as e:  # unreadable image: A6 re-images, nothing is dropped
            quality.setdefault("reasons", []).append(f"Diagnosis failed: {type(e).__name__}")
        lesion = self.lesion.analyze(image_id, path, quality=quality).to_dict() if self.lesion else None
        context = self.context.assess(image_id, metadata).to_dict() if self.context else None
        conformal = self.conformal.assess(diagnosis["probabilities"]) if (self.conformal and diagnosis) else None
        uncertainty = (decompose([m["probabilities"] for m in members])
                       if members and all("probabilities" in m for m in members) else None)
        stability = None
        if self.robustness and diagnosis:
            from .robustness import probe
            stability = probe(self.diagnosis, load_rgb(path))
        evidence = None
        if self.evidence and diagnosis:
            p_high = self.triage.decide(quality, diagnosis)[2].get("p_high_risk")
            evidence = self.evidence.fuse(p_high, lesion, context)
        safety = self.safety.review(quality, diagnosis, members, lesion, context, conformal=conformal,
                                    stability=stability, uncertainty=uncertainty, evidence=evidence).to_dict()
        final = self.coordinator.decide(quality, diagnosis, members, lesion, context, safety)
        return {"image_id": image_id, "agents_available": self.agents_available,
                "A1_quality": quality, "A2_diagnosis": diagnosis, "A2_members": members,
                "A2_conformal": conformal, "A2_stability": stability, "A2_uncertainty": uncertainty, "evidence_fusion": evidence,
                "A3_lesion": lesion, "A4_context": context, "A5_safety": safety,
                "A6_final": final.to_dict(), "csv_row": final.csv_row(),
                "elapsed_ms": round(1000 * (time.perf_counter() - t0))}
