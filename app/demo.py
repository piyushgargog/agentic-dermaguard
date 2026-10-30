"""Level 2 demo app (Streamlit skeleton, Track C round 2 #15).

Upload an image and see the full pipeline for one case:
  Quality report (checks + reasons + retake advice)
  -> Diagnosis top-3 probabilities
  -> Triage decision + reasons (dermaguard.triage.TriagePolicy)
  -> Grad-CAM overlay (only when a real checkpoint is loaded)

Diagnosis is MOCKED (clearly labelled, deterministic pseudo-probabilities)
until a real model.pt is available; drop the checkpoint at runs/*/model.pt
(or set DERMAGUARD_MODEL) and the demo loads it with DiagnosisAgent.load and
enables Grad-CAM. Thresholds come from configs/quality_thresholds.json
(frozen, Track C); if that file does not exist yet the quality section says
so instead of inventing thresholds.

Run on the laptop:  pip install streamlit && streamlit run app/demo.py
The pipeline helpers below import without streamlit so they can be unit
tested; streamlit is only needed for the UI itself.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from dermaguard import DISCLAIMER
from dermaguard.agents.quality import ImageQualityAgent
from dermaguard.io import PROJECT_ROOT, load_rgb
from dermaguard.labels import CLASSES
from dermaguard.schemas import DiagnosisResult
from dermaguard.triage import TriagePolicy

DEFAULT_THRESHOLDS = PROJECT_ROOT / "configs" / "quality_thresholds.json"
POLICY_PATH = PROJECT_ROOT / "configs" / "triage_policy.json"


def find_model() -> Path | None:
    env = os.environ.get("DERMAGUARD_MODEL")
    if env and Path(env).exists():
        return Path(env)
    runs = sorted((PROJECT_ROOT / "runs").glob("*/model.pt"))
    return runs[-1] if runs else None


def mock_probs(image_bytes: bytes) -> np.ndarray:
    """Deterministic stand-in probabilities (NOT a model — demo only)."""
    seed = int(hashlib.sha256(image_bytes).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    p = rng.random(len(CLASSES)) ** 3
    return p / p.sum()


def load_policy() -> tuple[TriagePolicy, bool]:
    """(policy, used_demo_defaults). Falls back to labelled demo defaults
    until scripts/10_fit_triage.py has written configs/triage_policy.json."""
    try:
        return TriagePolicy.load(POLICY_PATH), False
    except Exception:
        return TriagePolicy(tau_risk=0.30, temperature=1.0, tau_margin=0.10), True


def run_pipeline(image_path, thresholds_path=DEFAULT_THRESHOLDS, model_path=None):
    """One case end to end. Returns a plain dict the UI (or a test) renders."""
    image_path = Path(image_path)
    out = {"image_id": image_path.stem, "disclaimer": DISCLAIMER, "mock_diagnosis": True,
           "policy_demo_defaults": False, "gradcam_png": None}
    if not Path(thresholds_path).exists():
        out["error"] = (f"Frozen thresholds not found at {thresholds_path}. "
                        "Run scripts/02_calibrate_quality.py on the train split first.")
        return out

    agent = ImageQualityAgent(thresholds_path=Path(thresholds_path))
    quality = agent.assess(out["image_id"], image_path)
    out["quality"] = quality.to_dict()

    model_path = Path(model_path) if model_path else find_model()
    diagnosis = None
    if model_path is not None:
        from dermaguard.agents.diagnosis import DiagnosisAgent

        dx_agent = DiagnosisAgent.load(model_path)
        diagnosis = dx_agent.predict(out["image_id"], image_path)
        out["mock_diagnosis"] = False
        try:  # Grad-CAM only makes sense with the real model
            from dermaguard.explain import gradcam, overlay

            from torchvision import transforms as T

            from dermaguard.data import cache_view

            # Same pixels the model saw (cache preprocessing + center crop), so the
            # heatmap lines up with the image it is drawn on.
            img = cache_view(load_rgb(image_path))
            size = dx_agent.meta["img_size"]
            shown = T.Compose([T.Resize(round(size * 256 / 224)), T.CenterCrop(size)])(img)
            x = dx_agent.transform(img).unsqueeze(0).to(dx_agent.device)
            cam, _, _ = gradcam(dx_agent.model, x)
            out["gradcam_png"] = overlay(shown, cam)
        except Exception as e:
            out["gradcam_error"] = f"{type(e).__name__}: {e}"
    else:
        probs = mock_probs(image_path.read_bytes())
        diagnosis = DiagnosisResult.from_probs(
            out["image_id"], probs, model="MOCK — no checkpoint found",
            checkpoint_sha256="mock", tta=False)
    out["diagnosis"] = diagnosis.to_dict()
    by_prob = sorted(diagnosis.probabilities.items(), key=lambda kv: -kv[1])
    out["top3"] = [[c, float(p)] for c, p in by_prob[:3]]

    policy, used_defaults = load_policy()
    out["policy_demo_defaults"] = used_defaults
    decision, reasons, numbers = policy.decide(out["quality"], out["diagnosis"])
    out["decision"], out["decision_reasons"], out["numbers"] = decision, reasons, numbers
    return out


def main():
    import streamlit as st

    st.set_page_config(page_title="Agentic DermaGuard — demo", layout="centered")
    st.title("Agentic DermaGuard — Level 2 demo")
    st.caption(DISCLAIMER)
    up = st.file_uploader("Upload a dermoscopic image", type=["jpg", "jpeg", "png"])
    if up is None:
        st.info("Upload an image to run the quality check, diagnosis and triage.")
        return
    import tempfile

    tmp = Path(tempfile.mkdtemp()) / Path(up.name).name  # never write uploads into the repo
    tmp.write_bytes(up.getvalue())
    result = run_pipeline(tmp)
    st.image(str(tmp), caption=result["image_id"], width=400)
    if "error" in result:
        st.error(result["error"])
        return

    q = result["quality"]
    st.subheader(f"Image quality: {q['status']}  (score {q['quality_score']})")
    for reason in q["reasons"]:
        st.write(f"- {reason}")
    for name, check in q["checks"].items():
        st.write(f"`{name}`: {check['value']:.3g} — {check['flag']}")

    st.subheader("Diagnosis (top 3)")
    if result["mock_diagnosis"]:
        st.warning("MOCK diagnosis — no model.pt found. These numbers are placeholders.")
    for cls, p in result["top3"]:
        st.write(f"- {cls}: {p:.2f}")

    st.subheader(f"Triage: {result['decision']}")
    if result["policy_demo_defaults"]:
        st.warning("Demo triage thresholds in use — configs/triage_policy.json not fitted yet.")
    for reason in result["decision_reasons"]:
        st.write(f"- {reason}")

    st.subheader("Grad-CAM")
    if result["gradcam_png"] is not None:
        st.image(result["gradcam_png"], width=400)
    else:
        st.info("Grad-CAM needs the real model; it appears once a checkpoint is loaded.")


if __name__ == "__main__":
    main()
