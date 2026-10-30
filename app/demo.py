"""Level 2 demo app (Streamlit, Track C #15 + ensemble #35).

Upload an image and see the full pipeline for one case:
  Quality report (checks + reasons + retake advice)
  -> Ensemble diagnosis: EVERY checkpoint in runs/*/model.pt is loaded,
     each model's top class is shown side by side (agree / disagree view),
     and the equal-weight average of their probabilities is the diagnosis
  -> Triage decision + reasons (dermaguard.triage.TriagePolicy)
  -> Grad-CAM overlay on the ConvNeXt model (best-effort)

Diagnosis is MOCKED (clearly labelled, deterministic pseudo-probabilities)
only when no checkpoint exists; drop checkpoints at runs/*/model.pt (or set
DERMAGUARD_MODEL to one checkpoint) and the demo loads the real ensemble.
Thresholds come from configs/quality_thresholds.json (frozen, Track C); if
that file does not exist yet the quality section says so instead of
inventing thresholds. An unreadable upload stays an ERROR quality report
with a RE-IMAGE decision — the models are never opened on it.

Run on the laptop:  pip install streamlit && streamlit run app/demo.py
The pipeline helpers below import without streamlit so they can be unit
tested; streamlit is only needed for the UI itself. In the UI the loaded
agents are wrapped in @st.cache_resource so models load exactly once.
"""

from __future__ import annotations

import hashlib
import json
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
CLASS_BIAS_PATH = PROJECT_ROOT / "configs" / "class_bias.json"


def find_models() -> list[Path]:
    """Every checkpoint the ensemble should load, in a stable order."""
    env = os.environ.get("DERMAGUARD_MODEL")
    if env and Path(env).exists():
        return [Path(env)]
    return sorted((PROJECT_ROOT / "runs").glob("*/model.pt"))


def find_model() -> Path | None:
    """Legacy single-model lookup (last checkpoint), kept for compatibility."""
    models = find_models()
    return models[-1] if models else None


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


def model_label(path, agent) -> str:
    """Human label for one ensemble member: run folder + timm backbone."""
    arch = getattr(agent, "meta", {}).get("model", "?")
    return f"{Path(path).parent.name} ({arch})"


def load_agents(paths=None):
    """Load every checkpoint once. Returns (loaded, errors): loaded is a list
    of {"label", "path", "agent"}; errors lists checkpoints that failed."""
    from dermaguard.agents.diagnosis import DiagnosisAgent

    loaded, errors = [], []
    for p in (find_models() if paths is None else paths):
        try:
            agent = DiagnosisAgent.load(p)
            loaded.append({"label": model_label(p, agent), "path": Path(p), "agent": agent})
        except Exception as e:
            errors.append({"path": str(p), "error": f"{type(e).__name__}: {e}"})
    return loaded, errors


def load_class_bias(path=None):
    """(bias vector, tta flag) of the deployed class-prior correction, or (None, False).
    The triage policy was fit on this same stream (TTA + bias), so the demo must use it too."""
    try:
        cfg = json.loads(Path(path or CLASS_BIAS_PATH).read_text())
        return np.array([cfg["bias"][c] for c in CLASSES], dtype=float), bool(cfg.get("tta"))
    except Exception:
        return None, False


def _top3(probs: np.ndarray):
    order = np.argsort(-probs)[:3]
    return [[CLASSES[i], float(probs[i])] for i in order]


def run_ensemble(loaded, image_id, image_path, bias=None, tta=False):
    """Predict with every loaded agent and average the probabilities.

    Returns (ensemble DiagnosisResult | None, per-model rows, agreement):
    agreement is True when every model's top class matches, False when they
    disagree, None when fewer than two models produced a prediction.
    Per-model failures are recorded on the rows, never raised.
    """
    rows, prob_list = [], []
    for entry in loaded:
        try:
            result = entry["agent"].predict(image_id, image_path, tta=tta)
            probs = np.array([result.probabilities[c] for c in CLASSES], dtype=float)
            prob_list.append(probs)
            rows.append({"label": entry["label"],
                         "top1": [result.predicted_class, float(result.confidence)],
                         "top3": _top3(probs), "error": None})
        except Exception as e:
            rows.append({"label": entry["label"], "top1": None, "top3": [],
                         "error": f"{type(e).__name__}: {e}"})
    if not prob_list:
        return None, rows, None
    mean = np.mean(prob_list, axis=0)
    if bias is not None:  # class-prior correction, same math as scripts/13_fit_class_bias.py
        z = np.log(np.clip(mean, 1e-7, 1.0)) + bias
        mean = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    label = f"Ensemble of {len(prob_list)} (equal-weight average{', TTA' if tta else ''}{', bias-corrected' if bias is not None else ''})"
    ensemble = DiagnosisResult.from_probs(
        image_id, mean, model=label, checkpoint_sha256="ensemble", tta=tta).validate()
    tops = {r["top1"][0] for r in rows if r["top1"]}
    agreement = (len(tops) == 1) if len(prob_list) > 1 else None
    return ensemble, rows, agreement


def _gradcam_entry(loaded):
    """Grad-CAM runs on the ConvNeXt member when present, else the first."""
    for entry in loaded:
        if "convnext" in entry["label"].lower():
            return entry
    return loaded[0] if loaded else None


def run_pipeline(image_path, thresholds_path=DEFAULT_THRESHOLDS, model_path=None,
                 model_paths=None, agents=None):
    """One case end to end. Returns a plain dict the UI (or a test) renders.

    ``agents`` may carry pre-loaded agents (the UI passes its
    @st.cache_resource result); otherwise checkpoints are discovered and
    loaded here.
    """
    image_path = Path(image_path)
    out = {"image_id": image_path.stem, "disclaimer": DISCLAIMER, "mock_diagnosis": True,
           "policy_demo_defaults": False, "gradcam_png": None,
           "models": [], "agreement": None, "model_errors": [], "gradcam_model": None}
    if not Path(thresholds_path).exists():
        out["error"] = (f"Frozen thresholds not found at {thresholds_path}. "
                        "Run scripts/02_calibrate_quality.py on the train split first.")
        return out

    agent = ImageQualityAgent(thresholds_path=Path(thresholds_path))
    quality = agent.assess(out["image_id"], image_path)
    out["quality"] = quality.to_dict()

    policy, used_defaults = load_policy()
    out["policy_demo_defaults"] = used_defaults

    if quality.status == "ERROR":
        # Unreadable upload: keep the ERROR report + RE-IMAGE decision; never
        # open a model on a file that could not be decoded.
        out["diagnosis"], out["top3"] = None, []
        decision, reasons, numbers = policy.decide(out["quality"], None)
        out["decision"], out["decision_reasons"], out["numbers"] = decision, reasons, numbers
        return out

    if agents is not None:
        loaded, load_errors = list(agents), []
    else:
        paths = [model_path] if model_path else model_paths
        loaded, load_errors = load_agents(paths)
    out["model_errors"] = load_errors

    diagnosis = None
    if loaded:
        bias, bias_tta = load_class_bias()
        diagnosis, rows, agreement = run_ensemble(loaded, out["image_id"], image_path,
                                                  bias=bias, tta=bias_tta)
        out["models"], out["agreement"] = rows, agreement
        if diagnosis is None:
            out["error"] = ("Every loaded checkpoint failed on this image: "
                            + "; ".join(f"{r['label']}: {r['error']}" for r in rows))
            return out
        out["mock_diagnosis"] = False
        entry = _gradcam_entry(loaded)
        out["gradcam_model"] = entry["label"]
        try:  # Grad-CAM only makes sense with a real model; best-effort
            from dermaguard.explain import gradcam, overlay
            from torchvision import transforms as T

            from dermaguard.data import cache_view

            dx_agent = entry["agent"]
            # Same pixels the model saw (cache preprocessing + center crop), so
            # the heatmap lines up with the image it is drawn on.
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
        out["models"] = [{"label": "MOCK — no checkpoint found",
                          "top1": [diagnosis.predicted_class, float(diagnosis.confidence)],
                          "top3": _top3(probs), "error": None}]
    out["diagnosis"] = diagnosis.to_dict()
    by_prob = sorted(diagnosis.probabilities.items(), key=lambda kv: -kv[1])
    out["top3"] = [[c, float(p)] for c, p in by_prob[:3]]

    decision, reasons, numbers = policy.decide(out["quality"], out["diagnosis"])
    out["decision"], out["decision_reasons"], out["numbers"] = decision, reasons, numbers
    return out


def main():
    import streamlit as st

    @st.cache_resource(show_spinner="Loading ensemble checkpoints…")
    def _cached_agents():
        loaded, _errors = load_agents()
        return loaded

    st.set_page_config(page_title="Agentic DermaGuard — demo", layout="wide")
    st.title("Agentic DermaGuard — Level 2 demo")
    st.caption(DISCLAIMER)
    up = st.file_uploader("Upload a dermoscopic image", type=["jpg", "jpeg", "png"])
    if up is None:
        st.info("Upload an image to run the quality check, the ensemble diagnosis and triage.")
        return
    import tempfile

    tmp = Path(tempfile.mkdtemp()) / Path(up.name).name  # never write uploads into the repo
    tmp.write_bytes(up.getvalue())
    result = run_pipeline(tmp, agents=_cached_agents())
    st.image(str(tmp), caption=result["image_id"], width=400)
    if "error" in result:
        st.error(result["error"])
        return

    q = result["quality"]
    st.subheader(f"Image quality: {q['status']}  (score {q['quality_score']})")
    for reason in q["reasons"]:
        st.write(f"- {reason}")
    for name, check in q["checks"].items():
        v = check["value"]
        st.write(f"`{name}`: {v:.3g} — {check['flag']}" if isinstance(v, (int, float))
                 else f"`{name}`: — — {check['flag']}")

    st.subheader("Ensemble diagnosis — do the models agree?")
    if result["mock_diagnosis"]:
        st.warning("MOCK diagnosis — no model.pt found. These numbers are placeholders.")
    elif result["agreement"] is True:
        st.success(f"Models AGREE — every model's top class is "
                   f"{result['models'][0]['top1'][0]}.")
    elif result["agreement"] is False:
        st.warning("Models DISAGREE on the top class — read the ensemble average "
                   "and the triage decision with care.")
    cols = st.columns(max(1, len(result["models"])))
    for col, row in zip(cols, result["models"]):
        with col:
            st.markdown(f"**{row['label']}**")
            if row["error"]:
                st.error(row["error"])
            else:
                st.write(f"Top: **{row['top1'][0]}** ({row['top1'][1]:.2f})")
                for cls, p in row["top3"]:
                    st.write(f"- {cls}: {p:.2f}")
    for err in result["model_errors"]:
        st.error(f"Checkpoint failed to load — {err['path']}: {err['error']}")

    st.subheader("Ensemble average (top 3)")
    for cls, p in result["top3"]:
        st.write(f"- {cls}: {p:.2f}")

    st.subheader(f"Triage: {result['decision']}")
    if result["policy_demo_defaults"]:
        st.warning("Demo triage thresholds in use — configs/triage_policy.json not fitted yet.")
    for reason in result["decision_reasons"]:
        st.write(f"- {reason}")

    st.subheader("Grad-CAM")
    if result["gradcam_png"] is not None:
        st.image(result["gradcam_png"], width=400,
                 caption=f"Grad-CAM · {result['gradcam_model']}")
    else:
        st.info("Grad-CAM needs the real ensemble; it appears once checkpoints are loaded.")


if __name__ == "__main__":
    main()
