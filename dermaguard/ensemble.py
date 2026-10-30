"""Ensemble Diagnosis Agent: several fine-tuned runs averaged, with TTA and an optional
class-bias correction. It reproduces the stream the Day 1 eval numbers were computed on
(scripts/05 TTA columns -> 14 equal-weight average -> 13 bias), so single images scored
here match the val pipeline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .agents.diagnosis import DiagnosisAgent
from .data import cache_short_side, cache_view
from .io import load_rgb
from .labels import CLASSES
from .schemas import DiagnosisResult

EPS = 1e-7


class EnsembleDiagnosisAgent:
    def __init__(self, run_dirs, class_bias_path=None, tta: bool = True, device: str | None = None):
        self.agents = [DiagnosisAgent.load(Path(r) / "model.pt", device=device) for r in run_dirs]
        if not self.agents:
            raise ValueError("no model runs given")
        self.tta = tta
        self.bias = None
        if class_bias_path and Path(class_bias_path).exists():
            cfg = json.loads(Path(class_bias_path).read_text())
            if bool(cfg.get("tta")) != tta:
                raise ValueError(f"{class_bias_path} was fit with tta={cfg.get('tta')}, ensemble uses tta={tta}")
            self.bias = np.array([cfg["bias"][c] for c in CLASSES], dtype=float)
        self.name = "+".join(a.meta["model"] for a in self.agents) + ("+tta" if tta else "") + \
            ("+bias" if self.bias is not None else "")
        # Same identifier scripts/14_ensemble_probs.py writes for the run combination.
        self.sha = hashlib.sha256("|".join(a.sha for a in self.agents).encode()).hexdigest()

    @property
    def explain_agent(self) -> DiagnosisAgent:
        """The model Grad-CAM is drawn from (ConvNeXt when present: the strongest single model)."""
        return next((a for a in self.agents if "convnext" in a.meta["model"]), self.agents[0])

    def predict_probs(self, image, tta: bool | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
        """image: PIL RGB (original). Returns (final probs, per-model probs). tta=None uses the
        ensemble's setting; the robustness probe passes False for a cheaper single view."""
        tta = self.tta if tta is None else tta
        views = {}  # one cache view per resolution (B3 @300 uses a larger cache than 224 px models)
        per_model = []
        for agent in self.agents:
            side = cache_short_side(agent.meta["img_size"])
            if side not in views:
                views[side] = cache_view(image, side)
            x = agent.transform(views[side]).unsqueeze(0)
            per_model.append(agent.predict_batch(x, tta=tta)[0].numpy().astype(float))
        p = np.mean(per_model, axis=0)
        if self.bias is not None:
            z = np.log(np.clip(p, EPS, 1.0)) + self.bias
            z -= z.max()
            p = np.exp(z) / np.exp(z).sum()
        return p, per_model

    def predict(self, image_id: str, path) -> tuple[DiagnosisResult, list[dict]]:
        p, per_model = self.predict_probs(load_rgb(path))
        result = DiagnosisResult.from_probs(image_id, p.tolist(), self.name, self.sha, self.tta).validate()
        members = [{"model": a.meta["model"], "checkpoint_sha256": a.sha,
                    "predicted_class": CLASSES[int(q.argmax())], "confidence": float(q.max()),
                    "probabilities": [round(float(x), 6) for x in q]}
                   for a, q in zip(self.agents, per_model)]
        return result, members
