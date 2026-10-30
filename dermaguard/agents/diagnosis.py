"""Diagnosis Agent: 7-class HAM10000 classifier (timm backbone, fine-tuned)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..labels import CLASSES
from ..schemas import DiagnosisResult


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(name: str, pretrained: bool, drop_path: float = 0.0):
    import timm

    kwargs = {"drop_path_rate": drop_path} if drop_path else {}
    return timm.create_model(name, pretrained=pretrained, num_classes=len(CLASSES), **kwargs)


class DiagnosisAgent:
    """Wraps a trained checkpoint. Torch/timm are imported lazily so the rest of the
    pipeline (quality agent, orchestrator, evaluation) runs without them."""

    def __init__(self, model, meta: dict, sha: str, device: str):
        self.model, self.meta, self.sha, self.device = model, meta, sha, device
        from ..data import build_transforms

        self.transform = build_transforms(meta["img_size"], train=False)

    @classmethod
    def load(cls, ckpt_path, device: str | None = None) -> "DiagnosisAgent":
        import torch

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        meta = ckpt["meta"]
        assert meta["classes"] == CLASSES, "Checkpoint class order differs from labels.CLASSES"
        model = build_model(meta["model"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        return cls(model, meta, sha256_file(ckpt_path), device)

    def predict_batch(self, x, tta: bool = False):
        """x: normalized float tensor (B,3,H,W). Returns softmax probs (B,7) on CPU."""
        import torch

        x = x.to(self.device, non_blocking=True)
        with torch.no_grad(), torch.autocast(self.device, enabled=self.device == "cuda"):
            views = [x] + ([x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [])
            probs = torch.stack([self.model(v).float().softmax(1) for v in views]).mean(0)
        return probs.cpu()

    def predict(self, image_id: str, path, tta: bool = False) -> DiagnosisResult:
        from ..data import cache_short_side, cache_view
        from ..io import load_rgb

        x = self.transform(cache_view(load_rgb(path), cache_short_side(self.meta["img_size"]))).unsqueeze(0)
        probs = self.predict_batch(x, tta=tta)[0].tolist()
        return DiagnosisResult.from_probs(image_id, probs, self.meta["model"], self.sha, tta).validate()


def results_from_probs_csv(csv_path, tta: bool = False) -> dict:
    """Rebuild DiagnosisResults from scripts/05 output (used on the CPU-only machine)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    prefix = "tta_p_" if tta else "p_"
    cols = [prefix + c for c in CLASSES]
    out = {}
    for row in df.itertuples(index=False):
        r = row._asdict()
        out[r["image_id"]] = DiagnosisResult.from_probs(
            r["image_id"], [r[c] for c in cols], r["model"], r["checkpoint_sha256"], tta
        ).validate()
    return out
