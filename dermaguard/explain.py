"""Grad-CAM for the Diagnosis Agent: where in the image the predicted class came from.

Uses timm's forward_features/forward_head split, so it works for any timm CNN
(EfficientNet, ConvNeXt, ...) without per-architecture layer names or hooks.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def gradcam(model, x, class_idx: int | None = None):
    """x: (1,3,H,W) normalized tensor. Returns (cam HxW in [0,1] at feature resolution
    upsampled to H,W, class_idx, softmax probs)."""
    import torch
    import torch.nn.functional as F

    model.eval()
    feats = model.forward_features(x)
    feats.retain_grad()
    logits = model.forward_head(feats)
    probs = logits.softmax(1)[0].detach()
    if class_idx is None:
        class_idx = int(probs.argmax())
    model.zero_grad(set_to_none=True)
    logits[0, class_idx].backward()
    weights = feats.grad[0].mean(dim=(1, 2), keepdim=True)          # (C,1,1)
    cam = F.relu((weights * feats[0]).sum(0)).detach()               # (h,w)
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.cpu().numpy(), class_idx, probs.cpu().numpy()


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a jet-style heatmap over the image (cam resized to the image size)."""
    heat = Image.fromarray(np.uint8(255 * cam)).resize(img.size, Image.BILINEAR)
    h = np.asarray(heat, dtype=np.float32) / 255.0
    rgb = np.stack([np.clip(1.5 - abs(4 * h - 3), 0, 1),
                    np.clip(1.5 - abs(4 * h - 2), 0, 1),
                    np.clip(1.5 - abs(4 * h - 1), 0, 1)], -1)
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    out = (1 - alpha) * base + alpha * rgb
    return Image.fromarray(np.uint8(255 * np.clip(out, 0, 1)))
