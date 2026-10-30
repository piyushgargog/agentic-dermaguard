"""Render Grad-CAM panels (image | heatmap overlay) for selected cases.

Usage:
  python scripts/11_explain.py --run runs/effb0_s42 --split data/splits/val.csv \
      --image-dirs /content/raw --per-class 3 --out outputs/explain
  python scripts/11_explain.py --run runs/effb0_s42 --split ... --image-dirs ... --ids ISIC_0024306 ISIC_0024307
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw

from dermaguard.agents.diagnosis import DiagnosisAgent
from dermaguard.data import load_split
from dermaguard.explain import gradcam, overlay
from dermaguard.io import load_rgb
from dermaguard.labels import CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing model.pt")
    ap.add_argument("--split", default=str(ROOT / "data/splits/val.csv"))
    ap.add_argument("--image-dirs", nargs="+", required=True)
    ap.add_argument("--ids", nargs="+", help="explicit image_ids")
    ap.add_argument("--per-class", type=int, default=2, help="first N images per true class (sorted ids)")
    ap.add_argument("--out", default=str(ROOT / "outputs/explain"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from torchvision import transforms as T

    agent = DiagnosisAgent.load(Path(args.run) / "model.pt", device=args.device)
    size = agent.meta["img_size"]
    view = T.Compose([T.Resize(round(size * 256 / 224)), T.CenterCrop(size)])  # what the model sees
    df = load_split(args.split, args.image_dirs).sort_values("image_id")
    if args.ids:
        df = df[df["image_id"].isin(args.ids)]
    else:
        df = df.groupby("label", group_keys=False).head(args.per_class)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for r in df.itertuples(index=False):
        img = load_rgb(r.path)
        x = agent.transform(img).unsqueeze(0).to(agent.device)
        cam, k, probs = gradcam(agent.model, x)
        shown = view(img)
        panel = Image.new("RGB", (2 * size, size + 28), "white")
        panel.paste(shown, (0, 28))
        panel.paste(overlay(shown, cam), (size, 28))
        ImageDraw.Draw(panel).text((4, 6), f"{r.image_id}  true={r.label}  pred={CLASSES[k]} ({probs[k]:.2f})",
                                   fill="black")
        dest = out / f"{r.image_id}_gradcam.png"
        panel.save(dest)
        print(dest)


if __name__ == "__main__":
    main()
