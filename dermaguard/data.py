"""Split handling, image indexing, resize cache and torch datasets/transforms."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from .io import load_rgb
from .labels import CLASS_TO_IDX, CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CACHE_SHORT_SIDE = 256


def index_images(dirs) -> dict:
    """Map image_id (file stem) -> path for every image under the given directories."""
    index = {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in IMG_EXTS:
                    index.setdefault(p.stem, str(p))
    return index


def load_split(csv_path, image_dirs=None) -> pd.DataFrame:
    """Read a normalized split CSV (image_id,label,lesion_id,...) and resolve paths."""
    df = pd.read_csv(csv_path)
    has_label = "label" in df.columns  # unlabeled (hidden test) splits are allowed
    if has_label:
        assert set(df["label"]) <= set(CLASSES), set(df["label"]) - set(CLASSES)
    if image_dirs:
        index = index_images(image_dirs)
        missing = [i for i in df["image_id"] if i not in index]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images not found, e.g. {missing[:5]}")
        df["path"] = df["image_id"].map(index)
    df["y"] = df["label"].map(CLASS_TO_IDX) if has_label else -1
    return df


def _cache_resize(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = CACHE_SHORT_SIDE / min(w, h)
    return img.resize((round(w * s), round(h * s)), Image.BICUBIC)


def cache_view(img: Image.Image) -> Image.Image:
    """The exact pixels the model was trained and evaluated on: 256px short-side bicubic
    resize + JPEG q95 round trip, as written by build_cache. Single-image inference must
    use this too, or predictions drift from the val numbers (train/serve skew)."""
    import io

    buf = io.BytesIO()
    _cache_resize(img).save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _cache_one(args):
    src, dst = args
    if os.path.exists(dst):
        return dst
    _cache_resize(load_rgb(src)).save(dst, quality=95)
    return dst


def build_cache(df: pd.DataFrame, cache_dir, workers: int = 4) -> pd.DataFrame:
    """Pre-resize to a 256px short side once; removes the JPEG decode bottleneck."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(p, str(cache_dir / f"{i}.jpg")) for i, p in zip(df["image_id"], df["path"])]
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_cache_one, jobs, chunksize=64))
    df = df.copy()
    df["path"] = out
    return df


def build_transforms(img_size: int, train: bool):
    from torchvision import transforms as T

    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            *norm,
        ])
    return T.Compose([T.Resize(round(img_size * 256 / 224)), T.CenterCrop(img_size), *norm])


class LesionDataset:
    """Map-style dataset (module level so it pickles into spawned DataLoader workers)."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.ys = df["y"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_rgb(self.paths[i])), self.ys[i]
