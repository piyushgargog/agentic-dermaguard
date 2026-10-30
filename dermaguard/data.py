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


def normalize_image_id(raw) -> str:
    """Canonical image id for a metadata value or a filename (issue #98).

    Metadata packs are inconsistent: ids arrive as "ISIC_001", "ISIC_001.jpg"
    or "images/ISIC_001.JPG". All denote the file whose stem is "ISIC_001",
    so: trim whitespace, drop any directory part, and drop ONE trailing
    image extension (case-insensitive). Anything else is kept verbatim —
    "my.image.name.jpg" keeps its inner dots ("my.image.name"), and an id
    with a non-image suffix ("ISIC_001.tar") is not silently mangled."""
    s = str(raw or "").strip().replace("\\", "/")
    name = s.rsplit("/", 1)[-1]
    stem, dot, ext = name.rpartition(".")
    if dot and stem and f".{ext.lower()}" in _ID_EXTS:
        return stem
    return name


# Extensions stripped from a metadata id by normalize_image_id: the indexable
# image types plus .webp, which organizers may use even though this pipeline
# does not index webp files itself (issue #98 lists it for metadata ids).
_ID_EXTS = IMG_EXTS | {".webp"}

# Windows/macOS shell artefacts that are never dataset samples (issue #98).
_OS_FILES = {".ds_store", "thumbs.db", "desktop.ini"}


def is_os_junk(path) -> bool:
    """True for OS archive artefacts that are never dataset samples
    (issue #98): anything under a __MACOSX directory, .DS_Store / Thumbs.db /
    desktop.ini, AppleDouble sidecars ("._<name>") and hidden dotfiles. A
    macOS-made zip of a data pack is full of these; treating them as images
    pollutes the index and can shadow real files."""
    p = Path(path)
    if "__MACOSX" in p.parts:
        return True
    return p.name.lower() in _OS_FILES or p.name.startswith("._") or p.name.startswith(".")


def index_images(dirs) -> dict:
    """Map image_id (file stem) -> path for every image under the given directories.

    OS junk (see is_os_junk) is skipped. Two DIFFERENT files with the same
    stem are a data error, never a silent first-wins merge: the walk is
    sorted (deterministic on every filesystem) and a collision raises
    ValueError naming every conflicting stem and its paths (issue #98)."""
    index = {}
    conflicts = {}
    for d in dirs:
        for root, subdirs, files in os.walk(d):
            subdirs.sort()
            for f in sorted(files):
                p = Path(root) / f
                if p.suffix.lower() not in IMG_EXTS or is_os_junk(p):
                    continue
                prev = index.get(p.stem)
                if prev is not None and prev != str(p):
                    conflicts.setdefault(p.stem, [prev]).append(str(p))
                else:
                    index[p.stem] = str(p)
    if conflicts:
        detail = "; ".join(
            f"{stem}: {' vs '.join(paths)}" for stem, paths in sorted(conflicts.items()))
        raise ValueError(f"duplicate image file stems (same id, different files): {detail}")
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


def cache_short_side(img_size: int) -> int:
    """Cache resolution for a model input size: 256 for 224 px models (unchanged), larger
    for bigger inputs so e.g. a 300 px model is not trained on upsampled pixels."""
    return max(CACHE_SHORT_SIDE, round(img_size * 256 / 224))


def _cache_resize(img: Image.Image, short_side: int = CACHE_SHORT_SIDE) -> Image.Image:
    w, h = img.size
    s = short_side / min(w, h)
    return img.resize((round(w * s), round(h * s)), Image.BICUBIC)


def cache_view(img: Image.Image, short_side: int = CACHE_SHORT_SIDE) -> Image.Image:
    """The exact pixels the model was trained and evaluated on: short-side bicubic
    resize + JPEG q95 round trip, as written by build_cache. Single-image inference must
    use this too, or predictions drift from the val numbers (train/serve skew)."""
    import io

    buf = io.BytesIO()
    _cache_resize(img, short_side).save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _cache_one(args):
    src, dst, short_side = args
    if os.path.exists(dst):
        return dst
    _cache_resize(load_rgb(src), short_side).save(dst, quality=95)
    return dst


def build_cache(df: pd.DataFrame, cache_dir, workers: int = 4,
                short_side: int = CACHE_SHORT_SIDE) -> pd.DataFrame:
    """Pre-resize to a fixed short side once; removes the JPEG decode bottleneck.
    Non-default sizes go to a subfolder so they never mix with the 256 px cache."""
    cache_dir = Path(cache_dir)
    if short_side != CACHE_SHORT_SIDE:
        cache_dir = cache_dir / f"s{short_side}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(p, str(cache_dir / f"{i}.jpg"), short_side) for i, p in zip(df["image_id"], df["path"])]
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
