"""Near-duplicate image detection (exact MD5 + perceptual dHash).

Same method the data audit uses (scripts/01_audit_data.py): an image is
fingerprinted by the MD5 of its bytes (exact duplicates) and by a 64-bit
difference hash (dHash) of its grayscale content (near duplicates). Two
images are near duplicates when their dHash Hamming distance is small
(default <= 4 bits, the audit's threshold).

Limitations (be honest about them):
  - dHash compares overall brightness layout, not content. Two different
    lesions photographed in the same framing can hash closely, and a heavily
    cropped or rotated copy can hash far apart. A "near" result is a warning
    to look, not proof that two images show the same lesion.
  - Exact MD5 only catches byte-identical files; re-saving the same photo
    as a new JPEG changes the MD5 but usually stays near in dHash.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_MAX_DISTANCE = 4  # bits of 64, as in scripts/01_audit_data.py


def file_md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def image_dhash(path, hash_size: int = 8) -> str:
    """dHash as a hex string. hash_size=8 gives the audit's 64-bit hash
    (same construction as scripts/01); hash_size=16 gives a 256-bit hash."""
    with Image.open(path) as im:
        im.load()
        g = np.asarray(im.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR),
                       dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):0{hash_size * hash_size // 4}x}"


def color_hist(path, bins: int = 16) -> list:
    """Normalized per-channel colour histogram (bins per channel, flattened)."""
    with Image.open(path) as im:
        im.load()
        arr = np.asarray(im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    hists = []
    for c in range(3):
        h, _ = np.histogram(arr[..., c], bins=bins, range=(0, 1))
        hists.append(h / max(h.sum(), 1))
    return np.concatenate(hists).tolist()


def hist_correlation(hist_a, hist_b) -> float:
    a, b = np.asarray(hist_a, float), np.asarray(hist_b, float)
    a, b = a - a.mean(), b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def fingerprint(path) -> dict:
    return {"md5": file_md5(path), "dhash": image_dhash(path)}


def fingerprint_tight(path) -> dict:
    """Fingerprint for the tighter test: MD5 + 256-bit dHash + colour histogram."""
    return {"md5": file_md5(path), "dhash256": image_dhash(path, 16),
            "hist": color_hist(path)}


# Proposed tighter near-duplicate rule (Track C round 2, #15): the audit's
# 64-bit dHash at <= 4 bits flags far too many unrelated dermoscopy images
# (they share a dark vignette + centred lesion layout). A pair is "near" here
# only if BOTH the 256-bit dHash is within 10% of its bits AND the colour
# histograms correlate strongly. Exact MD5 still means exact.
TIGHT_MAX_DISTANCE_256 = 26      # ~10% of 256 bits
TIGHT_MIN_HIST_CORR = 0.90


def classify_pair_tight(fp_a: dict, fp_b: dict,
                        max_distance: int = TIGHT_MAX_DISTANCE_256,
                        min_hist_corr: float = TIGHT_MIN_HIST_CORR) -> dict:
    """Tighter comparison using fingerprint_tight() fingerprints."""
    if fp_a["md5"] == fp_b["md5"]:
        return {"relation": "exact", "hamming256": 0, "hist_corr": 1.0}
    d = hamming(fp_a["dhash256"], fp_b["dhash256"])
    corr = hist_correlation(fp_a["hist"], fp_b["hist"])
    near = d <= max_distance and corr >= min_hist_corr
    return {"relation": "near" if near else "distinct",
            "hamming256": d, "hist_corr": round(corr, 4)}


def hamming(hash_a: str, hash_b: str) -> int:
    return bin(int(hash_a, 16) ^ int(hash_b, 16)).count("1")


def classify_pair(fp_a: dict, fp_b: dict, max_distance: int = DEFAULT_MAX_DISTANCE) -> dict:
    """Compare two fingerprints: exact / near (with distance) / distinct."""
    if fp_a["md5"] == fp_b["md5"]:
        return {"relation": "exact", "hamming": 0}
    d = hamming(fp_a["dhash"], fp_b["dhash"])
    return {"relation": "near" if d <= max_distance else "distinct", "hamming": d}


class DuplicateIndex:
    """Fingerprint store: check a new image against everything already seen."""

    def __init__(self, max_distance: int = DEFAULT_MAX_DISTANCE):
        self.max_distance = max_distance
        self._entries = {}  # image_id -> fingerprint

    def add(self, image_id: str, path) -> dict:
        fp = fingerprint(path)
        self._entries[image_id] = fp
        return fp

    def add_fingerprint(self, image_id: str, fp: dict):
        self._entries[image_id] = fp

    def check(self, image_id: str, path) -> dict:
        """Classify `path` against the index (the image itself is NOT added).

        Returns {"image_id", "relation", "matched_id", "hamming"} where
        relation is "exact" | "near" | "distinct" and matched_id/hamming
        describe the closest indexed image (None when the index is empty).
        """
        fp = fingerprint(path)
        best = {"image_id": image_id, "relation": "distinct",
                "matched_id": None, "hamming": None}
        for other_id, other_fp in self._entries.items():
            if other_id == image_id:
                continue
            r = classify_pair(fp, other_fp, self.max_distance)
            if r["relation"] == "exact":
                return {"image_id": image_id, "relation": "exact",
                        "matched_id": other_id, "hamming": 0}
            if best["hamming"] is None or r["hamming"] < best["hamming"]:
                best = {"image_id": image_id,
                        "relation": "near" if r["hamming"] <= self.max_distance else "distinct",
                        "matched_id": other_id, "hamming": r["hamming"]}
        return best

    def __len__(self):
        return len(self._entries)


def find_duplicate_pairs(items, max_distance: int = DEFAULT_MAX_DISTANCE) -> list:
    """All exact/near pairs within [(image_id, path), ...] (for split audits)."""
    fps = [(iid, fingerprint(p)) for iid, p in items]
    pairs = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            r = classify_pair(fps[i][1], fps[j][1], max_distance)
            if r["relation"] != "distinct":
                pairs.append({"a": fps[i][0], "b": fps[j][0], **r})
    return pairs
