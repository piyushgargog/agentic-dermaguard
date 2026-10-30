"""Normalize organizer splits and audit the data (counts, integrity, leakage).

Writes the split contract used by every other track:
  data/splits/train.csv, val.csv : image_id,label,lesion_id,path,<metadata...>  (+ lesion_in_train on val)
  data/splits/md5.csv            : image_id,split,md5
  outputs/audit/audit.json

Usage:
  python scripts/01_audit_data.py --raw data/raw --out data/splits
  python scripts/01_audit_data.py --raw /kaggle/working/raw --train-csv <csv> --val-csv <csv>
Archives (.zip) found under --raw are extracted in place first (into <name>_extracted/).
"""

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from dermaguard.data import index_images
from dermaguard.labels import CLASSES, normalize_label

ID_COLS = ["image_id", "image", "isic_id", "image_name", "filename", "file_name", "id"]
LABEL_COLS = ["dx", "label", "diagnosis", "class", "target", "lesion_type"]
LESION_COLS = ["lesion_id", "lesion"]
# Counts from the organizer data pack README/manifest (Health/training, Health/eval).
# The problem statement said 7,815 / 2,000; the released pack is 7,762 / 1,942.
EXPECTED = {"train": 7762, "val": 1942}


def extract_archives(raw: Path):
    for p in list(raw.rglob("*")):
        if p.is_file() and zipfile.is_zipfile(p):
            dest = p.parent / f"{p.stem}_extracted"
            if not dest.exists():
                print(f"extracting {p} -> {dest}")
                with zipfile.ZipFile(p) as z:
                    z.extractall(dest)


def find_col(df, candidates, required=True):
    lower = {c.lower().strip(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    if required:
        raise KeyError(f"none of {candidates} in columns {list(df.columns)}")
    return None


def guess_split_csvs(raw: Path):
    """Pick the CSV that looks like train and the one that looks like val/eval."""
    csvs = [p for p in raw.rglob("*.csv") if "__MACOSX" not in p.parts]
    if not csvs:
        raise FileNotFoundError(f"no CSV files under {raw}")
    def score(p, words):
        s = str(p).lower()
        return sum(w in s for w in words)
    train = max(csvs, key=lambda p: (score(p, ["train"]), p.stat().st_size))
    rest = [p for p in csvs if p != train]
    val = max(rest, key=lambda p: (score(p, ["val", "eval", "test"]), p.stat().st_size)) if rest else None
    print("CSV candidates:", *[str(p) for p in csvs], sep="\n  ")
    return train, val


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    id_c, lab_c = find_col(df, ID_COLS), find_col(df, LABEL_COLS)
    les_c = find_col(df, LESION_COLS, required=False)
    out = pd.DataFrame({
        "image_id": df[id_c].astype(str).str.strip().map(lambda s: Path(s).stem),
        "label": df[lab_c].map(normalize_label),
        "lesion_id": df[les_c].astype(str) if les_c else pd.NA,
    })
    for c in df.columns:
        if c not in (id_c, lab_c, les_c):
            out[c.lower().strip()] = df[c].values
    return out


THUMB = (32, 24)
# Mean abs pixel difference (0-255) on 32x24 RGB thumbnails below which two images are
# treated as the same picture (re-encoded/resized copy). A 64-bit dHash (Hamming <= 4) was
# tried first and flagged 8,767 pairs on the organizer split that were visually different
# lesions; unrelated-but-similar nevi there sit at MAD >= 4.6.
NEAR_DUP_MAD = 3.0


def inspect_image(path):
    """md5 + full decode + small RGB thumbnail. Returns a dict (never raises)."""
    try:
        data = Path(path).read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        with Image.open(path) as im:
            im.load()
            size, mode = im.size, im.mode
            thumb = np.asarray(im.convert("RGB").resize(THUMB, Image.BILINEAR), dtype=np.uint8).tobytes()
        return {"md5": md5, "w": size[0], "h": size[1], "mode": mode, "thumb": thumb, "error": None}
    except Exception as e:
        return {"md5": None, "w": None, "h": None, "mode": None, "thumb": None,
                "error": f"{type(e).__name__}: {e}"}


def near_duplicates(train_thumbs, val_thumbs, max_mad=NEAR_DUP_MAD):
    """Nearest train image per val image by thumbnail MAD; pairs below max_mad, plus all nearest MADs."""
    if not train_thumbs or not val_thumbs:
        return [], np.array([])
    t_ids, t = zip(*train_thumbs)
    v_ids, v = zip(*val_thumbs)
    T = np.stack([np.frombuffer(b, np.uint8) for b in t]).astype(np.float32)
    V = np.stack([np.frombuffer(b, np.uint8) for b in v]).astype(np.float32)
    best, arg = np.empty(len(V)), np.empty(len(V), int)
    step = 8  # temp array is step x len(T) x 2304 float32 (~0.6 GB at 8 rows; 64 rows peaked ~9 GB)
    for s in range(0, len(V), step):
        d = np.abs(V[s:s + step, None, :] - T[None, :, :]).mean(2)
        arg[s:s + step], best[s:s + step] = d.argmin(1), d.min(1)
    pairs = [{"val": v_ids[i], "train": t_ids[arg[i]], "mad": round(float(best[i]), 2)}
             for i in np.argsort(best) if best[i] < max_mad]
    return pairs, best


def class_table(df):
    c = df["label"].value_counts()
    return {k: {"n": int(c.get(k, 0)), "pct": round(100 * c.get(k, 0) / len(df), 2)} for k in CLASSES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--out", default=str(ROOT / "data/splits"))
    ap.add_argument("--audit-out", default=str(ROOT / "outputs/audit"))
    ap.add_argument("--train-csv")
    ap.add_argument("--val-csv")
    ap.add_argument("--image-dirs", nargs="+", help="defaults to --raw")
    ap.add_argument("--workers", type=int, default=4)  # >8 spawned workers exhausted a 16 GB Windows laptop
    ap.add_argument("--no-strict", action="store_true", help="don't exit 1 on problems (row counts, missing/unreadable images, duplicate ids, absent classes)")
    args = ap.parse_args()

    raw, out, audit_out = Path(args.raw), Path(args.out), Path(args.audit_out)
    out.mkdir(parents=True, exist_ok=True)
    audit_out.mkdir(parents=True, exist_ok=True)
    extract_archives(raw)

    if args.train_csv and args.val_csv:
        train_csv, val_csv = Path(args.train_csv), Path(args.val_csv)
    else:
        train_csv, val_csv = guess_split_csvs(raw)
    print(f"train csv: {train_csv}\nval csv:   {val_csv}")
    if val_csv is None:
        raise FileNotFoundError("could not identify a separate validation CSV; pass --val-csv")

    splits = {"train": normalize(pd.read_csv(train_csv)), "val": normalize(pd.read_csv(val_csv))}
    index = index_images(args.image_dirs or [raw])
    print(f"indexed {len(index)} image files")

    audit = {"train_csv": str(train_csv), "val_csv": str(val_csv), "n_image_files_indexed": len(index)}
    problems = []  # fail the run (strict)
    warnings = []  # properties of the organizer split: report loudly, never block training
    for name, df in splits.items():
        dup = df["image_id"][df["image_id"].duplicated()].tolist()
        missing = [i for i in df["image_id"] if i not in index]
        df["path"] = df["image_id"].map(index)
        audit[name] = {"rows": len(df), "classes": class_table(df), "duplicate_ids": dup[:20],
                       "n_duplicate_ids": len(dup), "missing_images": missing[:20], "n_missing": len(missing),
                       "n_lesions": int(df["lesion_id"].nunique()) if df["lesion_id"].notna().any() else None}
        if len(df) != EXPECTED[name]:
            problems.append(f"{name}: expected {EXPECTED[name]} rows, got {len(df)}")
        if missing:
            problems.append(f"{name}: {len(missing)} images missing on disk")
        if dup:
            problems.append(f"{name}: {len(dup)} duplicate image_ids")
        absent = [k for k, v in audit[name]["classes"].items() if v["n"] == 0]
        if absent:
            problems.append(f"{name}: classes with no images: {absent}")

    # Per-image integrity + hashes.
    rows = []
    for name, df in splits.items():
        present = df[df["path"].notna()]
        with ProcessPoolExecutor(args.workers) as ex:
            infos = list(ex.map(inspect_image, present["path"], chunksize=32))
        for iid, info in zip(present["image_id"], infos):
            rows.append({"image_id": iid, "split": name, **info})
    info = pd.DataFrame(rows, columns=["image_id", "split", "md5", "w", "h", "mode", "thumb", "error"])
    info[["image_id", "split", "md5"]].to_csv(out / "md5.csv", index=False)
    bad = info[info["error"].notna()]
    audit["unreadable"] = bad[["image_id", "split", "error"]].to_dict("records")
    good = info[info["error"].isna()]
    audit["sizes"] = {f"{int(w)}x{int(h)}": int(n) for (w, h), n in Counter(zip(good["w"], good["h"])).most_common(10)}
    audit["modes"] = dict(Counter(info["mode"].dropna()))
    if len(bad):
        problems.append(f"{len(bad)} unreadable images")

    # Leakage: lesion overlap, exact and near duplicates across splits.
    tr, va = splits["train"], splits["val"]
    if tr["lesion_id"].notna().any():
        shared = set(tr["lesion_id"].dropna()) & set(va["lesion_id"].dropna())
        va["lesion_in_train"] = va["lesion_id"].isin(shared)
        audit["leakage_lesion"] = {"shared_lesions": len(shared),
                                   "val_images_with_lesion_in_train": int(va["lesion_in_train"].sum()),
                                   "val_images_lesion_disjoint": int((~va["lesion_in_train"]).sum())}
    else:
        va["lesion_in_train"] = pd.NA
        audit["leakage_lesion"] = "lesion_id not available"
    ok = info[info["error"].isna()]
    t_md5 = set(ok.loc[ok["split"] == "train", "md5"])
    exact = ok[(ok["split"] == "val") & ok["md5"].isin(t_md5)]["image_id"].tolist()
    near, nearest = near_duplicates(
        list(ok.loc[ok["split"] == "train", ["image_id", "thumb"]].itertuples(index=False, name=None)),
        list(ok.loc[ok["split"] == "val", ["image_id", "thumb"]].itertuples(index=False, name=None)))
    audit["leakage_exact_md5"] = {"n": len(exact), "val_ids": exact[:50]}
    audit["leakage_near_pixel"] = {
        "method": f"nearest train image per val image, mean abs diff of {THUMB[0]}x{THUMB[1]} RGB thumbnails (0-255)",
        "threshold": NEAR_DUP_MAD, "n_val_images": len(near), "pairs": near[:100],
        "nearest_mad": {"min": round(float(nearest.min()), 2), "p5": round(float(np.percentile(nearest, 5)), 2),
                        "median": round(float(np.median(nearest)), 2)} if len(nearest) else None}

    meta_cols = [c for c in tr.columns if c not in ("image_id", "label", "lesion_id", "path")]
    audit["metadata_missing_pct"] = {c: round(100 * float(tr[c].isna().mean()), 2) for c in meta_cols}
    lk = audit["leakage_lesion"]
    if isinstance(lk, dict) and lk["shared_lesions"]:
        warnings.append(f"lesion leakage: {lk['val_images_with_lesion_in_train']} val images share a "
                        "lesion_id with train (report lesion-disjoint metrics too)")
    if exact:
        warnings.append(f"{len(exact)} val images are byte-identical to a train image")
    if near:
        warnings.append(f"{len(near)} val images near-duplicate a train image (thumbnail MAD < {NEAR_DUP_MAD})")
    audit["problems"] = problems
    audit["warnings"] = warnings

    tr.to_csv(out / "train.csv", index=False)
    va.to_csv(out / "val.csv", index=False)
    (audit_out / "audit.json").write_text(json.dumps(audit, indent=2, default=str))

    print("\n=== AUDIT SUMMARY ===")
    for name in ("train", "val"):
        a = audit[name]
        print(f"{name}: rows={a['rows']} lesions={a['n_lesions']} missing={a['n_missing']} dup_ids={a['n_duplicate_ids']}")
        print("   " + "  ".join(f"{k}:{v['n']}({v['pct']}%)" for k, v in a["classes"].items()))
    print("sizes:", audit["sizes"], "modes:", audit["modes"])
    print("unreadable:", len(bad))
    print("lesion leakage:", audit["leakage_lesion"])
    print("exact dup val->train:", len(exact), "| near-dup val images:", len(near),
          "| nearest-train MAD:", audit["leakage_near_pixel"]["nearest_mad"])
    print(f"wrote {out / 'train.csv'}, {out / 'val.csv'}, {out / 'md5.csv'}, {audit_out / 'audit.json'}")
    if warnings:
        print("\nWARNINGS:", *warnings, sep="\n  - ")
    if problems:
        print("\nPROBLEMS:", *problems, sep="\n  - ")
        if not args.no_strict:
            sys.exit(1)


if __name__ == "__main__":
    main()
