"""
Step 1 of MRI preprocessing: catalog every image across ALL source folders,
detect duplicates, and write a manifest of the unique images to keep.

Sources scanned (all under Desktop/alzheimer):
  - Alzheimer's dataset  (Augmented + Original)
  - data train val       (train + val)   [same Kaggle family as above]
  - multi combined       (clean, skull-stripped, balanced)
  - oasis dataset with only data (OASIS, different source, imbalanced)

Dedup levels (safe, no O(n^2)):
  1. exact MD5 of file bytes   -> identical files (same image copied across folders)
  2. exact perceptual hash     -> visually-identical re-encodes / resizes
Augmented variants (rotations/shifts) have different hashes and are KEPT.

Output: model/manifest.csv  with columns [path, source, cls, md5, phash, keep]
Also prints per-source / per-class counts before and after dedup.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import csv
from collections import Counter, defaultdict
from PIL import Image
import imagehash
from tqdm import tqdm

ROOT = Path(r"C:\Users\shivaji\Desktop\alzheimer")
OUT = ROOT / "model" / "manifest.csv"

SOURCE_ROOTS = {
    "alz_dataset":   ROOT / "Alzheimer's dataset",
    "data_trainval": ROOT / "data train val",
    "multi_combined": ROOT / "multi combined",
    "oasis":         ROOT / "oasis dataset with only data",
}

IMG_EXT = {".jpg", ".jpeg", ".png"}


def canon_class(name: str) -> str | None:
    """Map any folder name to a canonical class. Order matters (very-mild before mild)."""
    n = name.lower().replace(" ", "")
    if "moderate" in n:
        return "ModerateDemented"
    if "verymild" in n:
        return "VeryMildDemented"
    if "mild" in n:
        return "MildDemented"
    if "non" in n:
        return "NonDemented"
    return None


def find_class(path: Path) -> str | None:
    """Walk up the path parts and return the first recognizable class name."""
    for part in reversed(path.parts):
        c = canon_class(part)
        if c:
            return c
    return None


def hash_one(path_str: str):
    """Worker: return (path, md5, phash, cls) or (path, None, None, None) on failure."""
    p = Path(path_str)
    cls = find_class(p)
    try:
        with open(p, "rb") as f:
            data = f.read()
        md5 = hashlib.md5(data).hexdigest()
        with Image.open(p) as im:
            ph = str(imagehash.phash(im.convert("L")))
        return (path_str, md5, ph, cls)
    except Exception:
        return (path_str, None, None, cls)


def gather_paths():
    paths = []
    for src, root in SOURCE_ROOTS.items():
        for p in root.rglob("*"):
            if p.suffix.lower() in IMG_EXT and p.is_file():
                paths.append((src, str(p)))
    return paths


def main():
    print("scanning source folders ...")
    all_paths = gather_paths()
    print(f"found {len(all_paths):,} image files total")

    src_by_path = {ps: src for src, ps in all_paths}
    path_list = [ps for _, ps in all_paths]

    rows = []
    corrupt = 0
    with ProcessPoolExecutor() as ex:
        futures = [ex.submit(hash_one, ps) for ps in path_list]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="hashing"):
            path_str, md5, ph, cls = fut.result()
            if md5 is None:
                corrupt += 1
                continue
            rows.append((path_str, src_by_path[path_str], cls, md5, ph))

    print(f"corrupt/unreadable skipped: {corrupt}")

    # --- dedup ---
    seen_md5 = set()
    seen_phash = set()
    kept = []
    dropped_md5 = dropped_phash = no_class = 0
    for path_str, src, cls, md5, ph in rows:
        if cls is None:
            no_class += 1
            continue
        if md5 in seen_md5:
            dropped_md5 += 1
            continue
        if ph in seen_phash:
            dropped_phash += 1
            continue
        seen_md5.add(md5)
        seen_phash.add(ph)
        kept.append((path_str, src, cls, md5, ph))

    # --- write manifest ---
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "source", "cls", "md5", "phash"])
        w.writerows(kept)

    # --- report ---
    print("\n=== DEDUP SUMMARY ===")
    print(f"total readable images : {len(rows):,}")
    print(f"dropped (exact md5)   : {dropped_md5:,}")
    print(f"dropped (perceptual)  : {dropped_phash:,}")
    print(f"dropped (no class)    : {no_class:,}")
    print(f"UNIQUE kept           : {len(kept):,}")

    print("\n=== UNIQUE KEPT: per class ===")
    for c, n in sorted(Counter(k[2] for k in kept).items()):
        print(f"  {c:20s} {n:>8,}")

    print("\n=== UNIQUE KEPT: per source x class ===")
    grid = defaultdict(Counter)
    for _, src, cls, _, _ in kept:
        grid[src][cls] += 1
    for src in SOURCE_ROOTS:
        print(f"  {src:15s} " + "  ".join(f"{c[:4]}:{grid[src][c]:>6,}" for c in
              ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]))

    print(f"\nmanifest -> {OUT}")


if __name__ == "__main__":
    main()
