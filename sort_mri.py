"""
Consolidate the 4 raw MRI image datasets into a single balanced, de-duplicated
training folder:  data/mri_images/<CanonicalClass>/*.jpg

- Maps every folder-name variant (Demented / Dementia / spaces / case) to the
  4 canonical classes.
- De-duplicates identical images by MD5 (the augmented sets contain many exact
  copies, and OASIS has near-duplicate adjacent slices).
- Samples a balanced CAP per class so CPU training stays tractable.
"""
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict
import random

ROOT = Path(r"C:\Users\hp\Desktop\alz")
RAW = ROOT / "datasets_raw"
OUT = ROOT / "data" / "mri_images"
CAP_PER_CLASS = 6000          # balanced cap; Moderate may have fewer
SEED = 42

ALIASES = {
    "nondemented": "NonDemented", "non demented": "NonDemented",
    "verymilddemented": "VeryMildDemented", "very mild demented": "VeryMildDemented",
    "very mild dementia": "VeryMildDemented",
    "milddemented": "MildDemented", "mild demented": "MildDemented",
    "mild dementia": "MildDemented",
    "moderatedemented": "ModerateDemented", "moderate demented": "ModerateDemented",
    "moderate dementia": "ModerateDemented",
}
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def canonical(folder: str):
    key = folder.strip().lower()
    return ALIASES.get(key)


def main():
    rng = random.Random(SEED)
    # 1. Collect candidate paths per canonical class
    by_class = defaultdict(list)
    for p in RAW.rglob("*"):
        if p.suffix.lower() not in EXTS:
            continue
        c = canonical(p.parent.name)
        if c:
            by_class[c].append(p)

    print("Raw availability per class:")
    for c in ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]:
        print(f"  {c:<18} {len(by_class.get(c, [])):>7}")

    # 2. Dedup by MD5, then sample balanced cap
    if OUT.exists():
        shutil.rmtree(OUT)
    total = 0
    for c, paths in by_class.items():
        rng.shuffle(paths)
        seen = set()
        picked = []
        for p in paths:
            try:
                h = hashlib.md5(p.read_bytes()).hexdigest()
            except Exception:
                continue
            if h in seen:
                continue
            seen.add(h)
            picked.append(p)
            if len(picked) >= CAP_PER_CLASS:
                break
        dest = OUT / c
        dest.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(picked):
            shutil.copy2(p, dest / f"{c}_{i:05d}{p.suffix.lower()}")
        total += len(picked)
        print(f"  -> {c:<18} kept {len(picked)} unique")
    print(f"\nDone. {total} images in {OUT}")


if __name__ == "__main__":
    main()
