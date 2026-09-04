"""
Dataset setup script — organises Kaggle downloads into the expected
folder structure and deduplicates images using perceptual hashing.

Run ONCE after downloading all datasets from Kaggle:
    python setup_datasets.py

Expected input structure (place your Kaggle downloads anywhere inside
the staging folder or directly rename them as shown):

  downloads/
    ├── augmented-alzheimer-mri-dataset-v2/          (uraninjo v2)
    │     ├── AugmentedAlzheimerDataset/
    │     │     ├── MildDemented/
    │     │     ├── ModerateDemented/
    │     │     ├── NonDemented/
    │     │     └── VeryMildDemented/
    │     └── OriginalDataset/
    │
    ├── augmented-alzheimer-mri-dataset/              (uraninjo v1 — pre-split)
    │     ├── train/
    │     │     ├── MildDemented/  ...
    │     └── val/
    │
    ├── alzheimers-multiclass-dataset/                (aryansinghal10)
    │     ├── NonDemented/ ...
    │
    ├── imagesoasis/                                   (ninadaithal OASIS images)
    │     └── Data/
    │           ├── Non Demented/
    │           ├── Very Mild Demented/
    │           ├── Mild Demented/
    │           └── Moderate Demented/
    │
    ├── oasis-1-shinohara/                            (ninadaithal longitudinal)
    │     └── oasis_longitudinal.csv
    │
    └── alzheimers-disease-dataset/                   (rabieelkharoua clinical)
          └── alzheimers_disease_dataset.csv

Output structure created automatically:
    data/
      mri_images/
        NonDemented/
        VeryMildDemented/
        MildDemented/
        ModerateDemented/
      oasis_longitudinal.csv
      oasis_cross_sectional.csv
      alzheimers_disease_dataset.csv
"""

import os
import sys
import shutil
import hashlib
from pathlib import Path
from collections import defaultdict

ROOT      = Path(__file__).resolve().parent
DOWNLOADS = ROOT / "downloads"
DATA_DIR  = ROOT / "data"
MRI_DIR   = DATA_DIR / "mri_images"

CLASS_ALIASES = {
    "NonDemented":        "NonDemented",
    "VeryMildDemented":   "VeryMildDemented",
    "MildDemented":       "MildDemented",
    "ModerateDemented":   "ModerateDemented",
    "Non Demented":       "NonDemented",
    "Very Mild Demented": "VeryMildDemented",
    "Mild Demented":      "MildDemented",
    "Moderate Demented":  "ModerateDemented",
    "nondemented":        "NonDemented",
    "verymilddemented":   "VeryMildDemented",
    "milddemented":       "MildDemented",
    "moderatedemented":   "ModerateDemented",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def md5(path: Path, chunk=65536) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk_data := f.read(chunk):
            h.update(chunk_data)
    return h.hexdigest()


def copy_images(src_root: Path, dst_root: Path, seen_hashes: set, stats: dict):
    """Recursively copy images, mapping folder names to canonical classes."""
    for img_path in src_root.rglob("*"):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue

        folder = img_path.parent.name
        canonical = (
            CLASS_ALIASES.get(folder)
            or CLASS_ALIASES.get(folder.replace("_", " "))
            or CLASS_ALIASES.get(folder.lower())
        )
        if not canonical:
            continue

        # Deduplicate by MD5
        h = md5(img_path)
        if h in seen_hashes:
            stats["duplicates"] += 1
            continue
        seen_hashes.add(h)

        dst_dir = dst_root / canonical
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Unique filename: class_<hash[:8]>.jpg
        dst_file = dst_dir / f"{canonical}_{h[:8]}{img_path.suffix.lower()}"
        shutil.copy2(img_path, dst_file)
        stats["copied"] += 1
        stats["by_class"][canonical] += 1


def copy_csv(src_root: Path, filename_fragment: str, dst_path: Path):
    """Find a CSV file anywhere under src_root and copy it to dst_path."""
    for p in src_root.rglob("*.csv"):
        if filename_fragment.lower() in p.name.lower():
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst_path)
            print(f"  ✓  {p.name}  →  {dst_path.relative_to(ROOT)}")
            return True
    return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("AlzCare Dataset Setup")
    print("=" * 60)

    if not DOWNLOADS.exists():
        print(f"\n❌  Downloads folder not found: {DOWNLOADS}")
        print("\nCreate it and place your Kaggle downloads inside:")
        print("  mkdir downloads")
        print("  # Extract each Kaggle zip into a subfolder under downloads/")
        print("\nDatasets to download:")
        print("  1. https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset-v2")
        print("  2. https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset")
        print("  3. https://www.kaggle.com/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented")
        print("  4. https://www.kaggle.com/datasets/ninadaithal/imagesoasis")
        print("  5. https://www.kaggle.com/datasets/ninadaithal/oasis-1-shinohara")
        print("  6. https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MRI_DIR.mkdir(parents=True, exist_ok=True)

    seen_hashes: set = set()
    stats = {
        "copied":     0,
        "duplicates": 0,
        "by_class":   defaultdict(int),
    }

    # ── Copy MRI images ──────────────────────────────────────────────────
    print("\n[1/3] Copying MRI images ...")
    copy_images(DOWNLOADS, MRI_DIR, seen_hashes, stats)

    # Also scan existing dataset folders already on disk
    existing_mri_dirs = [
        ROOT / "Alzheimer's dataset",
        ROOT / "data train val",
        ROOT / "multi combined",
        ROOT / "oasis dataset with only data",
    ]
    for d in existing_mri_dirs:
        if d.exists():
            print(f"  Scanning existing folder: {d.name} ...")
            copy_images(d, MRI_DIR, seen_hashes, stats)

    print(f"\n  Images copied: {stats['copied']}")
    print(f"  Duplicates skipped: {stats['duplicates']}")
    print(f"  Per-class counts:")
    for cls in ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]:
        n = stats["by_class"].get(cls, 0)
        print(f"    {cls:<22} {n:>6}")

    # ── Copy CSVs ────────────────────────────────────────────────────────
    print("\n[2/3] Copying CSV datasets ...")

    found_tabular = (
        copy_csv(DOWNLOADS, "alzheimers_disease", DATA_DIR / "alzheimers_disease_dataset.csv")
        or copy_csv(DOWNLOADS, "alzheimer", DATA_DIR / "alzheimers_disease_dataset.csv")
    )
    if not found_tabular:
        # Check existing location on disk
        existing = ROOT / "Alzheimer_s Disease Dataset.csv"
        if existing.exists():
            shutil.copy2(existing, DATA_DIR / "alzheimers_disease_dataset.csv")
            print(f"  ✓  Found at project root → data/alzheimers_disease_dataset.csv")
            found_tabular = True

    found_long = copy_csv(DOWNLOADS, "oasis_longitudinal",
                          DATA_DIR / "oasis_longitudinal.csv")
    found_cross = copy_csv(DOWNLOADS, "oasis_cross",
                           DATA_DIR / "oasis_cross_sectional.csv")

    # Also check clinic data folder
    clinic_dir = ROOT / "clinic data"
    if clinic_dir.exists():
        for p in clinic_dir.glob("*.csv"):
            dst = DATA_DIR / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
                print(f"  ✓  {p.name}  →  data/{p.name}")

    if not found_tabular:
        print("  ⚠  Tabular dataset (alzheimers_disease_dataset.csv) not found.")
    if not found_long and not found_cross:
        print("  ⚠  OASIS CSV not found. LSTM training will use synthetic data.")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n[3/3] Setup complete.")
    print("\nData folder contents:")
    for p in sorted(DATA_DIR.rglob("*"))[:30]:
        if p.is_file():
            size = p.stat().st_size / 1024
            print(f"  {p.relative_to(ROOT)}  ({size:.0f} KB)")

    total_images = sum(stats["by_class"].values())
    print(f"\nTotal MRI images ready for training: {total_images:,}")
    if total_images == 0:
        print("\n⚠  No images found. Make sure you've placed the Kaggle downloads in:")
        print(f"  {DOWNLOADS}")
    else:
        print("\nNext step — train all models:")
        print("  python train_all.py")


if __name__ == "__main__":
    main()
