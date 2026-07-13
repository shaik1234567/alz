"""
Step 2 of MRI preprocessing: from the deduped manifest, build a CLEAN, BALANCED,
standardized image dataset in a fresh folder ready for training.

Input : model/manifest.csv  (unique images, from 01_catalog_and_dedup.py)
Output: clean_mri/{train,val,test}/{class}/*.jpg

Transforms per image:
  - convert to grayscale (L)
  - resize to 128x128
  - re-save as JPG

Balancing: undersample every class to the minority count (default) so the 4
classes are equal. Sampling is shuffled so each class mixes all sources.
Split: 70% train / 15% val / 15% test, stratified per class.
Pixel normalization (/255) is intentionally left for TRAIN time, not baked in here.
"""
from pathlib import Path
import csv
import random
from collections import defaultdict, Counter
from PIL import Image
from tqdm import tqdm

ROOT = Path(r"C:\Users\shivaji\Desktop\alzheimer")
MANIFEST = ROOT / "model" / "manifest.csv"
OUT = ROOT / "clean_mri"

IMG_SIZE = (128, 128)
CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
PER_CLASS_CAP = None   # None -> use minority class count (balanced). Or set an int.
SEED = 42


def main():
    random.seed(SEED)
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))

    by_class = defaultdict(list)
    for r in rows:
        by_class[r["cls"]].append(r["path"])

    counts = {c: len(by_class[c]) for c in CLASSES}
    cap = PER_CLASS_CAP or min(counts.values())
    print("unique per class:", counts)
    print(f"balancing to {cap:,} images/class -> {cap*len(CLASSES):,} total\n")

    # fresh output tree
    for split in SPLITS:
        for c in CLASSES:
            (OUT / split / c).mkdir(parents=True, exist_ok=True)

    manifest_out = []
    for c in CLASSES:
        paths = by_class[c][:]
        random.shuffle(paths)
        paths = paths[:cap]

        n = len(paths)
        n_train = int(n * SPLITS["train"])
        n_val = int(n * SPLITS["val"])
        buckets = {
            "train": paths[:n_train],
            "val": paths[n_train:n_train + n_val],
            "test": paths[n_train + n_val:],
        }

        for split, plist in buckets.items():
            for i, src_path in enumerate(tqdm(plist, desc=f"{c[:4]}/{split}", leave=False)):
                try:
                    with Image.open(src_path) as im:
                        im = im.convert("L").resize(IMG_SIZE)
                        dst = OUT / split / c / f"{c}_{split}_{i:05d}.jpg"
                        im.save(dst, "JPEG", quality=95)
                        manifest_out.append((str(dst), split, c, src_path))
                except Exception as e:
                    print("skip", src_path, e)

    # write a record of what went where (traceability back to source)
    with open(OUT / "clean_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clean_path", "split", "cls", "source_path"])
        w.writerows(manifest_out)

    # report
    print("\n=== CLEAN DATASET BUILT ===")
    grid = Counter((m[1], m[2]) for m in manifest_out)
    for split in SPLITS:
        line = "  ".join(f"{c[:4]}:{grid[(split,c)]:>5,}" for c in CLASSES)
        print(f"  {split:5s} | {line} | total {sum(grid[(split,c)] for c in CLASSES):,}")
    print(f"\ntotal images written: {len(manifest_out):,}")
    print(f"output -> {OUT}")


if __name__ == "__main__":
    main()
