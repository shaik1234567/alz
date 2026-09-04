"""
Builds ONE canonical subject-level train/val/test split, shared by every
experiment (E1-E5) so results are directly comparable in the ablation table.

Methodology note: the 64 neuropathology-confirmed subjects are held out
entirely -- never in train/val/test -- and reserved as a gold-standard
evaluation set for E6. This lets E6 claim "the model's predictions agree
with autopsy-confirmed pathology on subjects it never trained on," which is
a materially stronger and more honest claim than evaluating on subjects the
model (or its label distribution) had partial exposure to.
"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def main():
    manifest = pd.read_csv(DATA_DIR / "final_manifest.csv")
    manifest = manifest.dropna(subset=["dx_class"])

    holdout = manifest[manifest.is_neuropath_confirmed].copy()
    pool = manifest[~manifest.is_neuropath_confirmed].copy()

    rng = SEED
    assignments = []
    for cls, group in pool.groupby("dx_class"):
        group = group.sample(frac=1.0, random_state=rng).reset_index(drop=True)
        n = len(group)
        n_train = int(n * SPLIT_FRACTIONS["train"])
        n_val = int(n * SPLIT_FRACTIONS["val"])
        splits = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
        group["split"] = splits
        assignments.append(group)
    pool_split = pd.concat(assignments, ignore_index=True)
    holdout["split"] = "neuropath_holdout"

    full = pd.concat([pool_split, holdout], ignore_index=True)[["subject_id", "dx_class", "has_mri", "has_pet", "is_neuropath_confirmed", "split"]]
    out_path = DATA_DIR / "split.csv"
    full.to_csv(out_path, index=False)

    print("Split summary:")
    print(full.groupby(["split", "dx_class"]).size().unstack(fill_value=0).to_string())
    print()
    print("MRI+PET subjects per split:")
    both = full[full.has_mri & full.has_pet]
    print(both["split"].value_counts().to_string())
    print(f"\nWrote -> {out_path}")


if __name__ == "__main__":
    main()
