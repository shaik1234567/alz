"""
Builds 5 stratified cross-validation folds over the same pool used for the
original train/val/test split (i.e. still excluding the 64-subject
neuropathology holdout entirely -- CV is about robustness of the clinical-
label-trained model, not about touching the E6 gold-standard set).
"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42
N_FOLDS = 5


def main():
    split = pd.read_csv(DATA_DIR / "split.csv")
    pool = split[split.split != "neuropath_holdout"].copy()

    folds = []
    for cls, group in pool.groupby("dx_class"):
        group = group.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        group["fold"] = [i % N_FOLDS for i in range(len(group))]
        folds.append(group)
    pool_folds = pd.concat(folds, ignore_index=True)

    holdout = split[split.split == "neuropath_holdout"].copy()
    holdout["fold"] = -1  # never assigned to a CV fold

    out = pd.concat([pool_folds, holdout], ignore_index=True)[["subject_id", "dx_class", "fold"]]
    out.to_csv(DATA_DIR / "cv_folds.csv", index=False)

    print(f"{N_FOLDS}-fold CV assignment (pool={len(pool_folds)}, holdout={len(holdout)} excluded):")
    print(pool_folds.groupby(["fold", "dx_class"]).size().unstack(fill_value=0).to_string())
    print(f"\nWrote -> {DATA_DIR / 'cv_folds.csv'}")


if __name__ == "__main__":
    main()
