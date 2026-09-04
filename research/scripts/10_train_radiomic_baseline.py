"""
E2b/E3b: classical-ML radiomic-feature alternative to the raw 3D CNN, for
comparison. Extracts simple hand-crafted features (global intensity
statistics + coarse regional block means, no atlas needed) from each
volume and trains XGBoost -- directly testing the pattern reported in prior
literature (research/paper/related_work.md) that gradient-boosted trees on
radiomic features can rival or beat deep fusion under limited training
data, which is exactly our regime (n=211 train subjects, from-scratch CNN).

Usage:
    python 10_train_radiomic_baseline.py --modality mri
    python 10_train_radiomic_baseline.py --modality pet
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import kurtosis, skew
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import CLASS_TO_IDX, CLASSES, load_manifest_and_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
GRID = 4  # 4x4x4 = 64 coarse spatial blocks, no atlas needed


def extract_features(path: str) -> np.ndarray:
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    nz = arr[arr > 0]
    if nz.size == 0:
        nz = arr.flatten()
    global_feats = [
        nz.mean(), nz.std(), np.percentile(nz, 10), np.percentile(nz, 25),
        np.percentile(nz, 50), np.percentile(nz, 75), np.percentile(nz, 90),
        skew(nz), kurtosis(nz), (arr > 0).mean(),
    ]
    d, h, w = arr.shape
    bd, bh, bw = d // GRID, h // GRID, w // GRID
    block_feats = []
    for i in range(GRID):
        for j in range(GRID):
            for k in range(GRID):
                block = arr[i*bd:(i+1)*bd, j*bh:(j+1)*bh, k*bw:(k+1)*bw]
                block_feats.append(block.mean())
    return np.array(global_feats + block_feats, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["mri", "pet"], required=True)
    args = ap.parse_args()

    manifest, _ = load_manifest_and_split()
    path_col = f"{args.modality}_path"
    has_col = f"has_{args.modality}"
    manifest = manifest[manifest[has_col]]

    feat_names = ["mean", "std", "p10", "p25", "p50", "p75", "p90", "skew", "kurtosis", "nonzero_frac"] + \
                 [f"block_{i}" for i in range(GRID ** 3)]

    def build_X_y(split_name):
        sub = manifest[manifest.split == split_name]
        X = np.stack([extract_features(p) for p in sub[path_col]])
        y = sub["dx_class"].map(CLASS_TO_IDX).values
        return X, y, sub.subject_id.tolist()

    print(f"Extracting {args.modality} radiomic features...")
    X_train, y_train, _ = build_X_y("train")
    X_val, y_val, _ = build_X_y("val")
    X_test, y_test, _ = build_X_y("test")
    print(f"E2b/E3b ({args.modality}): train={len(y_train)} val={len(y_val)} test={len(y_test)}")

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
        num_class=len(CLASSES), eval_metric="mlogloss", random_state=42,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, preds, labels=list(range(len(CLASSES)))).tolist()
    importances = dict(sorted(zip(feat_names, model.feature_importances_.tolist()), key=lambda kv: -kv[1]))

    exp_name = f"{'e2b' if args.modality == 'mri' else 'e3b'}_{args.modality}_radiomic"
    metrics = {
        "exp_name": exp_name,
        "modalities": [f"{args.modality}_radiomic"],
        "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
        "test_acc": acc, "test_macro_f1": f1,
        "test_confusion_matrix": cm, "classes": CLASSES,
        "feature_importances": importances,
    }
    with open(RESULTS_DIR / f"{exp_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"{exp_name} TEST  acc={acc:.3f}  macro_f1={f1:.3f}")
    print("Top 10 features:")
    for k, v in list(importances.items())[:10]:
        print(f"  {k:<15} {v:.4f}")


if __name__ == "__main__":
    main()
