"""
E1: clinical/cognitive-only baseline (ADNIMERGE features + XGBoost).
CPU-fast -- meant to run to completion immediately, unlike the imaging
experiments. Uses the same train/val/test split as E2-E5 for a fair,
directly-comparable ablation table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import CLASS_TO_IDX, CLASSES, ClinicalNormalizer, load_clinical_table, load_manifest_and_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest_and_split()
    raw = load_clinical_table()

    def prep(split_name):
        ids = manifest[manifest.split == split_name].subject_id
        sub = manifest[manifest.split == split_name].set_index("subject_id")
        feats = raw.reindex(ids)
        return feats, sub.loc[ids, "dx_class"]

    train_ids = manifest[manifest.split == "train"].subject_id
    normalizer = ClinicalNormalizer().fit(raw.reindex(train_ids).dropna(how="all"))

    X_train_raw, y_train = prep("train")
    X_val_raw, y_val = prep("val")
    X_test_raw, y_test = prep("test")

    X_train = normalizer.transform(X_train_raw).values
    X_val = normalizer.transform(X_val_raw).values
    X_test = normalizer.transform(X_test_raw).values
    y_train_i = y_train.map(CLASS_TO_IDX).values
    y_val_i = y_val.map(CLASS_TO_IDX).values
    y_test_i = y_test.map(CLASS_TO_IDX).values

    print(f"E1: train={len(y_train_i)} val={len(y_val_i)} test={len(y_test_i)}")

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
        num_class=len(CLASSES), eval_metric="mlogloss", random_state=42,
    )
    model.fit(X_train, y_train_i, eval_set=[(X_val, y_val_i)], verbose=False)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test_i, preds)
    f1 = f1_score(y_test_i, preds, average="macro", zero_division=0)
    cm = confusion_matrix(y_test_i, preds, labels=list(range(len(CLASSES)))).tolist()

    importances = dict(zip(raw.columns.tolist(), model.feature_importances_.tolist()))
    importances = dict(sorted(importances.items(), key=lambda kv: -kv[1]))

    metrics = {
        "exp_name": "e1_clinical_baseline",
        "modalities": ["clinical"],
        "n_train": len(y_train_i), "n_val": len(y_val_i), "n_test": len(y_test_i),
        "test_acc": acc, "test_macro_f1": f1,
        "test_confusion_matrix": cm, "classes": CLASSES,
        "feature_importances": importances,
    }
    with open(RESULTS_DIR / "e1_clinical_baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"E1 TEST  acc={acc:.3f}  macro_f1={f1:.3f}")
    print("Confusion matrix (rows=true, cols=pred), classes =", CLASSES)
    print(np.array(cm))
    print("\nTop 10 feature importances:")
    for k, v in list(importances.items())[:10]:
        print(f"  {k:<25} {v:.4f}")


if __name__ == "__main__":
    main()
