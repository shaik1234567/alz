"""
E1b: enriched biomarker baseline -- cognitive/demographic + CSF (Abeta42,
Tau, pTau181) + DTI white-matter tract FA, vs. E1's cognitive-only baseline.
Same split, same model family (XGBoost), so the E1 vs E1b gap directly
answers "does adding CSF+DTI to a clinical model help" before we even get
to imaging fusion.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import CLASS_TO_IDX, CLASSES, ClinicalNormalizer, load_enriched_biomarker_table, load_manifest_and_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest_and_split()
    raw = load_enriched_biomarker_table()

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

    n_csf = X_train_raw["PHC_AB42"].notna().sum() if "PHC_AB42" in X_train_raw else 0
    n_dti = X_train_raw["FA_GCC"].notna().sum() if "FA_GCC" in X_train_raw else 0
    print(f"E1b: train={len(y_train_i)} val={len(y_val_i)} test={len(y_test_i)}  (CSF coverage in train: {n_csf}, DTI coverage in train: {n_dti})")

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

    e1_path = RESULTS_DIR / "e1_clinical_baseline_metrics.json"
    e1_acc = json.loads(e1_path.read_text())["test_acc"] if e1_path.exists() else None

    metrics = {
        "exp_name": "e1b_enriched_biomarker_baseline",
        "modalities": ["clinical_cognitive", "csf", "dti"],
        "n_train": len(y_train_i), "n_val": len(y_val_i), "n_test": len(y_test_i),
        "csf_coverage_train": int(n_csf), "dti_coverage_train": int(n_dti),
        "test_acc": acc, "test_macro_f1": f1,
        "test_confusion_matrix": cm, "classes": CLASSES,
        "feature_importances": importances,
        "comparison_to_e1_cognitive_only_acc": e1_acc,
    }
    with open(RESULTS_DIR / "e1b_enriched_baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"E1b TEST  acc={acc:.3f}  macro_f1={f1:.3f}   (E1 cognitive-only was acc={e1_acc})")
    print("Top 10 feature importances:")
    for k, v in list(importances.items())[:10]:
        print(f"  {k:<25} {v:.4f}")


if __name__ == "__main__":
    main()
