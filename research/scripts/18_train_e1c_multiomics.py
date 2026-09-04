"""
E1c: clinical + CSF(Abeta/Tau/pTau) + DTI + CSF NfL + top-20 CSF proteomics
(SOMAscan7k) + top-20 CSF metabolomics -- the "use everything with actual
coverage" biomarker baseline, going beyond E1b. Feature selection for the
high-dimensional omics data is fit on the training split only (ANOVA
F-test), never touching val/test, to avoid leakage.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import CLASS_TO_IDX, CLASSES, ClinicalNormalizer, load_multiomics_table, load_manifest_and_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest_and_split()

    train_ids = manifest[manifest.split == "train"].subject_id.tolist()
    y_train_labels = manifest.set_index("subject_id").loc[train_ids, "dx_class"].map(CLASS_TO_IDX).values

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()

    raw, prot_top, metab_top = load_multiomics_table(train_ids, y_train_labels, k=args.k)
    print(f"Selected {len(prot_top)} proteomic + {len(metab_top)} metabolomic features (train-only)")

    def prep(split_name):
        ids = manifest[manifest.split == split_name].subject_id
        sub = manifest[manifest.split == split_name].set_index("subject_id")
        feats = raw.reindex(ids)
        return feats, sub.loc[ids, "dx_class"]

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

    coverage = {c: int(X_train_raw[c].notna().sum()) for c in ["PHC_AB42", "CSFNFL"] if c in X_train_raw.columns}
    print(f"E1c: train={len(y_train_i)} val={len(y_val_i)} test={len(y_test_i)}  coverage={coverage}")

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

    e1b_path = RESULTS_DIR / "e1b_enriched_baseline_metrics.json"
    e1b_acc = json.loads(e1b_path.read_text())["test_acc"] if e1b_path.exists() else None

    metrics = {
        "exp_name": "e1c_multiomics_baseline",
        "modalities": ["clinical_cognitive", "csf_basic", "dti", "csf_nfl", "csf_proteomics_top20", "csf_metabolomics_top20"],
        "n_train": len(y_train_i), "n_val": len(y_val_i), "n_test": len(y_test_i),
        "selected_proteomics": prot_top, "selected_metabolomics": metab_top,
        "test_acc": acc, "test_macro_f1": f1,
        "test_confusion_matrix": cm, "classes": CLASSES,
        "feature_importances": importances,
        "comparison_to_e1b_acc": e1b_acc,
    }
    with open(RESULTS_DIR / "e1c_multiomics_baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"E1c TEST  acc={acc:.3f}  macro_f1={f1:.3f}   (E1b was acc={e1b_acc})")
    print("Top 15 feature importances:")
    for k, v in list(importances.items())[:15]:
        print(f"  {k:<25} {v:.4f}")


if __name__ == "__main__":
    main()
