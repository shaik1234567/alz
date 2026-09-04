"""
5-fold CV for E1 (clinical/cognitive XGBoost baseline), for the same
robustness reason as 13_train_cv.py -- replaces the single 87.5%/0.878
point estimate with a mean +/- std across folds. Fast (CPU, tabular),
runs in well under a minute total.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import CLASS_TO_IDX, CLASSES, ClinicalNormalizer, load_clinical_table, load_enriched_biomarker_table

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
N_FOLDS = 5


def main(enriched: bool = False):
    folds = pd.read_csv(DATA_DIR / "cv_folds.csv")
    folds = folds[folds.fold != -1]
    raw = load_enriched_biomarker_table() if enriched else load_clinical_table()

    fold_results = []
    for fold in range(N_FOLDS):
        test_ids = folds[folds.fold == fold].subject_id
        train_ids = folds[folds.fold != fold].subject_id
        y_train = folds.set_index("subject_id").loc[train_ids, "dx_class"]
        y_test = folds.set_index("subject_id").loc[test_ids, "dx_class"]

        normalizer = ClinicalNormalizer().fit(raw.reindex(train_ids).dropna(how="all"))
        X_train = normalizer.transform(raw.reindex(train_ids)).values
        X_test = normalizer.transform(raw.reindex(test_ids)).values
        y_train_i = y_train.map(CLASS_TO_IDX).values
        y_test_i = y_test.map(CLASS_TO_IDX).values

        model = xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
            num_class=len(CLASSES), eval_metric="mlogloss", random_state=42,
        )
        model.fit(X_train, y_train_i, verbose=False)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test_i, preds)
        f1 = f1_score(y_test_i, preds, average="macro", zero_division=0)
        print(f"fold {fold}: n_test={len(y_test_i)} acc={acc:.3f} f1={f1:.3f}")
        fold_results.append({"fold": fold, "n_test": len(y_test_i), "test_acc": acc, "test_macro_f1": f1})

    accs = [r["test_acc"] for r in fold_results]
    f1s = [r["test_macro_f1"] for r in fold_results]
    exp_name = "e1b_enriched_cv" if enriched else "e1_clinical_cv"
    summary = {
        "exp_name": exp_name, "n_folds": N_FOLDS, "fold_results": fold_results,
        "test_acc_mean": float(np.mean(accs)), "test_acc_std": float(np.std(accs)),
        "test_macro_f1_mean": float(np.mean(f1s)), "test_macro_f1_std": float(np.std(f1s)),
    }
    with open(RESULTS_DIR / f"{exp_name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{exp_name} FINAL: acc={summary['test_acc_mean']:.3f}+/-{summary['test_acc_std']:.3f}  f1={summary['test_macro_f1_mean']:.3f}+/-{summary['test_macro_f1_std']:.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--enriched", action="store_true")
    args = ap.parse_args()
    main(enriched=args.enriched)
