"""
Train the tabular ensemble on the unified, schema-consistent dataset.

Input : data/unified_training.csv  (built by build_unified_dataset.py)
        34 features that EXACTLY match feature_engineering.encode_patient,
        + a 4-class severity label.
Output: backend/ml/saved_models/tabular_ensemble.pkl
        backend/ml/saved_models/tabular_metrics.json

Run from project root:
    python -m backend.ml.train_tabular_unified
"""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")

from backend.ml.tabular_model import TabularEnsemble, SEVERITY_LABELS
from backend.ml.feature_engineering import TABULAR_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "unified_training.csv"
SAVE_DIR = ROOT / "backend" / "ml" / "saved_models"
METRICS = SAVE_DIR / "tabular_metrics.json"


def main() -> None:
    print("=" * 60)
    print("TABULAR ENSEMBLE TRAINING (4-class, unified schema)")
    print("=" * 60)

    df = pd.read_csv(DATA)
    X = df[TABULAR_FEATURE_NAMES].values.astype(np.float32)
    y = df["severity"].values.astype(int)
    groups = df["patient_id"].values      # multiple draws share a patient_id
    print(f"Samples: {len(X)}   Features: {X.shape[1]}   "
          f"Unique patients: {len(np.unique(groups))}")

    # Hold out 15% of PATIENTS (not rows) so simulation draws can't leak.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    g_tr = groups[tr_idx]

    # 5-fold stratified GROUP CV on the training patients.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    accs = []
    for k, (tr, va) in enumerate(sgkf.split(X_tr, y_tr, g_tr), 1):
        m = TabularEnsemble().fit(X_tr[tr], y_tr[tr])
        pred = np.array([m.predict(x) for x in X_tr[va]])
        acc = accuracy_score(y_tr[va], pred)
        accs.append(acc)
        print(f"  fold {k}: acc={acc:.4f}")
    print(f"CV accuracy (patient-grouped): {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    # Final fit on full train split
    model = TabularEnsemble().fit(X_tr, y_tr)
    pred = np.array([model.predict(x) for x in X_te])
    acc = accuracy_score(y_te, pred)
    print("\nHELD-OUT TEST")
    print(classification_report(y_te, pred, target_names=SEVERITY_LABELS,
                                zero_division=0))
    cm = confusion_matrix(y_te, pred)
    print("Confusion matrix:\n", cm)

    # Feature importance from RF
    imp = model.rf.feature_importances_
    order = np.argsort(imp)[::-1][:12]
    print("\nTop features (RandomForest):")
    for i in order:
        print(f"  {TABULAR_FEATURE_NAMES[i]:<24} {imp[i]:.4f}")

    path = model.save()
    METRICS.write_text(json.dumps({
        "cv_accuracy": round(float(np.mean(accs)), 4),
        "cv_std": round(float(np.std(accs)), 4),
        "test_accuracy": round(float(acc), 4),
        "confusion_matrix": cm.tolist(),
        "classes": SEVERITY_LABELS,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "top_features": [TABULAR_FEATURE_NAMES[i] for i in order],
    }, indent=2))
    print(f"\nSaved model -> {path}")
    print(f"Saved metrics -> {METRICS}")


if __name__ == "__main__":
    main()
