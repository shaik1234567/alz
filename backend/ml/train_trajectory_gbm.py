"""
Alternative to the LSTM: a gradient-boosted classifier on hand-crafted
trajectory features. On tiny longitudinal data (OASIS: ~150 patients) a
feature-based model often generalises better than a sequence network.

Features per patient visit sequence:
  latest MMSE, first MMSE, MMSE range, MMSE slope (pts/visit),
  MMSE curvature (2nd-order), latest CDR, CDR change, n_visits, time span.

Compares CV accuracy against the LSTM; we keep whichever is stronger.
Run:  python -m backend.ml.train_trajectory_gbm
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings("ignore")

from backend.ml.train_lstm import (
    load_oasis_longitudinal, build_sequences, OASIS_LONG, TRAJECTORY_LABELS,
)
from backend.ml.longitudinal_model import seq_to_features   # single source of truth

ROOT = Path(__file__).resolve().parents[2]
SAVE = ROOT / "backend" / "ml" / "saved_models" / "trajectory_gbm.pkl"


def main() -> None:
    print("=" * 60)
    print("TRAJECTORY MODEL — Gradient Boosting on hand-crafted features")
    print("=" * 60)
    df = load_oasis_longitudinal(OASIS_LONG)
    seqs, labels = build_sequences(df)          # one row per patient
    X = np.vstack([seq_to_features(s) for s in seqs])
    y = labels
    print(f"Feature matrix: {X.shape}")

    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=3,
        l2_regularization=1.0, random_state=42,
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=skf)
    print(f"CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  (LSTM reference test acc was ~0.52-0.63)")

    clf.fit(X, y)
    import pickle
    SAVE.write_bytes(pickle.dumps(clf))
    print(f"Saved -> {SAVE.name}")


if __name__ == "__main__":
    main()
