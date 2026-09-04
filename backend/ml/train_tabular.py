"""
Tabular model training script.

Dataset: Alzheimer's Disease Dataset (rabieelkharoua)
        kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset
        → download → place as:  data/alzheimers_disease_dataset.csv

Run from project root:
    python -m backend.ml.train_tabular

What this trains:
  - XGBoost + RandomForest + GradientBoosting soft-voting ensemble
  - SHAP explainer on the XGBoost sub-model
  - Saves to  backend/ml/saved_models/tabular_ensemble.pkl

Columns used (all 35 real columns from the dataset):
  PatientID, Age, Gender, Ethnicity, EducationLevel, BMI, Smoking,
  AlcoholConsumption, PhysicalActivity, DietQuality, SleepQuality,
  FamilyHistoryAlzheimers, CardiovascularDisease, Diabetes, Depression,
  HeadInjury, Hypertension, SystolicBP, DiastolicBP, CholesterolTotal,
  CholesterolLDL, CholesterolHDL, CholesterolTriglycerides,
  MMSE, FunctionalAssessment, MemoryComplaints, BehavioralProblems,
  ADL, Confusion, Disorientation, PersonalityChanges,
  DifficultyCompletingTasks, Forgetfulness, Diagnosis, DoctorInCharge
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]   # project root
sys.path.insert(0, str(ROOT))

from backend.ml.tabular_model import TabularEnsemble

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH    = ROOT / "data" / "alzheimers_disease_dataset.csv"
SAVE_DIR     = ROOT / "backend" / "ml" / "saved_models"
METRICS_PATH = SAVE_DIR / "tabular_metrics.json"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ── Feature definitions ───────────────────────────────────────────────────────

# Columns to drop before training
DROP_COLS = ["PatientID", "DoctorInCharge"]
TARGET_COL = "Diagnosis"          # 0 = No Alzheimer's, 1 = Yes Alzheimer's

# All 33 usable feature columns from the dataset
FEATURE_COLS = [
    # Demographics
    "Age", "Gender", "Ethnicity", "EducationLevel",
    # Lifestyle
    "BMI", "Smoking", "AlcoholConsumption", "PhysicalActivity",
    "DietQuality", "SleepQuality",
    # Medical history
    "FamilyHistoryAlzheimers", "CardiovascularDisease", "Diabetes",
    "Depression", "HeadInjury", "Hypertension",
    # Clinical measurements
    "SystolicBP", "DiastolicBP", "CholesterolTotal", "CholesterolLDL",
    "CholesterolHDL", "CholesterolTriglycerides",
    # Cognitive / functional
    "MMSE", "FunctionalAssessment", "MemoryComplaints",
    "BehavioralProblems", "ADL",
    # Symptoms
    "Confusion", "Disorientation", "PersonalityChanges",
    "DifficultyCompletingTasks", "Forgetfulness",
]

# ── Derived features added after loading ────────────────────────────────────

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer additional features that improve predictive power.
    These mirror what feature_engineering.py does at inference time.
    """
    # Cognitive decline composite
    df["mmse_functional"] = df["MMSE"] * df["FunctionalAssessment"]

    # Symptom burden count
    symptom_cols = [
        "MemoryComplaints", "BehavioralProblems", "Confusion",
        "Disorientation", "PersonalityChanges",
        "DifficultyCompletingTasks", "Forgetfulness",
    ]
    df["symptom_count"] = df[symptom_cols].sum(axis=1)

    # Vascular risk score
    df["vascular_risk"] = (
        df["Hypertension"] + df["CardiovascularDisease"] +
        df["Diabetes"] + (df["SystolicBP"] > 140).astype(int)
    )

    # Lifestyle health score (higher = healthier)
    df["lifestyle_score"] = (
        df["PhysicalActivity"] / 10 * 25 +
        df["DietQuality"] / 10 * 25 +
        df["SleepQuality"] / 10 * 20 +
        (1 - df["Smoking"]) * 15 +
        (df["AlcoholConsumption"] < 5).astype(int) * 15
    )

    # Total risk factor count
    risk_cols = [
        "FamilyHistoryAlzheimers", "CardiovascularDisease", "Diabetes",
        "Depression", "HeadInjury", "Hypertension", "Smoking",
    ]
    df["risk_factor_count"] = df[risk_cols].sum(axis=1)

    # Age × MMSE interaction (captures age-adjusted cognitive status)
    df["age_mmse"] = df["Age"] * df["MMSE"]

    # Cholesterol ratio (LDL/HDL — cardiovascular risk marker)
    df["chol_ratio"] = df["CholesterolLDL"] / (df["CholesterolHDL"] + 1e-6)

    return df


DERIVED_COLS = [
    "mmse_functional", "symptom_count", "vascular_risk",
    "lifestyle_score", "risk_factor_count", "age_mmse", "chol_ratio",
]

ALL_FEATURE_COLS = FEATURE_COLS + DERIVED_COLS


# ── Data loading ─────────────────────────────────────────────────────────────

def load_dataset(path: Path):
    print(f"Loading dataset from {path} ...")
    df = pd.read_csv(path)
    print(f"  Raw shape: {df.shape}")
    print(f"  Columns:   {df.columns.tolist()}")

    # Drop irrelevant columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # Validate target
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found. "
            f"Available: {df.columns.tolist()}"
        )

    # Validate features
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"  ⚠ Missing feature columns (will use 0): {missing}")
        for c in missing:
            df[c] = 0

    # Engineer derived features
    df = add_derived_features(df)

    # Build X, y
    X = df[ALL_FEATURE_COLS].copy()

    # Fill any remaining NaN
    X = X.fillna(X.median(numeric_only=True))

    y = df[TARGET_COL].values.astype(int)

    print(f"  Final feature matrix: {X.shape}")
    print(f"  Class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        label = "No Alzheimer's" if cls == 0 else "Alzheimer's"
        print(f"    {cls} ({label}): {cnt} samples ({cnt/len(y)*100:.1f}%)")

    return X.values.astype(np.float32), y, X.columns.tolist()


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, feature_names):
    y_pred  = np.array([model.predict(x) for x in X_test])
    y_proba = model.predict_proba(X_test)

    acc    = accuracy_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_proba[:, 1]) if y_proba.shape[1] == 2 else None
    report = classification_report(y_test, y_pred,
                                   target_names=["No Alzheimer's", "Alzheimer's"])
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*55}")
    print("TEST SET RESULTS")
    print('='*55)
    print(report)
    print("Confusion Matrix:")
    print(cm)
    if auc:
        print(f"\nROC-AUC: {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")

    # Feature importances from RF sub-model
    if hasattr(model.rf, "feature_importances_"):
        importances = model.rf.feature_importances_
        top_idx = np.argsort(importances)[::-1][:10]
        print("\nTop 10 Feature Importances (Random Forest):")
        for i in top_idx:
            print(f"  {feature_names[i]:<35} {importances[i]:.4f}")

    return {
        "accuracy": round(float(acc), 4),
        "roc_auc":  round(float(auc), 4) if auc else None,
        "confusion_matrix": cm.tolist(),
    }


# ── Cross-validation ──────────────────────────────────────────────────────────

def cross_validate(X, y, n_splits=5):
    print(f"\nRunning {n_splits}-fold stratified cross-validation ...")
    skf    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        m = TabularEnsemble()
        m.fit(X_tr, y_tr)

        y_pred = np.array([m.predict(x) for x in X_val])
        acc    = accuracy_score(y_val, y_pred)
        scores.append(acc)
        print(f"  Fold {fold}: accuracy = {acc:.4f}")

    mean_acc = float(np.mean(scores))
    std_acc  = float(np.std(scores))
    print(f"\n  CV mean accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    return mean_acc, std_acc


# ── Main ──────────────────────────────────────────────────────────────────────

def train():
    print("=" * 55)
    print("TABULAR MODEL TRAINING — Alzheimer's Disease Dataset")
    print("=" * 55)

    if not DATA_PATH.exists():
        print(f"\n❌  Dataset not found at: {DATA_PATH}")
        print("\nPlease download it from Kaggle:")
        print("  https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset")
        print("\nThen place the CSV file at:")
        print(f"  {DATA_PATH}")
        print("\nOr run the setup script first:")
        print("  python setup_datasets.py")
        return

    X, y, feature_names = load_dataset(DATA_PATH)

    # Hold out 15 % as a final test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    # Cross-validation on training split
    cv_mean, cv_std = cross_validate(X_train, y_train, n_splits=5)

    # Train final model on full training split
    print("\nTraining final ensemble on full training split ...")
    model = TabularEnsemble()
    model.fit(X_train, y_train)

    # Evaluate on held-out test set
    metrics = evaluate(model, X_test, y_test, feature_names)
    metrics["cv_mean_accuracy"] = round(cv_mean, 4)
    metrics["cv_std_accuracy"]  = round(cv_std, 4)
    metrics["train_samples"]    = int(len(X_train))
    metrics["test_samples"]     = int(len(X_test))
    metrics["feature_count"]    = int(len(feature_names))
    metrics["feature_names"]    = feature_names

    # Save model and metrics
    saved_path = model.save()
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅  Model saved to: {saved_path}")
    print(f"✅  Metrics saved to: {METRICS_PATH}")
    print("\nDone. The tabular ensemble is ready for inference.")


if __name__ == "__main__":
    train()
