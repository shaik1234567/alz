"""
Training script — trains the tabular ensemble on the available CSV datasets.

Run from the project root:
    python -m backend.ml.train

Datasets used:
  - Alzheimer_s Disease Dataset.csv      (primary clinical dataset, 35 features)
  - clinic data/oasis_longitudinal.csv   (longitudinal MMSE/CDR for LSTM)
  - clinic data/oasis_cross-sectional.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Allow running from root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from backend.ml.feature_engineering import TABULAR_FEATURE_NAMES
from backend.ml.tabular_model import TabularEnsemble, SEVERITY_LABELS
from backend.ml.predictor import AlzheimerPredictor
from backend.ml.schemas import PatientData, VisitRecord

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DATA_PATH = os.path.join(ROOT, "Alzheimer_s Disease Dataset.csv")
OASIS_LONG = os.path.join(ROOT, "clinic data", "oasis_longitudinal.csv")


# ------------------------------------------------------------------
# Dataset loading + feature mapping
# ------------------------------------------------------------------

def load_alz_dataset(path: str) -> tuple:
    """
    Load the Alzheimer's Disease Dataset.csv and map to our feature schema.
    Returns (X, y) where y is 0-3 severity class.
    """
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} samples from {os.path.basename(path)}")
    print(f"Columns: {df.columns.tolist()}")

    # Flexible column mapping — handles different CSV header styles
    col_map = {
        "Age": "age",
        "Gender": "gender",
        "EducationLevel": "education_years",
        "MMSE": "mmse",
        "CDR": "cdr",
        "Diagnosis": "label",
        "FamilyHistoryAlzheimers": "family_history",
        "CardiovascularDisease": "cardiovascular_disease",
        "Diabetes": "diabetes",
        "Depression": "depression",
        "HeadInjury": "head_injury",
        "Hypertension": "hypertension",
        "PhysicalActivity": "physical_activity_days",
        "DietQuality": "diet_quality",
        "SleepQuality": "sleep_quality",
        "SocialEngagement": "social_activity_raw",
        "AlcoholConsumption": "alcohol_raw",
        "SmokingStatus": "smoking_raw",
        "APOE_e4": "apoe4_alleles",
        "FunctionalAssessment": "functional_assessment",
        "ADL": "adl",
        "MemoryComplaints": "memory_complaints",
        "BehavioralProblems": "behavioral_problems",
        "Confusion": "confusion",
        "Disorientation": "disorientation",
        "PersonalityChanges": "personality_changes",
        "DifficultyCompletingTasks": "difficulty_tasks",
        "Forgetfulness": "forgetfulness",
    }
    df = df.rename(columns=col_map)

    # Label encoding: map Diagnosis to 0-3
    label_mapping = {
        0: 0, 1: 1, 2: 2, 3: 3,  # if already numeric
        "NonDemented": 0, "VeryMildDemented": 1,
        "MildDemented": 2, "ModerateDemented": 3,
        "Nondemented": 0, "VeryMild Demented": 1,
        "Mild Demented": 2, "Moderate Demented": 3,
    }
    if "label" in df.columns:
        df["label"] = df["label"].map(label_mapping).fillna(df["label"])

    # Gender encoding
    gender_map = {"M": 1, "F": 0, "Male": 1, "Female": 0, 1: 1, 0: 0}
    df["gender_m"] = df.get("gender", pd.Series([1] * len(df))).map(gender_map).fillna(0)

    # Education
    df["education_years"] = pd.to_numeric(df.get("education_years", 12), errors="coerce").fillna(12)

    # SES (socioeconomic) — use default if absent
    df["ses"] = pd.to_numeric(df.get("ses", 3), errors="coerce").fillna(3)

    # Cognitive scores
    df["mmse"] = pd.to_numeric(df.get("mmse", 26), errors="coerce").fillna(26)
    df["cdr"] = pd.to_numeric(df.get("cdr", 0), errors="coerce").fillna(0)

    # Brain volume (use defaults if not present)
    df["nwbv"] = pd.to_numeric(df.get("nwbv", 0.72), errors="coerce").fillna(0.72)
    df["etiv"] = pd.to_numeric(df.get("etiv", 1500), errors="coerce").fillna(1500)
    df["asf"] = pd.to_numeric(df.get("asf", 1.0), errors="coerce").fillna(1.0)

    # Medical history booleans
    for col in ["family_history", "diabetes", "hypertension", "cardiovascular_disease",
                "head_injury", "depression"]:
        df[col] = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0).astype(int)

    df["apoe4_alleles"] = pd.to_numeric(df.get("apoe4_alleles", 0), errors="coerce").fillna(0)

    # Lifestyle
    df["physical_activity_days"] = pd.to_numeric(
        df.get("physical_activity_days", 3), errors="coerce"
    ).fillna(3)
    df["diet_quality"] = pd.to_numeric(df.get("diet_quality", 5), errors="coerce").fillna(5)
    df["sleep_hours"] = pd.to_numeric(df.get("sleep_hours", 7), errors="coerce").fillna(7)
    df["sleep_quality"] = pd.to_numeric(df.get("sleep_quality", 3), errors="coerce").fillna(3)
    df["cognitive_engagement"] = pd.to_numeric(df.get("cognitive_engagement", 1), errors="coerce").fillna(1).astype(int)
    df["urban_pollution"] = pd.to_numeric(df.get("urban_pollution", 3), errors="coerce").fillna(3)

    # Encode categorical lifestyle columns
    alcohol_raw = df.get("alcohol_raw", pd.Series(["never"] * len(df)))
    df["alcohol_occasional"] = (alcohol_raw == "occasional").astype(int)
    df["alcohol_regular"] = (alcohol_raw == "regular").astype(int)

    smoking_raw = df.get("smoking_raw", pd.Series(["never"] * len(df)))
    df["smoking_former"] = (smoking_raw == "former").astype(int)
    df["smoking_current"] = (smoking_raw == "current").astype(int)

    social_raw = df.get("social_activity_raw", pd.Series(["moderate"] * len(df)))
    df["social_moderate"] = (social_raw == "moderate").astype(int)
    df["social_active"] = (social_raw == "active").astype(int)

    df["living_family"] = pd.to_numeric(df.get("living_family", 1), errors="coerce").fillna(1).astype(int)
    df["living_facility"] = pd.to_numeric(df.get("living_facility", 0), errors="coerce").fillna(0).astype(int)

    # Derived features
    df["mmse_cdr_interaction"] = df["mmse"] * (df["cdr"] + 0.01)
    df["age_nwbv_ratio"] = df["age"] / df["nwbv"].replace(0, 0.001)
    df["lifestyle_composite"] = (
        df["physical_activity_days"] / 7.0 * 25 +
        df["diet_quality"] / 10.0 * 25 +
        df["sleep_quality"] / 5.0 * 20 +
        df["cognitive_engagement"] * 15 +
        df["social_active"] * 15
    )
    df["risk_factor_count"] = (
        df["family_history"] + df["apoe4_alleles"] + df["diabetes"] +
        df["hypertension"] + df["cardiovascular_disease"] +
        df["head_injury"] + df["depression"] +
        df["alcohol_regular"] + df["smoking_current"]
    )

    # Build feature matrix in exact column order
    feature_cols = [
        "age", "gender_m", "education_years", "ses",
        "mmse", "cdr", "nwbv", "etiv", "asf",
        "family_history", "apoe4_alleles", "diabetes", "hypertension",
        "cardiovascular_disease", "head_injury", "depression",
        "physical_activity_days", "diet_quality",
        "alcohol_occasional", "alcohol_regular",
        "smoking_former", "smoking_current",
        "sleep_hours", "sleep_quality",
        "social_moderate", "social_active", "cognitive_engagement",
        "living_family", "living_facility", "urban_pollution",
        "mmse_cdr_interaction", "age_nwbv_ratio",
        "lifestyle_composite", "risk_factor_count",
    ]

    # Keep only columns that exist
    existing_cols = [c for c in feature_cols if c in df.columns]
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        print(f"  Missing columns (filled with 0): {missing_cols}")
        for c in missing_cols:
            df[c] = 0

    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(int) if "label" in df.columns else None

    return X, y


# ------------------------------------------------------------------
# Main training routine
# ------------------------------------------------------------------

def train():
    print("=" * 60)
    print("Alzheimer's Prediction System — Training")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Dataset not found at {DATA_PATH}")
        print("Please ensure 'Alzheimer_s Disease Dataset.csv' is in the project root.")
        return

    X, y = load_alz_dataset(DATA_PATH)

    if y is None:
        print("ERROR: No 'Diagnosis' / 'label' column found in dataset.")
        return

    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"  Class {cls} ({SEVERITY_LABELS[cls]}): {cnt} samples")

    # Train/val/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    print(f"\nSplit: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # Train ensemble
    print("\nTraining tabular ensemble...")
    model = TabularEnsemble()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = np.array([model.predict(x) for x in X_test])
    print("\nTest Set Classification Report:")
    print(classification_report(y_test, y_pred, target_names=SEVERITY_LABELS))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save
    model.save()
    print(f"\n✓ Model saved to backend/ml/saved_models/tabular_ensemble.pkl")

    print("\nDone. Run `python -m backend.main` to start the API server.")


if __name__ == "__main__":
    train()
