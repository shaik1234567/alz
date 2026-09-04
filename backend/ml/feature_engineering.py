"""Feature engineering — converts PatientData into model-ready numpy arrays."""

import numpy as np
from typing import Tuple, List
from .schemas import PatientData


# Ordered list of tabular feature names — must match training column order
TABULAR_FEATURE_NAMES: List[str] = [
    # Demographics
    "age", "gender_m", "education_years", "ses",
    # Cognitive
    "mmse", "cdr",
    # Brain volume
    "nwbv", "etiv", "asf",
    # Medical history
    "family_history", "apoe4_alleles", "diabetes", "hypertension",
    "cardiovascular_disease", "head_injury", "depression",
    # Lifestyle
    "physical_activity_days", "diet_quality", "alcohol_occasional",
    "alcohol_regular", "smoking_former", "smoking_current",
    "sleep_hours", "sleep_quality", "social_moderate", "social_active",
    "cognitive_engagement",
    # Environment
    "living_family", "living_facility", "urban_pollution",
    # Derived features
    "mmse_cdr_interaction",      # mmse * cdr — captures combined severity
    "age_nwbv_ratio",            # age / nwbv — brain atrophy relative to age
    "lifestyle_composite",       # weighted healthy lifestyle score
    "risk_factor_count",         # total number of risk flags active
]


def encode_patient(patient: PatientData) -> np.ndarray:
    """
    Convert PatientData into a 1-D numpy array of tabular features.
    Returns shape (n_features,).
    """
    gender_m = 1 if patient.gender.upper() == "M" else 0

    # Alcohol encoding
    alcohol_occasional = 1 if patient.alcohol_use == "occasional" else 0
    alcohol_regular = 1 if patient.alcohol_use == "regular" else 0

    # Smoking encoding
    smoking_former = 1 if patient.smoking_status == "former" else 0
    smoking_current = 1 if patient.smoking_status == "current" else 0

    # Social activity encoding
    social_moderate = 1 if patient.social_activity == "moderate" else 0
    social_active = 1 if patient.social_activity == "active" else 0

    # Living situation encoding
    living_family = 1 if patient.living_situation == "family" else 0
    living_facility = 1 if patient.living_situation == "facility" else 0

    # Derived features
    mmse_cdr = patient.mmse * (patient.cdr + 0.01)  # avoid zero-zero
    age_nwbv = patient.age / max(patient.nwbv, 0.001)

    # Composite lifestyle score: higher = healthier
    lifestyle_composite = (
        patient.physical_activity_days_per_week / 7.0 * 25 +
        patient.diet_quality_score / 10.0 * 25 +
        patient.sleep_quality / 5.0 * 20 +
        (1.0 if patient.cognitive_engagement else 0.0) * 15 +
        social_active * 15
    )

    # Count of active risk factors
    risk_count = sum([
        int(patient.family_history),
        patient.apoe4_alleles,
        int(patient.diabetes),
        int(patient.hypertension),
        int(patient.cardiovascular_disease),
        int(patient.head_injury),
        int(patient.depression),
        alcohol_regular,
        smoking_current,
    ])

    features = np.array([
        patient.age,
        gender_m,
        patient.education_years,
        patient.ses,
        patient.mmse,
        patient.cdr,
        patient.nwbv,
        patient.etiv,
        patient.asf,
        int(patient.family_history),
        patient.apoe4_alleles,
        int(patient.diabetes),
        int(patient.hypertension),
        int(patient.cardiovascular_disease),
        int(patient.head_injury),
        int(patient.depression),
        patient.physical_activity_days_per_week,
        patient.diet_quality_score,
        alcohol_occasional,
        alcohol_regular,
        smoking_former,
        smoking_current,
        patient.sleep_hours,
        patient.sleep_quality,
        social_moderate,
        social_active,
        int(patient.cognitive_engagement),
        living_family,
        living_facility,
        patient.urban_pollution_level,
        mmse_cdr,
        age_nwbv,
        lifestyle_composite,
        risk_count,
    ], dtype=np.float32)

    return features


def encode_visit_sequence(patient: PatientData, max_len: int = 12) -> np.ndarray:
    """
    Encode longitudinal visit history into a fixed-length sequence for LSTM.
    Each timestep = [mmse, cdr, day_offset_normalized].
    Returns shape (max_len, 3).
    Pads with zeros at the beginning if fewer than max_len visits.
    """
    visits = sorted(patient.visit_history, key=lambda v: v.date_offset_days)

    # Add current visit as the final entry
    from .schemas import VisitRecord
    max_offset = max((v.date_offset_days for v in visits), default=0)
    current_visit = VisitRecord(
        mmse=patient.mmse,
        cdr=patient.cdr,
        date_offset_days=max_offset + 90  # assume ~3 months since last
    )
    visits.append(current_visit)

    # Normalize
    max_day = max(v.date_offset_days for v in visits) or 1
    seq = np.array([
        [v.mmse / 30.0, v.cdr / 3.0, v.date_offset_days / max_day]
        for v in visits[-max_len:]  # keep last max_len visits
    ], dtype=np.float32)

    # Pad to max_len
    pad_len = max_len - len(seq)
    if pad_len > 0:
        seq = np.vstack([np.zeros((pad_len, 3), dtype=np.float32), seq])

    return seq  # shape (max_len, 3)


def compute_mmse_slope(patient: PatientData) -> float:
    """
    Compute MMSE decline rate (points per month) using linear regression.
    Returns 0.0 if fewer than 2 visits.
    """
    if len(patient.visit_history) < 2:
        return 0.0

    visits = sorted(patient.visit_history, key=lambda v: v.date_offset_days)
    days = np.array([v.date_offset_days for v in visits], dtype=np.float32)
    scores = np.array([v.mmse for v in visits], dtype=np.float32)

    # Simple least-squares slope
    days_months = days / 30.44
    slope = np.polyfit(days_months, scores, 1)[0]
    return float(slope)
