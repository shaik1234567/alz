"""Input/output schemas for the prediction pipeline."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class VisitRecord:
    """Single clinical visit snapshot (for longitudinal LSTM tracking)."""
    mmse: float            # Mini-Mental State Examination 0-30
    cdr: float             # Clinical Dementia Rating 0/0.5/1/2/3
    date_offset_days: int  # Days since first visit (0 for baseline)


@dataclass
class PatientData:
    """Complete patient data payload for prediction."""

    # Demographics
    age: int
    gender: str               # 'M' or 'F'
    education_years: int      # years of formal education
    ses: int                  # socioeconomic status 1-5

    # Current cognitive scores
    mmse: float               # current MMSE (0-30; lower = worse)
    cdr: float                # current CDR (0/0.5/1/2/3)

    # Brain volume (from MRI report or radiology upload)
    nwbv: float               # normalized whole brain volume
    etiv: float               # estimated total intracranial volume
    asf: float                # atlas scaling factor

    # Medical history flags
    family_history: bool
    apoe4_alleles: int        # 0, 1, or 2
    diabetes: bool
    hypertension: bool
    cardiovascular_disease: bool
    head_injury: bool
    depression: bool

    # Lifestyle
    physical_activity_days_per_week: int   # 0-7
    diet_quality_score: float              # 1-10 self-rated
    alcohol_use: str                       # 'never'/'occasional'/'regular'
    smoking_status: str                    # 'never'/'former'/'current'
    sleep_hours: float
    sleep_quality: int                     # 1-5
    social_activity: str                   # 'isolated'/'moderate'/'active'
    cognitive_engagement: bool             # reads/puzzles/hobbies

    # Environment
    living_situation: str                  # 'alone'/'family'/'facility'
    urban_pollution_level: int             # 1-5 (1=rural, 5=highly urban)

    # Longitudinal history (populated after >= 2 visits)
    visit_history: List[VisitRecord] = field(default_factory=list)

    # MRI image path (optional — set when patient uploads scan)
    mri_image_path: Optional[str] = None


@dataclass
class PredictionResult:
    """Structured output from the prediction pipeline."""

    # Core prediction
    severity_class: str          # 'NonDemented'/'VeryMild'/'Mild'/'Moderate'
    severity_index: int          # 0-3 numeric
    risk_score: float            # 0-100 overall risk

    # Modality-specific outputs
    tabular_risk: float          # 0-1 from tabular ensemble
    mri_severity: Optional[str]  # severity from CNN (None if no scan)
    mri_confidence: Optional[float]

    # Longitudinal signal
    longitudinal_trend: str      # 'stable'/'declining'/'rapidly_declining'
    mmse_slope: Optional[float]  # MMSE points lost per month (None if single visit)

    # Caretaker trigger
    caretaker_recommended: bool
    caretaker_trigger_reason: str

    # Explainability
    top_risk_factors: List[str]  # top 5 feature names from SHAP
    shap_values: Optional[dict]  # feature -> shap value mapping
    grad_cam_path: Optional[str] # path to generated Grad-CAM overlay image

    # Clinical summary
    clinical_summary: str        # human-readable paragraph
