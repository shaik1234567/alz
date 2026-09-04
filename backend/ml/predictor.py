"""
AlzheimerPredictor — the single entry point for the web API.

Usage:
    predictor = AlzheimerPredictor()
    predictor.load()   # loads saved models from disk

    result = predictor.predict(patient_data)
    # result.severity_class, result.risk_score, result.caretaker_recommended, ...
"""

import os
import numpy as np
from typing import Optional

from .schemas import PatientData, PredictionResult
from .feature_engineering import encode_patient, encode_visit_sequence, compute_mmse_slope
from .tabular_model import TabularEnsemble, SEVERITY_LABELS
from .longitudinal_model import LongitudinalTracker
from .mri_model import MRIClassifier
from .fusion import AttentionFusion

# LLM narrator (imported lazily so the ML package doesn't hard-depend on it)
try:
    from ..llm.clinical_narrator import ClinicalNarrator
    _narrator = ClinicalNarrator()
    LLM_AVAILABLE = True
except Exception:
    _narrator = None
    LLM_AVAILABLE = False

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")


class AlzheimerPredictor:
    """
    Orchestrates the full multi-modal prediction pipeline:
      1. Encode patient data
      2. Run tabular ensemble (XGBoost + RF + GB)
      3. Run LSTM longitudinal tracker (if visit history available)
      4. Run EfficientNet MRI classifier (if image uploaded)
      5. Fuse with attention weights
      6. Apply caretaker trigger logic
      7. Return structured PredictionResult
    """

    def __init__(self):
        self.tabular = TabularEnsemble()
        self.longitudinal = LongitudinalTracker()
        self.mri = MRIClassifier()
        self.fusion = AttentionFusion()
        self._loaded = False

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def load(self):
        """Load all saved model weights from disk."""
        if self.tabular.is_saved():
            self.tabular = TabularEnsemble.load()
            print("✓ Tabular ensemble loaded")
        else:
            print("⚠ Tabular model not found — predictions will use heuristic")

        if self.longitudinal.is_saved():
            self.longitudinal.load()
            print("✓ Longitudinal LSTM loaded")
        else:
            print("⚠ LSTM not found — using heuristic trajectory")

        if self.mri.is_saved():
            self.mri.load()
            print("✓ MRI classifier loaded")
        else:
            print("⚠ MRI model not found — MRI modality disabled")

        self.fusion.load()
        self._loaded = True
        return self

    def save_all(self):
        """Save all models to disk."""
        self.tabular.save()
        self.longitudinal.save()
        self.mri.save()
        self.fusion.save()

    # ------------------------------------------------------------------
    # Main prediction
    # ------------------------------------------------------------------

    def predict(self, patient: PatientData) -> PredictionResult:
        """
        Full prediction pipeline for a single patient.
        Returns a PredictionResult with all outputs populated.
        """

        # --- 1. Tabular features ---
        x_tab = encode_patient(patient)
        tabular_probs = self._get_tabular_probs(x_tab)

        # --- 2. Longitudinal (LSTM / heuristic) ---
        trajectory = None
        longitudinal_risk = None
        mmse_slope = None

        if len(patient.visit_history) >= 1:
            seq = encode_visit_sequence(patient)
            trajectory, longitudinal_risk = self.longitudinal.predict(seq)
            mmse_slope = compute_mmse_slope(patient)

        # --- 3. MRI CNN ---
        mri_probs = None
        mri_label = None
        mri_confidence = None
        grad_cam_path = None

        if patient.mri_image_path and os.path.exists(patient.mri_image_path):
            mri_label, mri_confidence, mri_probs = self.mri.predict(patient.mri_image_path)
            # Generate Grad-CAM overlay
            grad_cam_path = self.mri.generate_grad_cam(patient.mri_image_path)

        # --- 4. Attention fusion ---
        severity_label, severity_idx, risk_score, fused_probs = self.fusion.fuse(
            tabular_probs=tabular_probs,
            mri_probs=mri_probs,
            longitudinal_risk=longitudinal_risk,
            longitudinal_trajectory=trajectory,
        )

        # --- 5. Caretaker trigger ---
        trigger, trigger_reason = self.fusion.should_recommend_caretaker(
            fused_probs=fused_probs,
            risk_score=risk_score,
            trajectory=trajectory,
            mmse_slope=mmse_slope,
        )

        # --- 6. SHAP explainability ---
        shap_values = {}
        top_factors = []
        if self.tabular._is_fitted:
            try:
                shap_values = self.tabular.explain(x_tab)
                top_factors = self.tabular.top_risk_factors(x_tab, n=5)
            except Exception:
                pass

        # --- 7. Build clinical summary via LLM (falls back to rule-based) ---
        prediction_context = {
            "severity_class":          severity_label,
            "risk_score":              round(risk_score, 1),
            "mmse":                    patient.mmse,
            "cdr":                     patient.cdr,
            "longitudinal_trend":      trajectory or "insufficient_data",
            "mmse_slope":              mmse_slope,
            "mri_severity":            mri_label,
            "mri_confidence":          mri_confidence,
            "caretaker_recommended":   trigger,
            "caretaker_trigger_reason": trigger_reason,
            "top_risk_factors":        top_factors,
            "age":                     patient.age,
            "gender":                  patient.gender,
        }

        if LLM_AVAILABLE and _narrator is not None:
            summary = _narrator.generate_summary(prediction_context)
        else:
            summary = self._build_summary(
                patient, severity_label, risk_score, trajectory,
                mmse_slope, mri_label, trigger
            )

        return PredictionResult(
            severity_class=severity_label,
            severity_index=severity_idx,
            risk_score=round(risk_score, 1),
            tabular_risk=float(np.dot(tabular_probs, [0.0, 0.25, 0.65, 0.90])),
            mri_severity=mri_label,
            mri_confidence=mri_confidence,
            longitudinal_trend=trajectory or "insufficient_data",
            mmse_slope=mmse_slope,
            caretaker_recommended=trigger,
            caretaker_trigger_reason=trigger_reason,
            top_risk_factors=top_factors,
            shap_values=shap_values if shap_values else None,
            grad_cam_path=grad_cam_path,
            clinical_summary=summary,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_tabular_probs(self, x: np.ndarray) -> np.ndarray:
        """
        Get 4-class severity probabilities from the trained tabular ensemble.

        The old hardcoded MMSE/CDR heuristic has been removed — predictions now
        come only from the model trained on real clinic data (see
        build_unified_dataset.py / train_tabular_unified.py). If the model is
        not present we fail loudly rather than return a fabricated result.
        """
        if not self.tabular._is_fitted:
            raise RuntimeError(
                "Tabular model not loaded. Train it first with "
                "`python -m backend.ml.train_tabular_unified` (which needs "
                "`python -m backend.ml.build_unified_dataset` to have run)."
            )
        return self.tabular.predict_proba(x)

    def _build_summary(
        self,
        patient: PatientData,
        severity: str,
        risk: float,
        trajectory: Optional[str],
        slope: Optional[float],
        mri_label: Optional[str],
        trigger: bool,
    ) -> str:
        parts = [
            f"Patient is a {patient.age}-year-old {patient.gender} with current MMSE of "
            f"{patient.mmse:.0f}/30 and CDR of {patient.cdr}.",
            f"The model predicts {severity} Alzheimer's severity with an overall risk score of "
            f"{risk:.0f}/100.",
        ]

        if trajectory:
            traj_map = {
                "stable": "cognitive trajectory is currently stable",
                "declining": "patient shows a declining cognitive trajectory",
                "rapidly_declining": "patient is on a rapidly declining cognitive trajectory — "
                                     "intervention is strongly recommended",
            }
            parts.append(f"Longitudinal analysis indicates {traj_map.get(trajectory, trajectory)}.")

        if slope is not None and slope < -0.5:
            parts.append(
                f"MMSE is declining at approximately {abs(slope):.1f} points per month."
            )

        if mri_label:
            parts.append(f"Brain MRI analysis suggests {mri_label} classification.")

        if trigger:
            parts.append(
                "Based on the current assessment, a professional caretaker is recommended."
            )

        return " ".join(parts)

    # ------------------------------------------------------------------
    # Training convenience method
    # ------------------------------------------------------------------

    def train_tabular(self, X: np.ndarray, y: np.ndarray):
        """Train the tabular ensemble on prepared feature matrix X and labels y."""
        self.tabular.fit(X, y)
        self.tabular.save()
        print(f"✓ Tabular ensemble trained on {len(X)} samples and saved.")
