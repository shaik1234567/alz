"""
Attention-based multi-modal fusion layer.

Combines signals from:
  - Tabular ensemble (clinical + lifestyle + demographics)
  - MRI CNN (brain scan severity)
  - Longitudinal LSTM (visit trajectory)

Uses a learned attention mechanism to weight each modality, so the
network adapts when one modality is missing (e.g. no MRI uploaded).

Output: fused severity class (0-3) + risk score (0-100)
"""

import numpy as np
import os
import pickle
from typing import Optional, Tuple, List

SEVERITY_LABELS = ["NonDemented", "VeryMild", "Mild", "Moderate"]
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
FUSION_PATH = os.path.join(MODEL_DIR, "fusion_weights.pkl")

# Caretaker trigger thresholds
SEVERE_PROB_THRESHOLD = 0.60      # P(Mild) + P(Moderate) > this
RAPID_DECLINE_RISK_THRESHOLD = 0.70


class AttentionFusion:
    """
    Attention-weighted fusion of three modality probability vectors.

    When a modality is unavailable, its weight is zeroed and the
    attention is re-normalized across available modalities.
    """

    def __init__(self):
        # Learned attention weights (updated during training or calibration)
        # Initial priors: tabular is most reliable, MRI second, longitudinal third
        self._weights = np.array([0.45, 0.35, 0.20], dtype=np.float32)
        self._calibration_temp = 1.0   # temperature scaling for calibration
        self._is_calibrated = False

    # ------------------------------------------------------------------
    # Core fusion
    # ------------------------------------------------------------------

    def fuse(
        self,
        tabular_probs: np.ndarray,                    # shape (4,)
        mri_probs: Optional[np.ndarray] = None,       # shape (4,) or None
        longitudinal_risk: Optional[float] = None,    # 0-1 or None
        longitudinal_trajectory: Optional[str] = None,
    ) -> Tuple[str, int, float, np.ndarray]:
        """
        Returns: (severity_label, severity_index, risk_score_0_100, fused_probs)
        """
        # Build availability mask
        available = [True, mri_probs is not None, longitudinal_risk is not None]
        active_weights = self._weights.copy()
        for i, avail in enumerate(available):
            if not avail:
                active_weights[i] = 0.0

        # Normalize weights to sum to 1
        total = active_weights.sum()
        if total == 0:
            active_weights = np.array([1.0, 0.0, 0.0])
        else:
            active_weights /= total

        # Convert longitudinal risk to probability vector
        longitudinal_probs = self._risk_to_probs(longitudinal_risk, longitudinal_trajectory)

        # Weighted combination
        fused = (
            active_weights[0] * tabular_probs +
            active_weights[1] * (mri_probs if mri_probs is not None else np.zeros(4)) +
            active_weights[2] * longitudinal_probs
        )

        # Temperature scaling calibration
        fused_calibrated = self._calibrate(fused)

        severity_idx = int(np.argmax(fused_calibrated))
        severity_label = SEVERITY_LABELS[severity_idx]

        # Risk score: weighted sum mapping severity class to 0-100
        # Mild/Moderate carry high weight, rapid decline adds extra
        base_risk = float(np.dot(fused_calibrated, [0.0, 25.0, 60.0, 90.0]))
        if longitudinal_trajectory == "rapidly_declining":
            base_risk = min(100.0, base_risk * 1.15)
        elif longitudinal_trajectory == "declining":
            base_risk = min(100.0, base_risk * 1.07)

        return severity_label, severity_idx, base_risk, fused_calibrated

    def _risk_to_probs(
        self,
        risk: Optional[float],
        trajectory: Optional[str],
    ) -> np.ndarray:
        """Convert LSTM risk score + trajectory label into a class prob vector."""
        if risk is None:
            return np.zeros(4, dtype=np.float32)

        if trajectory == "rapidly_declining":
            # Push toward Mild/Moderate
            return np.array([0.0, 0.1, 0.4, 0.5], dtype=np.float32)
        elif trajectory == "declining":
            return np.array([0.05, 0.25, 0.45, 0.25], dtype=np.float32)
        else:  # stable
            # Mirror MMSE/CDR-like distribution
            p_severe = risk * 0.3
            p_mild = risk * 0.4
            p_verymild = risk * 0.2
            p_none = max(0.0, 1.0 - p_severe - p_mild - p_verymild)
            return np.array(
                [p_none, p_verymild, p_mild, p_severe], dtype=np.float32
            )

    def _calibrate(self, probs: np.ndarray) -> np.ndarray:
        """Temperature scaling calibration."""
        if self._calibration_temp == 1.0:
            return probs
        scaled = np.exp(np.log(probs + 1e-8) / self._calibration_temp)
        return scaled / scaled.sum()

    # ------------------------------------------------------------------
    # Caretaker trigger logic
    # ------------------------------------------------------------------

    def should_recommend_caretaker(
        self,
        fused_probs: np.ndarray,
        risk_score: float,
        trajectory: Optional[str],
        mmse_slope: Optional[float],
    ) -> Tuple[bool, str]:
        """
        Decide whether to recommend a caretaker based on fused predictions.
        Returns (should_trigger, reason_text).
        """
        p_severe = float(fused_probs[2] + fused_probs[3])   # P(Mild) + P(Moderate)
        reasons: List[str] = []

        if fused_probs[3] > 0.50:
            reasons.append("Model predicts Moderate Alzheimer's severity.")

        if p_severe > SEVERE_PROB_THRESHOLD:
            reasons.append(
                f"Combined probability of Mild/Moderate dementia is {p_severe*100:.0f}%."
            )

        if trajectory == "rapidly_declining":
            reasons.append("Patient shows rapidly declining cognitive trajectory across visits.")

        if mmse_slope is not None and mmse_slope < -2.0:
            reasons.append(
                f"MMSE declining at {abs(mmse_slope):.1f} points/month — significantly above normal."
            )

        if risk_score >= 75.0:
            reasons.append(f"Overall risk score is {risk_score:.0f}/100.")

        triggered = len(reasons) > 0
        reason_text = " ".join(reasons) if triggered else "Patient condition appears stable."
        return triggered, reason_text

    # ------------------------------------------------------------------
    # Calibration update (call with validation set outputs)
    # ------------------------------------------------------------------

    def calibrate(self, predicted_probs: np.ndarray, true_labels: np.ndarray):
        """Simple temperature scaling calibration using NLL optimization."""
        from scipy.optimize import minimize_scalar

        def nll(temp):
            calibrated = np.exp(np.log(predicted_probs + 1e-8) / temp)
            calibrated /= calibrated.sum(axis=1, keepdims=True)
            idx = np.arange(len(true_labels))
            return -np.log(calibrated[idx, true_labels] + 1e-8).mean()

        result = minimize_scalar(nll, bounds=(0.5, 5.0), method="bounded")
        self._calibration_temp = result.x
        self._is_calibrated = True

    def update_weights(self, tabular_w: float, mri_w: float, longitudinal_w: float):
        """Manually override modality weights (should sum to 1)."""
        w = np.array([tabular_w, mri_w, longitudinal_w], dtype=np.float32)
        self._weights = w / w.sum()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = FUSION_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"weights": self._weights, "temp": self._calibration_temp}, f)
        return path

    def load(self, path: str = FUSION_PATH) -> "AttentionFusion":
        if not os.path.exists(path):
            return self
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._weights = data["weights"]
        self._calibration_temp = data["temp"]
        self._is_calibrated = True
        return self
