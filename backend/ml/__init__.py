"""Alzheimer's prediction ML package."""

# IMPORTANT (Windows): torch must be imported before xgboost, otherwise
# xgboost's OpenMP runtime is loaded first and torch's c10.dll fails to
# initialize (OSError WinError 1114). Importing torch here — before any
# submodule pulls in xgboost — guarantees the correct load order.
try:
    import torch  # noqa: F401
except Exception:
    pass

from .predictor import AlzheimerPredictor
from .schemas import PatientData, PredictionResult, VisitRecord

__all__ = ["AlzheimerPredictor", "PatientData", "PredictionResult", "VisitRecord"]
