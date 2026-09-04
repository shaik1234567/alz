"""
Tabular ensemble model for Alzheimer's severity prediction.

Architecture:
  - XGBoost classifier
  - Random Forest classifier
  - Gradient Boosting classifier
  - Soft-voting ensemble
  - SHAP explainability

Labels: 0=NonDemented, 1=VeryMild, 2=Mild, 3=Moderate
"""

import numpy as np
import pickle
import os
from typing import Tuple, Dict, Optional, List

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from .feature_engineering import TABULAR_FEATURE_NAMES

SEVERITY_LABELS = ["NonDemented", "VeryMild", "Mild", "Moderate"]
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")


class TabularEnsemble:
    """
    Stacking ensemble for 4-class severity.

    Base learners: RandomForest + GradientBoosting + ExtraTrees +
    HistGradientBoosting (+ XGBoost if available). Their out-of-fold class
    probabilities are stacked and a LogisticRegression meta-learner produces
    the final probabilities. Stacking learns HOW MUCH to trust each base model
    per class, which generalises better than the old fixed soft-vote average.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.rf = RandomForestClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )
        self.gb = GradientBoostingClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=42,
        )
        self.et = ExtraTreesClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )
        self.hgb = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=6,
            l2_regularization=1.0, random_state=42,
        )
        if XGB_AVAILABLE:
            self.xgb = xgb.XGBClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="mlogloss", random_state=42, n_jobs=-1,
            )
        else:
            self.xgb = None

        # Meta-learner combines base-model probabilities.
        self.meta = LogisticRegression(max_iter=2000, C=1.0)

        self._is_fitted = False
        self._shap_explainer: Optional[object] = None

    def _base_models(self):
        models = [self.rf, self.gb, self.et, self.hgb]
        if self.xgb is not None:
            models.append(self.xgb)
        return models

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularEnsemble":
        """Train base models + stacking meta-learner."""
        X_scaled = self.scaler.fit_transform(X)

        # Out-of-fold probabilities as meta-features (prevents the meta-learner
        # from overfitting to base models that memorised the training rows).
        meta_features = []
        for m in self._base_models():
            oof = cross_val_predict(m, X_scaled, y, cv=5, method="predict_proba", n_jobs=-1)
            meta_features.append(oof)
        meta_X = np.hstack(meta_features)

        # Fit each base model on the full training data.
        for m in self._base_models():
            m.fit(X_scaled, y)

        # Fit the meta-learner on the stacked out-of-fold probabilities.
        self.meta.fit(meta_X, y)

        if SHAP_AVAILABLE:
            base = self.xgb if self.xgb is not None else self.rf
            self._shap_explainer = shap.TreeExplainer(base)

        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """
        Stacked class probabilities.
        x: shape (n_features,) or (n_samples, n_features)
        Returns: shape (4,) or (n_samples, 4)
        """
        assert self._is_fitted, "Model not fitted. Call fit() or load()."
        single = x.ndim == 1
        if single:
            x = x.reshape(1, -1)

        x_scaled = self.scaler.transform(x)
        meta_X = np.hstack([m.predict_proba(x_scaled) for m in self._base_models()])
        out = self.meta.predict_proba(meta_X)
        return out[0] if single else out

    def predict(self, x: np.ndarray) -> int:
        proba = self.predict_proba(x)
        return int(np.argmax(proba))

    # ------------------------------------------------------------------
    # SHAP explainability
    # ------------------------------------------------------------------

    def explain(self, x: np.ndarray) -> Dict[str, float]:
        """
        Compute SHAP values for a single sample.
        Returns dict of feature_name -> shap_value for the predicted class.
        """
        if not SHAP_AVAILABLE or self._shap_explainer is None:
            return {}

        x_scaled = self.scaler.transform(x.reshape(1, -1))
        shap_values = self._shap_explainer.shap_values(x_scaled)

        predicted_class = self.predict(x)
        # shap_values is list[n_classes] of arrays (n_samples, n_features)
        if isinstance(shap_values, list):
            vals = shap_values[predicted_class][0]
        else:
            vals = shap_values[0]

        return {
            feat: float(val)
            for feat, val in zip(TABULAR_FEATURE_NAMES, vals)
        }

    def top_risk_factors(self, x: np.ndarray, n: int = 5) -> List[str]:
        """Return top-n feature names ranked by |SHAP value|."""
        shap_map = self.explain(x)
        if not shap_map:
            return []
        ranked = sorted(shap_map.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return [k for k, _ in ranked[:n]]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None) -> str:
        path = path or os.path.join(MODEL_DIR, "tabular_ensemble.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, path: Optional[str] = None) -> "TabularEnsemble":
        path = path or os.path.join(MODEL_DIR, "tabular_ensemble.pkl")
        with open(path, "rb") as f:
            return pickle.load(f)

    def is_saved(self, path: Optional[str] = None) -> bool:
        path = path or os.path.join(MODEL_DIR, "tabular_ensemble.pkl")
        return os.path.exists(path)
