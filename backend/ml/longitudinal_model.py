"""
LSTM-based longitudinal model for Alzheimer's progression tracking.

Learns from sequences of (MMSE, CDR, time_delta) across patient visits
to predict whether the patient is on a stable, declining, or rapid-decline
trajectory — and estimates risk of reaching severe dementia.

Labels:
  0 = stable
  1 = declining
  2 = rapidly_declining
"""

import os
import numpy as np
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

TRAJECTORY_LABELS = ["stable", "declining", "rapidly_declining"]
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
LSTM_PATH = os.path.join(MODEL_DIR, "longitudinal_lstm.pt")
GBM_PATH = os.path.join(MODEL_DIR, "trajectory_gbm.pkl")


def seq_to_features(seq: np.ndarray) -> np.ndarray:
    """
    Convert a padded visit sequence (T,3) of [mmse/30, cdr/3, time] into the
    9 hand-crafted trajectory features used by the gradient-boosted tracker.
    Shared by training and inference so the feature space is identical.
    """
    m = seq[:, 0] * 30.0
    c = seq[:, 1] * 3.0
    keep = seq.sum(axis=1) != 0
    m, c = m[keep], c[keep]
    if len(m) < 2:
        return np.array([m[-1] if len(m) else 0, 0, 0, 0, 0,
                         c[-1] if len(c) else 0, 0, len(m), 0], dtype=np.float32)
    x = np.arange(len(m))
    slope = np.polyfit(x, m, 1)[0]
    curv = np.polyfit(x, m, 2)[0] if len(m) >= 3 else 0.0
    return np.array([
        m[-1], m[0], m.max() - m.min(), slope, curv,
        c[-1], c[-1] - c[0], len(m), len(m),
    ], dtype=np.float32)


# ------------------------------------------------------------------
# PyTorch LSTM model
# ------------------------------------------------------------------

if TORCH_AVAILABLE:
    class LongitudinalLSTM(nn.Module):
        """
        Bidirectional LSTM that encodes a visit sequence and outputs:
          - trajectory class probabilities (3 classes)
          - progression risk score (0-1)
        """

        def __init__(
            self,
            input_size: int = 3,      # mmse_norm, cdr_norm, time_norm
            hidden_size: int = 64,
            num_layers: int = 2,
            dropout: float = 0.3,
            num_classes: int = 3,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers

            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )

            lstm_out_size = hidden_size * 2  # bidirectional

            self.attention = nn.Sequential(
                nn.Linear(lstm_out_size, 32),
                nn.Tanh(),
                nn.Linear(32, 1),
            )

            self.classifier = nn.Sequential(
                nn.Linear(lstm_out_size, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, num_classes),
            )

            self.risk_head = nn.Sequential(
                nn.Linear(lstm_out_size, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            """
            x: (batch, seq_len, 3)
            Returns: (class_logits (batch,3), risk_score (batch,1))
            """
            lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

            # Attention over timesteps
            attn_weights = torch.softmax(
                self.attention(lstm_out).squeeze(-1), dim=1
            )  # (batch, seq_len)
            context = (lstm_out * attn_weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden*2)

            logits = self.classifier(context)    # (batch, 3)
            risk = self.risk_head(context)       # (batch, 1)
            return logits, risk


# ------------------------------------------------------------------
# Wrapper that works even without PyTorch (falls back to heuristic)
# ------------------------------------------------------------------

class LongitudinalTracker:
    """
    High-level wrapper for the LSTM tracker.
    Falls back to heuristic-based trajectory if PyTorch not available.
    """

    def __init__(self):
        self._model: Optional[object] = None      # LSTM (fallback)
        self._gbm: Optional[object] = None         # gradient-boosted tracker (preferred)
        self._device = "cpu"
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Training (PyTorch path)
    # ------------------------------------------------------------------

    def fit(
        self,
        sequences: np.ndarray,   # (n_samples, seq_len, 3)
        labels: np.ndarray,       # (n_samples,) trajectory class 0/1/2
        epochs: int = 50,
        lr: float = 1e-3,
    ) -> "LongitudinalTracker":
        if not TORCH_AVAILABLE:
            print("PyTorch not available — using heuristic tracker only.")
            self._is_fitted = True
            return self

        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = str(device)

        X = torch.tensor(sequences, dtype=torch.float32).to(device)
        y = torch.tensor(labels, dtype=torch.long).to(device)
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        model = LongitudinalLSTM().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits, _ = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                print(f"  LSTM epoch {epoch+1}/{epochs} — loss {total_loss/len(loader):.4f}")

        self._model = model
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        """
        sequence: shape (seq_len, 3) — single patient
        Returns: (trajectory_label, progression_risk_0_to_1)

        Preference order: gradient-boosted tracker (best on small data) >
        LSTM > rule-based slope heuristic.
        """
        if self._gbm is not None:
            return self._predict_gbm(sequence)
        if TORCH_AVAILABLE and self._model is not None:
            return self._predict_lstm(sequence)
        return self._predict_heuristic(sequence)

    def _predict_gbm(self, sequence: np.ndarray) -> Tuple[str, float]:
        feats = seq_to_features(sequence).reshape(1, -1)
        probs = self._gbm.predict_proba(feats)[0]
        idx = int(np.argmax(probs))
        # Progression risk: weight the decline classes.
        risk = float(np.dot(probs, [0.15, 0.55, 0.95]))
        return TRAJECTORY_LABELS[idx], risk

    def _predict_lstm(self, sequence: np.ndarray) -> Tuple[str, float]:
        import torch
        self._model.eval()
        with torch.no_grad():
            x = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)
            logits, risk = self._model(x)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()
            traj_idx = int(np.argmax(probs))
            return TRAJECTORY_LABELS[traj_idx], float(risk.squeeze())

    def _predict_heuristic(self, sequence: np.ndarray) -> Tuple[str, float]:
        """
        Rule-based fallback using MMSE slope from the sequence.
        Expects sequence[:, 0] = mmse_normalized (0-1).
        """
        mmse_vals = sequence[:, 0] * 30.0  # denormalize
        # Remove leading zero-padding
        nonzero = mmse_vals[mmse_vals > 0]
        if len(nonzero) < 2:
            return "stable", 0.2

        slope = np.polyfit(np.arange(len(nonzero)), nonzero, 1)[0]  # points per visit

        if slope >= -0.5:
            return "stable", max(0.0, 0.2 + abs(slope) * 0.1)
        elif slope >= -1.5:
            return "declining", 0.5 + abs(slope) * 0.1
        else:
            return "rapidly_declining", min(1.0, 0.75 + abs(slope) * 0.05)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = LSTM_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if TORCH_AVAILABLE and self._model is not None:
            import torch
            torch.save(self._model.state_dict(), path)
        return path

    def load(self, path: str = LSTM_PATH) -> "LongitudinalTracker":
        # Prefer the gradient-boosted tracker when present (stronger on OASIS).
        if os.path.exists(GBM_PATH):
            import pickle
            with open(GBM_PATH, "rb") as f:
                self._gbm = pickle.load(f)
            self._is_fitted = True

        if TORCH_AVAILABLE and os.path.exists(path):
            import torch
            model = LongitudinalLSTM()
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.eval()
            self._model = model
            self._is_fitted = True
        return self

    def is_saved(self, path: str = LSTM_PATH) -> bool:
        return os.path.exists(path) or os.path.exists(GBM_PATH)
