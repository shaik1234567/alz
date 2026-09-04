"""
LSTM longitudinal model training script.

Dataset: OASIS-1 Shinohara (ninadaithal) — oasis_longitudinal.csv
        kaggle.com/datasets/ninadaithal/oasis-1-shinohara
        → download → place as:  data/oasis_longitudinal.csv

Also works with:  data/oasis_cross_sectional.csv  (for single-visit baseline)

What this trains:
  Bidirectional LSTM that reads a patient's visit sequence
  (MMSE, CDR, days since baseline) and predicts one of three trajectories:
    0 = stable
    1 = declining
    2 = rapidly_declining

  The trajectory label is derived from the per-patient MMSE slope:
    slope >= -0.3  pts/month  →  stable
    slope in [-1.0, -0.3)     →  declining
    slope <  -1.0             →  rapidly_declining

Run:
    python -m backend.ml.train_lstm

Outputs:
    backend/ml/saved_models/longitudinal_lstm.pt    ← best weights
    backend/ml/saved_models/lstm_metrics.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SAVE_DIR      = ROOT / "backend" / "ml" / "saved_models"
OASIS_LONG    = ROOT / "data" / "oasis_longitudinal.csv"
OASIS_CROSS   = ROOT / "data" / "oasis_cross_sectional.csv"
MODEL_PATH    = SAVE_DIR / "longitudinal_lstm.pt"
METRICS_PATH  = SAVE_DIR / "lstm_metrics.json"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
MAX_SEQ_LEN   = 12      # max visits per patient
BATCH_SIZE    = 32
EPOCHS        = 80
LR            = 1e-3
HIDDEN_SIZE   = 64
NUM_LAYERS    = 2
DROPOUT       = 0.3
SEED          = 42

# Slope thresholds (MMSE points per month)
SLOPE_STABLE       = -0.3
SLOPE_RAPID        = -1.0

TRAJECTORY_LABELS = ["stable", "declining", "rapidly_declining"]

# ── Column name mapping ───────────────────────────────────────────────────────
# OASIS longitudinal CSV uses these column names:
OASIS_COLS = {
    "subject_id": ["Subject ID", "ID", "subject_id"],
    "visit":      ["Visit", "visit", "MR Delay"],
    "mmse":       ["MMSE", "mmse"],
    "cdr":        ["CDR", "cdr"],
    "age":        ["Age", "age"],
    "educ":       ["Educ", "educ", "EDUC"],
    "ses":        ["SES", "ses"],
    "nwbv":       ["nWBV", "nwbv"],
    "etiv":       ["eTIV", "etiv"],
    "asf":        ["ASF", "asf"],
    "mr_delay":   ["MR Delay", "mr_delay", "Visit"],
}


def find_col(df: pd.DataFrame, candidates: list) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ── Data loading ──────────────────────────────────────────────────────────────

def load_oasis_longitudinal(path: Path) -> pd.DataFrame:
    print(f"Loading {path.name} ...")
    df = pd.read_csv(path)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    return df


def build_sequences(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a longitudinal dataframe into padded visit sequences and trajectory labels.

    Returns:
      sequences : (n_patients, MAX_SEQ_LEN, 3)  — [mmse_norm, cdr_norm, time_norm]
      labels    : (n_patients,)                  — 0/1/2
    """
    # Resolve column names
    id_col  = find_col(df, OASIS_COLS["subject_id"])
    mmse_col = find_col(df, OASIS_COLS["mmse"])
    cdr_col  = find_col(df, OASIS_COLS["cdr"])
    delay_col= find_col(df, OASIS_COLS["mr_delay"]) or find_col(df, OASIS_COLS["visit"])

    if not id_col or not mmse_col:
        raise ValueError(
            f"Could not find required columns. "
            f"Need subject_id and MMSE. Found: {df.columns.tolist()}"
        )

    # Group by patient
    groups: Dict[str, List[dict]] = defaultdict(list)
    for _, row in df.iterrows():
        pid  = str(row[id_col]).strip()
        mmse = pd.to_numeric(row.get(mmse_col, np.nan), errors="coerce")
        cdr  = pd.to_numeric(row.get(cdr_col,  0.0),  errors="coerce")
        delay= pd.to_numeric(row.get(delay_col, 0),   errors="coerce")
        if not np.isnan(mmse):
            groups[pid].append({
                "mmse":  float(mmse),
                "cdr":   float(cdr)  if not np.isnan(cdr)   else 0.0,
                "delay": float(delay) if not np.isnan(delay) else 0.0,
            })

    # Filter patients with at least 2 visits
    multi_visit = {pid: sorted(visits, key=lambda v: v["delay"])
                   for pid, visits in groups.items()
                   if len(visits) >= 2}

    print(f"\n  Patients total: {len(groups)}")
    print(f"  Patients with >= 2 visits: {len(multi_visit)}")

    if len(multi_visit) < 10:
        print("\n  ⚠  Very few longitudinal patients. Will use cross-sectional with synthetic augmentation.")
        return augment_single_visit(groups)

    # ── First pass: compute the real per-patient MMSE slope for everyone ──
    patient_slopes = []
    for pid, visits in multi_visit.items():
        days   = np.array([v["delay"] for v in visits], dtype=float)
        mmse_v = np.array([v["mmse"]  for v in visits], dtype=float)
        months = days / 30.44
        span = months[-1] - months[0]
        slope = np.polyfit(months, mmse_v, 1)[0] if span >= 1.0 else 0.0
        patient_slopes.append((pid, visits, slope))

    slopes_arr = np.array([s for _, _, s in patient_slopes])
    print(f"\n  Slope statistics (MMSE pts/month):")
    print(f"    mean={slopes_arr.mean():.3f}  std={slopes_arr.std():.3f}  "
          f"min={slopes_arr.min():.3f}  max={slopes_arr.max():.3f}")

    # ── Data-driven thresholds ──────────────────────────────────────────
    # OASIS visit spans are short, so absolute clinical monthly thresholds
    # (-0.3 / -1.0) collapse ~97% of patients into "stable". Instead we cut
    # the REAL slope distribution at its 60th / 30th percentiles so the three
    # trajectory classes reflect this cohort's actual decline spread. Anyone
    # improving/flat -> stable; the fastest-declining third -> rapid.
    t_stable = float(np.percentile(slopes_arr, 60))   # above this = stable
    t_rapid  = float(np.percentile(slopes_arr, 30))   # below this = rapid
    print(f"  Data-driven cut-offs: stable>= {t_stable:.3f}, "
          f"rapid< {t_rapid:.3f} (pts/month)")

    def label_for(slope: float) -> int:
        if slope >= t_stable:
            return 0
        if slope >= t_rapid:
            return 1
        return 2

    def make_seq(visits) -> np.ndarray:
        max_delay = max(v["delay"] for v in visits) or 1.0
        seq = np.array([
            [v["mmse"] / 30.0, v["cdr"] / 3.0, v["delay"] / max_delay]
            for v in visits[-MAX_SEQ_LEN:]
        ], dtype=np.float32)
        pad = MAX_SEQ_LEN - len(seq)
        if pad > 0:
            seq = np.vstack([np.zeros((pad, 3), dtype=np.float32), seq])
        return seq

    # ── Build ONE base sequence per real patient (no augmentation here) ──
    # Augmentation is applied later, to the TRAIN split only, to avoid
    # leaking jittered copies of a patient into the test set.
    sequences, labels = [], []
    for pid, visits, slope in patient_slopes:
        sequences.append(make_seq(visits))
        labels.append(label_for(slope))

    sequences = np.array(sequences, dtype=np.float32)
    labels    = np.array(labels, dtype=np.int64)

    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n  Trajectory distribution (real patients, pre-augmentation):")
    for cls, cnt in zip(unique, counts):
        print(f"    {TRAJECTORY_LABELS[cls]:<20} {cnt:>5} ({cnt/len(labels)*100:.1f}%)")

    return sequences, labels


def augment_train(X: np.ndarray, y: np.ndarray, k: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expand the TRAIN split with k jittered copies per sequence.
    Gaussian noise on MMSE/CDR channels models test-retest variability —
    grounded in the real trajectories, not invented dynamics. Applied only
    after the train/test split so there is no patient leakage.
    """
    rng = np.random.default_rng(SEED)
    out_X, out_y = [X], [y]
    for _ in range(k):
        noise = np.zeros_like(X)
        noise[:, :, 0] = rng.normal(0, 0.7 / 30.0, size=X[:, :, 0].shape)  # mmse ch
        noise[:, :, 1] = rng.normal(0, 0.05 / 3.0, size=X[:, :, 1].shape)  # cdr ch
        jit = X.copy()
        mask = (X.sum(axis=2, keepdims=True) != 0)   # don't perturb padding
        jit = np.clip(jit + noise * mask, 0, 1)
        out_X.append(jit.astype(np.float32))
        out_y.append(y)
    return np.concatenate(out_X), np.concatenate(out_y)


def augment_single_visit(groups: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fallback: generate synthetic multi-visit sequences from single-visit data
    by adding plausible noise to simulate a longitudinal trajectory.
    Used only when the CSV lacks multi-visit patients.
    """
    print("  Using synthetic augmentation for longitudinal sequences ...")
    sequences, labels = [], []
    rng = np.random.default_rng(SEED)

    for pid, visits in groups.items():
        base_mmse = visits[0]["mmse"]
        base_cdr  = visits[0]["cdr"]

        # Random slope between -2.0 and +0.2
        slope = rng.uniform(-2.0, 0.2)
        n_visits = rng.integers(3, MAX_SEQ_LEN + 1)
        delays = np.sort(rng.uniform(0, 900, size=n_visits))

        seq = []
        for i, d in enumerate(delays):
            m = np.clip(base_mmse + slope * (d / 30.44) + rng.normal(0, 0.5), 0, 30)
            c = np.clip(base_cdr  + max(0, -slope / 5) * i + rng.normal(0, 0.05), 0, 3)
            seq.append([m / 30.0, c / 3.0, d / (delays[-1] + 1e-6)])

        seq = np.array(seq[-MAX_SEQ_LEN:], dtype=np.float32)
        pad = MAX_SEQ_LEN - len(seq)
        if pad > 0:
            seq = np.vstack([np.zeros((pad, 3), dtype=np.float32), seq])

        label = 0 if slope >= SLOPE_STABLE else (1 if slope >= SLOPE_RAPID else 2)
        sequences.append(seq)
        labels.append(label)

    return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.int64)


# ── Model ─────────────────────────────────────────────────────────────────────

def build_lstm_model():
    # Reuse the EXACT inference model class so the saved state_dict loads back
    # into LongitudinalTracker without key/shape mismatches.
    from backend.ml.longitudinal_model import LongitudinalLSTM
    return LongitudinalLSTM(
        input_size=3, hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS, dropout=DROPOUT, num_classes=3,
    )


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("LSTM LONGITUDINAL MODEL TRAINING — OASIS Dataset")
    print("=" * 60)

    # Find data source
    if OASIS_LONG.exists():
        df = load_oasis_longitudinal(OASIS_LONG)
    elif OASIS_CROSS.exists():
        print(f"  (longitudinal CSV not found, using cross-sectional: {OASIS_CROSS.name})")
        df = load_oasis_longitudinal(OASIS_CROSS)
    else:
        print(f"\n❌  OASIS CSV not found.")
        print("    Download from Kaggle:")
        print("    https://www.kaggle.com/datasets/ninadaithal/oasis-1-shinohara")
        print(f"\n    Place the file at: {OASIS_LONG}")
        print("    Or run: python setup_datasets.py")
        return

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
        from sklearn.utils.class_weight import compute_class_weight
    except ImportError as e:
        print(f"\n❌  Missing library: {e}")
        print("    Install with: pip install torch scikit-learn")
        return

    # ── Build sequences ──────────────────────────────────────────────────
    sequences, labels = build_sequences(df)

    if len(sequences) < 20:
        print("❌  Too few samples to train. Need at least 20 patients.")
        return

    # ── Split ────────────────────────────────────────────────────────────
    X_tr, X_test, y_tr, y_test = train_test_split(
        sequences, labels, test_size=0.15, random_state=SEED, stratify=labels
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15, random_state=SEED, stratify=y_tr
    )
    print(f"\nReal-patient split: train={len(X_tr)} / val={len(X_val)} / test={len(X_test)}")

    # Augment TRAIN ONLY (no leakage into val/test)
    X_tr, y_tr = augment_train(X_tr, y_tr, k=12)
    print(f"After train-only augmentation: train={len(X_tr)}")

    # Class weights
    cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    cw_tensor = torch.tensor(cw, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    def to_loader(X, y, shuffle):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = to_loader(X_tr,   y_tr,   shuffle=True)
    val_loader   = to_loader(X_val,  y_val,  shuffle=False)
    test_loader  = to_loader(X_test, y_test, shuffle=False)

    # ── Build model ──────────────────────────────────────────────────────
    model     = build_lstm_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=8, factor=0.5
    )

    print(f"\nTrainable parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loop ─────────────────────────────────────────────────────────────
    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item()

        # Validation
        model.eval()
        v_loss = v_correct = v_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits, _ = model(xb)
                v_loss    += criterion(logits, yb).item()
                v_correct += (logits.argmax(1) == yb).sum().item()
                v_total   += len(yb)

        v_acc = v_correct / v_total
        scheduler.step(v_acc)

        avg_t = t_loss / len(train_loader)
        avg_v = v_loss / len(val_loader)
        history["train_loss"].append(round(avg_t, 4))
        history["val_loss"].append(round(avg_v, 4))
        history["val_acc"].append(round(v_acc, 4))

        if epoch % 10 == 0 or v_acc > best_val_acc:
            print(f"Epoch {epoch:3d}/{EPOCHS}  train_loss={avg_t:.4f}  "
                  f"val_loss={avg_v:.4f}  val_acc={v_acc:.4f}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"             ↳ New best val_acc={best_val_acc:.4f} — saved.")

    # ── Test ─────────────────────────────────────────────────────────────
    print(f"\nLoading best model (val_acc={best_val_acc:.4f}) ...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits, _ = model(xb.to(device))
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(yb.numpy())

    test_acc = accuracy_score(all_labels, all_preds)
    print("\nTEST SET RESULTS")
    print("=" * 60)
    print(classification_report(all_labels, all_preds, target_names=TRAJECTORY_LABELS))
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    # ── Save metrics ─────────────────────────────────────────────────────
    metrics = {
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy":     round(test_acc, 4),
        "epochs":            EPOCHS,
        "train_samples":     int(len(X_tr)),
        "val_samples":       int(len(X_val)),
        "test_samples":      int(len(X_test)),
        "trajectory_labels": TRAJECTORY_LABELS,
        "history":           history,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅  Model saved to:   {MODEL_PATH}")
    print(f"✅  Metrics saved to: {METRICS_PATH}")
    print(f"\nBest val accuracy : {best_val_acc:.4f}")
    print(f"Test accuracy     : {test_acc:.4f}")
    print("\nDone. The LSTM trajectory model is ready for inference.")


if __name__ == "__main__":
    train()
