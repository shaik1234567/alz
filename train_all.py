"""
Master training runner — trains all three models in sequence.

Run from project root:
    python train_all.py

Order:
  1. Tabular ensemble   (XGBoost + RF + GB on clinical CSV)
  2. MRI CNN            (EfficientNet-B4 on brain scan images)
  3. LSTM longitudinal  (Bidirectional LSTM on visit sequences)

Prerequisites:
  - Run  python setup_datasets.py  first to organise downloads
  - pip install -r backend/requirements.txt
  - PyTorch:  pip install torch torchvision  (CPU build is fine for 32GB RAM)

Each model saves its weights to backend/ml/saved_models/
The API server loads them automatically on startup.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def section(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def run_tabular():
    section("STEP 1 / 3 — Tabular Ensemble")
    from backend.ml.train_tabular import train
    train()


def run_mri():
    section("STEP 2 / 3 — MRI CNN (EfficientNet-B4)")
    from backend.ml.train_mri import train
    train()


def run_lstm():
    section("STEP 3 / 3 — LSTM Longitudinal Tracker")
    from backend.ml.train_lstm import train
    train()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train AlzCare models")
    parser.add_argument("--tabular-only", action="store_true")
    parser.add_argument("--mri-only",     action="store_true")
    parser.add_argument("--lstm-only",    action="store_true")
    parser.add_argument("--skip-mri",     action="store_true",
                        help="Skip MRI training (fastest; skips PyTorch CNN)")
    args = parser.parse_args()

    start = time.time()

    if args.tabular_only:
        run_tabular()
    elif args.mri_only:
        run_mri()
    elif args.lstm_only:
        run_lstm()
    else:
        run_tabular()
        if not args.skip_mri:
            run_mri()
        run_lstm()

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  All training complete in {elapsed/60:.1f} minutes.")
    print(f"  Saved models:")
    models_dir = ROOT / "backend" / "ml" / "saved_models"
    if models_dir.exists():
        for f in sorted(models_dir.iterdir()):
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"    {f.name:<40} {size_mb:.1f} MB")
    print(f"\n  Start the API:  uvicorn backend.main:app --reload")
    print("=" * 60)
