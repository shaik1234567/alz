"""
MRI CNN training script — EfficientNet-B4 fine-tuned on Alzheimer MRI images.

Supported dataset folder layouts (auto-detected):

  LAYOUT A — v2 / multi-combined (flat class folders, no train/val split):
    data/mri_images/
      NonDemented/        (*.jpg)
      VeryMildDemented/   (*.jpg)
      MildDemented/       (*.jpg)
      ModerateDemented/   (*.jpg)

  LAYOUT B — v1 / data-train-val (pre-split train + val folders):
    data/mri_images/
      train/
        NonDemented/
        VeryMildDemented/
        MildDemented/
        ModerateDemented/
      val/ (or test/)
        NonDemented/ ...

  LAYOUT C — OASIS (Non Demented / Very Mild Demented / Mild Demented / Moderate Demented):
    data/mri_images/
      Non Demented/
      Very Mild Demented/
      Mild Demented/
      Moderate Demented/

Download all three sources and merge them under data/mri_images/ using
the setup script (setup_datasets.py) — it normalises folder names and
deduplicates identical images.

Run:
    python -m backend.ml.train_mri

Outputs:
    backend/ml/saved_models/mri_efficientnet.pt    ← best-val-accuracy weights
    backend/ml/saved_models/mri_metrics.json        ← accuracy / loss history
"""

import os
import sys
import json
import shutil
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SAVE_DIR     = ROOT / "backend" / "ml" / "saved_models"
MRI_DATA_DIR = ROOT / "data" / "mri_images"
METRICS_PATH = SAVE_DIR / "mri_metrics.json"
MODEL_PATH   = SAVE_DIR / "mri_efficientnet.pt"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ── Class names ───────────────────────────────────────────────────────────────

# Canonical names used internally — maps from all known variants
CLASS_ALIASES: Dict[str, str] = {
    # exact kaggle names
    "NonDemented":       "NonDemented",
    "VeryMildDemented":  "VeryMildDemented",
    "MildDemented":      "MildDemented",
    "ModerateDemented":  "ModerateDemented",
    # OASIS folder names (spaces)
    "Non Demented":      "NonDemented",
    "Very Mild Demented":"VeryMildDemented",
    "Mild Demented":     "MildDemented",
    "Moderate Demented": "ModerateDemented",
    # lowercase variants
    "nondemented":       "NonDemented",
    "verymilddemented":  "VeryMildDemented",
    "milddemented":      "MildDemented",
    "moderatedemented":  "ModerateDemented",
}

CLASS_ORDER = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}

# ── Hyper-parameters ──────────────────────────────────────────────────────────

IMG_SIZE      = 224
BATCH_SIZE    = 32
EPOCHS        = 20         # long CPU run on ~24k images
WARMUP_EPOCHS = 3          # phase 1: train head only (backbone frozen)
LR            = 1e-4
LR_FINETUNE   = 3e-5       # phase 2: lower LR once backbone is unfrozen
VAL_SPLIT     = 0.15
TEST_SPLIT    = 0.10
SEED          = 42
NUM_WORKERS   = 0          # set to 4 on Linux/Mac; keep 0 on Windows to avoid spawn issues
LABEL_SMOOTH  = 0.1
MIXUP_ALPHA   = 0.2        # mixup augmentation strength (0 = disabled)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Dataset discovery ─────────────────────────────────────────────────────────

def discover_images(root: Path) -> List[Tuple[Path, str]]:
    """
    Walk root directory and collect (image_path, canonical_class) tuples.
    Handles layouts A, B, and C automatically.
    """
    samples: List[Tuple[Path, str]] = []
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    for img_path in root.rglob("*"):
        if img_path.suffix.lower() not in extensions:
            continue
        # The class label is the name of the immediate parent folder
        folder_name = img_path.parent.name
        canonical = CLASS_ALIASES.get(folder_name) or CLASS_ALIASES.get(
            folder_name.replace("_", " ")
        )
        if canonical is None:
            # Try removing leading digits / underscores (some zips add them)
            stripped = folder_name.lstrip("0123456789_- ")
            canonical = CLASS_ALIASES.get(stripped)
        if canonical:
            samples.append((img_path, canonical))

    return samples


def split_samples(
    samples: List[Tuple[Path, str]],
    val_split: float = VAL_SPLIT,
    test_split: float = TEST_SPLIT,
    seed: int = SEED,
) -> Tuple[list, list, list]:
    """Stratified split into train / val / test."""
    from collections import defaultdict
    by_class: Dict[str, list] = defaultdict(list)
    for path, cls in samples:
        by_class[cls].append((path, cls))

    train_s, val_s, test_s = [], [], []
    rng = random.Random(seed)
    for cls, items in by_class.items():
        rng.shuffle(items)
        n      = len(items)
        n_test = max(1, int(n * test_split))
        n_val  = max(1, int(n * val_split))
        test_s  += items[:n_test]
        val_s   += items[n_test: n_test + n_val]
        train_s += items[n_test + n_val:]

    return train_s, val_s, test_s


# ── PyTorch Dataset ────────────────────────────────────────────────────────────

def build_dataset(samples, transform):
    """Build a PyTorch Dataset from (path, class_label) tuples."""
    try:
        import torch
        from torch.utils.data import Dataset
        from PIL import Image

        class AlzDataset(Dataset):
            def __init__(self, items, tfm):
                self.items = items
                self.tfm   = tfm

            def __len__(self):
                return len(self.items)

            def __getitem__(self, idx):
                path, cls = self.items[idx]
                img   = Image.open(path).convert("RGB")
                img   = self.tfm(img)
                label = CLASS_TO_IDX[cls]
                return img, label

        return AlzDataset(samples, transform)

    except ImportError:
        raise RuntimeError("PyTorch is required. Install it: pip install torch torchvision")


def mixup_batch(x, y, alpha=MIXUP_ALPHA):
    """Mixup data augmentation — interpolates between two random samples."""
    import torch
    if alpha <= 0:
        return x, y
    lam   = np.random.beta(alpha, alpha)
    idx   = torch.randperm(x.size(0))
    mixed = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed, y_a, y_b, lam


# ── Build model ───────────────────────────────────────────────────────────────

def build_model(num_classes: int = 4, dropout: float = 0.4):
    # Use the EXACT same model class the inference path uses, so the saved
    # state_dict loads back into MRIClassifier without any key/shape mismatch.
    from backend.ml.mri_model import AlzheimerMRINet
    return AlzheimerMRINet(num_classes=num_classes, dropout=dropout)


# ── Training loop ─────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("MRI CNN TRAINING — EfficientNet-B4 on Alzheimer MRI Dataset")
    print("=" * 60)

    if not MRI_DATA_DIR.exists():
        print(f"\n❌  MRI image folder not found at: {MRI_DATA_DIR}")
        print("\nDownload any of these Kaggle datasets and extract images there:")
        print("  https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset-v2")
        print("  https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset")
        print("  https://www.kaggle.com/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented")
        print("  https://www.kaggle.com/datasets/ninadaithal/imagesoasis")
        print(f"\nThe folder structure should be (layout A or B or C):")
        print("  data/mri_images/<ClassName>/*.jpg")
        print("\nOr run: python setup_datasets.py")
        return

    # ── Discover images ──────────────────────────────────────────────────
    print(f"\nScanning {MRI_DATA_DIR} ...")
    all_samples = discover_images(MRI_DATA_DIR)

    if not all_samples:
        print("❌  No images found. Check that folder names match one of the known class names.")
        print(f"   Known names: {list(CLASS_ALIASES.keys())}")
        return

    # Per-class counts
    from collections import Counter
    counts = Counter(cls for _, cls in all_samples)
    total  = len(all_samples)
    print(f"\nFound {total} images:")
    for cls in CLASS_ORDER:
        n = counts.get(cls, 0)
        print(f"  {cls:<20} {n:>6}  ({n/total*100:.1f}%)")

    # ── Import torch (late import so script fails cleanly if not installed) ──
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        import torchvision.transforms as T
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    except ImportError:
        print("\n❌  PyTorch not installed.")
        print("   Install with: pip install torch torchvision")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if str(device) == "cpu":
        print("  Note: Training on CPU is slow. For 40 epochs on ~20K images,")
        print("  expect 4–8 hours. Consider using Google Colab GPU (free).")

    # ── Transforms ───────────────────────────────────────────────────────
    train_tfm = T.Compose([
        T.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        T.RandomCrop(IMG_SIZE),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
        T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_tfm = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # ── Split ────────────────────────────────────────────────────────────
    train_s, val_s, test_s = split_samples(all_samples)
    print(f"\nSplit: train={len(train_s)} / val={len(val_s)} / test={len(test_s)}")

    train_ds = build_dataset(train_s, train_tfm)
    val_ds   = build_dataset(val_s,   val_tfm)
    test_ds  = build_dataset(test_s,  val_tfm)

    # Class weights for imbalanced data
    class_counts = [counts.get(c, 1) for c in CLASS_ORDER]
    class_weights = torch.tensor(
        [max(class_counts) / c for c in class_counts], dtype=torch.float32
    ).to(device)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=(str(device)=="cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS)

    # ── Model ────────────────────────────────────────────────────────────
    model = build_model(num_classes=4).to(device)

    def set_backbone_trainable(trainable: bool, last_n_blocks: int = 3):
        """Phase control: freeze the whole backbone, or unfreeze its last N blocks."""
        blocks = list(model.features.children())
        for blk in blocks:
            for p in blk.parameters():
                p.requires_grad = False
        if trainable:
            for blk in blocks[-last_n_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True

    # Phase 1: backbone fully frozen, train the classifier head only.
    set_backbone_trainable(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nPhase 1 (head only): {trainable:,} trainable params")

    def make_optimizer(lr):
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=1e-4,
        )

    optimizer  = make_optimizer(LR)
    scheduler  = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    criterion  = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTH)

    # ── Training loop ────────────────────────────────────────────────────
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        # ---- Phase 2 transition: unfreeze top backbone blocks ----
        if epoch == WARMUP_EPOCHS + 1:
            set_backbone_trainable(True, last_n_blocks=3)
            optimizer = make_optimizer(LR_FINETUNE)
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
            tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  >> Phase 2 (fine-tune): unfroze top blocks, "
                  f"{tr:,} trainable params, lr={LR_FINETUNE}")

        # ---- Train ----
        model.train()
        t_loss = t_correct = t_total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            # Mixup
            if MIXUP_ALPHA > 0:
                xb, ya, yb_mix, lam = mixup_batch(xb, yb)
                optimizer.zero_grad()
                out  = model(xb)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb_mix)
            else:
                optimizer.zero_grad()
                out  = model(xb)
                loss = criterion(out, yb)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            t_loss    += loss.item() * xb.size(0)
            preds      = out.argmax(dim=1)
            t_correct += (preds == yb).sum().item()
            t_total   += xb.size(0)

        scheduler.step()

        # ---- Validate ----
        model.eval()
        v_loss = v_correct = v_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out    = model(xb)
                loss   = criterion(out, yb)
                v_loss    += loss.item() * xb.size(0)
                v_correct += (out.argmax(dim=1) == yb).sum().item()
                v_total   += xb.size(0)

        t_acc = t_correct / t_total
        v_acc = v_correct / v_total
        history["train_loss"].append(round(t_loss / t_total, 4))
        history["train_acc"].append(round(t_acc, 4))
        history["val_loss"].append(round(v_loss / v_total, 4))
        history["val_acc"].append(round(v_acc, 4))

        print(f"Epoch {epoch:3d}/{EPOCHS}  "
              f"train_loss={t_loss/t_total:.4f}  train_acc={t_acc:.4f}  "
              f"val_loss={v_loss/v_total:.4f}  val_acc={v_acc:.4f}")

        # Save best model
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"             ↳ New best val_acc={best_val_acc:.4f} — model saved.")

    # ── Final test evaluation ────────────────────────────────────────────
    print(f"\nLoading best checkpoint (val_acc={best_val_acc:.4f}) for test evaluation ...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            # Test-time augmentation: average softmax over original + h-flip
            probs = torch.softmax(model(xb), dim=1)
            probs = probs + torch.softmax(model(torch.flip(xb, dims=[3])), dim=1)
            all_preds.extend((probs / 2).argmax(dim=1).cpu().numpy().tolist())
            all_labels.extend(yb.numpy().tolist())

    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    test_acc = accuracy_score(all_labels, all_preds)
    report   = classification_report(all_labels, all_preds, target_names=CLASS_ORDER)
    cm       = confusion_matrix(all_labels, all_preds)

    print("\nTEST SET RESULTS")
    print("=" * 60)
    print(report)
    print("Confusion Matrix:")
    print(cm)

    # ── Save metrics ─────────────────────────────────────────────────────
    metrics = {
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy":     round(test_acc, 4),
        "epochs":            EPOCHS,
        "train_samples":     len(train_s),
        "val_samples":       len(val_s),
        "test_samples":      len(test_s),
        "class_counts":      {c: counts.get(c, 0) for c in CLASS_ORDER},
        "history":           history,
        "confusion_matrix":  cm.tolist(),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅  Model saved to:   {MODEL_PATH}")
    print(f"✅  Metrics saved to: {METRICS_PATH}")
    print(f"\nBest val accuracy : {best_val_acc:.4f}")
    print(f"Test accuracy     : {test_acc:.4f}")
    print("\nDone. The MRI classifier is ready for inference.")


if __name__ == "__main__":
    train()
