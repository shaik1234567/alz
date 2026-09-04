"""
E2d: a genuinely different model family from the from-scratch 3D CNN (E2) --
2.5D transfer learning. Extracts the 3 orthogonal mid-slices (axial,
coronal, sagittal) from each volume at its full stored 128^3 resolution
(not downsampled to 64^3 like the 3D CNN), stacks them as a 3-channel
pseudo-RGB image, and fine-tunes a torchvision ResNet18 pretrained on
ImageNet. This is a well-established medical-imaging technique for exactly
this data regime: it brings in millions of images' worth of learned visual
features that a from-scratch 3D CNN on ~750 subjects cannot match, and
works at higher effective resolution since there's no need to downsample
for memory/compute the way a full 3D volume does.
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import CLASS_TO_IDX, CLASSES, load_manifest_and_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def extract_orthogonal_slices(path: str) -> torch.Tensor:
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    p99 = np.percentile(arr, 99) or 1.0
    arr = np.clip(arr, 0, p99) / p99  # 0-1 normalize
    d, h, w = arr.shape
    axial = arr[d // 2, :, :]
    coronal = arr[:, h // 2, :]
    sagittal = arr[:, :, w // 2]
    stacked = np.stack([axial, coronal, sagittal], axis=0)  # (3, H, W) pseudo-RGB
    t = torch.from_numpy(stacked).unsqueeze(0)  # (1,3,H,W)
    t = nn.functional.interpolate(t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    t = t.squeeze(0)  # (3, 224, 224)
    for c in range(3):
        t[c] = (t[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return t


class SliceDataset(Dataset):
    def __init__(self, manifest, path_col):
        self.manifest = manifest.reset_index(drop=True)
        self.path_col = path_col

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        img = extract_orthogonal_slices(row[self.path_col])
        label = CLASS_TO_IDX[row.dx_class]
        return img, label


def build_model(freeze_backbone: bool = False) -> nn.Module:
    weights = tvm.ResNet18_Weights.DEFAULT
    model = tvm.resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, len(CLASSES)),
    )
    return model


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, all_preds, all_labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * y.size(0)
        all_preds.extend(logits.argmax(1).detach().cpu().tolist())
        all_labels.extend(y.cpu().tolist())
    n = len(all_labels)
    acc = accuracy_score(all_labels, all_preds) if n else 0.0
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if n else 0.0
    return total_loss / max(n, 1), acc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["mri", "pet"], default="mri")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path_col = f"{args.modality}_path"
    has_col = f"has_{args.modality}"
    exp_name = f"e2d_{args.modality}_transfer2d" if args.modality == "mri" else f"e3d_{args.modality}_transfer2d"

    manifest, _ = load_manifest_and_split()
    manifest = manifest[manifest[has_col]]
    train_df = manifest[manifest.split == "train"]
    val_df = manifest[manifest.split == "val"]
    test_df = manifest[manifest.split == "test"]
    print(f"[{exp_name}] train={len(train_df)} val={len(val_df)} test={len(test_df)}", flush=True)

    train_loader = DataLoader(SliceDataset(train_df, path_col), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(SliceDataset(val_df, path_col), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(SliceDataset(test_df, path_col), batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(freeze_backbone=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    ckpt_path = RESULTS_DIR / f"{exp_name}_best.pt"
    log_path = RESULTS_DIR / f"{exp_name}_log.csv"
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,train_acc,train_f1,val_loss,val_acc,val_f1,seconds\n")

    best_val_f1 = -1.0
    import time
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        dt = time.time() - t0
        with open(log_path, "a") as f:
            f.write(f"{epoch},{tr_loss:.4f},{tr_acc:.4f},{tr_f1:.4f},{va_loss:.4f},{va_acc:.4f},{va_f1:.4f},{dt:.1f}\n")
        print(f"[{exp_name}] epoch {epoch:3d}/{args.epochs}  train_loss={tr_loss:.4f} acc={tr_acc:.3f}  val_loss={va_loss:.4f} acc={va_acc:.3f} f1={va_f1:.3f}  ({dt:.1f}s)", flush=True)
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path))
    te_loss, te_acc, te_f1 = run_epoch(model, test_loader, criterion, optimizer, device, train=False)

    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device))
            all_preds.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(y.tolist())
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(CLASSES)))).tolist()

    metrics = {
        "exp_name": exp_name, "modalities": [f"{args.modality}_transfer2d"],
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "test_acc": te_acc, "test_macro_f1": te_f1,
        "test_confusion_matrix": cm, "classes": CLASSES,
    }
    with open(RESULTS_DIR / f"{exp_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{exp_name}] TEST  acc={te_acc:.3f}  macro_f1={te_f1:.3f}  -> {RESULTS_DIR / f'{exp_name}_metrics.json'}")


if __name__ == "__main__":
    main()
