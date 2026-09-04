"""
Shared trainer for E2 (--modalities mri), E3 (--modalities pet),
E4 (--modalities mri,pet), E5 (--modalities mri,pet,clinical).

Usage:
    python 05_train.py --exp-name e2_mri --modalities mri --epochs 30
    python 05_train.py --exp-name e5_trimodal --modalities mri,pet,clinical --epochs 30
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import ADNIDataset, ClinicalNormalizer, CLASSES, load_clinical_table, load_enriched_biomarker_table, load_manifest_and_split
from common.models import FusionClassifier

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_manifest_for_modalities(manifest, modalities):
    m = manifest.copy()
    if "mri" in modalities:
        m = m[m.has_mri]
    if "pet" in modalities:
        m = m[m.has_pet]
    return m


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, all_preds, all_labels = 0.0, [], []
    for batch in loader:
        for k in ("mri", "pet", "clinical"):
            if k in batch:
                batch[k] = batch[k].to(device)
        labels = batch["label"].to(device)
        with torch.set_grad_enabled(train):
            logits = model(batch)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        all_preds.extend(logits.argmax(1).detach().cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    n = len(all_labels)
    acc = accuracy_score(all_labels, all_preds) if n else 0.0
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if n else 0.0
    return total_loss / max(n, 1), acc, f1, all_preds, all_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--modalities", required=True, help="comma-separated: mri,pet,clinical")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--enriched-clinical", action="store_true", help="use CSF+DTI-enriched clinical table instead of cognitive-only")
    ap.add_argument("--manifest", default="final_manifest.csv", help="alternate manifest, e.g. final_manifest_registered.csv")
    args = ap.parse_args()
    modalities = args.modalities.split(",")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"{args.exp_name}_log.csv"
    metrics_path = RESULTS_DIR / f"{args.exp_name}_metrics.json"
    ckpt_path = RESULTS_DIR / f"{args.exp_name}_best.pt"

    manifest, _ = load_manifest_and_split(args.manifest)
    manifest = build_manifest_for_modalities(manifest, modalities)

    clinical_table = None
    clinical_in_dim = 0
    if "clinical" in modalities:
        raw = load_enriched_biomarker_table() if args.enriched_clinical else load_clinical_table()
        train_ids = manifest[manifest.split == "train"].subject_id
        normalizer = ClinicalNormalizer().fit(raw.reindex(train_ids).dropna(how="all"))
        clinical_table = normalizer.transform(raw)
        clinical_in_dim = clinical_table.shape[1]

    train_df = manifest[manifest.split == "train"]
    val_df = manifest[manifest.split == "val"]
    test_df = manifest[manifest.split == "test"]
    print(f"[{args.exp_name}] modalities={modalities} train={len(train_df)} val={len(val_df)} test={len(test_df)}", flush=True)

    train_ds = ADNIDataset(train_df, modalities, clinical_table)
    val_ds = ADNIDataset(val_df, modalities, clinical_table)
    test_ds = ADNIDataset(test_df, modalities, clinical_table)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionClassifier(modalities, clinical_in_dim=clinical_in_dim, num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    with open(log_path, "w") as f:
        f.write("epoch,train_loss,train_acc,train_f1,val_loss,val_acc,val_f1,seconds\n")

    best_val_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc, va_f1, _, _ = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        dt = time.time() - t0
        with open(log_path, "a") as f:
            f.write(f"{epoch},{tr_loss:.4f},{tr_acc:.4f},{tr_f1:.4f},{va_loss:.4f},{va_acc:.4f},{va_f1:.4f},{dt:.1f}\n")
        print(f"[{args.exp_name}] epoch {epoch:3d}/{args.epochs}  train_loss={tr_loss:.4f} acc={tr_acc:.3f}  val_loss={va_loss:.4f} acc={va_acc:.3f} f1={va_f1:.3f}  ({dt:.1f}s)", flush=True)
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path))
    te_loss, te_acc, te_f1, te_preds, te_labels = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    cm = confusion_matrix(te_labels, te_preds, labels=list(range(len(CLASSES)))).tolist()

    metrics = {
        "exp_name": args.exp_name,
        "modalities": modalities,
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "best_val_f1": best_val_f1,
        "test_loss": te_loss, "test_acc": te_acc, "test_macro_f1": te_f1,
        "test_confusion_matrix": cm, "classes": CLASSES,
        "epochs_run": args.epochs,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{args.exp_name}] TEST  acc={te_acc:.3f}  macro_f1={te_f1:.3f}  -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
