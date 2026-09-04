"""
5-fold cross-validation wrapper for the deep fusion models (E1_cv/E3_cv/
E5_cv), replacing the single noisy train/val/test point estimate (n=41-48
test subjects) with a mean +/- std across folds. Also evaluates each fold's
checkpoint against the fixed 64-subject neuropathology holdout (never in
any fold), giving a robust, multi-estimate version of the E6 headline gap
instead of one number from one model.

Usage:
    python 13_train_cv.py --exp-name e3_pet_cv --modalities pet --epochs 40
    python 13_train_cv.py --exp-name e5_trimodal_cv --modalities mri,pet,clinical --epochs 40 --run-e6
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import ADNIDataset, CLASSES, ClinicalNormalizer, load_clinical_table, load_enriched_biomarker_table, load_manifest_and_folds
from common.models import FusionClassifier

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
N_FOLDS = 5
NPADNC_TO_CLASS = {0.0: "CN", 1.0: "CN", 2.0: "MCI", 3.0: "AD"}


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
    return total_loss / max(n, 1), acc, f1


def eval_on_holdout(model, modalities, clinical_table, device):
    manifest = pd.read_csv(DATA_DIR / "final_manifest.csv")
    folds = pd.read_csv(DATA_DIR / "cv_folds.csv")
    holdout = manifest.merge(folds[["subject_id", "fold"]], on="subject_id").query("fold == -1")
    holdout = build_manifest_for_modalities(holdout, modalities)
    if len(holdout) == 0:
        return None
    ds = ADNIDataset(holdout, modalities, clinical_table)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    model.eval()
    subject_ids, preds, ad_probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            for k in ("mri", "pet", "clinical"):
                if k in batch:
                    batch[k] = batch[k].to(device)
            logits = model(batch)
            p = torch.softmax(logits, dim=1)
            preds.extend(logits.argmax(1).cpu().tolist())
            ad_probs.extend(p[:, CLASSES.index("AD")].cpu().tolist())
            subject_ids.extend(batch["subject_id"])
    pred_class = [CLASSES[i] for i in preds]
    sub = holdout.set_index("subject_id").loc[subject_ids]
    acc_clin = accuracy_score(sub["dx_class"], pred_class)
    f1_clin = f1_score(sub["dx_class"], pred_class, average="macro", zero_division=0)
    npadnc_class = pd.to_numeric(sub["NPADNC"], errors="coerce").map(NPADNC_TO_CLASS)
    valid = npadnc_class.notna()
    if valid.sum() > 0:
        acc_path = accuracy_score(npadnc_class[valid], np.array(pred_class)[valid])
        f1_path = f1_score(npadnc_class[valid], np.array(pred_class)[valid], average="macro", zero_division=0)
    else:
        acc_path, f1_path = float("nan"), float("nan")
    return {"n": len(sub), "acc_vs_clinical": acc_clin, "f1_vs_clinical": f1_clin,
            "n_valid_npadnc": int(valid.sum()), "acc_vs_pathology": acc_path, "f1_vs_pathology": f1_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--modalities", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--enriched-clinical", action="store_true")
    ap.add_argument("--run-e6", action="store_true", help="also evaluate each fold's model against the neuropath holdout")
    args = ap.parse_args()
    modalities = args.modalities.split(",")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fold_results, holdout_results = [], []
    for fold in range(N_FOLDS):
        print(f"\n===== {args.exp_name} fold {fold}/{N_FOLDS-1} =====", flush=True)
        manifest = load_manifest_and_folds(fold)
        manifest = build_manifest_for_modalities(manifest, modalities)

        clinical_table, clinical_in_dim = None, 0
        if "clinical" in modalities:
            raw = load_enriched_biomarker_table() if args.enriched_clinical else load_clinical_table()
            train_ids = manifest[manifest.split == "train"].subject_id
            normalizer = ClinicalNormalizer().fit(raw.reindex(train_ids).dropna(how="all"))
            clinical_table = normalizer.transform(raw)
            clinical_in_dim = clinical_table.shape[1]

        train_df = manifest[manifest.split == "train"]
        val_df = manifest[manifest.split == "val"]
        test_df = manifest[manifest.split == "test"]
        print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}", flush=True)

        train_loader = DataLoader(ADNIDataset(train_df, modalities, clinical_table), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(ADNIDataset(val_df, modalities, clinical_table), batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(ADNIDataset(test_df, modalities, clinical_table), batch_size=args.batch_size, shuffle=False)

        model = FusionClassifier(modalities, clinical_in_dim=clinical_in_dim, num_classes=len(CLASSES)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

        ckpt_path = RESULTS_DIR / f"{args.exp_name}_fold{fold}_best.pt"
        best_val_f1 = -1.0
        for epoch in range(1, args.epochs + 1):
            tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
            if epoch % 10 == 0 or epoch == args.epochs:
                print(f"  epoch {epoch:3d}/{args.epochs}  train_acc={tr_acc:.3f}  val_acc={va_acc:.3f} f1={va_f1:.3f}", flush=True)
            if va_f1 > best_val_f1:
                best_val_f1 = va_f1
                torch.save(model.state_dict(), ckpt_path)

        model.load_state_dict(torch.load(ckpt_path))
        te_loss, te_acc, te_f1 = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
        print(f"  FOLD {fold} TEST acc={te_acc:.3f} macro_f1={te_f1:.3f}", flush=True)
        fold_results.append({"fold": fold, "n_test": len(test_df), "test_acc": te_acc, "test_macro_f1": te_f1})

        if args.run_e6:
            hr = eval_on_holdout(model, modalities, clinical_table, device)
            if hr:
                print(f"  FOLD {fold} vs clinical acc={hr['acc_vs_clinical']:.3f}  vs pathology acc={hr['acc_vs_pathology']:.3f} (n_valid={hr['n_valid_npadnc']})", flush=True)
                holdout_results.append({"fold": fold, **hr})

    accs = [r["test_acc"] for r in fold_results]
    f1s = [r["test_macro_f1"] for r in fold_results]
    summary = {
        "exp_name": args.exp_name, "modalities": modalities, "n_folds": N_FOLDS,
        "fold_results": fold_results,
        "test_acc_mean": float(np.mean(accs)), "test_acc_std": float(np.std(accs)),
        "test_macro_f1_mean": float(np.mean(f1s)), "test_macro_f1_std": float(np.std(f1s)),
    }
    if holdout_results:
        clin_accs = [r["acc_vs_clinical"] for r in holdout_results]
        path_accs = [r["acc_vs_pathology"] for r in holdout_results if not np.isnan(r["acc_vs_pathology"])]
        summary["e6_holdout_results"] = holdout_results
        summary["e6_acc_vs_clinical_mean"] = float(np.mean(clin_accs))
        summary["e6_acc_vs_clinical_std"] = float(np.std(clin_accs))
        if path_accs:
            summary["e6_acc_vs_pathology_mean"] = float(np.mean(path_accs))
            summary["e6_acc_vs_pathology_std"] = float(np.std(path_accs))
            summary["e6_gap_mean"] = float(np.mean(clin_accs) - np.mean(path_accs))

    with open(RESULTS_DIR / f"{args.exp_name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n===== {args.exp_name} FINAL: acc={summary['test_acc_mean']:.3f}+/-{summary['test_acc_std']:.3f}  f1={summary['test_macro_f1_mean']:.3f}+/-{summary['test_macro_f1_std']:.3f} =====")
    if holdout_results:
        print(f"===== E6: vs_clinical={summary['e6_acc_vs_clinical_mean']:.3f}+/-{summary['e6_acc_vs_clinical_std']:.3f}  vs_pathology={summary.get('e6_acc_vs_pathology_mean', float('nan')):.3f}+/-{summary.get('e6_acc_vs_pathology_std', float('nan')):.3f} =====")


if __name__ == "__main__":
    main()
