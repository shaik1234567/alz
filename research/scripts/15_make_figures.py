"""
Generates the figures a paper draft needs: training curves (loss + val
accuracy/F1 per epoch) for every deep-learning experiment, and confusion
matrix heatmaps for every completed experiment (deep or classical).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"
CLASSES = ["CN", "MCI", "AD"]

TRAINING_CURVE_EXPS = [
    "e2_mri", "e2c_mri_registered", "e2d_mri_transfer2d",
    "e3_pet", "e3d_pet_transfer2d",
    "e4_mri_pet", "e5_trimodal", "e5b_trimodal_enriched",
    "e2_mri_phase2", "e3_pet_phase2", "e4_mri_pet_phase2", "e5_trimodal_phase2",
]
CONFUSION_MATRIX_EXPS = [
    "e1_clinical_baseline", "e1b_enriched_baseline",
    "e2_mri", "e2b_mri_radiomic", "e2c_mri_registered", "e2d_mri_transfer2d",
    "e3_pet", "e3b_pet_radiomic", "e3d_pet_transfer2d",
    "e4_mri_pet", "e5_trimodal", "e5b_trimodal_enriched",
    "e2_mri_phase2", "e3_pet_phase2", "e4_mri_pet_phase2", "e5_trimodal_phase2",
]


def plot_training_curves():
    n = len(TRAINING_CURVE_EXPS)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3 * n))
    for i, exp in enumerate(TRAINING_CURVE_EXPS):
        log_path = RESULTS_DIR / f"{exp}_log.csv"
        if not log_path.exists():
            continue
        df = pd.read_csv(log_path)
        ax_loss, ax_acc = axes[i]
        ax_loss.plot(df.epoch, df.train_loss, label="train")
        ax_loss.plot(df.epoch, df.val_loss, label="val")
        ax_loss.set_title(f"{exp} -- loss")
        ax_loss.set_xlabel("epoch")
        ax_loss.legend(fontsize=8)

        ax_acc.plot(df.epoch, df.train_acc, label="train acc")
        ax_acc.plot(df.epoch, df.val_acc, label="val acc")
        ax_acc.plot(df.epoch, df.val_f1, label="val macro F1", linestyle="--")
        ax_acc.set_title(f"{exp} -- accuracy / F1")
        ax_acc.set_xlabel("epoch")
        ax_acc.legend(fontsize=8)
    plt.tight_layout()
    out = FIG_DIR / "training_curves.png"
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_confusion_matrices():
    valid = []
    for exp in CONFUSION_MATRIX_EXPS:
        p = RESULTS_DIR / f"{exp}_metrics.json"
        if p.exists():
            valid.append((exp, json.loads(p.read_text())))
    n = len(valid)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, (exp, m) in zip(axes, valid):
        cm = np.array(m["test_confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=9,
                         color="white" if cm[r, c] > cm.max() / 2 else "black")
        acc = m.get("test_acc", float("nan"))
        ax.set_title(f"{exp}\nacc={acc:.2f}", fontsize=9)
    for ax in axes[len(valid):]:
        ax.axis("off")
    plt.tight_layout()
    out = FIG_DIR / "confusion_matrices.png"
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_ablation_bar():
    exps = [
        ("E1\nClinical\n[P1]", "e1_clinical_baseline"), ("E1b\n+CSF/DTI\n[P1]", "e1b_enriched_baseline"),
        ("E2\nMRI CNN\n[P1]", "e2_mri"), ("E2b\nMRI radiomic\n[P1]", "e2b_mri_radiomic"),
        ("E2c\nMRI CNN+reg\n[P1]", "e2c_mri_registered"), ("E2d\nMRI transfer2D\n[P2]", "e2d_mri_transfer2d"),
        ("E2\nMRI CNN\n[P2]", "e2_mri_phase2"),
        ("E3\nPET CNN\n[P1]", "e3_pet"), ("E3b\nPET radiomic\n[P1]", "e3b_pet_radiomic"),
        ("E3d\nPET transfer2D\n[P2]", "e3d_pet_transfer2d"), ("E3\nPET CNN\n[P2]", "e3_pet_phase2"),
        ("E4\nMRI+PET\n[P1]", "e4_mri_pet"), ("E4\nMRI+PET\n[P2]", "e4_mri_pet_phase2"),
        ("E5\nTri-modal\n[P1]", "e5_trimodal"), ("E5b\nTri+enrich\n[P1]", "e5b_trimodal_enriched"),
        ("E5\nTri-modal\n[P2]", "e5_trimodal_phase2"),
    ]
    labels, accs, f1s = [], [], []
    for label, exp in exps:
        p = RESULTS_DIR / f"{exp}_metrics.json"
        if p.exists():
            m = json.loads(p.read_text())
            labels.append(label)
            accs.append(m["test_acc"])
            f1s.append(m["test_macro_f1"])

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(16, 5.5))
    ax.bar(x - width / 2, accs, width, label="Accuracy")
    ax.bar(x + width / 2, f1s, width, label="Macro F1")
    ax.axhline(1 / 3, color="gray", linestyle=":", label="chance (3-class)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("score")
    ax.set_title("Ablation: all experiments, single train/val/test split (P1 = Phase 1, 381-subject cohort; P2 = Phase 2, ~1,777-subject cohort)")
    ax.legend()
    plt.tight_layout()
    out = FIG_DIR / "ablation_bar_chart.png"
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_confusion_matrices()
    plot_ablation_bar()
