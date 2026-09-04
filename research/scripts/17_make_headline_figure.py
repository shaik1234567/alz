"""
The paper's centerpiece figure. Two panels:

Left:  Phase 2 (full ~1,777-subject cohort), E5's agreement with clinical
       diagnosis vs. agreement with autopsy-confirmed neuropathology, per
       fold -- showing the gap is consistent across all 5 independently-
       resampled train/test partitions, not one split's noise.

Right: The scale-dependence finding -- CV-mean agreement (clinical vs.
       pathology) at Phase 1 (381-subject pool, 181 train) vs. Phase 2
       (1,777-subject pool, 689 train), same fixed 64-subject holdout both
       times. This is the paper's most important result: the gap widens,
       not narrows, as training data scales up.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"

CLINICAL_COLOR = "#4C72B0"
PATHOLOGY_COLOR = "#DD8452"


def panel_per_fold(ax):
    summary = json.loads((RESULTS_DIR / "phase2_e5_trimodal_cv_summary.json").read_text())
    holdout = summary["e6_holdout_results"]
    folds = [h["fold"] for h in holdout]
    clin = [h["acc_vs_clinical"] for h in holdout]
    path = [h["acc_vs_pathology"] for h in holdout]

    x = np.arange(len(folds))
    width = 0.35
    ax.bar(x - width / 2, clin, width, label="Agreement with clinical diagnosis", color=CLINICAL_COLOR)
    ax.bar(x + width / 2, path, width, label="Agreement with neuropathology (gold standard)", color=PATHOLOGY_COLOR)

    for i in range(len(x)):
        gap = clin[i] - path[i]
        ax.annotate(f"-{gap:.0%}", xy=(x[i], max(clin[i], path[i]) + 0.02),
                    ha="center", fontsize=8, fontweight="bold", color="darkred")

    mean_clin, mean_path = summary["e6_acc_vs_clinical_mean"], summary["e6_acc_vs_pathology_mean"]
    ax.axhline(mean_clin, color=CLINICAL_COLOR, linestyle=":", alpha=0.5)
    ax.axhline(mean_path, color=PATHOLOGY_COLOR, linestyle=":", alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"fold {f}" for f in folds], fontsize=9)
    ax.set_ylabel("Accuracy on the 64 never-trained-on\nneuropathology-confirmed subjects")
    ax.set_title("Phase 2 (n=1,777 pool): gap holds in every fold\n5-fold CV, E5 tri-modal fusion")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=7.5)


def panel_scale_comparison(ax):
    p1 = json.loads((RESULTS_DIR / "phase1_e5_trimodal_cv_summary.json").read_text())
    p2 = json.loads((RESULTS_DIR / "phase2_e5_trimodal_cv_summary.json").read_text())

    scales = ["Phase 1\n(181 train)", "Phase 2\n(689 train)"]
    clin_means = [p1["e6_acc_vs_clinical_mean"], p2["e6_acc_vs_clinical_mean"]]
    clin_stds = [p1["e6_acc_vs_clinical_std"], p2["e6_acc_vs_clinical_std"]]
    path_means = [p1["e6_acc_vs_pathology_mean"], p2["e6_acc_vs_pathology_mean"]]
    path_stds = [p1["e6_acc_vs_pathology_std"], p2["e6_acc_vs_pathology_std"]]

    x = np.arange(len(scales))
    width = 0.35
    ax.bar(x - width / 2, clin_means, width, yerr=clin_stds, capsize=5,
           label="Agreement with clinical diagnosis", color=CLINICAL_COLOR)
    ax.bar(x + width / 2, path_means, width, yerr=path_stds, capsize=5,
           label="Agreement with neuropathology (gold standard)", color=PATHOLOGY_COLOR)

    for i in range(len(x)):
        gap = clin_means[i] - path_means[i]
        ax.annotate(f"gap = {gap:.1%}", xy=(x[i], max(clin_means[i], path_means[i]) + clin_stds[i] + 0.03),
                    ha="center", fontsize=10, fontweight="bold", color="darkred")

    ax.set_xticks(x)
    ax.set_xticklabels(scales, fontsize=10)
    ax.set_ylabel("5-fold CV accuracy (mean +/- std)\non the same fixed 64-subject holdout")
    ax.set_title("More training data widens the gap\n3.6x more clinically-labeled data, same holdout")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", fontsize=7.5)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    panel_per_fold(ax1)
    panel_scale_comparison(ax2)
    fig.suptitle(
        "Clinical-label-trained fusion models look better against clinical diagnosis than they actually are "
        "against autopsy-confirmed pathology -- and scaling up training data makes this worse, not better",
        fontsize=10.5, y=1.03,
    )
    plt.tight_layout()
    out = FIG_DIR / "headline_neuropath_gap.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")

    p1 = json.loads((RESULTS_DIR / "phase1_e5_trimodal_cv_summary.json").read_text())
    p2 = json.loads((RESULTS_DIR / "phase2_e5_trimodal_cv_summary.json").read_text())
    gap1 = p1["e6_gap_mean"]
    gap2 = p2["e6_gap_mean"]
    print(f"Phase 1 CV gap: {gap1:.1%}   Phase 2 CV gap: {gap2:.1%}   widened by {(gap2-gap1):.1%}")


if __name__ == "__main__":
    main()
