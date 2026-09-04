"""
The corrected headline figure: shows that the originally-reported clinical-
vs-pathology gap collapses to ~zero once compared against each subject's
last known diagnosis (temporally close to death) instead of their stale
baseline diagnosis -- at BOTH training scales. Built from
research/results/e6_sensitivity_checks.json (20_e6_sensitivity_checks.py).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"


def main():
    data = json.loads((RESULTS_DIR / "e6_sensitivity_checks.json").read_text())
    cv = data["cv_summary_by_phase"]
    boot = json.loads((RESULTS_DIR / "e6_balanced_accuracy_bootstrap.json").read_text())["results"]

    # Subject-level bootstrap (22_bootstrap_balanced_accuracy.py) is used for significance
    # here, not McNemar's test -- McNemar's pooling of 5 CV folds x 64 subjects as 320
    # "observations" is pseudo-replication (it's the same 64 subjects scored 5 times by
    # correlated models), which made the original test anti-conservative. The subject-level
    # bootstrap respects the true n=64 and is what these p-values are.
    def sig_label(phase, which):
        r = boot.get(phase, {}).get(which)
        if not r:
            return ""
        p = r["pvalue"]
        return f"p={p:.3f}*" if p < 0.05 else f"p={p:.2f} (n.s.)"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel 1: the gap using DX_bl (original, flawed) vs DX_last (corrected), both phases
    phases = ["phase1", "phase2"]
    labels = ["Phase 1\n(181 train)", "Phase 2\n(689 train)"]
    bl_gap = [cv[p]["gap_dx_bl_vs_pathology_3class_mean"] * 100 for p in phases]
    bl_gap_std = [cv[p]["gap_dx_bl_vs_pathology_3class_std"] * 100 for p in phases]
    last_gap = [cv[p]["gap_dx_last_vs_pathology_3class_mean"] * 100 for p in phases]
    last_gap_std = [cv[p]["gap_dx_last_vs_pathology_3class_std"] * 100 for p in phases]

    x = np.arange(len(phases))
    width = 0.35
    ax1.bar(x - width / 2, bl_gap, width, yerr=bl_gap_std, capsize=5, color="#a04f22", label="vs. stale baseline diagnosis\n(the original, flawed comparison)")
    ax1.bar(x + width / 2, last_gap, width, yerr=last_gap_std, capsize=5, color="#2c5f8a", label="vs. last known diagnosis\n(temporally fair comparison)")
    ax1.axhline(0, color="black", linewidth=0.8)
    for i, phase in enumerate(phases):
        ax1.annotate(f"{bl_gap[i]:.1f} pts\n{sig_label(phase, 'raw_accuracy_gap_dx_bl_vs_pathology')}",
                     (x[i] - width / 2, bl_gap[i] + (5 if bl_gap[i] >= 0 else -10)), ha="center", fontsize=8.5, fontweight="bold")
        ax1.annotate(f"{last_gap[i]:.1f} pts\n{sig_label(phase, 'raw_accuracy_gap_dx_last_vs_pathology')}",
                     (x[i] + width / 2, last_gap[i] + (5 if last_gap[i] >= 0 else -10)), ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Gap: clinical agreement minus pathology agreement (points)")
    ax1.set_title("The apparent gap shrinks to statistical non-significance\nonce the time-lag confound is corrected for\n(subject-level bootstrap, n=64, respects true sample size)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.set_ylim(min(min(last_gap) - 15, -15), max(bl_gap) + 15)

    # Panel 2: time-lag magnitude, no model involved
    tl = data["time_lag_confound"]
    ax2.bar(["Diagnosis\nunchanged"], [1 - tl["diagnosis_changed_bl_to_last_rate"]], color="#2c5f8a", width=0.5)
    ax2.bar(["Diagnosis\nchanged"], [tl["diagnosis_changed_bl_to_last_rate"]], color="#a04f22", width=0.5)
    for i, v in enumerate([1 - tl["diagnosis_changed_bl_to_last_rate"], tl["diagnosis_changed_bl_to_last_rate"]]):
        ax2.annotate(f"{v:.0%}", (i, v + 0.02), ha="center", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Fraction of the 64 holdout subjects")
    ax2.set_title(f"Baseline-to-death gap: mean {tl['years_bl_to_death_mean']:.1f}y "
                  f"(median {tl['years_bl_to_death_median']:.0f}y, up to {tl['years_bl_to_death_max']:.0f}y)\n"
                  f"{tl['diagnosis_changed_bl_to_last_n']}/{tl['n_with_dx_drift_data']} subjects' own diagnosis changed by end of follow-up")

    plt.tight_layout()
    out = FIG_DIR / "e6_sensitivity_timelag_correction.png"
    plt.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
