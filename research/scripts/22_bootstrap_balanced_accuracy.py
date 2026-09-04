"""
Formal significance test for the balanced-accuracy gap flagged in the
hard-level review: raw accuracy is confounded by a class-prior mismatch
between the model's training distribution (MCI-heavy) and each candidate
ground truth's distribution on the 64-subject holdout (DX_bl is close to the
training prior; DX_last and pathology are both far more AD-skewed, since
both reflect end-of-life severity). Balanced accuracy (macro-recall) removes
that confound; this script tests whether its gap is significant.

Balanced accuracy is a set-level statistic (it needs the whole evaluation
set to compute per-class recall), so McNemar's test (built for paired
per-observation correct/incorrect outcomes) doesn't apply here. Instead:
subject-level bootstrap. For each of 5 CV-fold models (independently
trained, all scored on the identical 64 holdout subjects), resample the 64
subjects with replacement, recompute both balanced accuracies on the
resampled set for every fold, average the gap across folds, repeat B times.
The resulting distribution of gap values gives a percentile CI and a
two-sided bootstrap p-value for "is the mean gap different from zero".
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
N_BOOT = 5000
SEED = 0


def bootstrap_gap(df_phase: pd.DataFrame, n_boot: int, rng: np.random.Generator):
    """df_phase: rows = (fold, subject_id, model_pred_class, dx_last_class, npadnc_class)
    for one phase, all 5 folds. Returns array of shape (n_boot,) of the
    fold-averaged (bal_acc_vs_dx_last - bal_acc_vs_pathology) gap."""
    folds = sorted(df_phase.fold.unique())
    subjects = sorted(df_phase.subject_id.unique())
    n = len(subjects)

    # Pre-index each fold's predictions by subject for fast resampling.
    per_fold = {}
    for f in folds:
        sub = df_phase[df_phase.fold == f].set_index("subject_id")
        sub = sub.reindex(subjects)  # align order; should already have all 64
        per_fold[f] = sub

    gaps = np.full(n_boot, np.nan)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n, size=n)
        sampled_subjects = [subjects[i] for i in sample_idx]
        fold_gaps = []
        for f in folds:
            sub = per_fold[f]
            resampled = sub.loc[sampled_subjects]
            pred = resampled["model_pred_class"].values
            dx_last = resampled["dx_last_class"].values
            path = resampled["npadnc_class"].values
            if len(set(dx_last)) < 2 or len(set(path)) < 2:
                continue  # degenerate resample (only one class present), skip this fold this iter
            bal_last = balanced_accuracy_score(dx_last, pred)
            bal_path = balanced_accuracy_score(path, pred)
            fold_gaps.append(bal_last - bal_path)
        if fold_gaps:
            gaps[b] = np.mean(fold_gaps)
    return gaps[~np.isnan(gaps)]


def summarize(gaps: np.ndarray, label: str):
    mean = float(np.mean(gaps))
    ci_lo, ci_hi = np.percentile(gaps, [2.5, 97.5])
    # two-sided bootstrap p-value: 2x the smaller tail beyond zero
    frac_le0 = float(np.mean(gaps <= 0))
    frac_ge0 = float(np.mean(gaps >= 0))
    pval = min(1.0, 2 * min(frac_le0, frac_ge0))
    print(f"[{label}] n_boot_used={len(gaps)}  mean_gap={mean:+.4f}  95% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}]  "
          f"bootstrap p={pval:.4f}  {'SIGNIFICANT' if pval < 0.05 else 'not significant'}")
    return {"mean_gap": mean, "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "pvalue": pval,
            "significant_at_0.05": bool(pval < 0.05), "n_boot_used": len(gaps)}


def bootstrap_raw_accuracy_gap(df_phase: pd.DataFrame, truth_col: str, n_boot: int, rng: np.random.Generator):
    """Same subject-level bootstrap, but for the RAW accuracy gap (vs. truth_col,
    either 'dx_last_class' for the corrected comparison or a passed-in dx_bl
    column for the original one) -- to sanity-check whether the earlier
    McNemar p-values (which pool 5 folds x 64 subjects as 320 'observations',
    treating repeated scoring of the same 64 subjects as independent) were
    anti-conservative relative to a test that respects subject-level identity."""
    folds = sorted(df_phase.fold.unique())
    subjects = sorted(df_phase.subject_id.unique())
    n = len(subjects)
    per_fold = {f: df_phase[df_phase.fold == f].set_index("subject_id").reindex(subjects) for f in folds}

    gaps = np.full(n_boot, np.nan)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n, size=n)
        sampled_subjects = [subjects[i] for i in sample_idx]
        fold_gaps = []
        for f in folds:
            resampled = per_fold[f].loc[sampled_subjects]
            acc_truth = (resampled["model_pred_class"] == resampled[truth_col]).mean()
            acc_path = (resampled["model_pred_class"] == resampled["npadnc_class"]).mean()
            fold_gaps.append(acc_truth - acc_path)
        gaps[b] = np.mean(fold_gaps)
    return gaps


def main():
    labels_path = RESULTS_DIR / "e6_sensitivity_per_subject_labels.csv"
    df = pd.read_csv(labels_path)
    print(f"Loaded {len(df)} label rows from {labels_path}")

    rng = np.random.default_rng(SEED)
    results = {}
    for phase in ["phase1", "phase2"]:
        df_phase = df[df.phase == phase]
        n_folds = df_phase.fold.nunique()
        n_subj = df_phase.subject_id.nunique()
        print(f"\n{phase}: {n_folds} folds x {n_subj} subjects")
        gaps = bootstrap_gap(df_phase, N_BOOT, rng)
        results[phase] = {"balanced_accuracy_gap": summarize(gaps, f"{phase} balanced-acc (dx_last vs path)")}
        observed = []
        for f in sorted(df_phase.fold.unique()):
            sub = df_phase[df_phase.fold == f]
            bal_last = balanced_accuracy_score(sub.dx_last_class, sub.model_pred_class)
            bal_path = balanced_accuracy_score(sub.npadnc_class, sub.model_pred_class)
            observed.append(bal_last - bal_path)
        results[phase]["balanced_accuracy_gap"]["observed_mean_gap"] = float(np.mean(observed))
        results[phase]["balanced_accuracy_gap"]["observed_std_gap"] = float(np.std(observed))

        # Sanity-check the earlier McNemar-tested raw-accuracy corrected gap (dx_last vs
        # pathology) with the same subject-level bootstrap, to see if it holds up.
        raw_gaps = bootstrap_raw_accuracy_gap(df_phase, "dx_last_class", N_BOOT, rng)
        results[phase]["raw_accuracy_gap_dx_last_vs_pathology"] = summarize(
            raw_gaps, f"{phase} raw-acc (dx_last vs path) [McNemar cross-check]")

        # Also cross-check the ORIGINAL (dx_bl vs pathology) gap -- the claim that this one
        # "was never noise" also currently rests on the same pseudo-replicated McNemar pooling.
        raw_gaps_bl = bootstrap_raw_accuracy_gap(df_phase, "dx_bl_class", N_BOOT, rng) if "dx_bl_class" in df_phase.columns else None
        if raw_gaps_bl is not None:
            results[phase]["raw_accuracy_gap_dx_bl_vs_pathology"] = summarize(
                raw_gaps_bl, f"{phase} raw-acc (dx_bl vs path) [McNemar cross-check]")

    out_path = RESULTS_DIR / "e6_balanced_accuracy_bootstrap.json"
    with open(out_path, "w") as f:
        json.dump({"n_boot": N_BOOT, "seed": SEED, "results": results}, f, indent=2)
    print(f"\nWrote {out_path}")

    mcnemar_pvals = {"phase1": 0.0142, "phase2": 0.5896}
    print("\n=== Summary ===")
    for phase, r in results.items():
        b = r["balanced_accuracy_gap"]
        m = r["raw_accuracy_gap_dx_last_vs_pathology"]
        print(f"{phase}: balanced-acc gap = {b['observed_mean_gap']:+.3f} (fold-std {b['observed_std_gap']:.3f}) "
              f"| subject-bootstrap p={b['pvalue']:.4f} ({'SIG' if b['significant_at_0.05'] else 'n.s.'})")
        print(f"{phase}: raw-acc gap (dx_last vs path) -- McNemar reported p={mcnemar_pvals[phase]:.4f}, "
              f"subject-bootstrap cross-check p={m['pvalue']:.4f} ({'SIG' if m['significant_at_0.05'] else 'n.s.'})")


if __name__ == "__main__":
    main()
