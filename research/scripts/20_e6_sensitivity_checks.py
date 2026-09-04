"""
Sensitivity checks for the E6 headline finding, added after a tough-reviewer
pass identified two real methodological gaps in 07_eval_e6_neuropath.py /
13_train_cv.py's eval_on_holdout():

1. TIME-LAG CONFOUND: the "clinical diagnosis" compared against pathology is
   DX_bl (baseline visit), while pathology is assessed at death -- a median
   of 7 years later for this cohort (up to 16). Disagreement could reflect
   ordinary disease progression over that gap, not label noise. This script
   re-evaluates every existing checkpoint (no retraining) against each
   subject's LAST KNOWN diagnosis (ADNIMERGE's longitudinal DX column,
   closer in time to death) instead of DX_bl, and separately quantifies how
   much subjects' own diagnoses drift over that time with no model involved.

2. NPADNC-TO-CLASS MAPPING: forcing NIA-AA ADNC (a pathology-severity score)
   into CN/MCI/AD bakes in the exact clinical<->pathology correspondence the
   paper questions. This script adds a binary collapse (ADNC Intermediate/
   High = "AD pathology present" vs Not/Low = "not present", matched against
   the model's CN vs MCI-or-AD prediction) as a less assumption-laden
   alternative metric, reported alongside the original 3-class one.

No models are retrained -- every checkpoint already on disk is reloaded and
re-scored against these alternative ground-truth definitions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from statsmodels.stats.contingency_tables import mcnemar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import ADNIDataset, CLASSES, ClinicalNormalizer, load_clinical_table
from common.models import FusionClassifier

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ADNI_DIR = Path(__file__).resolve().parent.parent.parent / "adni"
ADNIMERGE_CSV = ADNI_DIR / "study files" / "ADNIMERGE_10Aug2026.csv"

DX_LONGITUDINAL_MAP = {"CN": "CN", "MCI": "MCI", "Dementia": "AD"}
NPADNC_TO_CLASS = {0.0: "CN", 1.0: "CN", 2.0: "MCI", 3.0: "AD"}
NPADNC_TO_BINARY = {0.0: "Normal", 1.0: "Normal", 2.0: "Impaired", 3.0: "Impaired"}
PRED_TO_BINARY = {"CN": "Normal", "MCI": "Impaired", "AD": "Impaired"}


def load_dx_last() -> pd.Series:
    """Each subject's most recent recorded ADNIMERGE diagnosis (any visit),
    mapped to CN/MCI/AD. Closer in time to death than DX_bl."""
    df = pd.read_csv(ADNIMERGE_CSV, usecols=["PTID", "EXAMDATE", "DX"], dtype=str, low_memory=False)
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df = df.dropna(subset=["EXAMDATE", "DX"])
    df = df.sort_values("EXAMDATE")
    last = df.drop_duplicates(subset="PTID", keep="last").set_index("PTID")["DX"]
    return last.map(DX_LONGITUDINAL_MAP)


def load_baseline_year() -> pd.Series:
    df = pd.read_csv(ADNIMERGE_CSV, usecols=["PTID", "VISCODE", "EXAMDATE"], dtype=str, low_memory=False)
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    bl = df[df.VISCODE == "bl"].dropna(subset=["EXAMDATE"]).drop_duplicates(subset="PTID")
    return bl.set_index("PTID")["EXAMDATE"].dt.year


def load_death_year() -> pd.Series:
    df = pd.read_csv(ADNI_DIR / "NEUROPATH_09Aug2026.csv", usecols=["PTID", "NPDODYR"], dtype=str, low_memory=False)
    df = df.drop_duplicates(subset="PTID", keep="first")
    return pd.to_numeric(df.set_index("PTID")["NPDODYR"], errors="coerce")


def eval_checkpoint_on_holdout(ckpt_path: Path, train_ids: pd.Series, holdout: pd.DataFrame, device):
    """Load one checkpoint (no training), score it on the 64-subject holdout,
    return per-subject predictions."""
    raw = load_clinical_table()
    normalizer = ClinicalNormalizer().fit(raw.reindex(train_ids).dropna(how="all"))
    clinical_table = normalizer.transform(raw)

    ds = ADNIDataset(holdout, ["mri", "pet", "clinical"], clinical_table)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)

    model = FusionClassifier(["mri", "pet", "clinical"], clinical_in_dim=clinical_table.shape[1], num_classes=len(CLASSES)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    subject_ids, preds = [], []
    with torch.no_grad():
        for batch in loader:
            for k in ("mri", "pet", "clinical"):
                batch[k] = batch[k].to(device)
            logits = model(batch)
            preds.extend(logits.argmax(1).cpu().tolist())
            subject_ids.extend(batch["subject_id"])
    pred_class = [CLASSES[i] for i in preds]
    return pd.DataFrame({"subject_id": subject_ids, "model_pred_class": pred_class}).set_index("subject_id")


def score(df: pd.DataFrame, pred_col: str, truth_col: str) -> float:
    valid = df.dropna(subset=[truth_col])
    if len(valid) == 0:
        return float("nan")
    return accuracy_score(valid[truth_col], valid[pred_col])


def balanced_score(df: pd.DataFrame, pred_col: str, truth_col: str) -> float:
    """Macro-averaged per-class recall -- unlike raw accuracy, this is invariant
    to the evaluation set's class distribution, so it isolates genuine per-class
    discriminative ability from class-prior/base-rate mismatch between the
    model's training distribution and whatever ground truth it's being scored
    against (dx_bl, dx_last, and pathology have three very different class
    distributions on this holdout -- see hard-review note in related_work.md)."""
    valid = df.dropna(subset=[truth_col])
    if len(valid) == 0 or valid[truth_col].nunique() < 2:
        return float("nan")
    return balanced_accuracy_score(valid[truth_col], valid[pred_col])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(DATA_DIR / "final_manifest.csv")
    split = pd.read_csv(DATA_DIR / "split.csv")
    folds = pd.read_csv(DATA_DIR / "cv_folds.csv")

    holdout = manifest[manifest.subject_id.isin(split[split.split == "neuropath_holdout"].subject_id)]
    holdout = holdout[holdout.has_mri & holdout.has_pet].reset_index(drop=True)
    print(f"Holdout: {len(holdout)} subjects with MRI+PET")

    dx_last = load_dx_last()
    bl_year = load_baseline_year()
    death_year = load_death_year()

    holdout = holdout.set_index("subject_id")
    holdout["dx_last_class"] = dx_last.reindex(holdout.index)
    holdout["bl_year"] = bl_year.reindex(holdout.index)
    holdout["death_year"] = death_year.reindex(holdout.index)
    holdout["years_bl_to_death"] = holdout["death_year"] - holdout["bl_year"]
    holdout["npadnc_class"] = pd.to_numeric(holdout["NPADNC"], errors="coerce").map(NPADNC_TO_CLASS)
    holdout["npadnc_binary"] = pd.to_numeric(holdout["NPADNC"], errors="coerce").map(NPADNC_TO_BINARY)

    # ---- (0) Time-lag magnitude and natural diagnostic drift, no model involved ----
    gap_stats = holdout["years_bl_to_death"].describe()
    drift_valid = holdout.dropna(subset=["dx_class", "dx_last_class"])
    drift_rate = (drift_valid["dx_class"] != drift_valid["dx_last_class"]).mean()
    print(f"\n=== Time-lag confound, quantified (no model involved) ===")
    print(f"Years from baseline exam to death: mean={gap_stats['mean']:.1f} median={holdout['years_bl_to_death'].median():.1f} "
          f"min={gap_stats['min']:.0f} max={gap_stats['max']:.0f} (n={int(gap_stats['count'])})")
    print(f"Subjects whose diagnosis changed between baseline and last known visit: "
          f"{(drift_valid['dx_class'] != drift_valid['dx_last_class']).sum()}/{len(drift_valid)} = {drift_rate:.1%}")

    time_lag_summary = {
        "n_holdout": len(holdout),
        "years_bl_to_death_mean": float(gap_stats["mean"]),
        "years_bl_to_death_median": float(holdout["years_bl_to_death"].median()),
        "years_bl_to_death_min": float(gap_stats["min"]),
        "years_bl_to_death_max": float(gap_stats["max"]),
        "n_with_dx_drift_data": int(len(drift_valid)),
        "diagnosis_changed_bl_to_last_rate": float(drift_rate),
        "diagnosis_changed_bl_to_last_n": int((drift_valid["dx_class"] != drift_valid["dx_last_class"]).sum()),
    }

    # ---- (1)+(2) Re-score every existing E5 checkpoint, Phase 1 AND Phase 2 (no retraining) ----
    # Phase 1's exact train/val/test *partition* was overwritten when split.csv was rebuilt for
    # Phase 2 (the split is a deterministic function of a fixed seed (04_make_split.py, SEED=42)
    # but also of the exact row order of the final_manifest.csv fed into it at the time, which
    # was not preserved) -- so the precise historical train/val/test boundary cannot be replayed
    # bit-for-bit. What CAN be recovered exactly is cohort *membership*: the 381 subjects who
    # actually made up the Phase-1 cohort are listed in cohort_mri_covered_381_commasep.txt
    # (produced during Phase-1 preprocessing, unaffected by the later split.csv rebuild). Using
    # that instead of the looser 534-subject pre-MRI-filter candidate list this check originally
    # used tightens the normalizer's fitting population to the exact correct cohort; it does not
    # affect which checkpoint is loaded or how it predicts, only clinical-feature scaling.
    holdout_ids = set(split[split.split == "neuropath_holdout"].subject_id)
    phase1_cohort_ids = (DATA_DIR / "cohort_mri_covered_381_commasep.txt").read_text().strip().split(",")
    phase1_train_approx = pd.Series([i for i in phase1_cohort_ids if i not in holdout_ids])

    checkpoints = {
        "phase1_single_split": (RESULTS_DIR / "e5_trimodal_best.pt", "phase1", None),
        "phase2_single_split": (RESULTS_DIR / "e5_trimodal_phase2_best.pt", "phase2", None),
    }
    for fold in range(5):
        checkpoints[f"phase1_cv_fold{fold}"] = (RESULTS_DIR / f"e5_trimodal_cv_fold{fold}_best.pt", "phase1", fold)
        checkpoints[f"phase2_cv_fold{fold}"] = (RESULTS_DIR / f"e5_trimodal_phase2_cv_fold{fold}_best.pt", "phase2", fold)

    per_checkpoint = []
    per_subject_records = []
    full_label_records = []
    for name, (ckpt_path, phase, fold) in checkpoints.items():
        if not ckpt_path.exists():
            print(f"  [skip] {name}: {ckpt_path} not found")
            continue
        if phase == "phase1":
            train_ids = phase1_train_approx
        elif fold is None:
            train_ids = split[split.split == "train"].subject_id
        else:
            train_ids = folds.merge(manifest, on="subject_id").query("fold != @fold and fold != -1").subject_id

        preds = eval_checkpoint_on_holdout(ckpt_path, train_ids, holdout.reset_index(), device)
        merged = holdout.join(preds, how="inner")
        merged["pred_binary"] = merged["model_pred_class"].map(PRED_TO_BINARY)

        row = {
            "checkpoint": name,
            "phase": phase,
            "n": len(merged),
            "acc_vs_dx_bl": score(merged, "model_pred_class", "dx_class"),
            "acc_vs_dx_last": score(merged, "model_pred_class", "dx_last_class"),
            "acc_vs_pathology_3class": score(merged, "model_pred_class", "npadnc_class"),
            "acc_vs_pathology_binary": score(merged, "pred_binary", "npadnc_binary"),
            "bal_acc_vs_dx_bl": balanced_score(merged, "model_pred_class", "dx_class"),
            "bal_acc_vs_dx_last": balanced_score(merged, "model_pred_class", "dx_last_class"),
            "bal_acc_vs_pathology_3class": balanced_score(merged, "model_pred_class", "npadnc_class"),
        }
        row["gap_dx_bl_vs_pathology_3class"] = row["acc_vs_dx_bl"] - row["acc_vs_pathology_3class"]
        row["gap_dx_last_vs_pathology_3class"] = row["acc_vs_dx_last"] - row["acc_vs_pathology_3class"]
        row["bal_gap_dx_bl_vs_pathology_3class"] = row["bal_acc_vs_dx_bl"] - row["bal_acc_vs_pathology_3class"]
        row["bal_gap_dx_last_vs_pathology_3class"] = row["bal_acc_vs_dx_last"] - row["bal_acc_vs_pathology_3class"]
        per_checkpoint.append(row)
        print(f"  {name}: vs_dx_bl={row['acc_vs_dx_bl']:.3f}  vs_dx_last={row['acc_vs_dx_last']:.3f}  "
              f"vs_path_3class={row['acc_vs_pathology_3class']:.3f}  vs_path_binary={row['acc_vs_pathology_binary']:.3f}  "
              f"gap(bl)={row['gap_dx_bl_vs_pathology_3class']:.3f}  gap(last)={row['gap_dx_last_vs_pathology_3class']:.3f}  "
              f"| BALANCED: vs_bl={row['bal_acc_vs_dx_bl']:.3f} vs_last={row['bal_acc_vs_dx_last']:.3f} "
              f"vs_path={row['bal_acc_vs_pathology_3class']:.3f} bal_gap(bl)={row['bal_gap_dx_bl_vs_pathology_3class']:.3f} "
              f"bal_gap(last)={row['bal_gap_dx_last_vs_pathology_3class']:.3f}")

        # Per-subject correctness (paired), for the McNemar significance test below -- only
        # meaningful for CV folds (5 independent models x 64 subjects, pooled), not the
        # single-split checkpoints (n=1 model, no pooling benefit).
        if fold is not None:
            valid = merged.dropna(subset=["npadnc_class"]).copy()
            valid["correct_vs_dx_bl"] = (valid["model_pred_class"] == valid["dx_class"])
            valid["correct_vs_dx_last"] = (valid["model_pred_class"] == valid["dx_last_class"])
            valid["correct_vs_pathology"] = (valid["model_pred_class"] == valid["npadnc_class"])
            for subject_id, r in valid.iterrows():
                per_subject_records.append({
                    "phase": phase, "fold": fold, "subject_id": subject_id,
                    "correct_vs_dx_bl": bool(r["correct_vs_dx_bl"]),
                    "correct_vs_dx_last": bool(r["correct_vs_dx_last"]),
                    "correct_vs_pathology": bool(r["correct_vs_pathology"]),
                })
                # Full labels (not just correct/incorrect) -- needed for the balanced-accuracy
                # bootstrap test (22_bootstrap_balanced_accuracy.py), since balanced accuracy is
                # a set-level statistic (macro-recall) that can't be reconstructed from booleans.
                full_label_records.append({
                    "phase": phase, "fold": fold, "subject_id": subject_id,
                    "model_pred_class": r["model_pred_class"],
                    "dx_bl_class": r["dx_class"],
                    "dx_last_class": r["dx_last_class"],
                    "npadnc_class": r["npadnc_class"],
                })

    def agg(rows, key):
        vals = [r[key] for r in rows if not np.isnan(r[key])]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))

    keys = ["acc_vs_dx_bl", "acc_vs_dx_last", "acc_vs_pathology_3class", "acc_vs_pathology_binary",
            "gap_dx_bl_vs_pathology_3class", "gap_dx_last_vs_pathology_3class",
            "bal_acc_vs_dx_bl", "bal_acc_vs_dx_last", "bal_acc_vs_pathology_3class",
            "bal_gap_dx_bl_vs_pathology_3class", "bal_gap_dx_last_vs_pathology_3class"]

    cv_summaries = {}
    for phase in ["phase1", "phase2"]:
        cv_rows = [r for r in per_checkpoint if r["checkpoint"].startswith(f"{phase}_cv_fold")]
        if cv_rows:
            cv_summaries[phase] = {}
            for key in keys:
                mean, std = agg(cv_rows, key)
                cv_summaries[phase][f"{key}_mean"] = mean
                cv_summaries[phase][f"{key}_std"] = std

    ss_rows = {r["checkpoint"]: r for r in per_checkpoint if r["checkpoint"].endswith("single_split")}

    # ---- Formal significance test: McNemar's test, pooled across all 5 CV folds' predictions
    # (5 models x 64 subjects = up to 320 paired observations per phase). Tests whether the
    # model's accuracy against one ground-truth definition differs significantly from its
    # accuracy against another, on the SAME subjects -- the right paired test for this
    # comparison (not an independent-samples test, since it's the same subjects both times).
    print("\n=== Formal significance test (McNemar's, paired, pooled across CV folds) ===")
    subj_df = pd.DataFrame(per_subject_records)
    mcnemar_results = {}
    for phase in ["phase1", "phase2"]:
        sub = subj_df[subj_df.phase == phase]
        if len(sub) == 0:
            continue
        phase_result = {}
        for label, a_col, b_col in [
            ("original_dx_bl_vs_pathology", "correct_vs_dx_bl", "correct_vs_pathology"),
            ("corrected_dx_last_vs_pathology", "correct_vs_dx_last", "correct_vs_pathology"),
        ]:
            both = (sub[a_col] & sub[b_col]).sum()
            only_a = (sub[a_col] & ~sub[b_col]).sum()
            only_b = (~sub[a_col] & sub[b_col]).sum()
            neither = (~sub[a_col] & ~sub[b_col]).sum()
            table = [[both, only_a], [only_b, neither]]
            exact = (only_a + only_b) < 25  # small-sample: use the exact binomial variant
            result = mcnemar(table, exact=exact, correction=not exact)
            phase_result[label] = {
                "n_pairs": int(len(sub)), "n_discordant": int(only_a + only_b),
                "only_a_correct": int(only_a), "only_b_correct": int(only_b),
                "statistic": float(result.statistic), "pvalue": float(result.pvalue),
                "significant_at_0.05": bool(result.pvalue < 0.05),
            }
            print(f"  McNemar [{phase}] {label}: n={len(sub)} discordant={only_a+only_b} "
                  f"stat={result.statistic:.3f} p={result.pvalue:.4f} "
                  f"{'SIGNIFICANT' if result.pvalue < 0.05 else 'not significant'}")
        mcnemar_results[phase] = phase_result

    out = {
        "time_lag_confound": time_lag_summary,
        "per_checkpoint": per_checkpoint,
        "cv_summary_by_phase": cv_summaries,
        "single_split_by_phase": ss_rows,
        "mcnemar_significance_tests": mcnemar_results,
    }
    out_path = RESULTS_DIR / "e6_sensitivity_checks.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")

    full_labels_path = RESULTS_DIR / "e6_sensitivity_per_subject_labels.csv"
    pd.DataFrame(full_label_records).to_csv(full_labels_path, index=False)
    print(f"Wrote {full_labels_path} (for 22_bootstrap_balanced_accuracy.py)")

    for phase, summ in cv_summaries.items():
        print(f"\n=== CV summary (5 folds, {phase}) ===")
        for k, v in summ.items():
            print(f"  {k}: {v:.4f}" if not np.isnan(v) else f"  {k}: nan")


if __name__ == "__main__":
    main()
