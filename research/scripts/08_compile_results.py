"""
Reads every experiment's *_metrics.json and produces one ablation table
(results/ablation_table.md) -- the "we tried X, Y, Z and this one won" table
for the paper.
"""
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

EXPERIMENTS = [
    # NOTE: e1_clinical_baseline_metrics.json / e1b_enriched_baseline_metrics.json are
    # fixed filenames written by 06_train_e1_clinical.py / 09_train_e1b_enriched.py.
    # They were first written at Phase 1 scale, then overwritten when those scripts
    # were re-run at Phase 2 scale (run_phase2_full.sh) -- they now hold Phase 2
    # single-split results (n_test=256, matching split.csv's Phase 2 test size), not
    # Phase 1 (which was n_test=48). Phase 1's single-split numbers for E1/E1b
    # (87.5%/0.878 and 89.6%/0.899) only survive in research/paper/draft.md's
    # historical record and the phase1_e1*_cv_summary.json CV backups -- labeled
    # correctly here to avoid re-propagating the mislabel.
    ("E1", "e1_clinical_baseline_metrics.json", "Clinical/cognitive only (XGBoost) [Phase 2, single-split]"),
    ("E1b", "e1b_enriched_baseline_metrics.json", "Clinical + CSF + DTI (XGBoost, enriched) [Phase 2, single-split]"),
    ("E2", "e2_mri_metrics.json", "MRI only (3D CNN, unregistered) [Phase 1]"),
    ("E2b", "e2b_mri_radiomic_metrics.json", "MRI only (radiomic + XGBoost) [Phase 1]"),
    ("E2c", "e2c_mri_registered_metrics.json", "MRI only (3D CNN, affine-registered) [Phase 1]"),
    ("E2d", "e2d_mri_transfer2d_metrics.json", "MRI only (2.5D ResNet18 transfer learning) [Phase 2]"),
    ("E3", "e3_pet_metrics.json", "Amyloid PET only (3D CNN) [Phase 1]"),
    ("E3b", "e3b_pet_radiomic_metrics.json", "Amyloid PET only (radiomic + XGBoost) [Phase 1]"),
    ("E3d", "e3d_pet_transfer2d_metrics.json", "Amyloid PET only (2.5D ResNet18 transfer learning) [Phase 2]"),
    ("E4", "e4_mri_pet_metrics.json", "MRI + PET fusion [Phase 1]"),
    ("E4-P2", "e4_mri_pet_phase2_metrics.json", "MRI + PET fusion [Phase 2]"),
    ("E5", "e5_trimodal_metrics.json", "MRI + PET + Clinical (tri-modal fusion) [Phase 1]"),
    ("E5b", "e5b_trimodal_enriched_metrics.json", "MRI + PET + Enriched-Clinical (tri-modal fusion) [Phase 1]"),
    ("E5-P2", "e5_trimodal_phase2_metrics.json", "MRI + PET + Clinical (tri-modal fusion) [Phase 2]"),
]


def main():
    rows = []
    for tag, fname, desc in EXPERIMENTS:
        p = RESULTS_DIR / fname
        if not p.exists():
            rows.append((tag, desc, None, None, None, "not yet run"))
            continue
        m = json.loads(p.read_text())
        rows.append((tag, desc, m.get("n_test"), m.get("test_acc"), m.get("test_macro_f1"), "done"))

    lines = ["# Ablation results (E1-E5)\n", "| # | Approach | Test N | Accuracy | Macro F1 | Status |", "|---|---|---|---|---|---|"]
    for tag, desc, n, acc, f1, status in rows:
        acc_s = f"{acc:.3f}" if acc is not None else "-"
        f1_s = f"{f1:.3f}" if f1 is not None else "-"
        n_s = str(n) if n is not None else "-"
        lines.append(f"| {tag} | {desc} | {n_s} | {acc_s} | {f1_s} | {status} |")

    lines.append("\n## E6: neuropathology calibration (novel contribution)\n")
    for e6_tag, e6_label in [
        ("e5_trimodal", "MRI+PET+Clinical (E5) [Phase 1]"),
        ("e5b_trimodal_enriched", "MRI+PET+Enriched-Clinical (E5b) [Phase 1]"),
        ("e5_trimodal_phase2", "MRI+PET+Clinical (E5) [Phase 2]"),
    ]:
        e6_path = RESULTS_DIR / f"e6_neuropath_calibration_{e6_tag}_metrics.json"
        lines.append(f"\n### vs. {e6_label}\n")
        if e6_path.exists():
            m = json.loads(e6_path.read_text())
            lines.append(f"- Holdout subjects (never trained on): {m['n_holdout']}")
            lines.append(f"- Agreement with **clinical diagnosis** (what the model was trained to predict): acc={m['accuracy_vs_clinical_dx']:.3f}, macro F1={m['macro_f1_vs_clinical_dx']:.3f}")
            lines.append(f"- Agreement with **autopsy-confirmed neuropathology** (gold standard, {m['n_with_valid_npadnc']} subjects): acc={m['accuracy_vs_neuropathology_gold_standard']:.3f}, macro F1={m['macro_f1_vs_neuropathology_gold_standard']:.3f}")
            lines.append(f"- Spearman correlation, model's AD-probability vs. continuous Braak stage: rho={m['spearman_rho_ad_prob_vs_braak_stage']:.3f} (p={m['spearman_pvalue']:.3f})")
            lines.append(f"\n> {m['note']}")
        else:
            lines.append("- Not yet run.")

    out = "\n".join(lines)
    (RESULTS_DIR / "ablation_table.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
