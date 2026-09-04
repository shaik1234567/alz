"""
E6 (the novel contribution): loads the trained E5 tri-modal fusion model and
evaluates it on the 64-subject neuropathology-confirmed holdout -- subjects
the model has NEVER seen in training/val/test -- to measure how well
clinical-label-trained predictions agree with autopsy-confirmed pathology
(NPBRAAK Braak stage, NPTHAL Thal phase, NPADNC NIA-AA ADNC score).

Run this after 05_train.py --exp-name e5_trimodal has produced
results/e5_trimodal_best.pt.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import ADNIDataset, CLASSES, ClinicalNormalizer, load_clinical_table, load_enriched_biomarker_table, load_manifest_and_split
from common.models import FusionClassifier

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# NIA-AA ADNC score (0-3: Not/Low/Intermediate/High) is the closest
# neuropathology analogue to a 3-class CN/MCI/AD severity ordering.
# NOTE: NPADNC round-trips through final_manifest.csv as a float ("3.0" not
# "3"), since it passes through a merge with other float-typed columns before
# being written out -- match on the parsed numeric value, not raw string, or
# this silently matches nothing (as it did on the first run: 0/64 matched).
NPADNC_TO_CLASS = {0.0: "CN", 1.0: "CN", 2.0: "MCI", 3.0: "AD"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", default="e5_trimodal")
    ap.add_argument("--modalities", default="mri,pet,clinical")
    ap.add_argument("--enriched-clinical", action="store_true")
    args = ap.parse_args()
    MODALITIES = args.modalities.split(",")

    ckpt_path = RESULTS_DIR / f"{args.exp_name}_best.pt"
    if not ckpt_path.exists():
        print(f"Checkpoint not found at {ckpt_path} -- run 05_train.py --exp-name {args.exp_name} first.")
        sys.exit(1)

    manifest, split = load_manifest_and_split()
    holdout = manifest[manifest.split == "neuropath_holdout"]
    holdout = holdout[holdout.has_mri & holdout.has_pet]
    print(f"Neuropathology holdout subjects with MRI+PET: {len(holdout)}")

    raw = load_enriched_biomarker_table() if args.enriched_clinical else load_clinical_table()
    train_ids = manifest[manifest.split == "train"].subject_id
    normalizer = ClinicalNormalizer().fit(raw.reindex(train_ids).dropna(how="all"))
    clinical_table = normalizer.transform(raw)

    ds = ADNIDataset(holdout, MODALITIES, clinical_table)
    loader = DataLoader(ds, batch_size=4, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionClassifier(MODALITIES, clinical_in_dim=clinical_table.shape[1], num_classes=len(CLASSES)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    subject_ids, preds, probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            for k in ("mri", "pet", "clinical"):
                batch[k] = batch[k].to(device)
            logits = model(batch)
            p = torch.softmax(logits, dim=1)
            preds.extend(logits.argmax(1).cpu().tolist())
            probs.extend(p.cpu().tolist())
            subject_ids.extend(batch["subject_id"])

    pred_class = [CLASSES[i] for i in preds]
    result_df = pd.DataFrame({
        "subject_id": subject_ids,
        "clinical_dx_class": holdout.set_index("subject_id").loc[subject_ids, "dx_class"].values,
        "model_pred_class": pred_class,
        "NPBRAAK": holdout.set_index("subject_id").loc[subject_ids, "NPBRAAK"].values,
        "NPTHAL": holdout.set_index("subject_id").loc[subject_ids, "NPTHAL"].values,
        "NPADNC": holdout.set_index("subject_id").loc[subject_ids, "NPADNC"].values,
    })
    result_df["npadnc_class"] = pd.to_numeric(result_df["NPADNC"], errors="coerce").map(NPADNC_TO_CLASS)

    # Agreement with noisy clinical label (what the model was trained to predict)
    vs_clinical_acc = accuracy_score(result_df.clinical_dx_class, result_df.model_pred_class)
    vs_clinical_f1 = f1_score(result_df.clinical_dx_class, result_df.model_pred_class, average="macro", zero_division=0)

    # Agreement with gold-standard neuropathology (the actual research question)
    valid = result_df.dropna(subset=["npadnc_class"])
    vs_path_acc = accuracy_score(valid.npadnc_class, valid.model_pred_class) if len(valid) else float("nan")
    vs_path_f1 = f1_score(valid.npadnc_class, valid.model_pred_class, average="macro", zero_division=0) if len(valid) else float("nan")

    # Does the model's raw AD-class probability correlate with continuous Braak stage?
    braak_numeric = pd.to_numeric(result_df["NPBRAAK"], errors="coerce")
    ad_prob = [p[CLASSES.index("AD")] for p in probs]
    valid_braak = braak_numeric.notna()
    if valid_braak.sum() > 2:
        rho, pval = spearmanr(braak_numeric[valid_braak], np.array(ad_prob)[valid_braak])
    else:
        rho, pval = float("nan"), float("nan")

    out_tag = f"e6_neuropath_calibration_{args.exp_name}"
    metrics = {
        "exp_name": out_tag,
        "n_holdout": len(result_df),
        "n_with_valid_npadnc": len(valid),
        "accuracy_vs_clinical_dx": vs_clinical_acc,
        "macro_f1_vs_clinical_dx": vs_clinical_f1,
        "accuracy_vs_neuropathology_gold_standard": vs_path_acc,
        "macro_f1_vs_neuropathology_gold_standard": vs_path_f1,
        "spearman_rho_ad_prob_vs_braak_stage": rho,
        "spearman_pvalue": pval,
        "note": ("Comparing vs_clinical_dx to vs_neuropathology_gold_standard on the SAME "
                 "held-out subjects directly quantifies clinical-label noise: a gap between "
                 "the two numbers is the novel contribution's headline finding."),
    }
    with open(RESULTS_DIR / f"{out_tag}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    result_df.to_csv(RESULTS_DIR / f"{out_tag}_predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
