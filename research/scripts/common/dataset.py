"""
Shared data loading for E1-E5: clinical tabular features from ADNIMERGE, and
MRI/PET NIfTI volumes downsampled to a CPU-tractable training resolution.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ADNI_DIR = Path(__file__).resolve().parent.parent.parent.parent / "adni"
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
ADNIMERGE_CSV = ADNI_DIR / "study files" / "ADNIMERGE_10Aug2026.csv"

CLASSES = ["CN", "MCI", "AD"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

TRAIN_RESOLUTION = (64, 64, 64)  # downsampled from the stored 128^3 archive for CPU training

# Cognitive/demographic features only -- deliberately excludes FDG/PIB/AV45/
# ABETA/TAU/PTAU/Ventricles/Hippocampus/etc, since those are themselves
# derived from imaging and would blur the "clinical-only vs imaging" ablation.
CLINICAL_NUMERIC = [
    "AGE", "PTEDUCAT", "APOE4", "CDRSB", "ADAS11", "ADAS13", "ADASQ4", "MMSE",
    "RAVLT_immediate", "RAVLT_learning", "RAVLT_forgetting", "RAVLT_perc_forgetting",
    "FAQ", "MOCA",
]
CLINICAL_CATEGORICAL = ["PTGENDER"]


CSF_CSV = ADNI_DIR / "study files" / "ADSP_PHC_CSF_10Aug2026.csv"
DTI_CSV = ADNI_DIR / "study files" / "DTIROI_MEAN_10Aug2026.csv"
NFL_CSV = ADNI_DIR / "study files" / "BLENNOWCSFNFL_10Aug2026.csv"
PROTEOMICS_CSV = ADNI_DIR / "study files" / "CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv"
METABOLOMICS_CSV = ADNI_DIR / "study files" / "CruchagaLab_CSF_metabolomic_matrix_20230620.csv"
ADNIMERGE_RID_CSV = ADNIMERGE_CSV  # PTID<->RID map lives in the same file

# CSF: harmonized (PHC_*) values preferred over raw platform-specific ones.
CSF_FEATURES = ["PHC_AB42", "PHC_Tau", "PHC_pTau181"]
# DTI: a curated set of AD-relevant white-matter tracts (corpus callosum
# subdivisions and fornix are classically implicated in AD; CST as a
# comparison tract not particularly AD-specific) rather than all ~150
# FA/MD columns, which would badly overfit given only ~86 subjects have
# DTI at all.
DTI_FEATURES = ["FA_GCC", "FA_BCC", "FA_SCC", "FA_FX", "FA_CST_R", "FA_CST_L"]


def load_enriched_biomarker_table() -> pd.DataFrame:
    """Cognitive/demographic (as load_clinical_table) + CSF Abeta42/Tau/pTau181
    + DTI white-matter tract FA -- modalities essentially absent from prior
    MRI+PET-only fusion literature (see research/paper/related_work.md).
    Rows with missing CSF/DTI are NaN in those columns, not dropped --
    XGBoost handles missing values natively, so subjects without a given
    biomarker just don't contribute a signal from that column."""
    base = load_clinical_table()

    csf = pd.read_csv(CSF_CSV, usecols=["PTID", "VISCODE"] + CSF_FEATURES, dtype=str)
    csf = csf[csf.VISCODE == "bl"].drop_duplicates(subset="PTID", keep="first").set_index("PTID")
    for c in CSF_FEATURES:
        csf[c] = pd.to_numeric(csf[c], errors="coerce")

    # BUG FIX (2026-08-18): DTI records never use VISCODE=='bl' -- ADNI codes
    # DTI visits as 'sc'/'4_sc' (screening), 'init'/'4_init', 'y1'..'y5', etc.
    # An exact 'bl' match silently returned 0 rows for every subject, which
    # is why DTI contributed nothing in the first enrichment experiment
    # (E5b) despite ~23% of the Phase-1 cohort actually having DTI data on
    # disk already. Fix: take each subject's earliest available DTI visit
    # instead of requiring the MRI/PET/CSF-style 'bl' label.
    DTI_VISIT_PRIORITY = ["sc", "init", "4_sc", "4_init", "y1", "y2", "y3", "y4", "y5"]
    dti = pd.read_csv(DTI_CSV, usecols=["PTID", "VISCODE"] + DTI_FEATURES, dtype=str)
    dti["_prio"] = dti["VISCODE"].apply(lambda v: DTI_VISIT_PRIORITY.index(v) if v in DTI_VISIT_PRIORITY else len(DTI_VISIT_PRIORITY))
    dti = dti.sort_values("_prio").drop_duplicates(subset="PTID", keep="first").set_index("PTID")
    for c in DTI_FEATURES:
        dti[c] = pd.to_numeric(dti[c], errors="coerce")

    enriched = base.join(csf[CSF_FEATURES], how="left").join(dti[DTI_FEATURES], how="left")
    return enriched


def load_multiomics_table(train_ids, y_train, k: int = 20) -> pd.DataFrame:
    """load_enriched_biomarker_table() + CSF neurofilament light (NfL) +
    top-k CSF proteomics (SOMAscan7k, 7015 analytes) + top-k CSF
    metabolomics (461 metabolites), features selected by ANOVA F-test
    computed ONLY on (train_ids, y_train) to avoid leakage into val/test.
    Coverage in this cohort: NfL 65/381, proteomics 182/381, metabolomics
    171/381 -- all far better than DTI's ~0/381 baseline-visit coverage,
    which is why these were worth trying where DTI mostly wasn't."""
    from sklearn.feature_selection import f_classif

    base = load_enriched_biomarker_table()

    rid_map_df = pd.read_csv(ADNIMERGE_RID_CSV, usecols=["PTID", "RID"], dtype=str).dropna()
    rid_map_df["PTID"] = rid_map_df["PTID"].str.strip()
    rid_map_df["RID"] = rid_map_df["RID"].str.strip()
    rid_map_df = rid_map_df.drop_duplicates("PTID")
    rid_to_ptid = dict(zip(rid_map_df.RID, rid_map_df.PTID))

    def load_rid_indexed(path, feature_cols):
        df = pd.read_csv(path, dtype=str, low_memory=False, usecols=["RID"] + feature_cols)
        df["RID"] = df["RID"].astype(str).str.strip()
        df = df.drop_duplicates(subset="RID", keep="first")
        df["PTID"] = df["RID"].map(rid_to_ptid)
        df = df.dropna(subset=["PTID"]).set_index("PTID")
        for c in feature_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df[feature_cols]

    nfl = load_rid_indexed(NFL_CSV, ["CSFNFL"])

    prot_meta = {"RID", "EXAMDATE", "GUSPECID", "Somalogic_Barcode_A", "VISCODE2", "ExtIdentifier", "PlateId"}
    prot_cols = [c for c in pd.read_csv(PROTEOMICS_CSV, dtype=str, nrows=0).columns if c not in prot_meta]
    proteomics = load_rid_indexed(PROTEOMICS_CSV, prot_cols)

    metab_meta = {"RID", "EXAMDATE", "GUSPECID", "VISCODE2", "Metabolon_Barcode"}
    metab_cols = [c for c in pd.read_csv(METABOLOMICS_CSV, dtype=str, nrows=0).columns if c not in metab_meta]
    metabolomics = load_rid_indexed(METABOLOMICS_CSV, metab_cols)

    def select_top_k(df, ids, y, k):
        sub = df.reindex(ids)
        min_coverage = max(10, int(len(ids) * 0.3))
        usable = sub.columns[sub.notna().sum() >= min_coverage]
        sub = sub[usable]
        if sub.shape[1] == 0:
            return []
        sub = sub.fillna(sub.median())
        f_scores, _ = f_classif(sub.values, y)
        order = np.argsort(-np.nan_to_num(f_scores))
        return sub.columns[order[:k]].tolist()

    prot_top = select_top_k(proteomics, train_ids, y_train, k)
    metab_top = select_top_k(metabolomics, train_ids, y_train, k)

    out = base.join(nfl, how="left").join(proteomics[prot_top], how="left").join(metabolomics[metab_top], how="left")
    return out, prot_top, metab_top


def load_clinical_table() -> pd.DataFrame:
    cols = ["PTID", "VISCODE"] + CLINICAL_NUMERIC + CLINICAL_CATEGORICAL
    df = pd.read_csv(ADNIMERGE_CSV, usecols=cols, dtype=str)
    df = df[df.VISCODE == "bl"].drop_duplicates(subset="PTID", keep="first").copy()
    df["PTID"] = df["PTID"].str.strip()
    for c in CLINICAL_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["PTGENDER"] = (df["PTGENDER"] == "Male").astype(float)
    df = df.set_index("PTID")
    return df[CLINICAL_NUMERIC + CLINICAL_CATEGORICAL]


class ClinicalNormalizer:
    """Median-impute + standardize, fit on train split only to avoid leakage."""

    def __init__(self):
        self.median_ = None
        self.mean_ = None
        self.std_ = None

    def fit(self, df: pd.DataFrame):
        self.median_ = df.median().fillna(0.0)  # all-NaN column (e.g. DTI: 0 train coverage) -> median is
        # itself NaN; fall back to 0 so downstream fillna is never a no-op. XGBoost (E1/E1b) tolerates NaN
        # natively so this didn't surface there -- but the PyTorch MLP (E5/E5b clinical branch) has no such
        # handling and turns any NaN into NaN loss from step one, which is what actually caught this.
        filled = df.fillna(self.median_)
        self.mean_ = filled.mean().fillna(0.0)
        self.std_ = filled.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        filled = df.fillna(self.median_)
        return ((filled - self.mean_) / self.std_).fillna(0.0)  # final safety net


def load_volume(path: str, target_shape=TRAIN_RESOLUTION) -> torch.Tensor:
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    p99 = np.percentile(arr, 99) or 1.0
    arr = np.clip(arr, 0, p99) / p99
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)
    t = F.interpolate(t, size=target_shape, mode="trilinear", align_corners=False)
    return t.squeeze(0)  # (1,D,H,W)


class ADNIDataset(Dataset):
    """modalities: subset of {'mri', 'pet', 'clinical'}"""

    def __init__(self, manifest: pd.DataFrame, modalities: list[str], clinical_table: pd.DataFrame | None = None):
        self.modalities = modalities
        self.manifest = manifest.reset_index(drop=True)
        self.clinical_table = clinical_table

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        sample = {"label": torch.tensor(CLASS_TO_IDX[row.dx_class], dtype=torch.long), "subject_id": row.subject_id}
        if "mri" in self.modalities:
            sample["mri"] = load_volume(row.mri_path)
        if "pet" in self.modalities:
            sample["pet"] = load_volume(row.pet_path)
        if "clinical" in self.modalities:
            if row.subject_id in self.clinical_table.index:
                vec = self.clinical_table.loc[row.subject_id].values.astype(np.float32)
            else:
                vec = np.zeros(self.clinical_table.shape[1], dtype=np.float32)
            sample["clinical"] = torch.from_numpy(vec)
        return sample


def load_manifest_and_split(manifest_name: str = "final_manifest.csv") -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(DATA_DIR / manifest_name)
    split = pd.read_csv(DATA_DIR / "split.csv")
    merged = manifest.merge(split[["subject_id", "split"]], on="subject_id", how="inner")
    return merged, split


def load_manifest_and_folds(fold: int, manifest_name: str = "final_manifest.csv", n_folds: int = 5, val_frac: float = 0.15):
    """For CV: fold `fold` is test; a val_frac slice of the remaining pool
    (stratified by dx_class) is carved out as val; the rest is train. The
    neuropath holdout (fold==-1 in cv_folds.csv) is never included here."""
    manifest = pd.read_csv(DATA_DIR / manifest_name)
    folds = pd.read_csv(DATA_DIR / "cv_folds.csv")
    merged = manifest.merge(folds[["subject_id", "fold"]], on="subject_id", how="inner")
    merged = merged[merged.fold != -1]

    test_df = merged[merged.fold == fold]
    train_pool = merged[merged.fold != fold]

    val_parts = []
    for cls, group in train_pool.groupby("dx_class"):
        group = group.sample(frac=1.0, random_state=42 + fold)
        n_val = max(1, int(len(group) * val_frac))
        val_parts.append(group.iloc[:n_val])
    val_ids = pd.concat(val_parts).subject_id
    val_df = train_pool[train_pool.subject_id.isin(val_ids)]
    train_df = train_pool[~train_pool.subject_id.isin(val_ids)]

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    return pd.concat([train_df, val_df, test_df], ignore_index=True)
