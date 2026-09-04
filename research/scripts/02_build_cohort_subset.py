"""
Attaches ADNIMERGE baseline diagnosis (DX_bl) to the MRI+PET+manifest cohort
and the neuropathology-confirmed cohort from script 01, reports the class
balance, and writes a small stratified Phase-1 subset (for pipeline
validation before scaling to the full cohort).
"""
from pathlib import Path
import pandas as pd

ADNI_DIR = Path(__file__).resolve().parent.parent.parent / "adni"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ADNIMERGE_CSV = ADNI_DIR / "study files" / "ADNIMERGE_10Aug2026.csv"

# DX_bl uses ADNI1-era codes; collapse to 3 canonical classes.
DX_BL_MAP = {
    "CN": "CN",
    "SMC": "CN",          # Significant Memory Concern -> treat as cognitively-normal-adjacent
    "EMCI": "MCI",
    "LMCI": "MCI",
    "MCI": "MCI",
    "AD": "AD",
}

PHASE1_CAP_PER_CLASS = 150  # "start small" cohort size per class


def load_dx_bl() -> pd.DataFrame:
    df = pd.read_csv(ADNIMERGE_CSV, usecols=["PTID", "DX_bl"], dtype=str)
    df["PTID"] = df["PTID"].str.strip()
    df = df.dropna(subset=["DX_bl"]).drop_duplicates(subset="PTID", keep="first")
    df["dx_class"] = df["DX_bl"].map(DX_BL_MAP)
    return df.dropna(subset=["dx_class"])[["PTID", "DX_bl", "dx_class"]]


def report_distribution(label: str, subject_ids: set, dx: pd.DataFrame):
    merged = dx[dx["PTID"].isin(subject_ids)]
    missing = len(subject_ids) - len(merged)
    print(f"\n{label} (n={len(subject_ids)}, {missing} without ADNIMERGE DX_bl):")
    print(merged["dx_class"].value_counts().to_string())
    return merged


def main():
    dx = load_dx_bl()
    print(f"ADNIMERGE subjects with usable DX_bl: {len(dx)}")

    core = pd.read_csv(DATA_DIR / "cohort_mri_pet_manifest.csv")["subject_id"]
    neuropath = pd.read_csv(DATA_DIR / "cohort_neuropath_confirmed.csv")["subject_id"]

    core_labeled = report_distribution("MRI+PET+manifest cohort", set(core), dx)
    neuropath_labeled = report_distribution("Neuropathology-confirmed cohort (E6)", set(neuropath), dx)

    core_labeled.rename(columns={"PTID": "subject_id"}).to_csv(
        DATA_DIR / "cohort_mri_pet_manifest_labeled.csv", index=False
    )
    neuropath_labeled.rename(columns={"PTID": "subject_id"}).to_csv(
        DATA_DIR / "cohort_neuropath_confirmed_labeled.csv", index=False
    )

    # Stratified Phase-1 subset: cap per class, sampled from the core cohort,
    # always including every neuropath-confirmed subject (small + precious).
    rng = 42
    neuropath_ids = set(neuropath_labeled["PTID"])
    phase1_parts = [neuropath_labeled.rename(columns={"PTID": "subject_id"})]
    remaining = core_labeled[~core_labeled["PTID"].isin(neuropath_ids)]
    for cls, group in remaining.groupby("dx_class"):
        n = min(PHASE1_CAP_PER_CLASS, len(group))
        phase1_parts.append(
            group.sample(n=n, random_state=rng).rename(columns={"PTID": "subject_id"})
        )
    phase1 = pd.concat(phase1_parts, ignore_index=True).drop_duplicates(subset="subject_id")
    phase1.to_csv(DATA_DIR / "cohort_phase1_subset.csv", index=False)

    print(f"\nPhase-1 stratified subset: {len(phase1)} subjects")
    print(phase1["dx_class"].value_counts().to_string())
    print(f"\nWrote -> data/cohort_mri_pet_manifest_labeled.csv")
    print(f"Wrote -> data/cohort_neuropath_confirmed_labeled.csv")
    print(f"Wrote -> data/cohort_phase1_subset.csv")


if __name__ == "__main__":
    main()
