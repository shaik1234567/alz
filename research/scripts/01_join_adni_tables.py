"""
Phase 0 feasibility check: how many ADNI subjects actually have MRI + PET +
Neuropathology data together? This determines whether the neuropathology-
anchored calibration experiment (E6) is a real training arm or a smaller
validation case study.

Reads the 4 ADNI CSVs already downloaded to ~/Downloads (no new downloads
needed) and reports subject-overlap counts across every combination.
"""
from pathlib import Path
import pandas as pd

ADNI_DIR = Path(__file__).resolve().parent.parent.parent / "adni"
OUT_DIR = Path(__file__).resolve().parent.parent / "data"

MRI_CSV = ADNI_DIR / "All_Subjects_Key_MRI_09Aug2026.csv"
PET_CSV = ADNI_DIR / "All_Subjects_Key_PET_09Aug2026.csv"
MANIFEST_CSV = ADNI_DIR / "Clinical_T1w_Imaging_Cohort_Manifest_09Aug2026.csv"
NEUROPATH_CSV = ADNI_DIR / "NEUROPATH_09Aug2026.csv"


def load_subject_ids(path: Path, col: str) -> set:
    df = pd.read_csv(path, usecols=[col], dtype=str)
    return set(df[col].dropna().str.strip())


def main():
    mri = load_subject_ids(MRI_CSV, "subject_id")
    pet = load_subject_ids(PET_CSV, "subject_id")
    manifest = load_subject_ids(MANIFEST_CSV, "subject_id")
    neuropath = load_subject_ids(NEUROPATH_CSV, "PTID")

    print("=" * 60)
    print("ADNI subject-overlap report")
    print("=" * 60)
    print(f"{'Key MRI (all subjects)':<45} {len(mri):>6}")
    print(f"{'Key PET (all subjects)':<45} {len(pet):>6}")
    print(f"{'Clinical T1w Imaging Cohort manifest':<45} {len(manifest):>6}")
    print(f"{'Neuropathology (autopsy-confirmed)':<45} {len(neuropath):>6}")
    print()

    combos = {
        "MRI & PET": mri & pet,
        "MRI & Clinical T1w manifest": mri & manifest,
        "MRI & PET & Clinical T1w manifest": mri & pet & manifest,
        "MRI & Neuropathology": mri & neuropath,
        "PET & Neuropathology": pet & neuropath,
        "MRI & PET & Neuropathology": mri & pet & neuropath,
        "MRI & PET & Clinical T1w manifest & Neuropathology": mri & pet & manifest & neuropath,
    }
    for label, s in combos.items():
        print(f"{label:<55} {len(s):>6}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    core = mri & pet & manifest
    core_np = core & neuropath
    pd.Series(sorted(core), name="subject_id").to_csv(
        OUT_DIR / "cohort_mri_pet_manifest.csv", index=False
    )
    pd.Series(sorted(core_np), name="subject_id").to_csv(
        OUT_DIR / "cohort_neuropath_confirmed.csv", index=False
    )
    print()
    print(f"Wrote {len(core)} subject IDs -> data/cohort_mri_pet_manifest.csv")
    print(f"Wrote {len(core_np)} subject IDs -> data/cohort_neuropath_confirmed.csv")


if __name__ == "__main__":
    main()
