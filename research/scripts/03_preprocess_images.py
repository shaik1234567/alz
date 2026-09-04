"""
Builds the Phase-1 training-ready dataset:
- MRI: selects one canonical series per subject from `updated subject id.zip`
  (prefers Spatially_Normalized/Masked/N3 > MT1 GradWarp N3m > MPR GradWarp
  B1 Correction N3 Scaled > partial-correction fallbacks; never a "-R" repeat
  unless it's the only option; earliest visit = baseline), resamples to a
  fixed isotropic grid, writes NIfTI.
- PET: selects the "Coreg, Avg, Std Img and Vox Siz, Uniform 6mm Res" DICOM
  series per subject (AV45 preferred, then FBB, then PIB; never AV45-Early),
  converts the DICOM series to a volume, resamples to the same grid, writes
  NIfTI.
- Joins both to ADNIMERGE diagnosis and NEUROPATH labels into one manifest.

NOTE ON SPATIAL NORMALIZATION: this resamples every volume to a common
isotropic voxel grid and center-crops/pads to a fixed matrix size, which is
NOT full nonlinear atlas registration (that needs ANTs/FSL, not installed
here). ~83 MRI subjects already have ADNI's own spatially-normalized/masked
output, which is used preferentially. The rest are anatomically un-aligned
across subjects beyond the common grid -- worth upgrading later if inter-
subject registration proves necessary for model performance.
"""
import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk

ADNI_DIR = Path(__file__).resolve().parent.parent.parent / "adni"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MRI_ZIP = Path(r"C:\Users\hp\Downloads\updated subject id.zip")
# Phase 2 scale-up: 6 additional batch downloads, same ADNI search recipe as
# Phase 1 (see research/data/phase2_download_instructions.md). Only zips that
# currently exist are used, so this script keeps working before/after they're
# deleted post-processing.
PHASE2_MRI_ZIPS = [Path(rf"C:\Users\hp\Downloads\phase {i} of 6.zip") for i in range(1, 7)]
ALL_MRI_ZIPS = [MRI_ZIP] + PHASE2_MRI_ZIPS
PET_ZIP = Path(r"C:\Users\hp\Downloads\pet.zip")
ADNIMERGE_CSV = ADNI_DIR / "study files" / "ADNIMERGE_10Aug2026.csv"
NEUROPATH_CSV = ADNI_DIR / "NEUROPATH_09Aug2026.csv"

OUT_MRI_DIR = DATA_DIR / "mri_nifti"
OUT_PET_DIR = DATA_DIR / "pet_nifti"

TARGET_SPACING = (1.5, 1.5, 1.5)  # mm, isotropic
TARGET_SHAPE = (128, 128, 128)  # voxels

SUBJ_RE = re.compile(r"^ADNI/(\d{3}_S_\d{4})/([^/]+)/([^/]+)/([^/]+)/(.+)$")

# MRI series priority: lower index = more preferred. Exact folder-name match.
MRI_PRIORITY = [
    "Spatially_Normalized__Masked_and_N3_corrected_T1_image",
    "MT1__GradWarp__N3m",
    "MPR__GradWarp__B1_Correction__N3__Scaled",
    "MT1__N3m",
    "MPR____N3__Scaled",
    "MPR__GradWarp__N3__Scaled",
    "MPR__GradWarp__B1_Correction__N3__Scaled_2",
    "MPR____N3__Scaled_2",
    "MPR__GradWarp__N3__Scaled_2",
]
# Repeat-scan (never preferred, only fallback) counterparts
MRI_REPEAT_PRIORITY = [f.replace("MPR__", "MPR-R__").replace("MPR____", "MPR-R____") for f in MRI_PRIORITY]

PET_TRACER_PRIORITY = ["AV45", "FBB", "PIB"]  # AV45-Early explicitly excluded
PET_SERIES_SUFFIX = "_Coreg__Avg__Std_Img_and_Vox_Siz__Uniform_6mm_Res"


IDENTITY_DIRECTION = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def resample_to_grid(image: sitk.Image) -> sitk.Image:
    """Resample to a canonical axis-aligned (identity-direction) isotropic
    grid centered on the image's physical center. Using identity direction
    for every output -- rather than each image's own (often non-identity,
    scanner-dependent) direction matrix -- is required so anatomy lines up
    consistently across subjects in array-space, not just within a single
    volume; the original bug used the source direction for the output but
    computed the origin offset with plain per-axis subtraction, which is
    only valid when direction is identity, silently placing the output grid
    off of the actual head for any non-identity-direction source."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(TARGET_SPACING)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetOutputDirection(IDENTITY_DIRECTION)
    orig_size = np.array(image.GetSize(), dtype=float)
    center_index = orig_size / 2.0
    center_phys = np.array(image.TransformContinuousIndexToPhysicalPoint(center_index.tolist()))
    half_extent = np.array(TARGET_SHAPE, dtype=float) / 2.0 * np.array(TARGET_SPACING)
    origin = center_phys - half_extent  # valid because output direction is identity
    resampler.SetOutputOrigin(origin.tolist())
    resampler.SetSize([int(s) for s in TARGET_SHAPE])
    return resampler.Execute(image)


def open_mri_zips() -> list[zipfile.ZipFile]:
    zips = [zipfile.ZipFile(p) for p in ALL_MRI_ZIPS if p.exists()]
    print(f"MRI source zips found: {[p.name for p in ALL_MRI_ZIPS if p.exists()]}")
    return zips


def build_mri_index(zfs: list[zipfile.ZipFile]):
    """subject -> {series_folder: {visit_ts: [(zip_index, member_name), ...]}}"""
    index = {}
    for zi, zf in enumerate(zfs):
        for name in zf.namelist():
            m = SUBJ_RE.match(name)
            if not m:
                continue
            subj, series, visit_ts, image_id, fname = m.groups()
            if not fname.lower().endswith(".nii"):
                continue
            index.setdefault(subj, {}).setdefault(series, {}).setdefault(visit_ts, []).append((zi, name))
    return index


def pick_mri_member(subj_index: dict):
    for series in MRI_PRIORITY:
        if series in subj_index:
            visits = subj_index[series]
            earliest = sorted(visits.keys())[0]
            return visits[earliest][0]
    for series in MRI_REPEAT_PRIORITY:
        if series in subj_index:
            visits = subj_index[series]
            earliest = sorted(visits.keys())[0]
            return visits[earliest][0]
    return None


def process_mri(limit: int | None):
    OUT_MRI_DIR.mkdir(parents=True, exist_ok=True)
    zfs = open_mri_zips()
    if not zfs:
        print("No MRI source zips found -- nothing to do.")
        return 0, []
    index = build_mri_index(zfs)
    subjects = sorted(index.keys())
    if limit:
        subjects = subjects[:limit]
    print(f"MRI: {len(subjects)} subjects to process")

    ok, failed = 0, []
    for i, subj in enumerate(subjects):
        out_path = OUT_MRI_DIR / f"{subj}.nii.gz"
        if out_path.exists():
            ok += 1
            continue
        member = pick_mri_member(index[subj])
        if member is None:
            failed.append((subj, "no matching series"))
            continue
        zi, member_name = member
        try:
            data = zfs[zi].read(member_name)
            with tempfile.NamedTemporaryFile(suffix=".nii", delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            img = sitk.ReadImage(tmp_path)
            img = resample_to_grid(img)
            sitk.WriteImage(img, str(out_path))
            Path(tmp_path).unlink(missing_ok=True)
            ok += 1
        except Exception as e:
            failed.append((subj, str(e)))
        if (i + 1) % 50 == 0:
            print(f"  MRI progress: {i+1}/{len(subjects)}  (ok={ok}, failed={len(failed)})", flush=True)

    print(f"MRI done: {ok} ok, {len(failed)} failed")
    if failed:
        print("  Failures (first 10):", failed[:10])
    return ok, failed


def find_pet_zips() -> list[Path]:
    """PET zips arrive incrementally (disk space constraints), name unknown in
    advance -- glob Downloads for anything containing 'pet' (case-insensitive),
    always including the known PET_ZIP if present."""
    downloads = Path.home() / "Downloads"
    found = {PET_ZIP} if PET_ZIP.exists() else set()
    for p in downloads.glob("*.zip"):
        if "pet" in p.name.lower():
            found.add(p)
    return sorted(found)


def build_pet_index(zfs: list[zipfile.ZipFile]):
    """subject -> {tracer: {series_folder: {visit_ts: [(zip_index, dcm member name), ...]}}}"""
    index = {}
    for zi, zf in enumerate(zfs):
        for name in zf.namelist():
            m = SUBJ_RE.match(name)
            if not m:
                continue
            subj, series, visit_ts, image_id, fname = m.groups()
            if not fname.lower().endswith(".dcm"):
                continue
            if not series.endswith(PET_SERIES_SUFFIX):
                continue
            tracer = series.split("_", 1)[0]
            if tracer not in ("AV45", "FBB", "PIB"):  # excludes AV45-Early
                continue
            key = (visit_ts, image_id)
            index.setdefault(subj, {}).setdefault(tracer, {}).setdefault(key, []).append((zi, name))
    return index


def pick_pet_series(subj_index: dict):
    for tracer in PET_TRACER_PRIORITY:
        if tracer in subj_index:
            series_map = subj_index[tracer]
            earliest_key = sorted(series_map.keys())[0]
            return tracer, series_map[earliest_key]
    return None, None


def process_pet(limit: int | None):
    OUT_PET_DIR.mkdir(parents=True, exist_ok=True)
    pet_zip_paths = find_pet_zips()
    if not pet_zip_paths:
        print("No PET source zips found -- nothing to do.")
        return 0, []
    print(f"PET source zips found: {[p.name for p in pet_zip_paths]}")
    zfs = [zipfile.ZipFile(p) for p in pet_zip_paths]
    index = build_pet_index(zfs)
    subjects = sorted(index.keys())
    if limit:
        subjects = subjects[:limit]
    print(f"PET: {len(subjects)} subjects to process")

    ok, failed = 0, []
    for i, subj in enumerate(subjects):
        out_path = OUT_PET_DIR / f"{subj}.nii.gz"
        if out_path.exists():
            ok += 1
            continue
        tracer, members = pick_pet_series(index[subj])
        if not members:
            failed.append((subj, "no matching series"))
            continue
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            for zi, m in members:
                data = zfs[zi].read(m)
                (tmp_dir / Path(m).name).write_bytes(data)
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(str(tmp_dir))
            if not dicom_names:
                raise RuntimeError("no DICOM series found by reader")
            reader.SetFileNames(dicom_names)
            img = reader.Execute()
            img = sitk.Cast(img, sitk.sitkFloat32)
            img = resample_to_grid(img)
            sitk.WriteImage(img, str(out_path))
            ok += 1
        except Exception as e:
            failed.append((subj, str(e)))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if (i + 1) % 25 == 0:
            print(f"  PET progress: {i+1}/{len(subjects)}  (ok={ok}, failed={len(failed)})", flush=True)

    print(f"PET done: {ok} ok, {len(failed)} failed")
    if failed:
        print("  Failures (first 10):", failed[:10])
    return ok, failed


DX_MAP = {"CN": "CN", "SMC": "CN", "EMCI": "MCI", "LMCI": "MCI", "MCI": "MCI", "AD": "AD"}


def build_manifest():
    dx = pd.read_csv(ADNIMERGE_CSV, usecols=["PTID", "DX_bl"], dtype=str)
    dx["PTID"] = dx["PTID"].str.strip()
    dx = dx.dropna(subset=["DX_bl"]).drop_duplicates(subset="PTID", keep="first")
    dx["dx_class"] = dx["DX_bl"].map(DX_MAP)

    npv = pd.read_csv(NEUROPATH_CSV, usecols=["PTID", "NPBRAAK", "NPTHAL", "NPADNC"], dtype=str)
    npv["PTID"] = npv["PTID"].str.strip()
    npv = npv.drop_duplicates(subset="PTID", keep="first")

    mri_subjects = {p.stem.replace(".nii", "") for p in OUT_MRI_DIR.glob("*.nii.gz")}
    pet_subjects = {p.stem.replace(".nii", "") for p in OUT_PET_DIR.glob("*.nii.gz")}
    all_subjects = sorted(mri_subjects | pet_subjects)

    rows = []
    for subj in all_subjects:
        row = {
            "subject_id": subj,
            "has_mri": subj in mri_subjects,
            "has_pet": subj in pet_subjects,
            "mri_path": str(OUT_MRI_DIR / f"{subj}.nii.gz") if subj in mri_subjects else "",
            "pet_path": str(OUT_PET_DIR / f"{subj}.nii.gz") if subj in pet_subjects else "",
        }
        rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest = manifest.merge(dx[["PTID", "DX_bl", "dx_class"]], left_on="subject_id", right_on="PTID", how="left").drop(columns=["PTID"])
    manifest = manifest.merge(npv, left_on="subject_id", right_on="PTID", how="left").drop(columns=["PTID"])
    manifest["is_neuropath_confirmed"] = manifest["NPBRAAK"].notna()

    out_path = DATA_DIR / "final_manifest.csv"
    manifest.to_csv(out_path, index=False)

    print()
    print("=" * 60)
    print("FINAL MANIFEST SUMMARY")
    print("=" * 60)
    print(f"Total subjects: {len(manifest)}")
    print(f"  MRI only:        {((manifest.has_mri) & (~manifest.has_pet)).sum()}")
    print(f"  PET only:        {((~manifest.has_mri) & (manifest.has_pet)).sum()}")
    print(f"  MRI + PET:       {(manifest.has_mri & manifest.has_pet).sum()}")
    print(f"  Neuropath-confirmed (E6): {manifest.is_neuropath_confirmed.sum()}")
    print(f"  With missing dx_class: {manifest.dx_class.isna().sum()}")
    print()
    print("dx_class distribution (MRI+PET subjects):")
    both = manifest[manifest.has_mri & manifest.has_pet]
    print(both["dx_class"].value_counts(dropna=False).to_string())
    print(f"\nWrote manifest -> {out_path}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="debug: only process first N subjects per modality")
    ap.add_argument("--skip-mri", action="store_true")
    ap.add_argument("--skip-pet", action="store_true")
    args = ap.parse_args()

    if not args.skip_mri:
        process_mri(args.limit)
    if not args.skip_pet:
        process_pet(args.limit)
    build_manifest()
