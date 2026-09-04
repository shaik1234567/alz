"""
Tests the hypothesis from the E2 vs E2b comparison (both near chance on
MRI, unlike PET) that missing inter-subject registration -- not method
choice -- is the real bottleneck for structural MRI. Affine-registers every
MRI volume to a single reference chosen from among the subjects whose
source series was ADNI's own "Spatially_Normalized_Masked_and_N3_corrected"
output (already atlas-registered + skull-stripped) via SimpleITK's built-in
registration framework (Mattes Mutual Information + regular-step gradient
descent, standard multi-resolution schedule) -- no ANTs/FSL needed. Writes
research/data/mri_nifti_registered/ and a parallel manifest so results are
directly comparable to the unregistered E2 run.
"""
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

ADNI_DIR = Path(__file__).resolve().parent.parent.parent / "adni"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MRI_ZIP = Path(r"C:\Users\hp\Downloads\updated subject id.zip")
IN_DIR = DATA_DIR / "mri_nifti"
OUT_DIR = DATA_DIR / "mri_nifti_registered"
SUBJ_RE = re.compile(r"^ADNI/(\d{3}_S_\d{4})/(Spatially_Normalized__Masked_and_N3_corrected_T1_image)/")


def find_reference_subject() -> str:
    zf = zipfile.ZipFile(MRI_ZIP)
    for name in zf.namelist():
        m = SUBJ_RE.match(name)
        if m and (IN_DIR / f"{m.group(1)}.nii.gz").exists():
            return m.group(1)
    raise RuntimeError("No Spatially_Normalized subject found among processed MRI outputs")


def register(moving_path: Path, fixed_img: sitk.Image) -> sitk.Image:
    moving = sitk.ReadImage(str(moving_path), sitk.sitkFloat32)
    fixed = sitk.Cast(fixed_img, sitk.sitkFloat32)

    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.AffineTransform(3), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=100)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(initial, inPlace=False)

    final_transform = reg.Execute(fixed, moving)
    resampled = sitk.Resample(moving, fixed, final_transform, sitk.sitkLinear, 0.0, moving.GetPixelID())
    return resampled


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_subject = find_reference_subject()
    print(f"Reference subject (ADNI-pre-registered, atlas-space): {ref_subject}")
    fixed_img = sitk.ReadImage(str(IN_DIR / f"{ref_subject}.nii.gz"), sitk.sitkFloat32)

    manifest = pd.read_csv(DATA_DIR / "final_manifest.csv")
    subjects = manifest[manifest.has_mri].subject_id.tolist()
    print(f"Registering {len(subjects)} MRI volumes to reference...")

    ok, failed = 0, []
    for i, subj in enumerate(subjects):
        out_path = OUT_DIR / f"{subj}.nii.gz"
        if out_path.exists():
            ok += 1
            continue
        if subj == ref_subject:
            sitk.WriteImage(fixed_img, str(out_path))
            ok += 1
            continue
        src = IN_DIR / f"{subj}.nii.gz"
        try:
            reg_img = register(src, fixed_img)
            sitk.WriteImage(reg_img, str(out_path))
            ok += 1
        except Exception as e:
            failed.append((subj, str(e)))
        if (i + 1) % 25 == 0:
            print(f"  progress: {i+1}/{len(subjects)}  (ok={ok}, failed={len(failed)})", flush=True)

    print(f"Registration done: {ok} ok, {len(failed)} failed")
    if failed:
        print("Failures (first 10):", failed[:10])

    reg_manifest = manifest.copy()
    reg_manifest["mri_path"] = reg_manifest["subject_id"].apply(
        lambda s: str(OUT_DIR / f"{s}.nii.gz") if (OUT_DIR / f"{s}.nii.gz").exists() else ""
    )
    reg_manifest["has_mri"] = reg_manifest["mri_path"] != ""
    reg_manifest.to_csv(DATA_DIR / "final_manifest_registered.csv", index=False)
    print(f"Wrote -> {DATA_DIR / 'final_manifest_registered.csv'}")


if __name__ == "__main__":
    main()
