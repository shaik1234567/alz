#!/bin/bash
# Full Phase 2 pipeline: rebuild manifest/split/folds over the scaled-up
# cohort, then retrain E1 -> E2 -> E3 -> E4 -> E5 -> E6 in sequence (not
# parallel, to avoid CPU contention on this CPU-only box, same approach
# that worked for Phase 1).
set -e
cd "$(dirname "$0")"

echo "=== Rebuilding manifest (PET processing complete) ==="
python 03_preprocess_images.py --skip-mri --skip-pet

echo "=== Rebuilding split (neuropath holdout preserved) ==="
python 04_make_split.py

echo "=== Rebuilding CV folds ==="
python 12_make_cv_folds.py

echo "=== E1: Clinical baseline ==="
python 06_train_e1_clinical.py

echo "=== E1b: Enriched (CSF+DTI) baseline ==="
python 09_train_e1b_enriched.py

echo "=== E2: MRI-only CNN (full data) ==="
python 05_train.py --exp-name e2_mri_phase2 --modalities mri --epochs 40 --batch-size 8

echo "=== E3: PET-only CNN (full data) ==="
python 05_train.py --exp-name e3_pet_phase2 --modalities pet --epochs 40 --batch-size 8

echo "=== E4: MRI+PET fusion (full data) ==="
python 05_train.py --exp-name e4_mri_pet_phase2 --modalities mri,pet --epochs 40 --batch-size 8

echo "=== E5: MRI+PET+Clinical fusion (full data) ==="
python 05_train.py --exp-name e5_trimodal_phase2 --modalities mri,pet,clinical --epochs 40 --batch-size 8

echo "=== E6: Neuropathology calibration (full-data E5 model) ==="
python 07_eval_e6_neuropath.py --exp-name e5_trimodal_phase2 --modalities mri,pet,clinical

echo "=== PHASE 2 FULL PIPELINE COMPLETE ==="
