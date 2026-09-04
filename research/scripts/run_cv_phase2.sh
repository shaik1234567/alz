#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "=== E1 clinical 5-fold CV (full cohort) ==="
python 14_train_e1_cv.py

echo "=== E1b enriched 5-fold CV (full cohort) ==="
python 14_train_e1_cv.py --enriched

echo "=== E3 PET 5-fold CV (full cohort) ==="
python 13_train_cv.py --exp-name e3_pet_phase2_cv --modalities pet --epochs 40 --batch-size 8

echo "=== E5 tri-modal 5-fold CV (full cohort, + E6 holdout eval per fold) ==="
python 13_train_cv.py --exp-name e5_trimodal_phase2_cv --modalities mri,pet,clinical --epochs 40 --batch-size 8 --run-e6

echo "=== PHASE 2 CV COMPLETE ==="
