#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "=== E3 PET 5-fold CV ==="
python 13_train_cv.py --exp-name e3_pet_cv --modalities pet --epochs 40 --batch-size 4

echo "=== E5 tri-modal 5-fold CV (+ E6 holdout eval per fold) ==="
python 13_train_cv.py --exp-name e5_trimodal_cv --modalities mri,pet,clinical --epochs 40 --batch-size 4 --run-e6

echo "=== CV RUNS COMPLETE ==="
