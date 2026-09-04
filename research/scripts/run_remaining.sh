#!/bin/bash
# Chained overnight run: rebuild manifest with finished PET, then E3->E4->E5->E6
# sequentially (not in parallel) to avoid CPU contention on this CPU-only box.
set -e
cd "$(dirname "$0")"

echo "=== Rebuilding manifest (PET conversion complete) ==="
python 03_preprocess_images.py --skip-mri --skip-pet

echo "=== E3: PET-only ==="
python 05_train.py --exp-name e3_pet --modalities pet --epochs 40 --batch-size 4

echo "=== E4: MRI+PET fusion ==="
python 05_train.py --exp-name e4_mri_pet --modalities mri,pet --epochs 40 --batch-size 4

echo "=== E5: MRI+PET+Clinical tri-modal fusion ==="
python 05_train.py --exp-name e5_trimodal --modalities mri,pet,clinical --epochs 40 --batch-size 4

echo "=== E6: Neuropathology calibration evaluation ==="
python 07_eval_e6_neuropath.py

echo "=== ALL EXPERIMENTS COMPLETE ==="
