#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "=== E2d: MRI 2.5D transfer learning (ResNet18) ==="
python 19_train_transfer2d.py --modality mri --epochs 20 --batch-size 16
echo "=== E3d: PET 2.5D transfer learning (ResNet18) ==="
python 19_train_transfer2d.py --modality pet --epochs 20 --batch-size 16
echo "=== TRANSFER2D RUNS COMPLETE ==="
