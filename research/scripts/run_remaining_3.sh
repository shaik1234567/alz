#!/bin/bash
# Tests whether affine registration (11_register_mri.py) fixes the near-chance
# MRI result from E2, confirming or refuting the registration-bottleneck
# hypothesis documented in research/paper/related_work.md.
set -e
cd "$(dirname "$0")"

echo "=== E2c: MRI-only 3D CNN, registered volumes ==="
python 05_train.py --exp-name e2c_mri_registered --modalities mri --manifest final_manifest_registered.csv --epochs 40 --batch-size 4

echo "=== E2c COMPLETE ==="
