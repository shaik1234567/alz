#!/bin/bash
# Follow-up run: the novelty-strengthening experiment using CSF+DTI-enriched
# clinical features fused with MRI+PET (E5b), then re-evaluated against the
# neuropathology gold standard (E6b) to see whether enrichment also improves
# agreement with autopsy-confirmed pathology, not just clinical-label accuracy.
set -e
cd "$(dirname "$0")"

echo "=== E5b: MRI+PET+Enriched-Clinical (CSF+DTI) fusion ==="
python 05_train.py --exp-name e5b_trimodal_enriched --modalities mri,pet,clinical --enriched-clinical --epochs 40 --batch-size 4

echo "=== E6b: Neuropathology calibration eval, enriched model ==="
python 07_eval_e6_neuropath.py --exp-name e5b_trimodal_enriched --modalities mri,pet,clinical --enriched-clinical

echo "=== ALL ENRICHED EXPERIMENTS COMPLETE ==="
