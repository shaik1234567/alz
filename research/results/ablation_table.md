# Ablation results (E1-E5)

| # | Approach | Test N | Accuracy | Macro F1 | Status |
|---|---|---|---|---|---|
| E1 | Clinical/cognitive only (XGBoost) [Phase 2, single-split] | 256 | 0.891 | 0.866 | done |
| E1b | Clinical + CSF + DTI (XGBoost, enriched) [Phase 2, single-split] | 256 | 0.887 | 0.861 | done |
| E2 | MRI only (3D CNN, unregistered) [Phase 1] | 48 | 0.333 | 0.305 | done |
| E2b | MRI only (radiomic + XGBoost) [Phase 1] | 48 | 0.375 | 0.346 | done |
| E2c | MRI only (3D CNN, affine-registered) [Phase 1] | 48 | 0.375 | 0.317 | done |
| E2d | MRI only (2.5D ResNet18 transfer learning) [Phase 2] | 179 | 0.453 | 0.363 | done |
| E3 | Amyloid PET only (3D CNN) [Phase 1] | 41 | 0.610 | 0.608 | done |
| E3b | Amyloid PET only (radiomic + XGBoost) [Phase 1] | 41 | 0.317 | 0.323 | done |
| E3d | Amyloid PET only (2.5D ResNet18 transfer learning) [Phase 2] | 233 | 0.498 | 0.442 | done |
| E4 | MRI + PET fusion [Phase 1] | 41 | 0.610 | 0.602 | done |
| E4-P2 | MRI + PET fusion [Phase 2] | 156 | 0.474 | 0.401 | done |
| E5 | MRI + PET + Clinical (tri-modal fusion) [Phase 1] | 41 | 0.854 | 0.860 | done |
| E5b | MRI + PET + Enriched-Clinical (tri-modal fusion) [Phase 1] | 41 | 0.829 | 0.833 | done |
| E5-P2 | MRI + PET + Clinical (tri-modal fusion) [Phase 2] | 156 | 0.917 | 0.898 | done |

## E6: neuropathology calibration (novel contribution)


### vs. MRI+PET+Clinical (E5) [Phase 1]

- Holdout subjects (never trained on): 64
- Agreement with **clinical diagnosis** (what the model was trained to predict): acc=0.781, macro F1=0.787
- Agreement with **autopsy-confirmed neuropathology** (gold standard, 64 subjects): acc=0.516, macro F1=0.480
- Spearman correlation, model's AD-probability vs. continuous Braak stage: rho=0.445 (p=0.000)

> Comparing vs_clinical_dx to vs_neuropathology_gold_standard on the SAME held-out subjects directly quantifies clinical-label noise: a gap between the two numbers is the novel contribution's headline finding.

### vs. MRI+PET+Enriched-Clinical (E5b) [Phase 1]

- Holdout subjects (never trained on): 64
- Agreement with **clinical diagnosis** (what the model was trained to predict): acc=0.766, macro F1=0.767
- Agreement with **autopsy-confirmed neuropathology** (gold standard, 64 subjects): acc=0.375, macro F1=0.344
- Spearman correlation, model's AD-probability vs. continuous Braak stage: rho=0.457 (p=0.000)

> Comparing vs_clinical_dx to vs_neuropathology_gold_standard on the SAME held-out subjects directly quantifies clinical-label noise: a gap between the two numbers is the novel contribution's headline finding.

### vs. MRI+PET+Clinical (E5) [Phase 2]

- Holdout subjects (never trained on): 64
- Agreement with **clinical diagnosis** (what the model was trained to predict): acc=0.875, macro F1=0.872
- Agreement with **autopsy-confirmed neuropathology** (gold standard, 64 subjects): acc=0.391, macro F1=0.377
- Spearman correlation, model's AD-probability vs. continuous Braak stage: rho=0.439 (p=0.000)

> Comparing vs_clinical_dx to vs_neuropathology_gold_standard on the SAME held-out subjects directly quantifies clinical-label noise: a gap between the two numbers is the novel contribution's headline finding.