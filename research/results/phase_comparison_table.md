# Phase 1 vs Phase 2: 5-fold CV comparison

Same pipeline, same fixed 64-subject neuropathology holdout. Only the training pool size changes (181 -> 689 for E5; ~253 -> ~1,412 for E1/E1b; ~254->1113 for E3).

| Experiment | Phase 1 CV (n=381 pool) | Phase 2 CV (n=1,777 pool) |
|---|---|---|
| E1 clinical | 91.1%+/-3.4% / 0.912+/-0.035 | 92.6%+/-0.7% / 0.905+/-0.007 |
| E1b enriched | 92.1%+/-2.8% / 0.923+/-0.029 | 92.5%+/-1.1% / 0.905+/-0.008 |
| E3 PET | 48.3%+/-2.4% / 0.448+/-0.042 | 52.0%+/-3.9% / 0.464+/-0.061 |
| E5 tri-modal | 79.9%+/-4.0% / 0.792+/-0.043 | 91.7%+/-1.0% / 0.902+/-0.023 |

## E6: neuropathology calibration, per-fold, same fixed 64-subject holdout

| | Phase 1 CV | Phase 2 CV |
|---|---|---|
| vs. clinical diagnosis | 77.5%+/-6.1% | 90.9%+/-1.5% |
| vs. neuropathology gold standard | 54.4%+/-5.7% | 38.8%+/-1.2% |
| **Gap** | **23.1 pts** | **52.2 pts** |

Gap widened by 29.1 points (a 126% relative increase) as training pool grew 3.6x, with CV std on both accuracy metrics shrinking substantially at the larger scale.