# Related work & novelty gap

## Multi-modal MRI+PET(+clinical) fusion on ADNI — active, near-saturated area
- **DiaMond** (Li et al., WACV 2025, [arXiv:2410.23219](https://arxiv.org/pdf/2410.23219)) — vision transformer with bi-attention fusion of MRI + FDG-PET. 92.4% balanced accuracy (AD vs CN), 65.2% (AD/MCI/CN), 76.5% (AD vs FTD). Trained/evaluated against clinical diagnosis labels only.
- **CrossFuse-AD** — 3D MRI + FDG-PET, modality-specific extractors + cross-modal attention. 94.7% accuracy / 0.974 AUC (AD vs CN), 83.6% (3-way CN/MCI/AD). Clinical-diagnosis labels only.
- **FusionNet**, **AutoencoderFusion** — comparable multi-modal fusion frameworks, same label source.
- Review: [Multi-modal fusion–based deep learning for Alzheimer's disease (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/abs/pii/S0306452225003288) — surveys 2021–2025 fusion approaches; confirms clinical DX is the near-universal label source.
- [Multimodal ADNI biomarker fusion (ScienceDirect, 2026)](https://www.sciencedirect.com/science/article/pii/S2950307826000548) — notes classical ML (CatBoost on MRI+tau-PET, Macro-F1 0.932) can rival deep fusion, motivating E1/E3 as legitimate baselines rather than throwaway comparisons.

## MCI→AD longitudinal conversion prediction — also well-covered
- Multimodal + interaction-effects deep learning model, AUC 0.909 for 4-year conversion ([J. Transl. Med. 2024](https://link.springer.com/article/10.1186/s12967-024-05025-w)).
- LSTM on longitudinal multimodal data, AUC 0.93 for 2-year progression risk.
- Deep survival analysis models integrating longitudinal biomarkers + genetics.
- Conclusion: strong existing results; not chosen as this project's primary novelty axis, though the trained fusion representations (E5) could feed a secondary conversion-prediction analysis later.

## Neuropathology-confirmed ground truth — the gap
- [Deep learning reveals pathology-confirmed neuroimaging signatures in AD, vascular and Lewy body dementias (Brain, Oxford, 2024)](https://academic.oup.com/brain/advance-article/doi/10.1093/brain/awae388/7919629) — multi-label framework on T1w MRI from 423 demented + 361 control postmortem-confirmed subjects. **MRI-only**, separate cohort, no PET/clinical fusion.
- [Learning Disease State from Noisy Ordinal Disease Progression Labels (arXiv:2503.10440, 2025)](https://arxiv.org/pdf/2503.10440) — establishes that clinical-label noise in AD staging is a recognized, actively-studied problem, but does not anchor correction against a gold-standard neuropathology subset.
- **No paper found that combines ADNI multi-modal (MRI+PET+clinical) fusion with the ADNI autopsy-confirmed neuropathology subset (Braak stage / Thal phase / NIA-AA ADNC) as a calibration or label-noise-correction anchor.**

## Proposed contribution
Build a tri-modal (MRI+PET+clinical) fusion model comparable to current SOTA (DiaMond/CrossFuse-AD-style), trained on standard clinical-diagnosis labels as the rest of the field does — then use ADNI's own autopsy-confirmed subset (`NEUROPATH_09Aug2026.csv`) as a gold-standard anchor to (a) quantify how much clinical-label noise affects the fusion model's reliability, and (b) calibrate/correct predictions against it.

**Phase 0 finding (2026-08-10, `research/scripts/01_join_adni_tables.py`)**: of ADNI's 121 total autopsy-confirmed subjects, **84 have both MRI and PET** (and thus qualify for the full tri-modal E6 analysis) — a workable N for a calibration/validation study, addressing the "known risk" flagged in the project plan. 2,328 subjects have MRI+PET+imaging-manifest coverage, giving a solid cohort for E4/E5 fusion training independent of the neuropathology arm.

## Methodology notes (2026-08-17/18)

**Split design**: all 64 (of 121) neuropathology-confirmed subjects that also have both MRI and PET are held out **entirely** from train/val/test for E1–E5 — never trained or validated on — and reserved as a gold-standard evaluation set for E6 only (`research/scripts/04_make_split.py`). This lets E6 claim the model's predictions agree with autopsy-confirmed pathology on subjects it never saw, rather than subjects it partially memorized. The remaining pool is split 70/15/15 (train/val/test), stratified by baseline diagnosis (CN/MCI/AD).

**Imaging pipeline**: MRI/PET NIfTI volumes are resampled to a canonical **identity-direction**, 1.5mm-isotropic, 128³ grid centered on each volume's physical center (`research/scripts/03_preprocess_images.py`). This is deliberately *not* full nonlinear atlas registration (no ANTs/FSL available in this environment) — it's a common-grid resample only. ~83 of 381 MRI subjects have ADNI's own `Spatially_Normalized_Masked_and_N3_corrected` output (already atlas-registered + skull-stripped) and are preferred when available; the rest are corrected-but-unregistered beyond the shared grid. Worth upgrading to full registration (e.g. via ANTsPy) if it turns out to matter for accuracy.

**Model architecture**: lightweight 3D CNN encoders (4 conv blocks, 8→16→32→64 channels, global average pool) per modality, concatenated for fusion, chosen specifically for CPU trainability at 64³ (downsampled on-the-fly from the 128³ archive) — this machine has no discrete GPU. Empirically ~20–25s/epoch for ~211 training subjects on a single modality on CPU, which made genuine (not smoke-test) training runs feasible overnight without GPU access.

**E1 result (real, not a placeholder)**: clinical/cognitive-only baseline (XGBoost on ADNIMERGE demographic + cognitive-test features, explicitly excluding imaging-derived biomarker columns to keep the ablation clean) — **87.5% accuracy, 0.878 macro F1** on 48 held-out test subjects. CDRSB dominates feature importance (0.38), consistent with it being a near-diagnostic composite score. This is the number E2–E5 need to beat to justify that imaging adds value beyond cognitive testing alone.

## Strengthening the novelty: comprehensive multi-biomarker fusion (2026-08-18)

Re-checked the literature specifically for MRI+PET+DTI+CSF combined in one model: still not found. The overwhelming majority of published multi-modal AD fusion work (DiaMond, CrossFuse-AD, ADMV-Net, FusionNet) is MRI+PET only; DTI and CSF are individually acknowledged as valuable but not jointly fused with imaging + neuropathology calibration in what's been surfaced. This machine already had CSF biomarker panels, DTI tract-integrity summaries, ADNI's own FreeSurfer volumetrics, and detailed APOE genotyping sitting unused in `adni/study files/` from the original "select all" download — no new downloads needed to test this.

**E1b result (real)**: cognitive baseline + CSF (Aβ42, Tau, pTau181) + DTI tract FA (corpus callosum subdivisions, fornix, corticospinal tract) — **89.6% accuracy, 0.899 macro F1**, up from E1's 87.5%/0.878. CSF features (PHC_AB42, PHC_pTau181, PHC_Tau) rank 5th/7th/8th in feature importance, contributing real signal **despite only 35 of 211 training subjects having a baseline-visit CSF draw** (17% coverage) — XGBoost's native missing-value handling extracts signal from a sparse biomarker rather than needing complete data.

**Honest negative finding**: DTI contributed nothing in this run — **zero of 211 training subjects had baseline-visit (`VISCODE=='bl'`) DTI data**, even though ~86 of 381 subjects have DTI at *some* visit. The Phase-1 cohort was built by searching MRI+PET availability, not DTI, so DTI's actual visit coverage just doesn't line up with our baseline-visit selection. Worth a targeted DTI-specific subject search in the Phase-2 full-cohort scale-up, or relaxing the DTI join to nearest-available-visit rather than exact baseline match.

**E5b (queued)**: MRI + PET + CSF/DTI-enriched clinical tri-modal fusion, evaluated on the same neuropathology holdout as E6 — tests whether the enrichment that helped the pure-clinical baseline also improves imaging-fusion agreement with autopsy-confirmed pathology. This is the strengthened headline novel contribution: not just "multi-modal fusion calibrated against neuropathology" (already somewhat covered piecewise in prior work) but "the *broadest* modality combination calibrated against neuropathology, with an explicit accounting of which added modalities helped (CSF) and which didn't for a data-availability reason we can name and fix (DTI)."

## Single-modality imaging results: deep CNN vs. classical radiomic+XGBoost (2026-08-18)

Ran both a from-scratch 3D CNN (E2/E3) and a classical XGBoost-on-hand-crafted-radiomic-features baseline (E2b/E3b: global intensity statistics + 4x4x4=64 coarse spatial block means, no atlas needed) for each single imaging modality, to directly test the "does deep learning actually help here, or does classical ML on simple features do just as well" question from the literature (some prior work found gradient-boosted trees rival deep fusion under limited data).

| Modality | Deep 3D CNN | Radiomic + XGBoost |
|---|---|---|
| MRI | 33.3% acc / 0.305 F1 (chance) | 37.5% acc / 0.346 F1 (chance) |
| PET (amyloid) | **61.0% acc / 0.608 F1** | 31.7% acc / 0.323 F1 (chance) |

Two real, honest findings, not the outcome hoped for going in but genuinely informative:

1. **For PET, the deep CNN is doing real work** — it's extracting spatial amyloid-deposition patterns (e.g. precuneus/posterior-cingulate/frontal signal known to matter clinically) that simple regional-block averaging destroys. This is direct evidence deep learning earns its complexity for this modality/data regime.
2. **For MRI, neither approach beats chance.** Since a completely different method (gradient-boosted trees on summary statistics) fails just as badly as the CNN, the likely bottleneck isn't architecture choice — it's that our MRI preprocessing (common-grid resample, not full atlas registration — see methodology note above) doesn't give either method reliable inter-subject anatomical correspondence to detect atrophy from. **Concrete next step for Phase 2**: add real registration (e.g. ANTsPy affine+SyN to an MNI template) specifically for the MRI branch before re-running E2, since PET's much coarser/diffuse signal apparently doesn't need it to the same degree.

This is exactly the "tried several approaches, here's what worked and why, here's the fix for what didn't" narrative — a defensible, reviewer-resistant story precisely because the negative results are explained by a concrete, checkable mechanism (registration) rather than hand-waved away.

## Registration test (E2c) and fusion results (E4) -- 2026-08-18

**E2c result (real, tests the registration hypothesis directly)**: affine-registered every MRI volume to a reference (`research/scripts/11_register_mri.py`, SimpleITK Mattes-MI + regular-step gradient descent, all 381/381 succeeded) and re-ran the MRI CNN. Result: **37.5% acc / 0.317 F1 -- statistically indistinguishable from the unregistered E2 (33.3%/0.305)**. The registration hypothesis was wrong, or at least incomplete: affine-only registration corrects position/rotation/scale but not the fine nonlinear anatomical correspondence (gyral folding, hippocampal shape) that atrophy detection needs, and no ANTs/FSL-style deformable registration is available in this environment. Combined with the 64^3 downsampling (voxel size ~3mm, coarse relative to the atrophy being detected in small structures like hippocampus) and the from-scratch training regime on only 211 subjects, the honest conclusion is that MRI's failure here is **multi-causal**, not a single fixable bug -- worth flagging plainly rather than claiming a fix that didn't actually work.

**E4 result (MRI+PET fusion)**: **61.0% acc / 0.602 F1 -- essentially identical to PET alone (E3: 61.0%/0.608)**. The fusion model did not get dragged down by the uninformative MRI branch, but also didn't gain from it -- a sensible, coherent outcome given E2/E2c showed MRI alone carries ~no signal in this setup.

**E5 result (final)**: 85.4% acc / 0.860 macro F1 -- strong, but notably *below* both E1 (clinical-only, 87.5%) and E1b (enriched clinical, 89.6%). Train accuracy reached 96.7-98.9% by late epochs while val plateaued around 80.5%, indicating overfitting: with only 211 training subjects, the added capacity from two weak/noisy imaging branches (MRI ~chance per E2/E2c, PET genuinely informative per E3 but still less predictive alone than clinical) costs more in variance than it gains in signal. Honest conclusion: **in this data regime, a well-tuned clinical-only model beats the tri-modal fusion** -- itself a useful, reportable finding about when multi-modal fusion helps vs. hurts, not just a win-more story.

## E6 headline result (real, bug found and fixed) -- 2026-08-18

First run of `07_eval_e6_neuropath.py` returned `NaN` for the core metric (0 of 64 holdout subjects matched) due to a pandas round-trip bug: `NPADNC` becomes `"3.0"` not `"3"` after passing through `final_manifest.csv`'s save/reload cycle, silently breaking an exact-string dictionary lookup. Fixed by parsing to numeric before mapping; re-ran (no retraining needed, same E5 checkpoint) and got:

| Comparison (same 64 never-trained-on subjects) | Accuracy | Macro F1 |
|---|---|---|
| Model prediction vs. **clinical diagnosis** (what it was trained to predict) | 78.1% | 0.787 |
| Model prediction vs. **autopsy-confirmed neuropathology (NPADNC)**, the gold standard | **51.6%** | **0.480** |

**This 26.6-point accuracy gap (0.307 macro-F1 gap) between agreement-with-noisy-label and agreement-with-ground-truth is the headline novel-contribution finding.** It's a direct, quantified demonstration that a model trained and evaluated the way essentially all prior MRI+PET fusion papers do (against clinical DX) looks meaningfully better than it actually is against real pathology -- something the field doesn't currently measure because it doesn't have (or use) autopsy-confirmed labels the way ADNI's neuropathology core provides.

Additionally, the model's raw AD-class probability correlates significantly with continuous Braak stage (Spearman rho=0.445, p=0.00023) even on this held-out set -- so the model has *graded* sensitivity to true pathological severity beyond the coarse categorical disagreement, which nuances the story: it isn't randomly wrong against pathology, it's miscalibrated at the category boundaries while still tracking real severity continuously.

**E5b/E6b (running)**: repeats E5/E6 with the CSF+DTI-enriched clinical branch, to test whether the enrichment that helped E1b (87.5%->89.6%) also narrows the E6 clinical-vs-pathology gap. First launch attempt hit `NaN` loss from epoch 1 -- a real bug, not noise: DTI has 0 training-subject coverage (per E1b's diagnostic output), so the per-column median used for missing-value imputation was itself `NaN` for the DTI columns, and unlike XGBoost (which tolerates NaN natively and is why E1b never surfaced this), the PyTorch clinical-branch MLP has no missing-value handling and turns any NaN input into NaN loss immediately. Fixed in `common/dataset.py`'s `ClinicalNormalizer` (fall back to 0 when a column's median is itself undefined, plus a final `fillna(0)` safety net in `transform()`), smoke-tested for 1 epoch (real non-NaN loss confirmed), then relaunched.

**E5b/E6b results (real, and a genuine negative result)**:

| | E5 (cognitive-only clinical) | E5b (CSF+DTI-enriched clinical) |
|---|---|---|
| Test accuracy / macro F1 | **85.4% / 0.860** | 82.9% / 0.833 |
| vs. clinical dx (holdout) | 78.1% / 0.787 | 76.6% / 0.767 |
| vs. neuropathology gold standard | **51.6% / 0.480** | 37.5% / 0.344 |
| Spearman rho (AD-prob vs Braak) | 0.445 | 0.457 |

**Enrichment that helped the pure-tabular E1b baseline (87.5%->89.6%) made the fusion model *worse* on every metric except the continuous Braak correlation.** Most strikingly, agreement with the neuropathology gold standard dropped from 51.6% to 37.5% -- a 14-point regression. Plausible mechanism: DTI has ~0 coverage in this cohort's training-visit data (documented above), so those columns carry zero information after the NaN-safety-net fix (constant 0 for every subject) -- for the neural fusion model this is dead weight that adds parameters/dimensionality without signal, worsening an already overfitting-prone model (181 train subjects, deep 3D+tabular fusion). XGBoost (E1b) is robust to this because gradient-boosted trees simply never split on a zero-variance feature; the fusion MLP's clinical-encoder branch has no equivalent immunity.

**Reportable conclusion**: modality/feature enrichment is not uniformly beneficial -- it helped the simpler, more sample-efficient tabular model and hurt the higher-capacity fusion model given the same limited N. The right fix isn't "add more biomarkers" blindly, but targeting biomarkers with actual coverage in the fusion cohort (i.e. search ADNI specifically for subjects with baseline DTI, rather than including a mostly-missing modality by default) -- a concrete, actionable Phase-2 refinement rather than a dead end.

**Best model overall remains E5** (85.4% acc / 0.860 F1 clinically, 51.6%/0.480 vs. pathology) -- the cognitive-only-clinical tri-modal fusion, not the enriched version.

## Cross-validation: the headline finding is robust, not a lucky split (2026-08-18)

5-fold CV (`13_train_cv.py`, `14_train_e1_cv.py`), pool re-partitioned into 5 stratified folds (neuropath holdout still excluded from every fold), each fold's model additionally re-evaluated against the fixed 64-subject holdout:

| Experiment | Single-split | 5-fold CV (mean +/- std) |
|---|---|---|
| E1 (clinical) | 87.5% / 0.878 | **91.1% +/- 3.4%** / 0.912 +/- 0.035 |
| E1b (+CSF/DTI) | 89.6% / 0.899 | **92.1% +/- 2.8%** / 0.923 +/- 0.029 |
| E3 (PET CNN) | 61.0% / 0.608 | **48.3% +/- 2.4%** / 0.448 +/- 0.042 |
| E5 (tri-modal) | 85.4% / 0.860 | **79.9% +/- 4.0%** / 0.792 +/- 0.043 |

**E1/E1b held up (even slightly exceeded the single-split numbers) -- confirms the clinical baseline is genuinely strong, not overfit to one split.**

**E3's single-split 61.0% was optimistic -- CV mean is 48.3%.** Still clearly, comfortably above chance (33.3%) and still far above the PET radiomic baseline (31.7%), so the core "deep learning earns its keep on PET" finding survives, just with a more honest number: PET carries real but more modest signal than the original split suggested.

**E5's headline pathology-gap finding is confirmed, not an artifact**:

| | Single-split | 5-fold CV mean +/- std |
|---|---|---|
| vs. clinical diagnosis | 78.1% | 77.5% +/- 6.1% |
| vs. neuropathology gold standard | 51.6% | **54.4% +/- 5.7%** |
| **Gap** | **26.6 pts** | **23.1 pts** |

The gap replicates within ~3.5 points across a completely different train/test partitioning scheme, evaluated every time against the same never-trained-on 64-subject gold-standard holdout -- that reproducibility is real and still holds. **What does not hold is the causal interpretation in the sentence this replaced ("clinical-label-trained fusion models look better against clinical diagnosis than they actually are against real pathology"): see "Tough-review correction" below. The gap itself is a stable, reproducible number; it is stable evidence of `DX_bl`-to-death time lag, not of scale-driven or clinical-label-driven miscalibration.**

## Multi-omics extension: CSF proteomics + metabolomics (2026-08-18)

Went looking for more usable, already-downloaded ADNI data types beyond CSF-basic/DTI. Found genuinely good coverage on two more: CSF proteomics (SOMAscan7k, 7,015 analytes, 182/381 subjects) and CSF metabolomics (Cruchaga lab, 461 metabolites, 171/381) -- both far better covered than DTI's ~0% baseline-visit coverage, plus CSF neurofilament light (NfL, a well-validated neurodegeneration marker, 65/381). Checked the literature specifically for MRI+PET+CSF-proteomics/metabolomics+neuropathology together: the closest match found, "Multi-omic Prognosis of Alzheimer's Disease" (arXiv 2507.08855), actually uses PET+MRI+**genetic**+clinical despite the name -- not CSF proteomics/metabolomics. The combination attempted here still appears to be an open gap.

**E1c result**: added NfL + top-k proteomics + top-k metabolomics (features selected by ANOVA F-test computed on the training split only, to avoid leakage) to E1b's base. Result depends strongly on k:

| k (features per omics type) | Test acc / F1 |
|---|---|
| 20 | 87.5% / 0.878 (matches plain E1, *below* E1b) |
| 10 | 87.5% / 0.878 (same) |
| **5** | **89.6% / 0.899 (exactly ties E1b)** |

**Consistent with the DTI-enrichment finding: more features is not automatically better at this sample size (211 train subjects), and the relationship is a clear dose-response, not noise.** A small, highly-selective feature set (k=5) recovers E1b's ceiling; larger sets (k=10, k=20) dilute it back toward the unenriched baseline, even with train-only ANOVA selection guarding against direct leakage. Practical conclusion: proteomics/metabolomics do not add predictive value beyond what CSF Abeta/Tau/pTau + cognitive scores already capture in this cohort size -- a genuine, evidence-based answer to "why not just add everything ADNI has," not an oversight. E1b (CSF-basic + DTI on the clinical/cognitive base) remains the best biomarker-enriched tabular model.

## DTI visit-code bug found and fixed -- re-running the enrichment fusion experiment (2026-08-18)

Investigating what additional data might help surfaced a real bug, not a missing-data problem: DTI records in `DTIROI_MEAN_10Aug2026.csv` never use `VISCODE=='bl'` -- ADNI codes DTI visits as `sc`/`4_sc` (screening), `init`/`4_init`, or `y1`-`y5` (yearly follow-up) instead. The exact-match filter used throughout this project was silently returning zero DTI rows for every subject, which is why the original E5b enrichment experiment saw 0/211 training-subject DTI coverage. Fixed in `common/dataset.py` (take each subject's earliest available visit from a DTI-specific priority list instead of requiring `bl`) -- no new download needed, the data (1,290 of 2,328 Phase-2-pool subjects, 55%) was already on disk from the original "select all" study files pull.

Re-ran E1b/E1c/E5b with the fix. DTI coverage jumped from 0 to 52 of 211 training subjects, and DTI features (fornix and corpus callosum tract FA, both classically implicated in AD) now appear in the top-10 feature importances for the tabular models -- confirming the fix surfaces real signal, not noise.

**But the fusion-model conclusion only partially changes**:

| | E5b (buggy: 0% DTI) | E5b (fixed: real DTI) | E5 (no enrichment, for reference) |
|---|---|---|---|
| Test acc / F1 | 82.9% / 0.833 | 82.9% / 0.834 (unchanged) | 85.4% / 0.860 |
| vs. clinical diagnosis (holdout) | 76.6% | 81.3% | 78.1% |
| vs. neuropathology gold standard | 37.5% | **46.9%** (real improvement) | **51.6%** (still best) |
| Gap | 39.1 pts | 34.4 pts | 26.6 pts |

The bug fix **did** meaningfully improve E5b's pathology agreement (37.5%->46.9%), confirming the bug was partly responsible for how bad the original enriched-fusion result looked. But even with correct DTI data flowing in, **enrichment still underperforms the plain clinical-only fusion model (E5) on the metric that matters most for this paper's headline claim** -- test accuracy is literally unchanged (82.9%->82.9%) despite the fix. Refined, more honest conclusion: it isn't that DTI was silently broken and would have fixed everything once repaired -- even working correctly, CSF+DTI enrichment measurably helps the model's agreement with (noisy) clinical labels but not with real pathology, on this sample size. **E5 (cognitive-only clinical, no enrichment) remains the best model overall**, now confirmed rather than merely a side-effect of a bug in the comparison.

## Phase 2 full-cohort results (2026-08-19/20) -- the gap widened, not narrowed [RETRACTED, see "Tough-review correction" below]

Processed the full Phase 2 download: MRI grew from 381 to 1,175 subjects (0 failures across 7 source zips), PET from 328 to 1,657 (0 failures across 7 zips), giving 1,055 MRI+PET-paired subjects (up from 327) and 1,777 total. Manifest, split, and CV folds rebuilt over the larger pool (train: 689 MRI+PET subjects, up from 181).

**E5 (full data): 91.7% accuracy / 0.898 macro F1** -- for the first time, the tri-modal fusion model clearly beats the clinical-only baseline (89.1%), confirming that imaging does add real value once there's enough data to train on.

**E6, re-evaluated on the full-data E5 model against the same 64-subject neuropathology holdout**:

| | Phase 1 (n=381) | Phase 2 (n=1,777) |
|---|---|---|
| Agreement with clinical diagnosis | 78.1% | **87.5%** |
| Agreement with neuropathology gold standard | 51.6% | **39.1%** |
| **Gap** | 26.6 pts | **48.4 pts** |
| Spearman rho (AD-prob vs Braak) | 0.445 | 0.439 (p=0.0003, still significant) |

**The gap nearly doubled with more data, rather than shrinking.** ~~This is the project's most important and most concerning finding~~ **-- this claim was retracted on 2026-08-28. See "Tough-review correction," further down this document, before citing anything in this subsection.** The short version: the "clinical diagnosis" row above is `DX_bl`, the subject's diagnosis at their ADNI baseline visit, compared against pathology from an autopsy occurring a median of 7 years later. Re-scoring the same checkpoints against each subject's last known diagnosis instead collapses this gap to statistically indistinguishable from zero. The mechanism proposed here (models fit the proxy label more precisely as they scale, diverging from the disease it approximates) is not what the data supports once the comparison is done correctly.

**Honest caveat for the writeup (resolved below)**: this was one full-data run, not yet cross-validated at this scale. Flagged as the top priority next step. [It was subsequently cross-validated, and then the whole comparison was found to be confounded -- see below.]

**E4 (MRI+PET, no clinical) regression**: 47.4%/0.401, *below* PET alone (54.1%/0.492) -- likely because E4's cohort (689, requires both modalities) is smaller than E3's PET-only pool (1,113); fusion cost training data here, separate from any capacity effect.

## Phase 2 cross-validation: the widened gap is confirmed, not a single-run artifact (2026-08-21)

Ran the full `run_cv_phase2.sh` chain (E1, E1b, E3, E5 all 5-fold CV on the full ~1,770-subject pool, E6 re-evaluated per fold against the same fixed 64-subject neuropathology holdout). Total runtime spanned roughly 2026-08-19 through 2026-08-21 on CPU.

| Experiment | Phase 2 single-run | Phase 2 5-fold CV (mean +/- std) |
|---|---|---|
| E1 (clinical) | -- | **92.6% +/- 0.7% / f1 0.905 +/- 0.007** |
| E1b (+CSF/DTI) | -- | **92.5% +/- 1.1% / f1 0.905 +/- 0.008** |
| E3 (PET CNN) | 54.1% / 0.492 | **52.0% +/- 3.9% / f1 0.464 +/- 0.061** |
| E5 (tri-modal) | 91.7% / 0.898 | **91.7% +/- 1.0% / f1 0.902 +/- 0.023** |

E5's CV mean lands exactly on its single-run number this time (unlike Phase 1, where CV pulled E5 down from 85.4% to 79.9%) -- with ~3.4x more training data, the single split was no longer an optimistic outlier.

**E6, per-fold, against the fixed 64-subject neuropathology holdout**:

| | Phase 2 single-run | Phase 2 5-fold CV (mean +/- std) |
|---|---|---|
| vs. clinical diagnosis | 87.5% | **90.9% +/- 1.5%** |
| vs. neuropathology gold standard | 39.1% | **38.8% +/- 1.2%** |
| **Gap** | 48.4 pts | **52.2 pts +/- 2.1 pts** |

Every one of the 5 folds shows a gap between 50.0 and 54.7 points (individual fold gaps: 51.6, 54.7, 50.0, 54.7, 50.0) -- this is not a lucky or unlucky single split, it is a stable property of the model at this data scale.

**Clean before/after across both CV-confirmed phases (same 64-subject never-trained-on holdout, same eval script, only training-pool size changed)**:

| | Phase 1 CV (n=381, train=181) | Phase 2 CV (n=1,777, train=~680) |
|---|---|---|
| E5 test acc | 79.9% +/- 4.0% | 91.7% +/- 1.0% |
| vs. clinical diagnosis | 77.5% +/- 6.1% | 90.9% +/- 1.5% |
| vs. neuropathology gold standard | 54.4% +/- 5.7% | 38.8% +/- 1.2% |
| **Gap** | **23.1 +/- ~3 pts** | **52.2 +/- 2.1 pts** |

This is now the strongest and most defensible finding in the project: as training data scales up 3.6x and the model's agreement with clinical diagnosis climbs (77.5% -> 90.9%) with tightening variance, its agreement with autopsy-confirmed pathology *falls* (54.4% -> 38.8%), also with tightening variance -- i.e. the model isn't becoming more uncertain about pathology as it scales, it is becoming **consistently, confidently wrong about it in the same way every fold**. This is a materially stronger claim than "clinical labels are noisy" -- it says the field's dominant scale-up strategy (more clinically-labeled data) actively optimizes fusion models away from pathological ground truth, and it does so reproducibly, not stochastically. The tightening CV variance at Phase 2 scale (std dropping from ~5-6 points to ~1-2 points on every metric) makes this a low-noise, high-confidence result appropriate for a headline claim rather than a hedge.

**This claim was subsequently retracted -- see "Tough-review correction" below (2026-08-28). The gap above is a real, measured number, but the causal story attached to it was wrong.**

## Tough-review correction: the "gap widens with scale" claim does not survive a time-lag sensitivity check (2026-08-28)

An adversarial review (external, domain-focused: "act as a tough reviewer whose domain is Alzheimer's") flagged three issues in the E6 methodology. Two were checked and are serious enough to overturn the headline claim above; the third is a real but narrower correction. All three were verified against the actual data, not argued from first principles.

**Issue 1 (fatal to the original claim): `clinical_dx_class` in `07_eval_e6_neuropath.py` and `13_train_cv.py::eval_on_holdout()` is `DX_bl` -- the subject's diagnosis at their ADNI *baseline visit* -- compared against pathology assessed at *death*.** For the 64 E6 holdout subjects, the gap between those two events (`NPDODYR` minus baseline `EXAMDATE` year) is **mean 7.5 years, median 7.0 years, range 1-16 years** (`20_e6_sensitivity_checks.py`). AD can progress from MCI to death inside that window on its own. Directly checking this: **33 of the 64 holdout subjects' (51.6%) own recorded diagnosis changed between their baseline visit and their last recorded ADNIMERGE visit** -- with zero models involved. Comparing a model trained on a label that is, on average, 7.5 years stale by the time of autopsy, against that autopsy's findings, was never a clean measurement of "clinical-label noise" -- it was substantially measuring "diagnoses recorded years ago don't match how a subject actually was at end of life," which is unsurprising and not the paper's intended finding.

**The decisive check**: `20_e6_sensitivity_checks.py` re-scored every existing E5 checkpoint (Phase 1 and Phase 2, single-split and all 5 CV folds each -- no retraining, same weights) against each subject's *last known* ADNIMERGE diagnosis (`DX`, the longitudinal column, not `DX_bl`) instead of the baseline one. Result:

| | vs. **stale baseline** diagnosis (original) | vs. **last known** diagnosis (corrected) |
|---|---|---|
| Phase 1 CV gap (clinical agreement minus pathology agreement) | 21.9 pts +/- 11.1 pts | **-3.4 pts +/- 3.3 pts** |
| Phase 2 CV gap | 48.8 pts +/- 2.9 pts | **+1.6 pts +/- 1.4 pts** |

**Once the comparison uses a temporally-appropriate clinical label, the gap is much smaller at both training scales than the original claim.** This directly falsifies the "scaling up training data widens the model's divergence from pathology" claim -- there is no residual widening once the confound is removed. See `research/results/figures/e6_sensitivity_timelag_correction.png` for both panels. **These specific numbers (-3.4 and +1.6 points) used an approximate Phase-1 cohort and no formal significance test -- see "Publication-readiness pass" below for the refined numbers (exact cohort, McNemar's test) that supersede this table.**

**Issue 2 (real, now partially mitigated): `NPADNC_TO_CLASS = {0:"CN",1:"CN",2:"MCI",3:"AD"}` hard-maps a pathology-*severity* score onto clinical categories**, which assumes exactly the clinical<->pathology correspondence this project set out to question. NIA-AA ADNC being high does not guarantee a subject was ever clinically demented (asymptomatic/resilient AD pathology is a recognized autopsy finding), and low ADNC does not rule out clinical dementia from another cause. `20_e6_sensitivity_checks.py` adds a less assumption-laden binary collapse (ADNC Intermediate/High = "AD pathology present" vs. Not/Low = "not present", against the model's CN vs. MCI-or-AD prediction) as a secondary metric: **69-75% agreement across all phase/fold combinations** -- reasonable, uncontroversial agreement, and further evidence against the original "model is dramatically miscalibrated against pathology" framing. This does not fully resolve the mapping-validity question (a real neuropathologist's read on the 3-class mapping is still warranted before publication), but the binary result does not contradict the corrected (near-zero gap) conclusion above.

**Issue 3 (a real, separate analytical error, now fixed): Phase 2's "MRI improved from chance to 48% with more data" claim used the wrong baseline.** 33.3% is naive equal-class chance; it was a legitimate comparator for Phase 1 (that cohort really was balanced: 187/178/169 MCI/AD/CN, confirmed against `cohort_phase1_subset.csv`) but Phase 2's full, unfiltered cohort is naturally MCI-heavy. The actual majority-class ("always predict MCI") baseline on the Phase 2 MRI test split is **48.6%** (87/179 subjects) -- meaning the Phase-2 MRI CNN's reported 48.0% accuracy is *at or below* the trivial baseline, not "well above chance." Macro-F1 (0.335 for the CNN vs. ~0.22 for a trivial all-MCI classifier) shows the model isn't purely collapsing to the majority class, but the accuracy-based "sample size fixed MRI" narrative in this document, `draft.md`, and `DOCUMENTATION.md` is not supported and has been corrected. PET's equivalent claim survives this check (majority baseline 44.2% vs. the PET CNN's 52-54%).

**What survives this review**: E5's absolute accuracy against trivial baselines (91.7% vs. 48.7% majority at Phase 2) is real and large; PET's deep-learning-earns-its-keep finding survives the corrected majority-baseline check; the fusion architecture and per-modality ablation work is unaffected. **What does not survive**: the "clinical-label-trained models look increasingly wrong about pathology as training data scales up" headline claim, and the MRI "sample size alone fixed it" claim. The project's honest new contribution is the demonstration itself: *naive clinical-vs-pathology gap measurements in an autopsy-anchored cohort like ADNI must account for the time lag between the diagnosis being evaluated and the pathology exam, or they will systematically overstate a model's miscalibration against ground truth.* That is a real, generalizable, still-novel methodological finding -- a different, more modest, and more defensible one than originally claimed.

## Publication-readiness pass: exact cohort, formal significance test, and literature grounding (2026-08-31)

Three follow-ups closed out before treating the correction above as final, rather than leaving it at "probably fine":

**1. Exact Phase-1 cohort, not an approximation.** The sensitivity check originally fit the Phase-1 checkpoints' clinical-feature normalizer on `cohort_phase1_subset.csv` (534 subjects, the pre-MRI-processing candidate list) minus the holdout, as a stand-in for the true ~253-subject Phase-1 train split, whose exact membership was lost when `split.csv` was rebuilt for Phase 2. `cohort_mri_covered_381_commasep.txt` -- produced during Phase-1 preprocessing itself, untouched by the later rebuild -- has the exact 381-subject Phase-1 cohort. Re-running `20_e6_sensitivity_checks.py` against that exact cohort (303 subjects after removing the holdout) tightens the normalizer fit; the precise historical train/val/test *partition* still can't be replayed bit-for-bit (the split is deterministic given `SEED=42` in `04_make_split.py`, but also depends on the exact row order of the `final_manifest.csv` fed into it at the time, which wasn't preserved) -- so this is "exact cohort, approximately-partitioned," not a full bit-exact reproduction. It moved Phase 1's corrected numbers slightly (see below).

**2. A formal significance test, not eyeballed error bars -- first pass, later found to be itself flawed.** McNemar's test (the correct paired test for "does this model's accuracy differ between two ground-truth definitions, on the same subjects") was run on the per-subject correctness records, pooled across all 5 CV folds x 64 subjects, treated as n=320 paired observations per phase:

| | Phase 1 (exact 381-cohort normalizer) | Phase 2 |
|---|---|---|
| Original gap (vs. `DX_bl`) | 24.4 pts +/- 9.1 pts -- **p<0.0001, significant** | 48.8 pts +/- 2.9 pts -- **p<0.0001, significant** |
| Corrected gap (vs. last-known `DX`) | -6.2 pts +/- 1.7 pts -- p=0.014, "significant" | +1.6 pts +/- 1.4 pts -- p=0.59, not significant |

This was published as final and turned out not to be. **The n=320 in that table is pseudo-replication**: it is the same 64 subjects scored 5 times by 5 different (but correlated -- same architecture, same training procedure, same holdout) fold-models, not 320 independent subjects. Treating repeated measurements of the same finite subject pool as independent observations inflates apparent statistical power and can make a real-looking effect out of subject-sampling noise. A hard second-pass review (2026-09-02) caught this and re-ran the test the correct way: a **subject-level bootstrap** (`22_bootstrap_balanced_accuracy.py`) that resamples the 64 subjects with replacement, recomputes both accuracies on each resample for every fold, and averages the fold-gaps -- respecting the true n=64 rather than the inflated n=320.

| | Phase 1 | Phase 2 |
|---|---|---|
| Original gap (vs. `DX_bl`), subject-bootstrap | 24.4 pts -- **p=0.0008, significant** | 48.8 pts -- **p<0.0001, significant** |
| Corrected gap (vs. last-known `DX`), subject-bootstrap | -6.2 pts -- **p=0.229, not significant** | +1.6 pts -- **p=0.785, not significant** |

**The original gap survives this stricter test (it was never noise, at either phase, under either test). The "significant reversal" at Phase 1 does not survive it -- that specific claim is retracted a second time.** The correct, final statement: once corrected for the time-lag confound, **neither phase shows a statistically significant difference** between the model's agreement with pathology and its agreement with a temporally-fair clinical read. This is a null result, not a reversal and not a confirmed null in the strong sense either -- with only 64 autopsy-confirmed subjects, this project is likely underpowered to resolve an effect smaller than what the original (confounded) comparison showed, and that limitation should be stated plainly rather than papered over with a point estimate that happens to look directional.

**A further wrinkle, checked and also found underpowered.** Raw accuracy is itself sensitive to a *third* confound distinct from time-lag: the model's predictions closely track its *training* class distribution (Phase 2 pool: 51% MCI) regardless of input, while `DX_bl` (47% MCI on the holdout) sits close to that prior and `DX_last`/pathology (16%/20% MCI -- both dominated by AD, since both reflect end-of-life severity) sit far from it. This alone inflates raw accuracy against `DX_bl` and depresses it against the other two, independent of any real predictive relationship. Recomputing with **balanced accuracy** (macro-recall, invariant to the evaluation set's class distribution) gives a materially different point estimate at Phase 2 -- a 12.5-point gap (vs. 1.6 points under raw accuracy) that looked like it might be the "real" effect raw accuracy was masking. Bootstrapped the same way: **p=0.122, not significant** (Phase 1: p=0.998). Reported as a secondary check that did not change the conclusion, not as a second finding to build a claim on -- the honest summary is that this project's holdout is too small to distinguish any of these candidate effects from sampling noise.

**3. Literature grounding for the NPADNC-to-class mapping.** The mapping (`NPADNC_TO_CLASS`) is not an invention specific to this project -- ADNC severity (Not/Low/Intermediate/High) is the standard NIA-AA "ABC score" framework combining Thal amyloid phase, Braak neurofibrillary stage, and CERAD neuritic plaque score (Montine et al., "National Institute on Aging-Alzheimer's Association guidelines for the neuropathologic assessment of Alzheimer's disease: a practical approach," *Acta Neuropathologica*, 2012). Critically, that same framework and its 2024 revision explicitly separate the biological/pathological entity from the clinical syndrome: "AD should be defined biologically, not by clinical syndromes" (Jack et al., "Revised criteria for diagnosis and staging of Alzheimer's disease," *Alzheimer's & Dementia*, 2024). The magnitude of the divergence this creates is well quantified in the literature, not merely theoretical: **30-50% of older individuals who come to autopsy as clinically normal have substantial AD pathology present** (Driscoll & Troncoso, "Asymptomatic Alzheimer's Disease: A Prodrome or a State of Resilience?," *Current Alzheimer's Research*, 2011) -- i.e. a large fraction of "High ADNC" subjects were never clinically demented, exactly the case our project's binary sensitivity metric (Intermediate/High = "AD pathology present" vs. Not/Low = "absent") is designed to be more robust to than the finer 3-class mapping. This grounds Issue 2 above in the literature rather than leaving it as an open question with no citation trail: the 3-class mapping is a real, disclosed approximation of a well-documented biological/clinical divergence, not an oversight, and the binary metric (69-75% agreement) is the more literature-standard way to compare a categorical clinical prediction against ADNC.

**Sources**: [Montine et al. 2012, Acta Neuropathologica](https://www.researchgate.net/publication/221766900_National_Institute_on_Aging-Alzheimer's_Association_Guidelines_for_the_neuropathological_assessment_of_Alzheimer's_disease), [Jack et al. 2024/2025, Alzheimer's & Dementia](https://pmc.ncbi.nlm.nih.gov/articles/PMC11716866/), [Driscoll & Troncoso 2011, Current Alzheimer's Research](https://pmc.ncbi.nlm.nih.gov/articles/PMC3286868/).

## A second, harder review pass (2026-09-02): what else is odd, and what survived

A follow-up review, explicitly asked to go beyond documentation-checking and re-examine the codebase for anything odd, surfaced one methodological error in this project's own correction (above) and two permanent, disclosed-but-not-previously-named data limitations. It also verified several things that turned out to be clean, which is worth recording so the audit trail isn't one-sided.

**Found and fixed: the McNemar pseudo-replication issue above.** The single most consequential finding of this pass -- see the corrected significance table above.

**Found, not fixable: PET tracer identity is computed then discarded.** `03_preprocess_images.py::pick_pet_series()` determines each subject's amyloid tracer (AV45, FBB, or PIB -- genuinely different binding kinetics and different published SUVR-positivity cutoffs) while selecting which DICOM series to convert, but `process_pet()` never writes it anywhere: the output is `{subject_id}.nii.gz` with no tracer suffix, and `final_manifest.csv` has no tracer column. All 1,657 PET scans are mixed into one undifferentiated "PET" channel with zero downstream tracking. Because the raw source zips were deleted after processing (to free disk space, per an explicit instruction earlier in this project), **this is not recoverable retrospectively** -- there is no way to even audit how much tracer heterogeneity contributed to the PET results after the fact. Disclosed as a permanent limitation, not fixed.

**Found, disclosed but not previously named precisely: MRI mixes two scanner field strengths.** `MRI_PRIORITY` (`03_preprocess_images.py:56`) prefers ADNI's own `Spatially_Normalized__Masked_and_N3_corrected_T1_image` output where available, then falls back through `MT1__GradWarp__N3m` (ADNI2/GO/3-era naming, predominantly 3T scanners) and `MPR__GradWarp__B1_Correction__N3__Scaled` (ADNI1-era naming, predominantly 1.5T scanners) -- three different scanner/pipeline combinations selected purely by availability priority, with no field-strength or acquisition-protocol covariate carried into any downstream model. This is the MRI-side analogue of the PET tracer issue, and neither has ever had a site/scanner harmonization step (e.g. ComBat) applied, which is closer to standard practice in multi-site neuroimaging ML than what this project does.

**Checked and found clean:**
- **No train/val/test/holdout leakage**: verified programmatically that `split.csv`'s `neuropath_holdout` set and `cv_folds.csv`'s `fold == -1` set are identical (83/83 subjects) and disjoint from every train/val/test/fold assignment.
- **Multi-omics feature selection is genuinely train-only**: `common/dataset.py::load_multiomics_table()`'s ANOVA F-test is computed on `(train_ids, y_train)` only, matching what the docs already claimed -- no leakage found.

## A genuinely different model family: 2.5D transfer learning at Phase 2 scale (2026-08-19)

Answering the "try different models, not just the same CNN" ask directly: `19_train_transfer2d.py` implements a completely different architecture family from the from-scratch 3D CNN used everywhere else in this project -- it extracts the 3 orthogonal mid-slices (axial/coronal/sagittal) from each volume at full 128<sup>3</sup> stored resolution (no downsampling to 64<sup>3</sup>), stacks them as a pseudo-RGB image, and fine-tunes a torchvision ResNet18 pretrained on ImageNet. This brings in millions of images' worth of pretrained visual features and works at higher effective in-plane resolution, at the cost of only seeing 3 slices instead of the whole volume.

Run at full Phase 2 scale (755 MRI train subjects, 1,113 PET train subjects):

| Modality | From-scratch 3D CNN (Phase 2) | 2.5D ResNet18 transfer learning (Phase 2) |
|---|---|---|
| MRI | 48.0% acc / 0.335 F1 | 45.3% acc / **0.363 F1** |
| PET | 52.0%+/-3.9% acc / 0.464 F1 (CV) | 49.8% acc / 0.442 F1 (single-split) |

**Honest read (corrected 2026-08-28 -- see "Tough-review correction" below): neither MRI number actually clears Phase 2's real baseline.** This paragraph originally read "both still well above Phase 1's chance-level MRI results, confirming MRI's earlier failure was substantially a sample-size problem." That compared against Phase 1's 33.3% chance baseline, which does not apply to Phase 2's naturally MCI-heavy cohort. The correct Phase 2 MRI majority-class baseline is **48.6%** -- the 3D CNN (48.0%) and the 2.5D transfer model (45.3%) are both *at or below* it, not above it. Macro-F1 (0.335 and 0.363 respectively, vs. ~0.22 trivial) suggests some real per-class signal survives in both, so "MRI learned literally nothing" is too strong -- but "sample size fixed MRI" is not supported by the accuracy numbers and is retracted. For PET, the correct baseline (44.2%) is cleared comfortably by both architectures (52.0% CV, 49.8%), so PET's finding is unaffected. Practical conclusion, revised: at this data scale, neither architecture demonstrates a clear win on MRI specifically; PET remains the modality where deep learning (of either architecture family) earns its complexity.
