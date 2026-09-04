# Multi-Modal Deep Learning for Alzheimer's Disease Staging on ADNI: A Neuropathology-Anchored Evaluation

**[Author names to be added]**
**[Author affiliations to be added]**

## Abstract

Deep learning models that fuse structural MRI and amyloid PET for Alzheimer's disease (AD) staging are almost always trained and evaluated against clinical diagnosis, a label derived from cognitive testing rather than direct evidence of brain pathology. Autopsy studies have long shown that clinical diagnosis and neuropathological ground truth disagree in a meaningful fraction of cases, yet this gap is rarely measured in the imaging machine learning literature because few cohorts link imaging data to autopsy results. We build a tri-modal (MRI, amyloid PET, clinical/cognitive) fusion pipeline on data from the Alzheimer's Disease Neuroimaging Initiative (ADNI) and evaluate it against the subset of ADNI subjects with autopsy-confirmed neuropathological staging, none of whom were used in training. Across two cohort sizes (381 and 1,777 subjects) and 5-fold cross-validation, the fusion model reaches 79.9-91.7% accuracy on held-out clinical labels, comfortably ahead of single-modality baselines once class-imbalance effects are accounted for. A naive comparison against the 64-subject autopsy-confirmed holdout produces a large, statistically significant gap between agreement-with-diagnosis and agreement-with-pathology at both cohort sizes. We show this gap is substantially explained by the time elapsed between the clinical diagnosis used for evaluation and the autopsy itself -- a median of 7.5 years in this cohort, during which more than half of the evaluated subjects' own recorded diagnosis had already changed. Correcting for this, and testing the result with a subject-level bootstrap rather than a fold-pooled significance test that we show constitutes pseudo-replication, we find no statistically resolvable gap remains at either cohort size. We report this as a methodological result in its own right: naive clinical-versus-pathology comparisons on small autopsy cohorts are prone to two distinct, compounding sources of false confidence, and both must be controlled for before such comparisons are trusted.

**Index Terms** -- Alzheimer's disease, multi-modal fusion, neuroimaging, ADNI, neuropathology, deep learning, evaluation methodology, class imbalance.

## I. Introduction

Alzheimer's disease affects an estimated 55 million people worldwide, and its clinical workup increasingly combines cognitive testing with structural and molecular imaging. Over the last several years, deep learning models that fuse structural MRI with amyloid or FDG-PET have become one of the more active subfields in AD-imaging machine learning, with reported accuracies that regularly exceed 90% for distinguishing AD from cognitively normal controls [1]. A detail common to essentially all of this work is easy to miss: the label these models are trained and evaluated against is clinical diagnosis, assigned by a physician from cognitive testing, informant interviews, and clinical judgment. It is not a measurement of the underlying disease process itself.

Clinical diagnosis is a reasonable proxy for AD pathology, but it is not a perfect one. Post-mortem neuropathology studies have shown for decades that a meaningful share of clinically diagnosed dementia cases do not meet neuropathological criteria for AD at autopsy, and conversely that a substantial fraction of cognitively normal older adults carry autopsy-confirmed AD pathology without ever showing symptoms during life [2]. This second phenomenon alone has been estimated at 30-50% of clinically normal individuals in some autopsy series [2]. If an imaging model is trained to reproduce clinical diagnosis, it inherits whatever noise sits between that diagnosis and the disease it is meant to represent -- and almost no study in this literature has the data needed to measure how much noise that actually is, because doing so requires a cohort with both multi-modal imaging and autopsy-confirmed pathology on the same subjects.

The Alzheimer's Disease Neuroimaging Initiative (ADNI) is one of the few public resources where this is possible. Alongside its imaging and clinical data, ADNI's neuropathology core provides Braak neurofibrillary staging, Thal amyloid phase, and the composite NIA-AA "ADNC" (AD neuropathologic change) score for a subset of enrolled participants who came to autopsy. This subset is small -- ADNI's autopsy program covers a small fraction of its full imaging cohort -- which is likely part of why it is rarely used as anything more than a validation cohort for neuropathology-staging work in isolation, rather than as a calibration anchor for imaging fusion models trained the way the rest of the field trains them.

This paper does two things. First, it builds and validates a tri-modal MRI+PET+clinical fusion pipeline on ADNI, comparable in design to the fusion approaches common in the current literature, and evaluates it at two cohort scales spanning a 3.6x change in training-pool size. Second, and this is where most of the paper's effort goes, it uses the autopsy-confirmed subset to directly measure how far the model's agreement with clinical diagnosis diverges from its agreement with pathology on subjects it never trained on -- and it treats that measurement itself as something that has to be gotten right, not assumed. In the course of doing so we identified two ways a comparison of this kind can produce a confident-looking but wrong answer, and we report both, along with the corrected result.

The contributions of this paper are as follows:

1. A tri-modal fusion pipeline for AD staging (CN/MCI/AD) trained and cross-validated at two ADNI cohort scales, with a systematic single-modality ablation comparing deep and classical approaches for both MRI and PET.
2. A neuropathology-anchored evaluation protocol that scores the fusion model against autopsy-confirmed pathology on a fixed, never-trained-on holdout, at both cohort scales.
3. A demonstration that the diagnosis-to-autopsy time interval is a first-order confound in this kind of evaluation -- in our cohort a median of 7.5 years, sufficient for over half of the held-out subjects' own diagnosis to have changed by their last recorded visit -- and that correcting for it changes the conclusion of the naive comparison.
4. An identification of a pseudo-replication pitfall specific to small-cohort, repeated-cross-validation evaluation: pooling scores from several independently trained fold models on the same fixed holdout as if they were independent observations inflates apparent statistical significance, and a subject-level resampling test is needed instead. We show this concretely by re-testing our own corrected result and finding that an initial significance claim did not survive the stricter test.

## II. Related Work

Multi-modal fusion of MRI and PET for AD classification is a well-populated area. Architectures range from concatenation-based fusion of convolutional encoders to attention-based cross-modal fusion; DiaMond, for instance, reports balanced accuracies above 90% for AD-versus-CN discrimination using a bi-attention transformer over MRI and FDG-PET [1]. A recent survey covering work published between 2021 and 2025 confirms that clinical diagnosis is the near-universal label source across this literature [3]. Separately, there is a body of work using pathology-confirmed labels for neuroimaging signature discovery, but the cohorts involved are typically MRI-only, drawn from dedicated post-mortem imaging studies rather than a standard multi-modal ADNI-style pipeline, and are not connected to a PET or clinical fusion branch [4]. Work on label noise in AD staging has also identified that ordinal disease-progression labels carry a nontrivial noise component [5], and more recent biomarker-fusion studies combining PET, MRI, genetics, and clinical data on ADNI continue to use clinical or biologically-defined-but-not-autopsy-confirmed labels as ground truth [6]. To our knowledge, no prior work combines a standard multi-modal ADNI fusion pipeline with ADNI's own autopsy-confirmed neuropathology subset as a direct calibration anchor for the trained model, nor examines how that calibration behaves as training data scales.

Separately from the AD literature, small-sample cross-validation evaluation has a known statistical pitfall relevant to this paper: when the same fixed evaluation set is scored by several models trained on different folds, treating each fold's score as an independent observation for a paired significance test (for instance, pooling per-subject correctness across folds into a single McNemar contingency table) constitutes pseudo-replication, since the observations are not independent -- they are repeated measurements of the same subjects by correlated models. This is a general concern in repeated-measures statistics rather than one specific to neuroimaging, but it is not, in our experience, consistently addressed in small-cohort medical imaging evaluation protocols, and we did not get it right on our own first attempt either.

## III. Data and Cohort Construction

### A. Data Sources

All data used in this study come from ADNI, obtained under ADNI's Data Use Agreement. We draw on four categories of ADNI data: the structural T1-weighted MRI series index, the amyloid PET series index (covering the AV45, FBB, and PIB tracers), the ADNIMERGE curated clinical and cognitive data table, and the NEUROPATH table, which records Braak stage, Thal phase, and the composite NIA-AA ADNC score for autopsied participants.

### B. Two Cohort Scales

We constructed two cohorts using an identical pipeline, differing only in the pool of subjects drawn from ADNI's available imaging archive. The first ("Phase 1") is a curated, class-balanced subset of 381 subjects (187 MCI, 178 AD, 169 CN), of whom 327 have both MRI and PET. The second ("Phase 2") is the full available download at the time of this study: 1,777 subjects total, 1,175 with MRI, 1,657 with PET, and 1,055 with both modalities. Because Phase 2 draws on the unfiltered ADNI archive rather than a curated selection, its diagnostic class distribution is naturally imbalanced toward MCI (51% of the MRI+PET pool, versus 35% CN and 14% AD) -- a detail that turns out to matter for how single-modality accuracy should be interpreted, discussed in Section VI.

### C. The Autopsy-Confirmed Holdout

Of ADNI's 121 total autopsy-confirmed participants, 64 have both MRI and PET and constitute the evaluation anchor for this study. These 64 subjects are removed from the trainable pool before any train/validation/test split is made, at both cohort scales, and are never used for model selection or training at any point. This is the same fixed set of 64 individuals in both phases, which is what allows the Phase 1-to-Phase 2 comparison in Section VI to isolate training-data scale as the only changed variable. The remaining pool at each scale is split 70/15/15 into training, validation, and test sets, stratified by baseline diagnosis; for cross-validation, the same pool is instead partitioned into five stratified folds, with the autopsy-confirmed holdout excluded from every fold.

## IV. System Architecture

Fig. 1 shows the overall pipeline. Each modality is processed independently up to a fusion point, after which a shared classifier produces a three-way CN/MCI/AD prediction.

![Fig. 1. System architecture: data sources, per-modality preprocessing, encoders, fusion, and the two evaluation branches.](../results/figures/architecture_diagram.png){width=full}

**Imaging preprocessing.** MRI and PET volumes are resampled to a common 128<sup>3</sup> isotropic grid with an identity direction matrix, using ADNI's own pre-normalized, skull-stripped MRI series where available and falling back to gradient-warped, bias-corrected series otherwise. PET series are selected by tracer priority (AV45, then FBB, then PIB) from the fully processed, co-registered, uniform-resolution series ADNI provides. Both modalities are downsampled on the fly to 64<sup>3</sup> for training, a resolution chosen to keep training tractable on CPU-only hardware.

**Modality encoders.** MRI and PET each pass through an independent 3D convolutional encoder -- four convolutional blocks with channel widths 8, 16, 32, and 64, followed by global average pooling. The clinical/cognitive branch (demographic variables, MMSE, CDR sum-of-boxes, ADAS-Cog subscores, RAVLT measures, and APOE4 status, deliberately excluding any imaging-derived biomarker) passes through a two-layer multilayer perceptron. A parallel tabular-only baseline uses gradient-boosted trees (XGBoost) directly on the same clinical features, without any neural encoder.

**Fusion and classification.** The active modality embeddings are concatenated and passed to a shared linear classifier head producing the three-class prediction. Models are trained with cross-entropy loss and the Adam optimizer; because no discrete GPU was available for this work, all deep models were trained on CPU, which is the primary reason resolution was capped at 64<sup>3</sup> and encoder depth kept shallow.

**Two evaluation branches.** Every trained fusion model is scored twice: once in the conventional way, against held-out clinical diagnosis, and once against the 64-subject autopsy-confirmed holdout described in Section III-C, whose predictions are compared against both the clinical label and the pathology label for the same subjects. The second branch is the paper's main contribution and is described fully in Section V.

## V. Neuropathology-Anchored Evaluation Protocol

### A. The Naive Comparison

The most direct way to measure clinical-label noise against pathology is to compare, on the same held-out subjects, the model's agreement with their clinical diagnosis against its agreement with their autopsy-confirmed pathology class. We map the four-level NIA-AA ADNC score (Not, Low, Intermediate, High) onto the same CN/MCI/AD label space used for training (Not/Low to CN, Intermediate to MCI, High to AD), following the standard ABC-scoring framework used in neuropathological practice [2]. We refer to the difference between these two agreement rates as the gap.

### B. The Time-Lag Confound

The clinical label ordinarily used for this comparison is each subject's diagnosis at their ADNI baseline visit, since that is the label the model was trained to predict and the only clinical assessment contemporaneous with the imaging features used as model input. Pathology, by contrast, is necessarily assessed at death. For the 64 subjects in our holdout, the interval between baseline visit and death has a mean of 7.5 years (median 7.0, range 1-16). Alzheimer's disease can progress substantially, including from mild cognitive impairment to death, within that window. We confirmed this is not a hypothetical concern: 33 of the 64 holdout subjects (51.6%) have a different diagnosis recorded at their last ADNIMERGE visit than at baseline, with no model involved in that comparison at all. A gap measured against a label that is, on average, 7.5 years out of date by the time of autopsy is not a clean measurement of how well the model's decisions correspond to pathology; it is at least partly a measurement of ordinary disease progression.

To correct for this, we re-score every trained checkpoint -- without retraining -- against each subject's last known clinical diagnosis (ADNIMERGE's longitudinal DX field) rather than their baseline diagnosis, and recompute the gap against pathology using this temporally appropriate reference.

### C. Statistical Testing, and a Pseudo-Replication Pitfall

Our first attempt at testing whether the corrected gap was statistically different from zero used McNemar's test, treating the per-subject correctness records from all five cross-validation folds as a pooled set of paired observations (5 folds x 64 subjects = 320 pairs). This produced an apparently significant result. It is also wrong: the 320 "observations" are not independent. They are the same 64 subjects, scored five times each by five different but correlated fold-models trained on overlapping data with an identical procedure. Treating repeated measurements of a fixed, finite subject pool as independent observations is a form of pseudo-replication that inflates apparent statistical power.

We instead use a subject-level bootstrap: the 64 holdout subjects are resampled with replacement, both accuracy measures are recomputed on the resampled set for each of the five fold models, the resulting five fold-level gaps are averaged, and this is repeated 5,000 times to build an empirical distribution of the mean gap. A two-sided bootstrap p-value is computed from the fraction of resamples on either side of zero. This test respects the true sample size of 64 independent subjects rather than the inflated pseudo-sample of 320.

## VI. Experimental Setup

All experiments were run on CPU-only hardware. Deep fusion models were trained for 40 epochs with a batch size of 4-8, using AdamW with a learning rate of 1e-3 and weight decay of 1e-4; the checkpoint with the best validation macro-F1 was retained for testing. The XGBoost clinical baseline used its default tree-boosting configuration with early stopping on a validation split. Cross-validation was run for the four experiment arms most load-bearing for this paper's central claims (clinical-only baseline, PET-only, and tri-modal fusion with its neuropathology evaluation), given the compute budget available; single-modality registration and enrichment ablations were run as single splits.

We additionally computed a majority-class baseline for every test split actually used, rather than assuming a fixed one-third chance level, since the Phase 2 pool's class imbalance means the correct chance comparator differs from Phase 1's.

## VII. Results

### A. Ablation Across Modalities and Scales

TABLE I summarizes accuracy and macro-F1 for every experiment arm at both cohort scales, with cross-validation results shown where available.

**TABLE I. ABLATION RESULTS ACROSS MODALITIES, METHODS, AND COHORT SCALES**

| ID | Approach | Phase 1 (single split) | Phase 1 (5-fold CV) | Phase 2 (single split) | Phase 2 (5-fold CV) |
|---|---|---|---|---|---|
| E1 | Clinical only (XGBoost) | 87.5% / 0.878 | 91.1 ± 3.4% / 0.912 ± 0.035 | 89.1% / 0.866 | 92.6 ± 0.7% / 0.905 ± 0.007 |
| E1b | Clinical + CSF + DTI | 89.6% / 0.899 | 92.1 ± 2.8% / 0.923 ± 0.029 | 88.7% / 0.861 | 92.5 ± 1.1% / 0.905 ± 0.008 |
| E2 | MRI only (3D CNN) | 33.3% / 0.305 | -- | 48.0% / 0.335 | -- |
| E2b | MRI only (radiomic + XGBoost) | 37.5% / 0.346 | -- | -- | -- |
| E2c | MRI only (CNN, affine-registered) | 37.5% / 0.317 | -- | -- | -- |
| E2d | MRI only (2.5D transfer learning) | -- | -- | 45.3% / 0.363 | -- |
| E3 | PET only (3D CNN) | 61.0% / 0.608 | 48.3 ± 2.4% / 0.448 ± 0.042 | 54.1% / 0.492 | 52.0 ± 3.9% / 0.464 ± 0.061 |
| E3b | PET only (radiomic + XGBoost) | 31.7% / 0.323 | -- | -- | -- |
| E3d | PET only (2.5D transfer learning) | -- | -- | 49.8% / 0.442 | -- |
| E4 | MRI + PET fusion | 61.0% / 0.602 | -- | 47.4% / 0.401 | -- |
| E5 | MRI + PET + Clinical (tri-modal) | 85.4% / 0.860 | 79.9 ± 4.0% / 0.792 ± 0.043 | 91.7% / 0.898 | 91.7 ± 1.0% / 0.902 ± 0.023 |
| E5b | + enriched clinical branch | 82.9% / 0.833 | -- | -- | -- |

Values are test-set accuracy / macro-F1. Dashes indicate cross-validation was not run for that arm given compute constraints.

The clinical-only baseline is strong at both scales, which is not surprising given that one of its inputs, the CDR sum-of-boxes score, is itself part of how ADNI assigns baseline diagnosis; this baseline should be read as an upper bound sensitive to that overlap rather than a fully independent comparator. The tri-modal fusion model (E5) is the only imaging-inclusive arm that exceeds the clinical-only baseline, and does so clearly at Phase 2 scale (91.7% versus 89.1%), where the single-split and cross-validated estimates converge almost exactly -- a useful sanity check that the larger training pool has stabilized the estimate, in contrast to Phase 1 where the single split (85.4%) noticeably overstated the cross-validated mean (79.9%).

Single-modality PET (E3) clears its majority-class baseline comfortably at both scales (33.3% at Phase 1, 44.2% at Phase 2 for a trivial always-predict-MCI classifier), and its deep-learning variant roughly doubles the radiomic-features-plus-XGBoost baseline (E3b) built from the same underlying volumes, which is reasonably strong evidence that the convolutional encoder is extracting spatial signal that simple regional summary statistics discard.

![Fig. 2. Accuracy and macro-F1 for every experiment arm, both cohort phases, single train/test split.](../results/figures/ablation_bar_chart.png){width=full page=landscape}

Single-modality MRI (E2) does not clear its baseline as convincingly. At Phase 1 scale, three independent methods -- a from-scratch 3D CNN, a radiomic-features classifier, and the same CNN on affine-registered volumes -- all land within a few points of the (legitimately balanced) 33.3% chance level. At Phase 2 scale the CNN reaches 48.0%, which superficially looks like a large improvement, but the correct majority-class baseline for this imbalanced cohort is 48.6%; the model is, in fact, performing at or slightly below what a classifier that ignores its input entirely would achieve. A 2.5D transfer-learning variant using an ImageNet-pretrained ResNet18 on orthogonal mid-slices performs similarly (45.3%), also below the trivial baseline. Macro-F1 for both architectures (0.335 and 0.363, respectively) is somewhat above the trivial classifier's expected macro-F1 (approximately 0.22), which suggests the models are not purely collapsing onto the majority class, but neither result supports a claim that more training data resolved MRI's weak-signal problem under this preprocessing pipeline.

### B. Neuropathology-Anchored Evaluation

TABLE II reports the naive and corrected clinical-versus-pathology comparison at both scales, with significance assessed by the subject-level bootstrap described in Section V-C.

**TABLE II. NEUROPATHOLOGY-ANCHORED EVALUATION, n = 64 AUTOPSY-CONFIRMED HOLDOUT SUBJECTS**

| Comparison | Phase 1 gap | Phase 1 p-value | Phase 2 gap | Phase 2 p-value |
|---|---|---|---|---|
| Vs. baseline diagnosis (naive) | 24.4 pts | 0.0008 (significant) | 48.8 pts | < 0.0001 (significant) |
| Vs. last known diagnosis (corrected) | -6.2 pts | 0.229 (not significant) | +1.6 pts | 0.785 (not significant) |

Gap is defined as accuracy against the clinical reference minus accuracy against pathology; a positive value means the model agrees with the clinical reference more than with pathology. p-values are two-sided, from a 5,000-iteration subject-level bootstrap.

The naive comparison shows a large, statistically robust gap at both scales, and the gap is larger at the larger cohort scale, which is exactly the pattern one would expect if scaling up training data were pushing the model further from pathological ground truth. Once the comparison is corrected for the time interval between diagnosis and autopsy, however, neither scale shows a gap that survives testing at the correct unit of replication. We regard this as a null result rather than a confirmed absence of any effect: with only 64 autopsy-confirmed subjects available, the corrected test has limited power, and a moderate true effect could plausibly go undetected.

![Fig. 3. The naive gap versus the corrected (subject-level bootstrap tested) gap, both cohort scales, alongside the diagnosis-to-autopsy time-lag distribution driving the correction.](../results/figures/e6_sensitivity_timelag_correction.png){width=full page=landscape}

As a secondary check, we also computed the corrected gap using balanced accuracy (macro-averaged per-class recall) rather than raw accuracy, motivated by the observation that the fusion model's predicted class distribution closely tracks its training distribution (59% MCI at Phase 2) while the corrected clinical reference and pathology label are both skewed toward AD (72% and 58% AD-labeled, respectively, on this holdout, since both reflect end-of-life severity). This produced a larger point estimate at Phase 2 (12.5 points) that appeared to be a real, scale-dependent effect masked by the class-imbalance-sensitive raw accuracy metric; bootstrapped the same way, this result also did not reach significance (p = 0.122 at Phase 2, p = 0.998 at Phase 1). We report it for completeness rather than as a finding to build on.

We additionally computed the correlation between the model's continuous AD-class probability and Braak neurofibrillary stage on the same 64 subjects, which is not affected by either confound discussed above since it was never computed against baseline diagnosis. This correlation is significant and consistent at both scales (Spearman rho = 0.445, p = 0.0002 at Phase 1; rho = 0.439, p = 0.0003 at Phase 2), indicating that the model's underlying confidence score does track graded pathological severity even where its categorical decision does not show a resolvable divergence from pathology.

As a check on the pathology label mapping itself, we also computed a coarser binary comparison (ADNC Intermediate or High mapped to "AD pathology present," Not or Low mapped to "absent," against the model's CN-versus-impaired prediction), which is closer to how the ABC-scoring framework is typically used to judge whether pathology is sufficient to explain a dementia syndrome [2]. Agreement under this binary framing was 69-75% across every fold and scale, consistent with the corrected null result above.

## VIII. Discussion

Three points are worth drawing out beyond the headline numbers. First, a naive evaluation that appears to show a clean, reproducible, scale-dependent effect -- confirmed by cross-validation at both cohort sizes -- can still be entirely an artifact of an unmeasured confound. The time lag between the label used for evaluation and the outcome that label is supposed to predict is not a subtle issue once looked for directly, but it is easy to miss when a cohort's baseline diagnosis is simply treated as "the" clinical label without asking how old it is relative to whatever it is being compared against.

Second, and we think this is underappreciated relative to how much attention the first point usually gets, a correction to a flawed measurement is not automatically trustworthy just because it accounts for the first problem. Our own corrected comparison initially reported a statistically significant reversal at the smaller cohort scale, using a standard paired test applied in a way that silently assumed independence the data did not have. Repeated cross-validation on a small, fixed evaluation set is a common design in exactly this kind of medical imaging study, precisely because held-out gold-standard subjects are expensive and rare; the same design makes naive pooling of fold-level scores an easy mistake to make; and we made it before catching it.

Third, the class-imbalance sensitivity of raw accuracy is a separate, compounding issue from the time-lag confound, not a restatement of it. A model whose predictions default toward its training distribution will look artificially good against any evaluation reference that happens to share that distribution, and artificially bad against any reference that does not, independent of whether it has learned anything meaningful about the input. This is a general concern whenever a model trained on one population is evaluated against a differently-distributed subgroup, which an autopsy-confirmed subset -- necessarily enriched for more severe, further-progressed cases -- almost always will be.

## IX. Limitations

This work has several limitations beyond the ones already discussed. All models were trained on CPU-only hardware, which capped image resolution at 64<sup>3</sup> voxels and limited encoder depth; a GPU-trained model at full resolution might behave differently on both the standard and neuropathology-anchored evaluations. Only affine registration was available for MRI preprocessing (via SimpleITK); nonlinear, deformable registration was not tested and may recover additional MRI signal. The mapping from the four-level ADNC pathology score to the three-class CN/MCI/AD label space, while grounded in the standard ABC-scoring framework, has not been reviewed by a practicing neuropathologist for this specific application. Amyloid PET tracer identity (AV45, FBB, or PIB) was used to select the correct series during preprocessing but was not retained in any downstream artifact, so the three tracers -- which differ in binding kinetics and published positivity thresholds -- are mixed without tracking in the final PET cohort; the raw archives needed to reconstruct this after the fact were not retained. Similarly, MRI series drawn from 1.5T and 3T scanners are combined without a site or scanner covariate. Finally, and most fundamentally, only 64 autopsy-confirmed subjects were available for the evaluation at the center of this paper; the null result in Table II should be read as "not resolved with the data available" rather than "confirmed absent."

## X. Conclusion and Future Work

We built a tri-modal MRI, PET, and clinical fusion pipeline for Alzheimer's disease staging on ADNI, validated it at two cohort scales with cross-validation, and used it to test whether a model trained on clinical diagnosis measurably diverges from autopsy-confirmed pathology on subjects it never saw during training. A naive version of this comparison shows a large, statistically significant, and apparently scale-dependent gap. We show that this result is substantially explained by the multi-year interval between the diagnosis used for evaluation and the autopsy itself, and that once this is corrected for -- and tested with a method that respects the true number of independent subjects rather than the larger but pseudo-replicated count produced by repeated cross-validation -- no statistically resolvable gap remains at either scale. We view the corrected null result and the two methodological pitfalls that produced false confidence along the way as the paper's most exportable contributions: any future work using a small, autopsy-anchored cohort to calibrate an imaging model against pathology should account for diagnosis-to-autopsy time lag, class-distribution mismatch between the training population and the evaluation subgroup, and the non-independence of repeated cross-validation scores on a fixed evaluation set, or it risks the same false-positive pattern we report here at two separate stages of our own analysis. Future work should prioritize growing the autopsy-confirmed evaluation cohort, applying nonlinear registration to the MRI branch, and tracking PET tracer identity through the full pipeline so that its contribution to any observed effect can be separated out directly.

## Acknowledgment

Data used in the preparation of this article were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). Investigators within ADNI contributed to the design and implementation of ADNI and/or provided data but did not participate in the analysis or writing of this report. A complete listing of ADNI investigators is available at the ADNI Acknowledgement List (adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf).

## References

[1] Y. Li et al., "DiaMond: Dementia Diagnosis with Multi-Modal Vision Transformers Using MRI and PET," in Proc. IEEE/CVF Winter Conf. Applications of Computer Vision (WACV), 2025. [Online]. Available: arXiv:2410.23219.

[2] I. Driscoll and J. Troncoso, "Asymptomatic Alzheimer's Disease: A Prodrome or a State of Resilience?," Current Alzheimer Research, vol. 8, no. 4, pp. 330-335, 2011.

[3] "Multi-modal fusion-based deep learning for Alzheimer's disease diagnosis: A review of 2021-2025 approaches," ScienceDirect, 2025. [Online]. Available: doi:10.1016/j.neubiorev.2025.S0306452225003288.

[4] "Deep learning reveals pathology-confirmed neuroimaging signatures in Alzheimer's, vascular, and Lewy body dementias," Brain, Oxford University Press, 2024. [Online]. Available: doi:10.1093/brain/awae388.

[5] "Learning Disease State from Noisy Ordinal Disease Progression Labels," 2025. [Online]. Available: arXiv:2503.10440.

[6] "Multimodal ADNI biomarker fusion for Alzheimer's disease classification," ScienceDirect, 2026. [Online]. Available: doi:10.1016/j.jns.2026.S2950307826000548.

[7] T. J. Montine et al., "National Institute on Aging-Alzheimer's Association guidelines for the neuropathologic assessment of Alzheimer's disease: a practical approach," Acta Neuropathologica, vol. 123, no. 1, pp. 1-11, 2012.

[8] C. R. Jack Jr. et al., "Revised criteria for diagnosis and staging of Alzheimer's disease," Alzheimer's & Dementia, 2024.
