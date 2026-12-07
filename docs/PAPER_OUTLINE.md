# Paper outline

## Working title

**Do Spatial Context Swaps and Hospital-Direction Suppression Improve
Out-of-Hospital Breast Cancer Detection?**

## Abstract (write after the experiments)

1. **Problem:** Camelyon17 patch classifiers may rely on hospital-specific
   context that does not transfer to unseen hospitals.
2. **Question:** Do spatial context swaps and training-derived
   hospital-direction suppression improve out-of-hospital prediction, and do
   their effects complement one another?
3. **Methods:** Summarize the official WILDS split, the ResNet-18/SimCLR
   conditions, the projection controls, the fixed training protocol, and the
   primary interaction.
4. **Results:** Insert the actual number of seeds, validation interaction and
   slide-cluster interval, calibration results, and final held-out test
   metrics. Do not write a result before its run completes.
5. **Conclusion and limitation:** State only what the observed held-out
   hospitals support; note that one validation hospital and one test hospital
   cannot establish generalization across a broad hospital population.

## 1. Introduction

- Motivate distribution shift between hospitals in histopathology and why
  relying on contextual cues can undermine transfer.
- Introduce spatial context swapping and representation-level hospital
  direction suppression as interventions at different levels.
- State the study question: whether the interventions improve OOD performance
  independently or interact.
- List the contributions only after results and the focused related-work
  search substantiate them. Do not claim either component is unprecedented.

## 2. Related work

- Camelyon17 challenge and the WILDS hospital-shift benchmark.
- SimCLR and augmentation design for contrastive representations.
- Hospital/domain generalization methods, including the class methods actually
  implemented.
- Representation engineering as inspiration for the hospital-direction
  projection; explicitly distinguish this image-classification procedure from
  LLM-focused RepE.
- Compare the closest pathology-specific context, stain, and feature
  suppression work before asserting a research gap.

## 3. Methods

### 3.1 Dataset and protocol

Describe the official WILDS train hospitals (0, 3, 4), OOD validation hospital
(1), and test hospital (2). State that `id_val` is unused, donors and direction
estimation use training data only, and the test hospital is reserved for final
evaluation.

### 3.2 Compared methods

Report the supervised baseline; SimCLR; same-hospital, cross-hospital,
hospital-diverse, and morphology-matched context conditions; and the
frozen-encoder heads with no projection, hospital-direction projection, and
random-direction projection. Explain any missing or incomplete conditions.

### 3.3 Primary estimand

Use the preregistered validation-hospital AUROC interaction:

`(cross-hospital-hospital-projected - cross-hospital-frozen) -
(simclr-hospital-projected - simclr-frozen)`.

Explain the sign convention and report its paired slide-cluster bootstrap
interval and valid-replicate count. Treat it as a comparison of these
conditions on this validation hospital, not an estimate of effects across
hospitals. When multiple validation folds have all four conditions, report the
interaction and paired interval separately for each fold, note any missing
conditions, and describe direction consistency without pooling folds into a
hospital-population estimate.

### 3.4 Secondary outcomes and diagnostics

Report AUROC, AUPRC, Brier score, reliability diagrams, context sensitivity,
layer-wise hospital and tumor probes, feature-displacement alignment,
variance removed by projection, and the morphology-donor audit. Distinguish
performance outcomes from mechanism and data-quality diagnostics.

For the validation-to-test calibration-transfer diagnostic, fit one positive
temperature per condition by minimizing validation negative log-likelihood,
then freeze it before evaluating test predictions. Report test AUROC/AUPRC
alongside Brier score, negative log-likelihood, and 10-bin expected
calibration error for raw and calibrated probabilities. Use paired
test-slide-cluster bootstrap intervals for each metric and the paired
calibrated-minus-raw difference. These intervals are conditional on the
fitted validation calibrator and describe only the selected validation/test
hospital pair.

## 4. Experimental results

Fill from completed result artifacts; retain all seeds and conditions.

| Method / condition | Seeds completed | Validation AUROC | Test AUROC | Validation Brier | Test Brier |
|---|---:|---:|---:|---:|---:|
| Supervised baseline | — | — | — | — | — |
| SimCLR, frozen head | — | — | — | — | — |
| Cross-hospital, frozen head | — | — | — | — | — |
| SimCLR + hospital projection | — | — | — | — | — |
| Cross-hospital + hospital projection | — | — | — | — | — |

### Training-only layer-wise representation probes

The probe analysis used 512 sampled patches per training hospital and held out
complete slides: 1,149 patches from 24 slides for probe fitting and 387 patches
from six slides for probe evaluation. All 116 logistic probes converged. At
the final ResNet layer, hospital macro-AUROC / tumor AUROC was 0.898 / 1.000
for SimCLR, 0.804 / 1.000 for cross-hospital context swapping, and 0.788 /
0.998 for hospital-diverse context swapping. Stem and layer-1 hospital AUROC
remained high (0.947–0.987) across these ResNet conditions.

The hospital-projected SimCLR and cross-hospital models had final-layer
hospital macro-AUROC of 0.901 and 0.802, respectively, similar to their
unprojected counterparts (0.898 and 0.804). Tumor-probe AUROC for the
projected models was lower at 0.858 and 0.756. This single probe split did not
show reduced hospital predictability from projection; the tumor-signal drop
is not evidence that hospital information was successfully removed. These
are descriptive estimates from one seed and one slide holdout within
hospitals 0/3/4; they are not results on validation hospital 1 or test
hospital 2 and do not estimate generalization to new hospitals. See the
[experiment record](./EXPERIMENTS.md) for all layers, conditions, and
limitations.

### Validation-to-test calibration transfer

On the official seed-42 run, a positive temperature was fitted on validation
hospital 1 and frozen before evaluating test hospital 2. Validation covered
34,904 patches across 10 slides and test covered 85,054 patches across 10
slides; positive prevalence was 0.5 in both. Across all 18 conditions, point
estimates for test Brier, negative log-likelihood, and ECE improved, while
AUROC and AUPRC remained unchanged. Paired 95% slide-bootstrap intervals for
the calibration-metric differences excluded zero in 12/18, 9/18, and 6/18
conditions, respectively. For example, SimCLR Brier score changed from 0.247
to 0.209 and cross-hospital Brier from 0.398 to 0.355.

Temperature scaling adjusts confidence but has no intercept; it cannot correct
a pure prevalence shift. These intervals are conditional on the
validation-fitted temperature and capture test-slide sampling only. This
single seed and hospital-1-to-hospital-2 comparison is not evidence of
calibration transfer to hospitals broadly. See the
[experiment record](./EXPERIMENTS.md) for full metrics and protocol.

### Donor-specific context-instability and confidence-miss audit

This supplemental audit reused the official seed-42 dose-response predictions
for 512 patches per held-out hospital. It compared confidence ranking with
pooled and donor-hospital-specific instability rankings, and measured
instability AUROC for errors within five fixed confidence bands. On validation
hospital 1, every donor-specific instability-minus-confidence AURC difference
was positive: +0.0570 to +0.0772 for SimCLR and +0.0331 to +0.0456 for
cross-hospital (all paired slide-bootstrap intervals excluded zero). Only one
of 40 validation confidence-band AUROC intervals excluded 0.5: SimCLR with
donor 0 in the 0.50–0.60 band (AUC 0.690, interval [0.507, 1.000], 23 patches
and 9 errors). This isolated, small-band result does not establish a
consistent complementary error signal. Test estimates are descriptive only.
The band-wise audit is exploratory, unadjusted for multiple comparisons, and
conditional on one seed and one held-out hospital pair; see the
[experiment record](./EXPERIMENTS.md) for the donor-level estimates and
uncertainty details.

### Exploratory context dose-response pilot

The post-hoc pilot below is separate from the main repeated-seed/fold results
above. It uses training seed 43, training hospitals 0, 1, and 3, validation
hospital 4, test hospital 2, and a deterministic sample of 512 patches from
each held-out split. Donors came only from training hospitals. The 100%
columns are arithmetic means of the three donor-hospital-specific metrics;
they are not pooled-patch estimates. The 0% source metric is unchanged across
donor conditions.

| Model | Held-out split | 0% source AUROC | 100% random donor AUROC | 100% occupancy-matched AUROC |
|---|---|---:|---:|---:|
| Baseline | Validation (hospital 4) | 0.920 | 0.577 | 0.458 |
| Baseline | Test (hospital 2) | 0.617 | 0.519 | 0.544 |
| Cross-hospital | Validation (hospital 4) | 0.173 | 0.534 | 0.382 |
| Cross-hospital | Test (hospital 2) | 0.636 | 0.498 | 0.621 |

These sample estimates show different responses across models, held-out
hospitals, and donor conditions. In particular, full replacement does not
produce a uniform AUROC change. The pilot is descriptive: one model-training
seed, one validation/test hospital pair, 512 sampled patches per split, and
no confidence intervals. It does not establish a causal mechanism or
generalization across hospitals. Full per-dose AUROC, AUPRC, Brier, prediction
change, and feature-distance results are in the run's
`dose-response/metrics.csv`; the main figure is
`dose-response/dose-response-auroc.svg`.

For each metric, provide per-seed values and the across-seed mean and standard
deviation. Keep slide-cluster bootstrap uncertainty separate from between-seed
variation. Provide the primary interaction estimate and valid bootstrap
replicate count in its own table or figure.

## 5. Discussion

- Answer the primary question using the validation interaction first, then
  discuss consistency with secondary metrics.
- Interpret calibration separately from discrimination; a lower Brier score
  does not by itself establish better ranking or transfer.
- Connect representation and context-sensitivity diagnostics to the proposed
  mechanism without treating correlation as causation.
- Discuss morphology-match results as a comparison of coarse tissue-occupancy
  matching against random donors, not validated histomorphology matching.

## 6. Limitations and reproducibility

- Only one held-out validation hospital and one held-out test hospital are
  available; do not make a broad hospital-population generalization claim.
- The visual context-swap audit reviewed six training examples, not a
  representative or expert-adjudicated pathology sample. The square seam is
  visibly apparent and may introduce artifacts.
- A one-seed interval reflects slide resampling, not seed variability.
- Report the exact code/configuration, seeds, training budget, incomplete or
  excluded runs, and the point at which the test hospital was evaluated.

## Interpretation guardrails

- Select and tune using training data and the validation hospital only.
- Do not repeatedly inspect test results or use the test hospital to choose a
  method.
- If an interval includes zero, describe the evidence as inconclusive rather
  than claiming no effect.
- Report negative, null, and incomplete results; do not select only favorable
  seeds or metrics.
- Distinguish completed measurements from hypotheses and planned analyses.
