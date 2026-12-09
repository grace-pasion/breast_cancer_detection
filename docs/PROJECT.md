# Project direction: spatial and representational hospital invariance

## Paper headline

**Do Spatial Context Swaps and Hospital-Direction Suppression Improve
Out-of-Hospital Breast Cancer Detection?**

The study asks whether reducing hospital-specific context in images and
hospital information in learned representations improves Camelyon17 detection
at hospitals not seen during training. Its central question is whether spatial
context swapping and representation-level hospital-direction suppression
remove overlapping signals, or provide complementary benefits. This is a
hypothesis to test, not an established result.

## Experiments already in the project

The main context-swap classifiers use ResNet-18 on 96 × 96 Camelyon17-WILDS
patches. The implemented model families are:

1. **Baseline:** supervised ResNet-18 trained from scratch.
2. **ViT baseline:** the I-JEPA ViT-Base/16 backbone trained directly with
   tumor labels; the official seed-42 run is complete and recorded in the
   experiment log.
3. **SimCLR:** ordinary SimCLR pretraining, then supervised tumor
   classification.
4. **I-JEPA:** masked-prediction pretraining followed by supervised tumor
   classification.
5. **Same-hospital context swap:** SimCLR positives keep the center 32 × 32
   pixels and replace the surrounding ring using a donor from the same
   training hospital.
6. **Cross-hospital context swap:** the same construction, using a donor from
   a different training hospital.
7. **Hospital-diverse context swap:** both positive views preserve the same
   center and use rings from two distinct non-source training hospitals.
8. **Morphology-matched context swap:** pair the original view with a view
   whose donor ring comes from a different training hospital and matches a
   coarse 4 × 4 tissue-occupancy descriptor.

The ordinary, cross-hospital, hospital-diverse, and morphology-matched
pretraining encoders were compared with fine-tuned and frozen-encoder heads,
including no-projection, hospital-direction, and random-direction controls.
The official seed-42 results cover 22 completed conditions, including four
I-JEPA conditions. Prediction sidecars retain ordered sample IDs, labels,
hospital IDs, slide IDs, and probabilities for paired analysis. Slide-cluster
bootstrap intervals quantify within-run sampling uncertainty. They do not
estimate variation across training seeds or a population of hospitals.

The official split is retained: hospitals 0, 3, and 4 for training, hospital 1
for out-of-distribution validation, and hospital 2 for test. Context donors
come only from training. Cross-hospital donor hospitals are sampled uniformly;
context-sensitivity donors are balanced across training hospitals. The
`id_val` split is unused. Current reporting includes AUROC, AUPRC, Brier score,
reliability diagnostics, and mean absolute prediction change across
training-donor contexts. The analysis report also includes a training-only
morphology-donor audit and slide-cluster bootstrap intervals. See the
[README](../README.md) for run details and implementation constraints.

### Completed diagnostic: validation-to-test calibration transfer

For each of 18 official seed-42 conditions, one positive temperature was fit
by validation-hospital NLL and frozen before test predictions were loaded.
Validation hospital 1 and test hospital 2 each contributed 10 slides, with
50% positive prevalence in each split. Temperature scaling changes confidence
but has no intercept, so it cannot correct a pure prevalence shift. Test
Brier, NLL, and ECE point estimates improved in all conditions; paired
slide-bootstrap intervals excluded zero for 12, 9, and 6 conditions,
respectively. AUROC and AUPRC were unchanged. This is a descriptive result for
this hospital pair and seed, with intervals conditional on the fitted
validation temperatures; it does not establish transfer to hospitals
broadly. Full outputs and limitations are in the [experiment record](./EXPERIMENTS.md).

### Completed diagnostic: validation-to-test operating-point transfer

For the baseline, SimCLR, and cross-hospital conditions, thresholds chosen on
validation hospital 1 to target 95% sensitivity were frozen before evaluating
test hospital 2. Validation sensitivity was 0.9500 for each condition. Test
sensitivity / specificity / precision were 0.5578 / 0.8666 / 0.8070 for
baseline, 0.6139 / 0.9180 / 0.8821 for SimCLR, and 0.2297 / 0.9173 / 0.7352
for cross-hospital. The paired cross-hospital-minus-baseline test sensitivity
difference was −0.3281 (95% slide-bootstrap interval [−0.4133, −0.1237]),
while specificity was +0.0506 ([+0.0231, +0.1484]); the precision interval
included zero. This shows a different thresholded sensitivity/specificity
tradeoff on this hospital pair, not broad transfer or clinical readiness.
Thresholds were refit on each validation-slide bootstrap resample, with test
slides independently resampled. Intervals remain conditional on this one seed
and hospital pair; details and confusion counts are in
[EXPERIMENTS.md](./EXPERIMENTS.md).

## Completed analyses and scope

### Primary extension: test whether the two interventions interact

The official seed-42 run compared ordinary SimCLR and cross-hospital context
swapping. For each available pretraining family, it compared
frozen-encoder linear heads using no projection, hospital-direction
projection, and random-direction projection. The existing end-to-end
fine-tuned classifier remains as a reference. This separates the projection
effect from encoder fine-tuning and tests whether spatial and representation
interventions are complementary or redundant. The primary validation AUROC
interaction was −0.00061 (95% paired slide-bootstrap interval
[−0.00122, +0.00054], 500 replicates), which is inconclusive.

Estimate the hospital direction from the leading between-hospital centroid
variation in training features only. The random-direction projection is a
control for arbitrary feature removal. Do not estimate or tune either
projection using validation/test data.

The implementation samples up to 512 training features per hospital, uses a
stratified 80/20 split, estimates the direction from the probe-training
centroids, and evaluates a logistic-regression hospital probe on the held-out
training features. The no-projection and projection cells use frozen encoders
with trained linear tumor heads; the existing end-to-end fine-tuned
classifiers remain reference results rather than cells in this
frozen-encoder factorial. Record the fraction of training-feature variance
removed by each projection so the random-direction control can be interpreted
alongside the hospital-direction projection.

### Mechanism analysis: connect image context to representation shifts

The completed mechanism analyses created views of the same held-out image
center with different training-donor rings. They measured tumor-probability
and feature-representation changes and evaluated a hospital probe using
training-hospital representations only. The analyses compare how context-swap
pretraining changes those responses.

As a focused analysis, compare the feature displacement caused by changing a
ring with the hospital-discriminative direction estimated from training data.
If those directions align, it supports a link between spatial context
sensitivity and hospital information in the representation; it does not by
itself prove causality. Report the method for estimating this alignment and
include a random-direction baseline.

#### Completed diagnostic: layer-wise representation probes

The training-only probe analysis extracted ResNet-18 stage features and
intermediate I-JEPA/ViT features from ten official seed-42 classifiers. It fit
hospital and tumor logistic probes using a fixed slide-group holdout: 24
training slides for probe fitting and six held-out training slides for
evaluation, with 512 sampled patches per training hospital. It did not use
validation or test examples.

At the final ResNet layer, hospital macro-AUROC / tumor AUROC was 0.898 / 1.000
for SimCLR, 0.804 / 1.000 for cross-hospital context swapping, and 0.788 /
0.998 for hospital-diverse context swapping. Hospital information remained
readable in early stages: stem and layer-1 hospital AUROC ranged from 0.947 to
0.987 across these ResNet conditions. For the frozen hospital-projected checkpoints, final-output hospital AUROC
was 0.807 for SimCLR and 0.553 for cross-hospital pretraining, compared with
0.898 and 0.804 for the unprojected checkpoints. Tumor-probe AUROC was also
lower after projection (0.852 and 0.761, versus 1.000 and 1.000). The
unprojected values describe the encoder output used by the classifier; the
projected values include the projection applied at that output. Thus, this
probe split showed reduced hospital predictability after projection, alongside
a reduction in tumor predictability. These results are descriptive and do not
establish that projection improves held-out hospital performance.

These are descriptive probes on one training seed and one slide split within
the seen training hospitals. They are not validation/test performance,
confidence intervals, evidence of unseen-hospital generalization, or proof
that hospital information is entirely removed. Full metrics and the held-out
sample manifest are in the [experiment record](./EXPERIMENTS.md).

### Primary extension: hospital-conditioned context dose-response

The completed post-hoc `context_swap.dose_response` analysis varies the fraction of
the outer ring replaced while keeping each held-out patch's center and label
fixed. It uses nested, outer-to-inner context shells at requested doses of
0%, 25%, 50%, 75%, and 100%, and reports the realized pixel fractions because
shell boundaries do not always match the requested percentages exactly.
Random cross-hospital donors are compared with the existing coarse
tissue-occupancy-matched donors, stratified by training donor hospital.
Validation and test metrics, same-patch probability changes, and feature
cosine distances are written without retraining.

The dose-response curve is the primary figure for the question, “When does
changing hospital context remove a shortcut, and when does it remove useful
tissue information?” The analysis is inference-only and defaults to 512
patches per held-out hospital; it can evaluate the full split when requested.
It reports paired 95% slide-cluster bootstrap intervals for AUROC, AUPRC,
Brier score, prediction change, and feature distance, using the same slide
resamples across doses and donor conditions. These intervals describe
within-run slide-sampling uncertainty only and are conditional on the sampled
patches and chosen donors; they do not capture training-seed or
hospital-population uncertainty. The official-split analysis covered all 22
completed conditions; the alternate-fold analysis covered 11 available
classifiers. There is no cross-seed estimate, and results do not establish
performance across a population of hospitals. Coarse occupancy matching is a
proxy, not semantic histomorphology.

To assess dependence on the sampled donor images, `--donor-replicates` repeats
donor selection while keeping the source patches, model, donor hospital, and
dose grid fixed. Each selected donor is reused at every dose for that source
patch. `donor_sensitivity.csv` summarizes the mean, sample standard deviation,
minimum, and maximum of each metric across donor draws; these are descriptive
donor-selection summaries, not confidence intervals. The prediction file
records donor sample and slide IDs so the selections are auditable. The
dose-response plot uses the mean AUROC across draws as its line, with each
draw's estimate and conditional slide-bootstrap interval shown separately.

The completed validation-only calibration summary uses saved predictions from
all 22 official conditions. Under full context replacement, SimCLR-frozen's
mean fixed-bin calibration error across six donor conditions increased from
0.146 to 0.322, while cross-hospital-frozen remained near 0.126 to 0.125.
Calibration slopes averaged 0.12 and 0.79, respectively (ideal slope 1).
These descriptive results and their slide-bootstrap limitations are recorded
in the [experiment log](./EXPERIMENTS.md); they do not establish generalization
across training seeds or hospitals.

#### Completed diagnostic: signed context response

The official-seed-42 analysis of saved predictions separated the direction
of each probability shift from its magnitude. At full random-donor
replacement, negative-label patches shifted upward by +0.3630 for SimCLR and
+0.3884 for cross-hospital; positive-label patches shifted downward by
−0.1564 and −0.1486, respectively. The paired cross-hospital-minus-SimCLR
interval included zero for both label groups. This describes opposite
class-conditional response directions in this validation sample, not a
reliable difference between models. The analysis uses 500 paired slide
bootstrap replicates and no training or inference; see
[EXPERIMENTS.md](./EXPERIMENTS.md) for intervals and limitations.

#### Completed diagnostic: dose-path consistency

The dose-path audit evaluates full patch/donor trajectories rather than only
the mean response at each dose. On official validation with random donors,
cross-hospital training had lower mean total variation than SimCLR
(cross-hospital-minus-SimCLR −0.1009, 95% slide-bootstrap interval
[−0.1470, −0.0101]), but a higher non-monotone trajectory fraction
(+0.0522, [+0.0198, +0.0703]). The path-efficiency contrast included zero.
This is a descriptive result conditional on one seed, validation hospital,
and selected donor draws; details are in [EXPERIMENTS.md](./EXPERIMENTS.md).

#### Completed exploratory pilot

The exploratory post-hoc GPU run used training seed 43, training hospitals 0, 1, and
3, validation hospital 4, and test hospital 2. It evaluated the baseline and
cross-hospital classifiers on the same deterministic sample of 512 patches
from each held-out split. Donors were drawn only from the three training
hospitals. Dose-specific AUROC summaries and interpretation are recorded in
the [paper outline](./PAPER_OUTLINE.md#exploratory-context-dose-response-pilot);
they are single-fold sample estimates and do not estimate performance across
hospitals.

### Supporting diagnostic: center versus context

The alternate-fold run compared model predictions on center-only and
context-only views to understand
which region carries tumor-predictive and hospital-predictive information.
Treat this as a cue-reliance diagnostic, not a primary performance result:
masking can create artificial boundaries. Use a fixed procedure across model
variants and do not use this diagnostic to select or relabel test examples.
The official-split, inference-only analysis of these views completed as Slurm
job 16113044 on 512 validation patches. Its mean-filled masks remain
artificial perturbations, and its results must not be pooled with the
alternate-fold trained controls; see the [experiment record](./EXPERIMENTS.md).

The matched intervention audit completed as Slurm job 16113039. It
evaluates the same official validation patches and training donors under the
mean-filled cue views and hard/feathered context swaps, so the perturbation
conditions can be compared on paired inputs. Report donor hospitals
separately, interpret mean-filled views as artificial perturbations, and do
not treat seam sensitivity as evidence of causality. Its implementation
reuses the cue-view builder and official-split guard from
[`cue_reliance.py`](../src/context_swap/cue_reliance.py). No model is trained
and the test split is not evaluated; results and limitations are recorded in
the [experiment record](./EXPERIMENTS.md).

### Additional hospital-focused SimCLR augmentations

The completed study kept these hospital-focused conditions separate from
generic stain or scale augmentation:

- **Hospital-diverse positive views:** construct both SimCLR views around the
  same center, but use ring donors from two distinct training hospitals, both
  different from the source hospital. Compare with the existing
  original-plus-cross-hospital-swap condition and a same-hospital donor
  control. This tests whether explicitly disagreeing hospital contexts in a
  positive pair improves center-relevant invariance. The implementation
  requires at least two eligible donor hospitals besides the source hospital.
- **Morphology-matched cross-hospital donors:** choose a ring donor from a
  different training hospital with similar coarse tissue structure or tissue
  coverage to the source ring. The implemented pilot uses a 4 × 4 ring
  occupancy descriptor, a seeded training-only candidate pool, uniform
  selection of a non-source donor hospital, and the nearest eight candidate
  rings by Euclidean descriptor distance. This is a label-free, coarse
  occupancy proxy—not validated histomorphology matching—and was compared
  with random cross-hospital donors.

All donor selection and augmentation used training data only and preserved
the center and its label. Hospital-diverse and morphology-matched views were
evaluated as separate families.

### 2. RePe-style hospital-direction suppression

The completed hospital-direction analysis is representation-engineering-
inspired, not a reproduction of RePe. It estimated the leading direction of
between-hospital centroid variation from training representations for
hospitals 0, 3, and 4, then fitted frozen-encoder tumor heads with that
component removed. Unprojected and random-direction controls were included.
Validation and test data were not used to estimate the direction. Results and
the exact procedure are recorded in the experiment log.

### Completed projection-strength frontier

The inference-only analysis evaluated partial removal strengths from zero to
full removal against matched random-direction controls for five completed
SimCLR-family encoders. It extracted training and validation features, fitted
lightweight logistic-regression tumor heads, and reported validation AUROC
against training-only hospital-probe accuracy. The seed-42 analysis contains
50 validation-only rows and no test evaluation or bootstrap intervals; its
small differences are descriptive.

### ViT baseline status

The `vit-baseline` training path has focused test coverage, and the official
seed-42 run is complete. It achieved validation AUROC 0.8760 and test AUROC
0.7449, below the ResNet-18 supervised baseline on both held-out splits. The
paired validation AUROC difference versus the baseline was −0.0762 (95%
slide-bootstrap interval [−0.2630, −0.0079]); I-JEPA minus ViT was +0.0601
([-0.0229, +0.2570]), which is inconclusive. These single-seed, single-fold
results are descriptive; full metrics and paired comparisons are in the
experiment log.

### 4. Dataset sanity check (training-only spot check)

A read-only metadata audit found the following official counts (negative /
positive labels), after WILDS' final center-to-split remapping:

| Split | Hospital | Negative | Positive | Total |
|---|---:|---:|---:|---:|
| Train | 0 | 26,686 | 26,739 | 53,425 |
| Train | 3 | 58,436 | 58,523 | 116,959 |
| Train | 4 | 65,924 | 66,128 | 132,052 |
| `id_val` (unused) | 0 | 3,032 | 2,979 | 6,011 |
| `id_val` (unused) | 3 | 6,483 | 6,396 | 12,879 |
| `id_val` (unused) | 4 | 7,437 | 7,233 | 14,670 |
| OOD validation | 1 | 17,452 | 17,452 | 34,904 |
| Test | 2 | 42,527 | 42,527 | 85,054 |

Thus, training contains 302,436 patches, unused `id_val` contains 33,560,
OOD validation contains 34,904, and test contains 85,054.

For a limited visual spot check, six deterministically selected training
patches were reviewed: one for each of the three training hospitals and each
tumor label, selected with seed 674. Six context swaps used donors from a
different training hospital. A pixel check confirmed that each swapped patch
preserved its source center exactly and changed pixels outside it. The square
compositing boundary is visibly obvious in the reviewed examples; some patches
also include low-tissue or background regions. These are implementation
artifacts/limitations to report, not evidence that labels are visually
obvious or that the swap is pathology-realistic. This six-image review is not
expert relabeling, does not establish label correctness, and did not inspect
any validation or test images.

## Comparison protocol

For interpretation, keep the official split and report the completed seed-42
conditions separately. The alternate fold is exploratory and is not pooled
with the official run. Results and slide-bootstrap intervals are conditional
on the observed run; they do not estimate training-seed or hospital-population
variability. Select hyperparameters using training data and the held-out
validation hospital only; reserve test results for final reporting.

### Primary comparison

The primary outcome is AUROC on the held-out OOD validation hospital (hospital
1). The primary contrast is the interaction between cross-hospital context
swapping and hospital-direction projection, using frozen-encoder heads:

`(cross-hospital-hospital-projected - cross-hospital-frozen) -
(simclr-hospital-projected - simclr-frozen)`.

This difference-in-differences estimates whether hospital-direction
projection has a different AUROC effect after cross-hospital context swapping
than after ordinary SimCLR. A positive estimate means projection is more
beneficial (or less harmful) with cross-hospital pretraining. Report the
paired 95% slide-cluster bootstrap interval and its valid-replicate count.
Slides are resampled within hospital, with the same sampled slides used for
every method in a replicate. With one seed, this interval describes
slide-sampling uncertainty only, not seed variability or uncertainty across
hospitals.

Report, at minimum:

- AUROC, AUPRC, and Brier score on the OOD validation and test hospitals;
  include reliability diagnostics for calibration.
- Validation-hospital and test-hospital results separately. There is only one
  held-out hospital in each split, so these results do not support a reliable
  worst-case estimate over a population of hospitals.
- The existing context-sensitivity metric, with its sampling procedure held
  fixed across methods.
- The morphology-matched donor audit, compared with random donors from the
  same non-source hospital; interpret the coarse 4 × 4 occupancy descriptor
  only as a tissue-coverage proxy.
- For direction suppression, hospital-probe accuracy before and after
  projection.
- For the mechanism analysis, feature displacement under ring changes and its
  alignment with the training-derived hospital direction; include the
  random-direction control.
- Training budget, seeds, and any deviations from the shared protocol.

Avoid interpreting a lower hospital-probe score alone as success: suppression
is useful only if it reduces hospital information while preserving or improving
tumor prediction on held-out hospitals.

There is only one held-out test hospital in this setup. Describe results as
evidence on the specified held-out hospitals, not as proof of generalization to
hospitals broadly. Use validation for decisions and reserve the test hospital
for final evaluation.

## Study closeout

The seam-sensitivity analysis, all-22-condition official dose-response
analysis, signed context-response and dose-path consistency analyses,
ViT-baseline training, paired ViT comparison, cue-reliance analysis, and
matched intervention audit are complete. No further experiment runs are
planned for the current study. The remaining work is the focused literature
review and manuscript drafting listed in the [closeout record](./TODO.txt).

## Novelty and scope

“Something nobody has ever done before” cannot be established from ideation
alone. Novelty requires a targeted literature search, comparison to the closest
published methods, and a precise statement of what differs. The contribution
to investigate is the **mechanistic and factorial comparison of spatial
context swapping with hospital-direction suppression**, including whether
their representation-level effects overlap. Do not claim that either
component, or their combination, is unprecedented until the literature check
supports that claim.

## Starting references

- P. Bandi et al. [“From Detection of Individual Metastases to Classification
  of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge”]
  (https://doi.org/10.1109/TMI.2018.2867350), *IEEE Transactions on Medical
  Imaging*, 2019. Dataset/challenge context.
- T. Chen et al. [“A Simple Framework for Contrastive Learning of Visual
  Representations”](https://proceedings.mlr.press/v119/chen20j.html), ICML,
  2020. SimCLR.
- P. W. Koh et al. [“WILDS: A Benchmark of In-the-Wild Distribution
  Shifts”](https://proceedings.mlr.press/v139/koh21a.html), ICML, 2021.
  Benchmark and Camelyon17-WILDS split context; hospital-shift evaluation is
  not itself a novel contribution of this project.
- K. Zhou et al. [“Domain Generalization: A
  Survey”](https://doi.org/10.1109/TPAMI.2022.3195549), *IEEE Transactions on
  Pattern Analysis and Machine Intelligence*, 2022. Broad domain-generalization
  context; not a substitute for a focused pathology literature search.
- A. Zou et al. [“Representation Engineering: A Top-Down Approach to AI
  Transparency”](https://arxiv.org/abs/2310.01405), 2023. This work is
  LLM-focused; it motivates representation-direction language but is not the
  same as this project's hospital-direction projection.

The citations are also collected in [`references.bib`](./references.bib).
This is a starting bibliography, not a systematic novelty review. The focused
search still to be completed should cover pathology and histopathology domain
generalization, stain/context augmentation, hospital-invariant
representations, and feature-direction suppression, then compare the closest
methods and their evaluation protocols before making a novelty claim.
