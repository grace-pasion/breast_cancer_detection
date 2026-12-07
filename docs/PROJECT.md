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

The current implementation uses ResNet-18 on 96 × 96 Camelyon17-WILDS patches.
Its six implemented variants are:

1. **Baseline:** supervised ResNet-18 trained from scratch.
2. **SimCLR:** ordinary SimCLR pretraining, then supervised tumor
   classification.
3. **Same-hospital context swap:** SimCLR positives keep the center 32 × 32
   pixels and replace the surrounding ring using a donor from the same
   training hospital.
4. **Cross-hospital context swap:** the same construction, using a donor from
   a different training hospital.
5. **Hospital-diverse context swap:** both positive views preserve the same
   center and use rings from two distinct non-source training hospitals.
6. **Morphology-matched context swap:** pair the original view with a view
   whose donor ring comes from a different training hospital and matches a
   coarse 4 × 4 tissue-occupancy descriptor.

The ordinary, cross-hospital, hospital-diverse, and morphology-matched
pretraining encoders are also compared with fine-tuning and frozen-encoder
heads using no projection, a training-derived hospital direction, and a
random direction. Prediction sidecars retain ordered sample IDs, labels,
hospital IDs, slide IDs, and probabilities for paired analysis. The multi-run
summarizer checks run completeness, seed uniqueness, configuration equality,
and prediction alignment before computing per-seed and mean/std results and
paired slide-cluster bootstrap intervals. It resamples whole slides within
each hospital and records the number of valid replicates. These code paths are
implemented; full-scale training and multi-seed estimates remain to be run.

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

## Proposed additions

### Primary extension: test whether the two interventions interact

Compare ordinary SimCLR, the existing cross-hospital context swap, and the
new hospital-diverse positive views. For each pretraining family, compare
frozen-encoder linear heads using no projection, hospital-direction
projection, and random-direction projection. The existing end-to-end
fine-tuned classifier remains as a reference. This separates the projection
effect from encoder fine-tuning and tests whether spatial and representation
interventions are complementary or redundant.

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

For the same held-out image center, create several views with different
training-donor rings. Measure (a) the change in tumor probability and (b) the
distance or direction of the corresponding feature-representation changes.
Separately, fit a hospital probe on representations from training hospitals
only. Test whether context-swap pretraining reduces both hospital-probe
accuracy and representation changes caused by swapping the ring.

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
0.987 across these ResNet conditions. For the frozen hospital-projected
checkpoints, final-layer hospital AUROC was 0.901 for SimCLR and 0.802 for
cross-hospital pretraining, similar to the corresponding unprojected
checkpoints (0.898 and 0.804); tumor-probe AUROC was lower at 0.858 and 0.756.
Thus, this probe split did not show a reduction in hospital predictability
from projection, and the tumor-signal decrease should not be read as evidence
of successful hospital removal.

These are descriptive probes on one training seed and one slide split within
the seen training hospitals. They are not validation/test performance,
confidence intervals, evidence of unseen-hospital generalization, or proof
that hospital information is entirely removed. Full metrics and the held-out
sample manifest are in the [experiment record](./EXPERIMENTS.md).

### Primary extension: hospital-conditioned context dose-response

The post-hoc `context_swap.dose_response` analysis now varies the fraction of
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
hospital-population uncertainty. The original pilot artifacts predate this
analysis and remain point estimates until rerun. Analyze separate completed
folds and seeds before making broad claims, and continue to treat coarse
occupancy matching as a proxy rather than semantic histomorphology.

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

#### Completed exploratory pilot

The first post-hoc GPU run used training seed 43, training hospitals 0, 1, and
3, validation hospital 4, and test hospital 2. It evaluated the baseline and
cross-hospital classifiers on the same deterministic sample of 512 patches
from each held-out split. Donors were drawn only from the three training
hospitals. Dose-specific AUROC summaries and interpretation are recorded in
the [paper outline](./PAPER_OUTLINE.md#exploratory-context-dose-response-pilot);
they are single-fold sample estimates without confidence intervals, not
repeated-fold evidence or estimates of performance across hospitals.

### Supporting diagnostic: center versus context

Compare model predictions on center-only and context-only views to understand
which region carries tumor-predictive and hospital-predictive information.
Treat this as a cue-reliance diagnostic, not a primary performance result:
masking can create artificial boundaries. Use a fixed procedure across model
variants and do not use this diagnostic to select or relabel test examples.

### Additional hospital-focused SimCLR augmentations

These are more directly tied to the cross-hospital question than generic stain
or scale augmentation. Keep them as separate conditions in the comparison;
do not combine them into one augmentation.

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
  occupancy proxy—not validated histomorphology matching—and should be
  compared with random cross-hospital donors.
- **Multi-hospital ring mosaics (exploratory):** compose a ring from sectors
  donated by multiple training hospitals. Compare with a same-hospital mosaic
  and inspect for seam artifacts. Because mosaics may look unrealistic, treat
  this as a secondary stress test rather than a core method unless the
  artifact checks are convincing.

All donor selection and augmentation must use training data only and preserve
the center and its label. The morphology-matched pilot is now implemented as a
separate family; do not add it retroactively to already-submitted Slurm jobs.
These are hypotheses, not claims that the individual augmentations are
unprecedented. Prioritize hospital-diverse views first; they are the most
direct and easiest to compare with the current cross-hospital condition.

### Repeated-seed analysis

The training scripts accept an explicit non-negative seed and retain the
default of 42. Each validation/test prediction artifact saves stable WILDS
sample IDs, labels, hospital IDs, slide IDs, and probabilities in dataset
order. The multi-run summarizer refuses incomplete runs, duplicate seeds,
mismatched configurations, or misaligned sample metadata. It emits per-seed
metrics, mean/std across seeds, and paired slide-cluster bootstrap intervals
for comparisons against the supervised baseline and for
projection-versus-frozen-head contrasts. Bootstrap resampling draws whole
slides within each hospital and uses the same sampled patches for each method
within a replicate. Replicates with undefined metrics are excluded and their
valid count is reported. The analyzer also reports calibration and
morphology-match diagnostics and creates a shareable HTML report with scalable
SVG plots. A single completed run can be explored, but its intervals do not
capture run-to-run seed variability.

### 2. RePe-style hospital-direction suppression

Treat “RePe” as a representation-engineering-inspired intervention and state
the exact procedure in the paper. Freeze each trained encoder, extract
representations from **training hospitals only**, and derive a
hospital-discriminative direction as the leading direction of
between-hospital centroid variation using hospital IDs 0, 3, and 4. Project
that component out before fitting a frozen-encoder tumor head. Compare with an
unprojected frozen-encoder head and a random-direction projection, and report
tumor performance and hospital-probe accuracy before and after projection.

Do not use validation/test features or labels to estimate the direction or tune
the projection. Treat the choice of direction estimator and projection
strength as a pre-registered design decision; if it is tuned, use training
data only. Call it “RePe-style” unless the procedure matches a cited RePe
method precisely.

### Projection-strength frontier

An inference-only analysis now evaluates partial removal strengths from zero
to full removal, against matched random-direction controls. It extracts
training and validation features from completed SimCLR-family checkpoints,
fits lightweight logistic-regression tumor heads, and reports validation AUROC
against training-only hospital-probe accuracy. This makes the trade-off
visible without repeating pretraining or fine-tuning. Candidate strength
selection is validation-only; test evaluation is opt-in and limited to the
single strength selected from validation. This analysis is implemented but
has not been run, so it is not evidence that partial suppression improves
generalization.

### 3. Two class-method candidates

- **GroupDRO:** optimize worst-group training loss over the three training
  hospitals; compare with ordinary ERM. This directly tests robustness to
  hospital groups.
- **CORAL-style alignment:** align feature statistics across training
  hospitals, then use the same tumor-classification protocol.

Confirm that both methods are in the course material before implementation.
If not, substitute a method explicitly covered in class (for example, Model
Soup) and explain why it tests the same research question. These methods use
training hospital IDs only.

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

For an interpretable study, keep the official splits, ResNet-18 backbone,
classifier head, optimizer, training budget, preprocessing, and evaluation
metrics fixed across methods wherever method requirements allow. Use the same
seed set and report variability across seeds. Select hyperparameters using
training data and the held-out validation hospital only; evaluate the test
hospital once for final reporting.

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

## Work plan

The remaining seam-sensitivity analysis is tracked in [TODO.txt](./TODO.txt).
It uses completed checkpoints without additional model training, keeps the
official test hospital out of method selection, and reports slide-cluster
intervals as within-run sampling uncertainty only.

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
- S. Sagawa et al. [“Distributionally Robust Neural Networks for Group Shifts:
  On the Importance of Regularization for Worst-Case
  Generalization”](https://arxiv.org/abs/1911.08731), 2020. GroupDRO candidate.
- B. Sun and K. Saenko. [“Deep CORAL: Correlation Alignment for Deep Domain
  Adaptation”](https://arxiv.org/abs/1607.01719), 2016. CORAL candidate.
- A. Zou et al. [“Representation Engineering: A Top-Down Approach to AI
  Transparency”](https://arxiv.org/abs/2310.01405), 2023. This work is
  LLM-focused; it motivates representation-direction language but is not the
  same as this project's hospital-direction projection.

The citations are also collected in [`references.bib`](./references.bib).
This is a starting bibliography, not a systematic novelty review. Before
making a novelty claim, search specifically for pathology and histopathology
domain generalization, stain/context augmentation, hospital-invariant
representations, and feature-direction suppression, then compare the closest
methods and their evaluation protocols.
