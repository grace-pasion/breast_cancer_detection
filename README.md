# Context-Swap Learning for Breast Cancer Detection

This project implements the experiments in
[`CS674_Final_Project_Proposal.pdf`](./docs/CS674_Final_Project_Proposal.pdf). It
compares a ResNet-18 tumor classifier with five SimCLR-pretrained classifiers
on the public Camelyon17-WILDS lymph-node histopathology dataset.

The goal is to test whether keeping an image's labeled center fixed while
changing its surrounding tissue makes a classifier less sensitive to hospital-
specific context. This is a research experiment, **not a medical device or
diagnostic tool**.

## Contents

- [Experiments](#experiments)
- [RePe-style hospital-direction projection](#repe-style-hospital-direction-projection)
- [Confidence-ranked selective prediction](#confidence-ranked-selective-prediction)
- [Validation-to-test operating-point transfer](#validation-to-test-operating-point-transfer)
- [Context-instability error-risk ranking](#context-instability-error-risk-ranking)
- [Repository map](#repository-map)
- [Setup](#setup)
- [Prepare data on the CPU node](#prepare-data-on-the-cpu-node)
- [Run locally](#run)
- [Slurm training](#slurm-training)
- [Alternate-fold validation comparison](#alternate-fold-validation-comparison)
- [Hospital-direction projection-strength frontier](#hospital-direction-projection-strength-frontier)
- [Context-swap seam sensitivity](#context-swap-seam-sensitivity)
- [Hospital-conditioned context dose-response](#hospital-conditioned-context-dose-response)
- [Donor-hospital versus donor-patch variability](#donor-hospital-versus-donor-patch-variability)
- [Paired dose-response comparison](#paired-dose-response-comparison)
- [Signed context-response analysis](#signed-context-response-analysis)
- [Dose-path consistency audit](#dose-path-consistency-audit)
- [Dose-response error transitions](#dose-response-error-transitions)
- [Tests and checks](#tests-and-checks)
- [Implementation notes](#implementation-notes)
- [Completed experiment record](./docs/EXPERIMENTS.md)
- [Study proposal](./docs/PROJECT.md)
- [Paper outline](./docs/PAPER_OUTLINE.md)

## Experiments

The default run trains eight tumor-classification families:

1. **`baseline`** — ResNet-18 trained from scratch with tumor labels.
2. **`vit-baseline`** — the same ViT-Base/16 encoder used by I-JEPA, randomly
   initialized and trained directly with tumor labels. This capacity-matched
   control helps separate the value of I-JEPA pretraining from the backbone.
3. **`simclr`** — ordinary SimCLR pretraining, then supervised tumor training.
4. **`ijepa`** — I-JEPA pretraining on Camelyon17 training images, followed by
   supervised tumor training. It never uses context swaps, donor images, tumor
   labels, or hospital IDs during pretraining. The encoder is ViT-Base/16:
   224 × 224 inputs, 16 × 16 patches, 768-dimensional tokens, 12 transformer
   blocks, and 12 attention heads. The predictor uses 384-dimensional tokens
   and 12 blocks. Both use pre-normalized transformer blocks, GELU MLPs,
   fixed 2D sine-cosine positions, and LayerNorm. Four target blocks are
   sampled per image (target scale 0.15–0.20, aspect ratio 0.75–1.5); target
   blocks may overlap. Context tokens are gathered without target tokens, and
   the predictor combines these context embeddings with learned target mask
   tokens and target positions. Its predictions are trained against normalized
   full-view target-encoder embeddings with smooth-L1 loss. The target encoder
   is EMA-updated with momentum scheduled from 0.996 to 1.0. Pretraining uses
   context blocks at scale 0.85–1.0 and random resized crops (scale 0.3–1.0,
   aspect ratio 0.75–1.33), then ImageNet normalization; there is no color
   jitter, blur, or horizontal flip. The same official WILDS
   train/validation/test splits and downstream classifier/evaluation protocol
   are used for I-JEPA, the ViT control, and the other families.
5. **`same-hospital`** — SimCLR positives pair an image with one whose outer
   ring comes from a different image in the same training hospital.
6. **`cross-hospital`** — SimCLR positives pair an image with one whose outer
   ring comes from a different training hospital.
7. **`hospital-diverse`** — both positive views preserve the same center, but
   use rings from two distinct training hospitals, neither the source hospital.
8. **`morphology-matched`** — pair the original view with a context-swapped
   view whose ring donor comes from a different training hospital and has
   similar coarse 4 × 4 tissue occupancy in its ring. Matching is label-free
   and uses a seeded, training-only candidate pool; it is a coarse occupancy
   proxy, not a validated histomorphology representation.

The I-JEPA architecture follows the paper's joint-embedding, context/target
encoder, predictor, masking, and EMA design, but this is not an exact
reproduction of the paper's ImageNet-scale ViT-H/14 experiment or its full
training schedule. ViT-Base/16 is used to make the Camelyon comparison more
practical. The default experiment settings (50 pretraining epochs, 20
classifier epochs, batch size 128, and learning rate 3e-4) are shared with the
other project runs, rather than claiming the paper's ImageNet training
schedule.

For `simclr`, `ijepa`, `cross-hospital`, `hospital-diverse`, and
`morphology-matched`, the run also compares
frozen-encoder tumor heads with no projection, a training-derived
hospital-direction projection, and a random-direction projection. The standard
fine-tuned classifier is retained as a reference. Direction estimation and
hospital probes use training features only. The run summary also reports the
direct paired `ijepa` versus `vit-baseline` comparison when both are included.

### RePe-style hospital-direction projection

This is inspired by representation engineering (RePe), but is not a
reproduction of the cited, primarily LLM-focused method. For the seed-42
official WILDS split, frozen encoders produced up to 512 features per training
hospital (hospitals 0, 3, and 4). The hospital centroids were centered, and
the leading right singular vector defined a single hospital-discriminative
direction `d`. The method removes that component from each feature:

`z_projected = z - (z · d)d`

A frozen linear tumor head was trained on the projected features. Controls
were a frozen head with no projection and one with an equally sized, seeded
random direction removed. The direction was estimated from training data
only; the held-out portion of training features was used for the hospital
probe diagnostic.

The additive follow-up boosts each example's existing component along `d`:

`z_added = z + (z · d)d`

This doubles that per-example component; it does not add the same constant
vector to every feature. The encoder remains frozen and a new linear tumor
head is fitted on the transformed training features.

| Encoder / condition | Training-only hospital-probe accuracy | Validation AUROC | Test AUROC |
| --- | ---: | ---: | ---: |
| SimCLR, frozen head | 85.3% | 0.8802 | 0.8326 |
| SimCLR, hospital direction removed | 85.3% → 73.5% | 0.8807 | 0.8332 |
| SimCLR, random direction removed | 85.3% → 85.0% | 0.8801 | 0.8314 |
| Cross-hospital SimCLR, frozen head | 71.6% | 0.7821 | 0.7045 |
| Cross-hospital SimCLR, hospital direction removed | 71.6% → 48.4% | 0.7819 | 0.7026 |
| Cross-hospital SimCLR, random direction removed | 71.6% → 71.6% | 0.7821 | 0.7044 |

Thus, projection reduced the training-only probe's ability to identify
hospitals, but did not meaningfully improve tumor AUROC in these runs. The
primary validation AUROC difference-in-differences, comparing cross-hospital
and ordinary SimCLR projection effects, was -0.00061 (95% slide-cluster
bootstrap interval: -0.00122 to 0.00054). This interval includes zero. These
are single-seed results; the bootstrap reflects slide-sampling uncertainty
within the run, not variation across seeds or hospitals.

Each Camelyon17 image is 96 × 96 pixels. A context swap copies the original
image's center 32 × 32 pixels exactly and replaces every pixel outside that
center with pixels from a donor. Swaps are generated in memory; source data is
never modified. Donors for training and context-sensitivity evaluation always
come from the official training split.

The official WILDS train, out-of-distribution validation, and test splits are
used as supplied: hospitals 0, 3, and 4 for training, hospital 1 for
validation, and hospital 2 for test. No random image-level split is made.
The separate WILDS `id_val` split (33,560 patches from the training hospitals)
is intentionally unused; validation is the held-out-hospital `val` split.
Tumor labels are used only during classifier training. SimCLR pretraining uses
image pairs and I-JEPA predicts masked target embeddings, neither using tumor
labels. Hospital IDs are used for training-only donor selection and
hospital-direction analysis. Cross-hospital donor hospitals are
sampled uniformly, not in proportion to hospital dataset size. Context-
sensitivity donors are stratified evenly across training hospitals. Results
report AUROC, average precision (AUPRC), and Brier score on validation and
test, plus prediction changes and representation cosine distances across those
training-donor contexts for the same held-out center. The analysis report also
includes reliability and morphology-donor diagnostics. If a split contains
only one class, the AUROC is reported as `null` because it is undefined.

The separate `context_swap.generalization` workflow reassigns distinct
validation and test hospitals and trains on the remaining hospitals. For a
cross-hospital run it also compares layer-4-only fine-tuning, stain-style
training augmentation, stain-style SimCLR pretraining, and center-only versus
context-only image views. This is a separate run family and writes to a new,
unique run directory; it does not modify standard-run outputs.

## Repository map

- [`src/context_swap/data.py`](./src/context_swap/data.py) handles WILDS split
  metadata, context swaps, and SimCLR pair datasets.
- [`src/context_swap/train.py`](./src/context_swap/train.py) contains
  pretraining, classifier training, evaluation, and prediction export.
- [`src/context_swap/generalization.py`](./src/context_swap/generalization.py)
  implements hospital-held-out folds and the cross-hospital robustness controls.
- [`src/context_swap/seam_sensitivity.py`](./src/context_swap/seam_sensitivity.py)
  compares hard and feathered context swaps on paired validation inputs without
  retraining.
- [`src/context_swap/intervention_audit.py`](./src/context_swap/intervention_audit.py)
  compares cue masks and hard/feathered swaps on the same validation
  source-donor pairs.
- [`src/context_swap/hed_augmentation.py`](./src/context_swap/hed_augmentation.py)
  adds a training-only H&E concentration-jitter arm to a completed pilot.
- [`models.py`](./src/context_swap/models.py),
  [`losses.py`](./src/context_swap/losses.py),
  [`metrics.py`](./src/context_swap/metrics.py), and
  [`config.py`](./src/context_swap/config.py) define model and evaluation
  building blocks.
- [`aggregate.py`](./src/context_swap/aggregate.py),
  [`analyze.py`](./src/context_swap/analyze.py), and
  [`summarize.py`](./src/context_swap/summarize.py) combine completed runs and
  produce reports.
- [`selective_prediction.py`](./src/context_swap/selective_prediction.py)
  evaluates confidence-ranked errors and paired slide-bootstrap comparisons.
- [`projection_frontier.py`](./src/context_swap/projection_frontier.py)
  evaluates partial hospital-direction removal using frozen features and
  lightweight linear heads.
- [`scripts/`](./scripts) contains CPU data preparation and Slurm job scripts;
  [`tests/test_core.py`](./tests/test_core.py) contains CPU unit and integration
  tests.
- [`docs/PROJECT.md`](./docs/PROJECT.md) describes the research direction;
  [`docs/PAPER_OUTLINE.md`](./docs/PAPER_OUTLINE.md) provides a manuscript
  scaffold, and [`docs/references.bib`](./docs/references.bib) collects
  starting citations.
- [`docs/README.md`](./docs/README.md) is the navigation guide for project,
  experiment, methods, and manuscript documentation.
- [`AGENTS.md`](./AGENTS.md) contains contributor instructions, including the
  experiment-recording requirements.
- [`pyproject.toml`](./pyproject.toml) defines dependencies and
  [`uv.lock`](./uv.lock) locks their resolved versions.

## Setup

Python 3.10 or newer is required. This environment's default `python` is
3.9, so create a fresh virtual environment with an explicit supported
interpreter:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
uv sync --extra dev --locked
```

For an install without `uv`, use `python -m pip install -e ".[dev]"`; pip does
not consume `uv.lock`. Do not run environment setup or synchronization against
the virtual environment used by active jobs.

WILDS downloads Camelyon17 the first time it is run. The dataset is large;
allow sufficient disk space and time. It is stored under `data/`, which is
ignored by Git. On this host, the inherited `SSL_CERT_FILE` points to a
missing file; set it to the installed CA bundle before the first download:

```bash
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
```

## Prepare data on the CPU node

The GPU compute node has no internet access. Downloading and extraction must
finish on the CPU node before submitting training jobs. The preparation script
stages the downloaded archive and dataset under
`/home/gpasion0/nobackup/archive/context-swap/`, extracts the patches, and
checks one image from each official split. It does not train a model:

```bash
bash scripts/prepare_dataset_cpu.sh
```

This script stages and reuses `data/camelyon17_v1.0/archive.tar.gz` if it is
present; otherwise, it downloads through WILDS on the CPU node. Do not copy a
partially extracted `data/` directory to the compute node.

## Run

For a local run (for example, a small development run):

```bash
context-swap --data-dir data --output-dir outputs
```

To download/extract Camelyon17 and check one image from each official split
without training models:

```bash
context-swap --data-dir data --prepare-data-only
```

To finish the fine-tuned I-JEPA classifier from a completed pretraining
checkpoint without repeating self-supervised pretraining, provide the checkpoint
and a new output directory:

```bash
context-swap \
  --data-dir /home/gpasion0/nobackup/archive/context-swap/data \
  --output-dir /home/gpasion0/nobackup/archive/context-swap/runs/ijepa-resumed/ijepa \
  --variants ijepa \
  --seed 42 \
  --device cuda \
  --no-download \
  --resume-ijepa-checkpoint /path/to/ijepa.pt
```

This recovery path retrains the standard fine-tuned classifier and writes its
validation/test predictions and metrics; it does not resume a partially trained
classifier or run the additional frozen projection controls. Use a fresh output
directory so existing artifacts are not overwritten.

To add the frozen-head, hospital-direction, and random-direction controls to
that completed I-JEPA run without repeating pretraining or fine-tuning, point
the recovery option at the existing output directory and the original
pretraining checkpoint:

```bash
context-swap \
  --data-dir /home/gpasion0/nobackup/archive/context-swap/data \
  --output-dir /home/gpasion0/nobackup/archive/context-swap/runs/ijepa-resumed/ijepa \
  --variants ijepa \
  --seed 42 \
  --device cuda \
  --no-download \
  --resume-ijepa-controls-checkpoint /path/to/ijepa.pt
```

This adds `ijepa-frozen`, `ijepa-hospital-projected`, and
`ijepa-random-projected` results to the existing `results.json`. It requires
the completed fine-tuned I-JEPA results, and refuses to overwrite existing
control artifacts.

## Hospital-balanced classifier follow-up

The `cross-hospital-balanced` condition reuses the official cross-hospital
SimCLR checkpoint and fine-tunes only its classifier. During classifier
training, examples are sampled with replacement so hospitals 0, 3, and 4 have
equal expected sampling weight per epoch. This is a separate supplemental
condition; it is not added to the default training families and does not
repeat SimCLR pretraining.

Use the completed official run as the source, and choose a new output
directory that does not exist and is not inside the source run:

On the BYU Slurm cluster, submit the provided one-GPU job with a new run name:

```bash
sbatch scripts/hospital_balanced_classifier.slurm hospital-balanced-official-seed42
```

The job requests the `cs` QoS maximum of one day on `cs2`; actual completion
within that limit is not guaranteed. It writes scheduler logs under the
experiment archive's `logs/` directory.

For a manual run inside an existing GPU allocation, the equivalent command is:

```bash
context-swap \
  --data-dir /home/gpasion0/nobackup/archive/context-swap/data \
  --output-dir /home/gpasion0/nobackup/archive/context-swap/runs/hospital-balanced-official-seed42 \
  --variants cross-hospital \
  --classifier-epochs 20 \
  --seed 42 \
  --device cuda \
  --no-download \
  --resume-hospital-balanced-classifier-checkpoint /home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/cross-hospital/cross-hospital-simclr.pt \
  --hospital-balanced-source-run-dir /home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h
```

The new bundle contains `cross-hospital-balanced` predictions/checkpoint and
a `results.json` with the original conditions plus the new condition. Existing
artifact directories are linked from the source run; the source files are not
modified. This makes the bundle usable by the model-agnostic analyses. The
mandatory follow-up analysis checklist, including tools that still need
support for this condition, is at the top of [EXPERIMENTS.md](./docs/EXPERIMENTS.md).
The command runs only the classifier stage. Wall time depends on the compute
node; a comparable 20-epoch run took just over four hours on a B200, so a
five-hour limit is not reliable for this H100 run.

Or select experiments and adjust compute settings:

```bash
context-swap \
  --variants baseline cross-hospital \
  --pretrain-epochs 50 \
  --classifier-epochs 20 \
  --batch-size 128 \
  --num-workers 4 \
  --device auto
```

`--device auto` selects CUDA when available and CPU otherwise. To use an
already-downloaded dataset without allowing another download, pass
`--no-download`. The complete argument list is available with
`context-swap --help`.

The output directory contains:

- `results.json` — configuration and validation/test metrics for each completed
  experiment; it is updated after each pretraining family finishes.
- `<experiment>-{validation,test}-predictions.npz` — compressed, ordered sample
  IDs, hospital IDs, slide IDs, labels, and tumor probabilities for paired
  analysis.
- `<variant>-simclr.pt` — SimCLR encoder and projection-head checkpoint for
  SimCLR variants; `ijepa.pt` contains the I-JEPA encoders and predictor.
- `<variant>-classifier.pt` — fine-tuned classifier checkpoint.
- `<variant>-frozen-classifier.pt` and
  `<variant>-{hospital,random}-projected-classifier.pt` — frozen-encoder
  projection-comparison heads for selected pretrained families.

## Slurm training

The Slurm scripts request one generic GPU from the `cs3` partition per
experiment family, allow up to one day per job, run the eight families in an
`afterok` chain, use the staged no-backup
dataset, and disable network access. Each variant writes to its own directory;
an `afterok` CPU job then aggregates their metrics into
`runs/<run-name>/results.json` and writes the analysis report under
`runs/<run-name>/analysis/`. Each run uses one seed (default `42`); provide a
seed as the second argument:

After CPU data preparation and human approval to submit, queue the jobs
with:

```bash
bash scripts/submit_all.sh [run-name] [seed]
```

This command submits jobs; it is intentionally separate from data preparation.
Do not run it until the dataset is prepared and the experiment is approved.
If SimCLR pretraining completed but its downstream projection controls timed
out, and its pretraining checkpoint and stdout log are intact, continue only
the missing projection work without rerunning pretraining:

```bash
sbatch scripts/continue_simclr.slurm [run-name] [prior-simclr-job-id] [seed]
```

This recovers completed fine-tuned and frozen results from the prior log and
uses the saved encoder checkpoint for the hospital- and random-projection
classifiers. It does not resume a partially trained classifier at its exact
optimizer step.

## Alternate-fold validation comparison

The study includes one completed exploratory alternate-fold run
(`context-swap-generalization-pilot-fold4-test2-seed43`) alongside the
official seed-42 run. It is not a repeated-seed study: the training and
validation hospitals differ, and the alternate fold lacks two conditions
needed to estimate the primary interaction. No additional fold or repeated-
seed training is planned for this study. Completed results and limitations
are recorded in [`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md).

The fold-aware comparison utility reports common experiment conditions
separately for already-completed runs with distinct validation hospitals. It
computes AUROC, AUPRC, and
Brier score from validation prediction artifacts only, plus paired
slide-bootstrap intervals for each within-fold difference from the baseline.
It reports whether those baseline-relative directions agree across folds, but
does not pool fold metrics or intervals. Fold training hospitals and seeds may
differ, so this is a descriptive robustness comparison, not a cross-hospital
population estimate. Test prediction artifacts are not read.

```bash
context-swap-fold-comparison \
  --run-dirs /path/to/official-run /path/to/alternate-fold-run \
  --output-dir /path/to/new-fold-comparison \
  --bootstrap-replicates 200 \
  --seed 42
```

The runs must be complete Camelyon17-WILDS results, share the baseline and at
least one other experiment condition, and have distinct validation hospitals.
The output directory must be new. Outputs include per-fold validation metrics,
paired baseline-relative differences, direction consistency, an HTML report,
and metadata declaring that test predictions were not loaded. When the four
primary frozen-head conditions are available in a fold, the comparison also
reports the preregistered AUROC interaction
`(cross-hospital-hospital-projected - cross-hospital-frozen) -
(simclr-hospital-projected - simclr-frozen)` in
`primary_interactions.csv`. Its slide bootstrap is paired across all four
conditions within each fold. Missing conditions are listed per fold rather
than silently dropping the fold. `primary_interaction_consistency.csv` reports
whether the interaction has the same nonzero direction across estimable folds;
positive values mean projection has a more favorable AUROC effect after
cross-hospital context swapping than after ordinary SimCLR. The fold estimates
are never pooled.

The H&E concentration-jitter follow-up on the alternate fold is complete; see
the experiment record for its results.

### Primary-interaction slide influence

The leave-one-slide-out analysis uses only validation prediction sidecars to
measure how much omitting each slide changes the primary four-condition AUROC
interaction. It reports the full estimate, the range across valid slide
omissions, and the slide whose omission changes the estimate most. An omission
that leaves only one label class is recorded with `undefined_auroc`, not
silently excluded. These are influence diagnostics, not confidence intervals
or estimates of seed-to-seed or hospital-population uncertainty.

```bash
context-swap-slide-influence \
  --run-dir /path/to/official-run \
  --output-dir /path/to/new-slide-influence \
  --dose-response-dir /path/to/official-run/dose-response
```

The run must contain validation predictions for all four primary interaction
conditions. With `--dose-response-dir`, the command pairs validation rows in
`predictions.csv` against each model's original-context predictions and checks
sample, label, slide, hospital, and probability-change alignment. Test rows
are excluded. The paired-prediction CSV is patch-level; the separate
`context_response_by_slide.csv` aggregates signed/absolute probability changes
and thresholded error changes by source slide, donor condition, and dose.
Errors use a fixed probability threshold of 0.5; an error change of −1 means
corrected, +1 newly incorrect, and 0 unchanged. The SVG shows the primary
interaction's leave-one-slide-out values and the distribution of slide-level
absolute probability changes across doses for the four primary models. Its
context-response dots average donor modes/hospitals within each slide, while
the CSV preserves donor strata.

Outputs are
`primary_interaction_leave_one_slide_out.csv`,
`primary_interaction_influence_summary.csv`,
`context_response_paired_predictions.csv`,
`context_response_by_slide.csv`, `slide_influence_context_response.svg`, and
`run_metadata.json`. The output directory must be new. Record analysis runs in
[`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md). Context-response summaries are
descriptive for the sampled validation patches, donors, and single training
seed; they are not confidence intervals or causal estimates.

For future runs, record the exact checkout and Python environment before
submission (`git rev-parse HEAD`, `git status --short`, `python --version`, and
`python -m pip freeze`) alongside the run name. `results.json` stores the
experiment configuration and seed, but not a complete environment snapshot.

If jobs are already submitted from this checkout, leave their source files,
configuration, Slurm scripts, Python environment, and output directories
unchanged until the full `afterok` chain—including analysis—has finished.
Queued jobs may read files from the checkout when they start. Documentation
and tests do not alter the run; for other code work, use a separate
worktree/copy and distinct output paths.

For a selected subset of variants, aggregate and analyze the completed
per-variant outputs with:

```bash
python -m context_swap.analyze \
  --run-dir /path/to/run \
  --variants baseline simclr same-hospital cross-hospital hospital-diverse
```

The analyzer checks completion and sample/label/hospital/slide alignment for
the selected completed run. It writes a local
`analysis-report.html`, crisp SVG charts for validation/test performance,
paired method effects, per-hospital performance, context sensitivity, Brier
scores, reliability diagrams, and the morphology-donor audit, plus CSVs with
per-condition results. Paired contrasts are each method against the supervised
baseline, plus hospital/random projection against its matching frozen-encoder
head. Bootstrap intervals resample whole slides within each hospital; all
patches on a selected slide are retained together, and paired methods use the
same sampled slide clusters. Replicates with undefined AUROC/AUPRC are
excluded, with valid replicate counts reported. These intervals describe
within-run slide-sampling uncertainty only; they do not represent training-seed
variability.
The primary comparison is the validation AUROC interaction between
cross-hospital context swapping and hospital-direction projection, using
frozen-encoder heads. AUPRC, test metrics, per-hospital results, and context
sensitivity are secondary; the test hospital is for final reporting, not
method selection. `primary_comparison.csv` reports the paired
slide-cluster bootstrap interval for that interaction. Calibration-bin CSVs
contain per-seed and across-seed reliability data; morphology-match CSVs report
the matched and same-donor-hospital random descriptor distances, plus
source/donor-hospital pair counts. These donor diagnostics are descriptive
training-pool audits, not inferential tests or evidence of semantic histology
matching.

## Hospital-direction projection-strength frontier

This inference-only analysis extends full hospital-direction removal and
random-direction controls with partial removal strengths. It extracts features
once per frozen SimCLR encoder, estimates the hospital direction from sampled
training features only, and fits a lightweight logistic-regression tumor head
for each direction/strength pair. It does not pretrain or fine-tune an encoder.
The default strengths are 0, 0.25, 0.5, 0.75, and 1; strength 0 leaves
features unchanged, while strength 1 removes the full component.

The initial sweep evaluates validation only. The SVG plots validation AUROC
against hospital-probe accuracy, and the CSV includes AUROC, AUPRC, Brier
score, and the fraction of training-feature variance removed. Choose a
candidate strength from validation before optionally running a final test
evaluation. Test metrics are calculated only for that explicitly selected
strength and its matched random-direction control; the program never chooses
a strength from test results.

```bash
.venv/bin/python -m context_swap.projection_frontier \
  --data-dir /path/to/camelyon17-data \
  --run-dir /path/to/completed-run \
  --output-dir /path/to/new-projection-frontier \
  --variants simclr cross-hospital \
  --sample-count 512 \
  --device cpu \
  --seed 42
```

By default, the tool uses up to 512 training features per hospital and 512
validation patches. Use `--sample-count 0` for the full validation split.
Checkpoint files are found under either
`<run-dir>/<variant>/<variant>-simclr.pt` or
`<run-dir>/<variant>-simclr.pt`. To evaluate a validation-selected strength
on the test hospital, use a fresh output directory and pass, for example,
`--test-strength 0.5`; this evaluates only that strength for the hospital and
random directions. Outputs are `projection_frontier.csv`,
`projection_frontier.svg`, and `run_metadata.json`. The output directory must
not already exist. Test evaluation is omitted unless `--test-strength` is
provided.

## Joint context and projection analysis

This inference-only analysis tests whether hospital-direction projection
changes sensitivity to spatial context. For each frozen SimCLR-family encoder,
it fits lightweight logistic-regression heads on training features projected
at strengths 0, 0.5, and 1, using both the training-derived hospital direction
and a matched random direction. On the validation hospital, it compares
original images with hard-swapped and 4-/8-pixel feathered context views.
Each validation source and training-only donor pair is reused across every
direction, strength, and context condition. Tumor labels are used to fit heads
on the training split only; validation labels are used only for metrics. The
test split is not evaluated and no model is trained.

Run on a completed training run containing `simclr-simclr.pt` and
`cross-hospital-simclr.pt` checkpoints:

```bash
.venv/bin/python -m context_swap.context_projection \
  --data-dir /path/to/camelyon17-data \
  --run-dir /path/to/completed-run \
  --output-dir /path/to/new-context-projection-analysis \
  --sample-count 512 \
  --bootstrap-replicates 500 \
  --device cpu \
  --seed 42
```

The analysis reports AUROC, Brier score, and mean absolute probability change
with paired validation-slide bootstrap intervals. `context_effects.csv`
compares each swapped condition with the original view at the same projection
strength. `context_projection_interactions.csv` reports the difference in
context effects between each nonzero strength and strength zero; for
probability sensitivity, negative values indicate less change under the
context intervention. Outputs also include aligned `predictions.csv`,
`context_projection_metrics.csv`, and `run_metadata.json`. Intervals quantify
validation-slide sampling uncertainty conditional on the selected checkpoints,
source patches, and donor patches; they do not estimate training-seed or
hospital-population uncertainty. The output directory must not already exist.

## Context-swap seam sensitivity

This inference-only analysis compares the same validation source patches and
training-only donor patches under the original image, a hard context swap, and
4- or 8-pixel feathered boundaries. The labeled 32 x 32 center is copied
unchanged in every swapped view. Donors are selected once per source and
training donor hospital, then reused for both frozen SimCLR and frozen
cross-hospital checkpoints and all seam conditions. Donor labels are not used;
the test split is not evaluated.

Run it on a completed run containing `simclr-frozen` and
`cross-hospital-frozen` checkpoints:

```bash
.venv/bin/python -m context_swap.seam_sensitivity \
  --data-dir /path/to/camelyon17-data \
  --run-dir /path/to/completed-run \
  --output-dir /path/to/new-seam-sensitivity \
  --sample-count 512 \
  --bootstrap-replicates 500 \
  --device cpu \
  --seed 42
```

The default 512 validation centers are sampled deterministically; use
`--sample-count 0` for the full validation split. The same slide-cluster
bootstrap resamples are paired across models and conditions. Outputs are
`predictions.csv`, `seam_metrics.csv`, `seam_paired_changes.csv`,
`seam_sensitivity.svg`, and `run_metadata.json`. Intervals quantify
within-validation-slide sampling uncertainty only, conditional on the selected
source patches and donors; they do not capture training-seed or
hospital-population uncertainty. A change under feathering flags seam
sensitivity but does not prove that the hard swap is the only artifact.

## Official-split center/context cue reliance

This inference-only diagnostic applies center-only and context-only masks to
the same official validation patches and evaluates the existing
`simclr-frozen`, `simclr-hospital-projected`, `cross-hospital-frozen`, and
`cross-hospital-hospital-projected` checkpoints. It uses no training data for
fitting, does not retrain models, and does not evaluate the test split. The
default is a deterministic sample of 512 validation patches.

Run it on a completed official-split run containing all four checkpoints:

```bash
context-swap-cue-reliance \
  --data-dir /path/to/camelyon17-data \
  --run-dir /path/to/completed-run \
  --output-dir /path/to/new-cue-reliance \
  --sample-count 512 \
  --bootstrap-replicates 500 \
  --device cpu \
  --seed 42
```

The center-only view preserves the 32 x 32 center and fills the ring with its
visible center's per-channel mean. The context-only view preserves the ring
and fills the center with the visible ring's per-channel mean. These artificial
masked views are cue-reliance perturbations, not standalone natural-image
performance estimates. Outputs include aligned `predictions.csv`,
slide-bootstrap `cue_metrics.csv` and `cue_paired_changes.csv`,
class- and slide-stratified error transitions, `cue_reliance.svg`, and
`run_metadata.json`. Intervals quantify within-validation-slide sampling
uncertainty for the selected checkpoints and patches; they do not capture
training-seed or hospital-population uncertainty. Paired changes are
comparison minus original: positive AUROC/AUPRC and negative Brier changes
favor the masked condition, while probability-change results describe
sensitivity rather than benefit. Use `--sample-count 0` for the full
validation split. The command refuses to overwrite an existing output
directory.

On the cluster, submit the one-GPU inference job with a distinct output run
name:

```bash
sbatch scripts/cue_reliance.slurm \
  context-swap-resub-b200-20261122-5h \
  cue-reliance-official-seed42-20261206-512 \
  512
```

## Matched cue-mask and context-swap intervention audit

This inference-only audit evaluates the same official validation patches and
training-hospital donors under original, center-only, context-only, hard-swap,
and 4-/8-pixel feathered-swap views. It uses the four frozen SimCLR and
cross-hospital checkpoints, does not train models, and never reads the test
split. The identical source/donor pairs are shared across models and
conditions; metrics are reported separately for donors from hospitals 0, 3,
and 4.

```bash
context-swap-intervention-audit \
  --data-dir /path/to/camelyon17-data \
  --run-dir /path/to/completed-official-run \
  --output-dir /path/to/new-intervention-audit \
  --sample-count 512 \
  --bootstrap-replicates 500 \
  --device cpu \
  --seed 42
```

Outputs are `predictions.csv`, `audit_metrics.csv`, `paired_changes.csv`,
`intervention_audit.svg`, and `run_metadata.json`. Paired changes compare each
condition with the original image, using shared validation-slide bootstrap
resamples. Mean-filled cue views are artificial perturbations; feathering
contrasts diagnose sensitivity to the context-swap boundary. Neither is a
causal test, and intervals describe slide sampling within the selected run,
not variation across training seeds or hospitals. The command refuses to
overwrite an existing output directory.

## Hospital-conditioned context dose-response

Evaluate completed classifier checkpoints without retraining. The analysis
keeps each held-out patch's center and label fixed, then replaces nested,
outer-to-inner portions of its context with donors from one training hospital
at a time. It compares random donors with the existing coarse 4 × 4
tissue-occupancy-matched donors. The default requested doses are 0%, 25%, 50%,
75%, and 100%; the output also records the realized pixel fractions because
the image is replaced in whole concentric shells. For each same patch, it
reports AUROC, AUPRC, Brier score, calibration-in-the-large, calibration
slope, absolute probability change, and feature cosine distance from the
original prediction. Reliability bins use fixed equal-width probability
intervals; their mean predicted probability and observed positive rate include
paired whole-slide bootstrap intervals.

Run this on a completed standard run or hospital-fold run that contains
`baseline` and `cross-hospital` classifier checkpoints. Fold membership is
reconstructed from `fold_metadata.json`; standard runs use the official WILDS
splits. The default is a deterministic sample of 512 patches per held-out
hospital to keep inference costs bounded; use `--sample-count 0` for the full
split. The command does not submit jobs or train models:

```bash
context-swap-dose-response \
  --data-dir /path/to/camelyon17-data \
  --run-dir /path/to/completed-run \
  --output-dir /path/to/completed-run/dose-response
```

Use `--models baseline cross-hospital cross-hospital-hospital-projected` to
include additional saved variants, `--splits test` to limit evaluation to the
test hospital, `--device cpu` to avoid GPU use, or
`--bootstrap-replicates 500` to set the number of slide-bootstrap resamples.
Use `--donor-replicates 5` to repeat donor selection five times; the default
is one draw.
The command refuses to overwrite an existing output directory. It writes
`metrics.csv` with 95% percentile intervals and valid-replicate counts for
AUROC, AUPRC, Brier score, calibration-in-the-large, calibration slope,
probability change, and feature distance; `reliability_bins.csv` reports
fixed-bin mean probabilities and observed rates with slide-bootstrap
intervals. `dose-response-calibration.svg` plots calibration-in-the-large
(ideal 0) and slope (ideal 1) across context doses. It also writes
`predictions.csv` with source and donor sample/slide IDs,
`donor_sensitivity.csv` with mean, standard deviation, minimum, and maximum
across donor draws, `dose-response-auroc.svg`, and `run_metadata.json`. Each
donor draw keeps the selected donor fixed across doses; slide-bootstrap
resamples are shared across models, draws, doses, and donor conditions within
each split. Donor-draw summaries are descriptive, not confidence intervals.
The SVG plots the mean AUROC across draws, the individual donor-draw estimates,
and each draw's slide-bootstrap interval. `donor_sensitivity.csv` reports
variation across draws. Slide-bootstrap intervals quantify
within-hospital slide-sampling uncertainty only; they are conditional on the
sampled patches and selected donor patches and do not capture training-seed or
hospital-population uncertainty. The existing pilot files predate this
feature; rerun the analysis to generate intervals and donor summaries.

### Donor-hospital versus donor-patch variability

The existing donor-draw summary reports variation across selected donor
patches, but does not separate that variation from differences among donor
hospitals. This analysis reuses the alternate-fold repeated-donor
`predictions.csv`. For each held-out patch, model, donor mode, and dose, it
decomposes variation in absolute probability change into a donor-hospital
component and a within-hospital donor-patch component. It also writes
per-patch hospital-specific response summaries and paired model contrasts.

```bash
context-swap-donor-variability-decomposition \
  --predictions-csv /path/to/alternate-fold/dose-response-donor-repeats/predictions.csv \
  --output-dir /path/to/new-donor-variability-decomposition
```

Aggregate intervals use paired held-out-slide bootstrap resamples shared
across models, modes, doses, and components. The alternate-fold artifact has
only three donor-patch selections per donor hospital, so the decomposition is
descriptive: slide-bootstrap intervals are conditional on those selected
draws and do not estimate variability across a wider hospital population or
a fresh set of donor-patch selections. The output metadata records the
variance-component estimator and these limitations.
At full random-donor replacement in the saved alternate-fold sample, the
donor-patch variance component was 0.1757 for baseline and 0.0965 for
cross-hospital; corresponding donor-hospital components were 0.0275 and
0.0329. The paired donor-patch component difference was −0.0792 (95%
slide-bootstrap interval [−0.1151, −0.0632]), while the donor-hospital
component difference was +0.0054 ([−0.0107, +0.0114]). Treat these as
descriptive results conditional on the three selected donor draws. At
intermediate doses the hospital share varied, so this full-dose pattern is
not dose-invariant. Full details are in
[`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md).

To calculate calibration diagnostics from an existing dose-response
`predictions.csv` without loading images, checkpoints, or running inference:

```bash
context-swap-calibration \
  --predictions-csv /path/to/dose-response/predictions.csv \
  --output-dir /path/to/new-calibration-summary \
  --splits validation
```

By default this uses all model conditions in the file and 500 paired
whole-slide bootstrap replicates. It writes calibration metrics,
fixed-bin reliability summaries, and `dose-response-calibration.svg`.

To compare ordinary SimCLR and cross-hospital context sensitivity on the same
source patches, donor selections, and replacement doses, analyze the saved
dose-response predictions without loading images or running inference:

```bash
context-swap-dose-response-comparison \
  --predictions-csv /path/to/dose-response/predictions.csv \
  --output-dir /path/to/new-dose-response-comparison
```

The paired difference is `cross-hospital − SimCLR` in mean absolute
per-patch probability change from each model's original-context prediction.
Negative values indicate smaller prediction shifts for cross-hospital
training. Results are reported by donor hospital and pooled across donor
hospitals, dose, and donor mode. Validation is the primary comparison; test
rows are explicitly marked `descriptive_only`. The 95% intervals use paired
whole-slide bootstrap resamples, shared across models and conditions, and are
conditional on the selected patches and donor draws. The output directory must
be new. Outputs are `paired_dose_response.csv`,
`paired_dose_response.svg`, and `run_metadata.json`. To restrict the analysis
to random donors, pass `--donor-modes random`; use `--splits validation` to
omit test results. Record a completed analysis run in
[`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md).
Before writing outputs, the command verifies aligned original sample IDs and
split metadata, paired donor sample/slide selections across models and doses,
complete source-patch coverage, and a consistent donor/replicate/dose grid
across requested splits and modes. The metadata records the estimand,
percentile interval, confidence level, bootstrap seed and replicate count, and
the shared slide-resampling scheme.

On the official seed-42 validation split, the cross-hospital-minus-SimCLR
shift was −0.0671 (95% paired slide-bootstrap interval [−0.0951, −0.0116])
at 74.2% realized random-donor replacement. Test estimates were mixed and are
descriptive only; this measures prediction sensitivity, not accuracy or
generalization across hospitals. Full results are in the
[experiment record](./docs/EXPERIMENTS.md).

### Signed context-response analysis

Absolute probability shifts measure response magnitude, but can hide whether
replacement context systematically pushes tumor probabilities up or down.
This analysis reuses paired saved predictions and reports
`context probability - original-context probability`. Positive values raise
the predicted tumor probability; negative values lower it. Summaries are
stratified by donor hospital, donor mode, dose, and true label, with a pooled
label row. Direction fractions distinguish consistent signed shifts from
positive and negative responses that cancel in the mean.

```bash
context-swap-signed-context-response \
  --predictions-csv /path/to/dose-response/predictions.csv \
  --output-dir /path/to/new-signed-context-response
```

The command writes patch/donor-level signed shifts, model-specific
summaries, paired cross-hospital-minus-SimCLR contrasts, an SVG, and metadata.
Intervals use shared paired held-out-slide bootstrap resamples. Validation is
primary; test results are descriptive only. Directional consistency is the
fraction of nonzero shifts in the more frequent direction and is undefined
when all shifts are zero. Label-stratified bootstrap intervals omit replicates
with no observations for that label. These summaries are conditional on the
selected patches and donor draws, not uncertainty across training seeds or a
hospital population. No model training, image loading, or inference is
performed.

### Dose-path consistency audit

Dose-wise averages can conceal patches whose predictions reverse direction
as more context is replaced. This CPU-only analysis reuses paired saved
predictions to summarize each patch/donor trajectory across the complete
saved dose grid:

```bash
context-swap-dose-path-consistency \
  --predictions-csv /path/to/dose-response/predictions.csv \
  --output-dir /path/to/new-dose-path-consistency
```

It reports the trajectory's signed and absolute endpoint shift, total
variation across adjacent doses, path efficiency (absolute endpoint shift
divided by total variation), direction-reversal count, and non-monotone
fraction. Zero-response trajectories are reported separately; efficiency
and non-monotone status are undefined for those trajectories. Reversals
ignore increments within the numeric tolerance. The analysis measures
non-monotonicity rather than assuming a smooth or monotone dose response.

Summaries and paired cross-hospital-minus-SimCLR contrasts are stratified by
donor hospital, donor mode, and true label, with pooled summaries. Intervals
use paired held-out-slide bootstrap resamples; validation is primary and test
results are descriptive only. Outputs include per-patch paths, per-dose
responses, a validation figure, and run metadata. Estimates are conditional
on the selected patches and donor draws, not variation across training seeds
or a hospital population. No model training, image loading, or inference is
performed.

At full random-donor replacement on the official validation split, pooled
mean total variation was 0.6280 for SimCLR and 0.5271 for cross-hospital
(paired difference −0.1009; 95% slide-bootstrap interval
[−0.1470, −0.0101]). The non-monotone path fraction was 0.6228 and 0.6743,
respectively (paired difference +0.0522, [+0.0198, +0.0703]). The path-
efficiency contrast included zero. This suggests lower cumulative shift but
more irregular individual paths for cross-hospital in this sample; it is not
an accuracy result. See the [experiment record](./docs/EXPERIMENTS.md).

### Dose-response error transitions

The paired probability-shift comparison measures how far predictions move,
not whether a patch becomes correct or incorrect. This CPU-only analysis
reuses the same saved predictions and pairing checks to classify every
patch-by-donor-draw observation as `correct_to_incorrect`,
`incorrect_to_correct`, or `unchanged`, at the existing 0.5 probability
threshold. It also reports the counterfactual error rate.

```bash
context-swap-dose-response-error-transitions \
  --predictions-csv /path/to/dose-response/predictions.csv \
  --output-dir /path/to/new-dose-response-error-transitions
```

Outputs include patch-level transitions, model-specific rates, paired
cross-hospital-minus-SimCLR contrasts, a validation plot, and run metadata.
Rates are summarized by dose, donor hospital (plus pooled), donor mode, and
model. Paired 95% percentile intervals resample held-out slides with the same
slide draws for both models and all conditions. Validation is primary; test
results are descriptive only. No model training, image loading, or inference
is performed. The command rejects unpaired predictions and incomplete source
sample or donor/dose grids. Record completed analysis runs in
[`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md).

The first GPU pilot completed for
`context-swap-generalization-pilot-fold4-test2-seed43` (training seed 43,
validation hospital 4, test hospital 2). It evaluated 512 held-out patches per
split with the baseline and cross-hospital classifiers. The saved metrics show
that dose effects vary by model, held-out hospital, and donor condition; this
single-fold sample is exploratory, not evidence of broad hospital
generalization. See the
[paper outline](./docs/PAPER_OUTLINE.md#exploratory-context-dose-response-pilot)
for the pilot summary and its limitations.

For a bounded GPU run through Slurm (one GPU, 512 patches per held-out
hospital), first ensure the experiment log directory exists, then submit:

```bash
mkdir -p /home/gpasion0/nobackup/archive/context-swap/logs
sbatch --partition=cs3 --qos=cs scripts/dose_response.slurm \
  context-swap-generalization-pilot-fold4-test2-seed43 512
```

The job script checks the completed checkpoints and staged dataset, refuses to
overwrite an existing dose-response output, and writes the normal Slurm logs
under the experiment root.

## Confidence-ranked selective prediction

This inference-only analysis asks whether a model's confidence can identify
which predictions are most likely to be wrong on an unseen hospital. It uses
completed predictions in `results.json`; it does not train models, tune
confidence thresholds, or select models from test results. The default models
are `baseline`, `simclr`, and `cross-hospital`, and the default splits are
validation and test. Models must have aligned sample, hospital, slide, and
label IDs within each split.

Confidence is `max(p, 1 - p)`, with positive predictions at `p >= 0.5`.
Selective error rate is reported at 5%-increment coverage levels from 5% to
100%. Predictions tied at the confidence cutoff are averaged as uniform
random selections instead of being assigned an arbitrary order. The empirical
area under the risk-coverage curve (AURC) averages expected error over all
retained prefixes with the same tie handling. Paired comparisons report
model-minus-baseline differences; negative differences indicate lower
selective error or AURC for the comparison model.

The analysis resamples whole slides with replacement within each hospital and
uses the same resampled examples for every model in a paired comparison.
Intervals describe within-run slide-sampling uncertainty only; they do not
capture training-seed or hospital-population uncertainty. Test results are
descriptive and do not support claims about a population of hospitals or
clinical utility.

```bash
context-swap-selective-prediction \
  --run-dir /path/to/completed-run \
  --output-dir /path/to/new-selective-prediction \
  --models baseline simclr cross-hospital \
  --splits validation test \
  --bootstrap-replicates 500 \
  --seed 42
```

The output directory must be new. The analysis writes `selective_metrics.csv`
with risk-coverage estimates and slide-bootstrap intervals,
`paired_comparisons.csv` with paired differences from baseline,
`risk-coverage.svg`, and `run_metadata.json` with the metric definitions,
input run, and uncertainty limitations.

## Context-instability error-risk ranking

This analysis asks whether a patch's prediction instability across donor
hospitals identifies errors that the original prediction's confidence ranking
misses. It reuses the saved dose-response `predictions.csv`: each patch's
instability is the mean absolute probability change across full-context random
donor replacements, with no model training or inference. It compares retaining
the highest-confidence patches, retaining the lowest-instability patches, and
a tie-aware random-retention baseline. Validation is primary; test estimates
are descriptive only.

Risk-coverage and AURC comparisons use the existing 0.5 prediction threshold
and tie-aware selective-prediction calculations. Slide-bootstrap intervals
resample whole source slides within hospital; paired differences are
instability minus confidence, so negative values favor instability ranking.
Intervals describe within-run slide-sampling uncertainty, not variation across
training seeds or hospitals.

```bash
context-swap-context-instability \
  --predictions-csv /path/to/dose-response/predictions.csv \
  --output-dir /path/to/new-context-instability \
  --splits validation test \
  --bootstrap-replicates 500 \
  --seed 42
```

The analysis requires paired SimCLR and cross-hospital predictions, aligned
source patches and donor selections, and validation data. It writes
`per_patch_instability.csv`, `instability_metrics.csv`,
`instability_vs_confidence.csv`, `risk_coverage.svg`, and `run_metadata.json`.
The validation ranking comparisons are the primary estimates; test results
must not be used for model selection.

For a donor-specific follow-up, the audit below checks whether pooling donor
hospitals hides context-specific risk or whether instability adds error signal
within fixed confidence bands:

```bash
context-swap-donor-instability-audit \
  --predictions-csv /path/to/dose-response/predictions.csv \
  --output-dir /path/to/new-donor-instability-audit \
  --splits validation test \
  --bootstrap-replicates 500 \
  --seed 42
```

It compares per-donor and pooled instability rankings with confidence using
paired slide-bootstrap intervals. It also reports the AUROC of instability for
distinguishing errors within confidence bands `[0.5, 0.6)`, `[0.6, 0.7)`,
`[0.7, 0.8)`, `[0.8, 0.9)`, and `[0.9, 1.0]`; values above 0.5 indicate that
errors tend to have higher instability within that band. Bands without both
correct and incorrect predictions are explicitly marked as unevaluable.
Outputs are `donor_instability_metrics.csv`,
`donor_instability_comparisons.csv`, `confidence_stratified_auc.csv`, and
`run_metadata.json`. Validation is primary; test estimates are descriptive.

## Layer-wise training-only representation probes

This inference-only diagnostic compares hospital information and tumor-label
signal across ResNet-18 stages or sampled I-JEPA transformer blocks. It samples
up to 512 training patches per hospital by default, extracts features from the
official training split only, and fits lightweight logistic probes. Probe
training and evaluation partitions hold out complete `(hospital, slide)` groups;
the same deterministic split is used for every checkpoint. The output is a
descriptive single split, not uncertainty across training seeds or hospitals.
Validation and test examples are never accessed.

```bash
context-swap-representation-probes \
  --data-dir data \
  --output-dir /path/to/new-representation-probes \
  --checkpoint simclr=/path/to/simclr-classifier.pt \
  --checkpoint cross-hospital=/path/to/cross-hospital-classifier.pt \
  --max-samples-per-hospital 512 \
  --device cpu
```

Each checkpoint argument is `MODEL_NAME=PATH`; include one or more trained
classifier checkpoints. The output directory must be new. Outputs are
`layer_probe_metrics.csv` (hospital and tumor balanced accuracy and ROC AUC by
layer, including probe convergence and iteration counts),
`sample_manifest.csv` (selected sample and slide assignments), and
`run_metadata.json` (checkpoint provenance, split, and limitations). The
analysis uses no classifier or encoder training; only the CPU logistic probes
are fitted.

## Validation-to-test calibration transfer

This analysis asks whether calibration learned from the held-out validation
hospital carries over to the held-out test hospital. For every condition in a
completed run, it fits one positive temperature by minimizing binary
negative log-likelihood on validation probabilities and labels, then freezes
that temperature before loading test predictions. Temperature scaling is
strictly monotonic, so AUROC and AUPRC must remain unchanged; the analysis
checks this. Test calibration is reported with Brier score, negative
log-likelihood, and 10-bin expected calibration error (ECE), alongside
AUROC/AUPRC. This one-parameter calibrator changes confidence but has no
intercept, so it cannot correct a pure class-prevalence shift.

```bash
context-swap-calibration-transfer \
  --run-dir /path/to/official-run \
  --output-dir /path/to/new-calibration-transfer \
  --bootstrap-replicates 500 \
  --seed 42
```

The output directory must be new. `calibration_transfer_metrics.csv` reports
raw and validation-calibrated test metrics, their paired differences, and
95% slide-cluster bootstrap intervals; `validation_calibrators.csv` records
the fitted temperatures and validation fit details; `test_reliability_bins.csv`
contains raw and calibrated test reliability data; and `run_metadata.json`
records the protocol and limitations. Bootstrap resampling keeps each test
slide together and reuses the same resampled slides for raw/calibrated
comparisons. Intervals are conditional on each validation-fitted temperature
and describe this validation/test hospital pair only, not hospitals broadly.
Test labels are not used to fit the calibrators or select a method.

On the official seed-42 run, test Brier, NLL, and ECE point estimates improved
in all 18 conditions; paired 95% intervals excluded zero in 12, 9, and 6
conditions, respectively. AUROC and AUPRC were unchanged. Validation and test
each covered 10 slides with 50% positive prevalence. This is evidence for this
hospital-1-to-hospital-2 transfer only, not a claim about hospitals generally;
full results and limits are in [`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md).

## Validation-to-test operating-point transfer

This analysis chooses one probability threshold per model on the validation
hospital to meet a prespecified sensitivity target (default 95%), then freezes
those thresholds before evaluating the test hospital. It reports validation
thresholds and achieved sensitivity, test sensitivity/specificity/precision,
test confusion counts, and paired test differences from the baseline. This
patch-level operating-point analysis is a research comparison, not a clinical
threshold or diagnostic recommendation.

```bash
context-swap-operating-point-transfer \
  --run-dir /path/to/official-run \
  --output-dir /path/to/new-operating-point-transfer \
  --target-sensitivity 0.95 \
  --bootstrap-replicates 500 \
  --seed 42
```

By default, the analysis compares `baseline`, `simclr`, and `cross-hospital`.
It reads saved predictions only, with no training or model inference. Paired
slide-cluster bootstrap replicates resample validation and test slides
independently, refit each model's threshold on each validation resample, and
evaluate it on the corresponding test resample. Replicates missing either
label class are excluded. The outputs are
`operating_point_transfer.csv` (thresholds, test metrics, confusion counts,
and intervals), `paired_test_differences.csv`, and `run_metadata.json`.
Threshold selection uses validation labels only; test labels are not used to
choose thresholds. Intervals are conditional on the trained models and this
validation/test hospital pair and do not estimate variability across seeds or
hospitals. On the official seed-42 split, all three models reached 0.9500
validation sensitivity. Test sensitivity / specificity / precision were
0.5578 / 0.8666 / 0.8070 for baseline, 0.6139 / 0.9180 / 0.8821 for SimCLR,
and 0.2297 / 0.9173 / 0.7352 for cross-hospital. These single-pair results
illustrate a thresholded sensitivity/specificity tradeoff, not broad or
clinical performance; full paired intervals and confusion counts are in
[`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md).

## Tests and checks

Run the unit and CPU integration tests and check Python lint:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest
.venv/bin/ruff check src tests
```

The tests use small in-memory image splits; they do not download Camelyon17.
The test command disables CUDA so the integration test exercises its CPU path.
To check the command-line interface without starting a download:

```bash
context-swap --help
```

## Implementation notes

- The ResNet-18 encoder is initialized from scratch; no external pretrained
  weights are downloaded.
- SimCLR uses two independently augmented views for ordinary pretraining. For
  context-swap pretraining, donor-ring replacement happens before the same
  label-preserving flips, rotations, and mild color jitter. Hospital-diverse
  pairs use two rings from distinct non-source training hospitals.
- Morphology-matched donors are selected from a seeded pool sampled evenly
  across non-empty training hospitals. A 4 × 4 grid records coarse ring tissue
  occupancy using a fixed pixel threshold; the nearest eight candidates in a
  uniformly selected non-source hospital are eligible donors. This simple
  rule is a pre-specified proxy and must not be described as semantic
  histology matching.
- Hospital-direction estimation uses only training images and hospital IDs.
  Projection variants freeze the pretrained encoder and train a tumor head;
  the unprojected fine-tuned classifier remains a separate reference.
- The classifier is trained on the original training images and their
  original tumor labels for every variant.
- Hospital IDs are read from WILDS metadata. If the expected hospital field or
  eligible donor group is missing, the program stops with an explicit error
  rather than silently mixing splits or falling back to another sampling rule.
- Training and evaluation are seeded for repeatability. GPU kernels and
  multi-worker data loading can still introduce small run-to-run differences.