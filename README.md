# Context-Swap Learning for Breast Cancer Detection

This project implements the experiments in
[`CS674_Final_Project_Proposal.pdf`](./CS674_Final_Project_Proposal.pdf). It
compares a ResNet-18 tumor classifier with three SimCLR-pretrained classifiers
on the public Camelyon17-WILDS lymph-node histopathology dataset.

The goal is to test whether keeping an image's labeled center fixed while
changing its surrounding tissue makes a classifier less sensitive to hospital-
specific context. This is a research experiment, **not a medical device or
diagnostic tool**.

## Experiments

The default run trains all four proposed variants:

1. **`baseline`** — ResNet-18 trained from scratch with tumor labels.
2. **`simclr`** — ordinary SimCLR pretraining, then supervised tumor training.
3. **`same-hospital`** — SimCLR positives pair an image with one whose outer
   ring comes from a different image in the same training hospital.
4. **`cross-hospital`** — SimCLR positives pair an image with one whose outer
   ring comes from a different training hospital.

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
Labels are used only during classifier training. SimCLR pretraining uses image
pairs, not tumor labels. Results report AUROC and average precision (AUPRC) on
validation and test, plus mean absolute prediction change across several
training-donor contexts for the same held-out center. If a split contains only
one class, the AUROC is reported as `null` because it is undefined.

## Setup

Python 3.10 or newer is required. This environment's default `python` is
3.9, so create the virtual environment with an explicit supported interpreter:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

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
  variant; it is updated after each variant finishes.
- `<variant>-simclr.pt` — SimCLR encoder and projection-head checkpoint for
  pretrained variants.
- `<variant>-classifier.pt` — final classifier checkpoint.

## Slurm training

The Slurm scripts use one H200 on `m13h` per variant, run the four variants in
an `afterok` chain, use the staged no-backup dataset, and disable network
access. Each variant writes to its own directory; the final job aggregates
their metrics into `runs/<run-name>/results.json`.

After CPU data preparation and human approval to submit, queue the four jobs
with:

```bash
bash scripts/submit_all.sh [run-name]
```

This command submits jobs; it is intentionally separate from data preparation.
Do not run it until the dataset is prepared and the experiment is approved.

## Tests

Run the unit and CPU integration tests:

```bash
CUDA_VISIBLE_DEVICES='' pytest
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
  context-swap pretraining, the second view is formed by replacing the
  surrounding ring before the same label-preserving flips, rotations, and
  mild color jitter are applied.
- The classifier is trained on the original training images and their
  original tumor labels for every variant.
- Hospital IDs are read from WILDS metadata. If the expected hospital field or
  eligible donor group is missing, the program stops with an explicit error
  rather than silently mixing splits or falling back to another sampling rule.
- Training and evaluation are seeded for repeatability. GPU kernels and
  multi-worker data loading can still introduce small run-to-run differences.