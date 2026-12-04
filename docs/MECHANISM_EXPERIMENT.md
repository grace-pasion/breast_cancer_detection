# Context-to-representation mechanism experiment

This is an opt-in analysis of whether changing the outer image context shifts
the model representation along a training-hospital direction. It uses a
completed classifier checkpoint; it does not train or fine-tune a model.

## Procedure

1. Select image centers from the run's validation hospital.
2. For each center, replace the outer ring with donor patches sampled from
   each training hospital. The 32 x 32 center is preserved exactly, and donors
   are restricted to the training split.
3. Use the selected checkpoint to measure the original and swapped tumor
   probabilities and raw encoder features. For projected classifier
   checkpoints, probability uses that checkpoint's normal projection/head;
   feature displacement is measured before projection.
4. Sample up to 512 unaugmented training features per hospital and use the
   standard stratified 80/20 split. Estimate the leading hospital direction
   from the 80% training portion using the standard centered-centroid SVD
   procedure; the held-out training features do not estimate the direction.
   Compare each feature displacement with this direction and a seeded random
   direction.

This is a paired, descriptive mechanism analysis. Patches from the same slide
are not independent; use slide-clustered inference if making uncertainty
claims. Do not select a method using test results.

## Run

```bash
.venv/bin/python -m context_swap.mechanism \
  --data-dir /path/to/camelyon-data \
  --run-dir /path/to/completed-run \
  --variant cross-hospital-frozen \
  --output-dir /path/to/new-mechanism-output \
  --sample-count 512 \
  --donors-per-hospital 1 \
  --device cuda \
  --seed 42
```

For the primary mechanism contrast, run the same command twice with
`--variant simclr-frozen` and `--variant cross-hospital-frozen`, using the same
analysis seed and distinct output directories. This compares the two
pretraining encoders with the same frozen-head protocol and paired centers /
donors.

For an alternate hospital-fold run, its `fold_metadata.json` is used to
reconstruct the same training and validation hospitals. The output directory
must be new; existing results are never overwritten.

## Outputs

- `mechanism_pairs.csv`: one row per validation center and training donor,
  with stable sample/slide IDs, donor hospital, original and swapped
  probabilities, signed probability/logit changes, raw-feature displacement,
  and alignment with hospital and random directions.
- `mechanism_summary.csv`: mean changes and alignments grouped by donor
  hospital.
- `run_metadata.json`: checkpoint, seeds, split, sampled counts, and direction
  estimation details.

Interpret lower prediction/feature changes as reduced sensitivity to the
sampled donor contexts, and interpret direction alignment as descriptive
evidence of a possible mechanism—not proof of causality or generalization to
other hospitals. Signed changes are context-swapped minus original: positive
values indicate a shift toward a tumor prediction, and negative values a shift
away from one. Logit changes clip probabilities to `[1e-7, 1 - 1e-7]` so
endpoint predictions remain finite.
