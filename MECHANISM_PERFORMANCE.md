# Context-swap performance retention analysis

This analysis uses the completed `mechanism_pairs.csv` files to ask whether
lower prediction sensitivity under ring swaps also preserves tumor
discrimination and calibration. It does not train or fine-tune models, and it
uses validation predictions only.

For each frozen model, it reports AUROC, AUPRC, and Brier score for the
original validation centers, each training donor hospital separately, and all
swapped donor contexts pooled. Paired changes compare each swapped condition
with the original predictions. A model contrast compares cross-hospital
pretraining with ordinary SimCLR for the same view condition.

Uncertainty uses paired bootstrap resampling of whole validation slides within
hospital. The same sampled slides are used for both models and all conditions
within each replicate. Each donor context for a selected center remains
clustered with that center's slide. Rows for pooled donor contexts represent
the context-level prediction distribution, not additional independent
validation patches. This single-seed, single-validation-hospital analysis
does not quantify seed-to-seed or hospital-population uncertainty.

## Run

```bash
.venv/bin/python -m context_swap.mechanism_performance \
  --simclr-pairs /path/to/mechanism-simclr/mechanism_pairs.csv \
  --cross-hospital-pairs /path/to/mechanism-cross-hospital/mechanism_pairs.csv \
  --output-dir /path/to/new-performance-analysis \
  --bootstrap-replicates 500 \
  --seed 42
```

The inputs must contain the same validation centers and donor pairs. The
output directory must be new; existing outputs are never overwritten.

## Outputs

- `performance_metrics.csv`: point estimates and slide-bootstrap intervals
  for original, donor-specific, and pooled swapped predictions.
- `paired_metric_changes.csv`: paired swapped-minus-original changes and
  cross-hospital-minus-SimCLR contrasts, with valid bootstrap replicate counts.
- `run_metadata.json`: model names, validation hospitals, bootstrap settings,
  and the resampling unit.

For AUROC/AUPRC, positive changes indicate improved discrimination; for Brier
score, negative changes indicate improved calibration error. Interpret all
results as validation-only, single-seed descriptive evidence.
