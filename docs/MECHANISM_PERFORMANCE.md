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

The directional-context-bias output complements absolute sensitivity by
reporting the mean signed change in probability and log odds, grouped by
donor hospital and source tumor label. Changes are context-swapped minus
original; positive values move toward a tumor prediction. Donor replicates
are first averaged within each center so centers, rather than donor draws,
receive equal weight. Its percentile intervals use the same paired
whole-slide resamples. The logit calculation clips probabilities to
`[1e-7, 1 - 1e-7]`. These are descriptive diagnostics and do not establish
causality.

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
- `directional_context_bias.csv`: signed probability/logit changes and
  slide-bootstrap intervals for each model, donor hospital, and source label.
- `run_metadata.json`: model names, validation hospitals, bootstrap settings,
  resampling unit, and directional-analysis definitions.

For AUROC/AUPRC, positive changes indicate improved discrimination; for Brier
score, negative changes indicate improved calibration error. Interpret all
results as validation-only, single-seed descriptive evidence. Existing pair
files without signed-change columns remain valid inputs; the analysis derives
signed changes from their original and swapped probabilities.
