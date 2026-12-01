# Same-hospital context control

This validation-only control tests whether the context-swap effect is
specific to donor-hospital origin or reflects generic sensitivity to replacing
the image ring. It reuses existing SimCLR and cross-hospital frozen-model
mechanism results and performs inference only; no model is trained.

For each existing validation center, it selects one unlabeled donor patch from
another slide in the same validation hospital. The donor slide is sampled
uniformly, followed by uniform sampling of a patch within that slide. The
source center, square replacement mask, donor count, and sampled donor are
identical across both models. Existing training-hospital donor predictions
are retained unchanged.

The same-hospital donor patches come from the validation split and are used
only as an explicit perturbation control. Donor labels are never read. Source
labels are used only to calculate validation metrics. Validation slides used
as donors are kept distinct from each center's source slide. The test split is
not loaded for evaluation or method selection.

## Run

```bash
.venv/bin/python -m context_swap.hospital_context_control \
  --data-dir /path/to/camelyon-data \
  --run-dir /path/to/completed-run \
  --simclr-pairs /path/to/mechanism-simclr/mechanism_pairs.csv \
  --cross-hospital-pairs /path/to/mechanism-cross-hospital/mechanism_pairs.csv \
  --output-dir /path/to/new-hospital-context-control \
  --bootstrap-replicates 500 \
  --device cuda \
  --seed 42
```

The input mechanism files must use matching validation centers, donor pairs,
analysis seeds, and the `simclr-frozen` / `cross-hospital-frozen` checkpoints.
The output directory must be new; existing results are never overwritten.

## Outputs and interpretation

- `same_hospital_pairs.csv`: paired predictions and feature changes for the
  same-hospital validation donor control.
- `context_sensitivity_summary.csv`: paired means and slide-bootstrap
  intervals for probability change, feature cosine displacement, hospital-
  direction alignment, and random-direction alignment. Includes the
  pretraining-by-donor-origin interaction for each measure.
- `performance/paired_metric_changes.csv`: paired AUROC, AUPRC, and Brier
  changes for each donor hospital, plus the pretraining-by-donor-origin
  interaction comparing cross-hospital donors with same-hospital donors.
- `performance/performance_metrics.csv`: original and donor-specific metrics
  with paired slide-cluster bootstrap intervals.
- `run_metadata.json`: split, seeds, donor selection, bootstrap, and
  no-retraining / no-test-use declarations.

The origin interaction is the cross-hospital-minus-same-hospital metric
change for cross-hospital pretraining minus that same change for ordinary
SimCLR. It tests whether the pretraining difference depends on donor origin.
Intervals resample whole validation slides and capture slide-sampling
uncertainty only, not seed or hospital-population uncertainty. This is a
descriptive one-validation-hospital analysis, not a causal or broad
generalization claim.
