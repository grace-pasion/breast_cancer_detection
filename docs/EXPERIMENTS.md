# Experiment record

Concise inventory of research runs and their results. Full prediction-level and
per-dose outputs are retained under `/home/gpasion0/nobackup/archive/context-swap/runs/`.
Single-seed results and slide-bootstrap intervals do not establish variability
across training seeds or a population of hospitals.

## Required follow-up: hospital-balanced classifier

**Training, evaluation, and required follow-up analyses complete.** The
`cross-hospital-balanced`
condition fine-tunes a classifier from the completed cross-hospital SimCLR
checkpoint. Its training loader samples with replacement and assigns equal
expected sampling weight to training hospitals 0/3/4. It does not repeat
SimCLR pretraining. The recovery command writes to a new run bundle and reuses
the original run's artifacts by symlink; it does not modify the source run.

- **Run name:** `hospital-balanced-official-seed42`
- **Slurm jobs:** Initial job `16209642` was canceled after 6m56s, before
  training started; its 4h59m limit could not be extended by the job owner.
  Replacement job `16209782` was submitted 2026-12-08 22:22 MST and started
  on `cs-2-1` (`cs2`, one H100 GPU). It completed at 2026-12-09 02:04 MST
  with Slurm state `COMPLETED`, exit code 0, and elapsed time 3h42m55s.
- **Model/condition:** fine-tuned `cross-hospital-balanced`, initialized from
  the completed `cross-hospital` SimCLR checkpoint.
- **Seed/split:** seed 42; official split, training hospitals 0/3/4,
  validation hospital 1, test hospital 2.
- **Configuration:** 20 classifier epochs, batch size 128, learning rate
  3e-4, 4 data-loader workers, one GPU, one-day time limit.
- **Work:** classifier training followed by validation/test prediction and
  context-sensitivity inference. Test is final evaluation only; it is not
  used for model selection.
- **Artifacts:** `/home/gpasion0/nobackup/archive/context-swap/runs/hospital-balanced-official-seed42/`
- **Logs:** Replacement job logs are
  `/home/gpasion0/nobackup/archive/context-swap/logs/hospital-balanced-16209782.out`
  and `hospital-balanced-16209782.err`.
- **Runtime rationale:** A single 20-epoch classifier run on the same
  Camelyon17 training split completed in 4h06m33s on a B200. That leaves too
  little safety margin to trust a five-hour limit on this H100. Initial job
  `16209642` had loaded the dataset but logged no completed training epoch
  before cancellation.
- **Status/result:** Replacement job `16209782` completed all 20 classifier
  epochs (training loss 0.1228 to 0.0274), exported validation and test
  predictions, and completed its context-sensitivity inference. The checkpoint,
  both prediction files, and `results.json` are present. Validation metrics
  were AUROC 0.9078, AUPRC 0.8967, Brier 0.1650; test metrics were AUROC
  0.4236, AUPRC 0.4425, Brier 0.4949. On test, this is substantially worse
  than the matched baseline (AUROC 0.7926, AUPRC 0.8172) and the original
  `cross-hospital` model (AUROC 0.6485, AUPRC 0.6559). Test predictions are
  aligned with the baseline's sample, slide, and hospital IDs. The test split
  is the single held-out hospital 2; validation is hospital 1. This is a
  successful run operationally, but a poor test-generalization result; it does
  not establish why performance collapsed. The job log records epoch count
  and losses but not per-epoch elapsed times.
- **Context-sensitivity result:** Mean absolute probability change across
  512 centers and five contexts was 0.4950 on validation and 0.4908 on test.
  The test value is not lower than the baseline (0.4837) or original
  `cross-hospital` model (0.4764); this run therefore shows no improvement on
  that summary either.
- **Runtime:** 20 epochs in 3h42m55s total, as reported by Slurm accounting.
  Per-epoch wall times were not recorded.

### Required analysis execution, official seed 42

- **Run name:** `hospital-balanced-analyses-official-seed42-20261209`
- **Status:** analysis work started 2026-12-09. Initial GPU job `16234946` was
  canceled while pending after checking that donor-variability decomposition
  requires at least two donor-patch draws per hospital; the replacement uses
  three draws, as in the repository's documented precedent.
  The shared login-node T4 returned `CUDA_ERROR_DEVICE_UNAVAILABLE`.
  The failed local attempt stopped before writing analysis artifacts.
- **No model retraining:** existing baseline and `cross-hospital` checkpoints
  and saved predictions are reused. The balanced checkpoint is evaluated by
  the required inference analyses.
- **Outputs:** `/home/gpasion0/nobackup/archive/context-swap/runs/hospital-balanced-analyses-official-seed42-20261209/`
- **GPU batch:** replacement Slurm job `16235059` completed successfully
  (A100, 13m16s). It ran balanced-only dose-response with three donor draws per
  donor hospital, cue-reliance, seam-sensitivity, and intervention-audit
  inference.
- **Paired-draw support:** because the archived official-seed-42 dose-response
  has only one donor draw, inference-only job `16235105` was attempted for the
  existing `baseline`, `simclr`, and `cross-hospital` checkpoints but failed
  before inference: the runner does not traverse symlinked model directories
  when discovering checkpoint files. The existing checkpoints are intact; an
  explicit file-level checkpoint staging directory was added to the analysis
  bundle, and replacement inference-only job `16235203` completed successfully
  (A100, 23m06s) for baseline, SimCLR, and cross-hospital. This did not retrain
  or update those models; the additional predictions were required to align
  donor draws with `cross-hospital-balanced`.
- **Saved-prediction analyses:** performance summary, calibration transfer,
  four-model operating-point transfer, selective prediction, training-only
  representation probes, cue reliance, seam sensitivity, intervention audit,
  and all seven dose-response derivatives completed. The balanced and reused-
  model dose-response outputs were merged only after verifying identical
  source-sample, donor-hospital, donor-patch, mode, dose, split, and replicate
  keys across all four models: 93,184 prediction rows per model, with three
  aligned donor draws. The combined bundle is at
  `/home/gpasion0/nobackup/archive/context-swap/runs/hospital-balanced-analyses-official-seed42-20261209/dose-response/`.
- **Result:** the completeness checker passed using
  `analysis-completeness-manifest.json`; it confirmed all 16 applicable
  analyses, required outputs, model/split declarations, seed, donor modes, and
  balanced-checkpoint provenance. No old model was retrained.

#### Analysis findings

- **Performance:** the balanced model's validation AUROC/AUPRC/Brier were
  0.9078/0.8967/0.1650; test values were 0.4236/0.4425/0.4949. Test
  performance was below both baseline (AUROC 0.7926, AUPRC 0.8172) and the
  original cross-hospital model (0.6485/0.6559). This is a poor held-out
  hospital result, not evidence that balancing improved generalization.
- **Calibration and operating-point transfer:** validation-fitted temperature
  scaling left ranking metrics unchanged. Test Brier changed from 0.4949 to
  0.4499 (paired interval includes zero); NLL changed from 6.748 to 1.831
  (interval excludes zero); ECE changed from 0.4922 to 0.4211 (interval
  includes zero). At the validation 95%-sensitivity threshold (0.000725), test
  sensitivity was 0.1516 (95% interval [0.0098, 0.3725]), specificity 0.7337,
  and precision 0.3627.
- **Selective prediction:** validation AURC was 0.0885, versus 0.5101 on test.
  At 5% test coverage, selective error was 0.3174 with a very wide interval
  [0.0027, 0.7359]; this does not establish useful test-time risk ranking.
- **Dose response:** the four-model, two-split bundle uses 512 source patches
  per split, random and morphology-matched donors, five replacement doses,
  three paired donor draws, and 500 slide-bootstrap replicates. For the
  balanced model, mean AUROC across donor hospitals/draws at full replacement
  was 0.5236/0.5750 (random/morphology-matched) on validation and
  0.5375/0.5756 on test. Full per-dose metrics, reliability bins, donor
  sensitivity, and prediction rows are retained in the output directory.
- **Representation probes:** training-only probe features were extracted from
  1,149 training patches across 24 training slides. At the encoder output,
  tumor AUROC was 0.9986 and hospital AUROC 0.7498; the probe's held-out
  samples/slides were split from training hospitals only, not validation or
  test. These probes are descriptive and do not rescue the held-out test
  result.
- **Cue and seam interventions:** on 512 validation patches across 10 slides,
  the cue center-only condition reduced AUROC by 0.5582
  (95% paired interval [-0.7398, -0.2210]). A hard context swap in the seam
  analysis reduced AUROC by 0.4025 ([-0.4488, -0.3001]); feathered seams
  improved AUROC only slightly relative to hard swap. These are small-sample,
  validation-only intervention diagnostics, not evidence of test
  generalization.
- **Intervention audit:** completed for the balanced classifier on validation
  with 512 source patches, 500 paired slide-bootstrap replicates, and donor
  hospitals 0/3/4. Full condition-level outputs and intervals are retained in
  `intervention-audit/`.

Study closeout remains blocked until every applicable item below is completed
on the combined bundle, with output paths and findings recorded here:

- [x] Summarize validation/test performance and per-hospital metrics for
  `cross-hospital-balanced`, with paired contrasts against baseline and
  `cross-hospital`.
- [x] Run calibration transfer, fitting on validation and reporting test
  results without using test to fit the calibrator.
- [x] Run validation-to-test operating-point transfer at the established 95%
  validation-sensitivity target, including the balanced model and paired
  slide-cluster intervals.
- [x] Run selective prediction with baseline, `cross-hospital`, and
  `cross-hospital-balanced`.
- [x] Run the complete context dose-response on validation and test using both
  random and morphology-matched training-hospital donors; include baseline,
  `cross-hospital`, and `cross-hospital-balanced`.
- [x] Run the applicable dose-response derivatives for the balanced model:
  paired dose-response comparisons, signed context response, dose-path
  consistency, error transitions, context instability, donor instability,
  and donor-hospital versus donor-patch variability decomposition. These
  seven tools now accept `cross-hospital-balanced` and report paired contrasts
  against the existing conditions where applicable; all seven were run on the
  aligned official-seed-42 predictions.
- [x] Run the training-only representation probes on the balanced classifier
  checkpoint and compare with baseline and `cross-hospital`.
- [x] Run cue reliance, seam sensitivity, and intervention audit on the
  balanced classifier. All three now accept `cross-hospital-balanced` via
  `--models`; it is analyzed as a separate model's intervention response, not
  as another cell in the four-model projection factorial. These are inference
  analyses only; outputs are complete.

The original four-condition projection-by-pretraining interaction is not an
estimand for this new condition: it is not one of that factorial design's
frozen/projected cells. Projection-frontier/context-projection analyses and
alternate-fold/generalization comparisons are likewise not applicable unless
those distinct experiments are run. These exclusions do not waive any
applicable checklist item above.

### Closeout artifact checker

The inference-only checker verifies the balanced run bundle, the performance
and per-hospital summary, and every applicable analysis above. It checks files
referenced by analysis metadata, model inclusion, seed, split, and donor-mode
declarations. Because archived outputs are spread across run directories, pass
their locations in a JSON manifest rather than relying on a shared directory
layout. The checker reads artifacts only; it does not run analyses or establish
scientific validity.

Create a manifest with `expected_seed`, `model_run_dir`, and an `analyses`
mapping. The mapping must include these keys, each pointing to that analysis's
output directory: `performance-summary`, `calibration-transfer`,
`operating-point-transfer`, `selective-prediction`, `dose-response`,
`dose-response-comparison`, `signed-context-response`,
`dose-path-consistency`, `dose-response-error-transitions`,
`context-instability`, `donor-instability-audit`,
`donor-variability-decomposition`, `representation-probes`, `cue-reliance`,
`seam-sensitivity`, and `intervention-audit`. Paths may be absolute or relative
to the manifest file. For example:

```json
{
  "expected_seed": 42,
  "model_run_dir": "/path/to/hospital-balanced-official-seed42",
  "analyses": {
    "performance-summary": "/path/to/performance-summary",
    "calibration-transfer": "/path/to/calibration-transfer",
    "operating-point-transfer": "/path/to/operating-point-transfer",
    "selective-prediction": "/path/to/selective-prediction",
    "dose-response": "/path/to/dose-response",
    "dose-response-comparison": "/path/to/dose-response-comparison",
    "signed-context-response": "/path/to/signed-context-response",
    "dose-path-consistency": "/path/to/dose-path-consistency",
    "dose-response-error-transitions": "/path/to/dose-response-error-transitions",
    "context-instability": "/path/to/context-instability",
    "donor-instability-audit": "/path/to/donor-instability-audit",
    "donor-variability-decomposition": "/path/to/donor-variability-decomposition",
    "representation-probes": "/path/to/representation-probes",
    "cue-reliance": "/path/to/cue-reliance",
    "seam-sensitivity": "/path/to/seam-sensitivity",
    "intervention-audit": "/path/to/intervention-audit"
  }
}
```

Run `context-swap-check-analysis-completeness --manifest /path/to/manifest.json`.
It exits nonzero and lists each missing or inconsistent requirement; a
successful check means only that the expected artifacts and metadata are
present. No analysis is marked complete until it has actually been run and its
results are reviewed and recorded here.

## Experiments run

- **Validation-to-test operating-point transfer, official seed 42** — submitted
  locally on CPU 2026-12-08; no Slurm job ID. Reuses the completed official
  WILDS run at
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/`.
  Compares the baseline, SimCLR, and cross-hospital conditions on the official
  split (training hospitals 0/3/4, validation hospital 1, test hospital 2).
  Chooses a per-model threshold for 95% validation sensitivity, then freezes
  it before test evaluation. Uses 500 paired slide-cluster bootstrap
  replicates, seed 42, refitting thresholds on validation resamples and
  independently resampling test slides. Analysis of saved predictions only;
  no training or model inference. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/operating-point-transfer-official-seed42-20261208-cpu/`.
  - **Status:** completed locally on CPU. The output contains three model
    summaries and six paired test contrasts; all 500 bootstrap replicates
    were valid. Each model reached validation sensitivity 0.9500. Test
    sensitivity / specificity / precision were 0.5578 / 0.8666 / 0.8070 for
    baseline, 0.6139 / 0.9180 / 0.8821 for SimCLR, and 0.2297 / 0.9173 /
    0.7352 for cross-hospital.
  - **Test confusion counts (TP / FP / TN / FN):** baseline
    23,721 / 5,672 / 36,855 / 18,806; SimCLR 26,106 / 3,489 / 39,038 /
    16,421; cross-hospital 9,770 / 3,519 / 39,008 / 32,757.
  - **Paired test contrasts:** SimCLR-minus-baseline sensitivity was +0.0561
    (95% interval [−0.0947, +0.2457]), specificity +0.0513
    ([−0.0122, +0.2464]), and precision +0.0751 ([+0.0138, +0.2611]).
    Cross-hospital-minus-baseline sensitivity was −0.3281
    ([−0.4133, −0.1237]), specificity +0.0506 ([+0.0231, +0.1484]), and
    precision −0.0718 ([−0.3424, +0.0058]).
  - **Limitations:** one training seed and one validation/test hospital pair.
    Intervals resample validation and test slides and refit the threshold in
    each validation resample; they do not capture training-seed or
    hospital-population uncertainty. This patch-level comparison is not a
    clinical threshold recommendation.

- **Dose-path consistency audit, official seed 42** — submitted locally on
  CPU 2026-12-08; no Slurm job ID. Reuses official saved predictions for
  paired SimCLR and cross-hospital models, random and morphology-matched donor
  modes, donor hospitals 0/3/4, all saved doses, and validation/test splits.
  Validation hospital 1 is primary; test hospital 2 is descriptive only.
  Analysis only; no training or inference. Uses 500 paired slide-bootstrap
  replicates, seed 42. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/dose-path-consistency-official-seed42-20261208-cpu/`.
  - **Status:** completed locally on CPU. It produced 1,008 summary rows,
    12,288 per-patch/model trajectory rows, and 61,440 per-dose patch/model
    response rows for 512 patches on 10 slides per split. Metadata and SVG
    were validated. The estimands include total variation across adjacent
    doses, absolute endpoint shift, path efficiency, direction reversals,
    non-monotone fraction among nonzero trajectories, and zero-response
    fraction.
  - **Validation result:** pooled random donors at full replacement had mean
    total variation 0.6280 for SimCLR and 0.5271 for cross-hospital. The
    paired cross-hospital-minus-SimCLR difference was −0.1009
    (95% slide-bootstrap interval [−0.1470, −0.0101]). The non-monotone
    fraction was 0.6228 for SimCLR and 0.6743 for cross-hospital, with paired
    difference +0.0522 ([+0.0198, +0.0703]). Path-efficiency difference was
    −0.0099 ([−0.0338, +0.0211]), which includes zero. Thus, the cross-hospital
    model showed lower cumulative path variation but a higher fraction of
    non-monotone paths in this sample; these diagnostics do not imply better
    accuracy.
  - **Limitations:** one training seed and one validation hospital. Intervals
    quantify slide sampling conditional on selected patches and donor draws,
    not seed, hospital-population, or fresh-donor variability. Test results
    are descriptive only.

- **Signed context response, official seed 42** — submitted locally on CPU
  2026-12-08; no Slurm job ID. Reuses the completed official-split
  `predictions.csv` for paired SimCLR and cross-hospital predictions, random
  and morphology-matched donor modes, donor hospitals 0/3/4, and all saved
  replacement doses. Validation hospital 1 is primary; test hospital 2 is
  descriptive only. Analysis only; no training or inference. Uses 500 paired
  slide-bootstrap replicates, seed 42. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/signed-context-response-official-seed42-20261208-final-cpu/`.
  - **Status:** completed locally on CPU. It produced 3,600 model/contrast
    metric rows and 61,440 patch-model signed-response rows for 512 patches
    across 10 slides per split. Metadata and SVG were validated. The label
    strata can have fewer valid bootstrap replicates when resampling omits
    every slide containing that label; replicate counts are reported per row.
    An initial completed pass used the sibling `...20261208-cpu/` directory;
    the final rerun records pooled donor-draw counts explicitly.
  - **Validation result:** at full random-donor replacement pooled over donor
    hospitals, mean signed shifts for the negative-label patches were +0.3630
    (95% slide-bootstrap interval [+0.3320, +0.3940]) for SimCLR and +0.3884
    ([+0.3575, +0.4185]) for cross-hospital. For positive-label patches, the
    means were −0.1564 ([−0.2754, −0.0068]) and −0.1486
    ([−0.1715, −0.0042]), respectively. The paired cross-hospital-minus-
    SimCLR differences included zero for both label groups (+0.0254
    [−0.0088, +0.0528] for label 0; +0.0078 [−0.1324, +0.1242] for label 1).
    This indicates opposite signed response directions by label in this
    sample, without evidence of a model difference in signed mean response.
  - **Limitations:** single training seed and validation hospital; the
    slide-bootstrap intervals are conditional on selected patches and donor
    draws and do not estimate variability across seeds, hospitals, or new
    donor selections. Test estimates are descriptive only.

- **Donor-hospital versus donor-patch variability decomposition, alternate
  fold seed 43** — completed locally on CPU 2026-12-08; no Slurm job ID.
  Reuses the completed validation predictions from the alternate-fold
  repeated-donor run for baseline and cross-hospital models, random and
  morphology-matched donor modes, donor hospitals 0/1/3, and five doses.
  Validation hospital 4; three donor-patch draws per donor hospital; 500
  source-slide bootstrap replicates, seed 42. Analysis only; no model training
  or inference. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/donor-variability-decomposition-20261208-cpu/`.
  - **Status:** completed analysis only; no training or inference. The first
    attempt stopped before writing outputs because the saved probability
    changes were calculated at float32 precision; validation was adjusted to
    that serialization precision and the retry completed. Outputs contain
    10,240 per-patch variance-component rows, 30,720 per-patch hospital
    response rows, 100 model summary rows, and 50 paired model-comparison
    rows for 512 source patches on 10 slides. All estimable intervals used 500
    valid slide-bootstrap replicates; the variance share is undefined at zero
    dose because both components are zero. Metadata and SVG were validated.
  - **Full-replacement result:** with random donors, the donor-patch variance
    component was 0.1757 (95% interval [0.1640, 0.2020]) for baseline and
    0.0965 ([0.0843, 0.1028]) for cross-hospital. The donor-hospital
    components were 0.0275 ([0.0229, 0.0380]) and 0.0329
    ([0.0244, 0.0367]), respectively. The paired cross-hospital-minus-baseline
    donor-patch component difference was −0.0792 ([−0.1151, −0.0632]); the
    donor-hospital component difference was +0.0054 ([−0.0107, +0.0114]).
    Morphology-matched donors showed the same direction for the donor-patch
    component difference: −0.0519 ([−0.0704, −0.0371]).
  - **Interpretation and limitations:** at full replacement, donor-patch
    selection contributed more response variance than differences among the
    three donor hospitals for both models and donor modes. The hospital share
    varied at intermediate doses, so this is not a dose-invariant pattern.
    Slide-bootstrap intervals quantify source-slide sampling only and are
    conditional on the three selected donor-patch draws; these descriptive
    results do not generalize to a hospital population or fresh donor
    selections.

- **Dose-response error transitions, official seed 42** — completed locally
  on CPU 2026-12-08; no Slurm job ID. Reuses the completed
  official-split `predictions.csv` for paired `simclr` and `cross-hospital`
  predictions, both donor modes, donor hospitals 0/3/4, and all saved doses.
  Validation hospital 1 is primary; test hospital 2 is descriptive only.
  Uses 500 paired whole-slide bootstrap replicates, seed 42, and a 0.5
  correctness threshold. Analysis only; no model training or inference.
  Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/dose-response-error-transitions-official-seed42-20261208-cpu/`.
  - **Status:** completed analysis only; no model training or inference. It
    produced 61,440 patch-model transition rows (30,720 per split), 640
    model-specific metric rows, and 320 paired contrast rows across the two
    donor modes, three donor hospitals plus pooled, five doses, and four
    metrics. The analysis covered 512 patches on 10 held-out slides per split;
    all 500 slide-bootstrap replicates were valid. SVG and metadata files were
    written and validated.
  - **Validation result:** for pooled random donors at full replacement
    (dose 1.0), cross-hospital-minus-SimCLR transition-rate differences were
    −0.0371 for correct-to-incorrect
    (95% interval [−0.0957, +0.0212]), −0.0469 for incorrect-to-correct
    ([−0.1076, −0.0023]), and +0.0840 for unchanged
    ([+0.0021, +0.1303]). The counterfactual error-rate difference was
    −0.0566 ([−0.1018, +0.0117]); its interval includes zero. These
    patch-by-donor-draw rates do not establish better overall accuracy.
  - **Test result:** descriptive only and not used for method selection.
  - **Limitations:** one training seed, one validation hospital, one test
    hospital, and 512 sampled patches per held-out split. Intervals describe
    slide-sampling uncertainty conditional on selected patches and donor
    draws, not variation across seeds or hospitals.

- **Donor-specific context-instability and confidence-miss audit, official
  seed 42** — completed locally on CPU using the existing official-split
  dose-response `predictions.csv` at
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/dose-response-official-all-22-conditions-seed42-20261204/predictions.csv`.
  Compares paired SimCLR and cross-hospital predictions under full-context
  random replacement (dose 1.0) from training donor hospitals 0/3/4. It
  compares pooled and donor-hospital-specific instability with confidence,
  plus instability AUC within fixed confidence bands. Validation hospital 1
  is primary; test hospital 2 is descriptive only. Uses 500 whole-slide
  bootstrap replicates, seed 42. No Slurm job ID. Analysis only; no model
  training or inference. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/donor-instability-audit-official-seed42-20261207-cpu/`.
  - **Status:** completed locally on CPU. It produced 1,008 ranking-metric
    rows, 336 paired instability-minus-confidence rows, and 80
    confidence-stratified AUC rows across 512 patches per model and split,
    10 slides, and donor hospitals 0/3/4. All 500 ranking-metric bootstrap
    replicates were valid. Conditional-AUC intervals used 495–500 valid
    replicates in validation and 449–500 in test, depending on whether each
    slide resample retained both errors and correct predictions in a band.
  - **Validation result:** donor-specific instability-minus-confidence AURC
    differences were positive for every donor. For SimCLR they were +0.0656
    (95% slide-bootstrap interval [+0.0405, +0.1201]) for donor 0, +0.0570
    ([+0.0383, +0.0878]) for donor 3, and +0.0772 ([+0.0502, +0.1227]) for
    donor 4. For cross-hospital they were +0.0456 ([+0.0231, +0.1029]),
    +0.0331 ([+0.0209, +0.0680]), and +0.0421 ([+0.0250, +0.0870]),
    respectively. Within confidence bands, only one of 40 validation AUC
    intervals excluded 0.5: SimCLR, donor 0, confidence 0.50–0.60, AUC 0.690
    ([0.507, 1.000]; 23 patches, 9 errors). This isolated small-band result
    does not establish a consistent complementary signal.
  - **Test result:** descriptive only. Eight of 40 confidence-band intervals
    excluded 0.5, with mixed directions across models, donor sources, and
    bands. Test results were not used for method selection.
  - **Limitations:** one training seed, one validation hospital, one test
    hospital, and 512 sampled patches per held-out split. Confidence bands
    contain uneven and sometimes small numbers of errors. Intervals describe
    slide-sampling uncertainty conditional on selected patches and donor
    contexts, not variation across seeds or hospitals; the band-wise checks
    are exploratory and are not adjusted for multiple comparisons.

- **Context-instability error-risk ranking, official seed 42** — completed
  locally on CPU using the existing official-split dose-response
  `predictions.csv` at
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/dose-response-official-all-22-conditions-seed42-20261204/predictions.csv`.
  Compares original-confidence and full-ring random-donor instability
  rankings for paired SimCLR and cross-hospital predictions. Validation
  hospital 1 is primary; test hospital 2 is descriptive only. Uses 500
  whole-slide bootstrap replicates, seed 42. Analysis only; no model training
  or inference. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/context-instability-official-seed42-20261207-cpu/`.
  - **Status:** completed locally on CPU. It produced 252 ranking-metric
    rows, 84 paired instability-minus-confidence rows, and per-patch scores
    for 512 patches per model and split across 10 slides. All 500 bootstrap
    replicates were valid.
  - **Validation result:** confidence ranking had lower AURC than instability
    for both models. The instability-minus-confidence AURC difference was
    +0.0784 (95% slide-bootstrap interval [+0.0441, +0.1432]) for SimCLR and
    +0.0491 ([+0.0196, +0.1401]) for cross-hospital. At 50% retained coverage,
    the corresponding selective-error differences were +0.0820
    ([+0.0379, +0.1781]) and +0.0508 ([+0.0106, +0.1652]). On this validation
    sample, instability did not improve error-risk ranking over confidence.
  - **Test result:** descriptive only. Instability-minus-confidence AURC
    differences were +0.0467 (95% interval [−0.0095, +0.1175]) for SimCLR
    and +0.0564 ([−0.0252, +0.1040]) for cross-hospital. Test results were
    not used for method selection.
  - **Limitations:** one training seed, one validation hospital, one test
    hospital, and 512 sampled patches per held-out split. Intervals describe
    slide-sampling uncertainty conditional on selected patches and donor
    draws, not variation across seeds or hospitals.

- **Paired dose-response contrast, official seed 42** — submitted locally on
  CPU on 2026-12-07; no Slurm job ID. Reuses the completed 22-condition
  official-split `predictions.csv` and compares `simclr` with
  `cross-hospital` on paired samples, donor selections, and doses. Includes
  random and morphology-matched donors from training hospitals 0/3/4,
  validation hospital 1 as the primary split, test hospital 2 as descriptive,
  and 500 paired slide-bootstrap replicates (seed 42). Analysis only: no model
  training or inference. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/paired-dose-response-official-seed42-20261207-cpu/`.
  - **Status:** completed locally on CPU; no model training or inference. The
    paired output has 40 rows per split, covering 512 patches across 10
    held-out slides, three donor hospitals, five doses, and pooled plus
    donor-specific estimates for each donor mode. All 500 slide-bootstrap
    replicates were valid.
  - **Validation result:** at 75% requested random-donor replacement (74.2%
    realized), the paired cross-hospital-minus-SimCLR difference in mean
    absolute probability change was −0.0671 (95% slide-bootstrap interval
    [−0.0951, −0.0116]); at full replacement it was −0.0705
    ([−0.1067, −0.0106]). With morphology-matched donors at full replacement,
    the difference was −0.0630 ([−0.0928, −0.0055]). Negative values mean
    smaller context-induced probability shifts for cross-hospital training;
    they do not establish better accuracy or generalization.
  - **Test result:** descriptive only. With random donors, the difference was
    +0.0439 (95% interval [+0.0192, +0.0651]) at 49.2% realized replacement
    and +0.0454 ([+0.0168, +0.0661]) at 74.2%; at full replacement it was
    +0.0140 ([−0.0141, +0.0328]). Thus, test point estimates at intermediate
    doses were opposite the validation direction; test results were not used
    for method selection.
  - **Limitations:** one training seed, one validation hospital, one test
    hospital, and 512 sampled patches per held-out split. Intervals describe
    slide-sampling uncertainty conditional on the selected patches and donor
    draws, not variation across seeds or hospitals. Results concern
    probability-shift sensitivity, not prediction accuracy.

- **Validation-to-test calibration transfer, official seed 42** — completed
  local CPU analysis (no Slurm job ID) on all 18 completed conditions in
  `context-swap-resub-b200-20261122-5h`. A positive temperature per condition
  was fitted by minimizing NLL on validation hospital 1 only, then frozen
  before test hospital 2 predictions were loaded. No model training. The
  analysis used 34,904 validation patches across 10 slides and 85,054 test
  patches across 10 slides; positive prevalence was 0.5 in both splits.
  Temperatures ranged from 1.752 to 2.832. Temperature scaling changes logit
  scale but not intercept, so it cannot correct a pure prevalence shift; this
  run had equal observed prevalence in the two splits. All 500 paired
  slide-bootstrap replicates were valid for every reported metric. Point
  estimates for Brier, NLL, and ECE improved in all 18 conditions; their 95%
  paired intervals excluded zero for 12, 9, and 6 conditions, respectively.
  AUROC and AUPRC were unchanged for every condition. These estimates are
  conditional on the fitted validation temperatures and describe this one
  hospital pair only; they do not establish calibration transfer across
  hospitals broadly.
  Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/validation-to-test-calibration-transfer-official-seed42-20261206-cpu/`.

- **Layer-wise training-only representation probes, seed 42** — local Tesla
  T4 attempt; no Slurm job ID. Run name
  `layerwise-representation-probes-official-seed42-20261206-t4`; intended
  output directory
  `/home/gpasion0/nobackup/archive/context-swap/runs/layerwise-representation-probes-official-seed42-20261206-t4/`.
  It failed before feature extraction because the local CUDA driver returned
  `CUDA_ERROR_DEVICE_UNAVAILABLE`; no analysis artifacts were created.
- **Layer-wise training-only representation probes, initial Slurm run, seed
  42** — job 16136419 on `cs3` (one B200 GPU, 4 CPUs, 24 GiB), run
  `layerwise-representation-probes-official-seed42-20261206-cs3`. It evaluated
  ten official seed-42 classifiers: baseline, SimCLR, same-hospital,
  cross-hospital, hospital-diverse, morphology-matched, SimCLR
  hospital-projected, cross-hospital hospital-projected, I-JEPA, and ViT
  baseline. The official training split only (hospitals 0/3/4) was sampled at
  up to 512 patches per hospital. Probe fitting used 1,149 patches from 24
  slides; the held-out probe partition contained 387 patches from six slides.
  The split held out complete `(hospital, slide)` groups. No validation or test
  examples were evaluated and no model was trained. The run completed in
  6:43, but one logistic probe warned that it reached its 500-iteration limit;
  its results are superseded by the convergence-checked rerun below. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/layerwise-representation-probes-official-seed42-20261206-cs3/`.
- **Layer-wise training-only representation probes, convergence-checked
  rerun, seed 42** — job 16136621 on `cs3` (one B200 GPU, 4 CPUs, 24 GiB),
  run `layerwise-representation-probes-official-seed42-20261206-cs3-converged`.
  It repeats the same ten checkpoints, official training split, sample cap,
  seed, and slide-group holdout, with a 2,000-iteration probe limit and
  per-result convergence tracking. Completed successfully in 54 seconds:
  all 116 layer/task probes converged (maximum observed 500 iterations).
  Final-layer hospital AUROC / tumor AUROC was 0.898 / 1.000 for
  SimCLR, 0.804 / 1.000 for cross-hospital, and 0.788 / 0.998 for
  hospital-diverse. The corresponding hospital-projected models scored
  0.807 / 0.852 and 0.553 / 0.761, respectively. On this held-out training-
  slide probe split, projection reduced hospital AUROC but also reduced tumor
  AUROC. Stem and layer-1 hospital AUROC ranged from 0.947 to 0.987 across
  those ResNet context conditions. These are descriptive probes on held-out slides
  from the seen training hospitals; they do not measure performance on the
  WILDS validation/test hospitals or estimate seed/hospital-population
  uncertainty. The CSV's `test_samples`
  refers to the held-out probe partition, not Camelyon17's test split. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/layerwise-representation-probes-official-seed42-20261206-cs3-converged/`.

- **Official-split cue reliance, training seed 42** — Slurm job 16113044
  completed on `cs2` using one H100 GPU. It evaluated 512 deterministic
  validation patches from hospital 1 (10 slides) with four frozen
  SimCLR/cross-hospital models under original, center-only, and context-only
  views. Inference only; no training or test evaluation. All 500 paired
  slide-bootstrap replicates were valid. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/cue-reliance-official-seed42-20261206-512/`.
  - **Plain-language result:** AUROC ranges from 0.5 (chance-level ranking)
    to 1 (perfect ranking). Ordinary SimCLR scored 0.900 on original images,
    0.702 center-only, and 0.858 context-only. Cross-hospital SimCLR scored
    0.821, 0.819, and 0.283, respectively. Context alone remained predictive
    for ordinary SimCLR; cross-hospital SimCLR performed similarly on original
    and center-only views, but poorly on context-only views. This is consistent
    with reduced context sensitivity, not proof of causality or broad
    generalization: these are perturbations on one seed and one validation
    hospital.

- **Matched cue-mask/context-swap intervention audit, seed 42** — Slurm job
  16113039 completed on `cs2` using one H100 GPU. It evaluated 512 official
  validation patches (hospital 1) with four frozen SimCLR/cross-hospital
  models, using donors from training hospitals 0/3/4. The views were original,
  center-only, context-only, hard swap, and 4-/8-pixel feathered swaps. This
  was inference only: no training or test evaluation. All 500 paired
  slide-bootstrap replicates were valid. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/intervention-audit-official-seed42-20261206/`.
  - **Plain-language result:** On this sample, ordinary SimCLR AUROC was 0.900
    on original patches and averaged 0.541 across donor hospitals after hard
    swaps. Feathering raised it to 0.598 (4 px) and 0.640 (8 px), but it stayed
    below the original score. Cross-hospital SimCLR remained near 0.82 under
    hard and feathered swaps, with mean absolute probability changes of 0.0061
    for hard swaps and 0.0035 for 8-pixel feathering. This suggests less
    context sensitivity for this model on this sample; it does not establish
    broad hospital generalization. Mean-filled center/context views are
    artificial perturbations, and results are conditional on one seed and one
    validation hospital.

- **Calibration under context replacement, official validation, seed 42** —
  run `calibration-dose-response-official-all-22-validation-seed42-20261206-cpu`;
  local CPU summary of the existing all-22-condition official dose-response
  `predictions.csv`. Uses 512 aligned validation patches per model, fixed
  10-bin reliability summaries, and 500 paired whole-slide bootstrap
  replicates (seed 42). Validation hospital 1; training hospitals 0/3/4.
  Reads saved predictions only: no model training, image loading, or inference.
  Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/calibration-dose-response-official-all-22-validation-seed42-20261206-cpu/`.
  - **Status:** completed locally on CPU. The output contains 682
    model/condition calibration rows and 6,820 reliability-bin rows; all 500
    slide-bootstrap replicates were valid for both calibration parameters.
    For SimCLR frozen, mean ten-bin absolute calibration error across the six
    full-context donor conditions rose from 0.146 at 0% replacement to 0.322
    at 100%; cross-hospital frozen stayed near 0.126 and 0.125. Calibration
    slope at 100% averaged 0.12 for SimCLR frozen and 0.79 for cross-hospital
    frozen (ideal slope 1). These donor-condition averages are descriptive;
    ECE has no interval in this analysis. The slide-bootstrap intervals are
    conditional on this one training seed and validation hospital and do not
    estimate seed or hospital-population uncertainty. Files:
    `calibration_metrics.csv`, `reliability_bins.csv`,
    `dose-response-calibration.svg`, and `run_metadata.json`.
- **Slide-level context-response heterogeneity, seed 42** — run
  `slide-influence-context-response-official-seed42-20261206-cpu`; local CPU
  analysis, no Slurm job ID. Uses the completed official seed-42 run
  `context-swap-resub-b200-20261122-5h` and its aligned four-condition
  validation prediction sidecars, plus the official dose-response
  `predictions.csv` across 22 model conditions (512 sampled validation
  patches/model, five requested doses, random and morphology-matched donors
  from hospitals 0/3/4). Pairs each donor/dose prediction to its original
  source-patch prediction, summarizes context and thresholded error changes
  by source slide, and generates a combined SVG. Analysis only; test rows are
  excluded; no model training or inference. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/slide-influence-context-response-official-seed42-20261206-cpu/`.
  - **Status:** completed locally on CPU. The paired output contains 337,920
    validation predictions and the slide-level output 6,600 summaries across
    22 model conditions, 10 slides, five doses, and the available donor
    conditions. At dose 1.0, the median slide-level mean absolute probability
    change (range across slides), averaging donor modes/hospitals within each
    slide, was 0.4008 (0.3259–0.4287) for SimCLR frozen and 0.4002
    (0.3252–0.4277) for SimCLR hospital-projected; cross-hospital frozen and
    hospital-projected were 0.00545 (0.00131–0.01459) and 0.00547
    (0.00133–0.01464), respectively. Mean per-slide net error-rate changes
    were +22.5 and +22.6 percentage points for the SimCLR conditions, versus
    +0.3 and +0.03 points for the cross-hospital conditions. Responses are
    descriptive of sampled validation patches and donor conditions; these
    contrasts do not establish causal effects or generalize across hospitals.
    In plain terms, at the strongest context swap, SimCLR predictions shifted
    by about 40 probability points on average, while cross-hospital predictions
    shifted by about half a point; error rates rose about 23 points for SimCLR
    and were nearly unchanged for cross-hospital models.
    The SVG and separate patch-/slide-level CSVs are in the output directory.
- **Primary-interaction leave-one-slide-out influence, seed 42** — run
  `slide-influence-official-seed42-20261206-cpu`; local CPU analysis, no Slurm
  job ID. Uses the completed official seed-42 run
  `context-swap-resub-b200-20261122-5h` (training hospitals 0/3/4,
  validation hospital 1, test hospital 2) and the four aligned validation
  prediction sidecars for SimCLR/cross-hospital frozen and hospital-projected
  conditions. Analysis only: recomputes the full AUROC interaction and once
  per omitted validation slide; no training, model inference, bootstrap, or
  test-prediction loading. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/slide-influence-official-seed42-20261206-cpu/`.
  - **Status:** completed locally on CPU; no Slurm job ID. The full interaction
    was −0.000613. All 10 leave-one-slide-out estimates were valid and remained
    negative, ranging from −0.000821 to −0.000048. Omitting validation slide
    13 changed the estimate most (absolute change 0.000566), leaving it at
    −0.000048. These are influence diagnostics, not confidence intervals; the
    range is conditional on this single validation hospital and training seed.
- **ViT baseline, seed 42** — Slurm training job 16110392 and dependent
  analysis job 16110393 completed successfully on `cs3`. Official WILDS split
  (training hospitals 0/3/4, validation hospital 1, test hospital 2). This
  is the randomly initialized ViT-Base/16 capacity control trained directly
  with tumor labels: 20 classifier epochs, batch size 128, learning rate
  3e-4. It does not use I-JEPA pretraining. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/vit-baseline-official-seed42-20261206/vit-baseline/`.
  - **Status:** training completed in 4:06:33; analysis completed in 00:49.
    Ordered prediction artifacts contain all 34,904 validation and 85,054
    test examples with sample, hospital, slide, and label IDs. Validation:
    AUROC 0.8760, AUPRC 0.8872, Brier 0.1553; test: AUROC 0.7449, AUPRC
    0.7023, Brier 0.2476. Context sensitivity over 512 centers/five contexts:
    mean absolute probability change 0.4393 (validation) and 0.4138 (test).
    Test metrics are descriptive, not for model selection.
- **Paired ViT capacity-control comparison, seed 42** — local CPU analysis
  of aligned baseline, I-JEPA, and ViT-Base/16 randomly initialized
  predictions on the official WILDS split. It calculated paired whole-slide
  bootstrap contrasts for validation and test predictions using 500
  replicates, seed 42; no training or inference. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/vit-baseline-paired-analysis-seed42-20261206/`.
  - **Status:** the source predictions match exactly by sample, hospital,
    slide, and label IDs on both splits. The report contains six model/split
    metric rows and 12 paired AUROC/AUPRC contrasts. On validation, ViT minus
    baseline AUROC was −0.0762 (95% paired slide-bootstrap interval
    [−0.2630, −0.0079]); I-JEPA minus ViT AUROC was +0.0601
    ([-0.0229, +0.2570]). Both intervals are conditional on this single
    training seed and held-out hospital; the latter includes zero. Test
    contrasts are descriptive only and were not used for model selection.
- **Matched cue-mask/context-swap intervention audit, seed 42** — Slurm job
  16113039 completed on `cs2` (one H100 GPU, 4 CPUs, 24 GiB, 2-hour limit).
  Uses the completed official seed-42 run `context-swap-resub-b200-20261122-5h`
  (training hospitals 0/3/4, validation hospital 1, test hospital 2) and its
  four frozen SimCLR/cross-hospital checkpoints. Evaluates 512 validation
  sources with one donor from each training hospital, across original,
  center-only, context-only, hard-swap, 4-pixel feathered, and 8-pixel
  feathered views; uses 500 paired slide-bootstrap replicates. Inference only:
  no training and no test evaluation. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/intervention-audit-official-seed42-20261206/`.
  - **Status:** completed successfully. Outputs contain 36,864 aligned
    prediction rows, 288 metric rows, 240 paired contrasts, and 500/500 valid
    slide-bootstrap replicates. For frozen SimCLR, AUROC was 0.900 original,
    0.702 center-only, and 0.858 context-only; across the three donor
    hospitals, hard swaps ranged 0.490–0.586 and 8-pixel feathered swaps
    ranged 0.609–0.656. For frozen cross-hospital SimCLR, AUROC was 0.821
    original, 0.819 center-only, and 0.283 context-only; hard and feathered
    swaps ranged 0.818–0.820 across donor hospitals. These are single-seed
    results on 512 sampled patches from 10 validation slides. Mean-filled
    masks and swaps are perturbations; these results do not establish causal
    effects or hospital-population generalization.
- **Context-by-projection full CPU analysis, seed 42** — run
  `context-projection-interaction-official-seed42-20261204-cpu-full`; official
  WILDS split (train hospitals 0/3/4, validation hospital 1, test hospital 2);
  512 validation sources, up to 512 training features per hospital, batch size
  64, 500 paired slide-bootstrap replicates. It compares SimCLR and
  cross-hospital frozen encoders, hospital and matched random directions at
  projection strengths 0/0.5/1, and original/hard-swap/4-pixel/8-pixel
  feathered context views. Inference and logistic-head fitting only; no
  pretraining, fine-tuning, or test evaluation. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/context-projection-interaction-official-seed42-20261204-cpu-full/`.
  - **Status:** completed locally on CPU; no Slurm job ID. No model training
    or test evaluation. The output contains 73,728 aligned prediction rows,
    144 condition-metric rows, 108 context-effect rows, 72 context-by-
    projection interaction rows, and run metadata. All 500 slide-bootstrap
    replicates were valid for the reported comparisons.
  - **Result example:** for SimCLR, full hospital-direction removal changed
    the hard-swap AUROC context effect by +0.0012 (95% paired slide-bootstrap
    interval [−0.0056, +0.0079]) and mean absolute probability-change effect
    by −0.0020 ([-0.0037, +0.0001]) relative to strength zero. The Brier
    context-effect interaction was −0.0018 ([-0.0039, −0.0004]). The
    corresponding cross-hospital sensitivity interaction was −0.0000
    ([-0.0002, +0.0001]). These are single-seed, single-validation-hospital
    results conditional on sampled patches and donors; do not treat them as
    evidence of broad hospital generalization or a confirmed sensitivity
    reduction.
- **Context-by-projection CPU smoke analysis, seed 42** — run
  `context-projection-interaction-official-seed42-20261204-cpu-smoke`; official
  WILDS split (train hospitals 0/3/4, validation hospital 1, test hospital 2);
  32 validation sources, up to 16 training features per hospital, batch size
  16, 100 paired slide-bootstrap replicates. It compares SimCLR and
  cross-hospital frozen encoders, hospital and matched random directions at
  projection strengths 0/0.5/1, and original/hard-swap/4-pixel/8-pixel
  feathered context views. Inference and logistic-head fitting only; no
  pretraining, fine-tuning, or test evaluation. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/context-projection-interaction-official-seed42-20261204-cpu-smoke/`.
  - **Status:** completed locally on CPU; no Slurm job ID. No model training
    or test evaluation. The output contains 4,608 aligned prediction rows,
    144 condition-metric rows, 108 context-effect rows, 72 context-by-
    projection interaction rows, and run metadata.
  - **Smoke result:** at full hospital-direction removal, the hard-swap
    probability-sensitivity interaction versus strength zero was −0.0029
    (95% paired slide-bootstrap interval [−0.0136, +0.0030]) for SimCLR and
    −0.0003 ([-0.0045, +0.0031]) for cross-hospital pretraining. Both
    intervals include zero. These estimates use only 32 validation sources
    and 100 bootstrap replicates; they are a pipeline smoke check, not
    evidence that projection reduces context sensitivity. Rerun with the
    planned 512-source sample and 500 replicates before interpreting results.
- **Official WILDS, seed 42** — run `context-swap-resub-b200-20261122-5h`;
  train hospitals 0/3/4, validation 1, test 2; 50 pretraining and 20 classifier
  epochs, batch 128, learning rate 3e-4.
  - **Models:** ResNet-18 baseline, SimCLR, same-hospital, cross-hospital,
    hospital-diverse, morphology-matched.
  - **Analysis:** validation/test AUROC, AUPRC, Brier; calibration,
    per-hospital performance, context sensitivity (512 centers x 5 contexts),
    donor-match audit, paired comparisons, and the primary interaction with
    500 slide-cluster bootstrap replicates.
- **RePe-style direction removal (subtraction), seed 42** — frozen heads for
  SimCLR, cross-hospital, hospital-diverse, and morphology-matched encoders;
  no-projection and random-direction controls. Subtracted the learned
  hospital component: `z' = z - (z · d)d`; estimated directions from training
  features only. This is RePe-inspired, not a reproduction of published RePe.
  - **Analysis:** tumor metrics, training-only hospital-probe accuracy before
    and after projection, and feature-variance removed.
- **Alternate fold, seed 43** — run
  `context-swap-generalization-pilot-fold4-test2-seed43`; train hospitals
  0/1/3, validation 4, test 2.
  - **Models:** baseline and cross-hospital SimCLR; frozen, hospital/random
    projected, layer-4-only, center-only/context-only, classifier-time
    per-channel optical-density jitter, and stain-jittered SimCLR pretraining.
  - **Analysis:** validation/test AUROC, AUPRC, Brier; calibration,
    per-hospital metrics, context sensitivity, donor audit, and paired
    comparisons.
- **H&E concentration-jitter follow-up, seed 43** — fine-tuned the
  alternate-fold cross-hospital encoder with training-only H&E jitter
  (strength 0.15).
  - **Analysis:** validation/test predictions and a separate performance,
    calibration, context-sensitivity, and donor audit report.
- **RePe-style direction addition, seed 42** — run
  `context-swap-hospital-vector-addition-seed42-20261130`; reused official-split
  SimCLR and cross-hospital checkpoints and fitted frozen heads after adding
  the hospital component: `z' = z + (z · d)d` (doubling its existing
  component). No new pretraining. **Both subtraction and addition were run;
  they are distinct experiments.**
  - **Analysis:** validation/test tumor metrics and training-only
    hospital-probe diagnostics.
- **Context dose-response, seed 43 checkpoints** — inference only; baseline
  and cross-hospital models, 512 patches per held-out split, context doses
  0/25/50/75/100%, random and occupancy-matched donors from each training
  hospital.
  - **Analysis:** per-dose AUROC, AUPRC, Brier, prediction change, and feature
    distance. This original run reports point estimates only; see the paired
    slide-bootstrap rerun below.
- **Dose-response slide-bootstrap rerun, Dec 1 2026** — inference only; reused
  the seed-43 baseline and cross-hospital checkpoints from
  `context-swap-generalization-pilot-fold4-test2-seed43` (train hospitals
  0/1/3, validation 4, test 2). Evaluated the same 512 patches per split and
  donor conditions as the original dose-response analysis, with 500
  whole-slide bootstrap replicates, paired across models, doses, and donor
  conditions within each split. No model training. CUDA was unavailable, so
  inference ran on CPU.
  - **Outputs:** 124 metric rows with percentile 95% intervals and valid
    replicate counts, 63,488 aligned patch predictions, SVG, and metadata in
    `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/dose-response-slide-bootstrap-20261201-cpu/`.
  - **Result example:** cross-hospital validation AUROC for a full context
    swap with a random donor from hospital 0 was 0.5392 (95% slide-bootstrap
    interval [0.4843, 0.6076]; 482 valid replicates). Intervals describe
    within-run slide-sampling uncertainty and are conditional on the sampled
    patches and selected donors.
- **Dose response across all alternate-fold classifiers, seed 43** — Slurm
  job 16072358 submitted to `cs2` on 2026-12-04. Expands the earlier
  baseline/cross-hospital dose analysis to all 11 available classifiers in
  `context-swap-generalization-pilot-fold4-test2-seed43` (including frozen,
  projected, layer-4, center/context-only, stain, and H&E-augmented
  conditions). Uses 512 patches per held-out split, five context doses,
  random and occupancy-matched donors from training hospitals 0/1/3, and 500
  paired slide-bootstrap replicates. Inference only; no training. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/dose-response-all-classifiers-20261204/`.
  - **Status:** job 16072358 completed successfully. Outputs contain 682
    model/split/donor/dose metric rows and 349,184 predictions across all 11
    classifiers. The requested 500 whole-slide replicates were used; some
    AUROC/AUPRC intervals have fewer valid replicates when resamples contain
    only one class. Brier and prediction-change intervals have 500 valid
    replicates.
- **Donor-selection sensitivity rerun, seed 43** — completed local CPU
  inference (no Slurm job); reused baseline and cross-hospital checkpoints
  from the same alternate fold. Validation hospital 4 only; 512 fixed source
  patches; 3 donor selections per source patch and training donor hospital;
  all five context doses; 500 slide-bootstrap replicates. No training. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/dose-response-donor-repeats-20261201-cpu/`.
  - **Outputs:** 182 metric rows, 93,184 sample-aligned predictions with donor
    sample/slide IDs, and 300 donor-sensitivity summary rows. Each donor
    selection remained fixed across doses for the same source patch. The
    final SVG was regenerated from the saved metrics after the plot update; it
    shows the mean across draws, individual-draw estimates, and their
    conditional slide-bootstrap intervals. No new inference was needed.
  - **Result example:** at full replacement with random hospital-0 donors,
    cross-hospital validation AUROC averaged 0.5437 across the three donor
    selections (sample SD 0.0248; range 0.5215–0.5705). This describes
    variation across these three donor draws, not a confidence interval.
- **Confidence-ranked selective prediction, seed 42** — local CPU inference;
  no Slurm job and no model training. Reuses official-split baseline, SimCLR,
  and cross-hospital predictions from `context-swap-resub-b200-20261122-5h`;
  validation hospital 1 and test hospital 2; 500 paired whole-slide bootstrap
  replicates, bootstrap seed 42, confidence `max(p, 1 - p)`, and coverage grid
  5%–100% in 5% increments. Test results are descriptive only.
  - **Status:** completed locally after optimizing bootstrap resampling to
    reuse confidence orderings and slide multiplicity weights. No model
    training. Output:
    `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/selective-prediction-20261201-cpu/`.
  - **Outputs:** 126 model/split/hospital/metric rows, 84 paired
    model-minus-baseline rows, risk-coverage SVG, and metadata. All 500
    bootstrap replicates were valid.
  - **Result example:** on test hospital 2, SimCLR AURC was 0.1670 versus
    baseline 0.2098; paired difference −0.0427 (95% slide-bootstrap interval
    [−0.0575, −0.0136]). Cross-hospital AURC was 0.3612; paired difference
    versus baseline +0.1514 ([+0.0398, +0.2542]). On validation hospital 1,
    the cross-hospital-minus-baseline AURC difference was +0.0035
    ([−0.0023, +0.0235]). Intervals describe within-run slide-sampling
    uncertainty only and do not estimate seed or hospital-population
    variability.
- **Confidence-ranked selective prediction across all alternate-fold
    classifiers, seed 43** — completed locally on CPU; no training. Reuses all
    11 aligned model prediction sets from
    `context-swap-generalization-pilot-fold4-test2-seed43`, with validation
    hospital 4 and test hospital 2; 500 whole-slide bootstrap replicates, seed
    42, confidence `max(p, 1 - p)`, and coverage grid 5%–100%. Test results are
    descriptive only. Output:
    `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/selective-prediction-all-models-20261204-cpu/`.
    - **Outputs:** 462 model/split/hospital/metric rows and 420 paired
      model-minus-baseline rows. All 500 bootstrap replicates were valid.
- **Combined official-split summary across 22 conditions, seed 42** — completed
    locally on CPU; combines the 18 existing baseline/SimCLR-family conditions
    with fine-tuned, frozen, hospital-projected, and random-projected I-JEPA.
    The combined input passed exact validation/test alignment checks for sample,
    hospital, slide, and label IDs. Output:
    `/home/gpasion0/nobackup/archive/context-swap/runs/official-all-model-analysis-seed42-20261204/`.
    - **Outputs:** 44 per-seed model/split rows; 132 metric-summary rows; 124
      paired-difference rows across 31 comparisons; 132 per-hospital metric
      rows; 440 calibration-bin rows; context-sensitivity summaries and HTML
      report. All paired-difference intervals use 500 slide-bootstrap
      replicates. This is one training seed; intervals describe within-run
      slide-sampling uncertainty, not seed or hospital-population variability.
- **Confidence-ranked selective prediction across all 22 official conditions,
    seed 42** — completed locally on CPU; no training. Reuses the aligned
    validation/test predictions in the combined input above; 500 whole-slide
    bootstrap replicates, seed 42, by held-out hospital. Test results are
    descriptive only. Output:
    `/home/gpasion0/nobackup/archive/context-swap/runs/official-all-model-analysis-input-seed42-20261204/selective-prediction-20261204-cpu/`.
    - **Outputs:** 924 model/split/hospital/metric rows and 882 paired
      model-minus-baseline rows. All 500 bootstrap replicates were valid.
- **Context-to-representation mechanism, seed 42** — inference only; frozen
  SimCLR and cross-hospital models, 512 validation centers, one donor per
  training hospital.
  - **Analysis:** prediction/feature changes and alignment with learned
    hospital and random directions.
- **Mechanism performance, seed 42** — inference only; original versus
  swapped validation contexts.
  - **Analysis:** paired AUROC, AUPRC, and Brier changes; 500 slide-cluster
    bootstrap replicates.
- **Directional context-bias summary, seed 42** — run
  `directional-context-bias-seed42-20261203-local`; local CPU analysis (no
  Slurm job), using the existing paired SimCLR-frozen and cross-hospital-frozen
  mechanism predictions. Official WILDS split: training hospitals 0/3/4,
  validation hospital 1; 512 paired validation centers, donors from training
  hospitals 0/3/4, 500 slide-cluster bootstrap replicates, bootstrap seed 42.
  No training or inference.
  - **Status:** completed locally on 2026-12-03. No Slurm job. Output:
    `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/directional-context-bias-seed42-20261203-local/`.
    `directional_context_bias.csv` contains 24 model/donor/label/metric rows;
    all 500 slide-bootstrap replicates were valid for every row. Negative
    source patches (label 0) had positive mean probability shifts for both
    models and all donor hospitals; for SimCLR these ranged from +0.235 to
    +0.383, versus +0.0011 to +0.0021 for cross-hospital pretraining.
    Positive-source shifts for SimCLR were negative (−0.095 to −0.308), but
    their intervals included zero. Cross-hospital positive-source shifts were
    near zero; the hospital-0 interval was negative, while hospitals 3 and 4
    included zero. Intervals describe slide-sampling uncertainty conditional
    on these selected centers and donors, not variation across donor draws,
    seeds, or hospitals.
- **Same-hospital donor control, seed 42** — inference only; matched validation
  centers across frozen SimCLR and cross-hospital models; validation-hospital
  versus training-hospital donors.
  - **Analysis:** donor-origin effects on predictions, features, direction
    alignment, and paired metrics; 500 slide-cluster bootstrap replicates.
    Jobs 15904923 and 15904984 completed; 15904984 is the final rerun.
- **Data checks** — read-only WILDS split/label/hospital audit; visual check
  of six training patches and six swaps.
  - **Analysis:** confirmed centers were preserved; square seams were visible.
    Not expert pathology review.
- **I-JEPA pretraining, seed 42** — official WILDS split; job 15904014 timed
  out at pretraining epoch 40/50 and saved no checkpoint. A second run,
  job 15941007, completed all 50 pretraining epochs and saved
  `/home/gpasion0/nobackup/archive/context-swap/runs/ijepa-standard-20261201-seed42-long/ijepa/ijepa.pt`,
  then was preempted during classifier epoch 15/20. No classifier checkpoint
  or evaluation metrics were produced by that job.
- **I-JEPA classifier recovery, seed 42** — job 16044038 submitted on `cs2`
  (one H100, 8 CPUs, 64 GiB, regular `cs` QOS, 24-hour limit). This is a
  downstream recovery, not a continuation of the partially trained classifier:
  it loads the I-JEPA encoder checkpoint from run
  `ijepa-standard-20261201-seed42-long` (pretraining job 15941007), skips
  pretraining, and initializes/trains the fine-tuned tumor classifier anew.
  Job 15941007 completed all 50 pretraining epochs and saved
  `/home/gpasion0/nobackup/archive/context-swap/runs/ijepa-standard-20261201-seed42-long/ijepa/ijepa.pt`,
  then was preempted during classifier epoch 15/20; it produced no final
  classifier checkpoint or evaluation metrics.
  - **Submitted configuration:** run
    `ijepa-standard-resumed-seed42-20261203`, variant `ijepa`, seed 42,
    `--device cuda`, `--no-download`; official defaults of 20 classifier epochs,
    batch size 128, learning rate 3e-4, and 4 data-loader workers. It evaluates
    the fine-tuned condition only; frozen/projection controls are not part of
    this recovery. Context-sensitivity evaluation uses 512 samples and 5
    contexts per sample.
  - **Code snapshot:** `21090d2a882c522c24daf74a894d3a6060b49350` contains the
    tracked training code and submission script present when this job was
    submitted.
  - **Split provenance:** official Camelyon17-WILDS train/validation/test
    splits; training hospitals 0/3/4, validation hospital 1, test hospital 2.
    The `id_val` split is unused. This standard run uses the official WILDS
    split rather than a separately generated `fold_metadata.json`.
  - **Output directory:**
    `/home/gpasion0/nobackup/archive/context-swap/runs/ijepa-standard-resumed-seed42-20261203/ijepa/`.
    Expected artifacts are `ijepa-classifier.pt`,
    `ijepa-validation-predictions.npz`, `ijepa-test-predictions.npz`, and
    `results.json`. Prediction export records `sample_ids`, `hospital_ids`,
    `slide_ids`, `labels`, and `probabilities`; code checks prediction,
    sample-ID, and slide-ID counts agree and uses ordered inference. The
    recovered classifier and both prediction arrays were verified after job
    completion. Their 34,904 validation and 85,054 test sample IDs, hospital
    IDs, slide IDs, and labels match the official baseline arrays exactly.
  - **Status:** job 16044038 completed successfully on 2026-12-04. Validation:
    AUROC 0.9361, AUPRC 0.9464, Brier 0.1107; test: AUROC 0.8278, AUPRC
    0.8283, Brier 0.3383. The 512-center/five-context sensitivity summaries
    are present for both splits. The source pretraining checkpoint SHA-256 is
    `028b1cb617da881c90859e0f007cd7585b2b523104301914abed543f8ad1bdb4`.
    This recovery produced the fine-tuned I-JEPA condition only; projection
    controls are tracked separately below.
- **I-JEPA frozen projection controls, seed 42 — local attempt** — failed
  locally on 2026-12-04 before feature extraction or output creation because
  the visible T4 device returned `CUDA_ERROR_DEVICE_UNAVAILABLE`. No model
  artifacts were changed. Resubmitted as Slurm job 16070096 on `cs3` (one
  GPU, 8 CPUs, 64 GiB, 24-hour limit), reusing the completed seed-42
  pretraining checkpoint and existing fine-tuned results. Run name:
  `ijepa-frozen-projection-controls-official-seed42-20261204`. It adds the
  frozen linear head, hospital-direction removal, and random-direction
  control; uses up to 512 training features per hospital, 20 head epochs,
  batch size 128, learning rate 3e-4; and evaluates validation/test metrics
  and context sensitivity. No pretraining or encoder fine-tuning. Output is
  the existing I-JEPA run directory above.
  - **Status:** job 16070096 completed successfully. Added
    `ijepa-frozen`, `ijepa-hospital-projected`, and `ijepa-random-projected`
    prediction sets for both held-out splits, each with 512-center/five-
    context sensitivity summaries. For the frozen / hospital-projected /
    random-projected heads, validation AUROC was 0.9292 / 0.9289 / 0.9289
    and test AUROC was 0.8245 / 0.8235 / 0.8221. These single-seed metrics
    are descriptive; projection did not produce an evident tumor-AUROC gain.
- **Projection-strength frontier across available SimCLR encoders, seed 42** —
  Slurm job 16070097 submitted on `cs2` (one GPU, 8 CPUs, 64 GiB, 24-hour
  limit); run name `projection-frontier-all-five-official-seed42-20261204-cpu`.
  Official WILDS split; all five available SimCLR-family encoders (SimCLR,
  same-hospital, cross-hospital, hospital-diverse, morphology-matched);
  strengths 0/0.25/0.5/0.75/1, up to 512 training features per hospital, 512
  validation patches, seed 42. Frozen feature extraction and linear-head
  analysis only; no training or test evaluation. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/projection-frontier-all-five-official-seed42-20261204-cpu/`.
  - **Status:** Slurm job 16070097 completed successfully. The CSV contains 50
    validation-only rows: five encoder variants, hospital and random
    directions, and five projection strengths. Each row uses the same
    512-patch validation sample; test metrics are empty and metadata confirms
    that no test samples were evaluated. This is a deterministic validation
    analysis without bootstrap intervals.
- **Context-swap seam sensitivity, seed 42** — Slurm job 16070098 submitted on
  2026-12-04 to `cs2` (one GPU, 8 CPUs, 64 GiB,
  24-hour limit); run name
  `context-swap-seam-sensitivity-official-seed42-20261204-cpu`. Official
  WILDS split; paired SimCLR-frozen and cross-hospital-frozen checkpoints, 512
  validation sources, original/hard-swap/4-pixel/8-pixel feathered views,
  500 slide-bootstrap replicates, seed 42. Inference only; no training or
  test evaluation. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/seam-sensitivity-official-seed42-20261204-cpu/`.
  - **Status:** Slurm job 16070098 completed successfully. Outputs contain
    12,288 predictions, 32 model/condition/metric rows, and 40 paired-change
    rows for the two frozen models and four seam conditions. All 500
    slide-bootstrap replicates were valid; test data were not evaluated.
- **Official-split dose-response across available classifiers, seed 42** —
  Slurm job 16070117 submitted on 2026-12-04 to `cs2` (one GPU, 8 CPUs,
  64 GiB, 24-hour limit); run name
  `dose-response-official-all-models-seed42-20261204`. Covers baseline,
  SimCLR, same-hospital, cross-hospital, hospital-diverse,
  morphology-matched, and I-JEPA classifiers on the official WILDS split
  (training hospitals 0/3/4, validation 1, test 2). Uses 512 patches per
  held-out split, five context doses, random and occupancy-matched donors from
  each training hospital, one donor selection, and 500 paired slide-bootstrap
  replicates. Inference only; no training. Checkpoints are symlinked into the
  analysis input directory
  `/home/gpasion0/nobackup/archive/context-swap/runs/official-all-model-dose-response-input-seed42-20261204/`.
  Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/dose-response-official-all-models-seed42-20261204/`.
  - **Submission correction:** job 16070117 exited successfully in 15 seconds
    but did not invoke the module's CLI, so it produced no analysis outputs.
    The output directory was confirmed absent. Resubmitted as job 16071288
    using the verified `context-swap-dose-response` entry point; this
    corrected run completed successfully. It produced 434 metric rows,
    222,208 aligned predictions, and 2,100 donor-sensitivity rows across all
    seven models, validation/test, five doses, random and occupancy-matched
    donors from hospitals 0/3/4, and 500 valid slide-bootstrap replicates.
- **Official-split dose-response across all 22 completed conditions, seed
  42** — Slurm job 16078167 completed successfully on `cs2` in 48 minutes
  (one GPU, 8 CPUs, 64 GiB). Expands the earlier seven-classifier run to every official
  checkpointed condition, including frozen/projected controls and all four
  I-JEPA conditions. Uses 512 patches per held-out split, five context doses,
  random and occupancy-matched donors from training hospitals 0/3/4, one donor
  selection, and 500 paired slide-bootstrap replicates. Inference only; no
  training. The 22 checkpoint symlinks are staged at
  `/home/gpasion0/nobackup/archive/context-swap/runs/official-all-22-model-dose-response-input-seed42-20261204/`.
  Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/dose-response-official-all-22-conditions-seed42-20261204/`.
  - **Status:** completed successfully with 1,364 metric rows and 698,368
    aligned prediction rows across 22 models, validation/test, five doses,
    and random/occupancy-matched donors. All requested 500 bootstrap
    replicates were run; metric-specific valid-replicate counts are recorded
    in `metrics.csv`. No models were trained.
- **I-JEPA context-to-representation mechanism, seed 42** — Slurm job 16070116
  submitted on 2026-12-04 to `cs2` (one GPU, 8 CPUs, 64 GiB, 24-hour limit);
  run name `mechanism-ijepa-official-seed42-20261204`. Reuses the completed
  fine-tuned I-JEPA classifier, samples 512 official validation centers, and
  draws one donor per training hospital. Measures probability/feature changes
  and alignment to training-derived hospital and random directions. Inference
  only; no training or test evaluation. Output:
  `/home/gpasion0/nobackup/archive/context-swap/runs/mechanism-ijepa-official-seed42-20261204/`.
  - **Status:** job 16070116 completed successfully. The outputs contain 1,536
    paired predictions (512 validation centers x 3 training-hospital donors)
    and three donor-hospital summary rows. No training or test evaluation.
- **Completed Slurm jobs:** baseline 15644898; SimCLR 15673044; same-hospital
  15673045; cross-hospital 15673046; hospital-diverse 15673047;
  morphology-matched 15748683; main analyses 15748202, 15748496, 15748684,
  15748942; I-JEPA controls 16070096; projection frontier 16070097;
  seam sensitivity 16070098; I-JEPA mechanism 16070116;
  all-model dose responses 16071288 and 16072358; official 22-condition dose
  response 16078167;
  alternate-fold models 15748941; H&E follow-up/analysis
  15749052/15749053; dose response 15884538; mechanism 15904544; same-hospital
  controls 15904923/15904984; direction addition 15905468.

### Interrupted, failed, or not run

- A proposed five-fold, three-seed generalization batch was canceled and
  produced no results:
  eight jobs started but were canceled within 5–7 minutes; seven were canceled
  before starting. The started runs left fold metadata only, no checkpoints,
  predictions, or analyses.
- Early training attempts 15539798 and 15644701 failed because no GPU was
  available. SimCLR job 15644899 timed out and was continued from its saved
  checkpoint in 15673044. The first analysis attempt (15673049) failed because
  baseline prediction files lacked `slide_ids`; later analysis retries
  completed. The morphology-matched run was canceled once (15748677), then
  completed as 15748683.
- Canceled-before-start jobs: 15641744, 15641858, 15644672, 15644782,
  15672914, 15903969, and 15905380. GPU/CUDA smoke and preflight jobs
  (15641694, 15644788, 15644795, 15673006) were checks, not research results.
- No other model-family training runs are scheduled in the current study.

## Results

Metric order in each cell is **AUROC / AUPRC / Brier score**. Values are
rounded to four decimals; Brier is lower-is-better. “Validation” and “test”
are the held-out hospitals in that run's split.

### Official WILDS split — seed 42

| Condition | Validation | Test |
|---|---:|---:|
| Baseline | 0.9522 / 0.9507 / 0.0958 | 0.7926 / 0.8172 / 0.2784 |
| SimCLR | 0.9069 / 0.8989 / 0.1414 | **0.8537 / 0.8756 / 0.2471** |
| Same-hospital | 0.9397 / 0.9280 / 0.0989 | 0.7437 / 0.7380 / 0.3716 |
| Cross-hospital | 0.9519 / 0.9497 / 0.0924 | 0.6485 / 0.6559 / 0.3984 |
| Hospital-diverse | **0.9664 / 0.9652 / 0.0738** | 0.5581 / 0.6103 / 0.4069 |
| Morphology-matched | 0.9245 / 0.9230 / 0.1217 | 0.7892 / 0.7681 / 0.3872 |
| SimCLR frozen | 0.8802 / 0.8798 / 0.1756 | 0.8326 / 0.8346 / 0.2269 |
| SimCLR hospital-projected | 0.8807 / 0.8815 / 0.1759 | 0.8332 / 0.8371 / 0.2249 |
| SimCLR random-projected | 0.8801 / 0.8798 / 0.1756 | 0.8314 / 0.8336 / 0.2273 |
| Cross-hospital frozen | 0.7821 / 0.7650 / 0.2079 | 0.7045 / 0.6801 / 0.2393 |
| Cross-hospital hospital-projected | 0.7819 / 0.7651 / 0.2071 | 0.7026 / 0.6781 / 0.2413 |
| Cross-hospital random-projected | 0.7821 / 0.7650 / 0.2078 | 0.7044 / 0.6799 / 0.2393 |
| Hospital-diverse frozen | 0.7850 / 0.7685 / 0.2125 | 0.6958 / 0.6566 / 0.2481 |
| Hospital-diverse hospital-projected | 0.7842 / 0.7679 / 0.2103 | 0.6961 / 0.6554 / 0.2503 |
| Hospital-diverse random-projected | 0.7849 / 0.7684 / 0.2125 | 0.6960 / 0.6565 / 0.2480 |
| Morphology-matched frozen | 0.8029 / 0.8066 / 0.1978 | 0.7074 / 0.6704 / 0.2393 |
| Morphology-matched hospital-projected | 0.8028 / 0.8066 / 0.1975 | 0.7071 / 0.6696 / 0.2400 |
| Morphology-matched random-projected | 0.8029 / 0.8066 / 0.1978 | 0.7074 / 0.6704 / 0.2393 |

### Alternate fold — seed 43

| Condition | Validation | Test |
|---|---:|---:|
| Baseline | 0.9133 / 0.9128 / 0.1918 | 0.5675 / 0.4847 / 0.5183 |
| Cross-hospital | 0.2063 / 0.3492 / 0.5008 | 0.6055 / 0.5244 / 0.5006 |
| Cross-hospital frozen | 0.7166 / 0.6319 / 0.2120 | 0.6896 / 0.6505 / 0.2338 |
| Cross-hospital hospital-projected | 0.6990 / 0.6204 / 0.2216 | 0.7069 / 0.6650 / 0.2254 |
| Cross-hospital random-projected | 0.7166 / 0.6320 / 0.2120 | 0.6897 / 0.6506 / 0.2337 |
| Cross-hospital layer-4-only | 0.8827 / 0.8581 / 0.2122 | 0.7934 / 0.7547 / 0.2027 |
| Cross-hospital center-only | 0.6309 / 0.5351 / 0.3861 | 0.6966 / 0.6354 / 0.3090 |
| Cross-hospital context-only | 0.5686 / 0.5016 / 0.5005 | 0.5031 / 0.4485 / 0.5000 |
| Cross-hospital stain-jittered classifier | **0.9878 / 0.9893 / 0.0622** | **0.9892 / 0.9910 / 0.0403** |
| Stain-jittered SimCLR pretraining | 0.8078 / 0.8315 / 0.4000 | 0.9172 / 0.9324 / 0.2321 |
| H&E concentration-jitter classifier | 0.8339 / 0.8031 / 0.4745 | 0.8791 / 0.8993 / 0.4670 |

The stain-jittered classifier is the highest raw score observed, but is one
seed on one alternate fold and has not been independently reproduced.

### Hospital-direction addition — official split, seed 42

| Condition | Validation | Test |
|---|---:|---:|
| SimCLR hospital-component added | 0.8803 / 0.8801 / 0.1760 | 0.8334 / 0.8354 / 0.2258 |
| Cross-hospital hospital-component added | 0.7818 / 0.7645 / 0.2094 | 0.7078 / 0.6840 / 0.2366 |

### Analysis and inference results

- **Cross-fold primary-interaction analysis, seed 42** — run
  `fold-comparison-primary-interaction-20261204-cpu`; compares the completed
  official fold (training hospitals 0/3/4, validation 1, test 2; training seed
  42) and alternate fold (training hospitals 0/1/3, validation 4, test 2;
  training seed 43). The primary conditions are SimCLR frozen, SimCLR
  hospital-projected, cross-hospital frozen, and cross-hospital
  hospital-projected. Uses validation predictions only, with 200 paired
  slide-bootstrap replicates per fold and bootstrap seed 42. Analysis only;
  no model training or inference, and test predictions are not loaded.
  - **Output:** `/home/gpasion0/nobackup/archive/context-swap/runs/fold-comparison-primary-interaction-20261204-cpu/`.
  - **Status:** completed locally on CPU; no Slurm job ID. Hospital 1 has all
    four conditions and 34,904 validation patches. Its interaction estimate is
    −0.00061 AUROC (95% paired slide-bootstrap interval
    [−0.00125, +0.00047]; 200/200 valid replicates), which is inconclusive
    because the interval includes zero. Hospital 4 has 132,052 validation
    patches but lacks `simclr-frozen` and `simclr-hospital-projected`, so its
    interaction is not estimable; the report records those conditions as
    missing. Direction consistency across folds cannot be assessed. No
    cross-fold estimate is pooled.
  - **Outputs:** `primary_interactions.csv`,
    `primary_interaction_consistency.csv`, fold comparison report, and run
    metadata in the output directory above. Existing baseline-relative
    comparisons and validation metrics are also reproduced there.
- **Fold-aware validation comparison, official seed 42 and alternate-fold
  seed 43** — run `fold-comparison-validation-only-seed42-20261204-cpu`;
  local CPU analysis (no Slurm job), comparing the completed official run
  (validation hospital 1) with the completed alternate-fold run (validation
  hospital 4). Common conditions: baseline, cross-hospital, cross-hospital
  frozen, hospital-projected, and random-projected. Uses validation
  predictions only, with 200 paired slide-bootstrap replicates per fold and
  bootstrap seed 42. No model training or inference; test predictions are not
  loaded.
  - **Output:** `/home/gpasion0/nobackup/archive/context-swap/runs/fold-comparison-validation-only-seed42-20261204-cpu/`.
  - **Status:** completed locally on CPU; no model training or inference.
    Outputs include 30 fold/condition/metric rows, 24 paired baseline-relative
    contrasts, direction summaries, HTML report, and metadata. All 200 paired
    slide-bootstrap replicates were valid for every contrast. Test prediction
    artifacts were not loaded.
  - **Result:** AUROC and AUPRC were lower for all four shared cross-hospital
    conditions than baseline on both validation hospitals. For the fine-tuned
    cross-hospital model, the AUROC difference was −0.0003 on hospital 1
    (95% slide-bootstrap interval [−0.0079, +0.0086]) and −0.7069 on hospital
    4 ([-0.8204, -0.1539]). Its Brier difference changed direction: −0.0034
    on hospital 1 ([-0.0174, +0.0191]) and +0.3090 on hospital 4
    ([-0.0026, +0.4896]). Results remain separate by fold; training hospitals
    and seeds differ, so this is descriptive consistency evidence, not an
    estimate of hospital-population generalization.
- **Fold-aware validation comparison, final code verification** — run
  `fold-comparison-validation-only-seed42-20261204-cpu-final`; reruns the same
  completed official seed-42 and alternate-fold seed-43 validation artifacts
  with the final shared-condition filtering and undefined-metric handling.
  Uses 200 paired slide-bootstrap replicates per fold, bootstrap seed 42;
  no training, inference, or test-prediction loading.
  - **Output:** `/home/gpasion0/nobackup/archive/context-swap/runs/fold-comparison-validation-only-seed42-20261204-cpu-final/`.
  - **Status:** completed locally on CPU. The final output contains five
    shared conditions, 30 validation metric rows, 24 paired contrasts, and
    direction summaries. All 200 slide-bootstrap replicates were valid for
    every contrast. Metadata lists the fold-specific conditions excluded from
    the cross-fold comparison; test prediction artifacts were not loaded.
    The final estimates match the initial report.
- **Projection-strength frontier (submitted local CPU; no Slurm job ID)** —
  run `projection-frontier-official-seed42-20261203-cpu`; SimCLR and
  cross-hospital checkpoints from the official WILDS seed-42 run. Strengths
  0/0.25/0.5/0.75/1; up to 512 training features per hospital and 512
  validation patches; seed 42. Frozen-encoder feature extraction and
  logistic-head analysis only; no pretraining, fine-tuning, or test evaluation.
  - **Preflight:** all 93 tests passed; the official splits and both
    checkpoints loaded successfully. The split contains 302,436 train,
    34,904 validation, and 85,054 test patches; hospitals are 0/3/4, 1, and 2,
    respectively.
  - **Output:** `/home/gpasion0/nobackup/archive/context-swap/runs/projection-frontier-official-seed42-20261203-cpu/`.
  - **Status:** completed locally on CPU; no model training and no test
    evaluation. The 20 validation-only rows and plot are in the output
    directory above. This is a deterministic 512-patch sample with no
    bootstrap intervals, so treat the small AUROC differences as descriptive.
  - **Validation result:** hospital-direction removal reduced training
    hospital-probe accuracy from 85.3% to 73.2% for SimCLR and from 71.6% to
    48.4% for cross-hospital pretraining at strength 1.0. AUROC changed only
    from 0.8223 to 0.8238 for SimCLR and 0.7483 to 0.7493 for cross-hospital.
    Partial strengths retained nearly the same AUROC and generally reduced
    probe accuracy much less; the random-direction control did not reproduce
    the large probe reduction. This sample does not establish a meaningful
    performance gain or select a strength for test evaluation.
- **Hospital-direction removal:** training-only hospital-probe accuracy
  changed from 85.3% to 73.5% for SimCLR and 71.6% to 48.4% for
  cross-hospital. Random projection changed these to 85.0% and 71.6%.
  Tumor AUROC did not meaningfully improve. Primary validation interaction:
  **−0.00061** (95% slide-bootstrap CI **[−0.00122, 0.00054]**, 500
  replicates).
- **Mechanism / donor-context performance:** across 512 validation centers,
  mean absolute probability change / feature cosine distance was 0.4168 /
  0.9098 for frozen SimCLR and 0.0061 / 0.0031 for frozen cross-hospital.
  Swapping all training-hospital contexts changed SimCLR AUROC by −0.3597
  (CI [−0.3949, −0.2323]), AUPRC by −0.3408 ([-0.4961, −0.1228]), and
  Brier by +0.2241 ([+0.1482, +0.2643]). Cross-hospital changes were −0.0022
  (AUROC; [-0.0059, −0.0006]), −0.0011 (AUPRC; [-0.0334, +0.0027]), and
  +0.0011 (Brier; [+0.0007, +0.0020]). Each interval used 500 paired
  slide-cluster bootstrap replicates.
- **Same-hospital donor control:** mean absolute probability changes were
  0.3746 (same-hospital) / 0.4168 (cross-hospital) for SimCLR and
  0.0049 / 0.0061 for cross-hospital pretraining. The pretraining-by-donor-
  origin interaction for probability change was −0.0411 (95% CI
  [−0.1350, +0.0145]); feature-displacement and direction-alignment contrasts
  are in the recorded CSVs.
- **Morphology donor audit:** mean 4 x 4 occupancy-descriptor distance was
  0.2317 for matched donors versus 0.5301 for random donors; matched distance
  was lower in 97.07% of 1,536 pairs. This measures coarse occupancy, not
  semantic histomorphology.
- **Dose response:** 512 patches per split; each value below is mean AUROC at
  100% replacement across the three donor hospitals (not pooled predictions).
  The table reports the original pilot's point estimates; the
  slide-bootstrap rerun and its per-condition confidence intervals are
  recorded above.

| Model / split | Original | Random donors | Occupancy-matched donors |
|---|---:|---:|---:|
| Baseline / validation | 0.920 | 0.577 | 0.458 |
| Baseline / test | 0.617 | 0.519 | 0.544 |
| Cross-hospital / validation | 0.173 | 0.534 | 0.382 |
| Cross-hospital / test | 0.636 | 0.498 | 0.621 |

Effects varied by model, held-out hospital, donor, and dose; full dose-level
AUROC/AUPRC/Brier, probability-change, feature-distance, and prediction rows
are in `.../context-swap-generalization-pilot-fold4-test2-seed43/dose-response/metrics.csv`.

### Complete result artifacts

- Official-split model metrics, paired comparisons, calibration, context
  sensitivity, per-hospital metrics, primary interaction, and donor audit:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/analysis/`
- Alternate-fold metrics and diagnostics:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/analysis/`
  and `analysis-hed-augmentation/`
- Mechanism pairs/summaries and paired performance:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/mechanism-*/`
- Same-hospital donor pairs, sensitivity, and performance contrasts:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/hospital-context-control-final-seed42-20261130/`
- Dose-response full grid and sample-aligned predictions:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/dose-response/`
- Dose-response slide-bootstrap intervals and aligned predictions:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/dose-response-slide-bootstrap-20261201-cpu/`
- Model results and prediction files for each run are retained beside these
  analysis folders. These artifacts contain the full-precision values and
  per-condition outputs behind the rounded summaries above.
