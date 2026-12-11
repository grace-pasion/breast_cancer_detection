# Results story: hospital context and breast-cancer detection

This is a plain-language synthesis of the trained models, steering-vector
experiments, and completed analyses. It is a results document, not a finished
manuscript; the literature review and manuscript drafting can remain open.
The [experiment log](./EXPERIMENTS.md) is the run-by-run record and links to
the retained outputs. The [paper outline](./PAPER_OUTLINE.md) contains the
current manuscript framing.

## The short version

The strongest supported story is **not** that hospital-direction removal or
context swapping solved hospital generalization. Instead:

1. Performance on the validation hospital was high for many models, but the
   ranking changed on the held-out test hospital. On the official split,
   fine-tuned SimCLR had the highest test AUROC among the original 22
   conditions (0.8537); hospital-diverse pretraining, despite the best
   validation AUROC (0.9664), had test AUROC 0.5581.
2. Models differed sharply in how much donor-context changes affected their
   predictions. Frozen cross-hospital features were much less sensitive to
   context swaps than frozen SimCLR features, but that relative stability did
   not mean better test discrimination.
3. Removing a training-derived hospital direction reduced hospital-probe
   accuracy in some analyses, but also reduced tumor-probe performance and
   did not improve held-out tumor AUROC. The primary projection-by-pretraining
   interaction was near zero and inconclusive.
4. The later hospital-balanced classifier did not improve test performance:
   its test AUROC was 0.4236. Its context, calibration, and intervention
   analyses are useful diagnostics, not evidence that balancing fixed
   generalization.

The conservative interpretation is that the study found meaningful
model-specific context sensitivity and a validation/test performance gap, but
no reliable evidence that the tested context or hospital-direction
interventions improved out-of-hospital prediction. All main comparisons use
one training seed and one held-out validation/test hospital pair; slide
bootstrap intervals do not measure across-seed or across-hospital uncertainty.

## Study setup and scope

The official WILDS split trains on hospitals 0, 3, and 4, validates on
hospital 1, and tests on hospital 2. The original comparison contains 22
completed model conditions: the supervised baseline; fine-tuned
SimCLR, same-hospital, cross-hospital, hospital-diverse, and
morphology-matched models; and frozen-head, hospital-projected, and
random-projected variants for four pretrained encoders. I-JEPA and a
random-initialized ViT capacity control were also analyzed. The later
cross-hospital-balanced classifier is reported separately because it is not
one of the original 22 conditions or the four-cell projection interaction.

The alternate fold uses training hospitals 0, 1, and 3, validation hospital
4, and test hospital 2, with seed 43. It is an exploratory, separate
experiment: it is not pooled with the official fold. In particular, two
SimCLR cells required for the primary interaction are missing there, so that
interaction cannot be estimated for the alternate fold.

In the metric tables below, each validation/test cell is
**AUROC / AUPRC / Brier score**. Higher AUROC and AUPRC are better; lower
Brier score is better. These are point estimates, not across-seed averages.

## Model performance

### Official split, original 22 conditions (seed 42)

| Model condition | Validation | Test |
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
| I-JEPA | 0.9361 / 0.9464 / 0.1107 | 0.8278 / 0.8283 / 0.3383 |
| I-JEPA frozen | 0.9292 / 0.9355 / 0.1263 | 0.8245 / 0.7495 / 0.1784 |
| I-JEPA hospital-projected | 0.9289 / 0.9353 / 0.1280 | 0.8235 / 0.7475 / 0.1793 |
| I-JEPA random-projected | 0.9289 / 0.9352 / 0.1261 | 0.8221 / 0.7454 / 0.1798 |

The most important performance pattern is the validation/test mismatch.
Hospital-diverse was best on validation but transferred poorly to test.
SimCLR was less impressive on validation than the supervised or
hospital-diverse models, but had the best test AUROC in this comparison.
Projection variants were very close to their unprojected frozen-head
counterparts. Thus, validation ranking alone did not identify a universally
best method, and the small differences between frozen/projected variants
should not be treated as robust gains.

### Separate official-split models

| Model | Validation | Test |
|---|---:|---:|
| Random-initialized ViT-Base/16 | 0.8760 / 0.8872 / 0.1553 | 0.7449 / 0.7023 / 0.2476 |
| Cross-hospital-balanced | 0.9078 / 0.8967 / 0.1650 | 0.4236 / 0.4425 / 0.4949 |

The balanced model's test result is substantially below the baseline
(AUROC 0.7926) and the original fine-tuned cross-hospital model (0.6485).
Balancing therefore did not improve test generalization in this run.
Temperature scaling reduced its test NLL from 6.748 to 1.831, but the
paired intervals for Brier and ECE changes included zero; calibration of
confidence did not repair its poor ranking or operating point.

The ViT validation AUROC was below the ResNet baseline by 0.0762
(95% paired slide-bootstrap interval [−0.2630, −0.0079]). I-JEPA's
validation AUROC exceeded ViT by 0.0601, but its interval included zero
([−0.0229, +0.2570]). These are single-seed comparisons on one validation
hospital.

### Alternate fold, seed 43

| Model condition | Validation | Test |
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

The stain-jittered classifier is the highest raw score observed, but it is a
single result on the alternate fold and has not been independently
reproduced. It should be treated as a promising follow-up, not as the
study's established best model. On both validation folds, the shared
cross-hospital conditions had lower AUROC and AUPRC than the baseline, but
the size and calibration of those differences varied substantially between
folds. For the fine-tuned cross-hospital model, the AUROC difference from
baseline was −0.0003 on official validation hospital 1 (95% interval
[−0.0079, +0.0086]) and −0.7069 on alternate validation hospital 4
([−0.8204, −0.1539]). The folds use different training hospitals and seeds,
so this contrast is descriptive evidence of split sensitivity, not a
hospital-population estimate.

## Hospital-direction steering experiments

The hospital direction was estimated from training features only. For a
unit direction `d`, removal used `z' = z - (z · d)d`; addition used
`z' = z + (z · d)d`. This is a linear, RePe-inspired representation
intervention, not a reproduction of published RePe.

The primary question was whether hospital-direction projection interacted
with the pretraining condition. The official validation AUROC interaction
was **−0.00061** (95% paired slide-bootstrap interval **[−0.00122,
+0.00054]**, 500 replicates). The interval includes zero, so the result is
inconclusive and does not support a reliable interaction benefit.

At full projection strength in the frontier analysis, training-only
hospital-probe accuracy fell from 85.3% to 73.2% for SimCLR and from 71.6%
to 48.4% for cross-hospital features. Random projection did not reproduce
the same probe reduction. But validation AUROC barely moved in the
512-patch frontier sample: SimCLR 0.8223 to 0.8238 and cross-hospital
0.7483 to 0.7493. The probe result is not itself a tumor-performance gain.

In the training-slide probe analysis, hospital-projected representations
also reduced tumor-probe AUROC: the projected SimCLR and cross-hospital
probes were 0.858 and 0.756, compared with 1.000 for both corresponding
unprojected conditions. These probes were fit and evaluated on held-out
slides from training hospitals only. They are descriptive and suggest a
trade-off in the measured features, not successful removal of all
hospital information or a test-hospital mechanism.

Adding the hospital component also produced only small changes. Test AUROC
was 0.8334 versus 0.8326 for SimCLR and 0.7078 versus 0.7045 for
cross-hospital. The available results do not show a reliable performance
benefit from either adding or removing the direction.

## What the completed analyses show

The official seed-42 closeout checklist contains 16 applicable analysis
families. Their scopes differ: not every diagnostic applies to every model.
The full protocols, intervals, metadata, and run locations are recorded in
the [experiment log](./EXPERIMENTS.md).

### Where to find the result files

The paths in the table are relative to these archive roots:

- **OFFICIAL SUMMARY**:
  `/home/gpasion0/nobackup/archive/context-swap/runs/official-all-model-analysis-seed42-20261204/`
- **OFFICIAL ANALYSIS**:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-resub-b200-20261122-5h/`
- **BALANCED**:
  `/home/gpasion0/nobackup/archive/context-swap/runs/hospital-balanced-analyses-official-seed42-20261209/`
- **ALT-FOLD**:
  `/home/gpasion0/nobackup/archive/context-swap/runs/context-swap-generalization-pilot-fold4-test2-seed43/`
- **RUNS**:
  `/home/gpasion0/nobackup/archive/context-swap/runs/`

The model-score tables are in `OFFICIAL SUMMARY/metrics_summary.csv` (all
original 22 conditions), `BALANCED/performance-summary/` (balanced model),
and `ALT-FOLD/` (alternate-fold models). The separate ViT outputs are under
`RUNS/vit-baseline-official-seed42-20261206/vit-baseline/`.

The steering results are in `OFFICIAL SUMMARY/metrics_summary.csv` for the
frozen/projected/random-projected score comparisons;
`RUNS/fold-comparison-primary-interaction-20261204-cpu/` for the primary
interaction; `RUNS/projection-frontier-official-seed42-20261203-cpu/` and
`RUNS/projection-frontier-all-five-official-seed42-20261204-cpu/` for
projection-strength results; and
`RUNS/context-swap-hospital-vector-addition-seed42-20261130/` for direction
addition. I-JEPA's mechanism outputs are in
`RUNS/mechanism-ijepa-official-seed42-20261204/`.

| Analysis family | Main result | Results location |
|---|---|---|
| Performance and per-hospital metrics | The 22-condition results above show strong validation scores but materially different test rankings. The balanced model's test AUROC was 0.4236. | `OFFICIAL SUMMARY/metrics_summary.csv`, `hospital_metrics_summary.csv`, and `paired_differences.csv`; `BALANCED/performance-summary/` |
| Calibration transfer | A validation-fitted positive temperature was frozen before test evaluation. Across the original 18 conditions, test Brier, NLL, and ECE point estimates improved in all conditions; paired intervals excluded zero for 12, 9, and 6 conditions, respectively. AUROC and AUPRC did not change. | `OFFICIAL ANALYSIS/validation-to-test-calibration-transfer-official-seed42-20261206-cpu/`; `BALANCED/calibration-transfer/` |
| Threshold / operating-point transfer | At a validation target of 95% sensitivity, test sensitivity was 0.5578 for baseline, 0.6139 for SimCLR, 0.2297 for cross-hospital, and 0.1516 for cross-hospital-balanced. These are patch-level results for this hospital pair, not clinical thresholds. | `RUNS/operating-point-transfer-official-seed42-20261208-cpu/`; `BALANCED/operating-point-transfer-four-models/` |
| Selective prediction | For the balanced model, validation AURC was 0.0885 versus 0.5101 on test. At 5% test coverage, selective error was 0.3174 with a wide interval [0.0027, 0.7359]; useful test-time risk ranking is not established. | `RUNS/official-all-model-analysis-input-seed42-20261204/selective-prediction-20261204-cpu/`; `BALANCED/selective-prediction/`; alternate-fold results in `ALT-FOLD/selective-prediction-all-models-20261204-cpu/` |
| Context dose response | Dose-response predictions covered the original 22 conditions and the balanced model, with random and occupancy-matched training-hospital donors. Effects varied by model, dose, donor, and split; full replacement did not produce a uniform AUROC change. | `OFFICIAL ANALYSIS/dose-response-official-all-22-conditions-seed42-20261204/`; `BALANCED/dose-response/`, `dose-response-balanced/`, and `dose-response-reused-models/` |
| Paired dose-response comparison | At full random replacement on validation, the cross-hospital condition had 0.0705 less mean absolute probability change than SimCLR (95% interval [0.0106, 0.1067]); the direction differed at intermediate test doses, and the full-replacement test difference included zero. Sensitivity is not accuracy. | `OFFICIAL ANALYSIS/paired-dose-response-official-seed42-20261207-cpu/`; `BALANCED/dose-response-comparison/` |
| Signed context response | At full random replacement on validation, label-0 patches shifted upward by +0.3630 for SimCLR and +0.3884 for cross-hospital; label-1 shifts were −0.1564 and −0.1486. Paired model-difference intervals included zero for both labels. | `OFFICIAL ANALYSIS/signed-context-response-official-seed42-20261208-final-cpu/`; `BALANCED/signed-context-response/` |
| Dose-path consistency | At full random replacement on validation, total variation was 0.6280 for SimCLR and 0.5271 for cross-hospital (paired difference −0.1009, interval [−0.1470, −0.0101]). Non-monotone fractions were 0.6228 and 0.6743. Lower cumulative change did not mean more monotone or more accurate predictions. | `OFFICIAL ANALYSIS/dose-path-consistency-official-seed42-20261208-cpu/`; `BALANCED/dose-path-consistency/` |
| Error transitions | For the original paired models at full random replacement, cross-hospital minus SimCLR rates were −0.0371 correct-to-incorrect, −0.0469 incorrect-to-correct, and +0.0840 unchanged. The counterfactual error-rate interval included zero. | `OFFICIAL ANALYSIS/dose-response-error-transitions-official-seed42-20261208-cpu/`; `BALANCED/dose-response-error-transitions/` |
| Context-instability error ranking | On validation, confidence ranked errors better than context instability for both SimCLR and cross-hospital. On test, differences were uncertain and intervals included zero. | `OFFICIAL ANALYSIS/context-instability-official-seed42-20261207-cpu/`; `BALANCED/context-instability/` |
| Donor-specific instability audit | On validation, instability-minus-confidence AURC differences were positive for every donor for SimCLR (+0.0570 to +0.0772) and cross-hospital (+0.0331 to +0.0456). Only one of 40 validation confidence-band AUROC intervals excluded 0.5; it was a small, exploratory band. | `OFFICIAL ANALYSIS/donor-instability-audit-official-seed42-20261207-cpu/`; `BALANCED/donor-instability-audit/` |
| Donor-hospital versus donor-patch variability | On alternate-fold validation hospital 4, donor-patch variance exceeded donor-hospital variance at full random replacement for both baseline and cross-hospital models. The cross-hospital-minus-baseline donor-patch difference was −0.0792 (interval [−0.1151, −0.0632]); the donor-hospital difference included zero. | `ALT-FOLD/donor-variability-decomposition-20261208-cpu/`; `BALANCED/donor-variability-decomposition/` |
| Training-only representation probes | On held-out training slides, final-layer hospital/tumor AUROC was 0.898/1.000 for SimCLR and 0.804/1.000 for cross-hospital. Projection lowered hospital and tumor probe performance. These are not validation/test-hospital probes. | `RUNS/layerwise-representation-probes-official-seed42-20261206-cs3-converged/`; `BALANCED/representation-probes/` |
| Cue reliance | On the official validation sample, ordinary frozen SimCLR AUROC was 0.900 original, 0.702 center-only, and 0.858 context-only. Cross-hospital frozen was 0.821, 0.819, and 0.283. This is consistent with different cue use, not proof of causal reliance. | `RUNS/cue-reliance-official-seed42-20261206-512/`; `BALANCED/cue-reliance/` |
| Seam sensitivity and interventions | For the balanced classifier, original validation AUROC was 0.9148, versus 0.5123 after a hard swap, 0.5313 with a 4-pixel feather, and 0.5380 with an 8-pixel feather. Feathering helped only modestly; the seam and the artificial perturbation remain confounds. | `OFFICIAL ANALYSIS/seam-sensitivity-official-seed42-20261204-cpu/` and `intervention-audit-official-seed42-20261206/`; `BALANCED/seam-sensitivity/` and `intervention-audit/` |
| Balanced-model context and donor diagnostics | Full-random replacement mean absolute probability change was 0.4753 on validation and 0.5122 on test, higher than baseline/cross-hospital comparisons on validation. Validation random-donor variance was 0.0289 between hospitals vs 0.1705 between donor patches; with occupancy-matched donors it was 0.0479 vs 0.1202. The balanced model also had validation instability-minus-confidence AURC +0.0688 ([+0.0302, +0.1346]); its test difference was −0.0099 and uncertain. | `BALANCED/dose-response-balanced/`, `donor-variability-decomposition/`, `donor-instability-audit/`, and `context-instability/` |

For example, the balanced-model performance files are under the
`BALANCED/performance-summary/` subdirectory; the CSV and SVG names for each
sub-analysis are listed in the corresponding bundle subdirectory.

The donor matching is based on coarse occupancy descriptors, not validated
semantic histomorphology. The donor-occupancy audit found mean descriptor
distance 0.2317 for matched pairs versus 0.5301 for random pairs; matched
distance was lower in 97.07% of 1,536 pairs. The balanced model's cue
intervention further showed AUROC 0.9148 original, 0.3566 center-only, and
0.8820 context-only. Its center-only change was large, but these artificial
views should not be read as proof that a particular biological cue caused
the prediction.

### Additional results that qualify the main patterns

- **Response across slides:** At full context replacement, median per-slide
  mean absolute probability change was 0.4008 for frozen SimCLR (slide range
  0.3259–0.4287) and 0.00545 for frozen cross-hospital
  (0.00131–0.01459). Mean per-slide net error-rate changes were +22.5 and
  +0.3 percentage points, respectively. These are validation-only summaries
  across ten slides and sampled donor conditions. Results:
  `RUNS/slide-influence-context-response-official-seed42-20261206-cpu/`.
- **Influence of individual validation slides:** The primary AUROC interaction
  remained negative in all ten leave-one-slide-out checks, ranging from
  −0.000821 to −0.000048. The largest change came from omitting one slide and
  left the estimate at −0.000048. This is an influence check, not a confidence
  interval or evidence across hospitals. Results:
  `RUNS/slide-influence-official-seed42-20261206-cpu/`.
- **Same-hospital donor control:** For frozen SimCLR, mean absolute
  probability change was 0.3746 with same-hospital donors and 0.4168 with
  cross-hospital donors; for frozen cross-hospital features it was 0.0049 and
  0.0061. The pretraining-by-donor-origin contrast was −0.0411
  (95% interval [−0.1350, +0.0145]), which includes zero. Results:
  `OFFICIAL ANALYSIS/hospital-context-control-final-seed42-20261130/`.
- **Calibration during replacement:** Across the six full-context donor
  conditions, frozen SimCLR's mean ten-bin absolute calibration error rose
  from 0.146 at zero replacement to 0.322 at full replacement. Frozen
  cross-hospital stayed near 0.126 and 0.125. At full replacement, mean
  calibration slope was 0.12 for SimCLR and 0.79 for cross-hospital
  (ideal slope 1). The ECE summaries do not have intervals in this analysis.
  Results: `OFFICIAL ANALYSIS/calibration-dose-response-official-all-22-validation-seed42-20261206-cpu/`.
- **Context-by-projection check:** In the larger 512-source validation
  analysis, full hospital-direction removal changed SimCLR's hard-swap AUROC
  context effect by +0.0012 (95% interval [−0.0056, +0.0079]) and its mean
  probability-change effect by −0.0020 ([−0.0037, +0.0001]). The
  cross-hospital sensitivity interaction was −0.0000
  ([−0.0002, +0.0001]). These intervals do not establish that projection
  reduces context sensitivity. A separate Brier interaction was −0.0018
  ([−0.0039, −0.0004]); this single secondary metric does not overturn the
  inconclusive primary interaction. Results:
  `OFFICIAL ANALYSIS/context-projection-interaction-official-seed42-20261204-cpu-full/`.
- **Selective prediction on test hospital 2:** SimCLR AURC was 0.1670 versus
  0.2098 for baseline (paired difference −0.0427, 95% interval
  [−0.0575, −0.0136]); cross-hospital AURC was 0.3612 (difference versus
  baseline +0.1514, [+0.0398, +0.2542]). This favors SimCLR's confidence
  ranking over baseline on this test sample, but is not a hospital-population
  result.
- **Alternate-fold donor selection:** At full random replacement with
  hospital-0 donors, cross-hospital validation AUROC averaged 0.5437 across
  three donor selections (sample SD 0.0248; range 0.5215–0.5705). This spread
  describes those selected donors, not a confidence interval. Results:
  `ALT-FOLD/dose-response-donor-repeats-20261201-cpu/`.
- **ViT context sensitivity:** Across 512 centers and five contexts, the
  random-initialized ViT's mean absolute probability change was 0.4393 on
  validation and 0.4138 on test. Results:
  `RUNS/vit-baseline-official-seed42-20261206/vit-baseline/`.

For mechanism context, swapping training-hospital contexts across 512
validation centers changed frozen SimCLR predictions substantially (mean
absolute probability change 0.4168; feature cosine distance 0.9098) and
changed frozen cross-hospital predictions very little (0.0061; 0.0031).
The corresponding I-JEPA mechanism analysis also showed substantial
prediction shifts across donor hospitals (mean absolute changes 0.4685 to
0.5156). This contrast supports model-specific sensitivity, not a claim that
low sensitivity guarantees good out-of-hospital accuracy. SimCLR and
cross-hospital mechanism summaries are under
`OFFICIAL ANALYSIS/mechanism-simclr-frozen-seed42-20261130/` and
`OFFICIAL ANALYSIS/mechanism-cross-hospital-frozen-seed42-20261130/`;
paired mechanism performance is in
`OFFICIAL ANALYSIS/mechanism-performance-seed42-20261130/`. The
donor-specific directional summary is in
`OFFICIAL ANALYSIS/directional-context-bias-seed42-20261203-local/`.

## A concise paper narrative

1. **Problem:** A patch classifier can use the surrounding tissue context as
   well as the tumor center, and contextual cues may change across hospitals.
2. **Comparison:** Across the official split, methods with strong validation
   metrics did not necessarily transfer best to the held-out test hospital.
   SimCLR had the strongest test AUROC among the original 22 conditions,
   while hospital-diverse had the strongest validation AUROC but much lower
   test AUROC.
3. **Mechanism:** Counterfactual context changes affected frozen SimCLR much
   more than frozen cross-hospital features. Cue and dose-response analyses
   support different sensitivities, but remain conditional diagnostics.
4. **Steering intervention:** Training-derived hospital-direction removal
   changed hospital probes but also changed tumor probes, and neither
   projection nor addition yielded a meaningful held-out AUROC improvement.
   The primary interaction is inconclusive.
5. **Takeaway:** The experiments show that hospital context, representation
   learning, and held-out performance are related but not interchangeable.
   The measured reduction in context or hospital signal did not establish
   better test performance. Further seeds and held-out hospitals are needed
   before claiming a general method or mechanism.

## Limits, run status, and reproducibility

- The official result is one training seed with one validation and one test
  hospital. Slide-cluster bootstrap intervals quantify within-run slide
  sampling only; they are not uncertainty across seeds or hospitals.
- The alternate fold is separate and exploratory. The very high stain-jittered
  result has not been reproduced.
- A planned five-fold/three-seed expansion did not produce a completed
  analysis and is not part of the results. Early interrupted or failed jobs
  are documented in the experiment log; recovered final models and completed
  analyses are reported above.
- The visual context-swap review was small, the square seam can be visible,
  and mean-filled center/context views are artificial. Occupancy matching is
  not semantic morphology matching.
- Calibration can improve confidence metrics without improving ranking.
  Threshold transfer and selective prediction here are research diagnostics,
  not clinical operating points.
- Literature review and manuscript drafting remain open by design. They are
  not missing model analyses and do not change the completed-results summary.

The full per-condition dose-response predictions and derivatives, calibration
tables, probes, interventions, bootstrap intervals, and run metadata remain
in the output locations listed in [EXPERIMENTS.md](./EXPERIMENTS.md). The
official 22-condition metric table is
`/home/gpasion0/nobackup/archive/context-swap/runs/official-all-model-analysis-seed42-20261204/metrics_summary.csv`;
the balanced-model analysis bundle is
`/home/gpasion0/nobackup/archive/context-swap/runs/hospital-balanced-analyses-official-seed42-20261209/`.
