# Pre-registration: prospective comparison of three frozen models of the weak-field IPC2 gain

Script: `scripts/model_comparison_prereg.py`. This text and the script are committed before stage 1. `predictions.json` is committed before any lambda > 0 simulation of this study.

Background: the pre-registered mechanism test in `results/mechanism_prereg/` failed. A near-duplicate partner at zero field is close to necessary for a gain, but it is not sufficient. A post-hoc diagnosis proposed two models. Neither has been tested on new data. This study freezes them, together with the original partner rule, and compares their predictions on layouts that have never been simulated with a field.

## 1. Question

Which of three frozen models predicts the mean dIPC2 of a single-site z field of strength 0.1 on new layouts: the partner rule (M-P), the segment-length rule (M-SEG) or the variance x duplication model (M-VD)? The confirmatory comparison is M-VD against M-SEG. "None of them" and "not separated" are possible outcomes with pre-specified conditions (section 7).

## 2. Common protocol (unchanged)

- Open XXZ chain, J = 1, Delta = 0.5, tau = theta = 1, T = 2000, reset injection of the same input on all input sites, readout X, Y, Z per site and ZZ per bond, i.i.d. uniform input.
- Simulation by `make_qrc` / `make_propagator` of `scripts/replication_specificity.py`; estimator `capacities()` of `scripts/n11_replica2.py` (xfit, delays 1-8, ridge 1e-3, washout 100).
- Target: dIPC2 = IPC2(field 0.1 on one non-input site) - IPC2(no field), same layout and seed, mean over seeds 0-3.
- Every non-input site of every layout is fielded, one site at a time. No multi-site field is run.

## 3. Frozen models

**Predictors (zero field only, rows 108-1999, mean over seeds 0-3)**

- **u(s)**: the similarity index of section 3 of `results/mechanism_prereg/PREREGISTRATION.md`, unchanged (seed-mean of u(s|t), then the minimum over the other non-input sites t).
- **partner(s)** = 1 if u(s) <= 0.05, else 0.
- **var(s)**: sum of the variances of X_s, Y_s, Z_s.
- **L(s)** = log10(0.05 / u(s)) if partner(s) = 1, else 0. No upper cap.
- **seglen(s)**: length of the maximal run of consecutive non-input sites that contains s (runs at a chain end included).
- **edepth(s)** = (distance to the nearest input - 1) if that run touches a chain end, else 0.

**Forms and coefficients**

| Model | Predicted mean dIPC2 |
|---|---|
| M-P | -0.039532286511111604 + 0.30387990836344675 * partner |
| M-SEG | -0.03953228651111166 + partner * [0.46773824211278525 - 0.17296157451319064 * (seglen - 1)] |
| M-VD | -0.018493558573839095 + partner * [-0.19550082640324237 + 3.713228349958856 * var + 0.09799509302539537 * L] - 0.0585259158982311 * edepth |

- **Fit**: ordinary least squares on the 267 blind single-site points of `results/mechanism_prereg/evaluation.json` (74 layouts). The coefficients are literals in the script. Stage 1 refits them from the committed files and stops if any differs by more than 1e-9.
- **Decision on the training set**: `evaluation.json` holds 36 further single-site points at lambda = 0.1 that were not blind (mostly hand-picked sandwiched sites of the earlier study). They are not in the frozen fit. The fit on all 303 points is carried as a sensitivity variant that is scored and never decides:
  - M-P: -0.039233846887913044, 0.3725149351454282
  - M-SEG: -0.03923384688791256, 0.525987492599439, -0.2041733130414964
  - M-VD: -0.018281562996824437, -0.2041915881756152, 3.9204932476500907, 0.09159401032749533, -0.05866639489504794
- **Classes**: predicted gain if the prediction is >= +0.15; observed gain if the mean dIPC2 is >= +0.15.
- **Flags written to `predictions.json` (the flagged sites stay in the primary score)**:
  - *extrapolated*: a partnered site with u < 8.03e-5, var outside [0.0309, 0.1931] by more than 10%, or seglen > 4; any site with edepth > 3.
  - *threshold band*: 0.04 <= u <= 0.06, where partner status is knife-edge.
  - *near cut*: a prediction within 0.03 of +0.15.

## 4. Layouts

**Pool.** Mirror classes of input sets (the lexicographically smaller tuple; mirror-symmetric sets dropped) for N = 10 with 5 inputs, N = 9 with 4 inputs and N = 9 with 5 inputs. Every set that appears in an earlier script or result, or whose mirror does, is removed: `N10_LIST` and all layouts of `mechanism_prereg.py`, all layouts of `replication_specificity.py`, the N = 9 sets (1,3,6,8), (0,2,6,7), (0,3,6), (0,4,6,7), (0,2,4,6,8), (0,2,6,8), (1,3,5,7), (0,3,5,6) of the earlier mechanism and phase-A scripts, and every `encoded_sites` entry of the `*args.json` files under `results/`. This leaves 110, 51 and 48 classes. Every layout is new, so no site that was ever fielded is fielded again. The script asserts this in the self-test and in stage 1.

**Definitions**

- **Signature**: (shorter edge run, longer edge run, sorted interior run lengths) of the non-input runs.
- **Flanks** of a run: lengths of the input blocks on its two sides.
- **DF4 / DF3**: the layout has an interior run of 4 (of 3) whose two flanks both have length >= 2.
- **Quota pick** of q from a list of m classes in lexicographic order: 0-based positions floor((2i+1)m / (2q)), i = 0..q-1. **Middle pick**: position floor(m/2). Classes already chosen are removed from the list first.

**Rule and result (64 primary layouts, 288 sites, plus one probe)**

| Block | Rule | Layouts |
|---|---|---|
| I4 (10) | all DF4 classes of the three pools | N10_01679, N10_01278, N10_01678, N9_0167, N9_01278 |
| | N = 10 classes with an interior run of 4 that are not DF4: the first class of each flank type (1,1), (1,2), (1,3), (1,4) | N10_01249, N10_01349, N10_01279, N10_01238 |
| | the N = 9 analogue of flank type (1,2) | N9_0168 |
| I3 (24) | all DF3 classes without an interior run of 4 | N10_01569, N10_01568, N10_02378, N10_01267, N10_01567, N9_0156, N9_01568, N9_01267, N9_01567 |
| | N = 10 quota picks among the other classes with an interior run of 3: 2 from (0,0,(1,1,3)); 1 each from (0,0,(2,3)), (0,1,(1,3)), (1,1,(3)) | N10_01379, N10_02379, N10_01459, N10_01578, N10_12348 |
| | N = 9, 4 inputs: 1 each from (0,0,(1,1,3)), (0,0,(2,3)), (1,1,(3)) | N9_0248, N9_0158, N9_1237 |
| | N = 9, 5 inputs: all other classes with an interior run of 3 | N9_01248, N9_01268, N9_01348, N9_01378, N9_02348, N9_01237, N9_04567 |
| D (12) | N = 10 middle picks from (0,0,(1,1,1,2)), (0,0,(1,2,2)), (0,1,(1,1,2)), (0,2,(1,1,1)), (1,1,(1,1,1)), (0,1,(2,2)) | N10_02469, N10_01479, N10_02458, N10_02357, N10_12468, N10_01478 |
| | N = 9, 5 inputs, middle picks from (0,0,(1,1,2)), (0,1,(1,1,1)), (0,0,(2,2)), (0,1,(1,2)), (0,2,(1,1)), (1,1,(1,1)) | N9_02458, N9_02467, N9_01458, N9_01467, N9_02346, N9_12457 |
| X (18) | N = 9, 5 inputs: all remaining classes of (1,1,(2)), (0,0,(2,2)), (0,0,(1,1,2)) and (1,2,(1)); quota 2 from (0,2,(2)); quota 2 from (0,3,(1)); quota 4 from (0,1,(1,2)) | N9_12347, N9_12367, N9_01258, N9_01468, N9_01256, N9_03456, N9_01245, N9_02345, N9_12346, N9_12456, N9_13456, N9_01257, N9_01367, N9_02367, N9_03457 |
| | N = 10: quota 2 from (1,1,(1,2)); quota 1 from (1,2,(2)) | N10_12368, N10_12568, N10_12367 |
| P8 (1) | N = 8 probe with an interior 3-site run and flanks (3,2); reported only, in no score and no claim | N8_01267 |

- **Why block X exists**: the two candidate models differ most at partnered 2-site segments, partnered chain-end single sites and sites deep in edge runs. Blocks I4 and I3 alone would under-sample these cells.
- **Cross-size duplicates are deliberate**: several N = 9 layouts repeat a motif of an N = 10 layout (for example N9_01278 and N10_01278, N9_01567 and N10_01567, N9_0168 and N10_01349). They feed claim S5.

**Sites of the primary set by cell family (geometry only)**

| Family | Definition | Sites |
|---|---|---|
| sandwiched | interior run of 1 | 55 |
| edge_single | run of 1 at a chain end | 39 |
| int2 | interior run of 2 | 54 |
| int3_end / int3_mid | interior run of 3: end sites / middle site | 48 / 24 (24 segments) |
| int4_end / int4_inner | interior run of 4: end sites / inner sites | 20 / 20 (10 segments, 5 of them DF4) |
| edge_run_first / edge_run_deep | edge run of 2 or 3: input-adjacent site / deeper sites | 13 / 15 (13 at depth 1, 2 at depth 2) |

**Motif class** of a site (used as an alternative resampling unit): interior or edge, run length, sorted flank lengths. The primary set has 34 motif classes.

## 5. Jobs, compute and budget rule

Per-job times are those measured in the earlier run under four workers (N = 10: 40.6 s; N = 9 with 4 inputs: 30.6 s; N = 9 with 5 inputs: 16.1 s). The N = 8 time (6 s) is a guess.

| Block | Layouts | Sites | Stage-1 jobs | Stage-2 jobs | Job-seconds |
|---|---|---|---|---|---|
| I4 | 10 | 49 | 40 | 196 | 8,612 |
| I3 | 24 | 110 | 96 | 440 | 15,902 |
| X | 18 | 75 | 72 | 300 | 7,753 |
| D | 12 | 54 | 48 | 216 | 7,778 |
| P8 | 1 | 3 | 4 | 12 | 96 |
| Total | 65 | 291 | 260 | 1,164 | 40,141 |

- **Wall time on 4 workers**: 2.79 h without contention, 3.62 h with a contention factor of 1.3. Limit: 4.0 h.
- **Budget rule (decided in stage 1, before any field run)**: projection = stage-1 wall time + 1.3 x sum over layouts of (stage-2 jobs x mean measured stage-1 time per job of that layout) / 4. With the times above it is 3.48 h. If it exceeds 4.0 h, whole layouts are dropped in this order until it does not:
  1. the five I4 layouts that are not DF4, from the end of the list;
  2. the I3 layouts that are not DF3, N = 10 first, then N = 9, each from the end;
  3. block X from the end, then block D from the end.
  DF4 and DF3 layouts and the probe are never dropped. Dropped layouts are recorded with their predictions and appear in no score.
- **Stage-2 order**: I4, I3, X, D, P8; seed-major within a block. Once stage 2 has started it runs to completion even if it overruns 4 h. No claim is evaluated on a partial run.

## 6. Two-stage protocol and guards

1. **Commit A**: this text and the script. Allowed before it: `--selftest` (at most 30 steps, seeds >= 1000), `--list`, and fake-data runs outside the repository (`MODEL_CMP_OUT`, `MODEL_CMP_FAKE=1`).
2. **Stage 1** (`--stage1`): refits and checks the frozen coefficients; checks that the selection rule reproduces the layouts listed here and that none of them, or its mirror, was used before; runs the zero-field jobs (seeds 0-3); computes u, var, L, seglen, edepth, the three predictions per site (and the 303-point variant), the flags, the units of the secondary claims and the budget decision; writes `predictions.json` with the full stage-2 job list. No capacity is computed. It refuses to run with uncommitted changes in `scripts/`, `src/`, this text or the two training files, or if `predictions.json` exists.
3. **Commit B**: `predictions.json` and `run.log`.
4. **Stage 2** (`--stage2`): all lambda = 0.1 jobs. It refuses unless `predictions.json` is committed and unchanged, the guarded paths are unchanged, and the sha256 of the four script files and the two training files equals the stage-1 record. Writes are atomic; a crashed job is re-run unchanged.
5. **Analysis** (`--analyse`): same guards; refuses while a job file is missing or if `evaluation.json` exists; run once.
6. **Commit C**: `evaluation.json` and the complete `run.log`.

The bootstrap seed (20261213) and the number of resamples (10,000) are literals in the script.

## 7. Primary analysis and decision rules

**Sample**: all fielded sites of the kept layouts of blocks I4, I3, X and D.

**Scores per model**

- R2 = 1 - sum (y - prediction)^2 / sum (y - mean of y)^2, with the mean of the new sample.
- MSE, MAE, bias.
- Accuracy at +0.15 with false positives and false negatives, and balanced accuracy. The accuracy of "always no gain" is reported next to them.

**Pairwise comparison**

- D(A, B) = MSE_A - MSE_B. Positive values favour B.
- Paired bootstrap over **layouts**: layouts are drawn with replacement, all sites of a drawn layout stay together, both models use the same draw; 95% percentile interval.
- The same bootstrap over **motif classes** (section 4). Layouts share motifs, so the layout bootstrap alone can be too narrow.
- The layout bootstrap also gives intervals for the differences in MAE and in balanced accuracy.
- "Separated in favour of X" means: the interval of D(other, X) lies above 0 in both bootstraps.

**Decision table (first matching row decides; the rows cover every case)**

| Row | Condition | Conclusion |
|---|---|---|
| 1 | R2 < 0.30 for all three models | None of the models generalises. No winner is named, whatever the intervals say. |
| 2 | R2 < 0.30 for both M-SEG and M-VD (so M-P has R2 >= 0.30) | The post-hoc models add nothing prospectively to the partner rule. |
| 3 | For both candidates, the interval of MSE(M-P) - MSE(candidate) lies below 0 in both bootstraps | The partner rule predicts better than both post-hoc models. |
| 4 | Separated in favour of X (M-VD or M-SEG) against the other candidate Y, and R2_X >= 0.30, MAE_X < MAE_Y, R2_X > R2 of M-P, and the layout interval of the balanced-accuracy difference does not exclude 0 in favour of Y | X wins. If R2_X < 0.50 it is reported as "generalises weakly". |
| 5 | Separated in favour of X, but one of the other conditions of row 4 fails | Inconclusive (metric-dependent). All numbers are reported. |
| 6 | Otherwise: the interval of MSE(M-SEG) - MSE(M-VD) contains 0 in at least one of the two bootstraps | Inconclusive (not separated). It is stated which candidates reach R2 0.30 and whether exactly one bootstrap excludes 0. |

- **No equivalence claim is made.** The interval of the confirmatory difference is expected to be 0.2 to 0.3 wide in units of the variance of y, which is too wide to support one.
- **M-P enters the verdict only through rows 1 to 4.** M-P predicts +0.26 for every partnered site of a 4-site segment, a cell already known to average -0.06; a better score of a candidate against M-P is therefore reported and not presented as a prospective finding.
- **No multiplicity correction.** One confirmatory comparison (M-VD against M-SEG); the two comparisons with M-P are descriptive.

**Reported next to the primary result, never deciding**

- Scores by block, by N and by cell family.
- Scores without extrapolated sites and without threshold-band sites.
- The full primary analysis with the 303-point coefficients.
- R2 against the training mean (0.0902); calibration slope and intercept of observed on predicted.
- The four seeds separately.
- Stratified comparison: MSE(M-SEG) - MSE(M-VD) per cell family with its layout interval, against the sign seen in the training data (M-VD better in sandwiched, edge_single, int2, int3_end, int3_mid, int4_end, edge_run_deep; M-SEG better in int4_inner and edge_run_first), and the number of families with the expected sign.
- The N = 8 probe.

## 8. Secondary claims

Units are fixed by geometry and by the stage-1 predictors, and are written to `predictions.json` before any field run. "Gain" means mean dIPC2 >= +0.15. A claim with fewer units than stated is "untested".

| Claim | Units | Statement | Falsified when |
|---|---|---|---|
| S1a | sites of interior 4-site segments that are not DF4 (20 sites, 5 layouts; needs 8) | no gain (M-SEG and M-VD; M-P predicts a gain for every partnered site) | more than 10% of the sites gain (more than 2 of 20) |
| S1b | the inner sites of those segments (10; needs 5) | they lose capacity | fewer than 80% have mean dIPC2 < 0 (fewer than 8 of 10) |
| S2 | all sites of the DF4 segments (20 sites, 5 layouts; needs 8). Valid only if stage 1 gives a mean M-VD prediction >= +0.08 and a mean M-SEG prediction <= 0 in this cell | M-VD predicts a clear positive mean, inner sites included; M-SEG predicts a loss | M-SEG: observed cell mean > +0.05. M-VD: observed cell mean < 0. A mean in [0, +0.05] falsifies neither. |
| S3-SEG | partnered end sites of interior 3-site segments (needs 8) | M-SEG predicts +0.08 for each: no gain | more than 25% gain |
| S3-VD | same sites | M-VD ranks them and is closer than M-SEG | MAE of M-VD >= MAE of M-SEG in the cell, or Spearman(M-VD prediction, observed) <= 0 |
| S3-mid | middle sites of interior 3-site segments (24; needs 8) | no gain | more than 10% gain (more than 2 of 24) |
| S4 | interior 3-site segments whose two end sites both have u <= 0.002 at stage 1 (the N8_0156-type motif; unit = segment, needs 4 scorable). A segment is scorable for a model if both end predictions are more than 0.03 away from +0.15 and fall in the same class | each model's class prediction for the pair of ends | per model: correct (both ends in the predicted class) in fewer than 75% of its scorable segments. The MAE per model in the cell is reported beside it. |
| S5 | pairs of sites, one at N = 9 and one at N = 10, with the same position in the same motif (run type, run length, position, flanks), log10 u within 0.1 and var within 0.004 (needs 10 pairs) | same zero-field predictors give the same gain: gains within 0.10 of each other | fewer than 90% of the pairs agree within 0.10. A failure counts against all three models, because none of them can produce different gains from equal predictors. |

**Pre-specified reading of S4 (descriptive)**

| Outcome | Reading |
|---|---|
| Both ends gain in at least 75% of the segments, N9_0156 included | The earlier no-gain result of N8_0156 is an exception or a size effect that none of the models contains. |
| Both ends gain in at least 75% of the segments, but not in N9_0156 | The contrast is reproduced at N = 9 for the closest analogue of N8_0156 (flanks 2 and 2, edge run on one side): a geometry effect outside all three models. |
| No end gains in at least 75% of the segments | N10_12378 and F8 were the exceptions; M-SEG is right in this cell. |
| Mixed | Tabulated against N, flank lengths and what lies beyond the flanks; stated as unexplained. |

N9_0156 is the named test case because it is the closest analogue of N8_0156 in the design. The N = 8 probe N8_01267 has flanks (3,2) and no edge site; it is listed beside the table and supports no reading on its own.

## 9. Operating characteristics (simulated before Commit A)

The decision table was simulated on the final layout set with zero-field predictors from one seed (section 10, first item) and 300 replicates per scenario. Noise was the training residual of the assumed true model, split into a layout and a site component, separately for partnered and unpartnered sites.

| Assumed truth | Correct verdict | Row 1 or 2 fires | Not separated | Wrong winner |
|---|---|---|---|---|
| M-VD, training noise | 1.00 | 0 | 0 | 0 |
| M-VD, noise x 1.5 | 0.88 | 0.01 | 0.11 | 0 |
| M-SEG, training noise | 0.94 | 0 | 0.06 | 0 |
| M-SEG, noise x 1.5 | 0.61 | 0.14 | 0.25 | 0 |
| M-P, training noise | 0.80 (row 2) | 0.19 (row 1) | 0 | 0 |
| M-P, noise x 1.5 | 0.02 (row 2) | 0.98 (row 1) | 0 | 0 |
| Halfway between M-SEG and M-VD, layout-level noise | not applicable | 0 | 0.96 | 0.04 |
| Same, noise shared within motif classes | not applicable | 0.01 | 0.91 | 0.07 |
| New sites behave like training sites of the same cell (donor resampling) | not applicable | 0 | 1.00 | 0 |

- **If one frozen model is exactly true, the design usually finds it.**
- **If the truth lies between the two candidates, or if new sites simply resemble training sites of the same cell, the expected outcome is "inconclusive (not separated)".** In the donor scenario both candidates score R2 about 0.64 and M-P about 0.26.
- **The donor scenario is pessimistic for M-VD by construction**: gains are borrowed from one of the three training layouts nearest in median log u, which blurs the within-cell dependence on u and var that distinguishes M-VD.
- **The 0.30 floor can fire for a true model under larger noise**: 14% for M-SEG and 98% for M-P at 1.5 times the training noise. Even as the true model at training noise, M-P reaches a median R2 of only about 0.35 on this sample, because the sample is weighted towards cells where the partner rule is known to fail.
- **These figures reuse the data the models were chosen on and one-seed predictors.** True power is lower.

## 10. Disclosures

- **A zero-field pilot was run before this text was fixed.** During the design review, the lambda = 0 job of seed 0 was run outside the repository for all 65 layouts (and for ten layouts that were then removed), to obtain u and var. The pilot was used to rebalance the layout set towards cells where the models disagree (block X added, eight 4-site-segment layouts and two 3-site-segment layouts removed), to set the validity condition of S2, to define the S4 cell by u instead of by flank length, and for section 9. The selection rule itself uses geometry only. No lambda > 0 simulation of any new layout exists. Stage 1 recomputes all predictors from four seeds; the pilot values are not used.
- **What the pilot predictors showed** (may shift with four seeds): 156 of 288 sites partnered; 14 sites in the threshold band; 4 sites extrapolated in u; 32 sites with an M-VD prediction within 0.03 of +0.15; M-SEG and M-VD agree on the class of 81% of the sites; S1: neither candidate predicts a gain at any of the 20 sites; S2: mean predictions +0.16 (M-VD), -0.09 (M-SEG), +0.26 (M-P); S3: 36 partnered end sites, M-VD predicts a gain at 14; S4: 9 segments, M-VD scorable in 6; S5: 122 pairs.
- **Both candidates are post hoc.** Form, variables and coefficients were chosen after seeing all 267 training gains.
- **Both candidates already misfit some cells in-sample.** Ten of 16 partnered 3-site-end sites gained while M-SEG predicts +0.08, so S3-SEG is likely to fail. M-VD predicts +0.05 for sites at u about 0.015 that gained +0.22 to +0.25, and +0.18 for N8_0156, which did not gain.
- **S2 tests an extrapolation of M-VD.** Its positive prediction for DF4 segments comes from the L term at u between 5e-5 and 1e-3; the training inner sites of 4-site segments (u about 0.004) lost 0.14 to 0.27.
- **Variance and segment length are confounded.** The test compares predictive rules. It cannot say which variable is causal.
- **The sample is deliberately weighted** towards interior 3- and 4-site segments (112 of 288 sites, against 28 partnered sites before) and towards cells where the candidates disagree. R2 on this sample is not comparable with the cross-validated 0.73 and 0.60 of the diagnosis.
- **The edge-depth term of M-VD is weakly exercised**: 13 sites at depth 1 and 2 at depth 2, none of them expected to have a partner.
- **Identical predictors did not always give identical gains in the training data** (N8_0126 against N10_02348; N8_0156 against N10_12378). Some residual variance may be irreducible for any model built on these predictors; S5 measures it.
- **Thresholds set knowing the existing data and the pilot predictors**: 10%, 80%, 25%, 75%, the S2 cuts 0 and +0.05, the 0.002 cut of S4, the tolerances of S5, the 0.03 near-cut margin and the 0.50 "weak" flag. The 0.30 floor and the +0.15 gain threshold were given in advance.
- **Not run**: equal fields on both ends of the 3-site motif. Whether single minus same is negative there, as in N8_0156, stays open.
- **Not covered**: N >= 11, N = 8 except one probe, input counts other than those listed, multi-site fields, field strengths other than 0.1.
- **Not in the fit**: the 36 non-blind points (sensitivity variant only), the earlier N = 11 single-site runs outside `evaluation.json`, and the four exploratory N = 8 layouts.
