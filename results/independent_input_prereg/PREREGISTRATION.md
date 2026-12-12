# Pre-registration: do the near-duplicate structure and the weak-field IPC2 gain survive non-identical inputs?

Script: `scripts/independent_input_prereg.py`. This text and the script are committed before stage 1. `predictions.json` (stage 1, zero field only) is committed before any field simulation of this study.

Background: every earlier study injected the same scalar input u_t on all input sites. Four pre-registered studies (`results/replication_specificity/`, `results/mechanism_prereg/`, `results/model_comparison_prereg/` and the N = 11 controls) found that the gain from a z field of 0.1 on one non-input site requires a near-duplicate partner site at zero field. Near-duplicates arise because identical inputs on several sites make distinct readout sites redundant. This study tests the scope of that result.

## 1. Question

When the input sites receive different input streams:

- (a) does the near-duplicate structure (index u of the fielded site) survive, and
- (b) does the field-induced gain of degree-2 capacity survive?

Possible outcomes with pre-specified conditions (section 8): specific to a shared drive of the pair, robust, not interpretable, and three intermediate readings.

## 2. Common protocol (unchanged)

- Open XXZ chain, J = 1, Delta = 0.5, tau = theta = 1, T = 2000, reset injection, readout X, Y, Z per site and ZZ per bond (4N - 1 features).
- Simulation by `make_qrc` / `make_propagator` of `scripts/replication_specificity.py`. No file under `src/` is changed: `ExactResetQRC.transform_sequence` already takes a `(T, K)` input matrix with one column per input site in ascending site order. Earlier scripts passed K copies of one stream; this script passes different columns.
- Conditions: `zero`; `single` (+0.1 on the fielded site p); `same` (+0.1 on p and on its partner r).
- Seeds 0-3. The common stream is `c = iid_uniform_input(2000, seed)`, the stream of every earlier study.

## 3. Input arms

**Correlation family.** For input site k (ascending order):

`u^(k) = sqrt(rho) * c + sqrt(1 - rho) * v^(k)`, with `V = default_rng([20261213, seed]).uniform(-1, 1, (T, K))`.

- rho = 1 gives the earlier model exactly (the input matrix is bit-identical); rho = 0 gives independent uniform streams.
- The same `c` and `V` are used at every rho and field condition and in every layout with equal K.
- Grid: {1, 0.999, 0.99, 0.9, 0.5, 0} at N = 9; {0.99, 0} at N = 11, with rho = 1 read from existing files.
- For 0 < rho < 1 the marginal of `u^(k)` is not uniform (variance 1/3, |u| up to 1.41). Only rho = 0 and rho = 1 stay inside the input range of the earlier studies.

**Block design.** Two independent uniform streams, A = `c` and B = `default_rng([20261216, seed]).uniform(-1, 1, T)`, assigned to input sites. Marginals are exactly uniform and the number of capacity targets is the same in every block arm.

| Arm | Assignment | Layouts |
|---|---|---|
| POS | A on both flanks of p and both flanks of r; B on the remaining input | disjoint-flank layouts with 5 inputs |
| NEG | A on the flanks of r; B on the flanks of p and on the remaining input | all disjoint-flank layouts |
| SPL | A on the private flank of r and on inputs beyond it (away from p); B elsewhere | shared-flank layouts at N = 9 (reported only) |
| CTL | B on the flanks of p; A elsewhere | 5-input controls at N = 9 |

For the 4-input disjoint layout N9X_0257 every input is a flank, so POS is the rho = 1 model and only NEG is run.

**Not included:** delayed or sign-flipped copies of one stream (single source; a different question) and a block arm for H01 and H12.

## 4. Layouts

p = fielded site, r = partner. Flank class: "shared" if p and r have one flanking input in common, else "disjoint".

**N = 9 partner layouts (9).** Rule: all family C / X layouts of `replication_specificity` with exactly one replica and a published single@0.1 gain (8-seed mean) of at least 0.60. The script asserts that the rule gives this list.

| Layout | Inputs | p | r | Flanks | Gain, 8 seeds | Gain, seeds 0-3 |
|---|---|---|---|---|---|---|
| N9_0135 | 0 1 3 5 | 4 | 2 | shared | 0.659 | 0.699 |
| N9_0357 | 0 3 5 7 | 4 | 6 | shared | 0.730 | 0.729 |
| N9_01356 | 0 1 3 5 6 | 4 | 2 | shared | 0.630 | 0.660 |
| N9_01358 | 0 1 3 5 8 | 4 | 2 | shared | 0.604 | 0.616 |
| N9_12357 | 1 2 3 5 7 | 4 | 6 | shared | 0.624 | 0.615 |
| N9_02356 | 0 2 3 5 6 | 4 | 1 | disjoint | 0.834 | 0.824 |
| N9X_01368 | 0 1 3 6 8 | 2 | 7 | disjoint | 0.842 | 0.801 |
| N9X_0257 | 0 2 5 7 | 6 | 1 | disjoint | 0.621 | 0.594 |
| N9X_02368 | 0 2 3 6 8 | 1 | 7 | disjoint | 0.662 | 0.661 |

Excluded by the rule: N9_0235 (0.496; used as a pilot layout), N9_1356 (0.503), N9_02358 (0.580) and the two-replica layouts N9_01357 and N9_02357.

**N = 9 no-partner controls (5).** All `NON9` layouts: N9_0356, N9_1235, N9_01235, N9_03567, N9_12356. Site p = 4 is sandwiched between inputs, has no partner (u = 0.62 to 0.74 at rho = 1) and a published gain within 0.01 of zero.

**N = 11 (3).** H15 (inputs 1 3 4 6 9, p = 5, r = 2, disjoint, gain +0.703), H01 (inputs 0 1 2 4 6, p = 5, r = 3, shared, +0.634), control H12 (inputs 0 4 6 7 8, p = 5, +0.011).

All reference gains and all denominators in this study use seeds 0-3.

## 5. Measures

**Capacity.**

- Sources of an arm: `c` if rho > 0 and the K private streams if rho < 1 (1, K + 1 or K sources); A and B in a block arm. The sources are independent and uniform, and every input is linear in them.
- Targets: all degree-2 orthonormal Legendre products over the variables (source, delay), delays 1-8: `sqrt(5)/2 (3x^2 - 1)` and `3xy`. M = 36 at rho = 1; 136 in block arms; 528 / 820 at rho = 0 for 4 / 5 inputs; 820 / 1176 at intermediate rho.
- Because every input is linear in the sources, every degree-2 polynomial of the inputs lies in this target set at every rho, and the basis stays orthonormal without whitening.
- Estimator: that of `capacities()` in `scripts/n11_replica2.py` ("xfit": rows from 108, train-standardised features, ridge 1e-3, unpenalised intercept, 70/30 split and its reverse, each capacity clipped to [0, 1], averaged), vectorised over targets.
- **IPC2_tot** = sum over the M targets. At rho = 1 it is the earlier IPC2 (checked to 1e-10).
- **Floor**: the same sum for surrogate sources of the same shape from `default_rng([20261214, seed])`, on the zero-field features. It measures the positive bias of clipping many null targets.
- **In-sample variant**: ridge fit and R^2 on all rows from 108, no clipping, minus the same quantity for the surrogate sources (computed on the same feature file).

**Outcome variables** (means over seeds 0-3; L = layout, a = arm).

| Symbol | Definition |
|---|---|
| G(L,a) | IPC2_tot(single) - IPC2_tot(zero), same seed and streams |
| B(L,a) | IPC2_tot(zero) - floor(zero); fixed in stage 1 |
| Ret(L,a) | G(L,a) / G(L, rho = 1) |
| Rel_pool(a) | sum of G over partner layouts / sum of B over partner layouts |
| RelRet(a) | Rel_pool(a) / Rel_pool(rho = 1) |
| G_ins, B_ins | the same with the in-sample floor-corrected estimator |
| G_cc | change of the 36 targets of the common stream alone |
| u(L,a) | index of section 3 of `results/mechanism_prereg/PREREGISTRATION.md`, unchanged: seed-mean unexplained variance fraction of the X, Y, Z of p given the X, Y, Z of another non-input site t, rows 108 onward, zero field; minimum over t. Partner if u <= 0.05. |
| G_noise(L,rho) | noise-matched control, see below |

**Noise-matched control (analysis only).** The rho = 1 features of the layout (zero and single) receive i.i.d. Gaussian noise whose per-feature standard deviation equals that of F_zero(rho) - F_zero(1) on rows 108 onward. Noise is drawn independently for the two conditions, 4 draws from `default_rng([20261215, seed, draw])`. G_noise is the mean gain on the 36 common-stream targets. It answers: how much gain survives a generic feature perturbation of the size that the decorrelation causes, with the inputs left identical?

**Why these choices.**

- Total source capacity is the only complete, exactly orthonormal degree-2 measure that is defined at every rho and reduces to the old measure at rho = 1.
- The cross-validated total is not comparable across rho: with independent inputs the capacity is spread over hundreds of targets, each near the detection limit, and the baseline falls by 60-75% in the pilot (section 10). A null gain at rho = 0 alone is therefore weak evidence.
- The block design fixes this. POS and NEG have the same M (136), the same floor and uniform inputs; POS keeps the pair on one stream in the presence of a second independent stream, NEG puts the pair on different streams. POS is the positive control for sensitivity.
- The correlation family confounds "duplicates lost" with "any small feature perturbation removes a noiseless small-signal gain" (pilot, section 10). The location of the crossover in rho is therefore reported against G_noise and is not used as evidence about duplicates.

## 6. Protocol

Two stages, with the git guards of the earlier studies (script, pre-registration and reference file committed and hashed; `predictions.json` committed before stage 2; stage 2 and the analysis refuse to run otherwise).

- **Stage 1** (`--stage1`): all zero-field jobs; gate checks on the zero files and on the reused N = 11 files; u, baseline, floor, B and B_ins per cell; claims I1-I6; budget rule; stage-2 job list. Written to `predictions.json`.
- **Stage 2** (`--stage2`): `single` in every cell; `same` in partner layouts at rho in {1, 0.999, 0.99} (N = 9) and rho = 0.99 (N = 11; rho = 1 exists).
- **Analysis** (`--analyse`): run once, refuses while a file is missing.

Why two stages: the index claims need no field; the partner status of every cell and the denominators B are fixed before any gain is seen; it costs no compute. `predictions.json` does not carry a "gain iff partner" prediction for 0 < rho < 1: the threshold 0.05 was calibrated at rho = 1 only, and the pilot suggests it is not a sufficient gauge under decorrelation (claim S3 is reported, not predicted).

**Jobs** (110 cells; 9 of them at N = 11 rho = 1 are existing files).

| Block | Jobs | Nominal seconds |
|---|---|---|
| N = 9, zero and single: 99 cells x 4 seeds x 2 | 792 | 16,580 |
| N = 9, same: 9 layouts x 3 rho x 4 seeds | 108 | 2,261 |
| N = 11, zero and single: 8 cells x 4 seeds x 2 | 64 | 13,504 |
| N = 11, same at rho = 0.99: 2 layouts x 4 seeds | 8 | 1,688 |
| **Total** | **972** | **34,032** |

- Per-job times under 4 workers: 30.6 s (N = 9, 4 inputs), 16.1 s (N = 9, 5 inputs), 211 s (N = 11; measured with independent inputs on a non-test layout).
- Wall time on 4 workers with contention factor 1.3: 3.07 h (stage 1 1.36 h, stage 2 1.71 h). The analysis takes about one minute. Limit 4.0 h.
- The 148 jobs at N = 9, rho = 1 are deliberate re-runs for the gate.
- **Budget rule.** Stage 1 measures the time per job. If the projected total exceeds 4.0 h, stage-2 blocks are dropped in this order until it fits: N = 11 `same` at rho = 0.99; `single` of the SPL arm; H01 `single` at rho = 0.99; H12 `single` at rho = 0.99. No primary block can be dropped.
- Job order: N = 9 before N = 11; within N = 11: rho = 0, NEG, POS, rho = 0.99.

## 7. Predictions and claims

**Derivation.**

- (a) Index. Suppose the X, Y, Z signals of p and r are the same function of their two flanking streams, dominated by degree-2 terms. Regressing one on the other then leaves an unexplained fraction of about 1 - rho^2 for disjoint flanks and 1 - ((1 + rho)/2)^2 for a shared flank, on top of u(L, 1). A purely linear response would give about half of these values. The table was checked against the pilot and is pilot-calibrated, not a priori.

| rho | Disjoint | Shared |
|---|---|---|
| 0.999 | 0.0020 | 0.0010 |
| 0.99 | 0.020 | 0.010 |
| 0.9 | 0.19 | 0.098 |
| 0.5 | 0.75 | 0.44 |
| 0 | 1.00 | 0.75 |

- So partners (u <= 0.05) should survive at rho >= 0.99 and vanish at rho <= 0.9. In the block design, POS should keep the partner (both sites see only stream A) and NEG should remove it.
- (b) Gain. If the gain is the lifting of a near-degeneracy, it should vanish wherever the pair is driven by different streams (rho = 0, NEG) down to the level of the no-partner controls, and persist in POS.

**Grading.** A claim is "pass" if all units hold and "pass but one" if exactly one of at least six units fails. N = 9 is the headline. N = 11 is graded separately with the same thresholds and no exception.

**Gate (not a scientific claim)**

- **P0.** (i) Every rho = 1 feature file of this study at N = 9 (zero, single, same; seeds 0-3; 148 files) equals the `replication_specificity` file: max |difference| <= 1e-12 (expected 0). (ii) The per-seed gains at rho = 1 equal the `per_seed` entries (seeds 0-3) of `results/replication_specificity/evaluation.json` to 1e-10. (iii) For each of the 32 reused N = 11 files the stored input equals `c` and a re-simulation of the first 25 steps through this script agrees to 1e-9. If P0 fails, nothing else is interpreted.

**Stage 1 (index)**

| Claim | Level | Statement |
|---|---|---|
| I1 | primary | Duplicates vanish: u(L, 0) >= 0.50 and u(L, 0.5) >= 0.30 in every partner layout (N = 11: u(L, 0) >= 0.50). |
| I6 | primary | Block arms: u <= 0.05 in every POS cell and u >= 0.30 in every NEG cell. |
| I2 | secondary | Graded: u(0.99) < u(0.9) < u(0.5) < u(0) and u(0.999) >= u(1) - 0.002 in every partner layout (N = 11: u(1) - 0.002 <= u(0.99) < u(0)). |
| I3 | secondary | Class boundary: u <= 0.05 at rho in {1, 0.999, 0.99} and u > 0.05 at rho = 0.9 (N = 11: u <= 0.05 at rho in {1, 0.99}). |
| I4 | secondary | u(L, rho) - u(L, 1) lies within [0.6, 1.6] times the table value at rho in {0.999, 0.99, 0.9} (N = 11: 0.99). The band was fitted to the pilot. |
| I5 | secondary | Controls: u(p) >= 0.50 in every control cell (all rho, CTL). |

**Stage 2, primary**

| Claim | Statement |
|---|---|
| B1 | NEG: G <= 0.05 in every disjoint layout (N = 9: 4 layouts; N = 11: H15). |
| B2 | POS: G >= 0.15 and Ret >= 0.30 in every 5-input disjoint layout (N = 9: 3 layouts; N = 11: H15). |
| B3 | G(POS) - G(NEG) >= 0.25 in each of these layouts. |
| P1 | rho = 0: G <= 0.05 and Ret <= 0.15 in every partner layout; RelRet(0) <= 0.25; mean G(partner) - mean G(control) <= 0.03. |

**Stage 2, secondary**

| Claim | Statement |
|---|---|
| P2 | The criteria of P1 at rho = 0.5 and at rho = 0.9 (N = 9 only; non-uniform input marginal). |
| P3a | Descriptive: at rho = 0.999, G >= 0.15 and Ret >= 0.40 in every partner layout. |
| P3b | Descriptive: Ret(0.99) <= 0.50 and G(1) > G(0.999) > G(0.99) >= G(0.9) - 0.03 (N = 11: Ret(0.99) <= 0.50). |
| P4 | Controls: \|G\| <= 0.05 in every control cell (all rho, CTL). |
| N1 | Noise-matched control at rho = 0.99: max(G, G_cc) <= G_noise - 0.10 in at least 7 of 9 partner layouts (N = 11: both). If it holds, the decay with rho is faster than that caused by generic feature noise of the same size, and "specific to input correlation" may be said of the crossover. If not, the pre-registered reading is: the gain is not robust to feature perturbations of about 10% of the feature amplitude, and the rho family does not isolate the duplicate structure. |
| E1 | Estimator robustness: B1, B2, B3 and P1 re-evaluated with G_ins, B_ins and the same thresholds. If any of the four changes between pass and fail, the verdict is flagged "estimator-dependent". The in-sample floor is large (4 to 13 in the pilot), so this variant is noisier. |
| S1 | Pair character where the gain persists: same <= 0.30 x single at rho = 0.999; same <= 0.50 x single at rho = 0.99 in layouts with single >= 0.10. |

**Reported without a predicted outcome**

- S3: share of cells with u <= 0.05 at rho = 0.99 that have G >= 0.15 (sufficiency of the frozen partner rule under decorrelation).
- S4: shared against disjoint flank class, means of u and Ret.
- SPL arm; components of G (cc, cv, same private stream, two private streams; AA, AB, BB); change of degree-1 capacity; baselines, floors and M per cell; number of targets above 0.05; u under field; G_noise at rho = 0.999 and 0.9.

## 8. Decision rules

First matching row; evaluated for N = 9 (headline) and separately for N = 11. "Passes" includes "pass but one".

| # | Condition | Code | Interpretation |
|---|---|---|---|
| 1 | P0 fails | INVALID | Nothing is reported as a result. |
| 2 | At rho = 0, G >= 0.15 in at least 6 of 9 partner layouts (N = 11: 2 of 2), or RelRet(0) >= 0.50, or NEG has G >= 0.15 in at least 3 of 4 disjoint layouts (N = 11: H15) | ROBUST | The gain is not specific to identical inputs. If I1 and I6 also pass, a near-duplicate is not necessary outside identical inputs. |
| 3 | B2 fails | NOT_INTERPRETABLE | The positive control shows no gain with a second stream present. No collapse is interpreted as specificity. |
| 4 | B1, B3, P1, I1 and I6 pass | SPECIFIC | The gain and the near-duplicate both require that the pair be driven by the same stream, and both vanish with independent inputs. The scope sentence of the paper becomes a positive statement. |
| 5 | B1, B3 and P1 pass; I1 or I6 fails | GAIN_SPECIFIC_INDEX_FAILS | The gain requires a shared drive of the pair, but the index does not behave as predicted. No statement about near-duplicates. |
| 6 | B1 and B3 pass; P1 fails | BLOCK_ONLY | The block design shows the dependence on the pair's drive. The collapse with fully independent inputs is not established (absolute or relative criterion; both are reported). |
| 7 | P1 passes; B1 or B3 fails | COLLAPSE_NOT_ATTRIBUTED | The gain collapses with independent inputs, but the block design does not attribute this to the pair's drive. |
| 8 | Anything else | PARTIAL | Numbers are reported without a scope claim. |

- If the code for N = 11 differs from that for N = 9, the N = 9 verdict is marked "not replicated at N = 11".
- N1 and E1 qualify the verdict as stated in section 7. They cannot turn another code into SPECIFIC.
- P3a and P3b locate the crossover. They are descriptive and are read against G_noise.

## 9. Validation

In `--selftest` (run before commit; all passed):

1. Layout table against `replication_specificity`; the selection rule; flank classes; block assignments written out.
2. Streams: at rho = 1 the input matrix equals K copies of `c` exactly; at rho = 0 it equals `V`; variance 1/3 +- 0.03 and pairwise correlation rho +- 0.06 at intermediate rho; block columns.
3. Target basis: counts per component; the empirical Gram matrix (diagonal 0.90 to 1.05, largest off-diagonal 0.12 for 1176 targets on 1892 rows, sampling noise); the identity P2(u) = rho P2(c) + (1 - rho) P2(v) + sqrt(5 rho (1 - rho)) 3cv to 1e-12.
4. Estimator: equal to `capacities()` at rho = 1 (difference 7e-15); planted targets recovered above 0.95, null targets below 0.05 each.
5. Per-site inputs against an independent dense density-matrix simulation with one reset state per input site (30 steps, throwaway seed 1001; N = 7 and N = 9; rho 0, 0.5, 0.99 and NEG; zero, single and same fields): max |difference| 4e-15 to 8e-14. Three negative controls each differ by more than 0.1: identical inputs, permuted stream columns, a wrong field.
6. rho = 1 through the new input path reproduces `N7_024_single_lam0.1_s0.npz` and `N9_0135_zero_lam0_s0.npz` bit for bit (full length); four reused N = 11 files, including two written by the older code path, agree on a 25-step prefix with difference 0.
7. Grading, claims, decision table and budget rule on synthetic numbers.

In the run: gate P0 on all files; stored inputs are compared with regenerated streams at every load; the analysis asserts that B recomputed from the files equals the committed stage-1 value.

A dry run of all three stages with random numbers in place of new simulations was made in scratch mode (`INDEP_INPUT_OUT`, `INDEP_INPUT_FAKE=1`). It produced no result.

## 10. Disclosures

**Pilot** (throwaway seeds 1000 and 1001, T = 2000, non-test layouts, field conditions included; means over the two seeds; "-" = not run).

| Layout | Quantity | rho = 1 | 0.999 | 0.99 | 0.9 | 0.5 | 0 |
|---|---|---|---|---|---|---|---|
| N7_024 (shared) | u(p) | 0.013 | 0.014 | 0.025 | 0.133 | 0.541 | 0.894 |
| N7_024 | G | +0.452 | +0.306 | +0.086 | +0.004 | +0.009 | +0.003 |
| N7_024 | IPC2_tot, zero | 3.78 | 3.64 | 2.86 | 1.68 | 1.05 | 1.00 |
| N8_02356 (disjoint) | u(p) | 0.0045 | 0.0064 | 0.023 | 0.183 | 0.713 | 0.993 |
| N8_02356 | G | +0.961 | +0.655 | +0.155 | +0.033 | -0.004 | +0.004 |
| N8_02356 | IPC2_tot, zero | 3.38 | 2.32 | 1.73 | 1.01 | 0.49 | 0.35 |
| N9_0235 (disjoint) | u(p) | 0.005 | - | 0.025 | - | - | 0.874 |
| N9_0235 | G | +0.507 | - | +0.057 | - | - | +0.004 |
| N7_124 (control) | G | -0.003 | -0.006 | -0.005 | -0.006 | +0.012 | +0.005 |

Block design on N8_02356 (inputs 0 2 3 5 6, p = 4, r = 1):

| Arm | u(p) | Baseline | Floor | G, seeds 1000 / 1001 |
|---|---|---|---|---|
| rho = 1 | 0.005 | 3.3-3.5 | 0.00 | +0.89 / +1.03 |
| POS | 0.015-0.016 | 1.9-2.2 | 0.02 | +0.54 / +0.45 |
| NEG | 0.73-0.74 | 1.3-1.4 | 0.02 | -0.009 / -0.009 |

Noise-matched control on the same pilot data (G_noise / G_cc): 0.49-0.56 / 0.66-0.68 at rho = 0.999 and 0.09-0.16 / 0.16-0.21 at rho = 0.99 for N8_02356; 0.27-0.31 / 0.30-0.33 and 0.06-0.10 / 0.10-0.11 for N7_024. Generic noise reproduces most of the decay with rho.

- All thresholds, the rho values 0.999 and 0.99, the index table and the block design were chosen after seeing these numbers. The predictions are informed by non-test layouts, not purely a priori.
- N9_0235 was used in the pilot and is excluded from the test set by the selection rule (gain below 0.60).
- No full-length simulation with non-identical inputs touched a test layout. The self-test simulates 30 steps of N9_02356 and N9X_0257 with a throwaway seed (no capacity is computable from 30 steps). The dry run used random numbers for every new cell.
- Existing rho = 1 files of the test layouts were read: zero-field files for u(L, 1), and published gains for the selection rule (selection on a large gain; regression to the mean does not arise because rho = 1 is reproduced exactly). The dry run read the existing rho = 1 files of the N = 9 test layouts in order to exercise the gate.

**Limits of the design**

- The baseline falls steeply with decorrelation, and the cross-validated total loses most of a capacity that is spread over many targets. P1 alone could not distinguish "no gain" from "gain below detection"; B2 is the sensitivity check and E1 the estimator check.
- M changes with rho, so IPC2_tot across rho carries a clip bias of about 0.1 to 0.2. G is a within-arm difference; B is floor-corrected. The floor is computed on zero-field features only.
- Capacity of degree 3 and above is not measured. A collapse of the degree-2 gain could in principle be a shift between degrees; the degree-1 change is reported and covers this only partly.
- Shared-flank layouts cannot be split cleanly between two streams; the primary block claims rest on the disjoint layouts (3 with POS at N = 9, 4 with NEG, H15 at N = 11).
- The partner threshold 0.05 was calibrated at rho = 1.
- Seeds vary only the streams; the layouts share motifs, so the effective sample is smaller than 9; N = 11 has 2 partner layouts and one block layout.
- Scope: one parameter point (Delta = 0.5, J = tau = theta = 1, T = 2000), field 0.1, delays 1-8, noiseless readout.

## 11. Commands

```
export PYTHONPATH=src
python scripts/independent_input_prereg.py --selftest
python scripts/independent_input_prereg.py --list
python scripts/independent_input_prereg.py --stage1 --workers 4     # then commit predictions.json and run.log
python scripts/independent_input_prereg.py --stage2 --workers 4
python scripts/independent_input_prereg.py --analyse --workers 4    # writes evaluation.json
```

Feature files are written to `results/independent_input_prereg/features/` (not tracked).
