# Pre-registration: common against differential decorrelation of the fielded site and its partner

Script: `scripts/common_vs_differential_prereg.py`. This text and the script are committed before stage 1. `predictions.json` (stage 1, zero field only) is committed before any field simulation of this study.

Background. A z field of 0.1 on one non-input site p raises the degree-2 capacity when p has a near-duplicate partner site r at zero field. All of this was established with one input stream shared by all input sites. The study `results/independent_input_prereg/` tested site-dependent inputs. Its verdict was NOT_INTERPRETABLE at N = 9 and SPECIFIC at N = 11 (one layout), and its noise-matched control failed everywhere: at input correlation rho = 0.99 the gain fell about as much as it does when feature noise of the same size is added with the inputs left identical. That family of inputs therefore could not separate two readings:

- **pair-specific**: the gain is lost because p and r are no longer driven identically;
- **generically fragile**: the gain is lost under any perturbation of that size.

This study mixes private streams into the flank inputs of p and r in ways that perturb the features of the pair by the same amount but differ in whether p and r are still driven alike. It also repeats the block arms of the earlier study on new seeds, as a separate block.

## 1. Questions

- **Block CD (common against differential).** At matched size of the feature perturbation of p and r, is the gain kept when the flanks of p and r are decorrelated alike (split arms), and lost when they are decorrelated from each other (DIFF)?
- **Block R (replication).** Do the POS / NEG results of `independent_input_prereg` hold on seeds 4-7 with the thresholds of that study unchanged? In particular, is the retention of N9X_02368 in the POS arm really below 0.30?

Block R is a new study. Whatever its outcome, it does not revise the verdict of `independent_input_prereg`.

## 2. Common protocol (unchanged)

- Open XXZ chain, J = 1, Delta = 0.5, tau = theta = 1, T = 2000, reset injection, readout X, Y, Z per site and ZZ per bond (4N - 1 features).
- Simulation by `make_qrc` of `scripts/replication_specificity.py`, one input column per input site in ascending site order. No file under `src/` and no existing script is changed.
- Conditions: `zero`; `single` (+0.1 on the fielded site p).
- Test seeds 4, 5, 6, 7. The common stream is `A = iid_uniform_input(2000, seed)`, the stream of every earlier study.
- Streams of the block arms, target basis, estimators, index and grading function are imported from `scripts/independent_input_prereg.py` and `scripts/mechanism_prereg.py`.

## 3. Input arms

**Flank inputs.** The flanks of a site are its two neighbouring input sites, the lower (site - 1) and the upper (site + 1). All layouts used here have disjoint flanks: p and r have four distinct flank inputs, and there is one further input site (the fifth input).

**Private streams.** `V = default_rng([20261217, seed]).uniform(-1, 1, (T, 2))`, columns V1 and V2. Mixed streams: `mix_i = sqrt(rho) * A + sqrt(1 - rho) * V_i`.

| Arm | Lower / upper flank of p | Lower / upper flank of r | Fifth input | Role |
|---|---|---|---|---|
| rho1 | A / A | A / A | A | model of the earlier studies |
| DIFF(rho) | mix_1 / mix_1 | mix_2 / mix_2 | A | p and r driven differently |
| SPLa(rho) | mix_1 / mix_2 | mix_1 / mix_2 | A | p and r driven alike |
| SPLb(rho) | mix_1 / mix_2 | mix_2 / mix_1 | A | p and r driven alike, streams exchanged on r |
| COM(rho) | mix_1 / mix_1 | mix_1 / mix_1 | A | upper reference |
| REF(rho) | mix_1 / mix_1 | mix_1 / mix_1 | mix_1 | zero field only; reference trajectory for the manipulation check |
| POS (block R) | A / A | A / A | B | as in the earlier study |
| NEG (block R) | B / B | A / A | B | as in the earlier study |

- DIFF, SPLa and SPLb use the same three streams on the same number of inputs (two inputs on mix_1, two on mix_2, one on A). They differ only in the assignment: in DIFF each site of the pair receives one private stream on both flanks; in the split arms each site receives both private streams, one per flank.
- Every flank input has the same marginal distribution and the same correlation sqrt(rho) with A in DIFF, SPL and COM.
- **Size matching.** At equal rho a split arm perturbs the features of p and r less than DIFF, because the two flanks of a site deviate from A independently instead of together (pilot: 0.69 of the DIFF value). The primary comparison is therefore **DIFF(rho) against SPL(rho_s) with 1 - rho_s = 2 (1 - rho)**: DIFF(0.99) against SPLa(0.98) and SPLb(0.98) (primary), DIFF(0.9) against SPLa(0.8) and SPLb(0.8) (secondary). Whether the sizes really match is checked at zero field (claim M1). The split arms at the same rho as DIFF (0.99, 0.9) are run as a secondary comparison with identical inputs up to assignment.
- **COM is not a matched control.** If mix_1 is taken as the common stream, COM is the single-stream model with only the fifth input changed. In a scratch check on the pilot layout, perturbing the fifth input alone at rho = 0.99 left the gain at +0.826 (rho1: +0.836). COM is reported as an upper reference without a claim.
- Both orientations of the split arm are tested and both must hold; no orientation is selected after seeing data.
- At rho = 1 every arm gives the single-input matrix exactly (bit-identical).
- For 0 < rho < 1 the marginal of a mixed stream is not uniform (variance 1/3, |u| up to 1.41 at rho = 0.5), equally in all arms of a given rho. It differs between rho and rho_s.
- POS and NEG are the arms of `independent_input_prereg` (function `inputs` of that script, stream B from `default_rng([20261216, seed])`), with seeds 4-7 in place of 0-3.

## 4. Layouts

| Layout | N | Inputs | p | r | Flanks of p / r | Block CD | Block R |
|---|---|---|---|---|---|---|---|
| N9_02356 | 9 | 0 2 3 5 6 | 4 | 1 | 3,5 / 0,2 | all arms, both rho | POS, NEG |
| N9X_01368 | 9 | 0 1 3 6 8 | 2 | 7 | 1,3 / 6,8 | all arms, both rho | POS, NEG |
| N9X_02368 | 9 | 0 2 3 6 8 | 1 | 7 | 0,2 / 6,8 | all arms, both rho | POS, NEG |
| H15 | 11 | 1 3 4 6 9 | 5 | 2 | 4,6 / 1,3 | all arms at rho = 0.99; COM and DIFF only at 0.9 | no |
| N9X_0257 | 9 | 0 2 5 7 | 6 | 1 | 5,7 / 0,2 | no | NEG |
| N8_02356 | 8 | 0 2 3 5 6 | 4 | 1 | 3,5 / 0,2 | pilot only | no |

- Block CD uses all disjoint-flank layouts with five inputs of the earlier study (three at N = 9, H15 at N = 11).
- At N = 11 the split and REF arms are run for the primary comparison only (rho = 0.99, rho_s = 0.98), for compute reasons. COM(0.9) and DIFF(0.9) on H15 are reported without a claim; the decision table is not evaluated for N = 11 at rho = 0.9 (code NOT_EVALUATED).
- N9X_0257 has four inputs, all of them flanks. It enters block R with NEG only, as before.
- N8_02356 is the calibration layout. It is never a test layout. Its seeds (100-107) are never test seeds.

## 5. Measures

**Capacity.** As in `independent_input_prereg` (functions `targets`, `caps`, `caps_insample`, `score` of that script, imported).

- Targets: all degree-2 orthonormal Legendre products over the variables (source, delay), delays 1-8.
- Sources: A for rho1 (M = 36 targets, the earlier IPC2); A and B for POS and NEG (M = 136); **A, V1 and V2 for every DIFF, SPL, COM and REF cell (M = 300)**, whether or not V2 drives an input. All arms that are compared have the same number of targets and the same clipping floor.
- Estimator: that of `capacities()` in `scripts/n11_replica2.py` (rows from 108, train-standardised features, ridge 1e-3, unpenalised intercept, 70/30 split and its reverse, each capacity clipped to [0, 1], averaged), vectorised over targets.

**Outcome variables.** All are means over seeds 4-7 unless "per seed" is stated. L = layout, a = arm.

| Symbol | Definition |
|---|---|
| G(L,a) | sum of capacities(single) - sum of capacities(zero), same seed and streams |
| Ret(L,a) | G(L,a) / G(L, rho1), both on seeds 4-7 |
| contrast(L,o,rho) | G(L, SPLo(rho_s)) - G(L, DIFF(rho)), o in {a, b}, rho_s = 0.98 for rho = 0.99 and 0.8 for rho = 0.9 |
| G_AA | the same difference restricted to the 36 targets of stream A |
| G_ins | the same difference with the in-sample, floor-corrected estimator |
| B(L,a) | sum of capacities(zero) - floor(zero); fixed in stage 1 |
| u(p\|t) | index of `results/mechanism_prereg/PREREGISTRATION.md`, unchanged: seed-mean unexplained variance fraction of the X, Y, Z of p given the X, Y, Z of non-input site t, rows 108 onward, zero field |
| G_noise(L,a) | noise-matched control (analysis only): rho1 features plus i.i.d. Gaussian noise whose per-feature standard deviation equals that of F_zero(a) - F_zero(rho1); 4 draws from `default_rng([20261218, seed, draw])`; gain on the 36 targets of A |

**Perturbation size (manipulation check).** For a set of feature columns c, an arm a, a reference arm b and a seed, at zero field and on rows 108 onward:

`pert_c(a; b) = sqrt( sum over c of mean_t (F_a - F_b)^2 / sum over c of var_t(F_b) )`

- `pert_pair`: c = the six columns X, Y, Z of p and of r. This is the quantity that is matched.
- Two references are used, because the size of a perturbation depends on what it is measured from: **rho1** (stream A on every input) and **REF at the same rho as the arm** (mix_1 on every input). Measured from REF, a pure change of the realisation of the driving stream counts as zero.
- The value of a cell is the mean over seeds 4-7.
- Ratio of a unit (layout L, orientation o): `q_ref = pert_pair(DIFF(rho); ref) / pert_pair(SPLo(rho_s); ref)`, for ref = rho1 and for ref = REF (REF(rho) for DIFF, REF(rho_s) for the split arm).
- Also frozen and reported for every arm and both references: the perturbation of p and of r separately, of every other site, of the ZZ block and of all features; the ratio q for the split arm at the same rho as DIFF; the root-mean-square difference between the p and r features.
- All of this needs zero-field files only. The values and the outcome of the check are frozen in `predictions.json` before any field run.

## 6. Protocol

Two stages, with the git guards of the earlier studies.

- Hashed into `predictions.json` (sha256): this script, the four scripts it imports, the reference file `results/replication_specificity/evaluation.json`, this text, and every tracked file under `src/`. Stage 2 and the analysis refuse to run if any of these files changed, if the list of hashed files changed, if a threshold differs from the frozen value, or if `predictions.json` is not committed.
- Stage 1 refuses to start if the feature directory of this study is not empty, so that no file of an earlier or interrupted run is reused. `predictions.json` stores the sha256 of every stage-1 feature file; stage 2 and the analysis refuse to run if one of them is missing or differs.
- **Stage 1** (`--stage1`): all zero-field jobs; gate checks; perturbation sizes and the manipulation check M1; index u; baselines, floors, B; claims D1, D2, RI6; budget rule; stage-2 job list. Every threshold of sections 7 and 8 and the number of workers are written into `predictions.json`.
- **Stage 2** (`--stage2`): `single` in every cell except REF. An interrupted stage 2 may be restarted; finished stage-2 files are kept.
- **Analysis** (`--analyse`): run once; refuses while a file is missing.

**Jobs** (69 cells, 4 seeds; zero and single, REF zero only).

| Block | Cells | Jobs | Nominal seconds |
|---|---|---|---|
| N = 9, rho1 (re-run for the gate) | 3 | 24 | 401 |
| N = 9, DIFF at 0.99 and 0.9 | 6 | 48 | 802 |
| N = 9, SPLa and SPLb at 0.98 and 0.8 (size-matched) | 12 | 96 | 1,603 |
| N = 9, SPLa and SPLb at 0.99 and 0.9 (same rho) | 12 | 96 | 1,603 |
| N = 9, COM at 0.99 and 0.9 | 6 | 48 | 802 |
| N = 9, REF at 0.99, 0.98, 0.9, 0.8 (zero only) | 12 | 48 | 802 |
| N = 9, POS and NEG (block R) | 6 | 48 | 802 |
| N9X_0257 NEG (block R, 4 inputs) | 1 | 8 | 245 |
| H15, rho1 (seeds 4-7 do not exist yet) | 1 | 8 | 1,688 |
| H15, DIFF 0.99, SPLa 0.98, SPLb 0.98 (primary) | 3 | 24 | 5,064 |
| H15, COM 0.99, SPLa 0.99, SPLb 0.99 | 3 | 24 | 5,064 |
| H15, REF 0.99 and 0.98 (zero only) | 2 | 8 | 1,688 |
| H15, DIFF 0.9 and COM 0.9 | 2 | 16 | 3,376 |
| **Total** | **69** | **496** | **23,938** |

- Stage 1 has 276 jobs, stage 2 has 220.
- Per-job times under 4 workers: 16.7 s (N = 9, 5 inputs), 30.6 s (N = 9, 4 inputs), 211 s (N = 11). Measured for this study with non-identical inputs on non-test layouts, 4 jobs at a time: 16.2-17.1 s, 30.0-31.1 s and 182-187 s. The larger N = 11 value of the earlier study is kept.
- Wall time on 4 workers with contention factor 1.3: 2.16 h (stage 1 1.19 h, stage 2 0.97 h). The analysis takes a few minutes. Limit 3.0 h.
- **Budget rule.** Stage 1 measures the time per job. While the projected total exceeds 3.0 h, stage-2 blocks of H15 are dropped in this order: (1) `single` of DIFF 0.9 and COM 0.9 (8 jobs); (2) `single` of SPLa 0.99 and SPLb 0.99 (8 jobs); (3) `single` of COM 0.99 (4 jobs). No cell of a primary claim can be dropped.
- Job order: N = 9 before N = 11; within H15: rho1, DIFF 0.99, SPLa 0.98, SPLb 0.98, COM 0.99, SPLa 0.99, SPLb 0.99, REF 0.99, REF 0.98, DIFF 0.9, COM 0.9.

## 7. Claims

### 7.1 Units and grading

- A **unit** is the smallest object on which a claim is judged true or false. Each claim names its unit in the table below. For the claims of block CD the unit is one **(layout, orientation)** pair: one layout with one of the two split arms (a or b), judged on seed-mean quantities.
- A unit **holds** only if every inequality listed for the claim holds for it. Two inequalities in one claim are never counted as two units.
- A claim **passes** if every unit holds.
- **"Pass but one"** (exactly one unit fails) is available for one claim only: S1 at N = 9, which has 24 units. It counts as passing there. For every other claim, one failing unit fails the claim, whatever the number of units. (The grading function applies the exception only when it is switched on and the claim has at least six units; it is switched off for every claim except S1 at N = 9.) S1 changes no code, so "pass but one" has no consequence for any decision.
- N = 9 and N = 11 are graded separately. rho = 0.99 and rho = 0.9 are graded separately. "rho" always names the rho of the DIFF arm; the split arm of the claim is the one at rho_s.

| Claim | Unit | Units at N = 9 | Units at N = 11 (rho = 0.99 only) | "Pass but one" |
|---|---|---|---|---|
| M1 (and its two sides), C1, C2, F1, D1, D2, N1, C1i, C2i (per rho) | (layout, orientation) | 6 | 2 | no |
| V0 | layout | 3 | 1 | no |
| S1 (per rho) | (layout, orientation, seed) | 24 | 8 | N = 9 only |
| RB1 | layout | 4 | - | no |
| RB2, RB3 | layout | 3 | - | no |
| RI6 | (layout, arm) | 7 | - | no |

### 7.2 Gate and validity (not scientific claims)

**P0.**

- (i) Every rho1 feature file of this study at N = 9 (zero, single; seeds 4-7; 24 files) equals the `replication_specificity` file: max |difference| <= 1e-12 (expected 0).
- (ii) The per-seed gains at rho1 equal the `per_seed` entries (seeds 4-7) of `results/replication_specificity/evaluation.json` to 1e-10.
- (iii) For the 8 existing H15 files (zero, single; seeds 0-3), a re-simulation of the first 25 steps with the inputs of each of the five arm types evaluated at rho = 1 agrees to 1e-9 (40 checks).

If P0 fails, nothing else is interpreted.

**V0.** G(L, rho1) >= 0.15 on seeds 4-7 in every layout of the size. Otherwise Ret has no meaningful denominator and the block is not interpreted for that size (code NO_REFERENCE_GAIN). At N = 9 the rho1 gains on seeds 4-7 are known (0.845, 0.883, 0.663); for H15 the rho1 cell on seeds 4-7 is new.

### 7.3 Block CD, stage 1

| Claim | Level | Statement (per rho, per unit) |
|---|---|---|
| M1U | manipulation check, upper side | q_rho1 <= 1.15 and q_REF <= 1.15: DIFF does not perturb the pair more than the split arm. |
| M1L | manipulation check, lower side | q_rho1 >= 0.85 and q_REF >= 0.85: the split arm does not perturb the pair more than DIFF. |
| M1 | manipulation check | M1U and M1L. |
| D1 | secondary | u(p\|r) <= 0.05 in the split arm at rho_s: the pair stays a near-duplicate. |
| D2 | secondary | u(p\|r, DIFF(rho)) - u(p\|r, SPL(rho_s)) >= 0.015 at rho = 0.99, >= 0.15 at rho = 0.9: the arms differ in structure. |

- The two sides of M1 are used separately in the decision table. A conclusion needs the side that protects it: PAIR_SPECIFIC needs M1U (the arm that loses the gain is not the larger perturbation), FRAGILE_GENERIC needs M1L. If the side that is needed fails, the contrast is not interpreted (MANIPULATION_FAILED).
- By construction the inputs of DIFF(rho) and SPL(rho) are identical up to assignment; the input-level deviation of SPL(rho_s) is larger by the factor sqrt(2). The feature-level match is not guaranteed: if the two flanks of a site act on it with different weight or timing, DIFF perturbs the pair less than SPL(rho_s), which lowers q. M1 can therefore fail, most plausibly on its lower side.
- Stage 2 is run whatever the outcome of M1, and the numbers are reported.

### 7.4 Block CD, stage 2

Primary claims are C1 and C2 at rho = 0.99. The same claims at rho = 0.9 are secondary.

| Claim | Statement (per unit) | rho = 0.99 (split arm at 0.98) | rho = 0.9 (split arm at 0.8) |
|---|---|---|---|
| C1 | contrast >= d_min | d_min = 0.15 | 0.10 |
| C2 | G(SPL) >= 0.15 and Ret(SPL) >= ret_min | ret_min = 0.30 | 0.20 |
| F1 | \|contrast\| <= 0.05 and Ret(SPL) < ret_min | 0.30 | 0.20 |

Secondary and robustness:

| Claim | Statement |
|---|---|
| C1i, C2i | C1 and C2 with the split arm at the same rho as DIFF (identical inputs up to assignment; the split arm is then the smaller perturbation of the pair, pilot ratio 0.69). Same thresholds. No code. |
| S1 | Sign, per (layout, orientation, seed): G(SPL(rho_s)) > G(DIFF(rho)) on the same seed. |
| N1 | G_AA(SPL(rho_s)) >= G_noise(SPL(rho_s)) + 0.10 in every unit: decorrelating the pair alike removes less gain than unstructured feature noise of the same size. |
| E1 | V0, C1, C2, F1 and the decision table re-evaluated with G_ins. If the code changes, the verdict is flagged "estimator-dependent". |
| E2 | The same with G_AA (the 36 targets of stream A). Reported as a code; it sets no flag (see the limits in section 11). |

Reported without a predicted outcome: G and Ret of COM and of DIFF; G_noise of every arm; components of G (AA, A-private, private); change of degree-1 capacity; u under field; baselines, floors, B; per-seed gains and standard errors; the decision table applied to each layout alone (its two units), labelled descriptive.

### 7.5 Block R

Thresholds are those of `independent_input_prereg` (its B1, B2, B3, I6), unchanged. Seeds 4-7 everywhere, including the denominator of Ret.

| Claim | Level | Statement |
|---|---|---|
| RB1 | primary | NEG: G <= 0.05 in each of N9_02356, N9X_01368, N9X_02368, N9X_0257. |
| RB2 | primary | POS: G >= 0.15 and Ret >= 0.30 in each of N9_02356, N9X_01368, N9X_02368. One unit per layout. |
| RB3 | primary | G(POS) - G(NEG) >= 0.25 in each of these three layouts. |
| RI6 | secondary, stage 1 | min over t of u(p\|t) <= 0.05 in every POS cell and >= 0.30 in every NEG cell. |
| RE1 | robustness | RB1-RB3 and the decision table with G_ins; flag "estimator-dependent" if the code changes. |

Reported: Ret(POS) of N9X_02368 and whether it is at least 0.30.

## 8. Decision rules

### 8.1 Block CD

First matching row. Evaluated for N = 9 at each rho and for N = 11 at rho = 0.99. **The headline is N = 9 at rho = 0.99.**

| # | Condition | Code | Interpretation |
|---|---|---|---|
| 1 | P0 fails | INVALID | Nothing is reported as a result. |
| 2 | V0 fails | NO_REFERENCE_GAIN | In at least one layout the gain at rho1 on the test seeds is below 0.15. Retention is undefined; the block is not interpreted for this size. |
| 3 | C1, C2 and M1U pass | PAIR_SPECIFIC | In every unit the gain is kept when the flanks of p and r are decorrelated alike and reduced when they are decorrelated from each other, and the differential arm is not the larger perturbation of the pair. The loss under decorrelation is tied to the differential drive of the pair. |
| 4 | F1 and M1L pass | FRAGILE_GENERIC | In every unit decorrelating the flanks alike removes the gain as much as decorrelating them from each other, and the split arm is not the larger perturbation. The fragility reading stands; the scope sentence of the paper stays restricted. |
| 5 | M1 fails | MANIPULATION_FAILED | In at least one unit the perturbation sizes differ by more than the tolerance in the direction that matters. The contrast is not interpreted. |
| 6 | C1 passes, C2 fails | DIFFERENTIAL_WORSE | The differential arm loses more in every unit, but in at least one unit the split arm does not keep the gain. No clean attribution. |
| 7 | C2 passes, C1 fails | NO_CONTRAST | The split arm keeps the gain in every unit, but in at least one unit the differential arm is not lower by the required margin. |
| 8 | Anything else | PARTIAL | Numbers are reported without a claim. |

- Row 3 can apply when M1L fails: the split arm was then the larger perturbation and still kept the gain. Row 4 can apply when M1U fails, for the mirrored reason. Row 5 is reached only when rows 3 and 4 do not apply and M1 (two-sided) fails; when M1 passes on both sides the table reduces to rows 1-4 and 6-8.
- All claims are conjunctions over units. Rows 6-8 therefore do not say that an effect is absent everywhere; one unit that misses a threshold is enough. The per-layout codes show where a miss occurred. They are descriptive and change no code.
- If the code of N = 11 at rho = 0.99 differs from the headline code, the headline is flagged "not replicated at N = 11".
- The code at rho = 0.9 is secondary. It is reported next to the headline and does not change it.
- E1 adds the flag "estimator-dependent". E2, D1, D2, N1, S1, C1i and C2i qualify the verdict. None of them changes a code.
- PAIR_SPECIFIC is a statement about decorrelation at matched perturbation size of the pair in the layouts tested. It does not show that a near-duplicate is sufficient for a gain, and it does not make the gain robust to feature noise.
- If rows 4-8 apply at N = 9, no statement of pair specificity is made from this block, whatever N = 11 or rho = 0.9 show.

### 8.2 Block R

First matching row.

| # | Condition | Code | Interpretation |
|---|---|---|---|
| 1 | P0 fails | R_INVALID | Nothing is reported as a result. |
| 2 | RB2 fails | R_SENSITIVITY_NOT_MET | The positive-control criterion is missed again. The block design is not interpreted. |
| 3 | RB1 and RB3 pass | R_BLOCK_CONFIRMED | On new seeds the gain is present when p and r share a stream next to a second independent stream, and absent when they are on different streams. |
| 4 | Anything else | R_NOT_ATTRIBUTED | The positive control passes, but NEG or the POS - NEG difference misses its criterion. |

- The block R code is reported next to, and separately from, the earlier verdict. It is not pooled with seeds 0-3 for any decision. Eight-seed means may be quoted only as descriptive numbers and labelled so.
- Blocks CD and R do not affect each other's codes.

## 9. Calibration and expectations

**Pilot** (layout N8_02356, seeds 100-107, T = 2000, zero and single; `--pilot` in scratch mode; means over the 8 seeds; 240 jobs).

| Arm | u(p\|r) | B | G (s.e.) | Ret | G_AA | G_ins | G_noise | pert_pair from rho1 | pert_pair from REF | p - r difference |
|---|---|---|---|---|---|---|---|---|---|---|
| rho1 | 0.0045 | 3.05 | +0.836 (0.026) | 1.00 | +0.836 | +0.891 | - | - | - | - |
| DIFF 0.99 | 0.0422 | 2.30 | +0.023 (0.013) | 0.03 | +0.060 | +0.014 | +0.069 | 0.110 | 0.108 | 0.168 |
| SPLa 0.98 | 0.0069 | 2.10 | +0.465 (0.038) | 0.56 | +0.556 | +0.407 | +0.057 | 0.108 | 0.109 | 0.065 |
| SPLb 0.98 | 0.0050 | 1.81 | +0.681 (0.027) | 0.81 | +0.707 | +0.783 | +0.062 | 0.107 | 0.107 | 0.059 |
| COM 0.99 | 0.0047 | 2.62 | +0.796 (0.032) | 0.95 | +0.797 | +0.887 | +0.078 | 0.106 | 0.006 | 0.058 |
| SPLa 0.99 | 0.0057 | 2.22 | +0.590 (0.040) | 0.71 | +0.647 | +0.554 | +0.109 | 0.076 | 0.077 | 0.061 |
| SPLb 0.99 | 0.0048 | 1.99 | +0.715 (0.032) | 0.86 | +0.729 | +0.816 | +0.117 | 0.075 | 0.075 | 0.058 |
| REF 0.99 (zero only) | 0.0045 | 2.96 | - | - | - | - | - | 0.105 | - | 0.057 |
| REF 0.98 (zero only) | 0.0045 | 2.87 | - | - | - | - | - | 0.149 | - | 0.057 |
| DIFF 0.9 | 0.3170 | 1.35 | -0.002 (0.005) | 0.00 | +0.001 | +0.002 | +0.007 | 0.350 | 0.340 | 0.496 |
| SPLa 0.8 | 0.0262 | 1.06 | +0.041 (0.012) | 0.05 | +0.119 | +0.064 | +0.005 | 0.359 | 0.348 | 0.109 |
| SPLb 0.8 | 0.0096 | 1.05 | +0.287 (0.032) | 0.34 | +0.342 | +0.417 | +0.006 | 0.356 | 0.340 | 0.071 |
| COM 0.9 | 0.0058 | 1.89 | +0.562 (0.034) | 0.67 | +0.525 | +0.646 | +0.010 | 0.340 | 0.020 | 0.063 |
| SPLa 0.9 | 0.0159 | 1.48 | +0.134 (0.017) | 0.16 | +0.242 | +0.128 | +0.012 | 0.247 | 0.245 | 0.089 |
| SPLb 0.9 | 0.0070 | 1.30 | +0.459 (0.024) | 0.55 | +0.515 | +0.578 | +0.014 | 0.244 | 0.239 | 0.065 |
| REF 0.9 (zero only) | 0.0044 | 2.39 | - | - | - | - | - | 0.337 | - | 0.057 |
| REF 0.8 (zero only) | 0.0042 | 2.01 | - | - | - | - | - | 0.484 | - | 0.056 |

M = 36 for rho1 and 300 for every other arm. "p - r difference" is the root-mean-square difference between the p and r features, in units of the rho1 standard deviation of the p features.

| Quantity | DIFF 0.99 against SPLa 0.98 | against SPLb 0.98 | DIFF 0.9 against SPLa 0.8 | against SPLb 0.8 |
|---|---|---|---|---|
| q from rho1, mean (per seed) | 1.017 (0.988 to 1.040) | 1.027 (0.995 to 1.052) | 0.975 (0.942 to 0.994) | 0.982 (0.946 to 1.002) |
| q from REF, mean (per seed) | 0.988 (0.985 to 0.990) | 1.011 (1.009 to 1.012) | 0.976 (0.967 to 0.981) | 1.001 (0.993 to 1.006) |
| q for the split arm at the same rho (rho1 / REF) | 1.442 / 1.397 | 1.457 / 1.430 | 1.418 / 1.387 | 1.431 / 1.421 |
| contrast, mean | +0.443 | +0.658 | +0.042 | +0.289 |
| contrast, per seed (min to max; s.d.) | +0.289 to +0.655; 0.117 | +0.480 to +0.809; 0.102 | -0.017 to +0.097; 0.038 | +0.126 to +0.395; 0.095 |
| contrast, means of all 70 four-seed subsets | +0.359 to +0.527 | +0.586 to +0.729 | +0.012 to +0.073 | +0.215 to +0.363 |
| Ret(SPL), mean (four-seed subsets) | 0.557 (0.484 to 0.623) | 0.814 (0.782 to 0.844) | 0.049 (0.020 to 0.077) | 0.343 (0.254 to 0.439) |
| u(p\|r, DIFF) - u(p\|r, SPL) | 0.0353 | 0.0372 | 0.291 | 0.307 |
| contrast with the split arm at the same rho | +0.567 | +0.692 | +0.135 | +0.460 |

Pilot codes with the thresholds below: PAIR_SPECIFIC at rho = 0.99 (also with G_ins and G_AA); PARTIAL at rho = 0.9 (G_ins: PARTIAL; G_AA: DIFFERENTIAL_WORSE).

**Basis of the thresholds.**

| Threshold | Value | Basis |
|---|---|---|
| rho_s | 0.98 for 0.99; 0.8 for 0.9 | 1 - rho_s = 2 (1 - rho): two independent flank deviations of variance 2 (1 - rho) against two identical ones of variance 1 - rho give the same variance of their sum. Pilot ratios 0.975 to 1.027. |
| M1 tolerance | 0.15 | Pilot ratios deviate from 1 by at most 0.027 on the mean and 0.058 for a single seed. The tolerance is about 2.5 times the largest single-seed deviation, to leave room for layouts whose two flanks act unequally. For scale: a perturbation larger by the factor 1.4 (SPL 0.98 against SPL 0.99) lowers Ret from 0.71 to 0.56 (a) and from 0.86 to 0.81 (b). |
| d_min at 0.99 | 0.15 | One third of the smaller pilot contrast (0.44). In the earlier study the POS gain of the test layouts was 35% to 85% of its value on this pilot layout. 0.15 is also the "gain" class of the earlier studies. |
| ret_min at 0.99 | 0.30 | Above every retention seen under generic perturbation of this size: 0.09 to 0.29 for the correlation arm at rho = 0.99 and 0.05 to 0.20 for matched noise in the earlier study; 0.07 for matched noise and 0.03 for DIFF in this pilot. About half of the smaller pilot value (0.56). Equal to the POS retention threshold of the earlier study. |
| d_min at 0.9 | 0.10 | One third of the larger pilot contrast (0.29). |
| ret_min at 0.9 | 0.20 | Matched noise and DIFF leave about nothing at this size (pilot 0.01 and 0.00). |
| G(SPL) minimum | 0.15 | The "gain" class of all earlier studies. |
| F1 band | 0.05 | The null bound of all earlier studies. |
| D1 | 0.05 | The partner threshold of the earlier studies. |
| D2 at 0.99 / 0.9 | 0.015 / 0.15 | About 40% to 50% of the pilot differences (0.035 / 0.29). |
| N1 margin | 0.10 | The margin of the noise-matched control of the earlier study. |
| Block R | unchanged | Thresholds of `independent_input_prereg`. |

**Expectations.**

- Block CD, rho = 0.99 (headline): the pilot predicts PAIR_SPECIFIC, with M1, D1, D2, N1 and S1 passing. The unit most likely to miss C2 is orientation a of N9X_02368: orientation a is the weaker one in the pilot, and in N9X_02368 the fifth input (site 3) lies between p and r and the POS retention of the earlier study was lowest. A miss there gives DIFFERENTIAL_WORSE.
- M1: q is expected below 1 where the two flanks of a site act unequally (p = 1 of N9X_02368 has the chain end as a flank). A failure of M1L alone does not block PAIR_SPECIFIC.
- Block CD, rho = 0.9 (secondary): PAIR_SPECIFIC is **not** expected. In the pilot, orientation a loses the gain at rho_s = 0.8 (Ret 0.05) although r is still a partner by the 0.05 criterion (u = 0.026), while orientation b keeps a third. The expected code is PARTIAL or DIFFERENTIAL_WORSE; FRAGILE_GENERIC is possible. A perturbation of this size that keeps the pair alike can therefore remove the gain, and the outcome at rho = 0.9 limits what PAIR_SPECIFIC at rho = 0.99 can be taken to mean.
- DIFF at rho = 0.99 is expected to leave u(p|r) below 0.05 (pilot 0.042), that is, r still counts as a partner by the criterion of the earlier studies, and yet to show no gain (pilot +0.02). This is stated now so that it is not read afterwards as a finding against the u threshold.
- DIFF is a stronger decorrelation of the pair than the "rho = 0.99" correlation arm of the earlier study: both flanks of a site deviate together (pilot u = 0.042 here against about 0.025 there, and G = +0.02 against about +0.16 on the same pilot layout). Nominal rho values are not comparable between the two studies.
- Block R: on seeds 0-3, N9X_02368 had Ret(POS) = 0.261 (1.2 standard errors below 0.30) and POS - NEG = 0.169 (3.8 standard errors below 0.25). The expectation is that RB3 fails again for this layout, giving R_SENSITIVITY_NOT_MET or R_NOT_ATTRIBUTED, and that RB1 and RI6 pass. R_BLOCK_CONFIRMED is not expected.

## 10. Validation

In `--selftest` (run before commit; all passed):

1. Layouts: disjoint flanks, five inputs, block arms of the earlier script present; pilot layout and pilot seeds disjoint from the test; test seeds disjoint from those of the earlier study; 69 cells, 276 + 220 jobs; no REF job in stage 2; no primary cell in the budget drop list.
2. Streams, for every layout and rho in {0.99, 0.98, 0.9, 0.8}: the column of every input in every arm equals the stream of the table in section 3; DIFF, SPLa and SPLb carry mix_1 on two inputs, mix_2 on two and A on one; variance 1/3 and correlations as designed; POS and NEG equal those of the earlier script; at rho = 1 the production function `inputs` gives the single-input matrix exactly in every arm.
3. Estimator: equal to `capacities()` of `scripts/n11_replica2.py` on an existing feature file, both for one source and for the stream-A component of the 300-target set (difference 7e-15 each); planted targets recovered above 0.95, null targets below 0.05 each.
4. Perturbation measure and its profile on synthetic numbers.
5. Per-site inputs against an independent dense density-matrix simulation (pilot layout, 30 steps, throwaway seed 1001; SPLa 0.98, SPLb 0.8, DIFF 0.9 with field, COM 0.99 without): max |difference| 5e-15 to 1.4e-14. Three negative controls each differ by more than 0.05: the inputs of another arm, identical inputs, the field on r instead of p.
6. rho = 1 through `inputs` of each of the five arm types reproduces five existing full-length feature files bit for bit (N9_02356 zero and single, seed 4; N9X_02368 single, seed 5; N9X_01368 zero, seed 6, and single, seed 7); three existing H15 files agree on a 25-step prefix with difference 0. At rho = 1 every mixed stream is A itself, so this step shows that the arm code assembles the input matrix correctly and that the simulation is deterministic. It does not test the arms at rho < 1; step 5 does.
7. Grading (including "pass but one" only from six units and only where switched on), both sides of the manipulation check, both decision tables row by row, the budget rule, and the list of hashed files, on synthetic numbers.

In the run: gate P0; stored inputs are compared with regenerated streams at every load; stage 2 and the analysis check the hashes of the stage-1 feature files; the analysis asserts that B recomputed from the files equals the committed stage-1 value and that the thresholds equal those frozen in `predictions.json`.

A dry run of all three stages with random numbers in place of new simulations was made in scratch mode (`COMDIFF_OUT`, `COMDIFF_FAKE=1`). It produced no result.

## 11. Disclosures

- All thresholds of block CD were chosen after seeing the pilot numbers of section 9. The predictions are informed by a non-test layout, not purely a priori.
- The design was revised once on pilot evidence, before any test run. The first draft compared COM against DIFF. The pilot showed that COM leaves the drive of the pair unperturbed (section 3) and that a split arm at the same rho perturbs the pair less than DIFF. The split arms, the size-matched rho_s, the REF arms and the two-reference manipulation check were added for that reason.
- No simulation with DIFF, SPL, COM or REF inputs touched a test layout, at any length, before this text was committed. No POS or NEG simulation with seeds 4-7 was made. The self-test simulates the pilot layout only (30 steps) and re-simulates existing rho = 1 files of test layouts. The dry run used random numbers for every new cell and read the existing rho = 1 files of the N = 9 test layouts in order to exercise the gate.
- Timing was measured on non-test layouts (N9_01235, N9_0356, H12) with random inputs; nothing was scored.
- Besides `--pilot`, a scratch check on the pilot layout and pilot seeds ran two further arms that are not part of the test: REF with field, and the fifth input alone on mix_1. Their numbers are quoted in sections 3 and below and are not reproduced by `--pilot`.
- Known before this study: the POS / NEG results of all block R cells on seeds 0-3, including post hoc analyses of them; the rho = 1 feature files and gains of the N = 9 test layouts on seeds 4-7 (published in `results/replication_specificity/`; seed 4-7 means 0.845, 0.883 and 0.663 for N9_02356, N9X_01368 and N9X_02368). The rho1 cell of H15 on seeds 4-7 is new (seeds 0-3: +0.703).
- The pilot layout N8_02356 was also the pilot layout of the earlier study.

**Limits of the design**

- The match is of the root-mean-square size of the perturbation of the six pair features at zero field. Spectrum and time structure are not matched. The arms are not matched outside the pair: the split arms at rho_s perturb the other sites and the ZZ block more than DIFF (pilot, all features, from rho1: 0.125 to 0.129 against 0.098). This works against the split arms, that is, against PAIR_SPECIFIC.
- The split arm at rho_s has a different input marginal from DIFF at rho (more weight on the private streams). The secondary claims C1i and C2i use identical marginals but a smaller perturbation.
- In the split arms the two flanks of one site receive different inputs; in DIFF and in every earlier study they receive the same input. A loss in a split arm can come from this and need not involve the pair. It also works against PAIR_SPECIFIC and can produce rows 6-8.
- The two orientations of the split arm differ substantially in the pilot (Ret 0.56 against 0.81 at rho_s = 0.98; 0.05 against 0.34 at 0.8). The reason is not known.
- Total G falls under a pure change of the driving stream when its marginal is non-uniform: with mix_1 on every input at rho = 0.9 the pilot gain is +0.731 against +0.836 at rho1 (+0.809 at rho = 0.99). Ret thresholds include this loss; it is larger at rho_s than at rho.
- G_AA is biased against every arm that carries a private stream: with mix_1 on every input at rho = 0.9, G_AA is +0.567 against a total of +0.731. E2 and N1 inherit this bias. For that reason E2 sets no flag, and a failure of N1 at rho = 0.9 is not by itself evidence for the fragility reading.
- The target set has 300 members in the arms with private streams and 36 at rho1. Ret compares across these sets; the 264 added targets carry a clipping floor of about 0.04 that cancels in G.
- Small sample: three layouts at N = 9 that share motifs, one at N = 11, four seeds each. Seeds vary only the streams. At N = 11 only the primary comparison is run.
- Block R uses the same layouts as the study it repeats; only the seeds are new.
- Capacity of degree 3 and above is not measured; the change of degree-1 capacity is reported.
- Scope: one parameter point (Delta = 0.5, J = tau = theta = 1, T = 2000), field 0.1, delays 1-8, noiseless readout.

## 12. Commands

```
export PYTHONPATH=src
python scripts/common_vs_differential_prereg.py --selftest
python scripts/common_vs_differential_prereg.py --list
python scripts/common_vs_differential_prereg.py --stage1 --workers 4     # then commit predictions.json and run.log
python scripts/common_vs_differential_prereg.py --stage2 --workers 4
python scripts/common_vs_differential_prereg.py --analyse --workers 4    # writes evaluation.json
```

Feature files are written to `results/common_vs_differential_prereg/features/` (not tracked). The directory must be empty when stage 1 starts. The calibration of section 9 is reproduced by `--pilot` with `COMDIFF_OUT` set to a scratch directory.
