# Pre-registration: is the loss under differential drive tied to the pair? A neighbourhood control on six-input layouts

Script: `scripts/pair_control_prereg.py`. This text and the script are committed before stage 1. `predictions.json` (stage 1, zero field only) is committed before any field simulation of this study.

Background. A z field of 0.1 on one non-input site p raises the degree-2 capacity when p has a near-duplicate partner site r at zero field. The study `results/common_vs_differential_prereg/` found that the gain is lost when the flank inputs of p and of r receive different streams with 1% private variance (DIFF), and that 52-96% of it is kept when the same streams are assigned so that both sites receive the same pair of streams. Its verdict (PAIR_SPECIFIC) left two readings unseparated:

- **Contiguity.** DIFF was also the only assignment in which every stream occupied one contiguous stretch of the chain. "Two locally coherent regions driven by different streams" and "p and r driven by different streams" could not be told apart.
- **No control away from the pair.** No arm drove a neighbourhood that contains neither p nor r differently from the rest. That p and r are the units involved rested on the choice of layouts, not on a manipulation.

This study uses layouts with six input sites, which have a third neighbourhood of two inputs besides the flanks of p and the flanks of r. One neighbourhood at a time is driven by a slightly different stream. The same manipulation is thereby applied to the pair (two arms) and away from it (one arm), with and without contiguous streams.

## 1. Questions

- **Q1 (control away from the pair).** Is the gain kept when the differently driven neighbourhood contains neither p nor r, with the same two streams on the same number of inputs as in the arms that lose it? Is it also kept where that neighbourhood drives a non-input site outside the pair (section 7.3, memory class)?
- **Q2 (contiguity).** Is the gain lost when the neighbourhood of p (or r) is driven differently and the streams are not contiguous, and kept when two contiguous stretches are driven differently but p and r lie in the same stretch?

Both questions are answered by one decision table (section 8). This is a new study; it does not revise the verdict of `common_vs_differential_prereg`.

## 2. Common protocol (unchanged)

- Open XXZ chain, J = 1, Delta = 0.5, tau = theta = 1, T = 2000, reset injection, readout X, Y, Z per site and ZZ per bond (4N - 1 features).
- Simulation by `make_qrc` of `scripts/replication_specificity.py`, one input column per input site in ascending site order. No file under `src/` and no existing script is changed.
- Conditions: `zero`; `single` (+0.1 on the fielded site p).
- Test seeds 4-11 (eight seeds). The common stream is `A = iid_uniform_input(2000, seed)`, the stream of every earlier study.
- Target basis, capacity estimators, index and grading function are imported from `scripts/independent_input_prereg.py` and `scripts/mechanism_prereg.py`; the perturbation measure and the gain table from `scripts/common_vs_differential_prereg.py`.

## 3. Input arms

**Neighbourhoods.** Every layout has six input sites in three neighbourhoods of two inputs each: the two flank inputs of p (sites p - 1 and p + 1), the two flank inputs of r, and the two remaining inputs, which are adjacent to each other and flank neither p nor r. The third neighbourhood is called c.

**Private stream.** `V = default_rng([20261219, seed]).uniform(-1, 1, T)`. Mixed stream: `mix = sqrt(rho) * A + sqrt(1 - rho) * V`.

| Arm | Flanks of p | Flanks of r | Neighbourhood c | p and r | Role |
|---|---|---|---|---|---|
| rho1 | A | A | A | alike | model of the earlier studies; reference of every comparison |
| ODDp(rho) | mix | A | A | driven differently | split arm |
| ODDr(rho) | A | mix | A | driven differently | split arm |
| ODDc(rho) | A | A | mix | driven alike | control |

- The three ODD arms use the same two streams on the same number of inputs (four on A, two on mix). They differ only in which neighbourhood is the odd one.
- **Primary rho = 0.98** (2% private variance on the odd neighbourhood). The difference between the stream of p and the stream of r then has the same variance as in DIFF at rho = 0.99 of the earlier study (two mixed streams with 1% private variance each).
- **Contiguity.** The three neighbourhoods lie in a row along the chain. If the odd neighbourhood is at an end of the row, the inputs form two contiguous stretches (one on mix, one on A). If it is in the middle, stream A is interrupted (three stretches). In four of the five test layouts the middle neighbourhood is that of p. There ODDp separates p from r without contiguous streams, ODDr separates them with two contiguous stretches, and ODDc is a contiguous cut with p and r on the same side. In the fifth layout (N9_023457) c lies between p and r; there both split arms are contiguous and the control is not.

| Class of arm | p or r neighbourhood in the middle (4 layouts) | c in the middle (1 layout) |
|---|---|---|
| p and r driven differently, two contiguous stretches | ODDr (ODD of the end site) | ODDp, ODDr |
| p and r driven differently, non-contiguous | ODDp (ODD of the middle site) | - |
| p and r driven alike, two contiguous stretches | ODDc | - |
| p and r driven alike, non-contiguous | - | ODDc |

- **Escalated control.** ODDc(0.8), the control with ten times the private variance, is run as a secondary arm.
- **Control with a stream of its own.** ODDc(0): the third neighbourhood receives V alone. Secondary arm, N = 9 only. Where c lies between p and r (N9_023457) this arm perturbs the features of p and of r about equally and nearly as much as a split arm does (pilot, section 9); it is the closest available control with a matched perturbation of the pair. Where c lies beside p only, it perturbs p and not r, and is a dose-response check.
- At rho = 1 every arm gives the single-input matrix exactly (bit-identical).
- For rho < 1 the marginal of the mixed stream is not uniform (variance 1/3). This is the same in the three arms of a given rho.

**What is matched and what is not.**

- *Input level (matched by construction).* The three ODD arms carry the same two streams on the same number of inputs. They differ only in which neighbourhood is the odd one.
- *All-feature perturbation (check M1, input level only).* The root-mean-square perturbation over all 4N - 1 features is nearly the same in the three arms. Most of it (58-95% of the squared perturbation in the pilot) sits on the features of the two odd input sites and their bonds, which are reset sites that re-encode the changed input. M1 therefore confirms that the same input manipulation was applied. It does not show that the rest of the chain is perturbed alike, and no conclusion rests on it.
- *Rest of the chain (not matched; frozen and reported).* On the features other than those of the odd input sites and their bonds, the split arms perturb more than the control (pilot: 1.3 to 2.7 times). The study does not claim that the arms that lose the gain are the smaller or an equal perturbation.
- *Pair features (not matched, by design; check M2).* A differently driven neighbourhood away from the pair reaches the pair only through the chain. Where it does, it reaches p and r unequally and so itself drives the pair differently (pilot). The control is therefore defined as leaving the pair nearly unperturbed, and this is checked. The comparison at matched perturbation of the pair features was the subject of the earlier study; here only ODDc(0) in N9_023457 approaches it.
- *Fielded site (matched in part; check M3).* ODDr leaves the flank inputs of p on stream A, as the control does. Where c lies beside p, the control perturbs the features of p as much as ODDr does (pilot 0.0133 against 0.0121), and the flank inputs of p in mirror image. A loss under ODDr and none under the control then cannot be due to the perturbation of the fielded site. M3 checks this per layout.
- *A driven non-input site outside the pair (memory class).* The alternative to "the pair" is "any non-input site that receives a slightly private drive". The control tests it only where c borders a non-input site that is neither p nor r. Which layouts these are is determined in stage 1 (section 7.3).

## 4. Layouts

**Rule.** Six input sites on a chain of N sites; exactly two non-input sites that have an input on both sides; their four flank inputs are distinct; the two remaining inputs are adjacent to each other. Mirror images count once; mirror-symmetric sets are dropped. p is the one of the two sites that is nearer the centre of the chain (ties: smaller index), r the other.

- N = 9: the rule gives three layouts. All three are test layouts.
- N = 11: the rule gives fifteen layouts. The two that extend an existing five-input layout of `results/replication_specificity/` (or its mirror image) by one input next to its fifth input are test layouts. Their parents have a known gain with one partner: H15 (+0.703) and F2 (+0.591), seeds 0-3.
- N = 8 and N = 10 are used for calibration only. The three pilot layouts satisfy the same rule.

| Layout | N | Inputs | p | r | c | Order along the chain | Non-contiguous arm | Non-input sites next to c, outside the pair | Parent (gain at rho1) | Role |
|---|---|---|---|---|---|---|---|---|---|---|
| N9_023567 | 9 | 0 2 3 5 6 7 | 4 | 1 | 6,7 | r p c | ODDp | 8 | N9_02356 (+0.834) | test |
| N9_012457 | 9 | 0 1 2 4 5 7 | 3 | 6 | 0,1 | c p r | ODDp | none | none | test |
| N9_023457 | 9 | 0 2 3 4 5 7 | 6 | 1 | 3,4 | r c p | ODDc | none | none | test |
| N11_014679 | 11 | 0 1 4 6 7 9 | 5 | 8 | 0,1 | c p r | ODDp | 2 (and 3 behind it) | H15, mirrored (+0.703) | test |
| N11_134678 | 11 | 1 3 4 6 7 8 | 5 | 2 | 7,8 | r p c | ODDp | 9 (and 10 behind it) | F2, mirrored (+0.591) | test |
| N9_02356 | 9 | 0 2 3 5 6 | 4 | 1 | - | - | - | - | - | gate only (rho1, seeds 4-7) |
| N8_023567 | 8 | 0 2 3 5 6 7 | 4 | 1 | 6,7 | r p c | ODDp | none (no further site) | - | pilot only |
| N10_023457 | 10 | 0 2 3 4 5 7 | 6 | 1 | 3,4 | r c p | ODDc | none | - | pilot only |
| N10_023567 | 10 | 0 2 3 5 6 7 | 4 | 1 | 6,7 | r p c | ODDp | 8 (and 9 behind it) | - | pilot only |

- No six-input layout was simulated in any earlier study. The gain of the test layouts at rho1 is not known; it is measured in stage 2 and decides which layouts enter the claims (section 7.2, V0).
- In N11_014679 two non-input sites separate c from the flanks of p. In the other four test layouts c is adjacent to a flank input of p (and, in N9_023457, also of r).
- In N9_012457 and N9_023457 the third neighbourhood borders no non-input site outside the pair. In these two layouts the control is a differently driven pair of inputs and nothing more. Of the N = 9 layouts only N9_023567 can show that a differently driven non-input site outside the pair leaves the gain intact.
- The pilot layouts are never test layouts. Their seeds (100-107) are never test seeds. N8_023567 and N10_023567 have the input sites of the test layout N9_023567 on a chain of another length, and N10_023457 those of N9_023457.

## 5. Measures

**Capacity.** As in the earlier studies (functions `targets`, `caps`, `caps_insample`, `score` of `scripts/independent_input_prereg.py`, imported).

- Targets: all degree-2 orthonormal Legendre products over the variables (source, delay), delays 1-8.
- Sources: A for rho1 (M = 36 targets, the earlier IPC2); A and V for every ODD arm (M = 136). All arms that are compared with each other have the same number of targets and the same clipping floor.
- Estimator: that of `capacities()` in `scripts/n11_replica2.py` (rows from 108, train-standardised features, ridge 1e-3, unpenalised intercept, 70/30 split and its reverse, each capacity clipped to [0, 1], averaged), vectorised over targets.

**Outcome variables.** All are means over seeds 4-11 unless "per seed" is stated. L = layout, x = p or r.

| Symbol | Definition |
|---|---|
| G(L,a) | sum of capacities(single) - sum of capacities(zero), same seed and streams |
| Ret(L,a) | G(L,a) / G(L, rho1) |
| contrast(L,x) | G(L, ODDc(0.98)) - G(L, ODDx(0.98)) |
| G_AA | the same difference restricted to the 36 targets of stream A |
| G_ins | the same difference with the in-sample, floor-corrected estimator |
| B(L,a) | sum of capacities(zero) - floor(zero); fixed in stage 1 |
| zero-field total | sum of capacities(zero), all targets and the 36 targets of stream A; fixed in stage 1 and printed beside Ret. "Keeps the gain" always refers to the increment G, not to the level |
| u(p\|t) | index of `results/mechanism_prereg/PREREGISTRATION.md`, unchanged: seed-mean unexplained variance fraction of the X, Y, Z of p given the X, Y, Z of non-input site t, rows 108 onward, zero field |
| G_noise(L,a) | reported without a claim: rho1 features plus i.i.d. Gaussian noise whose per-feature standard deviation equals that of F_zero(a) - F_zero(rho1); 4 draws from `default_rng([20261220, seed, draw])`; gain on the 36 targets of A |

**Perturbation size (manipulation checks).** For a set of feature columns c, an arm a and a seed, at zero field and on rows 108 onward, measured from rho1:

`pert_c(a) = sqrt( sum over c of mean_t (F_a - F_rho1)^2 / sum over c of var_t(F_rho1) )`

- `pert_all`: all 4N - 1 features. Used for the input-level check M1 only.
- `pert_pair`: the six columns X, Y, Z of p and of r. This is the quantity that the control must leave small (M2).
- `pert_t`: the columns X, Y, Z of one site t. `pert_p` is used in M3; `pert_t` of the non-input sites outside the pair and `pert_r` are used for the memory class.
- "Own" columns of an ODD arm: X, Y, Z of its two odd input sites and ZZ of every bond that contains one of them. `share_own` is the fraction of the summed squared feature difference that lies on these columns; `pert_nonown` is the perturbation of all other features.
- `pert_mem`: X, Y, Z of all non-input sites. `pert_mem_nonpair`: the same without p and r (not defined where the layout has no such site).
- The value of a cell is the mean over seeds 4-11.
- For a unit (layout L, split arm x): `q = pert_all(ODDx) / pert_all(ODDc)` and `spare = pert_pair(ODDc) / pert_pair(ODDx)`. The unit record also freezes `share_own`, `pert_nonown`, `pert_mem` and `pert_mem_nonpair` of the split arm and of the control.
- Also frozen and reported for every ODD arm: the perturbation of p and of r separately, of every site, of the ZZ block, and the root-mean-square difference between the p and r features.
- All of this needs zero-field files only. The values are frozen in `predictions.json` before any field run.
- rho1 is the only reference. Because four of the six inputs carry A itself in every ODD arm, no separate reference trajectory is needed.

## 6. Protocol

Two stages, with the git guards of the earlier studies.

- Hashed into `predictions.json` (sha256): this script, the five scripts it imports, the reference file `results/replication_specificity/evaluation.json`, this text, and every tracked file under `src/`. Stage 2 and the analysis refuse to run if any of these files changed, if the list of hashed files changed, if a threshold differs from the frozen value, or if `predictions.json` is not committed.
- Stage 1 refuses to start if the feature directory of this study is not empty. `predictions.json` stores the sha256 of every stage-1 feature file; stage 2 and the analysis refuse to run if one of them is missing or differs.
- **Stage 1** (`--stage1`): all zero-field jobs; gate checks; perturbation sizes and the per-unit records of M1, M2, M3, the memory class, ODDc(0), D0, D1, D2; index u; baselines, floors, B; budget rule; stage-2 job list. Every threshold of sections 7 and 8 and the number of workers are written into `predictions.json`.
- **Stage 2** (`--stage2`): `single` in every cell. An interrupted stage 2 may be restarted; finished stage-2 files are kept.
- **Analysis** (`--analyse`): run once; refuses while a file is missing.

**Jobs** (29 cells; zero and single; 8 seeds, 4 for the gate layout).

| Block | Cells | Jobs | Nominal seconds |
|---|---|---|---|
| N9_02356, rho1 (gate; seeds 4-7) | 1 | 8 | 134 |
| N = 9, rho1 | 3 | 48 | 427 |
| N = 9, ODDc, ODDp, ODDr at 0.98 | 9 | 144 | 1,282 |
| N = 9, ODDc at 0.8 | 3 | 48 | 427 |
| N = 9, ODDc at 0 | 3 | 48 | 427 |
| N = 11, rho1 | 2 | 32 | 2,464 |
| N = 11, ODDc, ODDp, ODDr at 0.98 | 6 | 96 | 7,392 |
| N = 11, ODDc at 0.8 | 2 | 32 | 2,464 |
| **Total** | **29** | **456** | **15,017** |

- Stage 1 has 228 jobs, stage 2 has 228.
- Per-job times under 4 workers: 8.9 s (N = 9, six inputs), 77 s (N = 11, six inputs), 16.7 s (N = 9, five inputs). The first two were measured for this study on non-test layouts with random inputs, 4 jobs at a time (8.8-8.9 s and 75-77 s).
- Wall time on 4 workers with contention factor 1.3: 1.36 h (stage 1 0.68 h, stage 2 0.68 h). The gate checks add about 5 minutes per stage (the dense simulation at N = 11 takes about 100 s per check). The analysis takes a few minutes. Limit 3.0 h.
- **Budget rule.** Stage 1 measures the time per job. If the projected total (wall time of the stage-1 jobs plus the projected stage-2 jobs; the gate checks are not included) exceeds 3.0 h, the `single` jobs of ODDc(0.8) at N = 11 (16 jobs) are dropped. No cell of a primary claim can be dropped.
- Job order: N = 9 before N = 11; at N = 11 by arm: rho1, ODDc 0.98, ODDp 0.98, ODDr 0.98, ODDc 0.8.

## 7. Claims

### 7.1 Units and grading

- A **unit** is the smallest object on which a claim is judged true or false. Each claim names its unit in the table below. Units are judged on seed-mean quantities, except for S1.
- A unit **holds** only if every inequality listed for the claim holds for it. Two inequalities in one claim are never counted as two units.
- A claim **passes** if every unit holds. **There is no "pass but one" in this study**: one failing unit fails the claim, whatever the number of units. (The imported grading function is always called with its exception switched off.)
- A claim without units (possible for K1, C1n, C2m and X0, see below) does not pass.
- N = 9 and N = 11 are graded separately.
- **Eligible layouts.** A layout is eligible if G(L, rho1) >= 0.30 on the test seeds, with the cross-validated estimator. Every claim of sections 7.3 and 7.4 is graded on the eligible layouts of the size. Layouts that are not eligible are reported and named in a flag. Eligibility depends on the rho1 cell only.
- The eligibility line is set so that the absolute and the relative parts of C1 and C2 agree at the line: 0.50 x 0.30 = 0.15. In an eligible layout the relative inequality of C1 (and of C2) implies the absolute one. A layout with a weak reference gain therefore cannot fail C1 or C2 through the absolute margin alone.

| Claim | Unit | Units at N = 9 (all eligible) | Units at N = 11 (all eligible) |
|---|---|---|---|
| M1, M2, D2, C1, F1, L1, X1 | (layout, split arm) | 6 | 4 |
| C1n: C1 on the split arms with non-contiguous streams | (layout, split arm) | 2 | 2 |
| C1c: C1 on the split arms with two contiguous stretches | (layout, split arm) | 4 | 2 |
| M3, D0, D1, C2 | layout | 3 | 2 |
| C2m: C2 on the layouts of the memory class | layout of the memory class | fixed in stage 1 (expected 1) | fixed in stage 1 (expected 2) |
| K1 | layout with the neighbourhood of p or r in the middle | 2 | 2 |
| X0 | layout with c between p and r | 1 | not run |
| S1 | (layout, split arm, seed) | 48 | 32 |

### 7.2 Gate and validity (not scientific claims)

**P0.**

- (i) Every rho1 feature file of the gate layout N9_02356 (zero, single; seeds 4-7; 8 files), produced through the simulation path of this script, equals the `replication_specificity` file: max |difference| <= 1e-12 (expected 0).
- (ii) Its per-seed gains equal the `per_seed` entries (seeds 4-7) of `results/replication_specificity/evaluation.json` to 1e-10.
- (iii) For the 16 existing files of the N = 11 parents H15 and F2 (zero, single; seeds 0-3), a re-simulation of the first 25 steps agrees to 1e-9.
- (iv) Stored feature files of the test layouts agree to 1e-9 with an independent dense density-matrix simulation, seed 4. N = 9: the first 25 steps of rho1, ODDc, ODDp, ODDr at 0.98 in each layout, zero (stage 1) and single (analysis); 24 checks. N = 11: the first 10 steps of one arm per layout, ODDc at zero field (stage 1) and ODDp with the field (analysis); 4 checks, limited by memory (about 5.6 GB per check).

If P0 fails, nothing else is interpreted.

**V0.** At least two layouts of the size are eligible (G(L, rho1) >= 0.30), and at least one eligible layout has the neighbourhood of p or r in the middle (so that Q2 can be answered). Otherwise the block is not interpreted for that size (code NO_REFERENCE_GAIN). At N = 11 both layouts must therefore be eligible. At N = 9 one layout may be missing, but not both N9_023567 and N9_012457.

### 7.3 Stage 1 (zero field)

The per-unit values are frozen in stage 1 for all five layouts. The grades are formed in the analysis on the eligible layouts; stage 1 also prints the grades over all layouts.

| Claim | Level | Statement (per unit) |
|---|---|---|
| M1 | input-level check (flag only) | 0.85 <= q <= 1.15: the split arm and the control perturb all features together by the same amount. Confirms the same input manipulation; says nothing about the rest of the chain (section 3). |
| M2 | manipulation check (used in the decision table) | spare <= 0.35: the control perturbs the features of p and r by at most about a third of what the split arm does. |
| M3 | manipulation check (flag only) | Per layout: pert_p(ODDc) >= 0.85 pert_p(ODDr). The control perturbs the features of the fielded site at least about as much as the split arm ODDr does. |
| D0 | secondary | u(p\|r) <= 0.05 at rho1: r is a near-duplicate of p in the new layout. |
| D1 | secondary | u(p\|r) <= 0.05 under ODDc: the pair stays a near-duplicate under the control. |
| D2 | secondary | u(p\|r, ODDx) - u(p\|r, ODDc) >= 0.015: the split arm separates the pair, the control does not. |

**Memory class** (a property of a layout, fixed in stage 1; not a claim). A layout is in the memory class if the control drives a non-input site outside the pair: the largest `pert_t(ODDc)` over the non-input sites t other than p and r is at least 0.5 times `pert_r(ODDr)`, the perturbation of r in the split arm that drives r. Layouts without such a site are not in the class. The record names the site and gives u(p|t) under the control.

- No conclusion rests on M1. A failure sets the flag "input-level check M1 failed".
- M2 protects the alternative outcomes only (rows 4-8 of section 8): if the control does not keep the gain, M2 says that this is not because the control reached the pair through the chain. PAIR_SPECIFIC does not need M2: a control that reached the pair and still kept the gain is not evidence against the pair reading.
- M3 qualifies the comparison of ODDr with the control. It is expected to fail in N11_014679, where two non-input sites lie between c and the flanks of p. A failure sets the flag "control perturbs the fielded site less than ODDr" with the names of the layouts, and changes no code.
- The memory class decides the scope of PAIR_SPECIFIC (claim C2m, section 8).
- Stage 2 is run whatever the outcome of the checks, and the numbers are reported.

### 7.4 Stage 2

Primary claims are C1 and C2 at N = 9.

| Claim | Level | Statement (per unit) |
|---|---|---|
| C1 | primary | contrast(L,x) >= 0.15 and contrast(L,x) >= 0.50 G(L, rho1): the split arm is lower than the control by at least half of the reference gain. |
| C2 | primary | G(L, ODDc) >= 0.15 and Ret(L, ODDc) >= 0.50: the control keeps at least half of the gain. |
| C2m | scope of row 3 | C2 on the eligible layouts of the memory class. Without such a layout the claim has no units and does not pass. |
| F1 | primary (alternative) | Ret(L, ODDc) <= 0.25 and \|contrast(L,x)\| <= 0.25 G(L, rho1): the control loses at least three quarters of the gain and differs from the split arm by at most a quarter of the reference gain. |
| K1 | primary (alternative) | In a layout with the neighbourhood of p or r in the middle: the non-contiguous split arm keeps the gain (G >= 0.15 and Ret >= 0.50), and the contiguous split arm and the control both have Ret < 0.50. |

Secondary and robustness (none of them changes a code):

| Claim | Statement |
|---|---|
| C1n, C1c | C1 graded separately on the split arms with non-contiguous streams and on those with two contiguous stretches. |
| L1 | Ret(L, ODDx) <= 0.25 in every unit: the split arms lose at least three quarters of the gain. |
| X1 | G(L, ODDc(0.8)) - G(L, ODDx(0.98)) >= 0.15 in every unit: the control at ten times the private variance still keeps more gain than the split arms. Not graded if the block was dropped by the budget rule. |
| X0 | N = 9 only; unit: an eligible layout with c between p and r (N9_023457). G(L, ODDc(0)) >= 0.15 and Ret(L, ODDc(0)) >= 0.50: a stream of its own on c, which perturbs p and r about equally and nearly as much as a split arm, keeps the gain. Ret(ODDc(0)) of the other layouts is reported; a lower value is expected there (section 9). |
| S1 | Sign, per (layout, split arm, seed): G(ODDc) > G(ODDx) on the same seed. The number of units that hold is reported. |
| E1 | C1, C2, F1, K1 and the decision table re-evaluated with G_ins (eligibility stays that of G). If the code changes, the verdict is flagged "estimator-dependent". |
| E2 | The same with G_AA (the 36 targets of stream A). If the code changes, the verdict is flagged "target-set-dependent". |

Reported without a predicted outcome: G, Ret, the zero-field totals, G_AA, G_ins and G_noise of every arm; components of G (AA, A-private, private); change of degree-1 capacity; u under field; baselines, floors, B; per-seed gains and standard errors; the decision table applied to each eligible layout alone, labelled descriptive.

## 8. Decision rules

First matching row. Evaluated for N = 9 and for N = 11. **The headline is N = 9.**

| # | Condition | Code | Interpretation |
|---|---|---|---|
| 1 | P0 fails | INVALID | Nothing is reported as a result. |
| 2 | V0 fails | NO_REFERENCE_GAIN | Fewer than two layouts of the size have a gain of at least 0.30 at rho1, or none of them separates contiguity from the pair. The block is not interpreted for this size. |
| 3 | C1 and C2 pass | PAIR_SPECIFIC | In every eligible layout the gain is lost when the odd neighbourhood is that of p or of r, with or without contiguous streams, and kept when it is the third neighbourhood. The loss is tied to driving p and r differently, not to the contiguity of the streams and not to a differently driven neighbourhood of inputs as such. Scope: see C2m below. |
| 4 | F1 and M2 pass | NEIGHBOURHOOD_GENERIC | In every unit driving the third neighbourhood differently removes the gain about as much as driving the neighbourhood of p or r differently, and the control leaves the features of the pair nearly unperturbed. The loss is not specific to the pair. |
| 5 | M2 fails | MANIPULATION_FAILED | The control does not keep the gain in every layout (row 3 does not apply), and in at least one unit it perturbs the features of the pair by more than the bound. A loss under the control may have reached the pair through the chain. The contrast is not interpreted. |
| 6 | K1 passes | CONTIGUITY | In every eligible layout with the neighbourhood of p or r in the middle, the arm with non-contiguous streams keeps the gain and both arms with two contiguous stretches lose it. The loss follows the contiguity of the streams, not the pair. |
| 7 | C1 passes, C2 fails | SPLIT_WORSE | The split arms lose more than the control in every unit, but in at least one layout the control does not keep half of the gain. No clean attribution. |
| 8 | C2 passes, C1 fails | NO_CONTRAST | The control keeps the gain in every layout, but in at least one unit a split arm is not lower by the required margin. |
| 9 | Anything else | PARTIAL | Numbers are reported without a claim. |

- Row 5 depends on M2 only. M1 and M3 never change a code. Row 5 is reached only when rows 3 and 4 do not apply. When M2 passes, the table reduces to rows 1-4 and 6-9. Row 8 cannot occur with M2 failing (it becomes row 5): a control that reached the pair is then treated as a failed control even though it kept the gain, because a missing contrast cannot be interpreted with such a control.
- Rows 3 and 4 exclude each other (C2 needs Ret(ODDc) >= 0.50, F1 needs <= 0.25), as do rows 3 and 6.
- **Scope of row 3 (C2m).** If C2m passes, the code carries the scope "in at least one layout the control drives a non-input site outside the pair at least half as strongly as a split arm drives r, and the gain is kept there: the loss is tied to the pair, not to any differently driven non-input site". If C2m has no units (no eligible layout in the memory class), the code carries the flag "control reached no memory site" and the scope "established against a differently driven pair of inputs only". At N = 9 the first scope requires N9_023567 to be eligible and in the memory class.
- No row and no wording states that the arms that lose the gain are the smaller or an equal perturbation of the features. They are not, outside the odd input sites themselves (section 3). What row 3 states is where the differently driven neighbourhood must lie.
- Because V0 requires an eligible layout with the neighbourhood of p or r in the middle, C1 in row 3 always includes at least one split arm with non-contiguous streams, and C2 always includes at least one control with two contiguous stretches.
- All claims are conjunctions over units. Rows 7-9 do not say that an effect is absent everywhere; one unit that misses a threshold is enough. The per-layout codes and C1n / C1c show where a miss occurred. They are descriptive and change no code.
- **Flags** (rows 3-9; none changes a code): "control reached no memory site" (row 3 only); "control perturbs the fielded site less than ODDr (M3)" with the layouts; "input-level check M1 failed"; "estimator-dependent" (E1); "target-set-dependent" (E2); the names of layouts that were not eligible. On the headline: "not replicated at N=11" if the N = 11 block has a code of rows 3-9 that differs from the headline code; "not tested at N=11" if the N = 11 block is INVALID or NO_REFERENCE_GAIN.
- D0, D1, D2, L1, X0, X1, S1, C1n and C1c qualify the verdict. None of them changes a code or sets a flag.
- **Consequence for the wording of the paper.**
  - "Tied to the pair, not to any differently driven non-input site": only if N = 9 and N = 11 are both PAIR_SPECIFIC and C2m passes at both sizes.
  - "Tied to the pair, as against a differently driven pair of inputs": PAIR_SPECIFIC at N = 9 in every other case; the flags are quoted with it.
  - With any other headline code the wording of the earlier study stays ("the neighbourhoods of the two units"). NEIGHBOURHOOD_GENERIC or CONTIGUITY would require the earlier interpretation to be restricted.
  - The analysis writes the wording that applies into `evaluation.json` (`headline_wording`).
- PAIR_SPECIFIC here is a statement about where a differential drive of this size must be applied to remove the gain, in the layouts tested. It does not show that a near-duplicate is sufficient for a gain, and it says nothing about perturbations that change p and r alike (the subject of the earlier study).

## 9. Calibration and expectations

**Pilot** (layouts N8_023567, N10_023457 and N10_023567, seeds 100-107, T = 2000, zero and single; `--pilot` in scratch mode; means over the 8 seeds; 384 jobs). Besides the arms of the N = 11 test, the pilot ran the control at rho = 0.9, 0.5 and 0. N10_023567 is the only pilot layout in which c borders non-input sites outside the pair (sites 8 and 9).

N8_023567 (order r p c; ODDp non-contiguous, ODDc contiguous):

| Arm | u(p\|r) | B | G (s.e.) | Ret | G_AA | G_ins | G_noise | pert_all | pert_pair | p - r difference |
|---|---|---|---|---|---|---|---|---|---|---|
| rho1 | 0.0040 | 2.85 | +0.737 (0.049) | 1.00 | +0.737 | +0.831 | - | - | - | - |
| ODDc 0.98 | 0.0044 | 2.26 | +0.766 (0.046) | 1.04 | +0.780 | +0.787 | +0.691 | 0.0894 | 0.0095 | 0.052 |
| ODDp 0.98 | 0.0428 | 2.39 | -0.048 (0.011) | -0.07 | +0.083 | -0.078 | +0.056 | 0.0921 | 0.1120 | 0.166 |
| ODDr 0.98 | 0.0404 | 2.53 | -0.020 (0.010) | -0.03 | +0.052 | -0.050 | +0.057 | 0.0887 | 0.1065 | 0.163 |
| ODDc 0.9 | 0.0061 | 2.12 | +0.552 (0.044) | 0.75 | +0.638 | +0.518 | +0.615 | 0.2013 | 0.0211 | 0.060 |
| ODDc 0.8 | 0.0080 | 2.04 | +0.414 (0.043) | 0.56 | +0.538 | +0.368 | +0.541 | 0.2872 | 0.0295 | 0.068 |
| ODDc 0.5 | 0.0128 | 1.92 | +0.253 (0.037) | 0.34 | +0.388 | +0.206 | +0.412 | 0.4675 | 0.0445 | 0.086 |
| ODDc 0 | 0.0164 | 1.74 | +0.289 (0.035) | 0.39 | +0.358 | +0.267 | +0.312 | 0.7900 | 0.0581 | 0.108 |

N10_023457 (order r c p; ODDp and ODDr contiguous, ODDc non-contiguous):

| Arm | u(p\|r) | B | G (s.e.) | Ret | G_AA | G_ins | G_noise | pert_all | pert_pair | p - r difference |
|---|---|---|---|---|---|---|---|---|---|---|
| rho1 | 0.0119 | 2.56 | +0.431 (0.028) | 1.00 | +0.431 | +0.484 | - | - | - | - |
| ODDc 0.98 | 0.0119 | 2.52 | +0.393 (0.029) | 0.91 | +0.392 | +0.476 | +0.292 | 0.0885 | 0.0139 | 0.076 |
| ODDp 0.98 | 0.0456 | 2.24 | +0.015 (0.010) | 0.03 | +0.024 | +0.020 | +0.020 | 0.0899 | 0.1073 | 0.169 |
| ODDr 0.98 | 0.0463 | 2.29 | -0.011 (0.007) | -0.03 | +0.002 | +0.001 | +0.028 | 0.0888 | 0.1078 | 0.171 |
| ODDc 0.9 | 0.0119 | 2.44 | +0.386 (0.029) | 0.89 | +0.384 | +0.485 | +0.196 | 0.1996 | 0.0308 | 0.076 |
| ODDc 0.8 | 0.0119 | 2.35 | +0.413 (0.027) | 0.96 | +0.412 | +0.527 | +0.154 | 0.2855 | 0.0429 | 0.076 |
| ODDc 0.5 | 0.0118 | 2.20 | +0.475 (0.028) | 1.10 | +0.475 | +0.605 | +0.107 | 0.4682 | 0.0647 | 0.076 |
| ODDc 0 | 0.0115 | 2.18 | +0.441 (0.028) | 1.02 | +0.440 | +0.568 | +0.074 | 0.7983 | 0.0837 | 0.077 |

N10_023567 (order r p c; ODDp non-contiguous, ODDc contiguous; sites 8 and 9 beyond c):

| Arm | u(p\|r) | B | G (s.e.) | Ret | G_AA | G_ins | G_noise | pert_all | pert_pair | p - r difference |
|---|---|---|---|---|---|---|---|---|---|---|
| rho1 | 0.0039 | 3.43 | +0.565 (0.042) | 1.00 | +0.565 | +0.619 | - | - | - | - |
| ODDc 0.98 | 0.0043 | 2.85 | +0.637 (0.041) | 1.13 | +0.646 | +0.668 | +0.641 | 0.0881 | 0.0096 | 0.052 |
| ODDp 0.98 | 0.0427 | 2.89 | +0.050 (0.006) | 0.09 | +0.061 | +0.051 | +0.038 | 0.0919 | 0.1120 | 0.166 |
| ODDr 0.98 | 0.0403 | 2.92 | +0.008 (0.008) | 0.01 | +0.039 | +0.010 | +0.059 | 0.0886 | 0.1065 | 0.163 |
| ODDc 0.9 | 0.0060 | 2.65 | +0.534 (0.043) | 0.95 | +0.580 | +0.561 | +0.574 | 0.1986 | 0.0213 | 0.059 |
| ODDc 0.8 | 0.0080 | 2.58 | +0.493 (0.042) | 0.87 | +0.553 | +0.505 | +0.508 | 0.2837 | 0.0298 | 0.068 |
| ODDc 0.5 | 0.0129 | 2.47 | +0.382 (0.036) | 0.68 | +0.485 | +0.394 | +0.388 | 0.4642 | 0.0449 | 0.086 |
| ODDc 0 | 0.0165 | 2.48 | +0.361 (0.032) | 0.64 | +0.429 | +0.387 | +0.294 | 0.7927 | 0.0586 | 0.108 |

M = 36 for rho1 and 136 for every other arm. "p - r difference" is the root-mean-square difference between the p and r features, in units of the rho1 standard deviation of the p features. B is the zero-field total minus its floor. The zero-field level falls under every ODD arm, and in N8_023567 and N10_023567 it falls more under the control than under the split arms; "keeps the gain" refers to the increment G under the field, not to the level.

Units (layout, split arm):

| Quantity | N8_023567, ODDp | N8_023567, ODDr | N10_023457, ODDp | N10_023457, ODDr | N10_023567, ODDp | N10_023567, ODDr |
|---|---|---|---|---|---|---|
| Streams of the split arm | non-contiguous | contiguous | contiguous | contiguous | non-contiguous | contiguous |
| q, mean (per seed) | 1.029 (1.016 to 1.037) | 0.992 (0.979 to 1.000) | 1.016 (1.006 to 1.022) | 1.004 (0.992 to 1.011) | 1.042 (1.030 to 1.053) | 1.005 (0.993 to 1.016) |
| spare, mean (per seed) | 0.085 (0.083 to 0.087) | 0.090 (0.087 to 0.091) | 0.130 (0.126 to 0.132) | 0.129 (0.126 to 0.132) | 0.086 (0.084 to 0.088) | 0.090 (0.088 to 0.092) |
| Ratio of the ZZ-block perturbations (split / control) | 0.916 | 0.812 | 0.813 | 0.838 | 1.004 | 0.892 |
| contrast, mean | +0.814 | +0.786 | +0.378 | +0.404 | +0.588 | +0.629 |
| contrast, per seed (min to max; s.d.) | +0.595 to +1.045; 0.148 | +0.637 to +0.959; 0.112 | +0.272 to +0.507; 0.079 | +0.275 to +0.513; 0.074 | +0.411 to +0.780; 0.119 | +0.464 to +0.746; 0.112 |
| contrast / G(rho1) | 1.10 | 1.07 | 0.88 | 0.94 | 1.04 | 1.11 |
| u(p\|r, ODDx) - u(p\|r, ODDc) | 0.0384 | 0.0360 | 0.0337 | 0.0344 | 0.0384 | 0.0360 |
| escalated control minus split arm, mean (per seed) | +0.462 (+0.291 to +0.678) | +0.434 (+0.278 to +0.592) | +0.398 (+0.309 to +0.511) | +0.424 (+0.313 to +0.538) | +0.443 (+0.334 to +0.708) | +0.485 (+0.356 to +0.674) |

Where the perturbation sits (zero field, rho = 0.98, measured from rho1):

| Layout, arm | pert_all | share_own | pert_nonown | pert_mem | pert_mem_nonpair | pert_p | pert_r |
|---|---|---|---|---|---|---|---|
| N8_023567 ODDc | 0.0894 | 0.95 | 0.024 | 0.0095 | no such site | 0.0133 | 0.0003 |
| N8_023567 ODDp | 0.0921 | 0.63 | 0.065 | 0.112 | no such site | 0.156 | 0.012 |
| N8_023567 ODDr | 0.0887 | 0.69 | 0.057 | 0.107 | no such site | 0.0121 | 0.152 |
| N10_023457 ODDc | 0.0885 | 0.90 | 0.035 | 0.0125 | 0.003 | 0.0139 | 0.0140 |
| N10_023457 ODDp | 0.0899 | 0.58 | 0.065 | 0.116 | 0.144 | 0.152 | 0.0002 |
| N10_023457 ODDr | 0.0888 | 0.69 | 0.057 | 0.097 | 0.000 | 0.0002 | 0.152 |
| N10_023567 ODDc | 0.0881 | 0.82 | 0.045 | 0.067 | 0.147 | 0.0135 | 0.0003 |
| N10_023567 ODDp | 0.0919 | 0.64 | 0.065 | 0.100 | 0.004 | 0.156 | 0.012 |
| N10_023567 ODDr | 0.0886 | 0.69 | 0.057 | 0.095 | 0.000 | 0.0121 | 0.152 |

| Layout | M3: pert_p(ODDc) / pert_p(ODDr) | Memory class: site, pert_t(ODDc) / pert_r(ODDr) | u(p\|t) under ODDc | In the class |
|---|---|---|---|---|
| N8_023567 | 1.11 | no non-input site outside the pair | - | no |
| N10_023457 | 75 (ODDr does not reach p) | site 9, 0.02 | 0.87 | no |
| N10_023567 | 1.12 | site 8, 0.98 (0.148 against 0.152) | 0.79 | yes |

Control with a stream of its own, ODDc(0):

| Layout | Position of c | pert_p | pert_r | pert_pair, relative to the split arms | u(p\|r) | Ret |
|---|---|---|---|---|---|---|
| N8_023567 | at an end, beside p | 0.081 | 0.002 | 0.53 | 0.0164 | 0.39 |
| N10_023457 | between p and r | 0.084 | 0.084 | 0.78 | 0.0115 | 1.02 |
| N10_023567 | at an end, beside p | 0.082 | 0.002 | 0.54 | 0.0165 | 0.64 |

Pilot code with the thresholds below, the three layouts graded together: PAIR_SPECIFIC with the scope "not to any differently driven non-input site" (C2m passes on N10_023567), also with G_ins and G_AA; no flag; M1, M2, M3, D0, D1, D2, L1, X1 and X0 pass; S1 holds in 48 of 48 units; F1 and K1 fail. Each layout alone gives PAIR_SPECIFIC as its descriptive code.

What the pilot shows beyond the test arms:

- **The arms are not matched outside the odd input sites.** pert_all is nearly equal (q 0.99 to 1.04) because 82-95% of the squared perturbation of the control and 58-69% of that of a split arm lie on the features of the odd input sites and their bonds. On all other features the split arms perturb 1.3 to 2.7 times more than the control. This is why M1 is an input-level check only and no row of the decision table says that the split arms are not the larger perturbation.
- **The fielded site is matched where c lies beside p.** In N8_023567 and N10_023567 the control perturbs p slightly more than ODDr does (0.0133 and 0.0135 against 0.0121), and the flank inputs of p in mirror image (0.057 and 0.004 against 0.004 and 0.057). ODDr loses the gain (Ret -0.03 and 0.01), the control keeps it (1.04 and 1.13). In N10_023457 ODDr does not reach p at all (0.0002) and still loses the gain.
- **A driven non-input site outside the pair does not remove the gain.** In N10_023567 the control perturbs sites 8 and 9 by 0.148 and 0.146, as much as ODDr perturbs r (0.152). These sites are not near-duplicates of p (u(p|8) = 0.79). The gain is kept (Ret 1.13). Conversely, in N10_023457 ODDp also perturbs sites 8 and 9 (0.145 and 0.143), so that arm does not separate the pair from those sites; the control arms do.
- **The escalated control and the control with a stream of its own behave differently by position.** Where c lies beside p only (N8_023567, N10_023567), the control reaches p and not r, u(p|r) rises, and the gain falls with the private share (Ret 0.75, 0.56, 0.34, 0.39 and 0.95, 0.87, 0.68, 0.64 at rho = 0.9, 0.8, 0.5, 0). Where c lies between p and r (N10_023457), it reaches both equally, u(p|r) does not change, and the gain stays (Ret 0.89 to 1.10) although a stream of its own on c perturbs the pair features 0.78 times as much as a split arm. A strongly driven control is thus itself a differential drive of the pair where it reaches p and r unequally.
- Unstructured noise shaped like the control perturbation is nearly harmless in N8_023567 and N10_023567 (G_noise +0.691 and +0.641), because that perturbation leaves the features of the pair almost untouched. The noise-matched comparison of the earlier studies therefore does not discriminate here; G_noise is reported without a claim.
- In N8_023567 the split arm ODDp has G = -0.048 but G_AA = +0.083: the targets that involve the private stream contribute -0.13. The pilot code is the same with G_AA; E2 flags a test result for which it is not.

**Basis of the thresholds.**

| Threshold | Value | Basis |
|---|---|---|
| rho | 0.98 | Same variance of the difference between the streams of p and r as DIFF(0.99) of the earlier study. Pilot u(p\|r) in the split arms 0.040 to 0.046 (DIFF(0.99) on the earlier pilot layout: 0.042). |
| Eligibility, V0 | G(rho1) >= 0.30; two layouts | 0.30 = 0.15 / 0.50, so that the absolute margins of C1 and C2 coincide with their relative margins at the line and are implied above it. With pilot-like retention (control 0.91, split 0.03) a layout at G(rho1) = 0.30 has an expected contrast of 0.26 against the bound of 0.15; the standard error of a contrast is 0.03 to 0.05 (per-seed s.d. 0.07 to 0.15, 8 seeds). Pilot gains: 0.43, 0.57, 0.74. |
| M1 tolerance | 0.15 | Tolerance of the earlier study. Pilot ratios deviate from 1 by at most 0.042 on the mean and 0.053 for a single seed. Input-level check; flag only. |
| M2 bound | 0.35 | About 2.7 times the largest pilot value (0.130), which occurred where c lies between p and r. With spare <= 0.35 the squared perturbation of the pair under the control is at most an eighth of that under a split arm. |
| M3 bound | 0.85 | Pilot ratios 1.11 and 1.12 where c lies beside p; "at least about as much", with the tolerance of M1. Flag only. |
| Memory class | 0.5 | Pilot ratios 0.98 (c borders a non-input site outside the pair) and 0.02 (it does not); half of the perturbation of r under ODDr separates the two cases by a wide margin on both sides. |
| C1, absolute | 0.15 | The "gain" class of all earlier studies and d_min of the earlier study. Implied by the relative part in eligible layouts. |
| C1, relative | 0.50 of G(rho1) | The test layouts are new and their gains unknown; a relative margin keeps the claim meaningful for strong and weak layouts. Pilot values 0.88 to 1.11. |
| C2 | G >= 0.15, Ret >= 0.50 | "Keeps at least half." Above every retention seen under a differential drive of the pair at this size (-0.07 to 0.09 here; 0.02 to 0.05 for DIFF in the earlier study), and at or below the lowest retention of an alike-drive arm in the earlier test (0.52). Pilot values 0.91, 1.04 and 1.13. |
| L1 | Ret <= 0.25 | Half of the C2 bound. Pilot values -0.07 to 0.09. |
| F1 | Ret(ODDc) <= 0.25, \|contrast\| <= 0.25 G(rho1) | Relative, like C1 and C2. The retention bound is that of L1; a control that fell to a quarter while the split arms fell to zero still counts as "loses the gain like the split arms". F1 and C2 exclude each other with a gap (0.25 to 0.50). |
| D0, D1 | 0.05 | The partner threshold of the earlier studies. |
| D2 | 0.015 | Threshold of the earlier study at this size; about 40% of the pilot differences (0.034 to 0.038). |
| X1 | 0.15 | As C1, absolute part. Pilot values +0.40 to +0.49. |
| X0 | G >= 0.15, Ret >= 0.50 | As C2. Pilot value 1.02 where c lies between p and r; 0.39 and 0.64 where it does not. |

**Expectations.**

- Headline (N = 9): the pilot predicts PAIR_SPECIFIC, with M1, M2, D1, D2, L1, X1 and X0 passing, F1 and K1 failing, and S1 holding in every unit.
- Scope: N9_023567 is expected to be in the memory class (site 8, as sites 8 and 9 of the pilot layout N10_023567) and eligible, so that C2m passes at N = 9. N9_012457 and N9_023457 are expected not to be in the class. At N = 11 both layouts are expected to be in the class (sites 2 and 9).
- V0 is the main uncertainty. N9_023567 extends a layout with a strong gain and is expected to be eligible. N9_012457 and N9_023457 have no parent with the same pair; their gain at rho1 is a prediction from the mechanism only (two non-input sites with an input on both sides). D0 states this prediction at zero field. The pilot layout with c between p and r had the smallest gain (+0.431, against +0.565 and +0.737); a layout between 0.15 and 0.30 would now be excluded and named.
- If N9_023567 alone is not eligible, the headline can still be PAIR_SPECIFIC but only with the flag "control reached no memory site".
- At N = 11 both layouts must be eligible; their parents have gains of +0.703 and +0.591.
- M1: q between 0.99 and 1.05 (pilot 0.99 to 1.04, the largest where c borders non-input sites).
- M3 is expected to hold in the three N = 9 layouts and in N11_134678, and to fail in N11_014679, where two non-input sites lie between c and the flank of p. The flag is then set at N = 11.
- In N11_014679 the control is two non-input sites away from the pair and is expected to change the gain least (Ret near 1, also escalated).
- X1 is expected to pass. The escalated control is expected to retain least where c is beside p only (N9_023567, N9_012457, N11_134678; pilot Ret 0.56 and 0.87) and most in N9_023457 and N11_014679 (pilot Ret 0.96 for c between p and r).
- ODDc(0) at N = 9: Ret >= 0.50 in N9_023457 (X0; pilot 1.02), with a perturbation of p and r that is nearly equal and 0.6 to 0.9 times the pair perturbation of the split arms. In N9_023567 and N9_012457 it reaches p and not r, and a lower retention than in N9_023457 is expected (pilot 0.39 and 0.64). This ordering is stated now so that a partial loss under a strongly driven control beside p is not read afterwards as evidence against the pair reading.
- The split arm with non-contiguous streams is expected to lose the gain like the contiguous one (pilot Ret -0.07 and 0.09 against -0.03 and 0.01).

## 10. Validation

In `--selftest` (run before commit; all passed):

1. Layouts: the three test layouts at N = 9 are exactly the layouts of the rule; the two at N = 11 are exactly those of the fifteen that extend an existing layout; p, r, c and the middle neighbourhood of every layout; each test layout equals its parent (or the mirror image) plus one input of c, with the same p and r; no six-input layout occurs in an earlier study; pilot layouts and seeds disjoint from the test; 29 cells, 228 + 228 jobs; ODDc(0) at N = 9 only; no primary cell in the budget drop list; the "own" columns of an arm.
2. Streams, for every test and pilot layout and rho in {0.98, 0.8, 0.5, 0}: the column of every input in every arm equals the stream of the table in section 3; the three ODD arms carry mix on two inputs and A on four; two stretches when the odd neighbourhood is at an end and three when it is in the middle; in ODDc all four flanks of p and r carry A; in a split arm both flanks of one site carry mix; variance 1/3 and correlation with A as designed; the private stream differs from those of the earlier study; at rho = 1 the production function `inputs` gives the single-input matrix exactly in every arm.
3. Estimator: equal to `capacities()` of `scripts/n11_replica2.py` on an existing feature file, both for one source and for the stream-A component of the 136-target set (difference 7e-15 each); planted targets recovered above 0.95, null targets below 0.05 each.
4. Perturbation measure and its profile on synthetic numbers.
5. Per-site inputs against an independent dense density-matrix simulation (pilot layout N8_023567, 30 steps, throwaway seed 1001; ODDp and ODDr at 0.98 with field, ODDc at 0.98 without, ODDc at 0.8 with field): max |difference| 1e-14 to 2e-14. Three negative controls each differ by 0.1 or more: the inputs of another arm, identical inputs, the field on r instead of p.
6. The simulation path reproduces two existing full-length feature files of the gate layout bit for bit (N9_02356 zero, seed 4, and single, seed 5); four existing files of H15 and F2 agree on a 25-step prefix with difference 0.
7. On synthetic numbers: grading without "pass but one"; M1, M2, M3 and the memory class on both sides of their thresholds; grading on eligible layouts only; eligibility and V0; C2m with and without units; F1 on both sides of both of its bounds; X0; every row of the decision table, and one row for each of the 128 combinations of the seven grades it uses; the flags and the wording for the cross-size cases; that the eligibility line times the relative margins equals the absolute margins; the budget rule; the list of hashed files.

In the run: gate P0, including the dense simulation of the stored files of the test layouts; stored inputs are compared with regenerated streams at every load; stage 2 and the analysis check the hashes of the stage-1 feature files; the analysis asserts that B recomputed from the files equals the committed stage-1 value and that the thresholds equal those frozen in `predictions.json`.

A dry run of all three stages with random numbers in place of new simulations was made in scratch mode (`PAIRCTRL_OUT`, `PAIRCTRL_FAKE=1`). It produced no result. The dense checks of the gate on stored files are skipped in the dry run; the function was run on stored pilot files (N = 8 and N = 10; differences 1e-14 to 6e-14).

## 11. Disclosures

- All thresholds were chosen after seeing the pilot numbers of section 9. The predictions are informed by non-test layouts, not purely a priori.
- The arms at rho = 0.98, the primary rho and the escalated rho were fixed before the pilot. Changes made on pilot evidence, before any test run:
  - A noise-matched claim of the earlier studies was removed (section 9).
  - A first draft required the all-feature perturbation of the split arms not to exceed that of the control (a one-sided use of M1) for PAIR_SPECIFIC, and described the arms as matched in overall perturbation. An internal review of the pilot files showed that this match holds only because of the odd input sites' own features. M1 was demoted to an input-level check, M3 and the memory class with C2m were added, and the wording of row 3 was changed.
  - The same review showed that only one headline layout lets the control drive a non-input site outside the pair, and that neither of the two original pilot layouts had such a site. N10_023567, until then an exploratory layout, was added to `--pilot` and re-run with it; the numbers agree with the exploratory ones.
  - Eligibility was raised from 0.15 to 0.30 and F1 was made relative, because a layout with a reference gain between 0.15 and 0.30 could fail C1 or C2 through the absolute margin alone and turn the expected pattern into NO_CONTRAST or PARTIAL.
  - ODDc(0) was added as a secondary arm at N = 9 (it had been a pilot arm), E2 was given a flag, and "not tested at N=11" was separated from "not replicated at N=11".
- The pilot was first run with a throwaway script and then repeated with `--pilot`; the numbers agree. The throwaway runs also covered, on pilot seeds: the split arms at rho = 0.995 and 0.8 on N8_023567 (Ret 0.08 and 0.12 at 0.995; -0.02 and -0.03 at 0.8), and five arms on N10_023567, which is now a pilot layout and reproduced by `--pilot`. The split arms at rho = 0.995 and 0.8 are not reproduced by `--pilot`.
- No simulation of a test layout was made before this text was committed, at any length, in any arm, with or without field, including rho1. The self-test simulates the pilot layout N8_023567 (30 steps) and re-simulates existing rho = 1 files of five-input layouts (N9_02356, H15, F2). The dry run used random numbers for every cell of a test layout and read the existing files of N9_02356 in order to exercise the gate.
- Timing was measured with random inputs at zero field on N = 9 with inputs 0 1 2 3 5 6 and on N = 11 with inputs 0 2 3 5 6 7. Neither is a test layout (the second satisfies the layout rule but has no parent). Nothing was scored.
- Known before this study: all results of the earlier studies, including the rho = 1 gains of the parents and the feature files of the gate layout. The pilot layout N8_023567 extends the pilot layout of the two earlier studies by one input.
- The two N = 11 layouts were chosen by the parent criterion and not by a property of their own; the other thirteen layouts of the rule were not looked at.

**Limits of the design**

- The control leaves the features of p and r nearly unperturbed. It tests where a differential drive must be applied to remove the gain. It is not a test of how much perturbation of the pair the gain tolerates; that was the subject of the earlier study.
- A split arm changes the drive of one site of the pair and leaves the other on A. "Driven differently" and "one site of the pair driven by a stream of its own" are the same manipulation here. The counterpart in which both sites receive the same changed drive is the alike-drive arm of the earlier study and is not repeated on these layouts.
- The third neighbourhood has no non-input site with an input on both sides. Such a site would be a further near-duplicate, and the layout would have two partners; the rule excludes this. The control is therefore a pair of adjacent inputs, not the neighbourhood of a third unit.
- Contiguity is varied only through the position of the odd neighbourhood. In N9_023457 no arm separates contiguity from the pair; that layout contributes to Q1 only. The combination "p and r driven alike, non-contiguous, with whole neighbourhoods" occurs in that layout only.
- The arms are matched at the input level only. Outside the features of the odd input sites the split arms perturb the chain more than the control (pilot: 1.3 to 2.7 times on the remaining features). The study therefore cannot say that the gain is lost under the smaller perturbation. What it compares is the location of the same input manipulation. The partial matches are M3 (fielded site) and the memory class (a non-input site outside the pair driven as strongly as r).
- The memory-class test rests on one layout at N = 9 (N9_023567, site 8, an end site) and on two at N = 11. A non-input site outside the pair that is driven differently is in every case a site next to c without an input on its far side; a differently driven site with inputs on both sides would be a further partner and is excluded by the layout rule.
- In a split arm both flank inputs of the site carry the same stream, also when the streams are non-contiguous. The mixing of streams within a neighbourhood (the SPL arms of the earlier study) is not repeated.
- In some layouts a split arm also perturbs non-input sites outside the pair (pilot N10_023457, ODDp: sites 8 and 9). The split arms alone do not separate the pair from such sites; the control arms do.
- The control at a large private share drives the pair differently through the chain where it reaches p and r unequally (pilot). X1 is therefore a statement about a ten times larger drive away from the pair, not about a perturbation that leaves the pair alike.
- The layouts are new. A layout without a gain at rho1 is excluded from the claims by the eligibility rule; the code then rests on fewer layouts, which is flagged.
- The target set has 136 members in the ODD arms and 36 at rho1. Ret compares across these sets; the 100 added targets carry a clipping floor that cancels in G.
- Small sample: three layouts at N = 9 and two at N = 11, eight seeds each. Seeds vary only the streams. The dense check of the gate covers only two arms per layout at N = 11 (ODDc and ODDp; ODDr is not dense-checked there, but shares the simulation path, and the stored inputs are compared with the regenerated streams at every load).
- Capacity of degree 3 and above is not measured; the change of degree-1 capacity is reported.
- Scope: one parameter point (Delta = 0.5, J = tau = theta = 1, T = 2000), field 0.1, one size of the differential drive (2% private variance on one neighbourhood), delays 1-8, noiseless readout.

## 12. Commands

```
export PYTHONPATH=src
python scripts/pair_control_prereg.py --selftest
python scripts/pair_control_prereg.py --list
python scripts/pair_control_prereg.py --stage1 --workers 4     # then commit predictions.json and run.log
python scripts/pair_control_prereg.py --stage2 --workers 4
python scripts/pair_control_prereg.py --analyse --workers 4    # writes evaluation.json
```

Feature files are written to `results/pair_control_prereg/features/` (not tracked). The directory must be empty when stage 1 starts. The calibration of section 9 is reproduced by `--pilot` with `PAIRCTRL_OUT` set to a scratch directory.
