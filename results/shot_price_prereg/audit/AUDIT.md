# Independent audit of the registered shot-price study

Scope: `results/shot_price_prereg` (registration, main run, bound stage and generality systems) and
`results/shot_price_additions` (exploratory additions) of the repository `quantum-reservoir-xxz`, at commit `110ea06`.
The repository was read only. REPO = repository root, CACHE = the directory with the cached feature files
(`*.npz`, 337 files) of the registered runs. All scripts named below are in this folder; their outputs are in `out/`.

Aim: to refute the reported verdicts. Result in one line: **no reported verdict is overturned; one reported FAIL has a
different cause than the README leaves open, one reported PASS rests on a skip rule that is not in the text of the
registration, and three statements are stronger than the evidence.**

Runs used at most two single-threaded processes.

## 1. Discrepancies, by severity

No discrepancy changes a study-level verdict of the main run (N = 9, 11).

### Medium

**D1. Circuit with inputs (0,2,5,7): the two failing H2-total cells are rounding of the double-precision predictor.**
The verdict stays FAIL as registered (rule A2 recomputes only U and g). The cause is settled numerically
(`circuit_mp.py`, `circuit_cause.py`, `out/circuit_cause.txt`):

- Both failing cells are lambda = 0.003, S = 1.11e9, one per seed, where U = 1.71e-11 and 1.76e-11.
- U, g, Phi and Psi were recomputed from the cached arrays in 256-bit arithmetic. U and g agree with the stored
  70-digit values to 12 digits in the 66 scored cells. With the 256-bit predictor the errors in the two cells are
  5.3e-6 and 5.1e-6 (H2) and 3.0e-6 (H1), against 1.97e-2 and 2.45e-2 with the stored double-precision Psi.
- Over all 66 registered cells with the 256-bit predictor: H1 total worst 2.2e-4, H2 total worst 1.15e-3, no failing cell.
- The double-precision error grows with S as rounding does (seed 1, lambda = 0.003: 5e-6 up to S = 1e7, 1.2e-4 at 1e8,
  2.4e-2 at 1.1e9), while the 256-bit error stays at 5.1e-6. A second, algebraically equivalent double-precision
  implementation of Phi and Psi (`audit_lib.py`) gives other wrong values in the same two cells (2.7e-2 and 7.0e-2).
- Derivative step. N = 8, seed 1, steps h = 0.003, 0.01, 0.03 (the run at -h is the mirror image of +h; check at
  h = 0.003: relative difference 1.5e-8): worst H2 error over all cells with lambda <= 0.03 is 1.1e-3, 1.3e-3, 2.1e-3;
  at the failing cell 5.1e-6, 2.5e-5, 2.0e-4. N = 6 debug size, inputs (0,2,3,5), independent simulation, h = 0.001,
  0.003, 0.01: 256-bit worst H2 at lambda = 0.003 is 2.2e-5, 2.9e-5, 1.1e-4; the double-precision predictor against
  the 256-bit exact side gives 0.7e-2, 1.9e-2, 2.0e-2 there. The step error is smooth, grows with h, and is 50 to 2000 times
  below the threshold at the failing cell.
- Conclusion: not a failure of the second-order formula and not a finite-difference error. The sentence of the README
  "its own rounding is not excluded" can be replaced by "the failure is rounding of the predictor".

**D2. The H1-total PASS of the same layout depends on a skip that the text of the registration does not contain.**
`score.py` skips total cells with U <= 1e-9 (`U_FLOOR["total"]`). Section 5 of the registration registers a skip only
for degree-2 cells with U < 1e-5. The frozen script, whose hash is registered, contains the floor, and amendment A2
refers to "the skip rules of score.py"; the text and the code therefore differ. Effect:

- Main study: none. No total cell is skipped (99 of 99, 66 of 66 cells scored).
- Circuit (0,2,5,7), 70-digit evaluation: 6 of 66 total cells are skipped. One of them (seed 1, lambda = 0.003,
  S = 1.11e9) has |Phi - U| / U = 1.10 % with the stored predictor, above the 1 % threshold. Scored by the text,
  H1 total is FAIL in 1 of 66 cells; scored by the code it is PASS (60 cells, worst 3.0e-4). The cause is the
  rounding of D1 (256-bit predictor: 66 of 66 pass).
- The README table gives "PASS / PASS" for H1 without the number of skipped cells. H1 degree 2 of this layout is
  scored on 8 of 66 cells (58 skipped by the registered floor).

**D3. A third of the H1/H2 cells cannot fail for the reason the predictions are about.**
The response objects are central differences at h = 0.003, and lambda = 0.003 is on the grid. Then
F0 + h F1 + h^2 F2/2 = F(h) identically (same for the noise covariance): at lambda = h the predictors are built from
the features of the cell they predict. These cells test only the truncation of the capacity functional.
They are 13 of 33 cells per seed (39 of 99 per system; 26 of 66 in the generality systems).
`lambda_breakdown.py`: worst H1/H2 error at lambda = 0.003 is 3e-7 to 7e-5; at lambda = 0.03 it is 2e-4 to 3.6e-3.
All worst values of the verdict table come from lambda = 0.03, so no verdict changes; the cell counts ("99 cells")
overstate the number of independent tests, which is 60 per system.

### Low

**D4. The summary of the main run does not say what the excluded systems did.** (0,1,2,8,9,10) at N = 11 fails P4 total
(5 of 6 cells, worst 75 %), P4 degree 2 (4 of 6, 69 %) and the descriptive P1 (worst 676 %). (0,1,7,8) at N = 9 passes
every row. Exclusion follows the registered admission rule (distance 4.9e-5 and 5.4e-5 against 1e-8) and the numbers
are in `main/verdict.txt`, but the README reports only "not admitted".

**D5. Order of registration and runs: correct, with small margins and local evidence only.**
Registration commit `91bc2f5` 15:58:02, first N >= 9 command 15:58:46 (run log; the run script was written 15:58:19).
Amendment commit `840e74b` 23:54:42, bound stage started 23:54:45. Margins 44 s and 3 s. Evidence: commit times of
the local clock, time-of-day lines of the run logs (no date), file times in the working area. Nothing is anchored
outside the machine. The README dates the second stage 2026-12-23; it started at 23:54:45 on 2026-12-22 and ended
at 00:06:39.

**D6. Additions: "declared before the runs" is not shown by the history.** Protocol, code and results are one commit
(`8395979`). The order rests on `results/protocol_sha256.txt` (hash correct, time 23:41:32, written by the author) and
on file times: first training output 23:43:45, all later. The analysis script that implements the criteria was last
changed at 23:48:26, after the five tau = 3 training files existed (23:43 to 23:47). The criteria themselves are in
the hashed protocol, and the work is labelled exploratory.

**D7. E4 passes with little room, and E4b can hardly fail.** Stored runs: worst deviation over tolerance 0.50, 0.66,
0.74, 0.76, always in the cell lambda = 0.01, S = 1e5, where the trained gain is below the population gain by 0.015 to
0.023 (tolerance 0.03). An independent replication with other shot draws (N = 7, seed 1; `trained_check.py`) gives 0.89
in that cell (trained 0.120, population 0.147). The deficit is systematic. E4b: threshold 0.20; population gains of the
two cells are 0.0016 to 0.017, trained values at most 0.0165.

**D8. Additions, threshold table.** The "95 % bootstrap over seeds" resamples 5 seeds; the level is nominal. The
prediction lies outside the interval in all four regression cells that have a threshold (for `full`, lambda = 0.1,
also when the prediction is read on the same coarse grid: 4.8e4 against 3.1e4 to 4.4e4). Trained thresholds are
early by 10 to 24 % in the scored cells (34 % for `full`, lambda = 0.3, not scored), well inside the factor 2 of the
criterion; the text says "a little early".

**D9. Smaller points, no effect on any number.**
- Rank rule: the code counts eigenvalues of the Gram matrix above 1e-12 of the largest (singular values above 1e-6);
  K3 says singular values above 1e-12. The 19th and 20th (23rd and 24th) singular values are 1.4e-3 to 1.4e-2 and
  1e-15 to 3e-15 of the largest, so every cut between gives the same rank.
- H4 degree 2: `score.py` uses the first-order formula without the noise cross block in the scale max(|g|, 0.05 Phi),
  because the degree-2 Phi is not computed for the single field. With Phi the worst values are the same to 4 digits.
- The registered scale replaces |g| in no H2-total cell of the admitted systems (`scale_rule.py`; g < 0 in 24 of 99
  cells of each edge-input layout).
- Double-precision g and U of the main study differ between two implementations by up to 2.6e-7 (S = 1.1e9); the
  relative errors of the rows agree to 4 digits.
- Worth comparison of the additions: the alternative "full readout at the copies of xz" uses 201, 2001, 20001, 200001
  copies against 200, 2000, ... (rounding of 2S/3); this favours the alternative by at most 0.5 % of the copies.
  Alternatives (b) and (c) of the protocol are evaluated for the `full` readout only. Best field and best alternative
  are both selected on test means. None of this can turn the negative outcome.
- The bound stage ran while exploratory jobs were running (file times), not alone as Section 9.6 says; the rule is
  about memory.
- TFIM: H1 and H2 pass on a feature set of zero-field rank 4 and rank 6 and 12 at lambda = 0.1 (27 possible).

## 2. Confirmations

### 2.1 History and hashes

| Check | Result |
|---|---|
| Files at `91bc2f5` against Section 11 | `shot_price.py` 067f0b2c, `shot_price_study.py` 256d48f2, `test_shot_price.py` 02acfc9d, `score.py` 52b62dfc: all equal |
| Same files at `ce3940d` (main results) | unchanged |
| Files at `840e74b` and at `110ea06` against A6 | all nine hashes equal; `score.py` still 52b62dfc |
| Changes of hashes | study script 256d48f2 -> 7e251b17, library 067f0b2c -> 7f73033b, test file 02acfc9d -> 7aa8a3d0: declared in A6. `test_score_exact.py` differs from the report of the additions (197b1f9c -> c6cf5703): declared ("import path adapted") |
| Registration text between `91bc2f5` and `840e74b` | lines added only (Section 14), none removed or changed |
| Cache hashes | 265 + 72 = 337 files, all equal to `main/cache_sha256.txt` and `ext/cache_sha256.txt` |
| Result files in the repository against the run directory | 82 result files and both run logs identical |
| Order of stages, one scoring run after all stages | as registered (run script and log); wall time 73 min against the cap of 8 h |
| Seeds, layouts, lambda, S | as registered: 65 (N = 9) and 52 (N = 11, generality) rows per opposite file, twice as many for the single field |
| Theory file | sha256 8c93611e... as quoted in the README |

### 2.2 Independent scorer (`audit_lib.py`, `rescore.py`)

Written from Sections 2, 3 and 5 of the registration; no code of the package or of `score.py` is imported. Phi is the
unlocking term of the first-order model evaluated by a Schur complement in unwhitened coordinates; kappa comes from a
second-order series of the even-block capacity; the naive law from the generalised eigenvalues of the odd response.
All 29 system-seeds were recomputed from the cache (6 systems of the main run, 6 generality systems), all cells.

- Cells per seed: H1/H2 33, H3 7, H4 20, P3 3, P4 3, as registered. Skipped degree-2 H1 cells: 0, 18, 24 (N = 9) and
  0, 18, 46 (N = 11, the last with 2 seeds), equal to `verdict.txt`.
- Stored against recomputed values, largest difference over all cells of the admitted main systems: g and U 2.6e-7
  absolute (S = 1.1e9, rounding), Phi and Psi 1.6e-8, first-order formula 5e-12, naive law 2e-12, degree-2 Psi 1.1e-10.
- Every row of `main/verdict.txt` is reproduced in cells, failing cells and worst value (4 digits), from the
  recomputed values and from the stored JSON values with own verdict rules. Examples: H1 total worst 1.132e-3 (A9),
  2.225e-4 (B9), 1.110e-3 (A11), 2.361e-4 (B11); H2 degree 2 worst 3.582e-3, 9.867e-4, 3.561e-3, 1.326e-3; H3 degree 2
  worst 4.08e-2 (A9); H4 worst 1.05e-2 (A11 degree 2); P3 smallest 6.78 (A9), 6.90 (A11); P4 degree 2 of B11: 3 of 9
  cells, worst 4.28e-2 (FAIL); P1 descriptive 14.55 % (B9), 20.79 % (B11).
- Ranks: 19 and 35 (N = 9), 23 and 43 (N = 11) in every seed. K2: odd features <= 1.8e-14, cross block <= 2.7e-15.
  K4: 1.7e-13 to 4.1e-13. K8: smallest U 5.6e-7 in the admitted systems.
- Generality systems, double precision: all rows of `verdict_E5.txt` reproduced for TFIM, random-bond XXZ and the
  circuit (1,3,4,6), e.g. P3 1.572 (TFIM (1,3,5), 6 of 6 failing), rank 4 for TFIM, 15 and 16 otherwise.
  The circuit (0,2,5,7) is rounding-limited in double precision, as reported (two double implementations disagree).
- K6 from the stored rows of the bound stage: 0 violations in 9 rows per layout; largest capacity over bound 0.86
  (total), 0.999 (zero field), 0.76 (odd block), 0.91 (per target) for (1,3,5,7).

### 2.3 Independent physics (`dm_sim.py`, `physics_check.py`, `esp_check.py`)

Density-matrix simulation with matrix exponentials and partial-trace reset, written from the registration.

| System | Steps | Features, max difference | Mean shot covariance, max difference |
|---|---|---|---|
| XXZ N = 9, (1,3,5,7), seed 0, lambda = 0.03 | 4000 | 8.1e-15 | 1.6e-15 |
| XXZ N = 9, (0,1,7,8), seed 0, lambda = 0 | 600 | 9.6e-15 | not compared |
| random-bond XXZ N = 7, (1,3,5), seed 0, lambda = 0.03 | 4000 | 2.8e-15 | 7.8e-16 |
| random-bond XXZ N = 7, (0,2,4,6), seed 1, lambda = 0 | 4000 | 2.8e-15 | 7.8e-16 |
| TFIM N = 7, (1,3,5), seed 0, lambda = 0.1 | 4000 | 3.0e-15 | 1.4e-15 |
| TFIM N = 7, (0,2,4,6), seed 1, lambda = 0 | 4000 | 3.6e-15 | 2.4e-15 |
| circuit N = 8, (0,2,5,7), seed 0, lambda = 0.003 | 4000 | 7.2e-15 | 3.2e-15 |
| circuit N = 8, (1,3,4,6), seed 1, lambda = 0.1 | 4000 | 4.5e-15 | 1.9e-15 |

The registered random draws (bonds, gates, order, symmetrisation) are therefore implemented as written.
Shot covariance by sampling (400 shots per setting and history, 4000 histories, unbiased sample covariance): all
entries within 3.6 standard errors of the cached matrix in six systems (267 to 451 entries each; rms 0.80 to 0.87);
variance of the Z and ZZ estimators over V/S between 0.96 and 1.05; blocks between settings are exactly zero.
Echo-state distance at 300 steps with another random initial state: 1.6e-15 for (1,3,5,7) and 5.0e-5 for (0,1,7,8)
at N = 9 (stored 2.7e-14 and 5.4e-5).

### 2.4 Trained readout (E4)

- From the stored rows: 7 of 9 informative cells in each of the four runs, no failing cell, worst 0.50, 0.66, 0.74,
  0.76 of the tolerance; trained gain at lambda = 0.01, S <= 1e4 between -0.005 and 0.0165 (limit 0.20).
- Code: the ridge is chosen per target on the last quarter of the training steps, refitted on all 16000, scored on the
  16000 later steps; test steps are not used for the choice. Zero field and field use the same inputs and independent
  shots. The population gain is the cross-fitted value on the same 32000 histories.
- Replication, N = 7, (1,3,5), seed 1 (`trained_check.py`): own simulation of 32300 steps reproduces the nine
  population values and gains to 8e-13; own shots and own ridge give trained gains within the scatter of the stored
  ones (e.g. 0.634 +- 0.011 against 0.637 at lambda = 0.1, S = 1e4); 7 informative cells, none failing, worst 0.89,
  no forbidden recovery.

### 2.5 Additions, feature map (`additions_check.py`)

Recomputed from the stored training files (tau = 3: 5 data seeds, 3 draws; tau = 1: 3 seeds):

- L: largest test R^2 of `xz` at zero field over 105 fits 8.6e-6.
- H1: predicted and trained thresholds 4.78e4 and 3.62e4 (`full`, 0.1), 7.07e3 and 6.25e3 (`xz`, 0.03), 636 and 573
  (`xz`, 0.1): ratios 0.76, 0.88, 0.90. `full`, 0.03: no predicted threshold, largest trained gain 0.029 (< 0.07).
  Own bootstrap intervals agree with the stored ones to 4 %. Read on the coarse grid the `xz` ratios are 0.98 and 1.01.
- H2 worst 0.0039. H3 factor 75 (against the predicted threshold; 57 against the trained one at lambda = 0.1).
- H4: ratios 0.95 and 0.98; worst accuracy error 0.0015.
- W: 28 comparisons (2 scores x 2 readouts x 7 shot numbers), none above 0.02; largest 0.0064 +- 0.0009 in R^2
  (n = 3e5) and 0.0054 in accuracy. Table of the report reproduced (0.443, 0.496, 0.550 at n = 3e2, ...). Copies of
  the compared configurations are equal except as in D9. XX and YY are computed from the same X and Y shots as the
  single-site values.
- Replication: own first-order prediction on the 50000 points of the protocol agrees with the stored Phi to 3e-14
  and with the stored exact gain to 1e-13 (28 cells); own shots and ridge for data seed 0 reproduce the test R^2 within
  2 standard deviations in 9 cells (e.g. 0.7965 against 0.7964 at lambda = 1, S = 1e5).
- Additions 1 and 3 from the stored summary: Spearman 0.54 (6 layouts) and 0.79 (10 layouts); 13 of 453 target cells
  below one half, smallest 0.36. Not recomputed from simulations.

## 3. Statements that go further than the evidence

1. README, table of the generality systems: "PASS / PASS" for H1 of the circuit (0,2,5,7) (D2).
2. README, "pass in every admitted system" with 99 cells per row: correct, but 39 of the 99 are lambda = h cells (D3).
3. README, main run: the excluded N = 11 layout fails P4 total at 75 %; not stated (D4).
4. RESULTS, "Criteria were fixed ... before the runs": supported by file times only (D6); "95 % bootstrap" from 5
   seeds (D8).

Everything else that was checked in README and RESULTS agrees with the files, including the numbers 14.6 %, 20.8 %,
4.3 %, 1.57, 2.4 %, 5e-5 and the negative outcomes of the additions.

## 4. Not checked

- N = 11 simulations (only the scoring from the cache). The N = 11 features were not simulated independently.
- The bound stage beyond the inequalities of its stored rows; the stage u1 beyond its stored flag (`ok`: true).
- Degree-2 quantities of the circuit (0,2,5,7) in 256-bit arithmetic (total only).
- Unit tests (K1, K5, K7) were not run: running them writes into the repository.
- That `score.py` was run once and that no result was opened before it: not verifiable.
- Additions 1 and 3 beyond their stored summaries.

## 5. Files

| Script | Purpose | Output |
|---|---|---|
| `audit_lib.py`, `rescore.py` | independent scorer, all cells and verdict rows | `out/rescore_main.txt`, `out/rescore_e5.txt` (+ json) |
| `lambda_breakdown.py`, `scale_rule.py` | errors per lambda; use of the scale rule | `out/lambda_breakdown.txt`, `out/scale_rule.txt` |
| `dm_sim.py`, `physics_check.py`, `esp_check.py` | independent simulation, sampling of the shot covariance, admission | `out/physics_*.json`, `out/esp_check.txt` |
| `circuit_mp.py`, `sim_circuit_n6.py`, `circuit_cause.py` | 256-bit U, g, Phi, Psi; step dependence (needs `gmpy2`) | `out/mp_*.json`, `out/circuit_cause.txt` |
| `trained_check.py` | replication of one trained-readout run | `out/trained_check_N7_s1.txt` |
| `additions_check.py` | criteria and replication of the feature-map task | `out/additions_check.txt` |

Commands (single thread): `python rescore.py CACHE REPO/results/shot_price_prereg/main out/rescore_main.json 9:1-3-5-7:0,1,2: ...`;
`python physics_check.py CACHE xxz 9 1-3-5-7 0 0.03 4000 sample`;
`python circuit_mp.py CACHE N8_0-2-5-7_s1_T4000_f0_brickwork 8 0.003 0.003,0.01,0.03,0.1 out/mp_circ0257_s1_h0.003.json`;
`python circuit_cause.py REPO/results/shot_price_prereg/ext CACHE`;
`python trained_check.py 1 REPO/results/shot_price_prereg/main/trained_N7_1-3-5_s1_T4000_f0_ntr16000_opposite.json out/trained_check_N7_s1.json`;
`python additions_check.py REPO/results/shot_price_additions/results out/additions_check.json replicate`.
