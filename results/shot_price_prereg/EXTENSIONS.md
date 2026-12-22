# Additions for the bound stage and the generality systems (registration Section 11, items 1 to 3)

EXT = the folder of this file, a copy of the package repository. WORKDIR = the folder with the registration. The original repository was not changed. Nothing was run at N = 7 or 8 for the generality models, or at N >= 9. One bound-stage timing used the xxz chain at N = 7 with 50 histories.

## 1. Points that need a decision before the E5 run

All four come from debug runs at N = 5 and 6, which are now seen data. No parameter was changed because of them.

1. **E5-CIRC, inputs (0,2,5,7): the prediction is degenerate by construction.** The field acts only as Z rotations on sites 0 and 7. In this layout both sites are reset before every step, so the rotation is erased and never enters the memory. It only turns X into Y on the two edge qubits, so the odd response lies in the span of the resolvable even features. The noiseless unlocking term is zero at every lambda, and the rank stays 2N = 16 at lambda = 0.1. What remains is a shot-noise effect.
   COMPUTED at N = 6, inputs (0,2,3,5), seed 0: U is at most about 6e-5 at lambda = 0.03. At large S it falls below round-off.
   - H1 total fails 4 of 30 cells (worst 29%); H2 total fails 8 of 33.
   - U reaches -1.8e-9 for S <= 1e8 and -4.9e-8 at S = 1.1e9. **That breaks K8 (U > -1e-9), whose registered consequence is to stop the study.** The cause is round-off, not a defect.
   - At small S, predictor and exact value agree to three digits or better.
   Expect the same at N = 8. The other layout, inputs (1,4) at N = 6, passes every registered row.
2. **E5-TFIM: E1a fails at N = 5 in both layouts.** The zero-field rank is 2 for (1,3) and 4 for (0,2,4), not 11. After the washout only Y and Z of the input sites vary. The rank is also 2 and 4 at g = 0.5. An independent density-matrix simulation agrees with the code to 1e-14, so this is a property of the model. The likely reason is the free-fermion structure (CONJECTURED, not derived). Expect a failure at N = 7.
3. **E5-TFIM: P3 fails at N = 5 for (1,3)**: naive/U = 1.16 against the threshold 3. For (0,2,4) it is 5.2 (pass). H1 and H2 pass in both layouts. The echo-state admission passes with g = 1.
4. **The frozen score.py reads the wrong echo-state file when several models share OUT.** Its look-up pattern has no model name and takes the first match. At N = 5 the pattern matches the tfim, tfim-g0.5 and randxxz files alike. The wrapper score_e5.py corrects this; use it for E5.

The rank rule of score.py needs **no** correction: want0 is already 2N+1 for N odd and 2N for N even. Only a descriptive print line shows "2N+1 = 17" at N = 8.

## 2. What changed

- src/qrc_xxz/step_models.py (new): dense propagator with the block-propagator interface; the models tfim, randxxz, brickwork; site-resolved z field, transverse field, edge rotations.
- src/qrc_xxz/shot_price.py: ShotReservoir takes model, tfim_g, fields_x. The xxz chain without a transverse field keeps its old propagator. New functions: truncated refined_bound(n_features), Q metric of the odd sector (theory eq. 5.2), varsigma_i, shared_shot_bound (Theorem 5.9(d)), F_y and C_y per target, SLD vectors from the low-rank state factors.
- scripts/shot_price_study.py: --model, --tfim-g, --encode-axis, field kind "transverse", stage u1, new bound stage.
  - The model tag follows the field site in file names: grid_N7_1-3-5_s0_T4000_f0_tfim_opposite.json; with g = 0.5 the tag is tfim-g0.5.
  - Configuration and cache of the default model are unchanged. For other models the configuration has "model", and the cache stores the model name and its numbers and refuses a mismatch.
  - Non-default models and encoding axis z need --confirmatory from N = 7 on.
- score_e5.py (new): imports the registered score.py (hash checked) and calls its main. It replaces the admission look-up only and adds a closing table with the registered E5 rows (E1a, H1, H2, P3).

Bound stage, new fields per row: bound_total_truncated (p = 4N-1), bound_zero_truncated (2N+1), bound_odd_truncated (Q metric, p_o = 2N-2), bound_unlock_shared with T1 and T2, targets_zero / targets / targets_odd (C_y per target and the largest C_y/f_n(F_y)). In meta: spectra, varsigma_i, chi2_odd over its first-order value, and "violations" (counts for K6; all must be 0). F_y is stored per lambda.

## 3. Checks

- Full test suite: 83 passed.
- Rule for additions: fresh N = 5 grid, layouts (1,3) and (0,2,4), seeds 0 and 1, both signs. All 16 score.py lines of each system are identical to pilot_score.txt, including the echo-state value. Beyond the rule, every stored number is bitwise equal to the pilot files (except the wall time). Script check/run_check.sh, log check/final/log.txt.
- score_e5.py on the same xxz output prints the score.py text plus the closing table header, nothing else.
- Models against an independent density-matrix simulation at lambda = 0.3: differences below 2e-14 (check/independent_channel.py).
- Bound stage at N = 5, T = 4000, both layouts: old columns agree with the pilot to 1.1e-10 relative; zero violations. Truncated total bound at S = 1e2, lambda = 0.003: 16.2270 for (0,2,4), equal to the value of the numerics check.
- Copy accounting: the largest C_y/f_n(F_y) at S = 1 is 0.46 with n = 3S and 1.27 with n = S. The test asserts both, so it fails if the code used n = S.
- E5-U1 at N = 5, inputs (1,3), T = 1500: zero-field Z and ZZ change by 1.4e-14 at most under the shift. The charge +-1 law of the response holds to 5e-7 relative, while the assumption of invariance fails by 0.89 to 2.0.

Unit tests of Section 11: xxz path agreement, mirror covariance of the step unitary, zero odd features at zero field, truncated sum, shared-shot bound, copy accounting. Also: gate order and registered random draws, Q metric as variational maximum, file names, cache refusal, size guard.

## 4. Commands

Copy the changed and new files into REPO only **after** the main run and its scoring have finished, copy score_e5.py to WORKDIR/final, append the hashes to the registration, then:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=REPO/src
    cd REPO
    python -m pytest -q
    S="python scripts/shot_price_study.py OUT --confirmatory"

    # bound stage, one process at a time
    B="--stage sld --kinds opposite --T 1000 --lams 0.01,0.03,0.1 --shots 1e2,1e4,1e6"
    $S $B --n-sites 9 --layout 1,3,5,7
    $S $B --n-sites 9 --layout 0,2,4,6,8

    # E5: echo-state stage first
    $S --stage esp --kinds opposite --model tfim      --n-sites 7 --layout 1,3,5 --layout 0,2,4,6
    $S --stage esp --kinds opposite --model randxxz   --n-sites 7 --layout 1,3,5 --layout 0,2,4,6
    $S --stage esp --kinds opposite --model brickwork --n-sites 8 --layout 1,3,4,6 --layout 0,2,5,7
    # E5 grid
    G="--stage grid --kinds opposite --seeds 0,1 --lams 0.003,0.01,0.03,0.1"
    $S $G --model tfim      --n-sites 7 --layout 1,3,5 --layout 0,2,4,6 &
    $S $G --model randxxz   --n-sites 7 --layout 1,3,5 --layout 0,2,4,6 &
    $S $G --model brickwork --n-sites 8 --layout 1,3,4,6 --layout 0,2,5,7 &
    wait
    # E5-U1 (code check; sets encoding axis z, theta = pi and the field lambda X itself)
    $S --stage u1 --n-sites 7 --layout 1,3,5
    python WORKDIR/final/score_e5.py WORKDIR/final/score.py OUT REPO --sizes 7,8 --json OUT/verdict_E5.json | tee OUT/verdict_E5.txt

If tfim with g = 1 is not admitted, repeat its esp and grid commands with --tfim-g 0.5. Differences from Section 12 of the registration: the u1 command is new, and score_e5.py replaces score.py in the last line.

## 5. Time and memory

Measured with four other jobs running: bound stage N = 5, T = 1000: 7 s, 189 MB; N = 7, T = 50: 2.0 s, 176 MB. At dimension 512 with random matrices: 7 to 19 ms per history and kernel, about 6 s per kernel product at T = 1000.

Estimate for N = 9, T = 1000 (not measured): 4 to 8 minutes per layout, against 60 core-minutes budgeted for both. Peak memory about 3 GB: one 2.1 GB buffer reused for all kernels, plus at most two runs of state factors at about 0.35 GB each. T = 4000 would need 8.4 GB.

E5 grid at N = 5 and 6: 7 to 20 s per layout and seed. Estimate at N = 7 and 8: about 1 minute each, so under 10 minutes for all of E5. E5-U1 at N = 7 needs 25 simulations, a few minutes.

## 6. Ambiguities in Section 7 and how they were resolved

| Item | Choice | Reason |
|---|---|---|
| Operators in E5-TFIM | Pauli matrices | Written with Z, X; the circuit line needs Z = Pauli to match lambda S^z / 2 |
| Bond term of E5-RAND | J_j (S^x S^x + S^y S^y + Delta_j S^z S^z), so the ZZ coupling is J_j Delta_j | Convention of the package Hamiltonian |
| GUE draw | normal 4x4 real part, then normal 4x4 imaginary part; H = (M + M^dagger)/2; divided by its operator norm | Order was not specified |
| Centre gate | H_3 is normalised, then symmetrised, not renormalised (norm <= 1) | Literal reading |
| Edge rotation "after each step" | last operation of the step, before the readout | After the readout it would have no effect at all with inputs on sites 0 and 7 |
| Sign of the rotation | exp(-i lambda Z/4) on site 0, exp(+i lambda Z/4) on site 7 | Equals the "opposite" field |
| "Transverse field lambda X" in E5-U1 | Pauli X, added to H | As above |
| N = 6 debug circuit | bonds 0, 1 and centre bond 2 drawn in this order | Section 7 fixes N = 8 only |
| Fallback g = 0.5 | **Open:** Section 7 does not say whether one failing layout switches both. Suggested: both. | Decide before the echo-state stage is read |
| Rows scored for E5 | E1a, H1, H2, P3; the rank at lambda = 0.1 is descriptive | Section 7 names E1a only |

U1 stage: the response is extrapolated from steps h and h/2. With the plain central difference the charge +-3 part leaves a residual of 6.5e-4 at N = 5.

## 7. Two numbers to correct in the theory file

- Remark 5.3: the truncated value 16.2 belongs to N = 5, inputs (0,2,4). The 35.1 and 7.85 quoted next to it are for (1,3), where the truncated value is 16.93.
- Section 5.6: T2 = 8e-4 (N = 5, (1,3), lambda = 0.03) uses the older constant 1 instead of 1/4. With the constant of Theorem 5.9(d) it is 2.0e-4.

## 8. Hashes (sha256)

    7f73033b4dbadf45231525d0be825eb0c2e70ff4a297c7f436066b12f67b14d3  src/qrc_xxz/shot_price.py
    e25e41e61233741a9df965aa7fe0a23a3cd3c686414059db4616197a60f6b469  src/qrc_xxz/step_models.py
    5d95ce921c8b265a3a518fbb2db52bb01b4daff9e2d80982c3fa6e8eb92ad544  scripts/shot_price_study.py
    7aa8a3d013f21b556740ae8f9f42df17d5c72aac9888c1803a58942cba3fc170  tests/test_shot_price.py
    9a366385efa82f39a54a6f33651ca73fd720c9e93bda6d12623dd28b4903166d  tests/test_step_models.py
    4dda8fe47e567c44c713ee44583538dffa24cea2a32837e78c96387ab43231b2  tests/test_shot_price_study.py
    a5aa2f18da9e5ab9c0a1844eed639aafbe236d6aeb495504c1b627ac37aa0b3a  score_e5.py

Unchanged: score.py 52b62dfc... (registered). Files of the package not listed here are identical to the original.

## 9. Review of 2026-12-22 (second pass): result, changes, final hashes

This section supersedes the test count of Section 3, the last command of Section 4 and the hashes of Section 8. Nothing was run at the registered sizes (N = 7 tfim, randxxz, u1; N = 8 circuit; N = 9 bound stage). The original repository was not changed.

**Verdict: READY** for the bound stage (N = 9, T = 1000) and for E5, on condition that the amendment below is appended to the registration, with these hashes, before the first of these commands.

### 9.1 Defects found and fixed after the hashes of Section 8

1. scripts/shot_price_study.py: with the field kind "transverse" the zero-field run used the dense propagator, while every other kind uses the block propagator. The cache file `..._zero.npz` is shared by all kinds of a layout and seed, so its content depended on which kind ran first (differences at round-off level; the main study and E5 do not use this kind, the stage u1 does not use the cache). Now every kind makes the zero-field run with the same propagator; test `test_zero_field_cache_does_not_depend_on_the_field_kind`.
2. score_e5.py: the code checks K2, K4 and K8 that the registration reads from the grid files were not printed for the generality systems. A closing block now prints them per system (largest odd feature and noise cross block at zero field, rms first-order even response, smallest total U and the number of cells at or below -1e-9). No verdict of the frozen score.py changes.
3. New, score_e5_exact.py: the exact side (U and g, total and degree 2) of one system recomputed from the cached features and shot covariances with 70 decimal digits, then scored by the frozen `score.score` next to the double-precision values. Needed for Section 1, item 1: in the circuit with reset edge qubits the registered relative errors and the sign of U measure rounding. Thresholds, cells and skip rules are those of score.py; the predictors are not recomputed. Tests in tests/test_score_exact.py.

No defect was found in src/qrc_xxz/shot_price.py or src/qrc_xxz/step_models.py; both are unchanged since Section 8.

### 9.2 What was checked (all COMPUTED at N <= 6)

- Parameters against Section 7 of the registration, read line by line: TFIM with Pauli matrices, g = 1, tau = 1; random bonds for j < (N-1)/2 mirrored, generator 20261223, order xi_0, eta_0, xi_1, eta_1, ...; circuit layers (0,1),(2,3),(4,5),(6,7) then (1,2),(3,4),(5,6), generator 20261224, bonds 0, 1, 2, centre, swap conjugates on bond 6-j, symmetrised centre generator; rotation exp(-i lambda Z/4) on site 0 and exp(+i lambda Z/4) on site 7 (opposite field lambda/2 times S^z); order within a step: reset, gates, rotation, readout.
- check/independent_models.py (second implementation with density matrices, partial-trace reset and draws one by one): bonds equal to 0.0; circuit generators to 6e-16 (N = 6 and 8, generators only); step unitaries to 7e-15; mirror covariance P U(lambda) P = U(-lambda) to 6e-16; features to 2e-14 and mean shot covariance to 2e-14 for xxz, tfim, randxxz (N = 5) and the circuit (N = 6), both layouts, lambda = 0, +0.3, -0.3.
- check/bound_brute_force.py (N = 4, T = 200, inputs (0,3) and (1,2), mean state of rank 12 of 16): every stored quantity of the bound stage recomputed from an explicit operator basis and pseudo-inverses: chi^2, spectra, Q-metric spectrum of the odd sector (theory eq. 5.2), varsigma_i, T1, T2, the shared-shot bound, truncated sums, F_y and C_y per target. 77 of 77 comparisons agree to 1e-6 in each layout. Largest capacity over bound: per target 0.52, odd block 0.56, total 0.65, shared shots 0.027. With n = S instead of n = 3S the per-target ratio reaches 0.98 here; the unit test `test_copy_accounting` reaches 1.27 on stationary targets and fails if the code used n = S.
- Formulas against Section 5 of the theory file: f_n with n = 3S in every bound; truncation at p = 4N-1 (total), 2N+1 or 2N (zero field: rank of G) and p_o (odd block); T1 = n chi_o^2 / ((1 - s_1^o)(1 - varsigma^2)), T2 = sum varsigma_i^2 / (4 (1 - varsigma^2)); odd sector in the Q metric by the rank-one correction of eq. 5.2.
- Default path: fresh N = 5 grid, layouts (1,3) and (0,2,4), seeds 0 and 1, both signs. All 16 score.py lines of each system identical to pilot_score.txt; every stored number bitwise equal to the pilot files. score_e5.py on the same output adds only the two closing headers.
- Files of different models: model tag in every file name, model name and numbers stored in the cache and compared on reuse; score_e5.py finds the echo-state file by its full name.
- Memory at the registered size, on random numbers without simulation (check/memory_probe.py: buffer 1000 x 4^9, two runs of state factors with 32 columns, every operation of the stage): peak 2.7 GB; 12 s per filled kernel, 6 s per spectrum. Expected 3 to 4 minutes per layout.
- Circuit, N = 6, inputs (0,2,3,5), seed 0, with score_e5_exact.py: double precision H1 total 4 of 30 failing (worst 0.29), H2 total 8 of 33, H2 degree 2 8 of 33, three cells with U <= -1e-9 (smallest -4.9e-8). With 70 digits: no failing cell, worst 2.6e-4 (H1 total), 2.2e-3 (H2 total), 4.6e-3 (H2 degree 2), smallest U +8.3e-11. For inputs (1,4) the two evaluations give the same printed rows (largest difference 1.5e-8 in g at S = 1.1e9). check/k8_exact.py, written separately, gives the same three values of U.
- Test suite: 87 passed.

### 9.3 Commands used for the final check (root of this copy)

    sh check/run_check.sh check/final_review        # test suite in two parts, fresh N = 5 run, score.py, comparison with the pilot
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python check/independent_models.py
    S="python scripts/shot_price_study.py check/review2/n4 --stage sld --n-sites 4 --kinds opposite --T 200 --lams 0.03,0.1 --shots 1,1e2,1e4"
    $S --layout 0,3; $S --layout 1,2
    python check/bound_brute_force.py check/review2/n4 0,3; python check/bound_brute_force.py check/review2/n4 1,2
    python check/memory_probe.py
    python score_e5_exact.py ../gates/final/score.py check/e5dbg . --system "N6 (0,2,3,5) brickwork"
    python score_e5_exact.py ../gates/final/score.py check/e5dbg . --system "N6 (1,4) brickwork"

Logs: check/review2/, check/final_review/.

### 9.4 Commands for the registered run: additions to Section 4

Copy score_e5.py and score_e5_exact.py to WORKDIR/final. After the last line of Section 4, for each of the six generality systems:

    X="python WORKDIR/final/score_e5_exact.py WORKDIR/final/score.py OUT REPO"
    $X --system "N7 (1,3,5) tfim"          --json OUT/exact_tfim_135.json   | tee    OUT/verdict_E5_exact.txt
    $X --system "N7 (0,2,4,6) tfim"        --json OUT/exact_tfim_0246.json  | tee -a OUT/verdict_E5_exact.txt
    $X --system "N7 (1,3,5) randxxz"       --json OUT/exact_rand_135.json   | tee -a OUT/verdict_E5_exact.txt
    $X --system "N7 (0,2,4,6) randxxz"     --json OUT/exact_rand_0246.json  | tee -a OUT/verdict_E5_exact.txt
    $X --system "N8 (1,3,4,6) brickwork"   --json OUT/exact_circ_1346.json  | tee -a OUT/verdict_E5_exact.txt
    $X --system "N8 (0,2,5,7) brickwork"   --json OUT/exact_circ_0257.json  | tee -a OUT/verdict_E5_exact.txt

(with the fallback, the system name is "N7 (1,3,5) tfim-g0.5"). Two at a time; about one to two minutes each (24 s at N = 6).

### 9.5 Final hashes (sha256)

    7f73033b4dbadf45231525d0be825eb0c2e70ff4a297c7f436066b12f67b14d3  src/qrc_xxz/shot_price.py
    e25e41e61233741a9df965aa7fe0a23a3cd3c686414059db4616197a60f6b469  src/qrc_xxz/step_models.py
    7e251b1755d750c71e79eac87672c075041b77d858092425ef34f247a8b6a911  scripts/shot_price_study.py
    7aa8a3d013f21b556740ae8f9f42df17d5c72aac9888c1803a58942cba3fc170  tests/test_shot_price.py
    9a366385efa82f39a54a6f33651ca73fd720c9e93bda6d12623dd28b4903166d  tests/test_step_models.py
    1a5811dec271742dde725de757f70600493fde71bab7ee2d63d5fa407e516342  tests/test_shot_price_study.py
    197b1f9cd5f82197da10f71637fd58714926797a8f78c73b2b3fc2cfd54b5b6b  tests/test_score_exact.py
    6e33b07b41fff189f05a7a930a4e86f721e053e573aaf33e34cd801e170cce64  score_e5.py
    669ab3a5800e7b436bbca19dbfccce15b9dca57b2880959bb3a6923827724722  score_e5_exact.py

Unchanged: score.py 52b62dfc... (registered). All other files of src, scripts and tests are identical to the original repository.

### 9.6 Amendment to append to the registration before the run

    ## 14. Amendment of 2026-12-22, before the bound stage and before any E5 run at the registered sizes

    Written after the debug runs of the new code at N = 5 (tfim, randxxz) and N = 6 (circuit), which are seen
    data. No threshold, cell, seed, layout, lambda, S or T of Sections 3, 5 and 7 is changed.

    A1. Degenerate layout. In E5-CIRC with inputs (0,2,5,7) the perturbation acts on qubits 0 and 7 after the
    last gate, and both are reset before the next step. PROVEN: the memory does not depend on lambda, and the
    features at lambda are a fixed rotation of the zero-field features (X and Y of sites 0 and 7 by the angle
    lambda/2). The span of the feature functions is that of zero field, the rank stays 2N = 16, and U tends to 0
    for S to infinity at every lambda. At finite S, U is the gain from reading an even feature a second time in
    another setting. COMPUTED at N = 6, inputs (0,2,3,5), seed 0: U <= 6.4e-4, down to 8e-11.
    The system stays in the study and all its registered rows are scored. In every table and sentence it is
    labelled "no noiseless unlocking". Its H1 and H2 test the predictors on a shot-noise effect only, and its
    P3 holds by construction (ratio about 800 at N = 6); neither is counted as support for the statements on
    the unlocking of new directions. The generality sentence names this layout separately.

    A2. Arithmetic of the exact side in E5. U and g are differences of two capacities of order ten. In double
    precision their rounding error grows with S (5e-8 at S = 1e9, N = 6), which exceeds U in the layout of A1.
    COMPUTED at N = 6: double precision gives H1 total 4 of 30 cells failing, H2 total 8 of 33, H2 degree 2 8 of
    33, and U = -4.9e-8; the same cached arrays with 70 decimal digits give no failing cell (worst 2.6e-4,
    2.2e-3, 4.6e-3) and smallest U = +8.3e-11. For inputs (1,4) both evaluations give the same rows.
    Rule, for every E5 system alike: the rows H1, H2 and P3 and the check K8 are produced twice by
    score_e5_exact.py: (a) as registered, in double precision; (b) with U and g, total and degree 2, recomputed
    from the cached features and shot covariances with 70 decimal digits. Phi, Psi and the naive law are not
    recomputed. Thresholds, cells and skip rules are those of score.py. Both results are copied into the verdict
    table as "(a) / (b)". The verdict of a row is (b), because Section 2 defines U and g and not their
    floating-point values. A row in which (a) and (b) differ is marked "rounding-limited in double precision".
    K8 in E5 is violated only if the 70-digit U of a cell is at or below -1e-9; a double-precision value below
    -1e-9 with a 70-digit value above it is recorded as rounding and does not start the stop rule of Section 9.
    The number of digits is fixed at 70. This rule does not apply to the main study (N = 9, 11), which is scored
    by score.py alone.

    A3. E5-TFIM fallback. If one of the two layouts is not admitted at g = 1, both layouts are run and scored at
    g = 0.5; the g = 1 files are kept and reported as not admitted.

    A4. Failures expected from the seen N = 5 data, not excused: E1a in E5-TFIM (zero-field rank 2 and 4 instead
    of 11) and P3 in E5-TFIM with inputs (1,3) (1.16 against 3). They are scored as registered.

    A5. Scoring of E5. score_e5.py replaces score.py in the last command of Section 12: it runs the registered
    score.py unchanged and finds the echo-state file by its full name, which contains the model. Rows scored
    for E5: E1a, H1, H2, P3; all other printed rows are descriptive. The stage u1 is run with
    `--stage u1 --n-sites 7 --layout 1,3,5`. Resolutions of the wording of Section 7 are listed in Section 6
    of the report of the additions (operators, order of the GUE draws, rotation before the readout).

    A6. Code hashes: Section 9.5 of the report of the additions.
