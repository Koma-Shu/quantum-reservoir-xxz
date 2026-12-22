# Pre-registration: confirmatory study of the shot price of symmetry breaking

Frozen on 2026-12-22, before any capacity, feature or covariance at N = 9 or N = 11 was computed or inspected.

WORKDIR = the folder that contains this file. REPO = the package repository (`quantum-reservoir-xxz`). OUT = a new, empty output directory chosen at run time and not reused.

Theory: `WORKDIR/theory_final.md`. Pilot: `WORKDIR/numerics/pilot.md`, checked in `WORKDIR/numerics_check/check.md`. Scoring script: `WORKDIR/final/score.py`.

Labels: PROVEN, COMPUTED, CONJECTURED as in the theory file.

## 1. What has been seen and what has not

Seen (COMPUTED): XXZ chain at N = 5 and 7, layouts (1,3), (0,2,4), (1,3,5), (0,2,4,6), input seeds 0 and 1; random 3-qubit channel families; small state families. All thresholds below were chosen with these data in view.

Not seen: any result at N = 9 or 11, for any layout or seed; any result for the E5 models at any size.

One exception, declared here: a timing probe (`WORKDIR/final/timing_probe.py`) ran the simulation alone for 200 time steps at zero field for six layouts at N = 9 and 11. Features were discarded; only wall-clock seconds were printed. Result (COMPUTED): 14, 6 and 12 s per T = 4000 run at N = 9 for inputs on (1,3,5,7), (0,2,4,6,8), (0,1,7,8); 183, 77 and 69 s at N = 11 for (1,3,5,7,9), (0,2,4,6,8,10), (0,1,2,8,9,10).

History that the reader of the results must be told:

1. The prediction P1 of the specification (first-order formula within 2% of the gain against zero field for $x\ge10$, $\lambda\le0.03$) **failed in the pilot**: 2 of 144 cells, worst 7.3% (N = 7, inputs on (0,2,4,6)). The failure is below the 10% stop level of Gate 1.
2. The cause is not the term that Gate 1 named (the $O(\lambda)$ noise cross block) but the second-order change of the even block, $\lambda^2\kappa(S)$ (Theorem 3′).
3. The two-term predictor $\Psi$ was built after the pilot data were seen. In the pilot it holds to 0.12% (total) and 0.35% (degree 2). Its only independent test is this study.
4. Prediction P5 of the specification is withdrawn: it contradicts Proposition 2.6.

## 2. Definitions

- Shots: $S$ = shots per measurement setting per time step; three settings (global X, Y, Z product bases; ZZ from the Z shots); $n=3S$ copies per time step. The cost of replaying the input history is not counted.
- $C(\lambda,S)$: population capacity $c^{\mathsf T}(G+\bar V/S)^{-1}c$ with the exact history-averaged shot covariance, on the T simulated histories. "Total": $\operatorname{tr}[(G+\bar V/S)^{-1}G]$. "Degree 2": the 36 products of normalised Legendre polynomials of total degree 2 in the inputs at delays 1 to 8, cross-fitted over 10 contiguous blocks.
- Gain: $g=C(\lambda,S)-C(0,S)$, same layout and input sequence.
- Unlocking term: $U=C(\text{all features},\lambda,S)-C(\text{mirror-even block},\lambda,S)$.
- $\Phi$: first-order predictor of $U$ (Theorem 3.2 evaluated with zero-field features, the first-order response of the odd features and the first-order noise cross block). Library: `CorrectedFormula.corrected_form(lam, S, even_block=False)`.
- $\Psi=\Phi+\lambda^2\kappa(S)$: second-order predictor of $g$ (Theorem 3′). Library: `corrected_form(lam, S)`.
- Naive law: $\sum_kx a_k/(1+xa_k)$ with $a_k$ the eigenvalues of the raw whitened covariance $A$ of the first-order odd response, $x=S\lambda^2$.
- All response objects come from central differences at $\lambda=\pm0.003$ on the same input sequence. Nothing is fitted.
- Fields: "opposite" = $+\lambda/2$ on site 0 and $-\lambda/2$ on site N−1 (multiplying $S^z$); "single" = $\lambda$ on site 0.

## 3. Frozen systems, seeds and grids

Model for E1, E2, E4: XXZ chain, $J=1$, $\Delta=0.5$, $\tau=1$, $\theta=1$, encoding axis x, exact reset channel, one scalar input uniform on $[-1,1]$ broadcast to all input sites, readout X, Y, Z on all sites and ZZ on nearest neighbours, washout 300, T = 4000. Input sequence of seed $s$: `numpy.random.default_rng([s, 20261222])`.

| System | N | Input sites | Seeds | $\lambda$ grid |
|---|---|---|---|---|
| A9 | 9 | 1,3,5,7 | 0, 1, 2 | 0.003, 0.01, 0.03, 0.1, 0.3 |
| B9 | 9 | 0,2,4,6,8 | 0, 1, 2 | same |
| C9 | 9 | 0,1,7,8 | 0, 1, 2 | same |
| A11 | 11 | 1,3,5,7,9 | 0, 1, 2 | 0.003, 0.01, 0.03, 0.1 |
| B11 | 11 | 0,2,4,6,8,10 | 0, 1, 2 | same |
| C11 | 11 | 0,1,2,8,9,10 | 0, 1 | same |

Shot grid for every $\lambda$: $S\in\{10^2,\dots,10^8\}$ and the values $S=x/\lambda^2$ for $x\in\{0.1,1,10,10^2,10^3,10^4\}$ with $S\ge1$. Cells that occur in both grids are counted once. Field kinds: opposite; single with both signs of $\lambda$.

**Admission rule (echo-state property).** A system is admitted if the trace distance between the states reached from two initial states is below $10^{-8}$ after 300 steps, at $\lambda=0$ and at $\lambda=0.3$ (opposite field), on the input sequence of seed 0. A system that is not admitted is excluded from every verdict, is reported as not admitted, and is not replaced. The pilot value is at most $2.4\times10^{-11}$. C9 and C11 have not been tested for this property at any size; their exclusion is a possible outcome.

Trained readout (E4): A9, seeds 0 and 1; the N = 7 layout (1,3,5), seeds 1 and 2 (seed 0 was used in the pilot). Opposite field, $\lambda\in\{0.01,0.1,0.3\}$, $S\in\{10^3,10^4,10^5\}$, 16000 training steps and 16000 test steps, 5 multinomial shot draws, ridge chosen per target from 21 values between $10^{-9}$ and 10 on the last quarter of the training steps.

Measurement-independent bound: A9 and B9, seed 0, opposite field, T = 1000, $\lambda\in\{0.01,0.03,0.1\}$, $S\in\{10^2,10^4,10^6\}$. Not run at N = 11 (the kernel does not fit in memory).

Generality (E5): Section 7.

## 4. Code checks: mathematical identities, not evidence

These statements are PROVEN. A violation means a defect in the code or in a hypothesis (for example the echo-state property), and stops the study until it is found. Agreement adds no support to any claim and must not be reported as confirmation.

| Id | Check | Tolerance |
|---|---|---|
| K1 | Test suite of REPO passes | all tests |
| K2 | Zero field: mirror-odd feature combinations vanish; even-odd noise block vanishes (Theorem 1, Lemma 4.3) | below $10^{-10}$ |
| K3 | Zero-field rank at most $2N+1$ (19 at N = 9, 23 at N = 11) | relative singular-value cut $10^{-12}$ |
| K4 | Opposite field: first-order response of the even features vanishes (Corollary 2.3(b)) | rms below $10^{-8}$ (field `f1_even_rms` of the grid files; pilot $3.5\times10^{-13}$) |
| K5 | Theorem 3 as an identity, with blocks evaluated at the working $\lambda$ | covered by the unit test `test_unlocking_formula_is_the_block_identity`; not re-scored |
| K6 | Theorem 5 and Theorem 5.9(a) at N = 9: $C_{\rm tot}$ and the odd-block capacity below their bounds in every row | zero violations |
| K7 | Evenness of the population capacity in a $z$ field (Proposition 2.6) | covered by the unit test; the $\pm\lambda$ difference on one input sequence is sampling noise and is not scored |
| K8 | $U\ge0$ for the total in every cell (Proposition 4) | above $-10^{-9}$ (column `exact_over_even_block` of the grid files) |

## 5. Predictions that can fail

A prediction is scored per admitted system over all its seeds and passes in that system only if **no** cell fails. The verdict of a prediction over the study is FAIL if it fails in any admitted system. Relative errors are taken as written; there is no averaging over cells.

Scale of the gain: $\operatorname{sc}=\max(|g|,\,0.05\,\Phi)$. It replaces $|g|$ in relative errors of the gain, because $g=U+\lambda^2\kappa$ can cross zero (it is negative in 66 pilot cells); the rule changes a relative error only where $|g|<0.05\,\Phi$.

| Id | Statement | Cells | Threshold | Pilot worst (N = 5, 7) |
|---|---|---|---|---|
| E1a | Zero-field rank equals $2N+1$: **19** (N = 9), **23** (N = 11) | each seed | equality | equality in all |
| E1b | Rank of the centred features at $\lambda=0.1$, opposite field, equals $4N-1$: **35**, **43** (singular values above $10^{-10}$ of the largest) | each seed | equality | equality in all |
| H1 | First-order predictor of the unlocking term: $\lvert\Phi-U\rvert\le t\,U$ | opposite, $\lambda\in\{0.003,0.01,0.03\}$, all cells with $S\ge10^2$ (33 per seed); degree-2 cells with $U<10^{-5}$ are skipped and counted | $t=1\%$ total, $2\%$ degree 2 | 0.12%, 0.34% |
| H2 | Second-order predictor of the gain: $\lvert\Psi-g\rvert\le t\operatorname{sc}$ | same cells | $t=1\%$ total, $2\%$ degree 2 | 0.12%, 0.35% |
| H3 | As H2 at $\lambda=0.1$ | opposite, $S\ge10^2$ (7 per seed) | $5\%$ total, $10\%$ degree 2 | 1.3%, 3.9% |
| H4 | Single field: as H2 for the mean of $g$ over $+\lambda$ and $-\lambda$ | $\lambda\le0.03$, $S\ge10^5$ (20 per seed) | $3\%$ total and degree 2 | 1.1%, 1.2% |
| P3 | The naive law overestimates the unlocking term: naive$/U>3$ at $x=1$ | opposite, $\lambda\le0.03$ (3 per seed), total | factor 3 | smallest 6.0 |
| P4 | Approximate collapse of the gain: $\lvert g(0.01)-g(0.03)\rvert/\lvert g(0.01)\rvert\le t$ at equal $x\in\{10^2,10^3,10^4\}$ | opposite (3 per seed) | $2\%$ total and degree 2 | 0.25%, 0.28% |
| E4a | Trained readout: mean over 5 draws of the out-of-sample degree-2 gain within $\max(0.03,\,15\%)$ of the population gain | cells with population gain $\ge0.10$ ("informative"; 7 of 9 in the pilot) | as stated | largest deviation 0.51 of the tolerance |
| E4b | No recovery of what the population value calls unresolvable: trained gain at $\lambda=0.01$, $S\le10^4$ | 2 cells per run | $\le0.20$ | 0.013 |

Remarks on the thresholds.

- H1 and H2 thresholds are 6 to 8 times the pilot worst case. They are stricter than the 2% of the original P1 for the total. They can fail: the remainder of both predictors is controlled only through the smallest resolved even eigenvalue (Lemma 4.5), which was observed to fall with N and for edge inputs.
- P4 is registered at 2%, stricter than the 3% of the specification. Exact collapse is not predicted (Theorem 3′): $\lambda^2\kappa(S)$ breaks it at small $S$.
- E4a differs from the specification: the tolerance floor is 0.03 instead of 0.05 and only informative cells count, because cells with a population gain below 0.05 could not fail. The trained value is expected to lie below the population value (finite training length).
- The original P1 (first-order formula against the gain, $x\ge10$, 2%) is reported for every system as a descriptive line. Its expected outcome is failure in some edge-input systems.

Descriptive outputs, no threshold: spectra of $\Sigma$ at $S=10^8$; shot prices $1/(\lambda^2\sigma_k)$ per layout; $\lambda=0.3$ rows; degree 1 and 3; single-field rows without sign averaging; $\mathbb E\|\dot\rho_o\|^2$ and the ratio of the measurement-independent bound to the exact unlocking term at N = 9; the ratio at $\lambda=0.01$ and $0.03$ of the finite-$\lambda$ odd chi-square to its first-order value.

## 6. Falsifiers and consequences

| Outcome | Consequence for the paper |
|---|---|
| K-check violated | Stop. Find the defect. No claim from the affected stage. |
| H1 fails with worst error above 10% in an admitted system at N = 9 | Stop rule of Gate 1: the first-order evaluation of the unlocking term is not controlled. Switch to the runner-up topic. |
| H1 fails, worst error at most 10% | The claim "fixed by zero-field data and first-order responses" is restricted to the systems and shot range where it holds, with the failing cells shown. No statement of generality. |
| H1 passes at N = 9, fails at N = 11 | Claim restricted to N ≤ 9; N = 11 shown as failure (Gate 4). |
| H2 fails, H1 passes | The gain against zero field is not claimed to be predicted. The paper states the unlocking term only, and reports the second-order formula as failed. |
| H3 fails | The range of validity is stated as $\lambda\le0.03$. |
| H4 fails | Single-field statements are dropped; mirror-odd perturbations only. |
| P3 fails in a system | "The naive law is wrong several-fold" is restricted to the systems where it holds. |
| P4 fails | The word "collapse" is not used; the dependence on $S$ at fixed $x$ is shown instead. |
| E1a or E1b fails | Counts are stated as upper bounds only, with the system named. |
| E4a fails | Gate 2: the population formula is presented as an upper limit of what a trained readout reaches at 16000 steps, with the observed deficit. |
| E4b fails | The population capacity is the wrong object. The paper is recast around the trained readout or stopped. |
| A system is not admitted | Reported. Its rows are not scored. If neither A nor B is admitted at a size, that size is reported as not tested. |
| E5 system fails H1 or H2 | The generality sentence lists the models where the predictions held and those where they failed. |

No outcome of this study can confirm an identity of Section 4, the novelty of any statement, or anything about collective measurements, nonlinear post-processing, near-duplicate sites (E3 of the specification is not part of this registration) or other values of $\Delta$.

## 7. Generality systems (E5)

The code for these models does not exist yet (Section 11). Parameters are frozen here. The code is developed and debugged at N = 5 (N = 6 for the circuit) only; the registered sizes below are run once after the code hashes have been appended to this file. Same readout, shot accounting, T, washout, seeds 0 and 1, opposite field on the two edge sites, $\lambda\in\{0.003,0.01,0.03,0.1\}$, same admission rule.

| System | Definition | Registered size and layouts |
|---|---|---|
| E5-TFIM | $H=\sum_jZ_jZ_{j+1}+g\sum_jX_j$ with $g=1$, $\tau=1$, reset encoding as in the XXZ study. If not admitted, $g=0.5$ is used instead; if that is not admitted either, the system is reported as not tested. | N = 7; inputs (1,3,5) and (0,2,4,6) |
| E5-RAND | XXZ chain with mirror-symmetric random bonds: $J_{j}=1+0.3\xi_j$, $\Delta_j=0.5(1+0.3\eta_j)$ on bond $(j,j+1)$ for $j<(N-1)/2$, mirrored to the other half; $\xi,\eta$ uniform on $[-1,1]$ from `default_rng(20261223)`, drawn in the order $\xi_0,\eta_0,\xi_1,\eta_1,\dots$ | N = 7; same two layouts |
| E5-CIRC | Brickwork circuit, N = 8: one step applies two-qubit gates on bonds (0,1),(2,3),(4,5),(6,7), then on (1,2),(3,4),(5,6). Gates $\exp(-iH_b)$ with $H_b$ a random Hermitian $4\times4$ matrix (GUE normalised to unit operator norm, `default_rng(20261224)`, bonds in the order 0, 1, 2, then the centre bond 3); the gate on bond $6-j$ is the swap-conjugate of the gate on bond $j$, and the centre gate uses the swap-symmetrised $H_3$. Mid-circuit reset of the input qubits before each step. Perturbation: $\exp(\mp i\lambda Z/4)$ on sites 0 and 7 after each step. | inputs (1,3,4,6) and (0,2,5,7) |
| E5-U1 | XXZ chain as in Section 3 with encoding axis z and $\theta=\pi$, transverse field $\lambda X$ on site 0. Used only for code checks of Theorem 2 with a continuous group: at $\lambda=0$ the Z and ZZ features are invariant under a common shift of all inputs modulo 2, and their first-order response has charge $\pm1$. | N = 7; inputs (1,3,5) |

Predictions for E5-TFIM, E5-RAND, E5-CIRC: E1a with the rank $2N+1$ for N odd and $2N$ for N = 8; H1 and H2 with the thresholds of Section 5; P3. E5-U1 has no prediction that can fail. The circuit has no input-parity symmetry, so only mirror-odd perturbations are scored.

## 8. Verdict table to be filled

One row per prediction and system; entries: cells, failing cells, worst value, PASS / FAIL / not admitted / not run. Produced by `score.py`, copied without editing.

| Prediction | A9 | B9 | C9 | A11 | B11 | C11 | E5-TFIM | E5-RAND | E5-CIRC | Study verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| E1a, E1b | | | | | | | | | | |
| H1 total / degree 2 | | | | | | | | | | |
| H2 total / degree 2 | | | | | | | | | | |
| H3 total / degree 2 | | | | | | | n/s | n/s | n/s | |
| H4 total / degree 2 | | | | | | | n/s | n/s | n/s | |
| P3 | | | | | | | | | | |
| P4 total / degree 2 | | | | | | | n/s | n/s | n/s | |
| E4a, E4b | A9 seeds 0, 1 | | | | | | N = 7 (1,3,5) seeds 1, 2 | | | |
| K1 to K8 | | | | | | | | | | |
| Original P1 (descriptive) | | | | | | | | | | |

n/s = not scored for that system.

Gate decisions after the run: Gate 1 = H1 at N = 9. Gate 2 = E4. Gate 4 = H1 and H2 at N = 11 and in E5. Gate 3 (near-duplicate pairs) is not evaluated by this study.

## 9. Stopping rule and conduct

1. Order of execution: K1; echo-state stage; grid N = 9; grid N = 11; trained readout; bound stage N = 9; E5. Each command is run once. A crashed command is restarted with the same command line (results are resumable; finished files are skipped).
2. `score.py` is run once, after the grid stages of both sizes and the trained stage have finished. It is not run on partial results, and no result file is opened before that.
3. No seed, layout, $\lambda$, $S$, T, washout, difference step, target set or threshold is changed after the first N ≥ 9 command has started. Additional runs made later are labelled exploratory and do not enter the verdict table.
4. Wall-clock cap: 8 hours on 4 cores (4 processes, one thread each). If the cap is reached, the stages not finished are reported as not run, in the order of item 1; within the N = 11 grid, C11 is dropped first, then seed 2 of B11 and A11.
5. If a K-check fails, the study stops, the defect is fixed, the fix and new hashes are appended here, and the affected stage is re-run in a new output directory with the same commands. The first results are kept and reported.
6. Memory: the bound stage is run alone (it holds T × 4^N numbers, about 2 GB per kernel at N = 9, T = 1000).

## 10. Wording rules for the report and the paper

- Say "unlocking term" for $U$ and "gain" for $g$; never use one number for both.
- "Fixed by zero-field data and the first-order response" may be said of $U$ only, and only with the tested range ($\lambda\le0.03$, $S\ge10^2$, the systems that passed). For $g$ say "and the second-order response of the already resolvable features".
- "Function of $x=S\lambda^2$": only "to the accuracy stated in P4", never "exact collapse" or "universal".
- Shot numbers are per setting; the number of copies is three times larger; replay overhead is not counted. Shot prices are quoted per layout, with the edge-input layouts next to the inner-input ones.
- Theorem 5: "upper bound for single-copy measurements with linear post-processing". Never "the price", never without the statement that it is 60 to $5\times10^4$ times above the product-basis gain in the pilot, and never for the total capacity of a readout with few observables.
- Results of Section 4 are reported as "code checks passed". The words "confirmed", "validated" or "verified" are reserved for Section 5.
- $\Psi$ is described as constructed after the pilot.
- Novelty: the capacity formula, Theorem 1, Theorem 5(i) at one copy (Personick's bound) and the leading $\lambda^2$ activation are published; claim only what Section 6 of the theory file lists as specific.
- N = 5 and 7 are called pilot; N = 9, 11 and the E5 sizes confirmatory.
- Every reported number carries its system, seed count and T. Failed predictions appear in the abstract-level summary with the same weight as passed ones.
- Nothing is said about chaos, about collective measurements beyond Theorem 5.7, or about near-duplicate sites.

## 11. Code

Hashes (sha256) of the code as registered:

    067f0b2cccace721bc57dd257044607edd85996a540dc90838c2aaeee494c720  REPO/src/qrc_xxz/shot_price.py
    256d48f2c384c2b73a1dc68b844ddb0c51d9f0ba09b5c0c842c2ec16f4ba6848  REPO/scripts/shot_price_study.py
    02acfc9d09a78541205096793455a01cc509fff6c9ef429c47650fd2b98eb09b  REPO/tests/test_shot_price.py
    52b62dfcebd79fba6ac5bee06c3d30e6d37c3652d4c3c7424c01b25ee0879267  WORKDIR/final/score.py

The stages K1 to K4, K8, E1, H1 to H4, P3, P4, E4 and the existing columns of K6 need **no new code**. `score.py` recomputes the degree-2 unlocking term from the cached features and never simulates. Applied to the pilot output it gives `WORKDIR/final/pilot_score.txt`.

Code still to be written before the stages that need it (not before the main run):

1. E5 models: a propagator class for a dense unitary (general Hamiltonian or circuit step) with the interface of `FieldPropagator` (`@` on a matrix of state vectors); a `--model {xxz,tfim,randxxz,brickwork}` option with a model tag in the file names and in the cache parameter check; a general site-resolved perturbation (z field, transverse field, edge rotations); `mirror_bases` is already valid for even N. Unit tests: agreement with the existing XXZ path for `--model xxz`; mirror covariance of the step unitary; zero odd features at zero field.
2. E5-U1: an encoding-axis option in the study script and a small stage that tests shift invariance and the charge of the first-order response.
3. Bound stage (K6, descriptive outputs): the truncated sum over the $p$ largest $s_i$ (argument `n_features` of `refined_bound`); the singular values $\varsigma_i$ and $s_1^o$ so that Theorem 5.9(d) is evaluated; per-target $F_y$ for the degree-1 and degree-2 targets; a unit test of the copy accounting that fails with $n=S$ (per-target bound at $S=1$).
4. Optional, not needed for any verdict: per-degree storage of $U$ in the grid stage (now recomputed by `score.py`); a stage for the input-parity budgets of Theorem 2(c),(d).

Rule for additions: after any change, the test suite must pass, a fresh N = 5 run of the grid stage for layouts (1,3) and (0,2,4), seeds 0 and 1, scored with `score.py`, must reproduce `pilot_score.txt` for those systems to all printed digits, and the new hashes are appended to this file with the date, before the stage that uses the new code is run.

## 12. Commands

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=REPO/src
    cd REPO
    python -m pytest -q                                            # K1
    S="python scripts/shot_price_study.py OUT --confirmatory"

    # echo-state admission (seed 0)
    $S --stage esp --n-sites 9  --kinds opposite --layout 1,3,5,7 --layout 0,2,4,6,8 --layout 0,1,7,8 &
    $S --stage esp --n-sites 11 --kinds opposite --layout 1,3,5,7,9 &
    $S --stage esp --n-sites 11 --kinds opposite --layout 0,2,4,6,8,10 &
    $S --stage esp --n-sites 11 --kinds opposite --layout 0,1,2,8,9,10 &
    wait

    # grid, N = 9 (one process per seed; the two field kinds run in the same process)
    for s in 0 1 2; do
      $S --stage grid --both-signs --n-sites 9 --layout 1,3,5,7 --layout 0,2,4,6,8 --layout 0,1,7,8 --seeds $s &
    done; wait

    # grid, N = 11
    L="--lams 0.003,0.01,0.03,0.1"
    for s in 0 1 2; do $S --stage grid --both-signs --n-sites 11 $L --layout 1,3,5,7,9 --seeds $s & done
    $S --stage grid --both-signs --n-sites 11 $L --layout 0,2,4,6,8,10 --seeds 0 &
    wait
    $S --stage grid --both-signs --n-sites 11 $L --layout 0,2,4,6,8,10 --seeds 1 &
    $S --stage grid --both-signs --n-sites 11 $L --layout 0,2,4,6,8,10 --seeds 2 &
    $S --stage grid --both-signs --n-sites 11 $L --layout 0,1,2,8,9,10 --seeds 0 &
    $S --stage grid --both-signs --n-sites 11 $L --layout 0,1,2,8,9,10 --seeds 1 &
    wait

    # trained readout
    TR="--stage trained --kinds opposite --lams 0.01,0.1,0.3 --shots 1e3,1e4,1e5 --n-train 16000 --n-test 16000"
    $S $TR --n-sites 9 --layout 1,3,5,7 --seeds 0 &
    $S $TR --n-sites 9 --layout 1,3,5,7 --seeds 1 &
    $S $TR --n-sites 7 --layout 1,3,5 --seeds 1 &
    $S $TR --n-sites 7 --layout 1,3,5 --seeds 2 &
    wait

    # scoring: once
    python WORKDIR/final/score.py OUT REPO --sizes 9,11 --json OUT/verdict.json | tee OUT/verdict.txt
    python WORKDIR/final/score.py OUT REPO --sizes 7 | tee OUT/verdict_trained_N7.txt     # trained rows only; there are no N = 7 grid files in OUT

    # measurement-independent bound, N = 9 (after the additions of Section 11, item 3; one process at a time)
    B="--stage sld --kinds opposite --T 1000 --lams 0.01,0.03,0.1 --shots 1e2,1e4,1e6"
    $S $B --n-sites 9 --layout 1,3,5,7
    $S $B --n-sites 9 --layout 0,2,4,6,8

    # E5 (after the additions of Section 11, items 1 and 2; option names as specified there)
    G="--stage grid --kinds opposite --seeds 0,1 --lams 0.003,0.01,0.03,0.1"
    $S --stage esp --kinds opposite --model tfim    --n-sites 7 --layout 1,3,5 --layout 0,2,4,6
    $S --stage esp --kinds opposite --model randxxz --n-sites 7 --layout 1,3,5 --layout 0,2,4,6
    $S --stage esp --kinds opposite --model brickwork --n-sites 8 --layout 1,3,4,6 --layout 0,2,5,7
    $S $G --model tfim     --n-sites 7 --layout 1,3,5 --layout 0,2,4,6 &
    $S $G --model randxxz  --n-sites 7 --layout 1,3,5 --layout 0,2,4,6 &
    $S $G --model brickwork --n-sites 8 --layout 1,3,4,6 --layout 0,2,5,7 &
    wait
    python WORKDIR/final/score.py OUT REPO --sizes 7,8 --json OUT/verdict_E5.json | tee OUT/verdict_E5.txt

K2 and K3 are printed by `score.py` for every system; K4 and K8 are read from the grid files as named in Section 4. The echo-state stage of the script uses checkpoints at 0, 50, 100, 300 and 500 steps; `score.py` reads the value at 300.

## 13. Budget

Core-time, from the timing probe of Section 1 (simulation) and the pilot (overheads). Values marked * are extrapolated and not measured.

| Stage | Simulations | Core-minutes |
|---|---|---|
| Echo-state stage | 4 runs of 501 steps per layout | 10 |
| Grid N = 9 | 3 layouts × 3 seeds × 20 runs at 14, 6, 12 s | 32, plus about 15 for capacities* |
| Grid N = 11 | A11: 3 × 17 runs at 183 s; B11: 3 × 17 at 77 s; C11: 2 × 17 at 69 s | 156 + 66 + 39 = 261, plus about 20* |
| Trained readout | N = 9: 2 seeds × 4 runs of 32300 steps, plus sampling; N = 7: 2 seeds | 40* + 7 |
| Bound stage N = 9 | 2 layouts, T = 1000 | 60* |
| E5 | N = 7 and 8, dense propagators | 30* |
| Scoring | | 5 |
| Total | | about 480 core-minutes = 8 core-hours |

With four processes the expected wall time is 2.5 to 3.5 hours; the longest single job is A11 at about 55 minutes per seed. The cap is 8 hours of wall time on 4 cores (32 core-hours), which leaves a factor of about 4 for slow-down under parallel load and for one restart.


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

A6. Code hashes (sha256), registered for the stages below:

    7f73033b4dbadf45231525d0be825eb0c2e70ff4a297c7f436066b12f67b14d3  src/qrc_xxz/shot_price.py
    e25e41e61233741a9df965aa7fe0a23a3cd3c686414059db4616197a60f6b469  src/qrc_xxz/step_models.py
    7e251b1755d750c71e79eac87672c075041b77d858092425ef34f247a8b6a911  scripts/shot_price_study.py
    7aa8a3d013f21b556740ae8f9f42df17d5c72aac9888c1803a58942cba3fc170  tests/test_shot_price.py
    9a366385efa82f39a54a6f33651ca73fd720c9e93bda6d12623dd28b4903166d  tests/test_step_models.py
    1a5811dec271742dde725de757f70600493fde71bab7ee2d63d5fa407e516342  tests/test_shot_price_study.py
    c6cf57039bb12c6c4f2c1da95c77779120b6c57bb0e5371de1f98fc88db0d732  tests/test_score_exact.py   (import path adapted to this repository)
    6e33b07b41fff189f05a7a930a4e86f721e053e573aaf33e34cd801e170cce64  score_e5.py
    669ab3a5800e7b436bbca19dbfccce15b9dca57b2880959bb3a6923827724722  score_e5_exact.py

Unchanged: score.py 52b62dfc... (registered). All other files of src, scripts and tests are identical to the original repository.

