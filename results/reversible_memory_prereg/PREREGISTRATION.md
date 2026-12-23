# Preregistration of the larger runs (finite-shot memory ceiling for self-adjoint reservoirs)

Registered: 23 Dec 2026, before any of the runs in section 4 was started. The proofs are in a separate theory note (`theory.md`), which is not part of this folder; the ceiling that is tested is written out in section 2.
This folder is called `G/` below.

Rule of this document: thresholds, systems and code below are fixed. Any deviation is written into a section "Deviations" of the results file with its reason, and the affected prediction is reported as "not scored", never as passed.

## 1. Question

Does the capacity of the XX chain with reset stay logarithmic (in the sense defined in P4) for dephasing g ≥ 0.5 at L = 256 and 512, does the crossover length follow L* ≈ ln(s)/g at smaller g, and does an interacting reversible channel stay under, and within a factor 3 of, the proven ceiling at N = 10?

## 2. Definitions used in every run

- s = S ε² (shots per measured time step times squared input amplitude). MC(s) = Σ_j μ_j/(μ_j + 1/s), μ_j = squared singular values of the whitened kernel matrix (delays × features). Delay 0 is included for reset injection.
- Bound for reset injection, long form as printed by the code: 3 + (ln(4κ)/π²)(ln(4 s μ_max) + 1), κ = (2 − d)(2 − d′)/(d d′), μ_max = ‖R′‖² λ_1(X). The sharper proven form is 2 + (ln(4κ)/π²) ln(1 + 4 s μ_max); both are reported, P1 is scored on the sharper one.
- Increment: I(L → 2L) = MC(2L) − MC(L) at fixed s and g.
- Slope coefficient for a window [s_lo, s_hi]: a = {[MC_(2L)(s_hi) − MC_(2L)(s_lo)] − [MC_L(s_hi) − MC_L(s_lo)]}/[ln(s_hi/s_lo) · ln 2].
- L_half(g, s): the L at which MC(L) − L/2 changes sign, by linear interpolation between the two neighbouring grid values of L.

## 3. Systems and code (exact)

All runs: one process, `OMP_NUM_THREADS=1`, at most two processes at a time, python3 with numpy/scipy as installed. Code is used unchanged; first 16 hex digits of sha256:

| file | sha256 (first 16) |
|---|---|
| `G/numerics/memcap.py` | 6a9c969ba313c546 |
| `G/numerics/run.py` | dccfbabefae4eae4 |
| `G/synthesis/prereg_chain.py` (calls `memcap.finite_g(L, g, smax=1e6)`) | 84c81a7cc63537ec |
| `G/synthesis/prereg_mb.py` (copy of `G/check_instances/c5_mb8.py` with a channel selector, timing, step cap 60000) | 0a60e6bcee18c564 |
| `G/check_instances/c4_mb.py` (imported by `prereg_mb.py`) | 48fc3dbb62bd0e7d |

- **System S1, fully dephased XX chain.** L sites, hopping matrix `memcap.hop(L, t=1)`, step = e^(−ih) then complete dephasing, reset of site 0 with populations 1/2 ± ε u/2, readout all Z_j, white noise. Command (in `G/numerics`): `python3 run.py pb --L 1024 2048 --out pb2048` (L = 1024 is the anchor of section 6; output in `G/numerics/data/pb2048.json`, which stores μ_max and the spectral edges, so both bound forms can be evaluated).
- **System S2, finite dephasing.** Same chain; after each step all coherences between different sites are multiplied by e^(−g). Command (in `G/synthesis`): `python3 prereg_chain.py OUT.json g L1 L2 …`. Valid for s ≤ 10⁶.
- **System S3, many-body channels.** N qubits in a line; bond Hamiltonians h_j from `hams(seed)` (random Hermitian 4 × 4, traceless, spectral norm 1); W = brickwork (odd bonds, then even bonds) of exp(−i 0.7 h_j); reversible channel A = (W + Wᵀ)/2; twin W A; noiseless W. Injection: reset of qubit 0 to (1 + ε u Z)/2. Readout: all Pauli strings, S shots each, white noise. Command (in `G/synthesis`): `python3 prereg_mb.py N seed A,WA,W`.

## 4. Registered runs, with time estimates (one core each; estimates scaled from measured pilot timings, not measured at these sizes)

| run | command arguments | estimate |
|---|---|---|
| R1 | S1, L = 2048 | 2 to 5 min |
| R2 | S2, L = 256, g = 0.2, 0.5, 1, 2 | 1, 2, 3, 5 min |
| R3 | S2, L = 512, g = 0.2, 0.5, 1, 2 | 0.5, 1 to 1.7, 1.5 to 3, 2.5 to 5 h |
| R4 | S2, g = 0.02, L = 192, 216, 240, 264, 288, 312, 336, 360, 384, 408, 432 | 25 min in total |
| R5 | S2, g = 0.01, L = 320, 352, 384, 416, 448, 480 | 20 min in total |
| R6 | S3, N = 8, seeds 2 and 3 | 10 min each |
| R7 | S3, N = 10, seed 1 | 3 to 6 h |

Order: R1, R2, R4, R5, R6 first (under 1.5 h in total), then R3 and R7 in parallel (two processes), R3 with g ascending. Total: 9 to 17 core-hours, 5 to 9 h of wall time with two processes.

## 5. What was already seen in the pilot (so that it is not presented as a prediction)

- S1 for L = 16 to 1024, all s from 10 to 10²⁴ (`G/numerics/data/pb.json`). Slope coefficients up to the doubling 512 → 1024: 0.224, 0.225, 0.228 (window 10⁴ to 10¹⁰); 0.214, 0.213, 0.213 (10⁸ to 10¹⁴).
- S2 for L ≤ 128 and g = 0.05, 0.1, 0.2, 0.5, 1, 2, 5; hold-out g = 0.03, 0.07, 0.15, 0.3; and **one point at L = 256, g = 0.5, s = 10⁴: 13.209** (exploratory run). So the L = 256, g = 0.5 value in P3 is a reproduction, not a prediction.
- The crossover fit g L_half = 0.987 ln s − 1.57 ln(1/g) − 0.19 was made on g = 0.05, 0.1, 0.2 and tested on four held-out g. No run with g < 0.03 exists.
- S3: channel A, twin W A and W for (N, seed) = (4, 1), (4, 2), (4, 3), (6, 1), (6, 2), (8, 1). Seen values of MC_A(10⁶): 8.00, 7.87, 5.79, 8.90, 8.40, 9.52. Ratios W A / A at 10⁶: 0.98 to 1.64. Ratios W / A: 2.7 to 6.0. Not seen: (8, 2), (8, 3), any N = 10 for A.
- The weak-noise channel F and its twin were seen at N = 4 to 10. They are not part of this registration.
- Bound audits (extended precision, adversarial search, n-record version) were all seen; no violation. See `theory.md` section 3 and 4.8.
- Timing tests done while writing this file: `prereg_chain.py` at g = 2, L = 128 (8 s) and g = 0.5, L = 32, 64; `prereg_mb.py` at N = 6 and N = 8, seed 1, channel A (288 s at N = 8). These reproduce pilot values and reveal nothing new.

## 6. Admission rules (decided before looking at the results)

A run enters the scoring only if all of the following hold.
1. The sha256 prefixes of section 3 match.
2. Anchor reproduction on the same machine, same session: S1 at L = 1024 gives MC(10⁴) = 11.294 ± 0.001; `prereg_chain.py` at g = 0.5, L = 64 gives MC(10⁴) = 11.009 ± 0.002; `prereg_mb.py 6 1 A` gives MC(10⁶) = 8.90 ± 0.01.
3. The run ends without error and was not restarted with other parameters.
4. S2: the stored `tail` is below 10⁻³ (truncation of delays negligible at s ≤ 10⁶).
5. S3: the loop ended by the norm criterion (the printed number of steps T is below 60000), and the printed smallest and largest eigenvalues of B satisfy −1 < lo, hi < 1.
6. S1 at L = 2048: only s ≤ 10¹⁴ is used for confirmatory statements. (The pilot checked double-precision spectra against 60-digit arithmetic only at L = 16 and 40.)
No run is excluded because of its outcome.

## 7. Confirmatory predictions (each can fail)

| id | prediction | fails if | basis |
|---|---|---|---|
| P1 | No violation of the proven ceiling: MC ≤ 2 + (ln(4κ)/π²) ln(1 + 4 s μ_max) for S1 (R1, s = 10 to 10¹⁴) and for channel A (R6, R7, s = 10² to 10⁸) | any ratio above 1 + 10⁻⁶ | Proposition 1 with 4.3 |
| P2 | S1, L = 2048: MC(10²) = 4.379 ± 0.003; MC(10³) = 7.77 ± 0.03; MC(10⁴) = 11.72 ± 0.04; MC(10¹⁰) = 31.38 ± 0.05 | any value outside | extrapolation of second differences |
| P2b | S1, doubling 1024 → 2048: slope coefficient a ∈ [0.225, 0.240] for the window 10⁴ to 10¹⁰ and a ∈ [0.205, 0.220] for 10⁸ to 10¹⁴ | either outside | pilot trend |
| P3 | S2, s = 10⁴. L = 256: 19.68 (g = 0.2), 13.21 (0.5, reproduction), 11.07 (1), 10.25 (2). L = 512: 20.79, 14.13, 11.88, 10.99. Tolerance ± 0.10 for g ≥ 0.5, ± 0.25 for g = 0.2 | any value outside | logarithm with the curvature of the g = ∞ chain |
| P4 | S2, s = 10⁴, for each g ∈ {0.5, 1, 2}: Δ = I(128 → 256) − I(256 → 512) ∈ [0.08, 0.18], using the pilot values MC(128) = 12.164, 10.129, 9.382 | any Δ outside | same |
| P5 | S2, s = 10⁴, L = 512, g ∈ {0.5, 1, 2}: MC is at least 0.40 below the power law fixed on L = 64 and 128 (14.85, 12.64, 11.72) | any gap below 0.40 | predicted gaps 0.72 to 0.76 |
| P6 | Crossover: L_half = 251 (g = 0.02, s = 10⁵), 365 (g = 0.02, s = 10⁶), 393 (g = 0.01, s = 10⁵), each within ± 12 % | any outside, or no sign change on the grid | fitted law, extrapolated to smaller g |
| P7 | T_relax printed by R2 and R3 is within 3 % of (4/π²)(L + 2/g)² tanh(g/2) for all eight (g, L) | any outside | pilot: within 6 % for L ≤ 128 |
| P8 | Channel A, R6 and R7 (three runs): the long-form bound printed by the code is at most 3 times MC_A at s = 10⁶ and at s = 10⁸ | any ratio above 3 | pilot ratios 1.4 to 2.0, growing with N |
| P9 | Same three runs: MC(W A)/MC(A) at s = 10⁶ lies in [0.8, 1.8] | any outside | pilot 0.98 to 1.64 |
| P10 | Same three runs: MC(W)/MC(A) at s = 10⁶ is at least 2 | any below 2 | pilot 2.7 to 6.0 |
| P11 | R7: MC_A(10⁶) at N = 10, seed 1, exceeds the N = 8 value 9.52 by an amount in [0.15, 0.62] | outside | pilot increments 0.90, 0.62 |

Primary predictions: P1, P4, P6, P8. The others are secondary.

## 8. Scoring and what each outcome means for the paper

1. Fill a table with one row per prediction: value(s), interval, pass / fail / not scored. No threshold is changed afterwards. All rows are reported, including failures.
2. **P1 fails** → stop rule S-1 (section 9).
3. **Reading of P4** (fixed in advance):
   - Δ > 0.04 for all three g: "growth at most logarithmic up to L = 512 for g ≥ 0.5" is kept (as a numerical observation, not a law for L → ∞).
   - Δ < 0 for any g (increments grow): the logarithmic reading fails for that g; the paper takes the crossover as its main result, with a title that says so.
   - 0 ≤ Δ ≤ 0.04 for some g: undecided; the paper states that these sizes do not separate the laws.
   - P4 itself passes only if all three Δ are in [0.08, 0.18].
4. **P6**: three passes → the crossover law is stated with its fitted constants and the range of validity g L_half ≥ 3. One or more failures → the law is stated only as L* ∝ ln(s)/g with the measured prefactors, and the fitted −1.57 ln(1/g) term is dropped.
5. **P8 fails** → the many-body channel is presented only as "below the bound"; the sentence "within a factor 3" is removed. **P9 fails high (> 1.8)** → report it; the statement "no systematic twin advantage for channel A" is removed. **P10 fails** → the comparison with the coherent circuit is reported without a claim.
6. P2, P2b, P3, P5, P7, P11: a failure is reported next to the pilot extrapolation it contradicts; the corresponding heuristic formula (theory.md 7.1, 7.2) is then not used in the paper.

## 9. Stop rules

- S-1. Any admitted run with MC/(proven ceiling) > 1 + 10⁻⁶: stop all runs; recompute that case in extended precision (mpmath, at least 50 digits, or the square-root-factor method); if the violation persists, the proof has an error and the project is stopped.
- S-2. If one of the unread papers (Tino–Rodan 2013, Tino 2018, Penzl 2000, Sabino 2006, Ganguli et al. 2008, Bertero–Brianzi–Pike 1985, McWhirter–Pike 1978) is found to state a noise-limited logarithmic capacity bound for symmetric systems: stop the runs that serve only the theorem (none of R1 to R7 does exclusively); reframe the paper around section 6 and the crossover, or switch.
- S-3. Budget: a run that exceeds twice the upper estimate of section 4 (R3 with g = 2: 10 h; R7: 12 h) is killed and reported as not completed; its predictions are "not scored". No smaller substitute is scored in its place.
- S-4. No further confirmatory runs are added after the first result of section 4 has been seen. Anything added later is exploratory.

## 10. Exploratory parts (no thresholds; results are labelled exploratory in the paper)

- E1. S1 slope coefficient for the window 10¹⁸ to 10²⁴ at 1024 → 2048 (pilot expectation 0.200 to 0.210; precision at L = 2048 unverified).
- E2. S2 at L = 256, 512 for g = 0.05 and 0.1 (position of the largest gain over the reversible chain).
- E3. Classical walks redone with sampling noise at fixed shots: persistent walk, biased ring, chain biased towards the injection site, one walker and finite density. No pilot exists for the persistent walk in this convention.
- E4. All fermion bilinears as readouts at L = 48, 64.
- E5. Sampled simulation at finite amplitude for channel A and W A at N = 4 (test of theory.md Proposition 6 beyond the pair seen in the pilot); degree-2 capacity of A against W A at N = 6.
- E6. One published protocol placed on the map (bound evaluated at its parameters).
- E7. Practical table with both shot-counting protocols (per measured step; per gate count).
- E8. Channel A at N = 10, seeds 2 and 3, if time allows.
- E9. Capacity against the ceiling when the reset state mismatches the fixed-point marginal.

## 11. Results file

Write results to `G/prereg_results.md` with: date, machine load, hashes, anchor values, the scoring table of section 8, the Deviations section, and the raw logs in `G/synthesis/runs/`.
