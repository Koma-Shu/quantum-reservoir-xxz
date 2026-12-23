# Shot price of symmetry breaking: registered study

`PREREGISTRATION.md` was committed before any N = 9 or N = 11 run. In it, WORKDIR is this folder and REPO is the repository root.
The theory note it cites (`theory_final.md`) is not included here; its sha256 is
`8c93611e0dae1293143d8c7bf5717ddaa5505cc5d24ca8bde8a334a3619665d0`.
The pilot files (N = 5, 7) are in `pilot/`; their scores are in `final/pilot_score.txt`.

How to reproduce the verdicts, tables and figures: [REPRODUCE.md](REPRODUCE.md).

## Main run (N = 9 and 11, trained readout), 2026-12-22

Files in `main/`: raw JSON output, `verdict.txt` (written once by the frozen `final/score.py`), run log, sha256 of the feature files.

- 12 of the 13 capacity and rank rows pass in every admitted system.
- **P4 for degree-2 targets fails**: N = 11, inputs (0,2,4,6,8,10), 3 of 9 cells, worst 4.3% against the 2% threshold. As registered, the word "collapse" is not used.
- E4a and E4b pass in all four runs of the trained readout.
- Not admitted, not scored for the verdict: (0,1,7,8) at N = 9 and (0,1,2,8,9,10) at N = 11 (echo-state distance about 5e-5 after 300 steps).
- The original first-order prediction P1 of the gain (descriptive) fails for the admitted edge-input layouts: worst 14.6% (N = 9) and 20.8% (N = 11).
- Code checks K1 to K4 and K8 show no violation. K6 and the generality systems were run later (next section).

## Bound stage and generality systems, 2026-12-23

Files in `ext/`. The amendment (Section 14 of the registration) was committed before these runs.

- K6: no violation of any bound at N = 9 (inputs (1,3,5,7) and (0,2,4,6,8), T = 1000). This is a code check, not evidence.
- Verdicts with the 70-digit evaluation of U and g (rule A2). H1 and H2 rows give total / degree 2.

| System | E1a | H1 | H2 | P3 |
|---|---|---|---|---|
| TFIM (1,3,5) | **FAIL** (4, not 15) | PASS / PASS | PASS / PASS | **FAIL** (6 of 6 cells, 1.57) |
| TFIM (0,2,4,6) | **FAIL** (4, not 15) | PASS / PASS | PASS / PASS | PASS |
| Random-bond XXZ (1,3,5) | PASS | PASS / PASS | PASS / PASS | PASS |
| Random-bond XXZ (0,2,4,6) | PASS | PASS / PASS | PASS / PASS | PASS |
| Circuit (1,3,4,6) | PASS | PASS / PASS | PASS / PASS | PASS |
| Circuit (0,2,5,7), no noiseless unlocking | PASS | PASS* / PASS* | **FAIL** (2 of 66 cells, 2.4%) / PASS | PASS (by construction) |

- In double precision the circuit with inputs (0,2,5,7) fails H1 total, H2 total and H2 degree 2 (rounding-limited), and K8 is recorded as rounding.
- The two failing H2 cells of that layout remain at 70 digits for U and g. The cause is rounding of the double-precision predictor: in 256-bit arithmetic the error in these two cells is 5e-6 and no cell fails (`audit/`, made after the scoring). The verdict stays FAIL.
- The two TFIM failures were expected from the N = 5 debug runs (A4) and are scored as registered.
- *H1 of that layout is scored on 60 of 66 cells (total) and 8 of 66 (degree 2). The skip of total cells with U <= 1e-9 is in the hashed `score.py` but not in the text of Section 5. By the text alone one more cell (1.10% against 1%) would fail, for the same rounding reason.

## Notes from the independent audit (`audit/AUDIT.md`)

- A scorer written from the registration text reproduces every verdict row; an independent density-matrix simulation agrees with the features to 1e-14.
- 39 of the 99 H1/H2 cells per system (26 of 66 for the generality systems) have lambda = 0.003, which equals the difference step. They test only the truncation of the capacity functional. The effective count is 60 (40). All worst values come from lambda = 0.03.
- The non-admitted layout (0,1,2,8,9,10) at N = 11 also misses P4 (total: 5 of 6 cells, up to 75%; degree 2: 4 of 6, up to 69%).
- E4a passes with little room at lambda = 0.01, S = 1e5: the trained gain is systematically below the population gain (up to 0.76 of the tolerance; 0.89 in a replication with other shots). E4b is a weak test.
- The second stage started at 23:54:45 on 2026-12-22, three seconds after its commit.
