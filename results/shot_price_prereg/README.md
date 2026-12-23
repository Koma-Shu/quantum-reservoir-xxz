# Shot price of symmetry breaking: registered study

`PREREGISTRATION.md` was committed before any N = 9 or N = 11 run. In it, WORKDIR is this folder and REPO is the repository root.
The theory note it cites (`theory_final.md`) is not included here; its sha256 is
`8c93611e0dae1293143d8c7bf5717ddaa5505cc5d24ca8bde8a334a3619665d0`.
The pilot files (N = 5, 7) can be regenerated with `scripts/shot_price_study.py`; their scores are in `final/pilot_score.txt`.

## Main run (N = 9 and 11, trained readout), 2026-12-22

Files in `main/`: raw JSON output, `verdict.txt` (written once by the frozen `final/score.py`), run log, sha256 of the feature files.

- 12 of the 13 capacity and rank rows pass in every admitted system.
- **P4 for degree-2 targets fails**: N = 11, inputs (0,2,4,6,8,10), 3 of 9 cells, worst 4.3% against the 2% threshold. As registered, the word "collapse" is not used.
- E4a and E4b pass in all four runs of the trained readout.
- Not admitted, not scored for the verdict: (0,1,7,8) at N = 9 and (0,1,2,8,9,10) at N = 11 (echo-state distance about 5e-5 after 300 steps).
- The original first-order prediction P1 of the gain (descriptive) fails for the admitted edge-input layouts: worst 14.6% (N = 9) and 20.8% (N = 11).
- Code checks K1 to K4 and K8 show no violation. K6 and the generality systems have not been run yet.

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
| Circuit (0,2,5,7), no noiseless unlocking | PASS | PASS / PASS | **FAIL** (2 of 66 cells, 2.4%) / PASS | PASS (by construction) |

- In double precision the circuit with inputs (0,2,5,7) fails H1 total, H2 total and H2 degree 2 (rounding-limited), and K8 is recorded as rounding.
- The two failing H2 cells of that layout remain at 70 digits for U and g. The predictor itself was not recomputed, so its own rounding is not excluded; the verdict stays FAIL.
- The two TFIM failures were expected from the N = 5 debug runs (A4) and are scored as registered.
