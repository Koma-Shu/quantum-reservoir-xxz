# Second replica test: pre-registration

Written before any of the H01-H17 layouts below has been simulated.

## Background
The first test (G1-G4, results/mechanism/T6_replica_prediction.json) refuted the quantitative D1 line
and the claim "replica implies a large gain".  What survived is a weaker, ordinal claim at lambda=0.3:
among layouts with inputs on both defect neighbours (sites 4 and 6), layouts without a replica of the
defect site gain little, and layouts with a strong replica gain more on average.

## Candidates
All 17 mirror-asymmetric 5-input layouts with inputs on 4 and 6 (defect 5) not run before, mirror images
identified (scripts/n11_replica2.py, H01-H17).

## Selection rule (fixed now)
1. Run lambda=0, seed 0 for all 17 candidates.
2. Compute D1 on seed 0 exactly as in scripts/mechanism/T6_replica_prediction.py (X_5 and Z_5 regressed on
   the X and Z features of sites |j-5| >= 2; -log10(1-R^2), averaged over X_5 and Z_5).
3. LOW group = the 3 candidates with the smallest D1; HIGH group = the 3 with the largest D1.
   Ties are broken by layout name.
4. Run the 6 selected layouts at lambda = 0, 0.3, 1 with seeds 0-3.

## Claims (metric: dIPC2 vs lambda=0, xfit estimator, delays 1..8, mean over seeds 0-3, lambda=0.3)
- C1: each LOW layout has dIPC2 < +0.25.
- C2: mean(HIGH) - mean(LOW) > 0, with the difference larger than twice its standard error
  (SE from the per-layout seed SEs, combined in quadrature, divided by 3).
No quantitative calibration (no line fit) is pre-registered.

## Reported but not tested
lambda=1 results, the delays-0..8 window, the std estimator, and the per-layout D1 values.
