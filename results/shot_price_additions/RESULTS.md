# Results of the three exploratory additions

Exploratory. Criteria were fixed in `PROTOCOL.md` (hash and time in `results/protocol_sha256.txt`) before the runs. Not part of the main
registration. After the protocol was fixed and before the training runs, the code check printed population values for the regression target;
nothing was changed afterwards. S is shots per setting, n is copies of the state per data point or time step.

## Verdict table

| Criterion | Outcome |
|---|---|
| L: `xz` readout learns nothing of the even target at lam = 0 | pass: largest test R^2 over 105 fits is 9e-6 |
| H1: trained threshold within a factor 2 of the prediction | pass: 3 of 3 scored cells with a predicted threshold (ratios 0.76, 0.88, 0.90); the 4th predicts none and shows none |
| H2: trained gain within 0.02 of Phi, S >= 1e3 | pass: worst 0.0039 |
| H3: raw-variance law too early by more than 2 (`full`) | pass: 75 times too early |
| H4: same for classification accuracy | pass: threshold ratios 0.95 and 0.98 (`xz`); `full` predicts none; worst accuracy error 0.0015 |
| W: symmetry breaking worth its shots at equal n | **not met in any of 28 comparisons**; largest advantage 0.006 in R^2, 0.005 in accuracy |
| Addition 1: raw variance ranks the layouts (Spearman >= 0.8) | **no**: 0.54 (N = 5, 6 layouts), 0.79 (N = 7, 10 layouts) |
| Addition 3: optimal observable reaches half of the bound for *every* target, n s_1 <= 1 | **fail**: 13 of 453 target cells are below one half (smallest 0.36); medians 0.68 to 0.95 |

## Addition 2. Feature map with independent data features (`figures/fig_feature_map`)

**Setup.** N = 5, tau = 3, x1 on sites 0 and 4, x2 on 1 and 3, x3 on 2. Each feature sits on a mirror orbit, so the encoding is mirror invariant
for every x and all mirror-odd features vanish at lam = 0 (measured rms 1e-16). This is the case in which locking is a theorem.
With one independent feature per site the mirror acts on the data as x -> reversed x. The map is then covariant (defect 1e-16) but the odd
features are not zero (rms 0.22, against a mean standard deviation of 0.27 for the even ones): nothing is locked and no price is defined.
A symmetric chain is not by itself a locked one; the data must be written symmetrically.

**What is blocked.** With a trivial action no target is "mirror odd" as a function of x. `full` (X, Y, Z, ZZ) has at most 11 independent functions.
For `xz` (X, Z) the spin flip makes every zero-field feature an odd function of x, so all even targets have zero capacity at every S.
In that readout the unlocked features are orthogonal to the others by parity, so the overlap correction vanishes and the raw-variance law is
already right. Only `full` tests the correction. The `xz` target is thus fully blocked by theorem, the `full` target only partly.

**Threshold, regression y = sin(pi x1) x2 + x3^2** (gain 0.05 in test R^2; 5 data seeds, 3 shot draws, 16000 training points)

| readout | lam | predicted S* | trained S* (95 % bootstrap over seeds) | raw-variance law |
|---|---|---|---|---|
| full | 0.03 | none below 1e5 (5.3e5) | none | 7.1e3 |
| full | 0.1 | 4.8e4 | 3.6e4 (3.1e4 to 4.3e4) | 6.4e2 |
| full | 0.3 (not scored) | 4.9e3 | 3.2e3 (2.7e3 to 4.4e3) | 71 |
| xz | 0.03 | 7.1e3 | 6.3e3 (6.0e3 to 6.4e3) | 7.1e3 |
| xz | 0.1 | 6.4e2 | 5.7e2 (5.5e2 to 6.0e2) | 6.4e2 |

Trained thresholds are systematically a little early. For `xz` this is mostly interpolation on the coarse S grid (the prediction read on the same grid gives
6.4e3 and 5.7e2). For `full` it is the finite data sample: exact capacities on the inputs of each seed reproduce the trained gain to about 0.001
(`check_seed_spread.json`). Five seeds are few for a threshold on so flat a curve.

**Classification sign(x1 x2 + 0.3 x3).** `xz`: accuracy 0.700 at lam = 0 for every S from 1e3 on; gain of 0.02 predicted at 2.0e4 and 1.7e3 shots for lam = 0.03 and 0.1,
found at 1.9e4 and 1.7e3. `full`: 0.932 at lam = 0, the gain stays below 0.02 for lam <= 0.3.
For lam = 1 and `full` the accuracy threshold is missed (predicted 2.5e4, found 2.9e3; bootstrap 1.9e3 to 1.9e4): the gain curve is flat near 0.02. Not scored.

**Range.** At lam = 0.3 the first-order curve is still within 0.0081 of the trained gain. At lam = 1 it is off by up to 0.059.

**Is it worth the shots? Not here.** Mean test R^2 at equal copies:

| | n = 3e2 | n = 3e3 | n = 3e4 | n = 3e5 |
|---|---|---|---|---|
| lam = 0, X Y Z ZZ | 0.443 | 0.610 | 0.668 | 0.675 |
| best field (lam = 1), X Y Z ZZ | 0.496 | 0.686 | 0.757 | 0.796 |
| lam = 0, asymmetric encoding | 0.403 | 0.630 | 0.742 | 0.764 |
| lam = 0, XX and YY added, same shots | 0.550 | 0.737 | 0.782 | 0.790 |

- Against the same readout without field, a field always helps (+0.05 to +0.12), and the best value is always the largest on the grid.
  Small lam is a perturbative regime for theory, not a good operating point.
- Reading XX and YY correlators from shots already taken is better up to n = 9e4; at 3e5 the field is ahead by 0.006.
- For `xz`, measuring Y and ZZ as well at lam = 0 beats every field by 0.08 to 0.16 in R^2.
- Post hoc, population values only (`posthoc_combination.json`): on top of the XX, YY readout a field adds 0.005 at S = 1e4, 0.037 at S = 1e5 (lam = 1)
  and 0.089 at S = 1e6 (lam = 0.3). Symmetry breaking starts to pay once the cheaper observables are used up.
- Ridge regression on polynomials of the raw data reaches R^2 = 0.746 (degree 2) and 0.994 (degree 5), accuracy 0.964 and 0.972. The tasks are
  classically easy; they test the price formula, not usefulness.

**Paper value tau = 1** (3 seeds): near-null result as predicted. The largest eigenvalue of Sigma is 2e-4 for `full` and the regression gain never reaches 0.05.
All scored criteria pass, without testing a threshold.

## Addition 1. Layout map (`figures/fig_layout_map`)

All 7 (N = 5) and 15 (N = 7) layouts, 2 input seeds. Not admitted (trace distance after 300 steps above 1e-8): N = 5 (2); N = 7 (3), (0,6), (1,5), (2,4), (2,3,4).
They are drawn faint and excluded from the correlations.

- Two groups with nothing between them. If the sites that carry the field are *not* input sites, the cheapest direction costs 2.4e5 to 3.4e5 shots per setting
  at lam = 0.01 (admitted layouts). If they are, it costs 3.5e7 to 3e8, and 2e10 or more for the N = 7 layout that leaves only the centre undriven and for full driving.
- At lam = 0.03 six directions cost less than 1e6 shots in each admitted layout of the first group, none in the second.
- The raw variance also separates the groups, but by a factor 15 to 37 instead of 100 to 1200 (excluding the extreme layouts). It underestimates the price by 11 to 15 in the first
  group and by 46 to 640 in the second (up to 5e5 with full driving), and does not rank within groups.
- Seeds agree to 10 %. The formula matches directly computed U at lam = 0.01 to 9e-5 (admitted layouts), except full driving, where U itself is nearly zero (8 %).
- A reading, not tested: a driven field site is reset every step, so the effect of the field cannot build up there. Fields on other sites were not run.

## Addition 3. Optimal odd observables (`figures/fig_optimal_odd`)

N = 5, lam = 0.01 and 0.03. Observables built on one input sequence and evaluated on another, both orders.

- Per target the bound is nearly reached. For n s_1 <= 1 the optimal odd observable has a median of 0.68 to 0.95 of h_n(F); the X Y Z ZZ readout has 0.03
  (inputs 1, 3) and 0.001 to 0.003 (inputs 0, 2, 4). The declared "every target" criterion fails for 13 of 453 cells. For n s_1 >> 1 one observable falls behind, as the lower end
  of the attainment corollary allows.
- For the total, one odd observable aimed at the part the even features cannot predict, measured with half of the copies, gives 2.1 to 2.2 times the U of the Pauli readout with all copies for
  inputs (1,3), and about 1500 times for (0,2,4) (n = 3e3, lam = 0.01).
- The gap between n chi_o^2 and U of the Pauli readout there is 126 to 134 and 2.0e4. Overlap with the even features accounts for 3.6 to 3.7 and 2.4; using one observable
  instead of all directions for 8.0 and 2.7; the rest, about 4 and 3000, is the choice of local Pauli observables.
  So the very high price of edge-driven layouts is mostly a property of the readout, not of the state.
- Random mirror-symmetric product bases (200 draws) do not help much: median U is 1.2 times (inputs 1, 3) and 3 times (inputs 0, 2, 4) that of the Pauli bases at n = 3e3.
- Gain for a user is small. Moving half of the copies to the odd observable lowers the *total* capacity at small n. For (0,2,4) it raises it from n = 3e5 at lam = 0.01 (10.64 to 11.21) and from n = 3e4 at lam = 0.03 (9.77 to 10.12).
  For (1,3) it never helps on this grid.

## Checks

- Feature map against a density-matrix simulation: 2e-15; against the reservoir code in memoryless mode: 5e-15 (features), 1e-15 (noise).
- Phi against directly evaluated U, lam <= 0.03: agreement to 5e-5 in absolute value.
- Reservoir states against density-matrix propagation: 6e-15. Bound metric against a direct solve in the 480-dimensional odd operator space: 2e-12.
  Sampled variance of an optimal observable: ratio 0.998. One-copy capacity equals F to 1e-15.
- No optimal observable exceeds the bound evaluated on the same data (largest ratio 0.994). Ratios up to 1.10 against the cross-fitted F are estimation noise in F.

## Limits

- One Hamiltonian family, one field pattern (end sites), N = 5 for Additions 2 and 3. tau = 3 was chosen, blind to targets, because tau = 1 has no threshold in the shot window.
- Two targets. The unlocked part depends strongly on the target: at lam = 0.1, S = 1e5 the predicted gain of the degree-2 products ranges from 0.003 (x1 x3) to 0.34 (x2 x3) for `full`.
- Ideal gates and measurements. Finding the first-order response and the optimal observables experimentally also costs shots; that cost is not counted.
  The optimal observables are general five-qubit measurements.
- C_y = 0 is a statement on least squares, not on every biased linear classifier.
- The bound for the shared-shot Pauli readout is part (d) of the theorem; the ratios above use n chi_o^2 as the scale, as in the paper.
- The nonlinear-readout curve of the original specification was not run.

## Reproduce

Set `OMP_NUM_THREADS=1` and put this directory and the `src` directory of the reservoir package on `PYTHONPATH`.
`feasibility_spectrum.py`, `check_fmap.py`, `feature_map_study.py predict [tau]`, `feature_map_study.py train SEED [tau]`, `analyse_feature_map.py [tau]`,
`check_seed_spread.py`, `posthoc_combination.py`; `layout_map.py N SEED`; `check_odd.py`, `optimal_odd.py LAYOUT LAM`;
`analyse_layouts_and_odd.py`; `make_figures.py`.

## Notes added after an independent audit

- Protocol, code and results were committed together, so the claim that the criteria were fixed first rests on the time stamp in `results/protocol_sha256.txt`, not on the repository history.
- The bootstrap intervals resample only five data seeds and are rough. The predicted threshold lies outside the interval in the regression cells; the trained thresholds are 10 to 24% early in the scored cells, inside the declared factor of 2.
- The largest advantage of a field over the alternatives is 0.0064 in R^2 and 0.0054 in accuracy.

## Later small checks (exploratory, after the audit)

- **Difference step** (`step_size/`, N = 9, inputs (1,3,5,7), sequence 0, lambda = 0.01 and 0.03, S >= 100): the worst relative error of the first-order predictor of U is 9.5e-4, 9.3e-4, 9.1e-4 and 8.0e-4 for h = 0.001, 0.002, 0.003 (registered) and 0.006. The predictor changes by at most 1.6e-4.
- **Rank condition at N = 7** (`rank_condition/`): the criterion fixed first (sorted new eigenvalues proportional to lambda^2 within 5%) is met for inputs (1,3,5) and missed for (0,2,4,6), where new and old eigenvalues cross. A follow-up with the Schur complement on the zero-field kernel shows the lambda^2 law in both layouts.
