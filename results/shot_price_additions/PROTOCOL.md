# Protocol for three exploratory additions

Status: exploratory. Declared before the runs described here. Not part of the main registration, no overlap with its systems.

What was seen before this text was fixed: `results/feasibility_spectrum.json` only (data seed 990, spectra of A and Sigma
for five evolution times, no target evaluated). It was used to choose tau = 3 and the range of lambda.
With tau = 1, the value of the paper, the largest eigenvalue of Sigma for the full readout is 2.0e-4, so the cheapest
direction costs 5e5 shots per setting at lambda = 0.1, outside the shot window. tau = 1 is run as a secondary system.

## Addition 2. Feature map with independent data features

### System and the role of the symmetry
N = 5, data x = (x1, x2, x3) independent and uniform on [-1, 1]. Every site starts in |+i> and is rotated about x by the
angle of its feature: x1 on sites 0 and 4, x2 on 1 and 3, x3 on 2. Then exp(-i tau H), H the XXZ chain (Delta = 0.5) with
fields +lam/2 and -lam/2 on the end sites. No reset, no memory.

The mirror R can act on data in two ways.
- *Trivially* (used here). Each feature sits on a mirror orbit, so |phi(x)> is R-invariant for every x and
  rho_0(x) = R rho_0(x) R. Every R-odd feature is zero for every x at lam = 0: locking is a theorem and U is defined.
- *As x -> reversed x* (one independent feature per site). Then rho_0(Rx) = R rho_0(x) R. R-odd observables are
  reversal-odd functions of the data and do not vanish. Nothing is locked for a readout with single-site Paulis.
  This case is computed only to show the difference; no price is defined for it.

Which targets are blocked? With a trivial action every function of x is R-invariant, so "mirror-odd target" has no meaning
in terms of the data. Two statements are theorems at lam = 0:
- readout `full` (X, Y, Z, nearest-neighbour ZZ; 3 settings, 19 features): at most 11 independent functions, and at most
  5 of them even in x. The blocked part of a target is its component outside the span of the 11 R-even features.
- readout `xz` (X and Z single-site; 2 settings, 10 features): the global spin flip P maps x to -x, X and Z are P-odd.
  So all features at lam = 0 are odd functions of x and C_y = 0 for *every* target that is even in x, at every S.
  With opposite fields RP remains a symmetry at every lam: R-even X, Z combinations stay odd in x, R-odd combinations
  (zero at lam = 0) are even in x. An even target can only be reached through the R-odd, unlocked features.
  In this case B = Cov(e, a) = 0 by symmetry, so the overlap correction is absent. Exact blocking of a target class and a
  test of the overlap correction exclude each other; hence two readouts.
Caution: C_y = 0 is a statement on least squares. A biased linear threshold can still beat 50 % on an even label.

### Targets (taken from the specification written before any computation on this system)
- regression: y = sin(pi x1) x2 + x3^2, standardised (even in x: fully blocked for `xz`)
- classification: label sign(x1 x2 + 0.3 x3) (mixed parity: partly learnable without symmetry breaking)

### Runs
tau = 3; lam in {0, 0.03, 0.1, 0.3, 1}; S in {1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5} per setting, multinomial shots for training and
test data; data seeds 0-4, 3 shot draws each; n_train = 16000 (also 1000 and 4000), 16000 test points; ridge penalty from
the last quarter of the training set, refit on all. Score: test R^2 (not clipped), test accuracy.
Prediction: Phi_y from zero-field features, first-order responses (central difference, +-0.003) and zero-field noise,
on 50000 independent data points (seed 777). Nothing fitted. For accuracy: least-squares weights and the Gaussian
readout noise from the same first-order objects.

### Hypotheses and criteria (scored for lam = 0.03 and 0.1; lam = 0.3 and 1 are descriptive)
S*(delta) is the shot number at which the gain over lam = 0 crosses delta, interpolated linearly in log S; measured on the
mean over seeds and draws.
- L (locking): trained R^2 of `xz` at lam = 0 is below 0.01 at every S.
- H1 (threshold, regression): delta = 0.05. S*(trained) / S*(predicted) in [1/2, 2] in every scored cell with predicted S* in
  [2e2, 5e4]. If Phi stays below delta in the window, the trained gain must stay below 0.07.
- H2 (curve, regression): |trained gain - Phi| <= 0.02 for all S >= 1e3, n_train = 16000.
- H3 (overlap needed): for `full`, the raw-variance law puts S* too early by more than a factor 2 where it is defined.
- H4 (classification): same as H1 for the accuracy gain with delta = 0.02, and |accuracy - predicted| <= 0.01 for S >= 1e3.
- W (worth): at equal total copies n, symmetry breaking is "worth its shots" if the best lam > 0 beats the best alternative
  without symmetry breaking by more than 0.02 in R^2 (or accuracy). Alternatives, all with lam = 0: (a) same readout;
  (b) the same X, Y, Z shots with nearest-neighbour XX and YY added; (c) an encoding that is itself asymmetric
  (x1, x2, x3 on sites 0, 1, 2, the others left in |+i>); (d) for `xz`: spend the copies on the full readout.
  No expectation is declared; a negative outcome is to be reported as such.
A polynomial ridge regression on the raw data is quoted as a classical reference. No quantum advantage is claimed.

### Code checks
Pure-state code against a density-matrix simulation with matrix exponentials; against the published reservoir code in its
memoryless mode; sampled covariance against the exact one; Phi against directly evaluated U at small lam.

## Addition 1. Layout map
XXZ reservoir of the paper (tau = 1), all mirror-symmetric input layouts, N = 5 (7) and N = 7 (15), opposite fields, input seeds 0
and 1, T = 4000, washout 300, features at lam = 0 and +-0.003. Admission: trace distance between two initial states below 1e-8
after 300 steps at lam = 0 and 0.3. Per layout: eigenvalues of A and Sigma at S = 1e4 and 1e8 with cross noise.
Question: does the raw variance rank the layouts? Criterion: yes if the Spearman correlation between the largest
eigenvalues of A and Sigma is at least 0.8 for both N. Verification: formula against directly computed U at lam = 0.01.

## Addition 3. Optimal odd observables
Reservoir N = 5, inputs (1,3) and (0,2,4), tau = 1, opposite fields, lam = 0.01 and 0.03, T = 4000 histories per sequence.
Observables are constructed on one input sequence and evaluated on another. Compared with the bound of the unlocked sector:
the product readout of the paper; the optimal odd observable per target; the leading 1, 2, 4 odd eigen-observables;
the same after removing the part predictable from the even features; 200 random mirror-symmetric product bases.
Criterion: "the gap is a property of the readout" if the optimal observable reaches at least half of the bound h_n(F) for
every degree-1 and degree-2 delay target whose F is above the finite-sample floor, for n s_1 <= 1.
The nonlinear-readout curve of the specification is not attempted.
