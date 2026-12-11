# Third test (binary sandwich rule): pre-registration

Written after the second test (PREREGISTRATION.md, evaluation.json) and before any lambda > 0 run of the
11 layouts below.  Only their lambda=0, seed-0 screening runs exist at this point.

## Background
In the second test the LOW/HIGH D1 groups coincide exactly with a geometric binary rule. Among the 17
H candidates, D1 is high if and only if some non-input site j != 5 has both neighbours j-1, j+1 as inputs
(a "sandwiched" site, the candidate replica of the defect site). The second test therefore could not
separate D1 from this rule.  Ablation also showed that most of the gain survives removal of all site-5
features, so we state the claim as a geometric condition, not as a mechanism.

Retrospective fit on the 17 layouts with inputs on 4 and 6 already run (lambda=0.3, xfit, delays 1..8):
- no sandwiched site: F1 +0.03, G1 +0.03, G2 +0.23, H04 +0.11, H12 +0.07, H16 +0.15 (6/6 below +0.25)
- sandwiched site: F2 +0.68, F5 +0.42, F6 +0.53, G3 +0.21, G4 +0.57, H02 +0.68, H06 +0.68, H15 +0.80,
  P1 +0.97, P2 +0.94, P3 +0.40 (10/11 above +0.25; G3 is the exception)
The thresholds below are the +0.25 of the second test, not re-tuned.

## Test set (out of sample)
The 11 H candidates not run at lambda > 0:
- no sandwiched site (N group): H03 (0,1,4,6,7), H10 (0,3,4,6,9), H11 (0,3,4,6,10), H13 (1,2,3,4,6)
- sandwiched site (S group): H01 (0,1,2,4,6), H05 (0,2,3,4,6), H07 (0,2,4,6,9), H08 (0,2,4,6,10),
  H09 (0,3,4,6,8), H14 (1,3,4,6,8), H17 (2,3,4,6,8)
Runs: lambda = 0, 0.3, 1 with seeds 0-3 (scripts/n11_replica2.py, same settings as the second test).

## Claims (metric: dIPC2 vs lambda=0, xfit, delays 1..8, mean over seeds 0-3, lambda=0.3)
- B1: each N layout has dIPC2 < +0.25.
- B2: each S layout has dIPC2 > +0.25.  (The count of S layouts above +0.25 is reported either way.)
- B3: mean(S) - mean(N) > 2 SE, with SE the between-layout Welch SE: sqrt(var_S/7 + var_N/4),
  var = sample variance (ddof=1) of the per-layout means.

## Exploratory (reported, not tested)
- Within all S layouts with inputs on 4 and 6 (old and new): Spearman of dIPC2 with D1 and with the
  smallest singular value of the standardized lambda=0 features.
- Block ablations at lambda=0.3: drop site 5; drop the sandwiched site(s); drop sites 4 and 6.
- lambda=1 results and the delays-0..8 window.

Evaluation script: scripts/mechanism/T9_sandwich_rule.py --evaluate (committed with this file).
