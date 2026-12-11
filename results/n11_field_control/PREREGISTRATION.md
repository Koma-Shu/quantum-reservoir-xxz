# Field-placement control at N=11: pre-registration

Written before any run of scripts/n11_field_control.py (only its self-test, which checks that a field
{5: lam} reproduces the standard single-defect features exactly, has been run).

## Hypothesis (from a perturbative analysis and an N=8 check; not yet tested at N=11)
At lambda=0, a non-input site sandwiched between two inputs follows nearly the same one-step local map as
the defect site 5, so their X/Z features are near-duplicates (replica degeneracy, wasted readout
directions).  A local field that distinguishes the two lifts the degeneracy at first order in lambda; by
the symmetry (u, lambda) -> (-u, -lambda) the lifted X/Z directions are even in u, which is where the
second-order capacity gain comes from.  The gain should therefore require a field *difference* between
the defect site and its replicas, not a field on site 5 as such.

## Design
Layouts (inputs on 4 and 6): tier 2 H08 (0,2,4,6,10), H15 (1,3,4,6,9), F2 (3,4,6,7,9);
tier 1 G3 (0,1,4,6,8), H01 (0,1,2,4,6), F6 (0,4,6,8,9); tier 0 control H12 (0,4,6,7,8).
lambda = 0.3, seeds 0 and 1, same protocol as scripts/n11_replica2.py.  Field conditions:
- single: +lam on site 5 (existing runs)
- same: +lam on site 5 and on every sandwiched site
- opp: +lam on site 5, -lam on every sandwiched site
- rep: +lam on every sandwiched site, none on site 5
- bulk (H12 only): +lam on site 2 (non-input, not sandwiched)
Metric: dIPC2 against the same layout and seed at lambda=0 (xfit, delays 1..8), mean over the 2 seeds.

## Claims (tier-1 and tier-2 layouts, 6 in total)
- F1: same/single ratio < 0.35 for every layout, and its mean < 0.25.
- F2: mean over layouts of (opp - single) >= 0.
- F3: mean rep/single ratio between 0.5 and 1.5.
- F4: H12 bulk dIPC2 < +0.25.
Delays 0..8 and per-component splits are reported but not tested.
