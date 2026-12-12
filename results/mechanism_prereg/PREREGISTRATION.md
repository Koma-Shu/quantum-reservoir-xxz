# Pre-registration: near-duplicate-partner mechanism of the weak-field IPC2 gain

Script: `scripts/mechanism_prereg.py`. This text and the script are committed before stage 1. `predictions.json` is committed before any lambda > 0 simulation of this study. Background: `results/replication_specificity/` (all claims passed) and its review, which found that the "sandwiched" rule is sufficient but not necessary, that the mechanism was inferred and not tested, and that the decoy sites almost never had a similar partner.

## 1. Hypothesis

At lambda = 0.1 (Delta = 0.5, J = tau = theta = 1, T = 2000, noiseless readout), a z field on one non-input site s raises IPC2 **if and only if** s has a near-duplicate partner at zero field, as measured by the fixed index of section 3, computed from lambda = 0 features only. Equal same-sign fields on s and its partner cancel the gain. A same-sign field on a site that is not a partner of s does not cancel it, even when that site has a near-duplicate of its own.

The claim is about redundancy of readout signals as measured by this index. It is not a claim about spectral degeneracy.

## 2. Common protocol (unchanged from the earlier study)

- Open XXZ chain, reset injection of the same input on all input sites, readout X, Y, Z per site and ZZ per bond (4N-1 features), i.i.d. uniform input.
- Simulation by `make_qrc` / `make_propagator` of `scripts/replication_specificity.py` (imported).
- Estimator: `capacities()` of `scripts/n11_replica2.py` (xfit, delays 1-8, ridge 1e-3, washout 100, 70/30 split).
- Metric: dIPC2 = IPC2(condition) - IPC2(no field), same layout and seed. "Mean" is over seeds 0-3; differences are paired by seed.
- Field strength 0.1 only. All fields have the same sign.
- Condition labels: `zero`, or `f` followed by the field sites, e.g. `f4`, `f4_5`.

## 3. Similarity index (fixed here)

For a layout with non-input sites S, and s, t in S, s != t:

- **u(s|t)** = mean over a in {X, Y, Z} of [residual variance of a_s after ordinary least squares on (1, X_t, Y_t, Z_t)] / var(a_s). A component with variance below 1e-12 is dropped.
- Rows 108 to 1999 of the lambda = 0 feature file (the rows the estimator uses), then the mean over seeds 0-3. Q1 uses its three existing zero-field files (seeds 0-2) and is frozen at that value.
- **u(s)** = min over t of u(s|t). Primary partner t1(s) = the minimising t.

| Class | Condition | Prediction for a single-site field on s |
|---|---|---|
| SIMILAR | u(s) <= 0.02 | mean dIPC2 >= +0.15, and > 0 in all four seeds |
| GREY | 0.02 < u(s) < 0.05 | none; reported only |
| DISSIMILAR | u(s) >= 0.05 | mean dIPC2 <= +0.10 |

- **Cluster**: connected component (two or more sites) of the graph on S with an edge s-t when u(s|t) <= 0.02 or u(t|s) <= 0.02. Representative = member with the smallest u(s) (tie: smaller index).
- **Clean pair**: two sites with u(s|t) <= 0.02 and u(t|s) <= 0.02, and u >= 0.05 in both directions between either of them and every other non-input site.
- **Sandwiched site**: both neighbours are input sites (the earlier rule). A pair or cluster is **non-sandwiched (NS)** if at least one member is not sandwiched.
- **Local signature** of a site: distance to the nearest input on each side (capped at 3; "e" if the chain end comes first), unordered, together with N.

Stage 1 also records, per site, the competitor predictors: total variance of X, Y, Z; distance to the nearest input; number of input neighbours; sandwich flag; joint index (variance of X, Y, Z of s not explained by all other non-input sites together).

**Calibration.** The index definition, the thresholds 0.02 and 0.05 and the grey band were set using existing data only, and after seeing all existing gains. Nothing about them is blind. Over 88 existing single-site-field points at lambda = 0.1 (N = 7, 8, 9, 11): u <= 0.02 gives 46 points with gains +0.266 to +0.842; u >= 0.05 gives 37 points with gains -0.213 to +0.071; the grey band holds 5 points with mixed outcomes (N9_12357 site 0, u = 0.030, +0.464; N9_01357 site 4, 0.031, +0.218; an exploratory N=8 site, 0.037, +0.274; H15 site 8, 0.035, -0.035; G3 site 3, 0.0499, +0.025). A single 5% cut does not separate the data once N = 11 and N = 8 are included; this is why a grey band is declared. The counter-example of the review (H15 site 8) lies in the grey band by a choice made knowing that point. The upper cut is within 0.0001 of a known no-gain point; for that reason DISSIMILAR sites with u in [0.05, 0.15) are graded on their own (P2-near). No index value of any new layout was computed before this text was fixed.

## 4. Layouts and field sites

| Part | Layouts | Single-site field on | Blind |
|---|---|---|---|
| N8 | 28 new: all 32 mirror classes of 4-input sets on the N = 8 chain (lexicographically smaller tuple; mirror-symmetric sets dropped) minus the four exploratory layouts (0,2,3,5), (0,1,3,5), (0,2,4,6), (0,3,5,6) | all 4 non-input sites | yes |
| N10 | 16 new 5-input layouts on the N = 10 chain, listed below | all 5 non-input sites | yes |
| E | 22 layouts of the earlier study at N = 9 and N = 7 | every non-input site that never carried a single-site field (42 sites) | yes |
| EX | N9X_0257 | sites 3 and 8 | no (pilot, section 9); reported only, in no claim |
| F | four existing N = 11 layouts: F8 (1,3,7,9,10), Q1 (1,3,4,7,9), F4 (1,2,4,7,9), F1 (0,3,4,6,7) | F8: 4, 6, 2. Q1: 0, 10, 2, 5, 6. F4: 5, 6. F1: 1, 2 | yes at lambda = 0.1; chosen by hand with the index known |
| TF (tail) | H15 (1,3,4,6,9) | site 7 | yes |
| T8 (tail) | four 3-input N = 8 layouts: positions 3, 10, 17, 24 of the 28 mirror classes in lexicographic order: (0,1,5), (0,2,7), (0,5,6), (1,3,6) | all 5 non-input sites | yes |

**N10 rule (geometry only).** Take the 126 mirror classes of 5-input sets. Signature = (shorter edge run, longer edge run, sorted interior run lengths) of the non-input runs. Keep signatures with (interior runs of length 1 or 2) + (edge runs of length exactly 1) >= 2: 16 of 27. Per signature take the class at 0-based position floor(n/2) in lexicographic order. Result, in this order: (0,2,4,7,9), (0,2,3,5,9), (0,2,3,6,9), (0,2,4,6,8), (0,2,4,7,8), (0,2,3,4,8), (0,3,4,5,8), (0,2,4,5,7), (0,2,3,4,7), (0,2,3,4,6), (1,3,4,6,8), (1,2,4,7,8), (1,2,3,7,8), (1,3,4,5,7), (1,2,5,6,7), (1,2,4,5,6).

Because every non-input site of the new layouts is fielded, there is no selection on the index in Parts N8, N10 and T8.

**Classes of the existing layouts (fixed now; stage 1 recomputes them and stops on any difference).**

| Class | Sites (u, partner) |
|---|---|
| SIMILAR, Part E (4) | N9X_01368 site 5 (8.0e-5, 4; NS); N9_01357 sites 2 and 6 (7.5e-3, each other); N9_02357 site 6 (7.6e-3, 4) |
| GREY, Part E (2) | N9_02357 site 1 (0.022, 4); N9_12357 site 8 (0.029, 0) |
| DISSIMILAR, Part E (36) | near band: N9X_02368 site 5 (0.059); N9_0357 site 1 (0.093); N9_01358 site 7 (0.093); N9_0356 and N9_03567 sites 1, 2 (0.098-0.099); N9_02358 site 6 (0.099). The other 28 sites have u between 0.23 and 0.83 |
| SIMILAR, Part F (10) | F8 sites 4, 6 (4.6e-4, each other; NS) and 2 (6.6e-3, 8); Q1 sites 0, 10 (7.3e-4, each other; NS, chain ends) and 2 (5.7e-3, 8); F4 sites 5, 6 (3.3e-4, each other; NS); F1 sites 1, 2 (0.0136, each other; NS) |
| DISSIMILAR, Part F (2) | Q1 sites 5, 6 (0.057; same local motif as F4 sites 5, 6) |
| GREY, tail | H15 site 7 (0.035, partner 8) |
| EX | N9X_0257 site 3 SIMILAR (6.0e-4, 4), site 8 DISSIMILAR (0.23) |

The complete list per site is the table `FROZEN_COMPACT` in the script.

## 5. Multi-site conditions

| Role | Field | Use |
|---|---|---|
| same(C) | +0.1 on every site of cluster C | cancellation |
| cross(a, b) | +0.1 on a and b, representatives of two different clusters | partner specificity |
| triple(a, a', b) | +0.1 on both sites of clean pair A = {a, a'} and on b, representative of another cluster | partner specificity |
| grey(s, t1(s)) | +0.1 on a GREY site and its primary partner | reported only |

**Automatic rule (Parts N8, N10, E, EX).** Per layout, clusters are ordered: clean pairs first, NS before sandwiched, then by u of the representative. Conditions are created in this priority order:

1. same(C) for clean NS pairs;
2. cross(a, b) for the first two clusters of a layout with at least two clusters;
3. triple(a, a', b) for the same two clusters, if the first is a clean pair;
4. same(C) for clean sandwiched pairs;
5. same(C) for other clusters (reported only);
6. grey(s, t1(s)) for every GREY site (reported only).

A condition whose field set equals an earlier one of the same layout is not repeated. Caps on new multi-site conditions: 40 in Part N8, 24 in Part N10, at most 6 triples in each. The caps are filled tier by tier, within a tier in the listed layout order. Parts E and EX have no cap; conditions whose feature files exist from the earlier study are reused and their units are not blind. T8 has no multi-site condition.

**Fixed list (Parts F, TF).** F8: same{4,6}, cross{4,2}, triple(4,6,2). Q1: same{0,10}, cross{0,2}. F4: same{5,6}. F1: same{1,2}. H15: grey{7,8}.

**Known now for Part E** (index from existing files): new conditions are same{4,5}, cross{5,7} and triple(5,4,7) in N9X_01368; same{4,6} and grey{1,4} in N9_02357; grey{4,2} in N9_01357; grey{0,8} in N9_12357.

## 6. Two-stage protocol

1. **Commit A**: this text and the script. Allowed before it: `--selftest` (at most 40 steps, throwaway seeds >= 1000), `--list` (existing files only), `--smoke` (one N = 7 job on seed 1000 written outside the repository, no capacity computed), and runs with random numbers in place of the simulation, written outside the repository.
2. **Stage 1** (`--stage1 --workers 4`): zero-field runs of the 48 new layouts, seeds 0-3, plus Q1 seed 3 (193 jobs). The script computes the index, classes, clusters, units and competitor predictors, verifies every reused feature file by re-simulating its first 25 steps, applies the budget rule, and writes `predictions.json` with the full stage-2 job list. No capacity is computed. It refuses to run if the script, `src/` or this text has uncommitted changes, or if `predictions.json` exists.
3. **Commit B**: `predictions.json` (and the log).
4. **Stage 2** (`--stage2 --workers 4`): all lambda = 0.1 jobs of `predictions.json`. It refuses to start unless `predictions.json` is committed and unchanged, `scripts/`, `src/` and this text are unchanged, and the sha256 of the script files equals the values recorded at stage 1. Existing files are skipped; a crashed job is re-run unchanged.
5. **Analysis** (`--analyse`): same guards; refuses while any job file is missing or if `evaluation.json` exists. It is run once.
6. **Commit C**: `evaluation.json` and `run.log`.

**Budget rule (wall-clock time only, decided in stage 1 before any capacity exists).** Job order in stage 2: N8, E, EX, F, N10, tail (TF, T8); seed-major within a block. Projected time = (stage-1 job seconds + sum over stage-2 jobs of the per-job estimate) / 4. Estimates: new layouts, the mean measured stage-1 time of that layout; N = 9, 40 s (5 non-input sites) or 21 s (4); N = 7, 7 s; N = 11, 200 s. If the projection exceeds 4.5 h, the tail is dropped as a whole; if it still exceeds 4.5 h, N10 layouts are dropped from the end of the listed order until it does not. Dropped layouts are recorded in `predictions.json` and appear in no claim. After that the run goes to completion; no claim is evaluated on a partial run.

## 7. Claims

**Units and scopes.** A site unit is one fielded site; a pair unit is one clean pair; cross and triple units are single conditions. Only blind units enter claims. Every claim is graded in these scopes:

- **headline**: Parts N8 and N10 (new sizes, no selection on the index, index unknown when this text was fixed);
- **pooled**: all blind units (Parts N8, N10, E, F and the tail if run);
- per N, per part, and pooled without the two partly informed sites (Q1 site 5, F4 site 5).

The headline scope decides the reading. The pooled scope and the per-part grades are reported next to it; Parts E and F were chosen with the index known.

**Grading.** A claim over n units is **pass** with no failing unit, **pass with named exceptions** when the number of failing units is within the allowance, **fail** otherwise, and **untested** when n is below the stated minimum. Allowance "1/20": floor(n/20). Allowance "one": one unit if n >= 6, else none.

### Primary

| Claim | Units | Criterion per unit | Minimum n | Allowance |
|---|---|---|---|---|
| P1 sufficiency | SIMILAR sites | mean single >= +0.15 and single > 0 in all four seeds | 3 | 1/20 |
| P1-NS | SIMILAR sites that are not sandwiched | same | 6 | 1/20 |
| P2 necessity | DISSIMILAR sites | mean single <= +0.10. Any DISSIMILAR site with mean single >= +0.15 makes the claim fail regardless of the allowance | 3 | 1/20 |
| P2-near | DISSIMILAR sites with 0.05 <= u < 0.15 | mean single <= +0.10 | 6 | one |
| P3 cancellation | clean pairs {s,t} with a new same condition | min(single(s), single(t)) > 0; same <= 0.25 x min(single(s), single(t)); single - same > 0 in all four seeds for both sites | 3 | one |
| P3-NS | clean NS pairs | same | 5 | one |
| P4-cross | cross units (two different clusters) | cross(a,b) >= 0.80 x max(single(a), single(b)), and that maximum > 0 | 4 | one |
| P4-triple | triple units | abs(triple(a,a',b) - single(b)) <= max(0.25 x single(b), 0.10) | 3 | one |
| P5 direct lifting | clean pairs with a new same condition | u(s\|t) under single(s) >= 1.3 x its zero-field value and u(t\|s) under single(t) >= 1.3 x its zero-field value; both directions under same within 0.8-1.2 x the zero-field value (seed means, rows 108 onward) | 3 | one |
| P6 same motif, opposite index | within each local signature, the SIMILAR sites and the DISSIMILAR sites, each sorted by listed layout order and site, are paired in order | SIMILAR member >= +0.15 and DISSIMILAR member <= +0.10 | 5 | one |

P4 is **pass** if both parts pass, **fail** if either fails, **partly tested** if exactly one part is untested, **untested** if both are.

P2 is one-sided: the claim is about gain. Negative values are reported.

A pair unit of Part E may use a single-site run of the earlier study for one member (N9X_01368 site 4, +0.42, known). The unit counts as blind because its same condition is new.

### Secondary

| Claim | Statement |
|---|---|
| S1 competitors | Over non-GREY blind sites of the headline scope, with "gain" = mean single >= +0.15: AUC of the index >= 0.95, and it exceeds the AUC (taken in its better direction) of total variance, distance to the nearest input, number of input neighbours and the sandwich flag by at least 0.10 each. Otherwise the index is reported as not separated from the named predictor. The AUC of the joint index is reported. |
| S2 high-variance negatives | Headline DISSIMILAR sites in the top quartile of total variance among fielded sites of the same N: mean single <= +0.10 (allowance one). |
| S3 two-sided cancellation | Blind clean pairs: abs(same) <= max(0.25 x min single, 0.10) (allowance one). |
| S4 graded relation | Spearman(u(s), mean single(s)) over all blind sites <= -0.6. |
| S5 single cut | Confusion matrices of "u <= cut" against "gain >= +0.15" for the cuts 0.05 and 0.032, GREY sites included. Reported. |
| S6 index stability | The class from seeds 0-1 alone equals the class from seeds 2-3 alone for at least 95% of the non-input sites of the new layouts. |
| S7 joint index | u, joint index and gain of every DISSIMILAR site with mean single > +0.10. Reported. |
| S8 grey band | Fraction of fielded headline sites in the GREY class. If it exceeds 25%, the "iff" is stated as untested in that range. |

Reported, not tested: GREY sites (single, grey condition); same(C) of non-clean clusters; additivity gap cross - single(a) - single(b); baseline IPC2; feature rank; every N9X_0257 result; every non-blind unit.

## 8. Pre-specified reading

| Outcome (headline scope) | Reading |
|---|---|
| P1, P1-NS, P2, P2-near, P3, P3-NS, P4, P5 pass (exceptions named) | The fixed zero-field index predicts where a weak field gives gain, on new sizes and non-sandwiched geometries, and cancellation is partner-specific. "Near-duplicate partner" replaces "sandwiched". |
| P1 fails | A near-duplicate by this index is not sufficient. |
| P1 passes, P1-NS fails | The index adds nothing beyond the sandwich rule for sufficiency. |
| P2 or P2-near fails | The "only if" direction is false for this index: gain exists without a single-site near-duplicate. S7 says whether a joint (multi-site) redundancy could account for it. |
| P3 or P3-NS fails | The gain at similar sites does not depend on the field difference within the pair outside sandwiched pairs. |
| P4 fails | Cancellation is not partner-specific, or lifted pairs are not independent. |
| P5 fails with P1-P3 passing | The behavioural pattern holds but the index does not show the lifting directly. |
| P6 fails | The local motif, not the index, may determine the outcome. |
| S1 fails | The index is not shown to predict better than the named simpler predictor. |
| S3 fails with P3 passing | Equal fields on a pair have an effect of their own (negative dIPC2); "cancels" must be worded as one-sided. |
| A claim untested | The corresponding issue stays open; this is stated and not read as support. |

Sufficiency alone (P1) is weak evidence for a mechanism, because the index and IPC2 are functions of the same feature matrix. The informative claims are P2, P2-near, P3-NS, P4, P5 and P6. The GREY band is excluded from the "iff" by construction; the number of sites in it is reported (S8).

## 9. Known before the run

- **Index, thresholds, grey band**: tuned on all existing gains (section 3).
- **Pilot on N9X_0257** (seeds 0-1, lambda = 0.1, run while designing this study, files not kept in the repository): single(3) +0.30 / +0.20; same{3,4} -0.18 / -0.18; opposite fields on {3,4} +0.51 / +0.47; cross{6,4} +0.68 / +0.75; cross{1,4} +0.58 / +0.71; single(8) +0.03 / +0.00. This layout is excluded from every claim. The pilot same value already violates S3 for that layout.
- **Thresholds set knowing existing or pilot values**: 0.25 (existing same/single of clean sandwiched pairs is at most 0.126); 0.80 (pilot cross/max was 1.16 and 1.22); 1.3 and 0.8-1.2 (existing sandwiched pairs: single 1.6 to 71, same 0.90 to 0.96, both directions, 19 pairs); 0.15 and 0.10 are those of A1 and K9 of the earlier study. The triple tolerance has no prior data.
- **N = 8 exploratory layouts** (four, excluded): all their non-input sites were fielded at 0.1 and 0.3 and were used in the calibration.
- **Part F**: site 5 of F8, Q1, F4 and F1 was fielded at lambda = 0.3 and 1.0 (F4 about +0.21 and Q1 about -0.09 at 0.3), and F1 site 5 at 0.1 (+0.012). No lambda = 0.1 run exists for any Part F site listed in section 4. The layouts were hand-picked from index values for motif coverage.
- **Part E**: the sites never carried a single-site field. N9_01357 sites 2, 6 and N9_02357 sites 1, 6 were fielded jointly (same, opposite, replica conditions) in the earlier study. Family-C layouts share the 3-4-5 motif.
- **H15**: site 8 alone gave -0.035 (known); site 7 was never fielded.
- **Self-tests** simulated new layouts for at most 40 steps on throwaway seeds; one N = 7 job on seed 1000 was written outside the repository. No capacity was computed from either.
- Independent units are sites nested in layouts; seeds vary only the input sequence; layouts share motifs.

## 10. Compute

Per-job cost under four concurrent workers: N = 8 about 14 s (4 inputs) or 27 s (3 inputs), N = 10 about 53 s, N = 9 21-40 s, N = 7 about 7 s, N = 11 about 200 s.

| Block | Jobs | Core-seconds |
|---|---|---|
| Stage 1 (48 layouts x 4 seeds, Q1 seed 3) | 193 | about 5,700 |
| N8: 448 single, at most 160 multi-site | at most 608 | at most 8,700 |
| E: N = 9 / N = 7 | 196 | about 5,000 |
| EX | 20 | about 800 |
| F: N = 11 | 76 | about 15,200 |
| N10: 320 single, at most 96 multi-site | at most 416 | at most 22,200 |
| Tail: H15 (8), T8 (80) | 88 | about 3,800 |
| **Total** | at most 1,597 | at most about 61,300 (4.3 h on 4 workers; limit of the budget rule 4.5 h) |

The exact job list is fixed by `predictions.json` at commit B.

## 11. Not covered

- lambda other than 0.1; readout noise; other Delta, tau, theta.
- Input counts other than N/2 at N = 10; at N = 8 only four 3-input layouts, in the tail.
- Opposite-sign and replica-only conditions on new layouts.
- Sites in the GREY band (0.02 < u < 0.05).
- Multi-site redundancy: a site explained only by two other sites jointly counts as DISSIMILAR; a gain there appears as a P2 failure and is described by S7.
