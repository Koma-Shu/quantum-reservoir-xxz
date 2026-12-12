# Replication at other chain lengths and replica specificity: pre-registration

Written before any run of `scripts/replication_specificity.py` that produces test data.

What has been run with this script:
- `--selftest` (sequences of at most 40 steps, throwaway input seeds 1000-1002, nothing saved). It checks the layout table against a second, independent enumeration, the site sets of the background conditions, the single-field propagator against `ExactResetQRC` at N=7, 9 and 11 (difference 0), the multi-site-field propagator against a dense exp(-iH tau) for eight conditions (below 1e-14), and the features of four multi-site-field conditions at N=7 and N=9 against an independent density-matrix simulation over 30 steps (below 1e-13; a wrong field gives 0.1-0.3). It also calls the capacity estimator once per feature width (N=7, N=9) on a 400-row matrix of random numbers, with no simulation, to check that it runs.
- `--list` (prints the layout table and job list below).
- `--benchmark` (timing only: 200 steps at N=7 and N=9, 40 steps at N=11, throwaway seed 1000, nothing saved).
- The analysis code path was exercised on files of random numbers, which were then deleted.
- The reuse of earlier N=11 files was checked: single(0.1), same(0.1) and rep(0.1) computed through this script's file lookup and baseline pairing equal the per-seed values in `results/n11_field_control2/evaluation.json` (difference 0). This uses only data that already exist.

Only self-tests on at most 50 steps and timing benchmarks on throwaway seeds (1000 and above) have been run.

No capacity has been computed for any condition listed under "to run".

## What is already known (and therefore not blind)

**N=11** (`results/n11_field_control2`, lambda=0.1, seeds 0-3): all claims passed. Per layout (H08, H15, F2, G3, H01, F6): single .62 .70 .59 .31 .63 .59; same .06 .01 .07 .03 .02 .03; rep .44 .82 .68 .32 .57 .60. These single, same, rep and lambda=0 features are reused in Part B.

**Failed control** (`results/n11_field_control`, lambda=0.3, seeds 0-1): same/single was .57 .25 .49 .95 .24 .36.

**Weak points of the lambda=0.1 result** that this test addresses:
1. Only N=11 was pre-registered. N=8 was exploratory.
2. The threshold single - same >= 0.20 would also have been met by five of six layouts in the failed lambda=0.3 control. The rep/single claim was on the layout mean only (per layout .70 to 1.16).
3. Fields away from the pair are not negligible. uniform(0.1) was -0.27 in G3. Post hoc (seeds 0-1), a field of 0.1 on the four non-input, non-pair sites of G3 alone gave -0.24 and -0.36.
4. Replica specificity rests on post-hoc runs (seeds 0-1): a same-sign second field on a non-replica site kept 88% of the gain in H15 (sites 5 and 8) and 92% in G3 (sites 5 and 2).

**Seen before among the conditions of this test:**
- H15 decoy(0.1), seeds 0-1 (the decoy rule below selects site 8, the site of the post-hoc run): +.636, +.565.
- G3 bulkall(0.1), seeds 0-1: the post-hoc values in item 3.
- bgsame(0.1) is close to conditions that have been seen. uniform(0.1), which adds fields on the input sites, was +.07 in H08 and -.27 in G3 (seeds 0-3). Post hoc for G3 (seeds 0-1), a field on all sites except the pair gave -.23 and -.34, within 0.01 of uniform. So bgsame for G3 and H08 is roughly known, and for G3 it is known that equal fields on the pair add little to a bulk field. bgsingle, the other half of claim B4, has not been computed for any layout.
- N=9, single field on the centre site at lambda=0.3 and 1 only: (0,3,5,6) gave +0.04 +- 0.04 at 0.3 (three seeds); two layouts with inputs on 3 and 5 gave about +0.6 and +0.4 at 0.3 in single-seed looks, one of them the mirror image of N9_0357; (1,3,6,8), the mirror image of N9X_0257, gave +0.28 +- 0.15 at 0.3.
- An informal look at a few N=9 layouts did not reproduce the tier-1 < tier-2 ordering.

**Not computed before:** any N=9 or N=7 run at lambda <= 0.1; any same, opp, rep, decoy or bulkfree run at N=9 or N=7; decoy, bulkfree, bulkall, bgsingle and bgsame at N=11 apart from the items above.

## Hypothesis

At lambda=0.1 the second-order capacity gain is produced by the field difference between two "sandwiched" sites (non-input sites whose two neighbours are both inputs), which are near-replicas of each other at lambda=0. Three consequences are tested:
- **Replication:** the same pattern (gain with a field on one site of the pair, none with equal fields on both, gain with opposite fields) holds at N=9, for every layout that has a pair.
- **Class contrast:** layouts without a replica of the field site gain little.
- **Specificity:** a same-sign second field on a non-replica site does not remove the gain.

## Common protocol

Open XXZ chain, J=1, Delta=0.5, local z fields, reset injection of the same input on all input sites, theta=1, tau=1, T=2000, readout X, Y, Z on every site and ZZ on every bond (4N-1 features), i.i.d. uniform input with the seed as in earlier runs.

**Metric:** dIPC2 = IPC2(condition) - IPC2(no field), same layout and seed; xfit estimator, delays 1..8, ridge 1e-3 (`capacities` of `scripts/n11_replica2.py`, unchanged). Differences between conditions are paired by seed. "Mean" is the mean over seeds.

**Seeds:** 0-7 in Part A, 0-3 in Part B. The Hamiltonian is deterministic and seeds change only the input sequence, so the independent units are layouts, not layout-seed cells.

**Conditions** (p = field site, R = replica sites, d = decoy site, l = field strength):

| Condition | Field |
|---|---|
| single(l) | {p: l} |
| same(l) | {p: l, R: +l} |
| opp(l) | {p: l, R: -l} |
| rep(l) | {R: +l} |
| decoy(l) | {p: l, d: +l} |
| bulkfree(l) | {d: l} |
| bulkall(l) | +l on every non-input site except p and R (N=11 only) |
| bgsingle(l) | bulkall(l) plus {p: l}: +l on every non-input site except R (N=11 only) |
| bgsame(l) | bulkall(l) plus {p: l, R: +l}: +l on every non-input site (N=11 only) |
| centre(l) | {centre site: l} (family X only) |

## Layout rules (fixed before running)

- **Sandwiched site:** a non-input site j with 1 <= j <= N-2 whose neighbours j-1 and j+1 are both inputs.
- **Family C** (centre pair): all input sets of size k that contain both neighbours of the centre site c, do not contain c, and are not mirror-symmetric; one representative per mirror pair (the lexicographically smaller tuple). N=9: k=4 and k=5 (16 layouts). N=7: k=3 and k=4 (4 layouts). p = c; R = the sandwiched sites other than c.
- **Family X** (off-centre pair, N=9, k=4 and 5): input sets that exclude c, do not contain both neighbours of c, are not mirror-symmetric, and have exactly two sandwiched sites. p = the sandwiched site nearer the centre (tie: smaller index); R = the other one. Three layouts. Here the centre site is not sandwiched and carries no field; the field site p is still a sandwiched site, so its own two neighbours are inputs.
- **Family B:** the six N=11 replica layouts of the earlier control, p = 5.
- **Tier** (family C and B): 0 = no replica; 1 = all replicas at distance 2 from p; 2 = some replica at distance >= 3. **Block flag:** a replica at distance exactly 3.
- **Decoy site** (family C and B): take the replica nearest p (tie: smaller index) and its mirror image about p. d = the non-input, non-sandwiched site other than p closest to that image (ties: nearer to p, then smaller index). The decoy is **matched** if d is the mirror image itself: it then has the same distance from p as the replica and differs only in not being sandwiched (it has at most one input neighbour). All six N=11 layouts and six of the eleven N=9 replica layouts are matched. In the other five N=9 layouts the image is an input or a replica and d is farther from p (marked * in the table); these are run and reported but are not part of any claim.

| Layout | N | Inputs | p | R | Tier | Block | d |
|---|---|---|---|---|---|---|---|
| N9_0135 | 9 | 0,1,3,5 | 4 | 2 | 1 | no | 6 |
| N9_0235 | 9 | 0,2,3,5 | 4 | 1 | 2 | yes | 7 |
| N9_0357 | 9 | 0,3,5,7 | 4 | 6 | 1 | no | 2 |
| N9_1356 | 9 | 1,3,5,6 | 4 | 2 | 1 | no | 7* |
| N9_01356 | 9 | 0,1,3,5,6 | 4 | 2 | 1 | no | 7* |
| N9_01357 | 9 | 0,1,3,5,7 | 4 | 2, 6 | 1 | no | 8* |
| N9_01358 | 9 | 0,1,3,5,8 | 4 | 2 | 1 | no | 6 |
| N9_12357 | 9 | 1,2,3,5,7 | 4 | 6 | 1 | no | 0* |
| N9_02356 | 9 | 0,2,3,5,6 | 4 | 1 | 2 | yes | 7 |
| N9_02357 | 9 | 0,2,3,5,7 | 4 | 1, 6 | 2 | yes | 8* |
| N9_02358 | 9 | 0,2,3,5,8 | 4 | 1 | 2 | yes | 7 |
| N9_0356 | 9 | 0,3,5,6 | 4 | none | 0 | | |
| N9_1235 | 9 | 1,2,3,5 | 4 | none | 0 | | |
| N9_01235 | 9 | 0,1,2,3,5 | 4 | none | 0 | | |
| N9_03567 | 9 | 0,3,5,6,7 | 4 | none | 0 | | |
| N9_12356 | 9 | 1,2,3,5,6 | 4 | none | 0 | | |
| N9X_0257 | 9 | 0,2,5,7 | 6 | 1 | | | |
| N9X_01368 | 9 | 0,1,3,6,8 | 2 | 7 | | | |
| N9X_02368 | 9 | 0,2,3,6,8 | 1 | 7 | | | |
| N7_024 | 7 | 0,2,4 | 3 | 1 | 1 | no | 5 |
| N7_0245 | 7 | 0,2,4,5 | 3 | 1 | 1 | no | 6* |
| N7_124 | 7 | 1,2,4 | 3 | none | 0 | | |
| N7_0124 | 7 | 0,1,2,4 | 3 | none | 0 | | |
| H08 | 11 | 0,2,4,6,10 | 5 | 1, 3 | 2 | no | 7 |
| H15 | 11 | 1,3,4,6,9 | 5 | 2 | 2 | yes | 8 |
| F2 | 11 | 3,4,6,7,9 | 5 | 8 | 2 | yes | 2 |
| G3 | 11 | 0,1,4,6,8 | 5 | 7 | 1 | no | 3 |
| H01 | 11 | 0,1,2,4,6 | 5 | 3 | 1 | no | 7 |
| F6 | 11 | 0,4,6,8,9 | 5 | 7 | 1 | no | 3 |

N=9 family C has 11 replica layouts (7 tier 1, 4 tier 2; 9 with one replica, 2 with two) and 5 without a replica.

**Runs:**
- Family C, replica layouts: no field, single(0.05, 0.1, 0.3), same(0.1, 0.3), opp(0.1, 0.05), rep(0.1), decoy(0.1), bulkfree(0.1).
- Family C, no replica: no field, single(0.05, 0.1, 0.3).
- Family X: no field, single(0.1, 0.05), same(0.1), opp(0.1, 0.05), rep(0.1), centre(0.1).
- Family B: decoy(0.1), bulkfree(0.1), bulkall(0.1), bgsingle(0.1), bgsame(0.1); no field, single(0.1), same(0.1) and rep(0.1) exist and are reused.

## Grading

Every claim below except A6 is a per-layout statement over a set of layouts. It is graded **pass** if it holds for all layouts of the set, **pass but one** if it fails for exactly one layout of a set of at least six (the layout is named), and **fail** otherwise. Sets of fewer than six layouts (K9, X1-X3, S1-S5) have only pass and fail. In the readings below, "holds" means pass or pass but one; a pass but one is always reported as a rule with a named exception, never as a plain pass.

**Seed-sign criterion.** "Positive across seeds" means > 0 in every seed where there are four seeds (Part B) and in at least seven of the eight seeds in Part A. The seed-to-seed sd of these paired differences was 0.02-0.12 at N=8, so a single negative seed out of eight is expected for a layout near a threshold and is not treated as a failure of the layout.

**Feature rank.** The rank of the standardised feature matrix is reported for every run. All layouts are mirror-asymmetric, for which earlier runs had full rank (4N-1). Runs with lower rank are listed in the evaluation; no layout is excluded on that basis.

## Part A claims (N=9, family C, lambda=0.1)

A1-A5 are per layout over the 11 replica layouts (A5: the 9 with one replica).

| Claim | Statement (means over seeds 0-7) |
|---|---|
| A1 | single(0.1) >= +0.15. |
| A2 (primary) | same(0.1) <= 0.30 x single(0.1), and single - same positive across seeds. |
| A3 | opp(0.1) - same(0.1) >= +0.20, and positive across seeds. |
| A4 | single(0.1) > 0 and 0.5 x single(0.1) <= rep(0.1) <= 1.5 x single(0.1). |
| A5 | \|single(0.1) - opp(0.05)\| <= max(0.20 x single(0.1), 0.05), and it is smaller than \|single(0.05) - opp(0.05)\|. |
| A6 (primary) | Mean single(0.1) of the 11 replica layouts minus that of the 5 layouts without replica is >= +0.20 and >= 3 SE. SE = sqrt(var_R/11 + var_N/5), var = sample variance (ddof=1) of the per-layout means. |
| K9 (control) | single(0.1) <= +0.10 in every layout without replica (one-sided: the claim is about gain; negative values are reported). |

**Why these thresholds:**
- A2 is written as a ratio bound on means because the earlier difference threshold was too lenient. At lambda=0.1 the same/single ratio was at most .13 at N=11 and at most .23 at N=8. The failed lambda=0.3 control had four of six layouts above .30, so it fails A2. A1 keeps the ratio bound meaningful: a layout with no gain fails A1 and A2.
- A4 is per layout with the range that the six N=11 layouts span with margin (.70 to 1.16).
- A5 has a relative tolerance (N=11: 1% to 14% of the gain; N=8: 1% and 9%) with a floor of 0.05, about three standard errors of an eight-seed mean, for layouts with a small gain. It adds a discriminating part: if the field at the defect site alone set the gain, opp(0.05) would equal single(0.05), not single(0.1). Layouts with two replicas are excluded because opp is then a three-site pattern.
- A6 and K9: at N=11 and lambda=0.1, layouts without replica gave +.01 to +.05 and replica layouts +.31 to +.70.
- A world in which a field on any non-input site gives a similar gain fails A6 and K9 (and B3 below). A world in which only the field at the centre site matters fails A2, A4 and the second part of A5.
- A3 is not a discriminating claim on its own: the failed lambda=0.3 control met it. It is kept as the sign check that goes with A2.

**Tier ordering: reported, not tested.** Reasons:
- The ordering tier 1 < tier 2 is not derived; it is a post-hoc description of N=11 at lambda=0.3. At lambda=0.1 the N=11 means are close (tier 1: .31 .63 .59; tier 2: .62 .70 .59).
- At N=9 a replica at distance >= 3 can only be site 1 or 7, which always requires the edge site 0 or 8 as input. Tier 2, the block flag and "replica next to the chain end" coincide in all four tier-2 layouts, so no ordering result could be attributed to distance.
- Tier means of single at 0.1 and 0.3 are reported with their between-layout sd.

## Part A secondary claims

| Claim | Set | Statement |
|---|---|---|
| D9 | 6 N=9 replica layouts with a matched decoy | As B1 below, over seeds 0-7 with the Part A seed-sign criterion (decoy - same > 0 in at least seven of eight seeds). |
| X1 | 3 family-X layouts | single(0.1) >= +0.15 in every layout (field on p, none on the centre). |
| X2 | 3 family-X layouts | same(0.1) <= 0.30 x single(0.1) and single - same positive across seeds, in every layout. |
| X3 | 3 family-X layouts | opp(0.1) - same(0.1) >= +0.20 and positive across seeds, in every layout. |
| S1-S4 | 2 N=7 replica layouts | A1-A4 with the same thresholds. |
| S5 | 2 N=7 layouts without replica | single(0.1) <= +0.10. |

Family X tests whether the pair rule needs the centre site as one member of the pair. It has no N=9 exploratory support. The nearest existing evidence is rep(0.1) at N=11 (a field on an off-centre sandwiched site alone gave +.32 to +.82), where the other member of the pair was the centre site. N=7 is a second size with only two replica layouts and four or three non-input sites.

## Part B claims (N=11, six replica layouts, lambda=0.1, seeds 0-3)

| Claim | Statement (per layout, means over seeds) |
|---|---|
| B1 (primary) | single - same > 0, decoy - same >= 0.60 x (single - same), and decoy - same > 0 in every seed. |
| B2 | \|decoy - single - bulkfree\| <= 0.10. |
| B3 | \|bulkfree\| <= 0.15, and rep - bulkfree >= +0.20. |
| B4 (secondary) | single - same > 0, bgsingle - bgsame >= 0.50 x (single - same), and bgsingle - bgsame > 0 in every seed. |

- **B1** says the decoy field removes less than 40% of what the replica field removes. "Any same-sign second field at that distance cancels the gain" predicts a retention near 0; the two post-hoc values were about 0.9.
- **B2** says the decoy field acts additively on top of the defect field. The replica field is known not to: same - single - rep is -0.6 to -1.5 in the existing data.
- **B3** says a field on the non-replica site alone changes IPC2 by less than half the smallest replica-site gain (.32) and by clearly less than the same field on the replica site.
- **B4** addresses the off-pair caveat directly. With +0.1 on every other non-input site, bgsame has equal fields on the pair and bgsingle differs from it only by removing the field from the replica sites. The claim is that this difference still carries at least half of the field-free single - same. The factor 0.50 is a choice, not derived: the only related values are post hoc for G3 (seeds 0-1), where equal fields on the pair changed a bulk-field run by less than 0.02; bgsingle has not been computed for any layout.
- B1 uses the raw retention. A decoy site with a gain of its own could push it above 0.60 while still interacting with the defect field; B2 is the check on that, and the reading below depends on both.

## Pre-specified reading

**Part A**
- **A2 and A6 pass (or pass but one):** the lambda=0.1 result replicates at N=9. A2 "pass but one" is reported as a rule with a named exception.
- **A6 passes, A2 fails:** replicas predict the gain at N=9, but the cancellation by a same-sign field is not general. The field-difference description stays specific to N=11 and N=8.
- **A6 fails:** the replica rule does not carry over to N=9.
- **A4 or A5 fails with A2 passing:** the pair carries the gain, but "replica-only field gives the same gain" or the quantitative difference law is not general.
- **K9 fails:** fields on a site without replica are not negligible at N=9; the failing layouts are named.
- **X1-X3 all pass:** the pair rule does not need the centre site as a member of the pair. **Any fails:** the rule is stated only for pairs that include the centre site, and the failing claims and layouts are named.
- **S1-S5** are reported as a small-size check and do not change the reading of A.

**Part B**

"Holds" below means pass or pass but one over the six layouts; H15 is not blind for B1 (seeds 0-1), so a B1 pass but one is read as five layouts of which four were blind.

| B1 | B2 | Reading |
|---|---|---|
| holds | holds | Cancellation is specific to the replica site: a same-sign field at the same distance on a non-sandwiched site acts additively and leaves most of the gain. |
| holds | fails | A decoy field leaves most of the gain, but it is not additive with the defect field. Stated as "the replica field removes much more of the gain than a decoy field", with the measured interaction; not as "only the replica interacts". |
| fails | holds | The decoy field lowers the gain by its own additive off-pair effect (bulkfree), not by cancelling. Specificity holds for the corrected retention only, and the scope statement about off-pair fields is strengthened. |
| fails | fails | A non-replica site interacts with the defect field. Replica specificity is not supported. |

- **B3 fails:** single-site fields off the pair are not small. The result is stated only for an otherwise field-free chain, with the measured sizes.
- **B4 holds:** the dependence on the pair's field difference survives off-pair fields of the same strength; the statement is no longer restricted to an otherwise field-free chain, although the off-pair fields shift IPC2 by amounts that are reported (bulkall). **B4 fails:** the result is stated only for an otherwise field-free chain.
- **D9** is read as B1 at a second N, for matched decoys only.

## Reported but not tested

- Tier means at 0.1 and 0.3; same/single at 0.1 and 0.3; single(0.1) - opp(0.05) for all one-replica layouts.
- Retention (decoy - same)/(single - same) and the corrected retention (decoy - bulkfree - same)/(single - same).
- The additivity gaps decoy - single - bulkfree and same - single - rep for the six N=11 layouts.
- bulkfree per layout at N=9 and N=11; bulkall(0.1), bgsingle - bulkall and bgsame - bulkall for the six N=11 layouts.
- The decoy criterion for the five N=9 layouts with an unmatched decoy.
- Feature rank per run.
- centre(0.1) in family X.
- Baseline IPC2 per layout.

## Compute

1680 jobs: 1128 (N=9 family C), 192 (family X), 240 (N=7), 120 (N=11). Measured time per job with one thread: about 4-9 s (N=7), 15 s (N=9, k=5), 28 s (N=9, k=4), 160-200 s (N=11). Total about 14 core-hours, about 3.5 to 4.5 hours on 4 cores. The script sets one thread per job and writes each feature file under a temporary name before renaming it, so an interrupted run can be resumed by starting it again; `--analyse` refuses to write an evaluation while any feature file is missing.

Evaluation: `python scripts/replication_specificity.py --analyse` writes `results/replication_specificity/evaluation.json`. Script and this file are committed together before the run.
