# Pre-registration: a private stream that reaches both sites of the pair alike (final arm on the six-input layouts)

Script: `scripts/alike_arm_prereg.py`. This text and the script are committed before stage 1. `predictions.json` (stage 1: zero field of the new arm, and checks of the reused files) is committed before any field simulation of the new arm.

Background. A z field of 0.1 on one non-input site p raises the degree-2 capacity when p has a near-duplicate partner site r at zero field. The study `results/pair_control_prereg/` (verdict PAIR_SPECIFIC at N = 9 and N = 11) used five layouts with six input sites in three neighbourhoods of two inputs: the flanks of p, the flanks of r and a third neighbourhood c. A private stream with 2% of the input variance removed the gain when it was mixed into the flanks of p (ODDp) or of r (ODDr), and left it when it was mixed into c (ODDc). That design leaves one gap:

- **Size at the pair.** The control ODDc changes the features of p and r only 5-13% as much as the split arms do. Within that study, "the stream was placed so that p and r are driven differently" and "the features of the pair were changed a lot" are the same arms. The separation of the two rests on an earlier study with other layouts (`results/common_vs_differential_prereg/`) and on one secondary arm.

This study adds one arm on the same five layouts and the same seeds, in which the same kind of private stream reaches p and r alike and changes the features of each of them as much as a split arm changes its odd site. It is the last experiment planned on this question.

**What the arm is, and what it is not.** The new arm is the control ODDc with the roles of the two streams exchanged (section 3). Its expected result therefore follows from the registered ODDc result. It is a size control inside one design: it shows whether the change of the pair features, measured from the reference arm, is what removes the gain. It is not an independent test of the differential reading and is not worded as one.

## 1. Question

- **Q.** When all four flank inputs of p and r carry the same mixed stream (2% private variance), so that each of the two sites is perturbed like the odd site of a split arm and both are driven by the same stream, is at least half of the gain kept, and is the gain clearly above that of both split arms?

The answer is given by one decision table (section 8). The verdict of `pair_control_prereg` is not revised; its numbers are reused as they are. A loss of the gain under the new arm would count against the published wording (rows 6 and 8).

## 2. Common protocol (unchanged)

- Open XXZ chain, J = 1, Delta = 0.5, tau = theta = 1, T = 2000, reset injection, readout X, Y, Z per site and ZZ per bond (4N - 1 features).
- Simulation by `make_qrc` of `scripts/replication_specificity.py` through `simulate` of `scripts/pair_control_prereg.py`, one input column per input site in ascending site order. No file under `src/` and no existing script is changed.
- Conditions: `zero`; `single` (+0.1 on the fielded site p).
- Test seeds 4-11 (eight seeds), as in `pair_control_prereg`. The common stream is `A = iid_uniform_input(2000, seed)`.
- Layouts, the streams of the reused arms, target basis, capacity estimators, index u, perturbation measure, gain table, eligibility rule and grading function are imported from `scripts/pair_control_prereg.py` and the scripts it imports.

## 3. Arms

**Private stream of this study.** `V = default_rng([20261221, seed]).uniform(-1, 1, T)`. It differs from the private streams of all earlier studies (seeds 20261213, 20261217, 20261219). Mixed stream: `mix = sqrt(0.98) * A + sqrt(0.02) * V`.

| Arm | Flanks of p | Flanks of r | Neighbourhood c | p and r | Source |
|---|---|---|---|---|---|
| rho1 | A | A | A | alike | reused; reference of every comparison |
| ODDp0.98 | mix' | A | A | driven differently | reused; split arm |
| ODDr0.98 | A | mix' | A | driven differently | reused; split arm |
| ODDc0.98 | A | A | mix' | alike, pair nearly unperturbed | reused; description only |
| **ALIKE0.98** | **mix** | **mix** | **A** | **alike, pair perturbed** | **new; 80 jobs** |

mix' is the mixed stream of the earlier study (same A, private stream with seed 20261219, same rho = 0.98).

- In ALIKE the two inputs next to p and the two inputs next to r carry the same stream. Each site of the pair therefore sees exactly the input manipulation that the odd site of a split arm sees, and the two sites see the same one.
- ALIKE mixes the private stream into four inputs, a split arm into two. The arms are not matched in the number of mixed inputs or in the all-feature perturbation; they are compared per site of the pair, and for the pair as a whole (section 7.2).
- ALIKE is scored on the two sources (A, V) with 136 targets, like the split arms on (A, V'). The private streams of ALIKE and of the split arms are different draws of the same kind.
- In four layouts the four flank inputs form one stretch of the input row. In N9_023457, where c lies between p and r, they form two stretches around c.
- At rho = 1 the arm gives the single-input matrix exactly.

**Relation to ODDc.** Write a = sqrt(0.98), b = sqrt(0.02) and W = b A - a V. Then A = a mix + b W exactly, and W is uncorrelated with mix. In ALIKE the four flank inputs carry mix and the two inputs of c carry A = a mix + b W. That is the input structure of ODDc (common stream on the four flank inputs, a 0.98-correlated mixture on c) with mix in the role of the common stream and W in the role of the private stream. The 136 targets on (A, V) span the same space as those on (mix, W), so the total capacity is scored on the same space. Two things differ from ODDc:

- The common stream of ALIKE (mix) is a sum of two uniform streams, not a uniform stream; variance and correlations are the same.
- The feature change is measured from rho1, which is driven by A. Under ALIKE the pair is driven by mix instead of A, so its features differ from those of rho1 by the size of a split arm at each site, although the pair is driven as coherently as in rho1.

The pilot confirms this on all three pilot layouts with an extra arm ALLMIX (mix on all six inputs, which is rho1 with the common stream renamed; pilot only): measured from ALLMIX, ALIKE changes the pair exactly as ODDc does measured from rho1 (section 9). Consequences for the reading:

- The size of the perturbation "at the pair" in this study is a distance from the rho1 features under a different drive. Most of it is reached by renaming the common stream alone.
- ALIKE is expected to behave like ODDc. A kept gain agrees with the registered ODDc result (Ret 0.98 to 1.08 on the test layouts) and is not independent evidence. What it adds is that an arm with this result exists whose pair features, compared with rho1, are changed as much per site as in the split arms.

## 4. Layouts and eligibility

The five test layouts of `pair_control_prereg`:

| Layout | N | Inputs | p | r | c | Mixed inputs in ALIKE |
|---|---|---|---|---|---|---|
| N9_023567 | 9 | 0 2 3 5 6 7 | 4 | 1 | 6, 7 | 0, 2, 3, 5 |
| N9_012457 | 9 | 0 1 2 4 5 7 | 3 | 6 | 0, 1 | 2, 4, 5, 7 |
| N9_023457 | 9 | 0 2 3 4 5 7 | 6 | 1 | 3, 4 | 0, 2, 5, 7 |
| N11_014679 | 11 | 0 1 4 6 7 9 | 5 | 8 | 0, 1 | 4, 6, 7, 9 |
| N11_134678 | 11 | 1 3 4 6 7 8 | 5 | 2 | 7, 8 | 1, 3, 4, 6 |

- **Eligibility** as in `pair_control_prereg`: a layout enters the claims if G(rho1) >= 0.30 on the test seeds. G(rho1) is computed from the reused files; it is already known (0.813, 0.547, 0.517; 0.647, 0.596), so all five layouts are eligible. The gate requires that the eligible layouts computed here are the same as in `evaluation.json` of that study.
- **V0**: at least two eligible layouts of a size (rule of the earlier study).
- Sizes are judged separately: N = 9 (three layouts; headline) and N = 11 (two layouts; replication).

## 5. Measures

- **G** = total cross-validated degree-2 capacity under `single` minus under `zero`, same seed and streams; mean over the eight seeds. **Ret(arm)** = G(arm) / G(rho1) of the same layout. Secondary estimators: G_ins (in-sample, floor-corrected) and G_AA (the 36 targets of stream A).
- **pert_pair(arm)**, **pert_p**, **pert_r**: root-mean-square difference between the zero-field features of the arm and of rho1 (same seed, rows 200 onward), over the six features of p and r, or the three of one site, divided by the rho1 standard deviation of the same features (`perturbation` of `scripts/common_vs_differential_prereg.py`). Seed means. The reference is always rho1, also for ALIKE (see section 3 for what this distance contains).
- **u(p|r)**: the pair index of the earlier studies at zero field (unexplained fraction of the features of p given those of r); seed mean.
- **p - r feature difference**: root-mean-square difference between the features of p and of r in units of the rho1 standard deviation of the features of p (reported for every arm including rho1, no claim).
- **G_noise**: gain of the rho1 features plus unstructured noise of the same per-feature size as the zero-field change under ALIKE (36 targets of stream A; four draws; noise seed 20261222). Reported next to G_AA(ALIKE), no claim.

## 6. Protocol

Two stages, with the git guards of the earlier studies.

**Reused files (read only).** rho1, ODDp0.98, ODDr0.98 and ODDc0.98 of the five layouts are not simulated again. Their 160 zero-field and 160 field feature files in `results/pair_control_prereg/features/` are read; the script never writes there.

- The 160 zero-field files must have the sha256 frozen in `results/pair_control_prereg/predictions.json`. The source files hashed there must be unchanged, and that `predictions.json` must be the one named in `evaluation.json` of that study. Stage 1 and the analysis stop on any difference.
- **The 160 field files were not hashed in that study.** They are hashed in stage 1 of this study, and the hashes are committed in this study's `predictions.json` before any field simulation of the new arm. Stage 2 and the analysis refuse to run if one of them differs. This fixes the files from stage 1 of this study onward.
- **Link of the field files to the earlier evaluation.** In stage 1, in the same run that hashes them, the per-seed gains of the 20 reused cells are computed from these files and must equal those in `evaluation.json` of that study within 1e-9, for all three estimators, with the same eligible layouts. The result is frozen in `predictions.json` and the comparison is repeated in the analysis. This link is numerical (gains to 1e-9); it is not a hash taken before that evaluation, and such a hash does not exist.

**Hashed into `predictions.json`** (sha256): this script, this text, `scripts/pair_control_prereg.py` and the five scripts it imports, the pre-registration, `predictions.json` and `evaluation.json` of `pair_control_prereg`, `results/replication_specificity/evaluation.json`, every tracked file under `src/`, the 40 new zero-field feature files and the 320 reused feature files. Stage 2 and the analysis refuse to run if any of these changed, if the list of hashed source files changed, if a threshold differs from the frozen value, or if `predictions.json` is not committed.

**Field files of the new arm.** At the end of stage 2 the sha256 of each of the 40 new field files is written to `stage2_feature_sha256.json`, and one sha256 over these hashes is written to `run.log`. Both files are committed before the analysis. The analysis refuses to run if `stage2_feature_sha256.json` is missing or not committed, or if a field file differs from its hash; it copies the 40 hashes into `evaluation.json`.

- **Stage 1** (`--stage1`): refuses to start if this study's feature directory is not empty. Checks and hashes the reused files and compares their gains with the earlier evaluation; runs the 40 zero-field jobs of ALIKE; gate checks; perturbation sizes and the per-unit records of the size check, D1 and D2; baselines; stage-2 job list. Every threshold is written into `predictions.json`.
- **Stage 2** (`--stage2`): the 40 `single` jobs of ALIKE, then their hashes. An interrupted stage 2 may be restarted; finished files are kept.
- **Analysis** (`--analyse`): run once; refuses while a file is missing or differs from its hash.

**Jobs.** 5 new cells, 40 + 40 jobs (24 at N = 9, 16 at N = 11 per stage). No block can be dropped.

| Step | Work | Estimated wall time (4 workers) |
|---|---|---|
| Stage 1 | 40 jobs (8.3 s at N = 9, 76 s at N = 11 per job; contention factor 1.3) | 8 min |
| Stage 1 | hashing and scoring of 360 files (under 1 min); five existing files simulated again (1.4 min, measured); five dense checks (about 4 min) | 6 min |
| Stage 2 | 40 jobs | 8 min |
| Analysis | scoring of 400 files and noise-matched numbers (under 1 min); five existing files simulated again (1.4 min, measured); five dense checks (about 4 min) | 6 min |
| **Total** | | **about 28 min** |

Per-job times are those measured in stage 1 of `pair_control_prereg` on the same layouts. The dense simulation at N = 11 takes about 100 s and 5.6 GB per check (figures of the earlier study) and is run one at a time. The time of the dense checks at N = 9 and N = 11 was not measured again for this study.

## 7. Claims

All claims are judged on seed means. A claim holds only if every one of its units holds.

### 7.1 Gate P0

1. The reused files and sources agree with the frozen hashes (section 6); the zero-field numbers of the reused cells computed here (baseline, B, u(p|r), pert_p, pert_r, pert_pair, all-feature perturbation) equal those in `predictions.json` of the earlier study within 1e-9.
2. Five existing zero-field files and five existing field files of the earlier study are simulated again in full (2000 steps) and must be reproduced bit for bit:
   - zero: N9_023567 ODDp seed 4, N9_012457 ODDr seed 7, N9_023457 rho1 seed 9, N11_014679 ODDr seed 5, N11_134678 rho1 seed 10;
   - single: N9_023567 ODDr seed 6, N9_012457 rho1 seed 11, N9_023457 ODDp seed 8, N11_014679 rho1 seed 9, N11_134678 ODDr seed 4.
3. The first steps of the new files of seed 4 (25 steps at N = 9, 10 at N = 11), in all five layouts and both conditions, agree with an independent dense density-matrix simulation within 1e-9.
4. The per-seed gains of the reused cells equal those of the earlier evaluation within 1e-9, and the eligible layouts are the same; checked in stage 1 and again in the analysis (section 6).

If any part fails, the code is INVALID for both sizes.

### 7.2 Zero-field checks (frozen in stage 1)

- **Size check SZ.** Both parts are required for any statement about the arm (row 4).
  - **SZ_site** (one unit per layout): pert_p(ALIKE) / pert_p(ODDp) and pert_r(ALIKE) / pert_r(ODDr) both within 0.85-1.15. Each site of the pair is compared with the site that the split arm perturbs most. This is the match the arm has by construction.
  - **SZ_low** (one unit per layout and split arm x): pert_pair(ALIKE) / pert_pair(ODDx) >= 0.85.
- **Pair as a whole (wording only, never the code).** If pert_pair(ALIKE) / pert_pair(ODDx) <= 1.15 in every unit, the pair as a whole is also called "of the same size"; otherwise "of the same size" is used per site only and the pair is called "larger", with the range of the ratio as a flag. The pilot shows that this ratio is about sqrt(2), because both sites are changed instead of one; it is not registered as a check.
- **D1.** u(p|r) under ALIKE at zero field <= 0.05 in every layout.
- **D2.** u(p|r, ODDx) - u(p|r, ALIKE) >= 0.015 in every unit. D1 alone does not separate ALIKE from the split arms, whose index is 0.042-0.048; D2 requires ALIKE to lie clearly below them.

The checks are graded on all layouts in stage 1 and again on the eligible layouts in the analysis.

### 7.3 Field claims

- **K1 (retention; one unit per eligible layout).** Ret(ALIKE) >= 0.50.
- **K2 (contrast; one unit per eligible layout and split arm).** G(ALIKE) - G(ODDx) >= 0.15, for x = p and x = r.
- **L1 (loss; per eligible layout).** Ret(ALIKE) <= 0.25.
- **S1 (sign; per layout, split arm and seed; flag only).** G(ALIKE) > G(ODDx) on the same seed. 48 units at N = 9, 32 at N = 11.
- **E1, E2 (flags only).** The decision table applied with G_ins and with G_AA in place of G.

With the eligibility line 0.30, K1 implies G(ALIKE) >= 0.15. G(rho1) and the gains of the split arms are already known, so the two bounds on G(ALIKE) can be stated in advance:

| Layout | G(rho1) | G(ODDp), G(ODDr) | K1 needs G(ALIKE) >= | K2 needs G(ALIKE) >= | L1 needs G(ALIKE) <= |
|---|---|---|---|---|---|
| N9_023567 | 0.813 | 0.029, 0.043 | 0.406 | 0.193 | 0.203 |
| N9_012457 | 0.547 | 0.013, 0.025 | 0.274 | 0.175 | 0.137 |
| N9_023457 | 0.517 | 0.036, 0.031 | 0.258 | 0.186 | 0.129 |
| N11_014679 | 0.647 | 0.019, 0.028 | 0.323 | 0.178 | 0.162 |
| N11_134678 | 0.596 | 0.045, 0.035 | 0.298 | 0.195 | 0.149 |

In every layout the K1 bound lies above the K2 bound, so with these frozen numbers K2 cannot fail where K1 holds; row 7 of the table is kept for completeness. D1 is implied by D2 for the same reason (the index of the split arms is 0.042-0.048).

## 8. Decision rules

One table per size, first matching row.

| Row | Condition | Code | Statement |
|---|---|---|---|
| 1 | P0 fails | INVALID | Nothing is reported as a result. |
| 2 | V0 fails | NO_REFERENCE_GAIN | The arm is not interpreted for this size. |
| 3 | D1 or D2 fails | NOT_ALIKE | The arm does not leave p and r alike at zero field; it is not a test of a perturbation applied alike and is not interpreted. |
| 4 | SZ_site or SZ_low fails | SIZE_NOT_MATCHED | In some unit the arm does not change a site of the pair 0.85-1.15 times as much as the split arm changes its odd site, or changes the pair as a whole less than 0.85 times as much. It does not control size; its gain is reported without a claim. |
| 5 | K1 and K2 hold | ALIKE_KEEPS | A private stream that reaches p and r alike keeps at least half of the gain in every layout and at least 0.15 more than either split arm, while it changes each site of the pair as much as a split arm changes its odd site (change measured from the rho1 features). The arm is ODDc with the two streams exchanged; this is a size control within one design that agrees with the registered ODDc result, not an independent test. |
| 6 | L1 holds | LOSS_WHEN_ALIKE | A private stream that reaches p and r alike, and changes each site of the pair as much as a split arm changes its odd site, removes the gain in every layout. The loss in the split arms is then not shown to depend on driving p and r differently; this counts against the differential reading on these layouts. |
| 7 | K1 holds, K2 fails | KEEPS_WITHOUT_MARGIN | At least half of the gain is kept in every layout, but in some unit not 0.15 more than the split arm. |
| 8 | otherwise | PARTIAL | Less than half is kept in at least one layout and the gain is not lost in every layout. A perturbation applied alike, of the per-site size of the split arms, is then not shown to be tolerated. Numbers are reported without a claim. |

Rows 6 and 8 are reached with the size check passed (row 4 comes first), so a loss is not excused by the larger change of the pair as a whole: each site is then changed as in a split arm and the pair index is unchanged.

**Scope of row 5** (attached to the statement).

- Pair ratio at most 1.15 in every unit: "each site of the pair is changed 0.85-1.15 times as much as in a split arm, and so is the pair as a whole."
- Otherwise: "each site of the pair is changed 0.85-1.15 times as much as in a split arm; the pair as a whole is changed more than 1.15 times as much, because both sites are changed instead of one; 'of the same size' is used per site only." The flag "pair perturbation larger than in the split arms" with the range of the ratio is attached.

**Flags** (rows 5-8 unless noted; they qualify the wording and never change the code): pair perturbation larger than in the split arms (pair ratio above 1.15 in some unit); not above the split arms on every seed (S1); estimator-dependent (E1 differs; rows 3-8); target-set-dependent (E2 differs; rows 3-8); layouts without a reference gain excluded.

**Headline wording from the two sizes** (N = 9 is the headline block).

| N = 9 | N = 11 | Wording allowed |
|---|---|---|
| ALIKE_KEEPS | ALIKE_KEEPS | "On the same five layouts and in one design, at both sizes: the private stream removes the gain when it reaches p and r differently and keeps at least half of it when it reaches them alike, with a change of the features that is [of the same size at each site of the pair and for the pair as a whole / of the same size at each site of the pair and larger for the pair as a whole]. This is a size control within one design: the arm is the earlier control ODDc with the two streams exchanged, the result agrees with that control and is not counted as an independent test." The first size phrase only if the pair ratio is at most 1.15 at both sizes. The joint claim of the earlier studies then no longer needs the phrase "in different layouts" for the size control. |
| ALIKE_KEEPS | any other code | The same sentence restricted to N = 9 and its three layouts, with the flag "not replicated at N=11" or "not tested at N=11" and the N = 11 code. If the N = 11 code is LOSS_WHEN_ALIKE or PARTIAL, the sentence of that code (next two rows) is added for N = 11. |
| LOSS_WHEN_ALIKE | any | "At N = 9 [and N = 11], a private stream that reaches p and r alike and changes each site as much as a split arm removes the gain; the wording that the loss needs p and r to be driven differently is withdrawn for the six-input layouts of that size." "And N = 11" only if the N = 11 code is the same; if it is PARTIAL, the sentence of the next row is added for N = 11. |
| PARTIAL | any | "At N = 9 [and N = 11], a private stream that reaches p and r alike and changes each site as much as a split arm costs more than half of the gain in at least one layout; the wording about differential drive carries this qualification, and the separation of size from placement is not established on these layouts." "And N = 11" only if the N = 11 code is the same; if it is LOSS_WHEN_ALIKE, the sentence of the row above is added for N = 11. |
| NOT_ALIKE, SIZE_NOT_MATCHED, KEEPS_WITHOUT_MARGIN | any | "The separation of size from placement stays attributed to the earlier study on other layouts." The outcome of this arm is reported as a limitation, with its code. If the N = 11 code is LOSS_WHEN_ALIKE or PARTIAL, the sentence of that code is added for N = 11. |
| rows 1-2 | any | None. |

In every case with different codes at the two sizes the flag "not replicated at N=11" (or "not tested at N=11") is attached to the N = 9 verdict.

**Stopping rule.** No further arm, dose or layout is added to this study, whatever the outcome.

## 9. Calibration and expectations

**Pilot** (layouts N8_023567, N10_023457, N10_023567; seeds 100-107; zero and single; `--pilot` in scratch mode; means over 8 seeds). The reference arms are the pilot files of `pair_control_prereg`. Besides ALIKE0.98 the pilot ran the same arm at rho = 0.99 and at rho = 0.8, and the arm ALLMIX0.98 with the mixed stream on all six inputs (192 jobs in all). None of these extra arms is part of the test.

| Layout | Arm | u(p\|r) | zero-field total | G (s.e.) | Ret | Ret, lowest seed | G_AA | G_ins | G_noise | pert_pair | pert_p | pert_r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N8_023567 | rho1 | 0.0040 | 2.856 | +0.737 (0.049) | 1.00 | | +0.737 | +0.831 | | | | |
| | ODDp 0.98 | 0.0428 | 2.413 | -0.048 (0.011) | -0.07 | | +0.083 | -0.078 | | 0.1120 | 0.1561 | 0.0124 |
| | ODDr 0.98 | 0.0404 | 2.550 | -0.020 (0.010) | -0.03 | | +0.052 | -0.050 | | 0.1065 | 0.0121 | 0.1519 |
| | ODDc 0.98 | 0.0044 | 2.281 | +0.766 (0.046) | 1.04 | | +0.780 | +0.787 | | 0.0095 | 0.0133 | 0.0003 |
| | **ALIKE 0.98** | 0.0043 | 2.130 | +0.743 (0.050) | 1.01 | 0.91 | +0.750 | +0.824 | +0.033 | 0.1506 | 0.1522 | 0.1488 |
| | ALIKE 0.99 | 0.0041 | 2.245 | +0.791 (0.052) | 1.07 | 1.01 | +0.795 | +0.884 | +0.070 | 0.1063 | 0.1075 | 0.1051 |
| | ALIKE 0.8 | 0.0066 | 1.473 | +0.330 (0.022) | 0.45 | 0.37 | +0.316 | +0.476 | -0.000 | 0.4883 | 0.4936 | 0.4828 |
| | ALLMIX 0.98 | 0.0040 | 2.736 | +0.684 (0.058) | 0.93 | | +0.666 | +0.844 | | 0.1486 | 0.1483 | 0.1490 |
| N10_023457 | rho1 | 0.0119 | 2.565 | +0.431 (0.028) | 1.00 | | +0.431 | +0.484 | | | | |
| | ODDp 0.98 | 0.0456 | 2.257 | +0.015 (0.010) | 0.03 | | +0.024 | +0.020 | | 0.1073 | 0.1519 | 0.0002 |
| | ODDr 0.98 | 0.0463 | 2.309 | -0.011 (0.007) | -0.03 | | +0.002 | +0.001 | | 0.1078 | 0.0002 | 0.1522 |
| | ODDc 0.98 | 0.0119 | 2.528 | +0.393 (0.029) | 0.91 | | +0.392 | +0.476 | | 0.0139 | 0.0139 | 0.0140 |
| | **ALIKE 0.98** | 0.0117 | 2.359 | +0.352 (0.027) | 0.82 | 0.73 | +0.348 | +0.453 | +0.005 | 0.1523 | 0.1521 | 0.1524 |
| | ALIKE 0.99 | 0.0118 | 2.452 | +0.371 (0.027) | 0.86 | 0.80 | +0.371 | +0.461 | +0.018 | 0.1075 | 0.1074 | 0.1076 |
| | ALIKE 0.8 | 0.0106 | 1.510 | +0.290 (0.029) | 0.67 | 0.43 | +0.172 | +0.452 | -0.005 | 0.4932 | 0.4931 | 0.4934 |
| | ALLMIX 0.98 | 0.0117 | 2.413 | +0.381 (0.026) | 0.88 | | +0.378 | +0.481 | | 0.1482 | 0.1478 | 0.1486 |
| N10_023567 | rho1 | 0.0039 | 3.428 | +0.565 (0.042) | 1.00 | | +0.565 | +0.619 | | | | |
| | ODDp 0.98 | 0.0427 | 2.900 | +0.050 (0.006) | 0.09 | | +0.061 | +0.051 | | 0.1120 | 0.1561 | 0.0124 |
| | ODDr 0.98 | 0.0403 | 2.929 | +0.008 (0.008) | 0.01 | | +0.039 | +0.010 | | 0.1065 | 0.0121 | 0.1519 |
| | ODDc 0.98 | 0.0043 | 2.864 | +0.637 (0.041) | 1.13 | | +0.646 | +0.668 | | 0.0096 | 0.0135 | 0.0003 |
| | **ALIKE 0.98** | 0.0042 | 2.810 | +0.628 (0.048) | 1.11 | 1.02 | +0.619 | +0.690 | +0.009 | 0.1506 | 0.1523 | 0.1488 |
| | ALIKE 0.99 | 0.0041 | 2.943 | +0.650 (0.046) | 1.15 | 1.08 | +0.647 | +0.720 | +0.036 | 0.1063 | 0.1075 | 0.1051 |
| | ALIKE 0.8 | 0.0066 | 2.199 | +0.424 (0.039) | 0.75 | 0.48 | +0.310 | +0.548 | -0.008 | 0.4884 | 0.4937 | 0.4828 |
| | ALLMIX 0.98 | 0.0039 | 3.227 | +0.518 (0.047) | 0.92 | | +0.509 | +0.628 | | 0.1486 | 0.1483 | 0.1490 |

The reference rows reproduce the pilot table of `pair_control_prereg`. All perturbation sizes in this table are measured from rho1. The zero-field total falls under ALIKE as under the other arms (in N8_023567 more than under any of them); "keeps the gain" refers to the increment G under the field, not to the level.

Checks and contrasts of ALIKE0.98 in the pilot:

| Quantity | N8_023567 | N10_023457 | N10_023567 |
|---|---|---|---|
| Pair ratio against ODDp, mean (per seed) | 1.345 (1.267 to 1.387) | 1.419 (1.342 to 1.462) | 1.345 (1.267 to 1.388) |
| Pair ratio against ODDr, mean (per seed) | 1.414 (1.332 to 1.460) | 1.413 (1.333 to 1.459) | 1.414 (1.332 to 1.460) |
| pert_p(ALIKE) / pert_p(ODDp) | 0.975 | 1.001 | 0.975 |
| pert_r(ALIKE) / pert_r(ODDr) | 0.980 | 1.001 | 0.980 |
| u(p\|r, ODDp) - u(p\|r, ALIKE); same for ODDr | 0.0385; 0.0361 | 0.0339; 0.0346 | 0.0385; 0.0361 |
| p - r feature difference: ALIKE; rho1; ODDp; ODDr; ODDc | 0.052; 0.050; 0.166; 0.163; 0.052 | 0.076; 0.076; 0.169; 0.171; 0.076 | 0.051; 0.050; 0.166; 0.163; 0.052 |
| G(ALIKE) - G(ODDp), mean (per seed; s.d.) | +0.792 (+0.562 to +1.009; 0.158) | +0.337 (+0.250 to +0.478; 0.079) | +0.578 (+0.418 to +0.799; 0.141) |
| G(ALIKE) - G(ODDr), mean (per seed; s.d.) | +0.763 (+0.605 to +0.922; 0.126) | +0.363 (+0.259 to +0.463; 0.070) | +0.619 (+0.470 to +0.793; 0.133) |
| S1 | 16/16 | 16/16 | 16/16 |
| Code of the layout alone (descriptive) | ALIKE_KEEPS | ALIKE_KEEPS | ALIKE_KEEPS |

The three pilot layouts together give ALIKE_KEEPS with the scope "pair as a whole changed more than 1.15 times as much" and the flag "pair perturbation larger than in the split arms (ratio 1.34 to 1.42)"; E1 and E2 agree. With ALIKE0.99 or ALIKE0.8 in place of the test arm the pilot gives SIZE_NOT_MATCHED (per-site ratios 0.69 to 0.71, and 3.16 to 3.25).

**ALIKE against ODDc and ALLMIX in the pilot** (the relation of section 3).

| Quantity | N8_023567 | N10_023457 | N10_023567 |
|---|---|---|---|
| ODDc measured from rho1: pert_pair; pert_p; pert_r | 0.0095; 0.0133; 0.0003 | 0.0139; 0.0139; 0.0140 | 0.0096; 0.0135; 0.0003 |
| ALIKE measured from ALLMIX: pert_pair; pert_p; pert_r | 0.0095; 0.0133; 0.0003 | 0.0138; 0.0138; 0.0139 | 0.0096; 0.0134; 0.0003 |
| ALLMIX measured from rho1: pert_pair | 0.1486 | 0.1482 | 0.1486 |
| ALIKE measured from rho1: pert_pair | 0.1506 | 0.1523 | 0.1506 |
| u(p\|r): ODDc; ALIKE | 0.0044; 0.0043 | 0.0119; 0.0117 | 0.0043; 0.0042 |
| G(ALIKE) - G(ODDc) | -0.022 | -0.041 | -0.010 |
| Ret: ODDc; ALIKE; ALLMIX | 1.04; 1.01; 0.93 | 0.91; 0.82; 0.88 | 1.13; 1.11; 0.92 |

- Measured from ALLMIX, ALIKE is ODDc to the last digit shown. Almost all of the distance of ALIKE from rho1 at the pair is already there in ALLMIX, where every input carries the same stream and only its name has changed.
- ALIKE tracks ODDc in the gain (differences -0.04 to -0.01), in the pair index and in the p - r feature difference.
- In four of the five test layouts (and in two pilot layouts) c adjoins a flank input of p, so ALIKE, like ODDc, carries a small part that reaches p and not r (pert_p 0.013 against 0.0003 for r, about 9% of the per-site change of a split arm). D2 covers it (margins 0.034 to 0.039 against the bound 0.015), and the ratio pert_p / pert_r of ALIKE is stored.

**What the pilot showed about size.** The arm at rho = 0.98 changes each site of the pair as a split arm changes its odd site (ratios 0.975 to 1.001). Because both sites are changed instead of one, the pair as a whole is changed about sqrt(2) times as much as under a split arm (1.34 to 1.42). A two-sided bound of 0.85-1.15 on the pair as a whole, which was the first plan, fails in every pilot unit by construction. The size check therefore requires the per-site match and the lower bound for the pair; the upper bound for the pair decides wording only (section 7.2). The same arm at rho = 0.99 would meet 0.85-1.15 for the pair as a whole (0.95 to 1.00) but changes each site only 0.69 to 0.71 times as much as a split arm; it keeps the gain as well (Ret 0.86 to 1.15). The test arm stays at rho = 0.98, which was fixed before the pilot. The arm at 0.99 is not part of the test.

**Dose.** At rho = 0.8 (ten times the private variance, pair perturbation 4.4 to 4.6 times that of a split arm) ALIKE keeps 45-75% of the gain in the pilot. Read through the relation of section 3 this is the partial loss of ODDc at the same dose (Ret 0.56 to 0.96 at rho = 0.8 in the pilot of the earlier study), not an effect of the size of an alike drive. The claim of this study is about the dose of the split arms, not about any size of a perturbation applied alike.

**Thresholds.**

- RET_MIN = 0.50 and D_MIN = 0.15 are those of `pair_control_prereg` (C2 and C1). Pilot retention of ALIKE0.98 is 0.82 to 1.11 (lowest single seed 0.73); the smallest pilot contrast is +0.337 (lowest single seed +0.250).
- LOSS_MAX = 0.25 is the loss bound of the earlier study (L1 there); the split arms retain -0.07 to 0.09 in the pilot and 0.02 to 0.08 in the test.
- The size bounds 0.85 and 1.15 were fixed before the pilot; what they are applied to was changed after it (section 11).
- D1 bound 0.05 and D2 bound 0.015 are those of the earlier study. Pilot: u(p|r) under ALIKE 0.004 to 0.012 (equal to rho1 within 0.0003); differences to the split arms 0.034 to 0.039.

**Predictions for the test** (five layouts, seeds 4-11).

- P0 passes. All five layouts are eligible (known).
- SZ_site holds in all five layouts (per-site ratios between 0.95 and 1.03). SZ_low holds in all ten units. The pair ratio lies between 1.30 and 1.45 in all ten units, so the pair as a whole is called "larger" and the flag is attached.
- D1 holds (u(p|r) under ALIKE within 0.001 of rho1 and of ODDc, i.e. 0.004 to 0.010); D2 holds (differences 0.033 to 0.044). The p - r feature difference of ALIKE equals that of ODDc within 0.002.
- **G(ALIKE) - G(ODDc) between -0.06 and +0.02 in every layout.** With the known Ret(ODDc) of 0.99, 1.08, 0.98, 1.04, 0.98 this puts Ret(ALIKE) between 0.87 and 1.12, lowest in N9_023457 or N11_134678. K1 and K2 hold in every layout; contrasts against the split arms between +0.40 and +0.81. L1 fails. S1 holds in 80 of 80 units.
- **Codes: ALIKE_KEEPS at N = 9 and at N = 11**, scope "pair as a whole changed more than 1.15 times as much", flag "pair perturbation larger than in the split arms". E1 and E2 agree. Headline wording: the both-sizes sentence with "of the same size at each site of the pair and larger for the pair as a whole" and the sentence that the result is not an independent test.
- G_noise of ALIKE below 0.05 in every layout, against G_AA above 0.35.

Because ALIKE is ODDc with the streams exchanged, this prediction is close to implied by results that are already registered. An outcome other than ALIKE_KEEPS would be a surprise: it would mean that replacing the uniform common stream by the mixed one, or the choice of private draw, matters. The outcome least expected but not excluded is PARTIAL in one layout.

## 10. Validation

In `--selftest` (run before commit; all passed):

1. Design: the layout checks of `pair_control_prereg`; the four flank inputs and the two inputs of c partition the inputs of every layout; 5 new cells, 40 + 40 new jobs, 320 reused files; new files are written only to this study's directory; the files simulated again for the gate are reused test files on test seeds; all stream seeds of this and the earlier studies are distinct.
2. Streams, for every test and pilot layout and rho in {0.98, 0.99, 0.8, 0}: the four flank inputs carry the mixed stream and the two inputs of c carry A; one stretch or two as stated in section 3; the mixed inputs of each split arm are a subset of those of ALIKE; variance 1/3 and correlation with A as designed; the private stream differs from that of the earlier study and is uncorrelated with it and with A; at rho = 1 the arm gives the single-input matrix exactly; the reused arms come out of this script's `inputs` unchanged; the identity of section 3 (the inputs of c equal a mix + b W, and the mixed inputs of ALIKE are exactly the inputs that ODDc leaves on the common stream); the pilot arm ALLMIX carries mix on all six inputs.
3. Per-site inputs of ALIKE against an independent dense density-matrix simulation (pilot layout N8_023567, 30 steps, throwaway seed 1001, zero and single): max |difference| 2e-14 and 8e-15. Two negative controls each differ by 0.1 or more (the inputs of ODDp; identical inputs).
4. Reused files: the 160 zero-field files and the 16 hashed sources agree with the frozen sha256; one existing file (N9_023567 ODDp zero, seed 4) is simulated again in full and reproduced bit for bit; the pair perturbation of that file computed here equals the stored per-seed value.
5. On synthetic numbers: the per-site size check on both sides of both bounds for p and for r, and the pair bounds on both sides, per unit and graded on eligible layouts only; D1 and D2 on both sides; K1, K2, L1 and S1 on both sides; eligibility; every row of the decision table, with each of the eight rows reached among the 512 combinations of the nine grades it uses; that the pair upper bound is not an input of the table; the scope of row 5; the flags; the wording for the cross-size cases, including a loss or a partial loss at either size; the hash over file hashes; the list of hashed files.

In the run: gate P0 (section 7.1); stored inputs are compared with regenerated streams at every load; stage 2 and the analysis check all frozen hashes; the analysis asserts that B recomputed from the files equals the stage-1 value.

A dry run of all three stages with made-up numbers in place of the new simulations was made in scratch mode (`ALIKE_OUT`, `ALIKE_FAKE=1` and `ALIKE_FAKE=2`). The made-up features are the reused rho1 features with the pair scaled by a common random factor; with `ALIKE_FAKE=2` they carry no gain. The dry runs produced no result, and no number from them is quoted anywhere; they exercised the hash checks of the reused files, the comparison with the earlier evaluation in stage 1 and in the analysis, the hashing of the new field files, rows 5 and 6 of the table with their headline wording, and the refusals of section 6 (among them an altered field file of the new arm, a missing and an edited `stage2_feature_sha256.json`, a changed threshold). The dense checks of the gate on stored files are skipped in the dry run; the dense simulation was compared with stored pilot files of the new arm (N = 8, 30 steps; N = 10, 10 steps; zero and single; differences 6e-15 to 3e-14).

The gate's re-simulation of the ten existing files of section 7.1 was run in advance on the reused arms: all ten were reproduced bit for bit (84 s per condition on 4 workers). Bit-for-bit agreement needs one linear-algebra thread per worker, which the script sets before numpy is loaded. In one scratch check that loaded numpy first, with several threads, the two N = 11 files differed from the stored ones by 5e-14; this is rounding in the threaded matrix products, not a difference of the model. The gate stays strict (bit for bit); the run must therefore go through the script's own entry point, on the machine that produced the earlier files (section 12).

## 11. Disclosures

- All numbers of the reference arm and of the split arms on the test layouts and test seeds are known (results of `pair_control_prereg`). Only the new arm is blind. The thresholds of K1, K2 and L1 are those of the earlier study and were not tuned on these numbers; section 7.3 states what they imply for G(ALIKE).
- The arm (four flank inputs, rho = 0.98), the size bounds and the retention and contrast thresholds were fixed before the pilot. Changes made after the pilot and after a review of the first draft, all before any test run:
  - **Size check.** The first plan was one two-sided bound (0.85-1.15) on the pair as a whole. The pilot showed that the arm exceeds its upper side by construction (ratio about sqrt(2)). The check now requires the per-site match (two-sided) and the lower bound for the pair; the upper bound for the pair decides wording only. A check that was known to fail is not registered.
  - **A loss counts.** In the first draft a loss with a pair ratio above 1.15 had a row of its own ("size and placement not separated") and left the published wording untouched. Since each site is changed as in a split arm, that row was removed: a loss now gives LOSS_WHEN_ALIKE and a partial loss PARTIAL, and both change the published wording (section 8).
  - **D2** was added, because the split arms themselves satisfy D1.
  - **Relation to ODDc.** The review pointed out that the arm is ODDc with the streams exchanged. The pilot arm ALLMIX was added to show this on all three pilot layouts, and the statements of row 5 and of the headline now say that the result is not an independent test.
  - **Provenance.** The comparison of the reused field files with the earlier evaluation was moved into stage 1, and the new field files are hashed at the end of stage 2.
- No simulation of a test layout with the new arm was made before this text was committed, at any length, with or without field. The self-test and the gate simulate reused arms of test layouts again in order to compare them with the existing files. The dry runs used made-up numbers for every cell of the new arm.
- Before `--pilot`, the arm was run once with a throwaway script on N8_023567 (rho = 0.98 and 0.99, seeds 100-107), and ALLMIX once on the same layout during the review; the numbers agree with those of `--pilot`.
- The pilot layouts and seeds are those of `pair_control_prereg`; the reference files of the pilot were taken from the pilot of that study (their stored inputs are compared with the regenerated streams at load).
- The field files of the earlier study carry no hash from before its evaluation; they are tied to it by the gain comparison of stage 1 (section 6).

**Limits of the design**

- **Not an independent test.** ALIKE is ODDc with the two streams exchanged (section 3). A kept gain is close to implied by the registered ODDc result. The study adds a size control in the same design; it does not add a second, independent line of evidence for the differential reading.
- **What "size" measures.** The perturbation of ALIKE is a distance from the rho1 features, and rho1 is driven by another stream than the pair is under ALIKE. Most of this distance is reached by renaming the common stream (ALLMIX in the pilot). Measured from an arm with the same common stream, the pair is changed as little as under ODDc. The size control therefore answers "is a change of the pair features away from rho1 enough to remove the gain?" (no, if the gain is kept), not "is a large incoherent disturbance of the pair tolerated when it is applied alike?".
- The split arms and ALIKE are matched per site, not for the pair as a whole and not in the all-feature perturbation: ALIKE mixes the private stream into four inputs instead of two.
- In four test layouts c adjoins a flank input of p, so ALIKE has a small component that reaches p and not r, as ODDc has (5-9% of the per-site change of a split arm).
- The private stream of ALIKE is a different draw from that of the split arms. Seeds vary only the streams.
- ALIKE leaves p and r alike in the sense of the index u(p|r) and of the p - r feature difference. No arm drives p and r alike with a stream that is incoherent with everything else the pair sees.
- One dose (2% private variance). At ten times the private variance the pilot shows a partial loss under ALIKE, as ODDc shows at that dose.
- Small sample: three layouts at N = 9 and two at N = 11, eight seeds each; the same layouts, seeds and reference files as the earlier study, so the two studies are not independent replications.
- The target set has 136 members in ALIKE and in the split arms and 36 at rho1; Ret compares across these sets, as in the earlier study.
- Scope: one parameter point (Delta = 0.5, J = tau = theta = 1, T = 2000), field 0.1, delays 1-8, noiseless readout, degree-2 capacity.

## 12. Commands

```
export PYTHONPATH=src
python scripts/alike_arm_prereg.py --selftest
python scripts/alike_arm_prereg.py --list
python scripts/alike_arm_prereg.py --stage1 --workers 4     # then commit predictions.json and run.log
python scripts/alike_arm_prereg.py --stage2 --workers 4     # then commit stage2_feature_sha256.json and run.log
python scripts/alike_arm_prereg.py --analyse --workers 4    # writes evaluation.json
```

`PAIRCTRL_OUT` and `PAIRCTRL_FAKE` must not be set. The stages must be started with these commands, on the machine that produced the files of `pair_control_prereg`: the gate compares re-simulated files bit for bit, which needs one linear-algebra thread per worker (set by the script before numpy is loaded). Feature files of the new arm are written to `results/alike_arm_prereg/features/` (not tracked); the directory must be empty when stage 1 starts. The calibration of section 9 is reproduced by `--pilot` with `ALIKE_OUT` set to a scratch directory (the reference arms are simulated there unless their files are already present; the pilot includes the extra doses and ALLMIX).
