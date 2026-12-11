# Corrected field-placement control at N=11: pre-registration

Written before any run of scripts/n11_field_control2.py. Only its self-test has been run. The self-test checks the multi-site block propagator against a dense exp(-iH tau) for the H08 opp field and agrees to 8e-15. No run is in progress at the time of this commit.

## What is already known (and therefore not blind)

**First control** (results/n11_field_control, lambda=0.3, seeds 0-1): the claim that a same-sign field on the defect and its replicas removes the gain failed. The same/single ratio averaged 0.48. The opp, rep and bulk claims passed.

**Exploratory follow-up at N=11** (same lambda=0.3 data):
- The same-sign field restores the lambda=0 degeneracy of the defect/replica pair.
- The surviving part is read mainly from input-site and other non-pair features.

**Exploratory N=8 recheck** (four layouts, eight seeds, lambda 0.05-0.3) found:
- The same-sign residual grows faster than linearly in lambda.
- The single-defect gain saturates at lambda of about 0.1-0.2, so the ratio test at 0.3 was unfavourable.
- At lambda <= 0.1 the same-sign field removes the gain in all three N=8 replica layouts (same/single 0.00-0.23).
- single(lambda) is close to opp(lambda/2), i.e. a pure field-difference law, at lambda=0.1 but not at 0.3.

**Single-defect features already seen:** at N=11 the single-defect features at lambda=0.1 for seeds 0-1 were seen in the lambda scan (results/n11_lam_scan).

**Not yet computed at N=11:** no same, opp, rep, bulk or uniform runs at lambda=0.1 or 0.05, and none with seeds 2-3 at any lambda.

## Hypothesis
At small lambda the second-order capacity gain is carried by the field difference between the defect site 5 and its replicas (the sandwiched sites). A common-mode field on the pair adds a separate contribution that grows faster than linearly in lambda and is small at lambda=0.1.

## Design

**Layouts:** as in the first control, with inputs on 4 and 6 in every layout.

| Tier | Layout | Input sites |
|---|---|---|
| 2 | H08 | 0, 2, 4, 6, 10 |
| 2 | H15 | 1, 3, 4, 6, 9 |
| 2 | F2 | 3, 4, 6, 7, 9 |
| 1 | G3 | 0, 1, 4, 6, 8 |
| 1 | H01 | 0, 1, 2, 4, 6 |
| 1 | F6 | 0, 4, 6, 8, 9 |
| 0 (control) | H12 | 0, 4, 6, 7, 8 |

**Seeds and protocol:** seeds 0-3. The protocol is otherwise the same as scripts/n11_replica2.py: T=2000, theta=1, tau=1, Delta=0.5.

**Conditions** (sw = sandwiched sites):

| Condition | Field |
|---|---|
| single(l) | {5: l} |
| same(l) | {5: l, sw: +l} |
| opp(l) | {5: l, sw: -l} |
| rep(l) | {sw: +l} |
| bulk(l) | {2: l}, H12 only |
| uniform(l) | +l on all sites, H08 and G3 only, reported but not tested |

**Main lambda** is 0.1. Also run: opp(0.05), and same(0.3) for seeds 2-3. same(0.3) for seeds 0-1 is taken from the first control.

**Metric:** dIPC2 against the same layout and seed at lambda=0 (xfit, delays 1..8, ridge 1e-3). Differences between conditions are paired by seed. A "cell" is one layout-seed pair.

## Claims
Claims C1-C6 cover the six replica layouts; K1 is a control on H12. Means are over the four seeds.

| Claim | Statement |
|---|---|
| C1 (primary) | single(0.1) - same(0.1) >= +0.20 in every layout, and > 0 in at least 22 of 24 cells. |
| C2 (primary) | same(0.1) <= +0.12 in every layout, and its mean over layouts <= +0.07. |
| C3 | opp(0.1) - same(0.1) >= +0.25 in every layout, and > 0 in all 24 cells. |
| C4 | The mean over layouts of rep(0.1)/single(0.1) is between 0.7 and 1.3. |
| C5 | \|single(0.1) - opp(0.05)\| <= 0.10 in each of the five layouts with exactly one sandwiched site (H15, F2, G3, H01, F6). |
| C6 | same(0.3) > same(0.1) in at least 5 of the 6 layouts. |
| K1 (control) | For H12, \|single(0.1)\| <= 0.10 and \|bulk(0.1)\| <= 0.10. |

## Pre-specified reading
- **C1 and C2 both pass:** at lambda <= 0.1 the gain is carried by the field difference at N=11. The failure at lambda=0.3 is then attributed to the common-mode part growing and the single-defect gain saturating.
- **C1 passes but C2 fails:** a common-mode part is not negligible at N=11 even at small lambda. The description retreats to "difference plus layout-dependent common mode".
- **C1 fails:** replica-difference lifting is not the main source of the gain at N=11.
- **C5 fails:** the quantitative difference law is specific to N=8.

## Reported but not tested
- same/single ratios.
- uniform(0.1) for H08 and G3.
- Delays 0..8.
- Readout-subset scores (pair-only with and without ZZ bonds, no-pair, input-only), which are not additive.
