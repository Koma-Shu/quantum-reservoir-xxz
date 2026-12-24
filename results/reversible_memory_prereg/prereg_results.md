# Registered runs: results

Scoring of `PREREGISTRATION.md` (committed 2026-12-23 17:17 UTC, commit e44cbe7). Status: 24 December 2026. All runs have ended. The last one (R3, g = 2, L = 512) was stopped at its time limit at 15:55 UTC without output, after the scoring; no verdict depends on it alone, and none changed.

**7 of 12 predictions passed. P3, P4, P5 and P7 are not scored. P6 is formally not scored, its value lies outside the interval, and it is treated as a failure.** Two of the four primary predictions passed (P1, P8), P4 is not scored, P6 failed.

## Scoring

| id | registered | found | verdict |
|---|---|---|---|
| P1 (primary) | capacity / proven ceiling ≤ 1 | largest ratio 0.750 | pass |
| P2 | 4.379(3), 7.77(3), 11.72(4), 31.38(5) | 4.3792, 7.7653, 11.7242, 31.3778 | pass |
| P2b | [0.225, 0.240], [0.205, 0.220] | 0.2316, 0.2133 | pass |
| P3 | eight values, ± 0.10 (± 0.25 at g = 0.2) | L = 512 missing | not scored (S-3) |
| P4 (primary) | each drop in [0.08, 0.18] | L = 512 missing | not scored (S-3) |
| P5 | each gap ≥ 0.40 | L = 512 missing | not scored (S-3) |
| P6 (primary) | 251, 365, 393, each ± 12 % | 264, 367, 460 | not scored (S-3); third value outside, treated as failed |
| P7 | within 3 % for eight points | L = 512 missing | not scored (S-3) |
| P8 (primary) | ceiling / capacity ≤ 3 | 2.17, 1.75, 2.42, 1.94, 2.10, 1.79 | pass |
| P9 | in [0.8, 1.8] | 1.39, 1.63, 1.09 | pass |
| P10 | ≥ 2 | 6.2, 5.2, 3.3 | pass |
| P11 | in [0.15, 0.62] | 0.52 | pass |

Following section 8, item 4, of the registration, the fitted term -1.57 ln(1/g) of the crossover law is dropped. The registration gives no reading for an unscored P4: these runs say nothing on how the capacity grows with length at finite g.

## Admission

Anchors: S1 at L = 1024, MC(10⁴) = 11.294 (registered 11.294 ± 0.001); chain at g = 0.5, L = 64, 11.009 (11.009 ± 0.002); channel A at N = 6, MC(10⁶) = 8.90 (8.90 ± 0.01). All other admission checks hold.

## Run times and limits (rule S-3)

| run | time (s) | limit (s) | |
|---|---|---|---|
| R1 | 130 | 600 | finished |
| R2 g = 0.2, 0.5, 1, 2 | 38, 86, 176, 460 | 120, 240, 360, 600 | finished |
| R3 g = 0.2 | 4000 | 3600 | stopped |
| R3 g = 0.5 | 12258 | 12240 | stopped |
| R3 g = 1 | 21624 | 21600 | stopped |
| R3 g = 2 | 36017 | 36000 | stopped |
| R4 | 2749 | 3000 | finished |
| R5 | 3941 | 2400 | finished over the limit |
| R6 seeds 2, 3 | 412, 1061 | 1200 | finished |
| R7 | 17946 | 43200 | finished |

## Deviations

1. Both queues were stopped about one minute after the first start and started again with identical arguments, to detach them from an external time limit. Only the N = 6 anchor had been printed (`synthesis/runs/NOTE.txt`).
2. The limits of S-3 were not watched at first. R5 ran past its limit and was not stopped, so P6 is not scored. R3 at g = 0.2 was stopped about seven minutes late. `synthesis/watch_limits.sh` enforced the limits after that.
3. Exploratory calculations ran on the same four-core machine during the registered runs. They cannot change a computed value, but they may have lengthened run times and so contributed to the stops. No log of the machine load was kept, although section 11 of the registration asks for it. The time estimates in the registration were also too low.
4. The rule in the scoring script that marks rows with a stopped run as "not scored" was written after the first stops; the first version showed them as pending. It follows rule S-3 and changes no threshold.
5. Channel A values are read from the logs, which print two or three significant decimals.

## Files

First 16 characters of sha256:

| file | sha256 |
|---|---|
| `numerics/memcap.py` | `6a9c969ba313c546` |
| `numerics/run.py` | `dccfbabefae4eae4` |
| `numerics/manybody.py` | `c566b792af600089` |
| `synthesis/prereg_chain.py` | `84c81a7cc63537ec` |
| `synthesis/prereg_mb.py` | `0a60e6bcee18c564` |
| `synthesis/queue.sh` | `ff430e598aae0df7` |
| `synthesis/watch_limits.sh` | `876d8e590234e907` |
| `numerics/data/pb2048.json` | `304725497b5e5694` |
| `synthesis/runs/R2_g0.2.json` | `39a5c3dbd916e563` |
| `synthesis/runs/R2_g0.5.json` | `5bfcdb5745f91b59` |
| `synthesis/runs/R2_g1.json` | `4fa96fccf23956ad` |
| `synthesis/runs/R2_g2.json` | `e44ce6735559466c` |
| `synthesis/runs/R4.json` | `7b00b76e44bfe090` |
| `synthesis/runs/R5.json` | `eedbd82fa628b855` |
| `synthesis/runs/anchor.json` | `93327f6f1be0432b` |

Raw logs: `synthesis/runs/`.
