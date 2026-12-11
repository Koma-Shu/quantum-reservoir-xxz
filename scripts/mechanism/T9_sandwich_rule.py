"""Third test: binary sandwich rule (results/n11_replica2/PREREGISTRATION_B.md).

  python scripts/mechanism/T9_sandwich_rule.py --evaluate -> results/n11_replica2/evaluation_B.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path("results/n11_replica2")
N_GROUP = ["H03", "H10", "H11", "H13"]
S_GROUP = ["H01", "H05", "H07", "H08", "H09", "H14", "H17"]
THR = 0.25


def sandwiched(sites):
    s = set(sites)
    return [j for j in range(1, 10) if j != 5 and j not in s and j - 1 in s and j + 1 in s]


def evaluate():
    obs = {(r["layout"], float(r["lam"])): r for r in csv.DictReader(open(OUT / "summary.csv"))}
    res = {}
    for lam in (0.3, 1.0):
        row = {}
        for n in N_GROUP + S_GROUP:
            r = obs[(n, lam)]
            row[n] = dict(sites=r["sites"], sandwiched=sandwiched(map(int, r["sites"].split("-"))),
                          d=float(r["d_xfit_k1_IPC2"]), se=float(r["se_xfit_k1_IPC2"]),
                          d_k0=float(r["d_xfit_k0_IPC2"]))
        n_ = np.array([row[n]["d"] for n in N_GROUP]); s_ = np.array([row[n]["d"] for n in S_GROUP])
        diff = s_.mean() - n_.mean()
        se = float(np.sqrt(s_.var(ddof=1) / len(s_) + n_.var(ddof=1) / len(n_)))
        out = dict(layouts=row, mean_N=n_.mean(), mean_S=s_.mean(), diff=diff, se_between=se,
                   n_S_above=int((s_ > THR).sum()))
        if lam == 0.3:
            out.update(B1=bool((n_ < THR).all()), B2=bool((s_ > THR).all()), B3=bool(diff > 2 * se))
        res[f"lam{lam:g}"] = out
        print(f"lam={lam:g}: " + "  ".join(f"{n} {row[n]['d']:+.2f}" for n in N_GROUP) + "  |  "
              + "  ".join(f"{n} {row[n]['d']:+.2f}" for n in S_GROUP))
        print(f"   mean N {n_.mean():+.3f}  S {s_.mean():+.3f}  diff {diff:+.3f} +- {se:.3f}  "
              f"S above {THR}: {out['n_S_above']}/7")
        if lam == 0.3:
            print(f"   B1 {out['B1']}  B2 {out['B2']}  B3 {out['B3']}")
    (OUT / "evaluation_B.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    if a.evaluate:
        evaluate()
