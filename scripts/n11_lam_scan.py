"""Exploratory lambda scan for nine N=11 layouts with inputs on both defect neighbours (4 and 6),
three per post-hoc tier (results of the third test): tier 0 = no sandwiched site, tier 1 = sandwiched
site only at 3 or 7, tier 2 = a sandwiched site at distance >= 3 from the defect.

Uses the machinery of scripts/n11_replica2.py unchanged; lambda=0, 0.3, 1 are taken from the
existing feature files.  Descriptive only: no claim is tested here.

Run:      python scripts/n11_lam_scan.py --workers 4
Analyse:  python scripts/n11_lam_scan.py --analyse
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import n11_replica2 as m  # noqa: E402

TIERS = {"F1": 0, "H12": 0, "H10": 0, "G3": 1, "F6": 1, "H01": 1, "F2": 2, "H08": 2, "H15": 2}
EXTRA = {"F1": ((0, 3, 4, 6, 7), 5), "G3": ((0, 1, 4, 6, 8), 5), "F6": ((0, 4, 6, 8, 9), 5),
         "F2": ((3, 4, 6, 7, 9), 5)}
OLD_FEAT = {n: Path("results/n11_followup/features") if n in EXTRA else m.FEAT for n in TIERS}
NEW_LAMS = (0.05, 0.1, 0.2, 0.5, 0.7)
OLD_LAMS = (0.0, 0.3, 1.0)
SEEDS = (0, 1)
OUT = Path("results/n11_lam_scan")
m.LAYOUTS.update(EXTRA)
m.FEAT = OUT / "features"


def path(name, lam, seed):
    d = OLD_FEAT[name] if lam in OLD_LAMS else m.FEAT
    return d / f"{name}_lam{lam:g}_s{seed}.npz"


def run():
    jobs = [(n, lam, s) for s in SEEDS for n in TIERS for lam in NEW_LAMS if not path(n, lam, s).exists()]
    print(f"{len(jobs)} jobs to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(m.run_job, jobs), 1):
            print(f"  {i}/{len(jobs)} {r['layout']} lam={r['lam']} s={r['seed']} {r['secs']:.0f}s "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


def analyse():
    lams = sorted(OLD_LAMS + NEW_LAMS)
    cap = {}
    for n in TIERS:
        for lam in lams:
            for s in SEEDS:
                d = np.load(path(n, lam, s))
                c = {md: m.capacities(d["F"], d["u"], md)["xfit"] for md in (1, 0)}
                cap[(n, lam, s)] = (c[1]["IPC2"], c[0]["IPC2"])
    rows = []
    for n in TIERS:
        for lam in lams[1:]:
            for k, name in ((0, "k1"), (1, "k0")):
                dd = [cap[(n, lam, s)][k] - cap[(n, 0.0, s)][k] for s in SEEDS]
                rows.append(dict(layout=n, tier=TIERS[n], lam=lam, window=name,
                                 dIPC2=round(float(np.mean(dd)), 4),
                                 half_range=round(float(np.ptp(dd) / 2), 4)))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for win in ("k1", "k0"):
        print(f"window {win}: mean dIPC2 by tier")
        for lam in lams[1:]:
            t = [np.mean([r["dIPC2"] for r in rows if r["tier"] == k and r["lam"] == lam and r["window"] == win])
                 for k in (0, 1, 2)]
            print(f"  lam={lam:<5g} " + "  ".join(f"tier{k} {v:+.3f}" for k, v in enumerate(t)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    m.FEAT.mkdir(parents=True, exist_ok=True)
    analyse() if a.analyse else run()
