"""Second replica test: select the LOW/HIGH D1 groups from the lambda=0, seed-0 screening runs
(rule in results/n11_replica2/PREREGISTRATION.md), and later evaluate the pre-registered claims.

  python scripts/mechanism/T7_replica2_select.py            -> results/n11_replica2/selection.json
  python scripts/mechanism/T7_replica2_select.py --evaluate -> results/n11_replica2/evaluation.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from n11_replica2 import LAYOUTS  # noqa: E402

FEAT = Path("results/n11_replica2/features")
OUT = Path("results/n11_replica2")
SL = slice(108, None)


def d1(name, seeds):
    vals = []
    far = [c for j in range(11) if abs(j - 5) >= 2 for c in (j, 22 + j)]
    for s in seeds:
        F = np.load(FEAT / f"{name}_lam0_s{s}.npz")["F"][SL]
        F = (F - F.mean(0)) / F.std(0)
        X = F[:, far]
        for t in (5, 27):
            y = F[:, t]
            r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
            vals.append(-np.log10(r.var() / y.var()))
    return float(np.mean(vals))


def select():
    D = {n: d1(n, [0]) for n in LAYOUTS}
    order = sorted(D, key=lambda n: (D[n], n))
    low, high = order[:3], sorted(order[-3:], key=lambda n: (-D[n], n))
    out = dict(D1_seed0=D, LOW=low, HIGH=high, sites={n: list(LAYOUTS[n][0]) for n in LAYOUTS})
    (OUT / "selection.json").write_text(json.dumps(out, indent=1))
    for n in order:
        print(f"{n} {LAYOUTS[n][0]} D1={D[n]:.2f}" + ("  LOW" if n in low else "  HIGH" if n in high else ""))


def evaluate():
    sel = json.loads((OUT / "selection.json").read_text())
    obs = {}
    for r in csv.DictReader(open(OUT / "summary.csv")):
        obs[(r["layout"], float(r["lam"]))] = r
    res = dict(selection=sel)
    for lam in (0.3, 1.0):
        rows = {n: (float(obs[(n, lam)]["d_xfit_k1_IPC2"]), float(obs[(n, lam)]["se_xfit_k1_IPC2"]),
                    float(obs[(n, lam)]["d_xfit_k0_IPC2"])) for n in sel["LOW"] + sel["HIGH"]}
        lo = np.array([rows[n][0] for n in sel["LOW"]]); hi = np.array([rows[n][0] for n in sel["HIGH"]])
        slo = np.array([rows[n][1] for n in sel["LOW"]]); shi = np.array([rows[n][1] for n in sel["HIGH"]])
        diff = hi.mean() - lo.mean()
        se = np.sqrt((slo ** 2).sum() + (shi ** 2).sum()) / 3
        r = dict(per_layout={n: dict(d_xfit_k1=v[0], se=v[1], d_xfit_k0=v[2]) for n, v in rows.items()},
                 mean_low=lo.mean(), mean_high=hi.mean(), diff=diff, diff_se=se)
        if lam == 0.3:
            r["C1_each_low_below_0.25"] = {n: rows[n][0] < 0.25 for n in sel["LOW"]}
            r["C1_pass"] = all(r["C1_each_low_below_0.25"].values())
            r["C2_pass"] = bool(diff > 2 * se)
        res[f"lam{lam:g}"] = r
        print(f"lam={lam}: " + "  ".join(f"{n} {rows[n][0]:+.2f}±{rows[n][1]:.2f}" for n in sel["LOW"] + sel["HIGH"]))
        print(f"   mean LOW {lo.mean():+.3f}  HIGH {hi.mean():+.3f}  diff {diff:+.3f} ± {se:.3f}")
    print("C1 pass:", res["lam0.3"]["C1_pass"], res["lam0.3"]["C1_each_low_below_0.25"], " C2 pass:", res["lam0.3"]["C2_pass"])
    (OUT / "evaluation.json").write_text(json.dumps(res, indent=1, default=bool))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    evaluate() if ap.parse_args().evaluate else select()
