"""Split dIPC2 by target delay for the 20 N=11 layouts with saved features.

Components (delays 0..K, xfit estimator, same seed at lambda and lambda=0):
  P2(u_t)        same-delay target at delay 0
  cur_x_past     u_t * u_{t-k}, k = 1..K
  same_past      P2(u_{t-k}), k >= 1
  cross_past     u_{t-a} * u_{t-b}, 1 <= a < b <= K
The usual IPC2 window (delays 1..K) is same_past + cross_past.

Run: PYTHONPATH=src python scripts/mechanism/T8_delay_split.py [--K 8]
Output: results/mechanism/T8_delay_split_K{K}.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

ALPHA, SL = 1e-3, slice(108, None)
LAYOUTS = ["P1", "P2", "P3", "Q1", "Q2", "Q3", "R1", "R2"] + [f"F{i}" for i in range(1, 9)] + [f"G{i}" for i in range(1, 5)]


def fdir(n):
    return Path("results/n11_confirm/features" if n[0] in "PQR" else "results/n11_followup/features")


def seeds(n):
    return range(3) if n[0] in "PQR" else range(4)


def targets(u, K):
    keys, ys = [], []
    for a, b in itertools.combinations_with_replacement(range(K + 1), 2):
        x, y = np.roll(u, a), np.roll(u, b)
        ys.append(np.sqrt(5) * 0.5 * (3 * x ** 2 - 1) if a == b else 3 * x * y)
        keys.append((a, b))
    return keys, np.stack(ys, 1)


def caps(F, Y, split):
    n = len(F); ntr = int(0.7 * n)
    tr, te = (np.arange(ntr), np.arange(ntr, n)) if split == "std" else (np.arange(n - ntr, n), np.arange(n - ntr))
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-12
    A, B = (F[tr] - mu) / sd, (F[te] - mu) / sd
    ym = Y[tr].mean(0)
    W = np.linalg.solve(A.T @ A + ALPHA * np.eye(F.shape[1]), A.T @ (Y[tr] - ym))
    return np.clip(1 - ((Y[te] - (B @ W + ym)) ** 2).mean(0) / Y[te].var(0), 0, 1)


def xcaps(F, Y):
    return 0.5 * (caps(F, Y, "std") + caps(F, Y, "rev"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--K", type=int, default=8); K = ap.parse_args().K
    groups = {"P2_ut": lambda a, b: a == 0 and b == 0, "cur_x_past": lambda a, b: a == 0 and b > 0,
              "same_past": lambda a, b: a == b > 0, "cross_past": lambda a, b: 0 < a < b}
    rows = []
    for n in LAYOUTS:
        for lam in (0.3, 1.0):
            vals = {g: [] for g in groups}
            for s in seeds(n):
                c = {}
                for l in (0.0, lam):
                    d = np.load(fdir(n) / f"{n}_lam{l:g}_s{s}.npz")
                    keys, Y = targets(d["u"], K)
                    c[l] = xcaps(d["F"][SL], Y[SL])
                dc = c[lam] - c[0.0]
                for g, f in groups.items():
                    vals[g].append(sum(v for (a, b), v in zip(keys, dc) if f(a, b)))
            r = dict(layout=n, lam=lam, n=len(list(seeds(n))))
            for g, v in vals.items():
                r[g] = round(float(np.mean(v)), 4); r[g + "_se"] = round(float(np.std(v, ddof=1) / np.sqrt(len(v))), 4)
            r["window_1_K"] = round(r["same_past"] + r["cross_past"], 4)
            r["window_0_K"] = round(r["window_1_K"] + r["P2_ut"] + r["cur_x_past"], 4)
            rows.append(r); print(r, flush=True)
    out = Path(f"results/mechanism/T8_delay_split_K{K}.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
