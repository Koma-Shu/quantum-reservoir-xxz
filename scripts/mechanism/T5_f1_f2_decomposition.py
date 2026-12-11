"""Decompose the IPC2 difference between follow-up layouts F1 {0,3,4,6,7} and F2 {3,4,6,7,9}.

Both have the defect on site 5 and the same inputs within distance 3 of it (3,4,6,7); they differ only
in one far input (site 0 vs site 9).  At N=11 F1 gains almost nothing while F2 gains +0.68 (lambda=0.3).
Uses the saved features of scripts/n11_followup.py (no new simulation); P1/P3 from n11_confirm as
references (seeds 0-2 there).

Feature order: X_0..X_10, Y_0..Y_10, Z_0..Z_10, ZZ_(k,k+1) for k=0..9  (43 features).

Parts
  A  readout blocks (full, X+Z, Y+ZZ, X, Y, Z, ZZ)
  B  site ablation: drop every feature touching site j; and local/far feature subsets
  C  per-target map: change of capacity per (k1,k2) target
  D  linear memory (MC, delays 0..12) and train-vs-test capacity (overfitting cost)
  E  spectrum of the standardised feature correlation matrix (near-degenerate directions)
     and mirror similarity of site pairs (j, 10-j)

Estimator: xfit (mean of 70/30 and reversed split), delays 1..8 unless stated.
Run:  PYTHONPATH=src python scripts/mechanism/T5_f1_f2_decomposition.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

N = 11
MAX_DELAY, WASHOUT, ALPHA = 8, 100, 1e-3
SRC = {
    "F1": (Path("results/n11_followup/features"), range(4)),
    "F2": (Path("results/n11_followup/features"), range(4)),
    "P1": (Path("results/n11_confirm/features"), range(3)),
    "P3": (Path("results/n11_confirm/features"), range(3)),
}
LAMS = (0.0, 0.3, 1.0)
OUT = Path("results/mechanism")

XI = list(range(0, 11))
YI = list(range(11, 22))
ZI = list(range(22, 33))
ZZI = list(range(33, 43))
BLOCKS = {"full": list(range(43)), "X+Z": XI + ZI, "Y+ZZ": YI + ZZI,
          "X": XI, "Y": YI, "Z": ZI, "ZZ": ZZI}


def site_features(j):
    f = [j, 11 + j, 22 + j]
    if j >= 1:
        f.append(33 + j - 1)
    if j <= N - 2:
        f.append(33 + j)
    return f


def subset_sites(sites):
    """Features fully supported on the given set of sites."""
    s = set(sites)
    f = [i for j in sites for i in (j, 11 + j, 22 + j)]
    f += [33 + k for k in range(N - 1) if k in s and k + 1 in s]
    return sorted(f)


def targets(u, min_delay=0, max_delay=MAX_DELAY):
    keys, ys = [], []
    for k1, k2 in itertools.combinations_with_replacement(range(min_delay, max_delay + 1), 2):
        a, b = np.roll(u, k1), np.roll(u, k2)
        ys.append(np.sqrt(5) * 0.5 * (3 * a ** 2 - 1) if k1 == k2 else 3 * a * b)
        keys.append((k1, k2))
    return keys, np.stack(ys, 1)


def caps(F, Y, cols, split, train=False):
    """Per-target capacities (clipped to [0,1]) for feature columns ``cols``."""
    n = len(F)
    ntr = int(0.7 * n)
    tr, te = (np.arange(ntr), np.arange(ntr, n)) if split == "std" else (np.arange(n - ntr, n), np.arange(n - ntr))
    X = F[:, cols]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    ym = Y[tr].mean(0)
    W = np.linalg.solve(Xtr.T @ Xtr + ALPHA * np.eye(len(cols)), Xtr.T @ (Y[tr] - ym))
    Xe, Ye = (Xtr, Y[tr]) if train else (Xte, Y[te])
    P = Xe @ W + ym
    c = 1 - ((Ye - P) ** 2).mean(0) / Ye.var(0)
    return np.clip(c, 0, 1)


def xcaps(F, Y, cols, train=False):
    return 0.5 * (caps(F, Y, cols, "std", train) + caps(F, Y, cols, "rev", train))


def load(name, lam, seed):
    d = np.load(SRC[name][0] / f"{name}_lam{lam:g}_s{seed}.npz")
    sl = slice(MAX_DELAY + WASHOUT, None)
    return d["F"], d["u"], sl


def main():
    res = {}
    for name, (_, seeds) in SRC.items():
        for lam in LAMS:
            for s in seeds:
                F, u, sl = load(name, lam, s)
                keys, Y = targets(u, 0)
                k1mask = np.array([a >= 1 for a, b in keys])
                Fs, Ys = F[sl], Y[sl]
                r = {}
                full = xcaps(Fs, Ys, BLOCKS["full"])
                r["per_target"] = full.tolist()
                r["k1"] = float(full[k1mask].sum())
                r["k0"] = float(full.sum())
                r["blocks"] = {b: float(xcaps(Fs, Ys, c)[k1mask].sum()) for b, c in BLOCKS.items()}
                r["train_k1"] = float(xcaps(Fs, Ys, BLOCKS["full"], train=True)[k1mask].sum())
                r["drop_site"] = [float(xcaps(Fs, Ys, [i for i in range(43) if i not in site_features(j)])[k1mask].sum())
                                  for j in range(N)]
                r["local_3_7"] = float(xcaps(Fs, Ys, subset_sites(range(3, 8)))[k1mask].sum())
                r["local_4_6"] = float(xcaps(Fs, Ys, subset_sites(range(4, 7)))[k1mask].sum())
                r["no_left_0_2"] = float(xcaps(Fs, Ys, subset_sites(range(3, 11)))[k1mask].sum())
                r["no_right_8_10"] = float(xcaps(Fs, Ys, subset_sites(range(0, 8)))[k1mask].sum())
                # linear memory, delays 0..12
                L = np.stack([np.roll(u, k) for k in range(13)], 1)[sl]
                r["MC"] = float(xcaps(Fs, L, BLOCKS["full"]).sum())
                r["MC_k"] = xcaps(Fs, L, BLOCKS["full"]).tolist()
                # spectrum of standardised features
                Z = (Fs - Fs.mean(0)) / (Fs.std(0) + 1e-12)
                ev = np.linalg.eigvalsh(Z.T @ Z / len(Z))[::-1]
                r["eig"] = ev.tolist()
                r["logdet"] = float(np.sum(np.log(np.maximum(ev, 1e-300))))
                # mirror similarity: |corr| between feature of site j and of site 10-j
                mir = {}
                for j in range(5):
                    for lab, off in (("X", 0), ("Y", 11), ("Z", 22)):
                        a, b = Fs[:, off + j], Fs[:, off + N - 1 - j]
                        mir[f"{lab}{j}"] = float(abs(np.corrcoef(a, b)[0, 1])) if a.std() > 1e-12 and b.std() > 1e-12 else float("nan")
                r["mirror_corr"] = mir
                res[f"{name}|{lam:g}|{s}"] = r
                print(name, lam, s, f"k1={r['k1']:.3f}", flush=True)
    res["_keys"] = [list(k) for k in keys]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "T5_f1_f2_decomposition.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
