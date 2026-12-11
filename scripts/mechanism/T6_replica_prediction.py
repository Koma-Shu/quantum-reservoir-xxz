"""Pre-registered prediction for the replica test layouts G1-G4 (defect on site 5).

Descriptor D1 (computed from lambda=0 features only): standardise the features, regress X_5 and Z_5
(in-sample least squares) on the X and Z features of all sites j with |j-5| >= 2, and take
-log10(1 - R^2), averaged over X_5, Z_5 and seeds.  Large D1 means the defect site's lambda=0 signal is
reproduced by sites the defect does not touch ("replica"), so the small even-parity signal the defect
writes onto X_5/Z_5 can be isolated by cancellation.

Fit: linear regression of dIPC2 (xfit, delays 1..8, vs lambda=0) on D1 over the 16 earlier layouts
(P/Q/R from n11_confirm, F1-F8 from n11_followup), separately for lambda=0.3 and 1.  A neighbour-count
fit (inputs on sites 4 and 6) is given for comparison.  Predictions for the new layouts are written to
results/mechanism/T6_replica_prediction.json BEFORE their lambda>0 runs exist.

  --evaluate : after the lambda>0 runs, compare the stored predictions with the observed values.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SL = slice(108, None)
OLD = {"P1": (0, 2, 4, 6, 8), "P2": (0, 4, 6, 7, 9), "P3": (1, 4, 6, 8, 9), "Q1": (1, 3, 4, 7, 9),
       "Q2": (0, 2, 4, 7, 9), "Q3": (0, 3, 6, 8, 9), "R1": (0, 2, 3, 7, 8), "R2": (1, 2, 7, 9, 10),
       "F1": (0, 3, 4, 6, 7), "F2": (3, 4, 6, 7, 9), "F3": (0, 3, 4, 7, 9), "F4": (1, 2, 4, 7, 9),
       "F5": (2, 4, 6, 8, 9), "F6": (0, 4, 6, 8, 9), "F7": (0, 2, 4, 8, 9), "F8": (1, 3, 7, 9, 10)}
NEW = {"G1": (2, 3, 4, 6, 7), "G2": (0, 1, 4, 6, 9), "G3": (0, 1, 4, 6, 8), "G4": (1, 2, 4, 6, 7)}
PRIOR = {"G1": "no replica; -0.1..+0.15", "G2": "no replica; 0..+0.2",
         "G3": "replica site 7; +0.7..+1.0", "G4": "replica site 3; +0.7..+1.0"}  # stated before any G run
OUT = Path("results/mechanism/T6_replica_prediction.json")


def fdir(n):
    return Path("results/n11_confirm/features" if n[0] in "PQR" else "results/n11_followup/features")


def seeds(n):
    return range(3) if n[0] in "PQR" else range(4)


def far_xz(rad=2):
    c = []
    for j in range(11):
        if abs(j - 5) >= rad:
            c += [j, 22 + j]
    return c


def d1(n, lam=0.0):
    vals = []
    for s in seeds(n):
        F = np.load(fdir(n) / f"{n}_lam{lam:g}_s{s}.npz")["F"][SL]
        F = (F - F.mean(0)) / F.std(0)
        X = F[:, far_xz()]
        for t in (5, 27):
            y = F[:, t]
            r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
            vals.append(-np.log10(r.var() / y.var()))
    return float(np.mean(vals))


def observed():
    d = {}
    for f in ("results/n11_confirm/summary.csv", "results/n11_followup/summary.csv"):
        if Path(f).exists():
            for r in csv.DictReader(open(f)):
                if float(r["lam"]) > 0:
                    d[(r["layout"], float(r["lam"]))] = (float(r["d_xfit_k1_IPC2"]), float(r["se_xfit_k1_IPC2"]))
    return d


def nn(L):
    return sum(j in L for j in (4, 6))


def predict():
    obs = observed()
    D = {n: d1(n) for n in list(OLD) + list(NEW)}
    out = {"D1": D, "fits": {}, "predictions": {}, "prior_ranges": PRIOR}
    for lam in (0.3, 1.0):
        y = np.array([obs[(n, lam)][0] for n in OLD])
        x = np.array([D[n] for n in OLD])
        b = np.polyfit(x, y, 1)
        res_sd = float(np.std(y - np.polyval(b, x), ddof=2))
        xn = np.array([nn(L) for L in OLD.values()], float)
        bn = np.polyfit(xn, y, 1)
        out["fits"][f"{lam:g}"] = dict(D1_slope=b[0], D1_icpt=b[1], D1_resid_sd=res_sd,
                                       nn_slope=bn[0], nn_icpt=bn[1])
        for n, L in NEW.items():
            out["predictions"].setdefault(n, {})[f"{lam:g}"] = dict(
                D1=float(np.polyval(b, D[n])), D1_pm=res_sd, nn=float(np.polyval(bn, nn(L))))
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("fits", "predictions")}, indent=1))
    print("D1:", {k: round(v, 2) for k, v in D.items()})


def evaluate():
    P = json.loads(OUT.read_text())
    obs = observed()
    rows = []
    for n in NEW:
        for lam in ("0.3", "1"):
            o, se = obs[(n, float(lam))]
            p = P["predictions"][n][lam]
            rows.append(dict(layout=n, lam=lam, observed=o, se=se, pred_D1=p["D1"], pm=p["D1_pm"],
                             within=abs(o - p["D1"]) <= 2 * p["D1_pm"], pred_nn=p["nn"]))
            print(f"{n} lam={lam}: observed {o:+.2f}±{se:.2f}  D1-pred {p['D1']:+.2f}±{p['D1_pm']:.2f}  "
                  f"nn-pred {p['nn']:+.2f}  prior {P['prior_ranges'][n]}")
    P["evaluation"] = rows
    OUT.write_text(json.dumps(P, indent=1, default=bool))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    evaluate() if a.evaluate else predict()
