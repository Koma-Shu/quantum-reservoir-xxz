"""Revised thesis, chapter 5.3: the original classification task (UCI Robot Execution Failures lp5)
re-done with the corrected reservoir, side by side with the thesis-as-described and
thesis-as-implemented feature maps.

Configurations
  proposed   : input qubits reset and re-prepared as Rx(theta*u)|+i>, read-out X/Y/Z + ZZ (corrected method)
  rz_reset   : same, but re-prepared as Rz(theta*u)|+i> (the thesis' Rz encoding with a reset)
  unitary_rz : thesis as described in eq. (4.5): Rz rotation applied to the carried state, read-out X
  legacy     : thesis as implemented: state reset every step, features |<X>|^2 (LegacyFeatureMap)

Inputs: each of the 6 channels is z-scored over the data set and mapped to u = clip(z/3, -1, 1);
theta = 1 rad, so every rotation angle lies in [-1, 1] rad (no phase wrapping).
Evaluation: multinomial logistic regression on standardised features, 5x repeated stratified
5-fold CV (mean +/- std over repeats), plus classical baselines.
Read-out features (--pooling):
  flat   : the read-outs of all 15 time steps concatenated (what the thesis did; 645 features for
           the reset configurations, which over-fits 164 samples)
  pooled : per observable, the time mean, time standard deviation and final value (129 features)

Usage: python scripts/run_thesis_revision.py --taus 1,2 --workers 4 --out results/thesis_revision/lp5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from qrc_xxz.data import DEFAULT_PATH, load_robot_failures
from qrc_xxz.evaluation import baseline_table, repeated_cv_accuracy
from qrc_xxz.reservoir import LegacyFeatureMap, SequentialQRC

N = 11
ENCODED = (0, 2, 4, 6, 8, 10)  # 6 channels; the defect (centre, site 5) is never an input site
CONFIGS = {
    "proposed": dict(encode_axis="x", readout=("x", "y", "z", "zz"), reset_encoded=True),
    "rz_reset": dict(encode_axis="z", readout=("x", "y", "z", "zz"), reset_encoded=True),
    "unitary_rz": dict(encode_axis="z", readout=("x",), reset_encoded=False),
}


def prepare_inputs(path):
    X, y = load_robot_failures(path, normalise="channel")
    return np.clip(X / 3.0, -1.0, 1.0), y


def pool_time(F3):
    """(n_samples, T, n_obs) -> per-observable time mean, std and final value."""
    return np.concatenate([F3.mean(1), F3.std(1), F3[:, -1]], axis=1)


def features(job):
    name, lam, tau, n_traj, path, pooling = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    U, y = prepare_inputs(path)
    if name == "legacy":
        X_raw, _ = load_robot_failures(path)  # the legacy map used raw integers and theta = pi/90
        fm = LegacyFeatureMap(n_sites=N, lam=lam, tau=tau, defect_site=5)
        F3 = np.stack([fm.closed_form(x) for x in X_raw])
    else:
        cfg = CONFIGS[name]
        q = SequentialQRC(n_sites=N, lam=lam, tau=tau, theta=1.0, encoded_sites=ENCODED, defect_site=5,
                          n_trajectories=n_traj if cfg["reset_encoded"] else 1, seed=0, **cfg)
        F3 = np.stack([q.transform_sequence(u, sequence_index=i) for i, u in enumerate(U)])
    F = pool_time(F3) if pooling == "pooled" else F3.reshape(len(F3), -1)
    m, s = repeated_cv_accuracy(F, y)
    return dict(config=name, pooling=pooling, lam=lam, tau=tau, n_features=F.shape[1], acc_mean=m, acc_std=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--lams", default="0,0.1,0.3,0.5,1,1.5,2,3,5,10")
    ap.add_argument("--taus", default="1,2")
    ap.add_argument("--configs", default="proposed,rz_reset,unitary_rz,legacy")
    ap.add_argument("--n-trajectories", type=int, default=4)
    ap.add_argument("--pooling", default="flat", choices=["flat", "pooled"])
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--out", default="results/thesis_revision/lp5")
    args = ap.parse_args()

    lams = [float(x) for x in args.lams.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    names = args.configs.split(",")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(n, l, t, args.n_trajectories, args.data, args.pooling) for n in names for t in taus for l in lams]
    t0 = time.time(); rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(features, jobs)):
            rows.append(r)
            print(f"  {i + 1}/{len(jobs)} {r['config']:10s} tau={r['tau']:g} lam={r['lam']:5g} acc={r['acc_mean']:.3f}±{r['acc_std']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (names.index(r["config"]), r["tau"], r["lam"]))
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    U, y = prepare_inputs(args.data)
    X_raw, _ = load_robot_failures(args.data)
    base = baseline_table(X_raw, y)
    json.dump({"baselines": base, "args": vars(args), "seconds": time.time() - t0}, open(f"{out}_meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(base, indent=1, ensure_ascii=False))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(taus), figsize=(5.2 * len(taus), 4), squeeze=False)
        xs = [l if l > 0 else 0.03 for l in lams]
        labels = {"proposed": "corrected (reset, Rx, XYZ+ZZ)", "rz_reset": "reset, Rz, XYZ+ZZ",
                  "unitary_rz": "thesis as described (Rz, X, no reset)", "legacy": "thesis as implemented"}
        for ax, tau in zip(axes[0], taus):
            for n in names:
                sub = [r for r in rows if r["config"] == n and r["tau"] == tau]
                ax.errorbar(xs, [r["acc_mean"] for r in sub], yerr=[r["acc_std"] for r in sub], fmt="o-", capsize=2, label=labels.get(n, n))
            for k, (m, _) in base.items():
                if "mean/std" in k:
                    ax.axhline(m, color="gray", ls="--", lw=1, label="classical: per-channel statistics")
                if "majority" in k:
                    ax.axhline(m, color="gray", ls=":", lw=1, label="majority class")
            ax.set_xscale("log"); ax.set_xlabel("lambda [J] (0 at 0.03)"); ax.set_ylabel("accuracy (5x5-fold CV)")
            ax.set_title(f"lp5 classification, N={N}, tau={tau:g}, {args.pooling} features")
        axes[0][0].legend(fontsize=7, loc="lower left")
        fig.tight_layout(); fig.savefig(f"{out}.png", dpi=130); print("wrote", f"{out}.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
