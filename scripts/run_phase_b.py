"""Phase B ablation: does the lambda dependence of memory survive changes of encoding axis,
read-out set, time multiplexing and the *strength* of the non-unitarity (reset probability)?

Each variant is run on a reduced lambda grid with several input sequences; output is one CSV of
(variant, lambda, seed) rows, a summary with mean/SEM and a figure with one panel per family.

Usage: python scripts/run_phase_b.py --n-sites 11 --seeds 5 --T 3000 --workers 4 --out results/phase_b/N11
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
from scipy.linalg import eigh

from qrc_xxz.hamiltonian import centre_site, parity_blocks, xxz_defect_sector_hamiltonian
from qrc_xxz.level_stats import gap_ratio
from qrc_xxz.reservoir import SequentialQRC
from qrc_xxz.tasks import iid_uniform_input, ipc, memory_capacity

BASE = dict(encode_axis="x", readout=("x", "y", "z", "zz"), reset_encoded=True, reset_probability=1.0, n_virtual=1)
VARIANTS = {
    # family: encoding axis (with reset)
    "axis:x": dict(BASE),
    "axis:y": dict(BASE, encode_axis="y"),
    "axis:z": dict(BASE, encode_axis="z"),
    # family: read-out set
    "readout:x": dict(BASE, readout=("x",)),
    "readout:z": dict(BASE, readout=("z",)),
    "readout:xyz": dict(BASE, readout=("x", "y", "z")),
    "readout:xyz+zz": dict(BASE),
    # family: time multiplexing
    "virtual:1": dict(BASE),
    "virtual:2": dict(BASE, n_virtual=2),
    "virtual:4": dict(BASE, n_virtual=4),
    # family: reset probability (strength of non-unitarity)
    "reset_p:1.0": dict(BASE),
    "reset_p:0.5": dict(BASE, reset_probability=0.5),
    "reset_p:0.25": dict(BASE, reset_probability=0.25),
    "reset_p:0.0": dict(BASE, reset_encoded=False),
}


def gap_ratio_for(n, Delta, lam):
    H, st = xxz_defect_sector_hamiltonian(n, 1.0, Delta, lam, n // 2, defect_site=centre_site(n))
    He, _, _ = parity_blocks(H, st, n)
    return gap_ratio(eigh(He, eigvals_only=True))


def work(job):
    n, Delta, lam, tau, theta, seed, T, n_traj, encoded, max_delay, name = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = VARIANTS[name]
    u = iid_uniform_input(T, seed=seed)
    stochastic = cfg["reset_encoded"]
    q = SequentialQRC(n_sites=n, Delta=Delta, lam=lam, tau=tau, theta=theta, encoded_sites=encoded,
                      defect_site=centre_site(n), seed=seed, n_trajectories=n_traj if stochastic else 1, **cfg)
    F = q.transform_sequence(np.repeat(u[:, None], len(encoded), axis=1))
    mc, caps = memory_capacity(F, u, max_delay=max_delay)
    out = ipc(F, u, max_degree=2, max_delay=min(max_delay, 8))
    return dict(variant=name, family=name.split(":")[0], lam=lam, tau=tau, seed=seed, n_features=F.shape[1], MC=mc,
                IPC_total=out["total"], IPC_deg1=out["by_degree"][1], IPC_deg2=out["by_degree"][2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sites", type=int, default=11)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-trajectories", type=int, default=4)
    ap.add_argument("--lams", type=str, default="0,0.1,0.3,0.7,1.5,3,10")
    ap.add_argument("--variants", type=str, default=",".join(VARIANTS))
    ap.add_argument("--max-delay", type=int, default=12)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--out", type=str, default="results/phase_b/N11")
    args = ap.parse_args()

    n = args.n_sites
    c = centre_site(n)
    encoded = tuple(s for s in range(0, n, 2) if s != c)
    lams = [float(x) for x in args.lams.split(",")]
    names = args.variants.split(",")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    r_of = {lam: gap_ratio_for(n, args.Delta, lam) for lam in lams}
    jobs = [(n, args.Delta, lam, args.tau, args.theta, seed, args.T, args.n_trajectories, encoded, args.max_delay, name)
            for name in names for lam in lams for seed in range(args.seeds)]
    print(f"N={n} encoded={encoded} variants={names} lams={lams} seeds={args.seeds} jobs={len(jobs)}", flush=True)
    t0 = time.time(); rows = []
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(work, jobs)):
            row["r"] = r_of[row["lam"]]; rows.append(row)
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (names.index(r["variant"]), r["lam"], r["seed"]))
    with open(f"{out}_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summary = []
    for name in names:
        for lam in lams:
            sub = [r for r in rows if r["variant"] == name and r["lam"] == lam]
            rec = dict(variant=name, family=name.split(":")[0], lam=lam, r=r_of[lam], n_seeds=len(sub), n_features=sub[0]["n_features"])
            for key in ("MC", "IPC_total", "IPC_deg1", "IPC_deg2"):
                v = np.array([r[key] for r in sub]); rec[f"{key}_mean"] = float(v.mean())
                rec[f"{key}_sem"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
            summary.append(rec)
    with open(f"{out}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    json.dump({**vars(args), "encoded_sites": encoded, "seconds": time.time() - t0}, open(f"{out}_args.json", "w"), indent=1)
    print("wrote", f"{out}_summary.csv")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fams = sorted({s["family"] for s in summary}, key=lambda f: names.index(next(v for v in names if v.startswith(f))))
        fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 4), squeeze=False)
        xs = [l if l > 0 else 0.01 for l in lams]
        for ax, fam in zip(axes[0], fams):
            for name in [v for v in names if v.startswith(fam + ":")]:
                sub = [s for s in summary if s["variant"] == name]
                ax.errorbar(xs, [s["MC_mean"] for s in sub], yerr=[s["MC_sem"] for s in sub], fmt="o-", capsize=2, label=name.split(":")[1])
            ax.set_xscale("log"); ax.set_title(f"memory capacity — {fam}"); ax.set_xlabel("lambda [J] (0 at 0.01)"); ax.legend(fontsize=8)
        fig.suptitle(f"Phase B ablation: N={n}, tau={args.tau}, theta={args.theta}, T={args.T}, {args.seeds} seeds")
        fig.tight_layout(); fig.savefig(f"{out}.png", dpi=130); print("wrote", f"{out}.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
