"""Phase A, full version: memory capacity / IPC vs. defect strength with error bars.

Runs one configuration (default 'reset') (Rx injection with exact-channel reset of the input qubits,
read-out X/Y/Z + nearest-neighbour ZZ) over a log grid of lambda, several evolution times tau,
and several independent input sequences (seeds); the reset channel is averaged over a few
quantum trajectories.  Work units (lambda, tau, seed) are distributed over CPU processes.

Output: one CSV row per (lambda, tau, seed) with <r>, MC, MC per delay, IPC by degree, plus a
summary CSV with mean and standard error over seeds, and a figure.

Usage:
  python scripts/run_phase_a_full.py --n-sites 11 --seeds 10 --taus 0.5,1,2,4 --T 3000 \
      --n-trajectories 4 --workers 4 --out results/phase_a_full/N11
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
from qrc_xxz.reservoir import ExactResetQRC, SequentialQRC
from qrc_xxz.tasks import iid_uniform_input, ipc, memory_capacity

CONFIGS = {
    "reset": dict(encode_axis="x", readout=("x", "y", "z", "zz"), reset_encoded=True),
    "reset_rz": dict(encode_axis="z", readout=("x", "y", "z", "zz"), reset_encoded=True),
    "thesis": dict(encode_axis="z", readout=("x",), reset_encoded=False),
    "rz_xyz": dict(encode_axis="z", readout=("x", "y", "z"), reset_encoded=False),
    "rx_xyz": dict(encode_axis="x", readout=("x", "y", "z"), reset_encoded=False),
    "rx_xyzzz": dict(encode_axis="x", readout=("x", "y", "z", "zz"), reset_encoded=False),
}


def gap_ratio_for(n, Delta, lam, defect_site=None):
    """<r> in the S^z sector; reflection-even block for the central defect, whole sector otherwise
    (an off-centre defect breaks reflection symmetry, so the sector is not further reducible)."""
    c = centre_site(n)
    d = c if defect_site is None else defect_site
    H, st = xxz_defect_sector_hamiltonian(n, 1.0, Delta, lam, n // 2, defect_site=d)
    if d == c:
        H, _, _ = parity_blocks(H, st, n)
    return gap_ratio(eigh(H, eigvals_only=True))


def work(job):
    n, Delta, lam, tau, theta, seed, T, n_traj, encoded, max_delay, ipc_degree, config, defect, exact = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    u = iid_uniform_input(T, seed=seed)
    cfg = CONFIGS[config]
    if exact and cfg["reset_encoded"]:
        q = ExactResetQRC(n_sites=n, Delta=Delta, lam=lam, tau=tau, theta=theta, encoded_sites=encoded,
                          defect_site=defect, encode_axis=cfg["encode_axis"], readout=cfg["readout"])
    else:
        q = SequentialQRC(n_sites=n, Delta=Delta, lam=lam, tau=tau, theta=theta, encoded_sites=encoded,
                          defect_site=defect, seed=seed, n_trajectories=n_traj, **cfg)
    seq = np.repeat(u[:, None], len(encoded), axis=1)
    F = q.transform_sequence(seq)
    mc, caps = memory_capacity(F, u, max_delay=max_delay)
    out = ipc(F, u, max_degree=ipc_degree, max_delay=min(max_delay, 8))
    row = dict(lam=lam, tau=tau, seed=seed, n_features=F.shape[1], MC=mc, IPC_total=out["total"],
               **{f"IPC_deg{d}": v for d, v in out["by_degree"].items()},
               **{f"MC_k{k + 1}": c for k, c in enumerate(caps)})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sites", type=int, default=11)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-trajectories", type=int, default=4)
    ap.add_argument("--taus", type=str, default="0.5,1,2,4")
    ap.add_argument("--lams", type=str, default="0,0.05,0.1,0.2,0.3,0.5,0.7,1,1.5,2,3,5,10,20")
    ap.add_argument("--encoded-sites", type=str, default=None,
                    help="default: even sites excluding the centre site")
    ap.add_argument("--max-delay", type=int, default=12)
    ap.add_argument("--ipc-degree", type=int, default=2)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--config", type=str, default="reset", choices=list(CONFIGS), help="encode/readout/reset configuration")
    ap.add_argument("--exact", action="store_true", help="exact reset channel (ExactResetQRC) instead of trajectories")
    ap.add_argument("--defect-site", type=int, default=None, help="site of the field defect (default: centre). "
                    "An edge site (0 or N-1) keeps the chain integrable: the control experiment")
    ap.add_argument("--out", type=str, default="results/phase_a_full/N11")
    args = ap.parse_args()

    n = args.n_sites
    if n % 2 == 0:
        raise SystemExit("--n-sites must be odd")
    c = centre_site(n)
    defect = c if args.defect_site is None else args.defect_site
    encoded = tuple(int(x) for x in args.encoded_sites.split(",")) if args.encoded_sites else tuple(s for s in range(0, n, 2) if s != c)
    if defect in encoded:
        raise SystemExit(f"defect site {defect} is an encoded site {encoded}; choose --encoded-sites without it")
    lams = [float(x) for x in args.lams.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)

    print(f"N={n} encoded={encoded} defect={defect} lams={lams} taus={taus} seeds={args.seeds} traj={args.n_trajectories} T={args.T}")
    r_of = {lam: gap_ratio_for(n, args.Delta, lam, defect) for lam in lams}
    n_traj = args.n_trajectories if CONFIGS[args.config]["reset_encoded"] else 1  # unitary configs are deterministic
    jobs = [(n, args.Delta, lam, tau, args.theta, seed, args.T, n_traj, encoded, args.max_delay, args.ipc_degree, args.config, defect, args.exact)
            for lam in lams for tau in taus for seed in range(args.seeds)]
    t0 = time.time()
    # resumable: every finished job is appended to <out>_raw.jsonl and skipped on restart
    ckpt = Path(f"{out}_raw.jsonl")
    rows = []
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
        done = {(r["lam"], r["tau"], r["seed"]) for r in rows}
        jobs = [j for j in jobs if (j[2], j[3], j[5]) not in done]
        print(f"resuming: {len(rows)} jobs already done, {len(jobs)} remaining", flush=True)
    n_total = len(rows) + len(jobs)
    with Pool(args.workers) as pool, open(ckpt, "a") as ck:
        for i, row in enumerate(pool.imap_unordered(work, jobs)):
            row["r"] = r_of[row["lam"]]
            rows.append(row)
            ck.write(json.dumps(row) + "\n"); ck.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f"  {len(rows)}/{n_total} done ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["tau"], r["lam"], r["seed"]))
    with open(f"{out}_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # summary: mean and standard error over seeds
    summary = []
    for tau in taus:
        for lam in lams:
            sub = [r for r in rows if r["tau"] == tau and r["lam"] == lam]
            rec = dict(tau=tau, lam=lam, r=r_of[lam], n_seeds=len(sub))
            for key in ("MC", "IPC_total", "IPC_deg1", "IPC_deg2"):
                vals = np.array([r[key] for r in sub if key in r])
                if len(vals):
                    rec[f"{key}_mean"] = float(vals.mean())
                    rec[f"{key}_sem"] = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            summary.append(rec)
    with open(f"{out}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    json.dump({**vars(args), "encoded_sites": encoded, "defect_site_used": defect, "seconds": time.time() - t0}, open(f"{out}_args.json", "w"), indent=1)
    print("wrote", f"{out}_raw.csv", f"{out}_summary.csv")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
        xs = [l if l > 0 else 0.01 for l in lams]
        for tau in taus:
            sub = [s for s in summary if s["tau"] == tau]
            for ax, key in zip(axes, ("MC", "IPC_deg1", "IPC_deg2")):
                ax.errorbar(xs, [s[f"{key}_mean"] for s in sub], yerr=[s[f"{key}_sem"] for s in sub], fmt="o-", capsize=2, label=f"tau={tau}")
        for ax, ttl in zip(axes, ("memory capacity", "linear IPC (deg 1)", "quadratic IPC (deg 2)")):
            ax.set_xscale("log"); ax.set_xlabel("lambda [J] (0 at 0.01)"); ax.set_title(ttl)
            ax2 = ax.twinx(); ax2.plot(xs, [r_of[l] for l in lams], "k--", alpha=0.35); ax2.set_ylim(0.35, 0.56); ax2.set_ylabel("<r>", color="gray")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Phase A [{args.config}]: N={n}, Delta={args.Delta}, theta={args.theta}, T={args.T}, {args.seeds} seeds x {n_traj} trajectories, encoded={encoded}")
        fig.tight_layout(); fig.savefig(f"{out}.png", dpi=130); print("wrote", f"{out}.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
