"""Split the degree-2 IPC into same-time and cross-time terms.

Degree-2 targets are P2(u_{t-k}) (same time, k1 = k2) or u_{t-k1} u_{t-k2} (cross time, k1 < k2).
For each (layout, lambda, seed) this saves the full 8x8 matrix of degree-2 capacities, so that one
can see which delays carry the change in IPC2 when the defect strength is varied.

Example:
    python scripts/ipc2_decomposition.py --n-sites 11 --lams 0,0.3,10 --seeds 3 \
        --layout adjacent:0,2,4,6,8,10 --layout far:0,2,8,10 --out results/stage_a/ipc2_decomp_N11
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from qrc_xxz.reservoir import ExactResetQRC
from qrc_xxz.tasks import iid_uniform_input, ipc, memory_capacity


def run_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    name, encoded, defect, n, Delta, lam, tau, theta, seed, T, max_delay = job
    u = iid_uniform_input(T, seed=seed)
    q = ExactResetQRC(n_sites=n, Delta=Delta, lam=lam, tau=tau, theta=theta, encoded_sites=encoded,
                      defect_site=defect, encode_axis="x", readout=("x", "y", "z", "zz"))
    F = q.transform_sequence(np.repeat(u[:, None], len(encoded), axis=1))
    mc, _ = memory_capacity(F, u, max_delay=12)
    out = ipc(F, u, max_degree=2, max_delay=max_delay)
    M = np.zeros((max_delay, max_delay))
    for combo, c in out["details"]:
        if len(combo) == 2:
            k1, k2 = combo
            M[k1 - 1, k2 - 1] = c
    return dict(layout=name, encoded=list(encoded), defect=defect, lam=lam, tau=tau, seed=seed, MC=mc,
                IPC2=out["by_degree"][2], IPC2_same=float(np.trace(M)), IPC2_cross=float(np.triu(M, 1).sum()),
                M=M.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sites", type=int, default=11)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lams", default="0,0.3,10")
    ap.add_argument("--max-delay", type=int, default=8)
    ap.add_argument("--defect-site", type=int, default=None)
    ap.add_argument("--layout", action="append", required=True, help="name:site,site,...")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    n = args.n_sites
    defect = n // 2 if args.defect_site is None else args.defect_site
    lams = [float(x) for x in args.lams.split(",")]
    layouts = []
    for spec in args.layout:
        name, sites = spec.split(":")
        layouts.append((name, tuple(int(s) for s in sites.split(","))))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_name(out.name + "_raw.jsonl")
    done = set()
    if raw.exists():
        for line in raw.read_text().splitlines():
            r = json.loads(line)
            done.add((r["layout"], r["lam"], r["seed"]))
    jobs = [(name, enc, defect, n, args.Delta, lam, args.tau, args.theta, seed, args.T, args.max_delay)
            for name, enc in layouts for lam in lams for seed in range(args.seeds)
            if (name, lam, seed) not in done]
    print(f"N={n} defect={defect} layouts={layouts} lams={lams} seeds={args.seeds}: {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex, raw.open("a") as fh:
        for i, r in enumerate(ex.map(run_job, jobs), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"  {i}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)
    summarize(raw, out)


def summarize(raw: Path, out: Path):
    rows = [json.loads(l) for l in raw.read_text().splitlines()]
    base = {(r["layout"], r["seed"]): r for r in rows if r["lam"] == 0.0}
    lines = ["layout,lam,n,IPC2,dIPC2,dIPC2_se,dSame,dSame_se,dCross,dCross_se"]
    mats = {}
    for name in sorted({r["layout"] for r in rows}):
        for lam in sorted({r["lam"] for r in rows if r["layout"] == name}):
            rs = [r for r in rows if r["layout"] == name and r["lam"] == lam and (name, r["seed"]) in base]
            if not rs:
                continue
            d = {k: np.array([r[k] - base[(name, r["seed"])][k] for r in rs]) for k in ("IPC2", "IPC2_same", "IPC2_cross")}
            se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
            lines.append(f"{name},{lam},{len(rs)},{np.mean([r['IPC2'] for r in rs]):.4f},"
                         f"{d['IPC2'].mean():.4f},{se(d['IPC2']):.4f},{d['IPC2_same'].mean():.4f},{se(d['IPC2_same']):.4f},"
                         f"{d['IPC2_cross'].mean():.4f},{se(d['IPC2_cross']):.4f}")
            mats[(name, lam)] = np.mean([np.array(r["M"]) - np.array(base[(name, r["seed"])]["M"]) for r in rs], axis=0)
    out.with_name(out.name + "_summary.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = [k for k in mats if k[1] != 0.0]
        fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.0), squeeze=False)
        vmax = max(np.abs(mats[k]).max() for k in keys) or 1.0
        for ax, k in zip(axes[0], keys):
            im = ax.imshow(mats[k], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower",
                           extent=[0.5, mats[k].shape[0] + 0.5, 0.5, mats[k].shape[0] + 0.5])
            ax.set_title(f"{k[0]}, $\\lambda$={k[1]:g}", fontsize=9)
            ax.set_xlabel("$k_2$"); ax.set_ylabel("$k_1$")
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label=r"$\Delta C(k_1,k_2)$")
        fig.savefig(out.with_name(out.name + ".png"), dpi=130, bbox_inches="tight")
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
