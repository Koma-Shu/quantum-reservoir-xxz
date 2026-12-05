"""Phase A pilot (docs/03 §3): memory capacity and IPC of the sequential QRC vs. defect strength,
plotted against the gap ratio <r> of the same Hamiltonian.

Configurations compared (encode axis / read-out):
  thesis : Rz encoding, read-out X only          (the thesis design, but with memory)
  rz_xyz : Rz encoding, read-out X,Y,Z
  rx_xyz : Rx encoding, read-out X,Y,Z           (coherence-injecting encoding)
  reset  : Rx encoding with reset of input qubits, read-out X,Y,Z,ZZ (Fujii–Nakajima style).
           The reset channel is simulated by trajectory unravelling and averaged over
           --n-trajectories; --exact uses the density-matrix channel instead (N <= 9 recommended).

Note: with the default even-site encoding, for N = 9 (and every N with N ≡ 1 mod 4) the central
defect site IS an encoded site and is reset at every step; for N = 11, 15 it is not.  Compare
sizes with this in mind, or pass --encoded-sites explicitly.

Usage: python scripts/run_phase_a.py --n-sites 9 --T 1500 --out results/phase_a/phase_a_N9
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from qrc_xxz.hamiltonian import centre_site, parity_blocks, xxz_defect_sector_hamiltonian
from qrc_xxz.level_stats import gap_ratio
from qrc_xxz.reservoir import DensityMatrixQRC, SequentialQRC
from qrc_xxz.tasks import iid_uniform_input, ipc, memory_capacity

CONFIGS = {
    "thesis": dict(encode_axis="z", readout=("x",), reset_encoded=False),
    "rz_xyz": dict(encode_axis="z", readout=("x", "y", "z"), reset_encoded=False),
    "rx_xyz": dict(encode_axis="x", readout=("x", "y", "z"), reset_encoded=False),
    "reset": dict(encode_axis="x", readout=("x", "y", "z", "zz"), reset_encoded=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sites", type=int, default=9)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=1500)
    ap.add_argument("--lams", type=str, default="0,0.02,0.05,0.1,0.2,0.3,0.5,0.7,1,1.5,2,3,5,10,20")
    ap.add_argument("--configs", type=str, default=",".join(CONFIGS))
    ap.add_argument("--max-delay", type=int, default=12)
    ap.add_argument("--ipc-degree", type=int, default=2)
    ap.add_argument("--out", type=str, default="results/phase_a/phase_a")
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from an existing <out>.csv")
    ap.add_argument("--n-trajectories", type=int, default=1, help="trajectories averaged for stochastic (reset) runs")
    ap.add_argument("--exact", action="store_true", help="use DensityMatrixQRC (exact channel; N <= 9)")
    ap.add_argument("--encoded-sites", type=str, default=None, help="comma-separated sites; default even sites")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    n = args.n_sites
    if n % 2 == 0:
        raise SystemExit("--n-sites must be odd (central defect + parity-resolved <r>)")
    lams = [float(x) for x in args.lams.split(",")]
    u = iid_uniform_input(args.T, seed=args.seed)
    encoded = tuple(int(x) for x in args.encoded_sites.split(",")) if args.encoded_sites else tuple(range(0, n, 2))
    if centre_site(n) in encoded:
        print(f"NOTE: the defect site {centre_site(n)} is among the encoded sites {encoded} (it is reset every step in the 'reset' config)")
    rows = []
    t0 = time.time()
    if args.replot:
        with open(f"{args.out}.csv") as f:
            rows = [{k: (v if k == "config" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
        lams = sorted({r_["lam"] for r_ in rows})
    for lam in ([] if args.replot else lams):
        H, st = xxz_defect_sector_hamiltonian(n, 1.0, args.Delta, lam, n // 2, defect_site=centre_site(n))
        He, _, _ = parity_blocks(H, st, n)  # raises if the defect is not at the centre
        r = gap_ratio(eigh(He, eigvals_only=True))
        for name in args.configs.split(","):
            cfg = CONFIGS[name]
            if args.exact:
                q = DensityMatrixQRC(n_sites=n, Delta=args.Delta, lam=lam, tau=args.tau, theta=args.theta,
                                     encoded_sites=encoded, defect_site=centre_site(n), **cfg)
            else:
                q = SequentialQRC(n_sites=n, Delta=args.Delta, lam=lam, tau=args.tau, theta=args.theta,
                                  encoded_sites=encoded, defect_site=centre_site(n), seed=args.seed,
                                  n_trajectories=args.n_trajectories, **cfg)
            seq = np.repeat(u[:, None], len(encoded), axis=1)
            F = q.transform_sequence(seq)
            mc, caps = memory_capacity(F, u, max_delay=args.max_delay)
            out = ipc(F, u, max_degree=args.ipc_degree, max_delay=min(args.max_delay, 8))
            row = dict(lam=lam, r=r, config=name, n_features=F.shape[1], MC=mc,
                       **{f"IPC_deg{d}": v for d, v in out["by_degree"].items()}, IPC_total=out["total"],
                       **{f"MC_k{k+1}": c for k, c in enumerate(caps)})
            rows.append(row)
            print(f"lam={lam:6.2f} <r>={r:.3f} {name:7s} feats={F.shape[1]:3d} MC={mc:6.2f} " +
                  " ".join(f"IPC{d}={v:5.2f}" for d, v in out['by_degree'].items()) + f"  ({time.time()-t0:5.0f}s)")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    if not args.replot:
        with open(f"{out}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        json.dump(vars(args), open(f"{out}_args.json", "w"), indent=1)
        print("wrote", f"{out}.csv")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        xs = [l if l > 0 else 0.01 for l in lams]
        for name in args.configs.split(","):
            sub = [r_ for r_ in rows if r_["config"] == name]
            axes[0].plot(xs, [r_["MC"] for r_ in sub], "o-", label=name)
            axes[1].plot(xs, [r_["IPC_total"] for r_ in sub], "o-", label=name)
            if args.ipc_degree >= 2:
                frac = [r_["IPC_deg2"] / r_["IPC_total"] if r_["IPC_total"] > 0.2 else np.nan for r_ in sub]
                axes[2].plot(xs, frac, "o-", label=name)  # NaN where total IPC is negligible (0/0 noise)
        for ax, ttl in zip(axes, ["memory capacity", "total IPC (deg<=%d)" % args.ipc_degree, "nonlinear fraction IPC_deg2/IPC_total (shown if IPC>0.2)"]):
            ax.set_xscale("log"); ax.set_xlabel("lambda [J]  (0 plotted at 0.01)"); ax.set_title(ttl)
            ax2 = ax.twinx(); ax2.plot(xs, [r_["r"] for r_ in rows if r_["config"] == args.configs.split(",")[0]], "k--", alpha=0.4)
            ax2.set_ylabel("<r>", color="gray"); ax2.set_ylim(0.35, 0.56)
        axes[0].legend(fontsize=8)
        mode = "exact channel" if args.exact else f"{args.n_trajectories} trajectorie(s)"
        fig.suptitle(f"Phase A pilot: N={n}, Delta={args.Delta}, tau={args.tau}, theta={args.theta}, T={args.T}, reset: {mode}")
        fig.tight_layout(); fig.savefig(f"{out}.png", dpi=130); print("wrote", f"{out}.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
