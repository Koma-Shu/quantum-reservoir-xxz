"""T1: sector / perturbation-type / geometry test of the "defect next to inputs" IPC2 gain.

Separates, from block-wise and ablated linear read-outs of ONE feature matrix per run,
  H_Z2            : gain comes from breaking the global pi-rotation about y (P_Y = prod_i Y_i),
                    which for lambda=0, a y-field and pure bond rescaling makes X,Z features exactly
                    odd and Y,ZZ features exactly even functions of the input history;
  H_pocket-generic: any local perturbation of the defect site helps (z field and y field alike);
  H_detune        : the perturbation only detunes / decouples the defect (mimicked by weakening
                    its two XY bonds, f = sqrt(2/(2+lambda^2)), no field);
  H_cluster       : graded effect with the size of the non-input cluster containing d.

N=9, Delta=0.5, J=1, tau=1, theta=1, T=2000, ridge 1e-3, seeds 0,1,2, defect d=4.
Layouts (4 inputs, mirror-asymmetric under i -> 8-i):
  A = {0,3,5,6}  (both neighbours of d are inputs, non-input cluster of d = {4})
  B = {1,3,6,8}  (cluster {4,5})
  C = {0,2,6,7}  (cluster {3,4,5})
Perturbations at lambda in {0.3, 1}: z = lambda S^z_d, y = lambda S^y_d,
wb = XY part of bonds (3,4),(4,5) scaled by f; plus common baseline lambda = 0.
All unitaries are built densely with scipy.linalg.expm and swapped into ExactResetQRC.U.

Run (from repo root):
    OMP_NUM_THREADS=2 PYTHONPATH=src python scripts/mechanism/T1_sector_perturbation_geometry.py --workers 2
    PYTHONPATH=src python scripts/mechanism/T1_sector_perturbation_geometry.py --check     # sanity checks only
    PYTHONPATH=src python scripts/mechanism/T1_sector_perturbation_geometry.py --summarize # tables + plots
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg

from qrc_xxz.operators import SX, SY, SZ, op_on_site
from qrc_xxz.reservoir import ExactResetQRC
from qrc_xxz.tasks import _fit_capacity, iid_uniform_input, memory_capacity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mechanism" / "T1_sector_perturbation_geometry"
N, DELTA, J, TAU, THETA, T, D = 9, 0.5, 1.0, 1.0, 1.0, 2000, 4
ALPHA, WASHOUT, TRAIN_FRAC, MAXD = 1e-3, 100, 0.7, 8
LAYOUTS = {"A": (0, 3, 5, 6), "B": (1, 3, 6, 8), "C": (0, 2, 6, 7)}
LAMS = (0.3, 1.0)
PERTS = ("z", "y", "wb")
SEEDS = (0, 1, 2)

# feature layout of ExactResetQRC readout ("x","y","z","zz") at N=9: 9+9+9+8 = 35
IX = list(range(0, N)); IY = list(range(N, 2 * N)); IZ = list(range(2 * N, 3 * N))
IZZ = list(range(3 * N, 3 * N + N - 1))  # pair (i,i+1) -> 3N+i


def site_feats(sites):
    s = set(sites)
    idx = [IX[i] for i in s] + [IY[i] for i in s] + [IZ[i] for i in s]
    idx += [IZZ[i] for i in range(N - 1) if i in s or i + 1 in s]
    return sorted(idx)


ALL = list(range(3 * N + N - 1))
SUBSETS = {
    "full": ALL,
    "YZZ": sorted(IY + IZZ),
    "XZ": sorted(IX + IZ),
    "no_d": sorted(set(ALL) - set(site_feats([D]))),
    "no_d_nbrs": sorted(set(ALL) - set(site_feats([D - 1, D, D + 1]))),
}
BLOCKS = {"X": IX, "Y": IY, "Z": IZ, "ZZ": IZZ}


# ----------------------------------------------------------------------------- Hamiltonians
def hamiltonian(pert: str, lam: float, n=N, Delta=DELTA, d=D) -> np.ndarray:
    f = np.sqrt(2.0 / (2.0 + lam ** 2)) if pert == "wb" else 1.0
    H = 0
    for i in range(n - 1):
        xy = op_on_site(n, i, SX) @ op_on_site(n, i + 1, SX) + op_on_site(n, i, SY) @ op_on_site(n, i + 1, SY)
        fb = f if d in (i, i + 1) else 1.0
        H = H + J * (fb * xy + Delta * op_on_site(n, i, SZ) @ op_on_site(n, i + 1, SZ))
    if pert == "z":
        H = H + lam * op_on_site(n, d, SZ)
    elif pert == "y":
        H = H + lam * op_on_site(n, d, SY)
    elif pert != "wb":
        raise ValueError(pert)
    return H.toarray()


def make_qrc(layout, pert, lam, n=N, d=D, dense=True):
    lam_z = lam if pert == "z" else 0.0
    q = ExactResetQRC(n_sites=n, Delta=DELTA, lam=lam_z, tau=TAU, theta=THETA, encoded_sites=layout,
                      defect_site=d, encode_axis="x", readout=("x", "y", "z", "zz"))
    if dense:
        q.U = scipy.linalg.expm(-1j * hamiltonian(pert, lam, n=n, d=d) * TAU)
    return q


def features(layout, pert, lam, u, **kw):
    q = make_qrc(layout, pert, lam, **kw)
    return q.transform_sequence(np.repeat(u[:, None], len(q.encoded_sites), axis=1))


# ----------------------------------------------------------------------------- measures
def ipc2(F, u, maxd=MAXD):
    """Degree-2 IPC exactly as tasks.ipc (orthonormal Legendre, threshold 0) -> 8x8 matrix."""
    M = np.zeros((maxd, maxd))
    for k1 in range(1, maxd + 1):
        for k2 in range(k1, maxd + 1):
            if k1 == k2:
                y = np.sqrt(5) * 0.5 * (3 * np.roll(u, k1) ** 2 - 1)
            else:
                y = np.sqrt(3) * np.roll(u, k1) * np.sqrt(3) * np.roll(u, k2)
            c = _fit_capacity(F[k2:], y[k2:], WASHOUT, TRAIN_FRAC, ALPHA)
            M[k1 - 1, k2 - 1] = c if c > 0 else 0.0
    return M


def standardized_train(F):
    Fw = F[WASHOUT:]
    n_train = int(len(Fw) * TRAIN_FRAC)
    mu, sd = Fw[:n_train].mean(0), Fw[:n_train].std(0) + 1e-12
    return (Fw[:n_train] - mu) / sd


def rank_and_deff(F):
    Z = standardized_train(F)
    s = np.linalg.svd(Z, compute_uv=False)
    rank = int((s > s[0] * 1e-9).sum())
    deff = float((s ** 2 / (s ** 2 + ALPHA)).sum())
    ev = s ** 2
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())  # participation ratio of the covariance spectrum
    return rank, deff, pr


def analyse(F, u):
    row = {}
    rank, deff, pr = rank_and_deff(F)
    row.update(rank=rank, deff=deff, pr=pr)
    for name, idx in SUBSETS.items():
        Fs = F[:, idx]
        M = ipc2(Fs, u)
        row[f"IPC2_{name}"] = float(M.sum())
        row[f"same_{name}"] = float(np.trace(M))
        row[f"cross_{name}"] = float(np.triu(M, 1).sum())
        row[f"npairs05_{name}"] = int((M > 0.05).sum())
        row[f"rank_{name}"] = rank_and_deff(Fs)[0]
        if name == "full":
            row["M_full"] = M.tolist()
        if name in ("full", "YZZ", "XZ"):
            row[f"MC_{name}"] = memory_capacity(Fs, u, max_delay=12)[0]
    # defect-site statistics (meaningful as diagnostics at every lambda)
    xd, yd, zd = F[WASHOUT:, IX[D]], F[WASHOUT:, IY[D]], F[WASHOUT:, IZ[D]]
    row["bloch_rms_d"] = float(np.sqrt(np.mean(xd ** 2 + yd ** 2 + zd ** 2)))
    row["std_Zd"] = float(zd.std()); row["std_Xd"] = float(xd.std()); row["std_Yd"] = float(yd.std())
    return row


def even_ratios(Fp, Fm):
    """Fraction of (post-washout) variance in the even part (F(u)+F(-u))/2, per block."""
    out = {}
    E, O = (Fp + Fm) / 2, (Fp - Fm) / 2
    for b, idx in BLOCKS.items():
        e = E[WASHOUT:, idx]; o = O[WASHOUT:, idx]
        ve = e.var(0).sum(); vo = o.var(0).sum()
        out[f"even_{b}"] = float(ve / (ve + vo)) if ve + vo > 0 else float("nan")
        # also the variance-weighted mean of the even part (constant offsets excluded by var)
    return out


# ----------------------------------------------------------------------------- jobs
def job_list():
    jobs = []
    for L in LAYOUTS:
        for seed in SEEDS:
            jobs.append((L, "none", 0.0, seed))
            for pert in PERTS:
                for lam in LAMS:
                    jobs.append((L, pert, lam, seed))
    return jobs


def run_job(job):
    L, pert, lam, seed = job
    t0 = time.time()
    u = iid_uniform_input(T, seed=seed)
    pk = "z" if pert == "none" else pert
    F = features(LAYOUTS[L], pk, lam, u)
    row = dict(layout=L, pert=pert, lam=lam, seed=seed, n_features=F.shape[1])
    row.update(analyse(F, u))
    if seed == 0:
        Fm = features(LAYOUTS[L], pk, lam, -u)
        row.update(even_ratios(F, Fm))
        np.savez_compressed(OUT.parent / "T1_sector_perturbation_geometry_features" / f"{L}_{pert}_{lam}_s0.npz",
                            Fp=F.astype(np.float32), Fm=Fm.astype(np.float32))
    row["seconds"] = time.time() - t0
    return row


# ----------------------------------------------------------------------------- checks
def checks():
    out = {}
    # (1) dense-expm z path == BlockPropagator z path
    u = iid_uniform_input(400, seed=0)
    for lam in (0.0, 1.0):
        Fa = features(LAYOUTS["A"], "z", lam, u, dense=True)
        Fb = features(LAYOUTS["A"], "z", lam, u, dense=False)
        out[f"dense_vs_block_z_lam{lam}"] = float(np.abs(Fa - Fb).max())
    # (2) Hamiltonian sanity: wb at lambda=0 equals z at 0; y field is Hermitian imaginary part
    out["H_wb0_minus_H_z0"] = float(np.abs(hamiltonian("wb", 0.0) - hamiltonian("z", 0.0)).max())
    out["H_y_hermitian"] = float(np.abs(hamiltonian("y", 1.0) - hamiltonian("y", 1.0).conj().T).max())
    # (3) reproduce phase_a_N9_exact lambda=0 (even sites, d=4 encoded, T=1500, seed 0)
    from qrc_xxz.tasks import ipc
    u = iid_uniform_input(1500, seed=0)
    F = features((0, 2, 4, 6, 8), "z", 0.0, u)
    mc, _ = memory_capacity(F, u, max_delay=12)
    r = ipc(F, u, max_degree=2, max_delay=8)
    out["ref_N9_even_MC"] = mc; out["ref_N9_even_IPC2"] = r["by_degree"][2]
    out["ref_expected"] = "MC=2.92397, IPC2=2.06927 (results/phase_a/phase_a_N9_exact.csv, lam=0)"
    out["ipc2_custom_vs_tasks"] = float(abs(ipc2(F, u).sum() - r["by_degree"][2]))
    print(json.dumps(out, indent=1))
    (OUT.parent / "T1_sector_perturbation_geometry_checks.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- summary
def summarize():
    raw = OUT.with_name(OUT.name + "_raw.jsonl")
    rows = [json.loads(l) for l in raw.read_text().splitlines()]
    base = {(r["layout"], r["seed"]): r for r in rows if r["pert"] == "none"}
    keys = ["IPC2_full", "IPC2_YZZ", "IPC2_XZ", "IPC2_no_d", "IPC2_no_d_nbrs", "same_full", "cross_full",
            "same_XZ", "cross_XZ", "npairs05_full", "MC_full", "MC_YZZ", "MC_XZ", "deff", "pr", "rank"]
    se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    lines = ["layout,pert,lam,n,rank_min,rank_max," + ",".join(f"{k},d{k},d{k}_se" for k in keys)
             + ",even_X,even_Y,even_Z,even_ZZ,bloch_rms_d,std_Zd"]
    table = {}
    for L in LAYOUTS:
        for pert, lam in [("none", 0.0)] + [(p, l) for p in PERTS for l in LAMS]:
            rs = [r for r in rows if r["layout"] == L and r["pert"] == pert and r["lam"] == lam and (L, r["seed"]) in base]
            if not rs:
                continue
            ranks = [r["rank"] for r in rs]
            parts = [L, pert, f"{lam:g}", str(len(rs)), str(min(ranks)), str(max(ranks))]
            ent = {}
            for k in keys:
                v = np.array([r[k] for r in rs], float)
                dv = np.array([r[k] - base[(L, r["seed"])][k] for r in rs], float)
                parts += [f"{v.mean():.4f}", f"{dv.mean():.4f}", f"{se(dv):.4f}"]
                ent[k] = (v.mean(), dv.mean(), se(dv))
            s0 = [r for r in rs if r["seed"] == 0]
            for b in ("X", "Y", "Z", "ZZ"):
                parts.append(f"{s0[0][f'even_{b}']:.3e}" if s0 and f"even_{b}" in s0[0] else "")
            parts += [f"{np.mean([r['bloch_rms_d'] for r in rs]):.4f}", f"{np.mean([r['std_Zd'] for r in rs]):.4f}"]
            lines.append(",".join(parts))
            ent["M"] = np.mean([np.array(r["M_full"]) - np.array(base[(L, r["seed"])]["M_full"]) for r in rs], axis=0)
            table[(L, pert, lam)] = ent
    OUT.with_name(OUT.name + "_summary.csv").write_text("\n".join(lines) + "\n")
    # compact printout
    print(f"{'L':2} {'pert':5} {'lam':>4} | {'dIPC2 full':>13} {'dY+ZZ':>13} {'dX+Z':>13} {'d(no_d)':>13} {'d(no_d,nb)':>13} | {'dsame':>6} {'dcross':>6} {'dMC':>6} {'dnp':>5} {'ddeff':>6} | rank")
    for (L, pert, lam), e in table.items():
        f = lambda k: f"{e[k][1]:+.2f}±{e[k][2]:.2f}".rjust(13)
        print(f"{L:2} {pert:5} {lam:4g} | {f('IPC2_full')} {f('IPC2_YZZ')} {f('IPC2_XZ')} {f('IPC2_no_d')} {f('IPC2_no_d_nbrs')} | "
              f"{e['same_full'][1]:+6.2f} {e['cross_full'][1]:+6.2f} {e['MC_full'][1]:+6.2f} {e['npairs05_full'][1]:+5.1f} {e['deff'][1]:+6.3f} | {e['rank'][0]:.0f}")
    print("\nabsolute values at lambda=0 (mean over seeds):")
    for L in LAYOUTS:
        e = table.get((L, "none", 0.0))
        if e:
            print(f"  {L}: IPC2 full {e['IPC2_full'][0]:.3f}  Y+ZZ {e['IPC2_YZZ'][0]:.3f}  X+Z {e['IPC2_XZ'][0]:.3f}  "
                  f"no_d {e['IPC2_no_d'][0]:.3f}  no_d_nbrs {e['IPC2_no_d_nbrs'][0]:.3f}  MC {e['MC_full'][0]:.3f}  "
                  f"MC_YZZ {e['MC_YZZ'][0]:.3f}  MC_XZ {e['MC_XZ'][0]:.3f}  deff {e['deff'][0]:.3f}  PR {e['pr'][0]:.2f}  npairs {e['npairs05_full'][0]:.1f}")
    plot(table)


def plot(table):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subs = ["IPC2_full", "IPC2_YZZ", "IPC2_XZ", "IPC2_no_d", "IPC2_no_d_nbrs"]
    labels = ["full", "Y+ZZ", "X+Z", "no d", "no d,nbrs"]
    conds = [(p, l) for p in PERTS for l in LAMS]
    colors = {"z": "#2a6fdb", "y": "#e07b39", "wb": "#5a9e5a"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    w = 0.13
    for ax, L in zip(axes, LAYOUTS):
        for j, (p, l) in enumerate(conds):
            e = table.get((L, p, l))
            if not e:
                continue
            x = np.arange(len(subs)) + (j - 2.5) * w
            ax.bar(x, [e[s][1] for s in subs], w, yerr=[e[s][2] for s in subs], color=colors[p],
                   alpha=0.55 if l == LAMS[0] else 1.0, label=f"{p} λ={l:g}", capsize=2)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(range(len(subs))); ax.set_xticklabels(labels)
        ax.set_title(f"layout {L} {LAYOUTS[L]}, d={D}")
    axes[0].set_ylabel("ΔIPC2 vs λ=0 (3 seeds, ±s.e.)")
    axes[-1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT.with_name(OUT.name + "_ablation.png"), dpi=130)
    # delta C(k1,k2) maps
    fig, axes = plt.subplots(3, 6, figsize=(17, 8.5))
    vmax = max(np.abs(table[k]["M"]).max() for k in table if k[1] != "none") or 1
    for i, L in enumerate(LAYOUTS):
        for j, (p, l) in enumerate(conds):
            ax = axes[i, j]
            e = table.get((L, p, l))
            if e is None:
                continue
            im = ax.imshow(e["M"], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=[0.5, 8.5, 0.5, 8.5])
            ax.set_title(f"{L} {p} λ={l:g}", fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="ΔC(k1,k2)")
    fig.savefig(OUT.with_name(OUT.name + "_dC.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "T1_sector_perturbation_geometry_features").mkdir(exist_ok=True)
    if args.check:
        return checks()
    if args.summarize:
        return summarize()
    raw = OUT.with_name(OUT.name + "_raw.jsonl")
    done = set()
    if raw.exists():
        for l in raw.read_text().splitlines():
            r = json.loads(l); done.add((r["layout"], r["pert"], r["lam"], r["seed"]))
    jobs = [j for j in job_list() if j not in done]
    # seed-0 jobs (double cost) first so that stragglers are short
    jobs.sort(key=lambda j: j[3])
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} jobs to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex, raw.open("a") as fh:
        for i, r in enumerate(ex.map(run_job, jobs), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"  {i}/{len(jobs)} {r['layout']} {r['pert']} {r['lam']} s{r['seed']} IPC2={r['IPC2_full']:.3f} "
                  f"rank={r['rank']} ({r['seconds']:.0f}s, total {time.time() - t0:.0f}s)", flush=True)
    summarize()


if __name__ == "__main__":
    main()
