"""T3: is the negative dIPC2 at large lambda (and the sign change at lambda/J ~ 3-5) set by detuning
blockade of the defect d (write amplitude -> 0), and does the zero scale with lambda/J or lambda*tau?

Common: N=9, Delta=0.5, theta=1, T=2000, centre defect d=4 with lambda*S^z_d.
Layout A={0,3,5,6} (mirror-asymmetric, both neighbours 3,5 of d are inputs),
layout C={0,2,6,7} (neighbours 3,5 are NOT inputs).

(a) A, tau=1,   lambda = 0,1,2,3,4,5,7,10, seeds 0,1,2
(b) A, tau=0.5, lambda = 0,1,2,3,5,10,     seeds 0,1
(c) A, tau=1, lambda=0, XY exchange on both bonds of d set exactly to 0 (Delta S^zS^z kept) "cutxy"
    (c') extra: also Delta S^zS^z of both bonds removed ("cutall": d fully isolated), seeds 0,1,2
(d) C, tau=1, lambda = 0,5,10 + cutxy (+ cutall), seeds 0,1,2
(e) pocket model analysis (3-site in-d-in and 2-site in-d), exact Bloch map r' = M(u) r + c(u).

Recorded per run: IPC2 (delays<=8, threshold 0), same/cross split, 8x8 C(k1,k2), MC (delays 1..12)
and C_k, time variance of <X_d>,<Y_d>,<Z_d>, feature rank, and IPC2/MC with d's features removed
(both "d1" = X_d,Y_d,Z_d removed and "d1zz" = also Z_3Z_4, Z_4Z_5 removed).

Usage (repo root):
    OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/mechanism/T3_detuning_blockade_large_lambda.py all
Sub-commands: check | simulate | pocket | clean | summarize | all  (simulate is resumable).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from qrc_xxz.hamiltonian import xxz_defect_hamiltonian
from qrc_xxz.operators import SX, SY, SZ, op_on_site
from qrc_xxz.reservoir import ExactResetQRC, _input_state, PLUS_I
from qrc_xxz.tasks import iid_uniform_input, ipc, memory_capacity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mechanism"
PREFIX = "T3_detuning_blockade_large_lambda"
RAW = OUT / f"{PREFIX}_raw.jsonl"
FEAT_DIR = OUT / f"{PREFIX}_features"

N, DELTA, THETA, D, T = 9, 0.5, 1.0, 4, 2000
WASHOUT = 100
LAYOUTS = {"A": (0, 3, 5, 6), "C": (0, 2, 6, 7)}
# feature columns for readout ("x","y","z","zz") at N=9: x 0..8, y 9..17, z 18..26, zz 27..34 (pair i,i+1 -> 27+i)
ALL = np.arange(35)
D1 = np.array([D, 9 + D, 18 + D])
D1ZZ = np.r_[D1, 27 + D - 1, 27 + D]
COLSETS = {"all": ALL, "noD1": np.setdiff1d(ALL, D1), "noD1zz": np.setdiff1d(ALL, D1ZZ)}


def jobs_list():
    J = []
    for lam in (0, 1, 2, 3, 4, 5, 7, 10):
        for s in (0, 1, 2):
            J.append(("a", "A", 1.0, float(lam), "none", s))
    for lam in (0, 1, 2, 3, 5, 10):
        for s in (0, 1):
            J.append(("b", "A", 0.5, float(lam), "none", s))
    for cut in ("cutxy", "cutall"):
        for s in (0, 1, 2):
            J.append(("c", "A", 1.0, 0.0, cut, s))
    for lam in (0, 5, 10):
        for s in (0, 1, 2):
            J.append(("d", "C", 1.0, float(lam), "none", s))
    for cut in ("cutxy", "cutall"):
        for s in (0, 1, 2):
            J.append(("d", "C", 1.0, 0.0, cut, s))
    return J


def key(j):
    part, lay, tau, lam, cut, s = j
    return f"{lay}_tau{tau:g}_lam{lam:g}_{cut}_s{s}"


def cut_unitary(lam, tau, cut):
    """Dense exp(-iH tau) with the XY exchange (and for 'cutall' also Delta ZZ) on bonds (d-1,d),(d,d+1) removed."""
    H = xxz_defect_hamiltonian(N, 1.0, DELTA, lam, D).astype(complex)
    for i in (D - 1, D):
        bond = (op_on_site(N, i, SX) @ op_on_site(N, i + 1, SX) + op_on_site(N, i, SY) @ op_on_site(N, i + 1, SY))
        H -= bond.toarray()
        if cut == "cutall":
            H -= DELTA * (op_on_site(N, i, SZ) @ op_on_site(N, i + 1, SZ)).toarray()
    H = (H + H.conj().T) / 2
    E, V = eigh(H)
    return (V * np.exp(-1j * E * tau)) @ V.conj().T


def make_qrc(lay, tau, lam, cut):
    q = ExactResetQRC(n_sites=N, Delta=DELTA, lam=lam, tau=tau, theta=THETA, encoded_sites=LAYOUTS[lay],
                      defect_site=D, encode_axis="x", readout=("x", "y", "z", "zz"))
    if cut != "none":
        q.U = cut_unitary(lam, tau, cut)  # ndarray supports U @ states
    return q


def feature_rank(F):
    X = F[WASHOUT:]
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    s = np.linalg.svd(X, compute_uv=False)
    return int((s > 1e-8 * s[0]).sum())


def capacities(F, u):
    mc, Ck = memory_capacity(F, u, max_delay=12)
    out = ipc(F, u, max_degree=2, max_delay=8)
    M = np.zeros((8, 8))
    for combo, c in out["details"]:
        if len(combo) == 2:
            M[combo[0] - 1, combo[1] - 1] = c
    return dict(MC=mc, Ck=Ck.tolist(), IPC2=out["by_degree"][2], IPC2_same=float(np.trace(M)),
                IPC2_cross=float(np.triu(M, 1).sum()), M=M.tolist())


def run_job(j):
    part, lay, tau, lam, cut, s = j
    t0 = time.time()
    u = iid_uniform_input(T, seed=s)
    q = make_qrc(lay, tau, lam, cut)
    F = q.transform_sequence(np.repeat(u[:, None], len(LAYOUTS[lay]), axis=1))
    np.save(FEAT_DIR / f"{key(j)}.npy", F)
    rec = dict(key=key(j), part=part, layout=lay, tau=tau, lam=lam, cut=cut, seed=s)
    Fw = F[WASHOUT:]
    rec["var_Xd"], rec["var_Yd"], rec["var_Zd"] = [float(Fw[:, c].var()) for c in D1]
    rec["mean_Xd"], rec["mean_Yd"], rec["mean_Zd"] = [float(Fw[:, c].mean()) for c in D1]
    for name, cols in COLSETS.items():
        Fs = F[:, cols]
        rec[f"rank_{name}"] = feature_rank(Fs)
        c = capacities(Fs, u)
        if name == "all":
            rec.update(c)
        else:
            rec[f"IPC2_{name}"] = c["IPC2"]; rec[f"MC_{name}"] = c["MC"]
            rec[f"IPC2_same_{name}"] = c["IPC2_same"]; rec[f"IPC2_cross_{name}"] = c["IPC2_cross"]
    rec["secs"] = time.time() - t0
    return rec


CLEAN = OUT / f"{PREFIX}_clean.jsonl"


def clean_job(k):
    """Recompute capacities after dropping numerically constant columns (std < 1e-8 after washout).

    Exactly constant features (e.g. Z_d under the bond cut, all d features under 'cutall') carry
    roundoff noise ~1e-14 which tasks._fit_capacity standardises by (sd + 1e-12) into O(0.01-1) noise
    columns that the ridge read-out overfits; that biases IPC2 of the cut controls low."""
    rec = json.loads(k)
    s = rec["seed"]
    F = np.load(FEAT_DIR / f"{rec['key']}.npy")
    u = iid_uniform_input(T, seed=s)
    good = F[WASHOUT:].std(0) > 1e-8
    out = dict(key=rec["key"], n_dropped=int((~good).sum()), dropped=np.where(~good)[0].tolist())
    for name, cols in COLSETS.items():
        cols = np.array([c for c in cols if good[c]])
        c = capacities(F[:, cols], u)
        sfx = "" if name == "all" else f"_{name}"
        out[f"IPC2{sfx}"] = c["IPC2"]; out[f"MC{sfx}"] = c["MC"]
        out[f"IPC2_same{sfx}"] = c["IPC2_same"]; out[f"IPC2_cross{sfx}"] = c["IPC2_cross"]
        if name == "all":
            out["M"] = c["M"]; out["Ck"] = c["Ck"]
    return out


def clean(workers=2):
    lines = [l for l in RAW.read_text().splitlines() if l.strip()]
    done = set()
    if CLEAN.exists():
        done = {json.loads(l)["key"] for l in CLEAN.read_text().splitlines() if l.strip()}
    todo = [l for l in lines if json.loads(l)["key"] not in done]
    with ProcessPoolExecutor(workers) as ex, CLEAN.open("a") as fh:
        for r in ex.map(clean_job, todo):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(r["key"], "dropped", r["dropped"], "IPC2", round(r["IPC2"], 3), flush=True)


def simulate(workers=2):
    OUT.mkdir(parents=True, exist_ok=True); FEAT_DIR.mkdir(exist_ok=True)
    done = set()
    if RAW.exists():
        done = {json.loads(l)["key"] for l in RAW.read_text().splitlines() if l.strip()}
    todo = [j for j in jobs_list() if key(j) not in done]
    print(f"{len(todo)} jobs to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, RAW.open("a") as fh:
        for i, r in enumerate(ex.map(run_job, todo), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"  {i}/{len(todo)} {r['key']} IPC2={r['IPC2']:.3f} noD1={r['IPC2_noD1']:.3f} MC={r['MC']:.3f} "
                  f"rank={r['rank_all']} varZd={r['var_Zd']:.2e} ({r['secs']:.0f}s, tot {time.time() - t0:.0f}s)",
                  flush=True)


# ----------------------------------------------------------------------------- checks

def check():
    # (1) cut unitary with nothing removed would equal the block propagator: test cut_unitary consistency
    q = ExactResetQRC(n_sites=N, Delta=DELTA, lam=2.0, tau=1.0, theta=THETA, encoded_sites=LAYOUTS["A"], defect_site=D)
    Ud = q.U.dense()
    H = xxz_defect_hamiltonian(N, 1.0, DELTA, 2.0, D)
    E, V = eigh(H)
    print("dense-vs-block propagator max diff:", np.abs(Ud - (V * np.exp(-1j * E)) @ V.conj().T).max())
    # (2) cutxy: S^z_d is conserved; cutall: d fully decoupled (U = U_rest x exp(-i lam tau S^z_d))
    U = cut_unitary(0.0, 1.0, "cutxy")
    Zd = op_on_site(N, D, SZ).toarray()
    print("cutxy [U,S^z_d] =", np.abs(U @ Zd - Zd @ U).max())
    Xd = op_on_site(N, D, SX).toarray()
    U2 = cut_unitary(0.0, 1.0, "cutall")
    print("cutall [U,S^x_d] =", np.abs(U2 @ Xd - Xd @ U2).max())
    # (3) short reproduction: lambda=0 layout A seed 0 vs T1 (IPC2_full 3.2718 at N=9, same seed/encoding)
    print("T1 reference A lam=0 s0 IPC2=3.2718 (checked in summarize from full run)")


# ----------------------------------------------------------------------------- pocket model (e)

def _pocket_H(n, d, inputs, lam, Delta):
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for i in range(n - 1):
        H += (op_on_site(n, i, SX) @ op_on_site(n, i + 1, SX) + op_on_site(n, i, SY) @ op_on_site(n, i + 1, SY)
              + Delta * op_on_site(n, i, SZ) @ op_on_site(n, i + 1, SZ)).toarray()
    H += lam * op_on_site(n, d, SZ).toarray()
    return H


PAULIS = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]


def pocket_map(n, d, inputs, lam, tau, Delta, us):
    """For each u: M(u) (3x3), c(u) (3,) such that r_d' = M r_d + c for the reset-inject-evolve step."""
    E, V = eigh(_pocket_H(n, d, inputs, lam, Delta))
    U = (V * np.exp(-1j * E * tau)) @ V.conj().T
    Ms, cs = [], []
    for u in us:
        phi = _input_state("x", THETA * u)
        rho_in = np.outer(phi, phi.conj())
        def step(rho_d):
            ops = []
            for s in range(n):
                ops.append(rho_d if s == d else rho_in)
            R = ops[0]
            for o in ops[1:]:
                R = np.kron(R, o)
            R = U @ R @ U.conj().T
            R = R.reshape([2] * (2 * n))
            # partial trace onto d
            keep = d
            idx = list(range(n))
            Rt = R.transpose([keep] + [i for i in idx if i != keep] + [n + keep] + [n + i for i in idx if i != keep])
            Rt = Rt.reshape(2, 2 ** (n - 1), 2, 2 ** (n - 1))
            rd = np.einsum("aibi->ab", Rt)
            return np.array([np.trace(rd @ P).real for P in PAULIS])
        c = step(np.eye(2) / 2)
        M = np.zeros((3, 3))
        for k in range(3):
            M[:, k] = step((np.eye(2) + PAULIS[k]) / 2) - c
        Ms.append(M); cs.append(c)
    return np.array(Ms), np.array(cs)


def pocket_stats(n, d, inputs, lam, tau, Delta, n_u=201, T_iter=20000, seed=0):
    us = np.linspace(-1, 1, n_u)
    Ms, cs = pocket_map(n, d, inputs, lam, tau, Delta, us)
    w = np.full(n_u, 1.0 / n_u)
    Mbar = np.einsum("u,uij->ij", w, Ms)
    ev = np.linalg.eigvals(Mbar)
    c_std = cs.std(0)
    Modd = 0.5 * (Ms - Ms[::-1])
    M_odd = float(np.mean([np.linalg.norm(m, 2) for m in Modd]))
    c_odd = 0.5 * (cs - cs[::-1]); c_even = 0.5 * (cs + cs[::-1])
    # stationary statistics under iid u (interpolate map on grid)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=T_iter)
    r = np.zeros(3); traj = np.zeros((T_iter, 3))
    for t, i in enumerate(idx):
        r = Ms[i] @ r + cs[i]; traj[t] = r
    var = traj[500:].var(0)
    return dict(n=n, lam=lam, tau=tau, Delta=Delta, eig_abs=sorted(np.abs(ev).tolist(), reverse=True),
                eig=[[float(e.real), float(e.imag)] for e in ev],
                c_std=c_std.tolist(), c_odd_std=c_odd.std(0).tolist(), c_even_std=c_even.std(0).tolist(),
                M_odd_norm=M_odd, stat_var=var.tolist())


def pocket():
    lams = np.round(np.arange(0, 10.01, 0.25), 3)
    rows = []
    for Delta in (0.5, 0.0):
        for tau in (0.5, 1.0):
            for lam in lams:
                rows.append(dict(model="3site", **pocket_stats(3, 1, (0, 2), lam, tau, Delta)))
                rows.append(dict(model="2site", **pocket_stats(2, 1, (0,), lam, tau, Delta)))
    (OUT / f"{PREFIX}_pocket.json").write_text(json.dumps(rows))
    # halving lambda of var(Z_d)
    res = {}
    for model in ("3site", "2site"):
        for Delta in (0.5, 0.0):
            for tau in (0.5, 1.0):
                rs = [r for r in rows if r["model"] == model and r["Delta"] == Delta and r["tau"] == tau]
                l = np.array([r["lam"] for r in rs]); vz = np.array([r["stat_var"][2] for r in rs])
                cz = np.array([r["c_std"][2] for r in rs])
                vmax_i = int(np.argmax(vz))
                half = next((float(l[i]) for i in range(vmax_i, len(l)) if vz[i] < 0.5 * vz[vmax_i]), None)
                half0 = next((float(l[i]) for i in range(len(l)) if vz[i] < 0.5 * vz[0]), None)
                halfc = next((float(l[i]) for i in range(len(l)) if cz[i] < 0.5 * cz[0]), None)
                res[f"{model}_D{Delta}_tau{tau}"] = dict(varZ_lam0=float(vz[0]), varZ_max=float(vz[vmax_i]),
                                                         lam_at_max=float(l[vmax_i]), lam_half_of_max=half,
                                                         lam_half_of_lam0=half0, lam_cZstd_half=halfc)
    print(json.dumps(res, indent=1))
    (OUT / f"{PREFIX}_pocket_summary.json").write_text(json.dumps(res, indent=1))
    return rows, res


# ----------------------------------------------------------------------------- summary

def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def summarize():
    rows = [json.loads(l) for l in RAW.read_text().splitlines() if l.strip()]
    if CLEAN.exists():  # cleaned capacities (constant columns dropped) override the raw ones
        cl = {json.loads(l)["key"]: json.loads(l) for l in CLEAN.read_text().splitlines() if l.strip()}
        for r in rows:
            if r["key"] in cl:
                for k, v in cl[r["key"]].items():
                    if k.startswith(("IPC2", "MC")) and k in r:
                        r[f"raw_{k}"] = r[k]
                    r[k] = v
    groups = {}
    for r in rows:
        groups.setdefault((r["layout"], r["tau"], r["cut"], r["lam"]), []).append(r)
    base = {(r["layout"], r["tau"], r["seed"]): r for r in rows if r["lam"] == 0 and r["cut"] == "none"}
    cols = ["IPC2", "IPC2_same", "IPC2_cross", "IPC2_noD1", "IPC2_noD1zz", "MC", "MC_noD1", "var_Xd", "var_Yd", "var_Zd"]
    lines = ["layout,tau,cut,lam,n,rank_all,rank_noD1," + ",".join(f"{c},{c}_se" for c in cols)
             + ",dIPC2,dIPC2_se,dSame,dCross,dIPC2_noD1,dIPC2_noD1_se,dMC,dMC_se"]
    table = {}
    for k in sorted(groups, key=lambda k: (k[0], k[1], k[2] != "none", k[2], k[3])):
        rs = groups[k]
        lay, tau, cut, lam = k
        ranks = sorted({r["rank_all"] for r in rs}); ranks1 = sorted({r["rank_noD1"] for r in rs})
        vals = {c: (np.mean([r[c] for r in rs]), se([r[c] for r in rs])) for c in cols}
        bs = [(r, base[(lay, 1.0 if cut != "none" else tau, r["seed"])]) for r in rs
              if (lay, 1.0 if cut != "none" else tau, r["seed"]) in base]
        dd = lambda c: np.array([r[c] - b[c] for r, b in bs])
        d = {c: dd(c) for c in ("IPC2", "IPC2_same", "IPC2_cross", "IPC2_noD1", "MC")}
        table[k] = dict(vals=vals, d={c: (float(v.mean()), se(v)) for c, v in d.items()},
                        M=np.mean([np.array(r["M"]) for r in rs], 0), Ck=np.mean([r["Ck"] for r in rs], 0),
                        ranks=ranks)
        lines.append(f"{lay},{tau:g},{cut},{lam:g},{len(rs)},{'/'.join(map(str, ranks))},{'/'.join(map(str, ranks1))},"
                     + ",".join(f"{vals[c][0]:.4f},{vals[c][1]:.4f}" for c in cols)
                     + f",{d['IPC2'].mean():.4f},{se(d['IPC2']):.4f},{d['IPC2_same'].mean():.4f},{d['IPC2_cross'].mean():.4f},"
                       f"{d['IPC2_noD1'].mean():.4f},{se(d['IPC2_noD1']):.4f},{d['MC'].mean():.4f},{se(d['MC']):.4f}")
    (OUT / f"{PREFIX}_summary.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    checks = {}
    # T1 reference
    r0 = base.get(("A", 1.0, 0))
    if r0:
        checks["A_lam0_s0_IPC2_vs_T1_3.2718"] = r0["IPC2"]
    # zero crossing of dIPC2 (linear interpolation) for tau=1, tau=0.5
    for tau in (1.0, 0.5):
        ks = sorted([k for k in table if k[0] == "A" and k[1] == tau and k[2] == "none"], key=lambda k: k[3])
        l = np.array([k[3] for k in ks]); dI = np.array([table[k]["d"]["IPC2"][0] for k in ks])
        vz = np.array([table[k]["vals"]["var_Zd"][0] for k in ks])
        z = None
        for i in range(1, len(l)):
            if dI[i - 1] > 0 >= dI[i] and l[i - 1] > 0:
                z = float(l[i - 1] + (l[i] - l[i - 1]) * dI[i - 1] / (dI[i - 1] - dI[i])); break
        imax = int(np.argmax(vz))
        half = None
        for i in range(imax + 1, len(l)):
            if vz[i] < 0.5 * vz[imax]:
                half = float(l[i - 1] + (l[i] - l[i - 1]) * (vz[i - 1] - 0.5 * vz[imax]) / (vz[i - 1] - vz[i])); break
        checks[f"A_tau{tau:g}"] = dict(lams=l.tolist(), dIPC2=dI.tolist(), var_Zd=vz.tolist(),
                                       dIPC2_zero=z, varZd_max_at=float(l[imax]), varZd_half_of_max=half)
    # large lambda vs cut controls
    for lay in ("A", "C"):
        for lam in (5.0, 10.0):
            k = (lay, 1.0, "none", lam)
            if k not in table:
                continue
            for cut in ("cutxy", "cutall"):
                kc = (lay, 1.0, cut, 0.0)
                if kc in table:
                    checks[f"{lay}_lam{lam:g}_minus_{cut}"] = dict(
                        IPC2=table[k]["vals"]["IPC2"][0] - table[kc]["vals"]["IPC2"][0],
                        IPC2_noD1=table[k]["vals"]["IPC2_noD1"][0] - table[kc]["vals"]["IPC2_noD1"][0],
                        MC=table[k]["vals"]["MC"][0] - table[kc]["vals"]["MC"][0],
                        maxabs_dM=float(np.abs(table[k]["M"] - table[kc]["M"]).max()),
                        sumabs_dM=float(np.abs(table[k]["M"] - table[kc]["M"]).sum()))
    (OUT / f"{PREFIX}_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    plot(table)


def plot(table):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    # (0,0) dIPC2 vs lambda, both tau; cut controls as horizontal bands
    for tau, mk in ((1.0, "o-"), (0.5, "s--")):
        ks = sorted([k for k in table if k[0] == "A" and k[1] == tau and k[2] == "none"], key=lambda k: k[3])
        l = [k[3] for k in ks]
        ax[0, 0].errorbar(l, [table[k]["d"]["IPC2"][0] for k in ks], [table[k]["d"]["IPC2"][1] for k in ks], fmt=mk,
                          label=f"A tau={tau:g} dIPC2", capsize=3)
        ax[0, 0].errorbar(l, [table[k]["d"]["IPC2_noD1"][0] for k in ks], [table[k]["d"]["IPC2_noD1"][1] for k in ks],
                          fmt=mk, alpha=0.45, label=f"A tau={tau:g} dIPC2 (no d feats)", capsize=3)
    for cut, c in (("cutxy", "C3"), ("cutall", "C4")):
        k = ("A", 1.0, cut, 0.0)
        if k in table:
            ax[0, 0].axhline(table[k]["d"]["IPC2"][0], color=c, ls=":", label=f"A {cut} (lam=0)")
    ax[0, 0].axhline(0, color="k", lw=0.6); ax[0, 0].set_xlabel("lambda"); ax[0, 0].set_ylabel("dIPC2 vs lambda=0")
    ax[0, 0].legend(fontsize=7); ax[0, 0].set_title("layout A: dIPC2")
    # (0,1) var of d features
    for tau, mk in ((1.0, "o-"), (0.5, "s--")):
        ks = sorted([k for k in table if k[0] == "A" and k[1] == tau and k[2] == "none"], key=lambda k: k[3])
        l = [k[3] for k in ks]
        for c, col in (("var_Xd", "C0"), ("var_Yd", "C1"), ("var_Zd", "C2")):
            ax[0, 1].plot(l, [table[k]["vals"][c][0] for k in ks], mk, color=col, label=f"{c} tau={tau:g}")
    ax[0, 1].set_yscale("log"); ax[0, 1].set_xlabel("lambda"); ax[0, 1].legend(fontsize=7)
    ax[0, 1].set_title("time variance of d's Bloch components (A)")
    # (0,2) pocket model
    pf = OUT / f"{PREFIX}_pocket.json"
    if pf.exists():
        prow = json.loads(pf.read_text())
        for model, Delta, tau, st in (("3site", 0.5, 1.0, "-"), ("3site", 0.5, 0.5, "--"), ("3site", 0.0, 1.0, ":"),
                                      ("2site", 0.5, 1.0, "-.")):
            rs = [r for r in prow if r["model"] == model and r["Delta"] == Delta and r["tau"] == tau]
            l = [r["lam"] for r in rs]
            ax[0, 2].plot(l, [r["stat_var"][2] for r in rs], st, color="C2", label=f"{model} D={Delta} tau={tau} varZ")
            ax[0, 2].plot(l, [r["c_std"][2] for r in rs], st, color="C5", label=f"{model} D={Delta} tau={tau} std c_z")
            ax[0, 2].plot(l, [r["eig_abs"][0] for r in rs], st, color="C7", label=f"{model} D={Delta} tau={tau} |ev1|")
        ax[0, 2].set_xlabel("lambda"); ax[0, 2].legend(fontsize=5); ax[0, 2].set_title("pocket Bloch map")
    # (1,0) layout C and cut bars
    labels, vals, errs = [], [], []
    for lay in ("A", "C"):
        for k in [(lay, 1.0, "none", 0.0), (lay, 1.0, "none", 5.0), (lay, 1.0, "none", 10.0), (lay, 1.0, "cutxy", 0.0),
                  (lay, 1.0, "cutall", 0.0)]:
            if k in table:
                labels.append(f"{lay} {k[2] if k[2] != 'none' else 'lam=' + format(k[3], 'g')}")
                vals.append(table[k]["vals"]["IPC2"][0]); errs.append(table[k]["vals"]["IPC2"][1])
    ax[1, 0].bar(range(len(vals)), vals, yerr=errs, color=["C0"] * 5 + ["C1"] * 5)
    ax[1, 0].set_xticks(range(len(vals))); ax[1, 0].set_xticklabels(labels, rotation=60, fontsize=7)
    ax[1, 0].set_ylabel("IPC2"); ax[1, 0].set_title("IPC2: large lambda vs bond-cut controls")
    # (1,1),(1,2) C(k1,k2) diff: lam10 - cutxy for A and C
    for a, lay in zip((ax[1, 1], ax[1, 2]), ("A", "C")):
        k, kc, k0 = (lay, 1.0, "none", 10.0), (lay, 1.0, "cutxy", 0.0), (lay, 1.0, "none", 0.0)
        if k in table and kc in table:
            Dm = table[k]["M"] - table[kc]["M"]; D0 = table[k]["M"] - table[k0]["M"]
            v = max(np.abs(D0).max(), np.abs(Dm).max(), 1e-3)
            im = a.imshow(np.hstack([D0, np.full((8, 1), np.nan), Dm]), cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
            a.set_title(f"{lay}: C(lam=10)-C(lam=0) | C(lam=10)-C(cutxy)", fontsize=8)
            a.set_xlabel("k2-1 (left) / k2-1+9 (right)"); a.set_ylabel("k1-1"); fig.colorbar(im, ax=a, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / f"{PREFIX}.png", dpi=120)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    workers = int(os.environ.get("T3_WORKERS", "2"))
    if cmd in ("check",):
        check()
    if cmd in ("pocket", "all"):
        pocket()
    if cmd in ("simulate", "all"):
        simulate(workers)
    if cmd in ("clean", "all"):
        clean(workers)
    if cmd in ("summarize", "all"):
        summarize()
