"""T4: (a) is Delta*S^zS^z the generator of the cross-time products (gain vanishes at Delta=0)?
(b) is the neighbour condition about *isolation by reset* or about *fresh input from the neighbour*?
(c) what happens when the defect itself is an input site?

Common: N=9, tau=1, theta=1, T=2000, seeds 0,1,2, centre defect d=4 with lambda*S^z_d, lambda=0,0.3,1.
Readout x,y,z,zz; ridge 1e-3; IPC2 over delays<=8 (threshold 0), MC delays 1..12.
Numerically constant feature columns (std<1e-8 after washout) are dropped before every fit
(see T3 'clean': roundoff columns get blown up by the (sd+1e-12) standardisation).

(i)   layout A={0,3,5,6}, Delta=0,0.25,0.5,1  -> IPC2 same/cross split, IPC2 of Z-only, X+Z, Y+ZZ blocks.
      +/-u: seed 0 rerun with -u for every Delta and lambda in {0 (check), 0.3, 1} -> parity ratios per block.
      Pocket (3-site in-d-in) Bloch map u-odd norm and Z2-violation norm for every Delta.
(ii)  Delta=0.5, inputs {0,3,6}: R0 = site 5 not reset; R1 = site 5 reset every step to |+i> (u=0).
      compare with A (site 5 carries u).
(iii) Delta=0.5, inputs {0,4,6,7}: defect on an input site, neighbours 3,5 not inputs ("E").

Usage (repo root):  OMP_NUM_THREADS=2 PYTHONPATH=src python scripts/mechanism/T4_delta_and_neighbour_reset.py all
Sub-commands: check | simulate | pocket | summarize | all  (simulate is resumable; 2 workers x 1 thread).
"""
from __future__ import annotations

import os

_BUDGET = int(os.environ.get("OMP_NUM_THREADS", "2"))
WORKERS = int(os.environ.get("T4_WORKERS", str(max(1, _BUDGET))))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # each worker single-threaded; WORKERS workers = thread budget

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from qrc_xxz.operators import SX, SY, SZ, op_on_site
from qrc_xxz.reservoir import ExactResetQRC, _input_state
from qrc_xxz.tasks import iid_uniform_input, ipc, memory_capacity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mechanism"
PREFIX = "T4_delta_and_neighbour_reset"
RAW = OUT / f"{PREFIX}_raw.jsonl"
FEAT_DIR = OUT / f"{PREFIX}_features"

N, THETA, D, T, TAU = 9, 1.0, 4, 2000, 1.0
WASHOUT = 100
SEEDS = (0, 1, 2)
LAMS = (0.0, 0.3, 1.0)
DELTAS = (0.0, 0.25, 0.5, 1.0)
# layout -> (reset sites, per-site input multiplier: 1 = carries u_t, 0 = reset to |+i>)
LAYOUTS = {
    "A": ((0, 3, 5, 6), (1, 1, 1, 1)),
    "R0": ((0, 3, 6), (1, 1, 1)),
    "R1": ((0, 3, 5, 6), (1, 1, 0, 1)),
    "E": ((0, 4, 6, 7), (1, 1, 1, 1)),
}
IX, IY, IZ, IZZ = (list(range(0, 9)), list(range(9, 18)), list(range(18, 27)), list(range(27, 35)))
BLOCKS = {"all": IX + IY + IZ + IZZ, "Z": IZ, "XZ": IX + IZ, "YZZ": IY + IZZ}


def jobs_list():
    J = []
    for Dl in DELTAS:
        for lam in LAMS:
            for s in SEEDS:
                J.append(("i", "A", Dl, lam, s, 1))
    for Dl in DELTAS:
        for lam in LAMS:
            J.append(("pm", "A", Dl, lam, 0, -1))
    for lay in ("R0", "R1"):
        for lam in LAMS:
            for s in SEEDS:
                J.append(("ii", lay, 0.5, lam, s, 1))
    for lam in LAMS:
        for s in SEEDS:
            J.append(("iii", "E", 0.5, lam, s, 1))
    return J


def key(j):
    part, lay, Dl, lam, s, sign = j
    return f"{lay}_D{Dl:g}_lam{lam:g}_s{s}" + ("_neg" if sign < 0 else "")


def make_qrc(lay, Dl, lam):
    sites, _ = LAYOUTS[lay]
    return ExactResetQRC(n_sites=N, Delta=Dl, lam=lam, tau=TAU, theta=THETA, encoded_sites=sites,
                         defect_site=D, encode_axis="x", readout=("x", "y", "z", "zz"))


def drive(lay, u):
    _, mult = LAYOUTS[lay]
    return u[:, None] * np.asarray(mult, float)[None, :]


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
    return dict(MC=mc, Ck=Ck.tolist(), IPC1=out["by_degree"][1], IPC2=out["by_degree"][2],
                IPC2_same=float(np.trace(M)), IPC2_cross=float(np.triu(M, 1).sum()), M=M.tolist())


def analyse(F, u):
    good = F[WASHOUT:].std(0) > 1e-8
    rec = dict(n_const=int((~good).sum()), const_cols=np.where(~good)[0].tolist())
    for name, cols in BLOCKS.items():
        cols = [c for c in cols if good[c]]
        sfx = "" if name == "all" else f"_{name}"
        if not cols:
            rec.update({f"IPC2{sfx}": 0.0, f"IPC2_same{sfx}": 0.0, f"IPC2_cross{sfx}": 0.0, f"MC{sfx}": 0.0,
                        f"rank{sfx}": 0})
            continue
        c = capacities(F[:, cols], u)
        rec[f"rank{sfx}"] = feature_rank(F[:, cols])
        for k in ("IPC2", "IPC2_same", "IPC2_cross", "MC", "IPC1"):
            rec[f"{k}{sfx}"] = c[k]
        if name == "all":
            rec["M"] = c["M"]; rec["Ck"] = c["Ck"]
    return rec


def run_job(j):
    part, lay, Dl, lam, s, sign = j
    t0 = time.time()
    u = iid_uniform_input(T, seed=s)
    F = make_qrc(lay, Dl, lam).transform_sequence(drive(lay, sign * u))
    np.save(FEAT_DIR / f"{key(j)}.npy", F)
    rec = dict(key=key(j), part=part, layout=lay, Delta=Dl, lam=lam, seed=s, sign=sign)
    if sign > 0:
        rec.update(analyse(F, u))
        Fw = F[WASHOUT:]
        rec["var_d"] = [float(Fw[:, c].var()) for c in (D, 9 + D, 18 + D)]
    rec["secs"] = time.time() - t0
    return rec


def simulate(workers=WORKERS):
    OUT.mkdir(parents=True, exist_ok=True); FEAT_DIR.mkdir(exist_ok=True)
    done = set()
    if RAW.exists():
        done = {json.loads(l)["key"] for l in RAW.read_text().splitlines() if l.strip()}
    todo = [j for j in jobs_list() if key(j) not in done]
    # heavy (3-input) jobs first for better packing
    todo.sort(key=lambda j: len(LAYOUTS[j[1]][0]))
    if len(sys.argv) > 2:
        todo = todo[: int(sys.argv[2])]
    print(f"{len(todo)} jobs to run ({len(done)} done), {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, RAW.open("a") as fh:
        for i, r in enumerate(ex.map(run_job, todo), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            msg = f"IPC2={r['IPC2']:.3f} Z={r['IPC2_Z']:.3f} XZ={r['IPC2_XZ']:.3f} MC={r['MC']:.3f} rank={r['rank']} " \
                  f"nconst={r['n_const']}" if r["sign"] > 0 else "(-u run)"
            print(f"  {i}/{len(todo)} {r['key']} {msg} ({r['secs']:.0f}s, tot {time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- checks

def check():
    out = {}
    # Pi_y symmetry: lambda=0, u->-u flips X,Z and leaves Y,ZZ (short run, every layout incl. R1 with |+i>)
    u = iid_uniform_input(200, seed=7)
    for lay in LAYOUTS:
        for lam in (0.0, 0.3):
            q = make_qrc(lay, 0.5, lam)
            Fp = q.transform_sequence(drive(lay, u)); Fm = q.transform_sequence(drive(lay, -u))
            out[f"{lay}_lam{lam:g}: max|YZZ(u)-YZZ(-u)|, max|XZ(u)+XZ(-u)|"] = (
                float(np.abs(Fp[:, BLOCKS['YZZ']] - Fm[:, BLOCKS['YZZ']]).max()),
                float(np.abs(Fp[:, BLOCKS['XZ']] + Fm[:, BLOCKS['XZ']]).max()))
    # R1 with mult (1,1,1,1) must equal A exactly (implementation check of per-site angles)
    qa = make_qrc("A", 0.5, 0.3)
    F1 = qa.transform_sequence(drive("A", u)); F2 = qa.transform_sequence(np.repeat(u[:, None], 4, 1))
    out["A drive() vs repeat max diff"] = float(np.abs(F1 - F2).max())
    print(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- pocket model

PAULIS = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
P_PAR = np.diag([-1.0, 1.0, -1.0])  # Pi_y = Ry(pi) on the Bloch vector: X->-X, Y->Y, Z->-Z


def _chain_H(n, d, lam, Delta):
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for i in range(n - 1):
        H += (op_on_site(n, i, SX) @ op_on_site(n, i + 1, SX) + op_on_site(n, i, SY) @ op_on_site(n, i + 1, SY)
              + Delta * op_on_site(n, i, SZ) @ op_on_site(n, i + 1, SZ)).toarray()
    H += lam * op_on_site(n, d, SZ).toarray()
    return H


def pocket_map(mults, lam, Delta, us, tau=TAU):
    """Pocket = [nbr, d, nbr] (or [nbr, d]); neighbour k is reset each step to Rx(theta*mult_k*u)|+i>.
    Returns M(u) (n_u,3,3), c(u) (n_u,3) with r_d' = M(u) r_d + c(u)."""
    n = len(mults) + 1
    d = 1
    E, V = eigh(_chain_H(n, d, lam, Delta))
    U = (V * np.exp(-1j * E * tau)) @ V.conj().T
    Ms, cs = [], []
    for u in us:
        nb = [np.outer(p, p.conj()) for p in (_input_state("x", THETA * m * u) for m in mults)]
        def step(rho_d):
            ops = [nb[0], rho_d] + nb[1:]
            R = ops[0]
            for o in ops[1:]:
                R = np.kron(R, o)
            R = (U @ R @ U.conj().T).reshape([2] * (2 * n))
            rest = [i for i in range(n) if i != d]
            Rt = R.transpose([d] + rest + [n + d] + [n + i for i in rest]).reshape(2, 2 ** (n - 1), 2, 2 ** (n - 1))
            rd = np.einsum("aibi->ab", Rt)
            return np.array([np.trace(rd @ P).real for P in PAULIS])
        c = step(np.eye(2) / 2)
        M = np.zeros((3, 3))
        for k in range(3):
            M[:, k] = step((np.eye(2) + PAULIS[k]) / 2) - c
        Ms.append(M); cs.append(c)
    return np.array(Ms), np.array(cs)


def pocket_stats(name, mults, lam, Delta, n_u=201, T_iter=20000, seed=0):
    us = np.linspace(-1, 1, n_u)
    Ms, cs = pocket_map(mults, lam, Delta, us)
    Mm, cm = Ms[::-1], cs[::-1]  # value at -u
    M_odd = 0.5 * (Ms - Mm); c_odd = 0.5 * (cs - cm)
    # Pi_y covariance at lambda=0: P M(u) P = M(-u), P c(u) = c(-u). Violation = lambda-induced parity breaking.
    V_M = 0.5 * (Ms - np.einsum("ij,ujk,kl->uil", P_PAR, Mm, P_PAR)); V_c = 0.5 * (cs - cm @ P_PAR.T)
    # bilinear generator: the u-odd part of M acting on the parity-odd Bloch components (X,Z) and landing in
    # the parity-odd rows (X,Z) is what turns (odd memory r) x (odd u_t) into an even product readable in X/Z.
    # Under Pi_y covariance M_odd maps odd->even only, so this block is pure lambda-induced violation.
    odd = [0, 2]
    M_odd_oo = float(np.mean([np.linalg.norm(m[np.ix_(odd, odd)], 2) for m in M_odd]))
    M_odd_eo = float(np.mean([np.linalg.norm(m[np.ix_([1], odd)], 2) for m in M_odd]))  # odd -> Y (allowed at lam=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=T_iter)
    r = np.zeros(3); traj = np.zeros((T_iter, 3))
    for t, i in enumerate(idx):
        r = Ms[i] @ r + cs[i]; traj[t] = r
    Mbar = Ms.mean(0)
    return dict(pocket=name, lam=lam, Delta=Delta,
                M_odd_norm=float(np.mean([np.linalg.norm(m, 2) for m in M_odd])),
                M_odd_oddodd=M_odd_oo, M_odd_odd_to_Y=M_odd_eo,
                V_M_norm=float(np.mean([np.linalg.norm(m, 2) for m in V_M])),
                V_c_norm=float(np.mean(np.linalg.norm(V_c, axis=1))),
                c_odd_std=c_odd.std(0).tolist(), c_std=cs.std(0).tolist(),
                Mbar_eig_abs=sorted(np.abs(np.linalg.eigvals(Mbar)).tolist(), reverse=True),
                stat_var=traj[500:].var(0).tolist())


def pocket():
    rows = []
    for Delta in (0.0, 0.25, 0.5, 1.0):
        for lam in (0.0, 0.3, 1.0):
            rows.append(pocket_stats("A3:u-d-u", (1, 1), lam, Delta))
            rows.append(pocket_stats("R1:u-d-0", (1, 0), lam, Delta))
    (OUT / f"{PREFIX}_pocket.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['pocket']:9} D={r['Delta']:<4g} lam={r['lam']:<3g} |M_odd|={r['M_odd_norm']:.4f} "
              f"M_odd[XZ->XZ]={r['M_odd_oddodd']:.4f} M_odd[XZ->Y]={r['M_odd_odd_to_Y']:.4f} "
              f"|V_M|={r['V_M_norm']:.4f} |V_c|={r['V_c_norm']:.4f} |ev|={np.round(r['Mbar_eig_abs'], 3)} "
              f"var={np.round(r['stat_var'], 4)}")
    return rows


# ----------------------------------------------------------------------------- summary

def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def parity_ratios(stem):
    """Fraction of time-variance that is even under u->-u, per feature block (seed 0 run pair)."""
    fp, fm = FEAT_DIR / f"{stem}.npy", FEAT_DIR / f"{stem}_neg.npy"
    if not (fp.exists() and fm.exists()):
        return None
    Fp, Fm = np.load(fp)[WASHOUT:], np.load(fm)[WASHOUT:]
    ev, od = 0.5 * (Fp + Fm), 0.5 * (Fp - Fm)
    ev = ev - ev.mean(0); od = od - od.mean(0)
    out = {}
    for name, cols in (("X", IX), ("Y", IY), ("Z", IZ), ("ZZ", IZZ), ("Zd", [18 + D]), ("Xd", [D])):
        e, o = (ev[:, cols] ** 2).sum(), (od[:, cols] ** 2).sum()
        out[name] = float(e / (e + o)) if e + o > 0 else float("nan")
    return out


QTY = ["IPC2", "IPC2_same", "IPC2_cross", "IPC2_Z", "IPC2_XZ", "IPC2_same_XZ", "IPC2_cross_XZ", "IPC2_YZZ", "MC",
       "MC_XZ"]


def summarize():
    rows = [json.loads(l) for l in RAW.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["sign"] > 0]
    groups = {}
    for r in rows:
        groups.setdefault((r["layout"], r["Delta"], r["lam"]), []).append(r)
    base = {(r["layout"], r["Delta"], r["seed"]): r for r in rows if r["lam"] == 0}
    hdr = ["layout", "Delta", "lam", "n", "ranks", "ranks_Z", "ranks_XZ", "n_const"]
    hdr += [f"{q}" for q in QTY] + [f"d{q}" for q in QTY] + [f"d{q}_se" for q in QTY] + ["rank_fair", "parity_even"]
    lines = [",".join(hdr)]
    table = {}
    for k in sorted(groups):
        rs = sorted(groups[k], key=lambda r: r["seed"])
        lay, Dl, lam = k
        pairs = [(r, base[(lay, Dl, r["seed"])]) for r in rs if (lay, Dl, r["seed"]) in base]
        fair = all(r["rank"] == b["rank"] for r, b in pairs)
        d = {q: np.array([r[q] - b[q] for r, b in pairs]) for q in QTY}
        par = parity_ratios(f"{lay}_D{Dl:g}_lam{lam:g}_s0") if lay == "A" else None
        table[k] = dict(mean={q: float(np.mean([r[q] for r in rs])) for q in QTY},
                        d={q: (float(v.mean()), se(v)) for q, v in d.items()}, fair=fair,
                        ranks=[r["rank"] for r in rs], parity=par,
                        M=np.mean([r["M"] for r in rs], 0) - np.mean([b["M"] for _, b in pairs], 0))
        vals = [lay, f"{Dl:g}", f"{lam:g}", str(len(rs)), "/".join(str(r["rank"]) for r in rs),
                "/".join(str(r["rank_Z"]) for r in rs), "/".join(str(r["rank_XZ"]) for r in rs),
                "/".join(str(r["n_const"]) for r in rs)]
        vals += [f"{table[k]['mean'][q]:.4f}" for q in QTY] + [f"{table[k]['d'][q][0]:.4f}" for q in QTY]
        vals += [f"{table[k]['d'][q][1]:.4f}" for q in QTY] + [str(fair)]
        vals += [json.dumps(par).replace(",", ";") if par else ""]
        lines.append(",".join(vals))
    (OUT / f"{PREFIX}_summary.csv").write_text("\n".join(lines) + "\n")

    # compact print
    print(f"{'lay':3} {'D':>4} {'lam':>4} ranks     | dIPC2          dSame   dCross  | dZ      dXZ     dYZZ    | dMC     | parity even ratio (seed0)")
    for k, t in table.items():
        dd = t["d"]; p = t["parity"]
        ps = " ".join(f"{n}={p[n]:.3f}" for n in ("X", "Z", "ZZ", "Zd")) if p else ""
        print(f"{k[0]:3} {k[1]:4g} {k[2]:4g} {'/'.join(map(str, t['ranks'])):9} | {dd['IPC2'][0]:+.3f}+-{dd['IPC2'][1]:.3f} "
              f"{dd['IPC2_same'][0]:+.3f} {dd['IPC2_cross'][0]:+.3f} | {dd['IPC2_Z'][0]:+.3f} {dd['IPC2_XZ'][0]:+.3f} "
              f"{dd['IPC2_YZZ'][0]:+.3f} | {dd['MC'][0]:+.3f} | {ps} {'' if t['fair'] else 'RANK-UNFAIR'}")

    checks = {}
    r0 = base.get(("A", 0.5, 0))
    if r0:
        checks["A_D0.5_lam0_s0_IPC2 (T3 ref 3.2718, MC 5.574)"] = [r0["IPC2"], r0["MC"]]
        checks["A_D0.5_lam0_IPC2_XZ (Pi_y: odd blocks, expect ~0 + estimator noise)"] = [
            base[("A", 0.5, s)]["IPC2_XZ"] for s in SEEDS if ("A", 0.5, s) in base]
    checks["lam0 parity even ratio (expect X,Z=0, ZZ=1)"] = {f"D{Dl:g}": table[("A", Dl, 0.0)]["parity"]
                                                         for Dl in DELTAS if ("A", Dl, 0.0) in table}
    # Delta trend of A gains
    for lam in (0.3, 1.0):
        checks[f"A_lam{lam:g}_vs_Delta"] = {f"D{Dl:g}": {q: table[("A", Dl, lam)]["d"][q] for q in
                                                         ("IPC2", "IPC2_cross", "IPC2_Z", "IPC2_XZ")}
                                           for Dl in DELTAS if ("A", Dl, lam) in table}
    for lay in ("R0", "R1", "E"):
        for lam in (0.3, 1.0):
            if (lay, 0.5, lam) in table:
                checks[f"{lay}_lam{lam:g}"] = {q: table[(lay, 0.5, lam)]["d"][q] for q in
                                               ("IPC2", "IPC2_cross", "IPC2_same", "IPC2_XZ", "MC")}
    pf = OUT / f"{PREFIX}_pocket.json"
    if pf.exists():
        checks["pocket"] = json.loads(pf.read_text())
    (OUT / f"{PREFIX}_checks.json").write_text(json.dumps(checks, indent=1))
    plot(table, json.loads(pf.read_text()) if pf.exists() else None)


def plot(table, prow):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    for lam, mk in ((0.3, "o-"), (1.0, "s--")):
        ks = [("A", Dl, lam) for Dl in DELTAS if ("A", Dl, lam) in table]
        x = [k[1] for k in ks]
        for q, col in (("IPC2", "C0"), ("IPC2_cross", "C1"), ("IPC2_same", "C2")):
            ax[0, 0].errorbar(x, [table[k]["d"][q][0] for k in ks], [table[k]["d"][q][1] for k in ks], fmt=mk,
                              color=col, capsize=3, label=f"d{q} lam={lam:g}")
        for q, col in (("IPC2_Z", "C3"), ("IPC2_XZ", "C4"), ("IPC2_YZZ", "C5")):
            ax[0, 1].errorbar(x, [table[k]["d"][q][0] for k in ks], [table[k]["d"][q][1] for k in ks], fmt=mk,
                              color=col, capsize=3, label=f"d{q} lam={lam:g}")
        ax[0, 2].plot(x, [1 - table[k]["parity"]["ZZ"] if table[k]["parity"] else np.nan for k in ks], mk,
                      color="C5", label=f"ZZ odd frac lam={lam:g}")
        ax[0, 2].plot(x, [table[k]["parity"]["Z"] if table[k]["parity"] else np.nan for k in ks], mk, color="C3",
                      label=f"Z even frac lam={lam:g}")
        ax[0, 2].plot(x, [table[k]["parity"]["X"] if table[k]["parity"] else np.nan for k in ks], mk, color="C4",
                      label=f"X even frac lam={lam:g}")
    for a, t in ((ax[0, 0], "A: dIPC2 vs lam=0 (total/cross/same)"), (ax[0, 1], "A: dIPC2 by feature block"),
                 (ax[0, 2], "A seed0: Pi_y-forbidden parity fraction")):
        a.axhline(0, color="k", lw=0.6); a.set_xlabel("Delta"); a.set_title(t, fontsize=9); a.legend(fontsize=6)
    if prow:
        for name, st in (("A3:u-d-u", "-"), ("R1:u-d-0", "--")):
            for lam, col in ((0.3, "C0"), (1.0, "C1")):
                rs = [r for r in prow if r["pocket"] == name and r["lam"] == lam]
                ax[0, 2].plot([r["Delta"] for r in rs], [r["M_odd_oddodd"] for r in rs], st, color=col, alpha=0.5,
                              label=f"pocket {name} M_odd[XZ->XZ] lam={lam:g}")
        ax[0, 2].legend(fontsize=5)
    # (ii)/(iii) bars
    labels, vals, errs, cols = [], [], [], []
    for lay, c in (("A", "C0"), ("R1", "C1"), ("R0", "C2"), ("E", "C3")):
        for lam in (0.3, 1.0):
            k = (lay, 0.5, lam)
            if k in table:
                for q, hatch in (("IPC2", ""),):
                    labels.append(f"{lay} lam={lam:g}"); vals.append(table[k]["d"][q][0]); errs.append(table[k]["d"][q][1])
                    cols.append(c)
    ax[1, 0].bar(range(len(vals)), vals, yerr=errs, color=cols, capsize=3)
    ax[1, 0].set_xticks(range(len(vals))); ax[1, 0].set_xticklabels(labels, rotation=45, fontsize=7)
    ax[1, 0].axhline(0, color="k", lw=0.6); ax[1, 0].set_title("Delta=0.5: dIPC2 (A / R1 / R0 / E)", fontsize=9)
    labels, cr, sm, xz = [], [], [], []
    for lay in ("A", "R1", "R0", "E"):
        for lam in (0.3, 1.0):
            k = (lay, 0.5, lam)
            if k in table:
                labels.append(f"{lay} {lam:g}"); cr.append(table[k]["d"]["IPC2_cross"][0])
                sm.append(table[k]["d"]["IPC2_same"][0]); xz.append(table[k]["d"]["IPC2_XZ"][0])
    x = np.arange(len(labels))
    ax[1, 1].bar(x - 0.27, cr, 0.27, label="dCross"); ax[1, 1].bar(x, sm, 0.27, label="dSame")
    ax[1, 1].bar(x + 0.27, xz, 0.27, label="dIPC2(X+Z only)")
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(labels, rotation=45, fontsize=7); ax[1, 1].legend(fontsize=7)
    ax[1, 1].axhline(0, color="k", lw=0.6); ax[1, 1].set_title("Delta=0.5 decomposition", fontsize=9)
    # dC(k1,k2) maps for A D0 / A D0.5 / R1 / E at lam=1
    mats = [(f"{k[0]} D{k[1]:g}", table[k]["M"]) for k in (("A", 0.0, 1.0), ("A", 0.5, 1.0), ("R1", 0.5, 1.0),
                                                            ("R0", 0.5, 1.0), ("E", 0.5, 1.0)) if k in table]
    if mats:
        v = max(np.abs(m).max() for _, m in mats)
        big = np.hstack([np.hstack([m, np.full((8, 1), np.nan)]) for _, m in mats])
        im = ax[1, 2].imshow(big, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
        ax[1, 2].set_title("dC(k1,k2), lam=1 vs 0: " + " | ".join(n for n, _ in mats), fontsize=7)
        fig.colorbar(im, ax=ax[1, 2], shrink=0.7)
    fig.tight_layout()
    fig.savefig(OUT / f"{PREFIX}.png", dpi=120)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "check":
        res = check()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{PREFIX}_symcheck.json").write_text(json.dumps(res, indent=1))
    if cmd in ("pocket", "all"):
        pocket()
    if cmd in ("simulate", "all"):
        simulate()
    if cmd in ("summarize", "all"):
        summarize()
