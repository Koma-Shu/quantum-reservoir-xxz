"""T2: is parity (Z2) breaking necessary for the lambda gain, and is the class gap an estimator artefact?

Model: N=9 open XXZ chain, Delta=0.5, tau=1, theta=1, centre defect d=4 with lambda*S^z_d,
lambda in {0, 0.3, 1}.  Mirror-asymmetric 4-input layouts
    A = {0,3,5,6}  (both neighbours 3,5 of d are inputs)
    C = {0,2,6,7}  (neighbours 3,5 are NOT inputs)
seeds 10..13 (independent of the 0..2 used elsewhere).

Symmetry used here: Pi_y = prod_i Y_i commutes with XX+YY+Delta ZZ, anticommutes with S^z_d, fixes |+i>
and maps Rx(phi) -> Rx(-phi).  So at lambda=0 the map u -> features obeys
    <Y_i>, <Z_i Z_{i+1}>  even in the input history,   <X_i>, <Z_i>  odd.
=> at lambda=0, Y+ZZ carry only even-degree capacity and X+Z only odd-degree capacity.
lambda != 0 breaks it; so does the input offset Rx(u + pi/4)|+i> ("Z2-prebroken" baseline, part ii).

Part (i)  standard encoding, T=6000, features saved; IPC2 (delays<=8) evaluated
          (a) first 2000 steps, current estimator (ridge 1e-3, threshold 0)
          (b) all 6000 steps
          (c) all 6000 steps minus per-target max over 20 input-shuffle surrogates
          plus readout subsets Y+ZZ / X+Z and degree-3 capacity (delays<=4).
Part (ii) Z2-prebroken encoding Rx(u + pi/4)|+i>, T=2000 (targets still built from u).

Usage (from repo root):
    OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/mechanism/T2_z2_prebroken_and_estimator.py all
Sub-commands: check | simulate | analyze | summarize | all.  Every stage is resumable.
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qrc_xxz.reservoir import DensityMatrixQRC, ExactResetQRC
from qrc_xxz.tasks import iid_uniform_input, ipc, memory_capacity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mechanism"
PREFIX = "T2_z2_prebroken_and_estimator"
FEAT_DIR = OUT / f"{PREFIX}_features"
RAW = OUT / f"{PREFIX}_raw.jsonl"

N, DELTA, TAU, THETA, DEFECT = 9, 0.5, 1.0, 1.0, 4
LAMS = (0.0, 0.3, 1.0)
LAYOUTS = {"A": (0, 3, 5, 6), "C": (0, 2, 6, 7)}
SEEDS = (10, 11, 12, 13)
T_LONG, T_SHORT = 6000, 2000
OFFSET = np.pi / 4
N_SUR = 20
WASHOUT = 100  # tasks.py default; also used for the rank computation

# feature columns for readout ("x","y","z","zz") at N=9: x 0..8, y 9..17, z 18..26, zz 27..34
COLS = {
    "all": np.arange(35),
    "YZZ": np.r_[9:18, 27:35],
    "XZ": np.r_[0:9, 18:27],
}


@dataclass
class OffsetExactResetQRC(ExactResetQRC):
    """ExactResetQRC whose fresh input state is Rx(theta*u + offset)|+i>.

    ExactResetQRC builds the input state as _input_state(axis, theta*u); feeding u + offset/theta
    therefore gives exactly Rx(theta*u + offset)|+i>.  Targets are still built from the raw u."""

    offset: float = 0.0

    def transform_sequence(self, seq, sequence_index: int = 0):
        seq = np.atleast_2d(np.asarray(seq, dtype=float))
        return super().transform_sequence(seq + self.offset / self.theta, sequence_index)


def make_qrc(enc, lam, offset=0.0, n=N, defect=DEFECT, delta=DELTA):
    return OffsetExactResetQRC(n_sites=n, Delta=delta, lam=lam, tau=TAU, theta=THETA, encoded_sites=enc,
                               defect_site=defect, encode_axis="x", readout=("x", "y", "z", "zz"), offset=offset)


# ----------------------------------------------------------------------------- simulation

def job_list():
    jobs = []
    for part, T, off in (("std", T_LONG, 0.0), ("z2b", T_SHORT, OFFSET)):  # long jobs first
        for name, enc in LAYOUTS.items():
            for lam in LAMS:
                for seed in SEEDS:
                    jobs.append(dict(part=part, layout=name, enc=enc, lam=lam, seed=seed, T=T, offset=off))
    return jobs


def feat_path(j):
    return FEAT_DIR / f"{j['part']}_{j['layout']}_lam{j['lam']:g}_s{j['seed']}.npz"


def simulate_one(j):
    p = feat_path(j)
    if p.exists():
        return str(p), 0.0
    t0 = time.time()
    u = iid_uniform_input(j["T"], seed=j["seed"])
    q = make_qrc(j["enc"], j["lam"], j["offset"])
    F = q.transform_sequence(np.repeat(u[:, None], len(j["enc"]), axis=1))
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, F=F, u=u)
    tmp.rename(p)
    return str(p), time.time() - t0


def simulate(workers):
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [j for j in job_list() if not feat_path(j).exists()]
    print(f"simulate: {len(todo)} jobs to run ({workers} workers)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, (p, dt) in enumerate(ex.map(simulate_one, todo), 1):
            print(f"  {i}/{len(todo)} {Path(p).name} {dt:.0f}s (wall {time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- estimators

def feature_rank(F):
    X = F[WASHOUT:]
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    s = np.linalg.svd(X, compute_uv=False)
    return int((s > 1e-8 * s[0]).sum())


def per_target(F, u, max_degree, max_delay, degree):
    """dict combo -> capacity (threshold disabled so every target is kept)."""
    out = ipc(F, u, max_degree=max_degree, max_delay=max_delay, threshold=-1.0)
    return {c: v for c, v in out["details"] if len(c) == degree}


def capacity_block(F, u, n_sur, rng_seed):
    """IPC2 (delays<=8) and IPC3 (delays<=4): raw, surrogate-subtracted, surrogate-discarded."""
    res = {}
    c2 = per_target(F, u, 2, 8, 2)
    c3 = per_target(F, u, 3, 4, 3)
    res["IPC2"] = float(sum(c2.values()))
    res["IPC2_same"] = float(sum(v for c, v in c2.items() if c[0] == c[1]))
    res["IPC2_cross"] = float(sum(v for c, v in c2.items() if c[0] != c[1]))
    res["IPC3"] = float(sum(c3.values()))
    if n_sur:
        rng = np.random.default_rng(rng_seed)
        s2 = {c: 0.0 for c in c2}
        s3 = {c: 0.0 for c in c3}
        sur_tot2 = []
        for _ in range(n_sur):
            us = rng.permutation(u)
            d2 = per_target(F, us, 2, 8, 2)
            d3 = per_target(F, us, 3, 4, 3)
            for c in s2:
                s2[c] = max(s2[c], d2[c])
            for c in s3:
                s3[c] = max(s3[c], d3[c])
            sur_tot2.append(sum(d2.values()))
        res["IPC2_sub"] = float(sum(max(c2[c] - s2[c], 0.0) for c in c2))
        res["IPC2_disc"] = float(sum(c2[c] for c in c2 if c2[c] > s2[c]))
        res["IPC3_sub"] = float(sum(max(c3[c] - s3[c], 0.0) for c in c3))
        res["IPC3_disc"] = float(sum(c3[c] for c in c3 if c3[c] > s3[c]))
        res["IPC2_surmean"] = float(np.mean(sur_tot2))  # mean total IPC2 of a shuffled input
    return res


def analyze_one(args):
    path, window, part, layout, lam, seed = args
    d = np.load(path)
    F, u = d["F"], d["u"]
    if window == "T2000":
        F, u = F[:T_SHORT], u[:T_SHORT]
    rec = dict(part=part, layout=layout, lam=lam, seed=seed, window=window, T=len(u))
    rec["MC"] = memory_capacity(F, u, max_delay=12)[0]
    for fs, cols in COLS.items():
        Fs = F[:, cols]
        rec[f"rank_{fs}"] = feature_rank(Fs)
        rec[f"nfeat_{fs}"] = len(cols)
        blk = capacity_block(Fs, u, N_SUR, rng_seed=1000 * seed + 7)
        for k, v in blk.items():
            rec[f"{k}_{fs}"] = v
    return rec


def analyze(workers):
    done = set()
    if RAW.exists():
        for line in RAW.read_text().splitlines():
            r = json.loads(line)
            done.add((r["part"], r["layout"], r["lam"], r["seed"], r["window"]))
    tasks = []
    for j in job_list():
        windows = ("T2000", "T6000") if j["part"] == "std" else ("T2000",)
        for w in windows:
            key = (j["part"], j["layout"], j["lam"], j["seed"], w)
            if key not in done and feat_path(j).exists():
                tasks.append((str(feat_path(j)), w, j["part"], j["layout"], j["lam"], j["seed"]))
    print(f"analyze: {len(tasks)} windows", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, RAW.open("a") as fh:
        for i, r in enumerate(ex.map(analyze_one, tasks), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"  {i}/{len(tasks)} {r['part']} {r['layout']} lam={r['lam']} s={r['seed']} {r['window']} "
                  f"IPC2={r['IPC2_all']:.3f} rank={r['rank_all']} ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- summary

def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


CONDITIONS = [  # (label, part, window, feature-set, measure)
    ("std_a_T2000", "std", "T2000", "all", "IPC2"),
    ("std_b_T6000", "std", "T6000", "all", "IPC2"),
    ("std_c_T6000_sur", "std", "T6000", "all", "IPC2_sub"),
    ("std_c_T6000_surdisc", "std", "T6000", "all", "IPC2_disc"),
    ("std_T2000_sur", "std", "T2000", "all", "IPC2_sub"),
    ("std_b_T6000_cross", "std", "T6000", "all", "IPC2_cross"),
    ("std_b_T6000_same", "std", "T6000", "all", "IPC2_same"),
    ("std_a_YZZ", "std", "T2000", "YZZ", "IPC2"),
    ("std_b_YZZ", "std", "T6000", "YZZ", "IPC2"),
    ("std_c_YZZ_sur", "std", "T6000", "YZZ", "IPC2_sub"),
    ("std_b_XZ", "std", "T6000", "XZ", "IPC2"),
    ("std_IPC3_T6000_all", "std", "T6000", "all", "IPC3"),
    ("std_IPC3sub_T6000_all", "std", "T6000", "all", "IPC3_sub"),
    ("std_IPC3_T6000_XZ", "std", "T6000", "XZ", "IPC3"),
    ("std_IPC3_T6000_YZZ", "std", "T6000", "YZZ", "IPC3"),
    ("std_IPC3sub_T6000_YZZ", "std", "T6000", "YZZ", "IPC3_sub"),
    ("std_IPC3_T2000_all", "std", "T2000", "all", "IPC3"),
    ("std_MC_T2000", "std", "T2000", "all", "MC"),
    ("std_MC_T6000", "std", "T6000", "all", "MC"),
    ("z2b_T2000", "z2b", "T2000", "all", "IPC2"),
    ("z2b_T2000_sur", "z2b", "T2000", "all", "IPC2_sub"),
    ("z2b_T2000_cross", "z2b", "T2000", "all", "IPC2_cross"),
    ("z2b_YZZ", "z2b", "T2000", "YZZ", "IPC2"),
    ("z2b_IPC3_T2000_all", "z2b", "T2000", "all", "IPC3"),
    ("z2b_IPC3_T2000_YZZ", "z2b", "T2000", "YZZ", "IPC3"),
    ("z2b_MC_T2000", "z2b", "T2000", "all", "MC"),
]


def summarize():
    rows = [json.loads(l) for l in RAW.read_text().splitlines()]
    idx = {(r["part"], r["window"], r["layout"], r["lam"], r["seed"]): r for r in rows}

    def val(part, window, layout, lam, seed, fs, meas):
        r = idx.get((part, window, layout, lam, seed))
        if r is None:
            return None
        return r["MC"] if meas == "MC" else r[f"{meas}_{fs}"]

    lines = ["condition,lam,base_A,base_A_se,base_C,base_C_se,dA,dA_se,dC,dC_se,G,G_se,n"]
    table = {}
    for label, part, window, fs, meas in CONDITIONS:
        for lam in LAMS:
            bA, bC, dA, dC, G = [], [], [], [], []
            for s in SEEDS:
                v = {(L, l): val(part, window, L, l, s, fs, meas) for L in LAYOUTS for l in (0.0, lam)}
                if any(x is None for x in v.values()):
                    continue
                bA.append(v[("A", 0.0)]); bC.append(v[("C", 0.0)])
                dA.append(v[("A", lam)] - v[("A", 0.0)]); dC.append(v[("C", lam)] - v[("C", 0.0)])
                G.append(dA[-1] - dC[-1])
            if not G:
                continue
            m = lambda x: float(np.mean(x))
            table[(label, lam)] = dict(bA=m(bA), bC=m(bC), dA=m(dA), dA_se=se(dA), dC=m(dC), dC_se=se(dC),
                                       G=m(G), G_se=se(G), n=len(G))
            lines.append(f"{label},{lam:g},{m(bA):.4f},{se(bA):.4f},{m(bC):.4f},{se(bC):.4f},{m(dA):.4f},{se(dA):.4f},"
                         f"{m(dC):.4f},{se(dC):.4f},{m(G):.4f},{se(G):.4f},{len(G)}")
    (OUT / f"{PREFIX}_summary.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # extra paired quantities
    extra = {}
    for L in LAYOUTS:
        for window, part in (("T2000", "std"), ("T6000", "std"), ("T2000", "z2b")):
            # Y+ZZ-only minus full-feature IPC2 at lambda=0 (estimator penalty of the odd X/Z features)
            pen = [val(part, window, L, 0.0, s, "YZZ", "IPC2") - val(part, window, L, 0.0, s, "all", "IPC2")
                   for s in SEEDS if val(part, window, L, 0.0, s, "all", "IPC2") is not None]
            extra[f"penalty_YZZminusAll_lam0_{part}_{window}_{L}"] = (float(np.mean(pen)), se(pen)) if pen else None
            for lam in LAMS[1:]:
                # dIPC2 with the lambda=0 reference replaced by max(all, Y+ZZ-only) readout
                dc = [val(part, window, L, lam, s, "all", "IPC2")
                      - max(val(part, window, L, 0.0, s, "all", "IPC2"), val(part, window, L, 0.0, s, "YZZ", "IPC2"))
                      for s in SEEDS if val(part, window, L, lam, s, "all", "IPC2") is not None]
                extra[f"dIPC2_vs_bestref_{part}_{window}_{L}_lam{lam:g}"] = (float(np.mean(dc)), se(dc)) if dc else None
    ranks = sorted({(r["part"], r["window"], r["rank_all"], r["rank_YZZ"], r["rank_XZ"]) for r in rows})
    extra["ranks(part,window,all,YZZ,XZ)"] = ranks
    # Z2 verdict ratios
    ratios = {}
    for lam in LAMS[1:]:
        a = table.get(("std_a_T2000", lam)); z = table.get(("z2b_T2000", lam))
        b = table.get(("std_b_T6000", lam)); c = table.get(("std_c_T6000_sur", lam))
        if a and z:
            ratios[f"lam{lam:g}_gainA_z2b_over_std"] = z["dA"] / a["dA"] if a["dA"] else None
            ratios[f"lam{lam:g}_G_z2b_over_std"] = z["G"] / a["G"] if a["G"] else None
        if a and b:
            ratios[f"lam{lam:g}_G_T6000_over_T2000"] = b["G"] / a["G"] if a["G"] else None
        if a and c:
            ratios[f"lam{lam:g}_G_sur_over_T2000"] = c["G"] / a["G"] if a["G"] else None
    extra["ratios"] = ratios
    (OUT / f"{PREFIX}_extra.json").write_text(json.dumps(extra, indent=1))
    print(json.dumps(extra, indent=1))
    plot(table)


def plot(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [
        ("IPC2 estimators (standard enc.)", ["std_a_T2000", "std_b_T6000", "std_c_T6000_sur", "std_b_YZZ"]),
        ("Z2-prebroken vs standard (T=2000)", ["std_a_T2000", "z2b_T2000", "z2b_T2000_sur"]),
        ("IPC3 (delays<=4)", ["std_IPC3_T6000_all", "std_IPC3_T6000_YZZ", "z2b_IPC3_T2000_all", "z2b_IPC3_T2000_YZZ"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    lam_ax = np.array(LAMS)
    for ax, (title, labels) in zip(axes, panels):
        for i, lab in enumerate(labels):
            for L, ls in (("A", "-"), ("C", "--")):
                y = [0.0] + [table[(lab, l)][f"d{L}"] if (lab, l) in table else np.nan for l in LAMS[1:]]
                e = [0.0] + [table[(lab, l)][f"d{L}_se"] if (lab, l) in table else np.nan for l in LAMS[1:]]
                ax.errorbar(lam_ax + 0.02 * i, y, yerr=e, ls=ls, marker="o", ms=3, color=f"C{i}",
                            label=f"{lab} {L}" if True else None)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(title, fontsize=9); ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"paired $\Delta$ vs $\lambda=0$")
        ax.legend(fontsize=6)
    fig.suptitle("T2 (N=9, d=4): A={0,3,5,6} solid, C={0,2,6,7} dashed; seeds 10-13", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{PREFIX}.png", dpi=130)


# ----------------------------------------------------------------------------- sanity checks

def check():
    out = {}
    # 1. ExactResetQRC == DensityMatrixQRC (reset channel), with and without the offset, N=5
    u = iid_uniform_input(40, seed=3)
    for off in (0.0, OFFSET):
        enc = (0, 1, 4)
        q = make_qrc(enc, 0.7, off, n=5, defect=2)
        Fe = q.transform_sequence(np.repeat(u[:, None], 3, 1))
        dm = DensityMatrixQRC(n_sites=5, Delta=DELTA, lam=0.7, tau=TAU, theta=THETA, encoded_sites=enc, defect_site=2,
                              encode_axis="x", readout=("x", "y", "z", "zz"), reset_encoded=True)
        Fd = dm.transform_sequence(np.repeat((u + off / THETA)[:, None], 3, 1))
        out[f"exact_vs_dm_offset{off:.3f}_maxdiff"] = float(np.abs(Fe - Fd).max())
    # 2. Pi_y symmetry at N=9 layout A: u -> -u leaves Y, ZZ unchanged and flips X, Z (lambda=0 only)
    u = iid_uniform_input(60, seed=5)
    for lam, off in ((0.0, 0.0), (0.3, 0.0), (0.0, OFFSET)):
        q = make_qrc(LAYOUTS["A"], lam, off)
        Fp = q.transform_sequence(np.repeat(u[:, None], 4, 1))
        Fm = q.transform_sequence(np.repeat(-u[:, None], 4, 1))
        even = np.abs(Fp[:, COLS["YZZ"]] - Fm[:, COLS["YZZ"]]).max()
        odd = np.abs(Fp[:, COLS["XZ"]] + Fm[:, COLS["XZ"]]).max()
        out[f"Piy_lam{lam:g}_off{off:.3f}: max|YZZ(u)-YZZ(-u)|, max|XZ(u)+XZ(-u)|"] = (float(even), float(odd))
    # 3. u for T=2000 is the prefix of u for T=6000
    out["u_prefix_identical"] = bool(np.array_equal(iid_uniform_input(T_LONG, 10)[:T_SHORT], iid_uniform_input(T_SHORT, 10)))
    print(json.dumps(out, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{PREFIX}_checks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    workers = int(os.environ.get("T2_WORKERS", "2"))
    if cmd in ("check", "all"):
        check()
    if cmd in ("simulate", "all"):
        simulate(workers)
    if cmd in ("analyze", "all"):
        analyze(workers)
    if cmd in ("summarize", "all"):
        summarize()
