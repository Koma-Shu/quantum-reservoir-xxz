"""Corrected field-placement control at N=11 (pre-registration: results/n11_field_control2/PREREGISTRATION.md).

Main field strength lam = 0.1, seeds 0-3, same six replica layouts and the H12 control as the first
field-placement control (scripts/n11_field_control.py). Primary contrasts are seed-paired differences
against the same-sign condition, not ratios against the lam=0 baseline.

Conditions ({site: h}; "sw" = sandwiched sites of the layout):
  single(l) : {5: l}
  same(l)   : {5: l, sw: +l}
  opp(l)    : {5: l, sw: -l}
  rep(l)    : {sw: +l}
  bulk(l)   : {2: l}                (H12 only)
  uniform(l): {j: l for all 11 sites} (H08 and G3 only, reported, not tested)

Run:      python scripts/n11_field_control2.py --workers 4
Analyse:  python scripts/n11_field_control2.py --analyse
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import n11_replica2 as m  # noqa: E402
from n11_field_control import SITES, TIER, sandwiched, make_qrc  # noqa: E402

SEEDS = (0, 1, 2, 3)
OUT = Path("results/n11_field_control2")
FEAT = OUT / "features"
REPLICA = [n for n in SITES if TIER[n] > 0]
SINGLE_REPLICA = [n for n in REPLICA if len(sandwiched(SITES[n])) == 1]
OLD_DIRS = [Path(p) for p in ("results/n11_replica2/features", "results/n11_followup/features",
                              "results/n11_lam_scan/features")]


def fields(name, cond, lam):
    sw = sandwiched(SITES[name])
    if cond == "single":
        return {5: lam}
    if cond == "same":
        return {5: lam, **{j: lam for j in sw}}
    if cond == "opp":
        return {5: lam, **{j: -lam for j in sw}}
    if cond == "rep":
        return {j: lam for j in sw}
    if cond == "bulk":
        return {2: lam}
    if cond == "uniform":
        return {j: lam for j in range(m.N)}
    raise ValueError(cond)


def fname(name, cond, lam, seed):
    return f"{name}_{cond}_lam{lam:g}_s{seed}.npz"


def jobs_all():
    js = []
    for s in SEEDS:
        for n in REPLICA:
            js += [(n, c, 0.1, s) for c in ("same", "opp", "rep")]
            js.append((n, "opp", 0.05, s))
            if s >= 2:
                js += [(n, "single", 0.1, s), (n, "same", 0.3, s)]
        js.append(("H12", "bulk", 0.1, s))
        if s >= 2:
            js.append(("H12", "single", 0.1, s))
        js += [(n, "uniform", 0.1, s) for n in ("H08", "G3")]
    return js


def run_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from qrc_xxz.tasks import iid_uniform_input
    name, cond, lam, seed = job
    enc = SITES[name]
    u = iid_uniform_input(m.T, seed=seed)
    t0 = time.time()
    F = make_qrc(enc, fields(name, cond, lam)).transform_sequence(np.repeat(u[:, None], len(enc), axis=1))
    np.savez_compressed(FEAT / fname(name, cond, lam, seed), F=F, u=u)
    return dict(layout=name, cond=cond, lam=lam, seed=seed, secs=time.time() - t0)


def selftest():
    """Multi-site field via FieldPropagator against a dense exp(-iH tau) built from Kronecker products."""
    from scipy.linalg import expm
    from qrc_xxz.operators import site_bits  # noqa: F401  (import check)
    N = m.N
    sx = np.array([[0, 1], [1, 0]]) / 2
    sy = np.array([[0, -1j], [1j, 0]]) / 2
    sz = np.array([[1, 0], [0, -1]]) / 2

    def op(o, j):
        mats = [np.eye(2)] * N
        mats[j] = o
        out = mats[0]
        for x in mats[1:]:
            out = np.kron(out, x)
        return out

    h = fields("H08", "opp", 0.1)
    H = sum(op(sx, j) @ op(sx, j + 1) + op(sy, j) @ op(sy, j + 1) + m.DELTA * op(sz, j) @ op(sz, j + 1)
            for j in range(N - 1))
    H = H + sum(v * op(sz, j) for j, v in h.items())
    Ud = expm(-1j * H * m.TAU)
    q = make_qrc(SITES["H08"], h)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=2 ** N) + 1j * rng.normal(size=2 ** N)
    psi /= np.linalg.norm(psi)
    a = Ud @ psi
    b = np.zeros_like(psi)
    for states, V, ph in q.U.blocks:
        b[states] = V @ (ph * (V.conj().T @ psi[states]))
    err = float(np.abs(a - b).max())
    print(f"selftest dense vs block max|diff| = {err:.2e}")
    assert err < 1e-10


def load(name, cond, lam, seed):
    if cond == "single" or lam == 0:
        p = FEAT / fname(name, "single", lam, seed)
        if lam != 0 and p.exists():
            return np.load(p)
        for d in OLD_DIRS:
            p = d / f"{name}_lam{lam:g}_s{seed}.npz"
            if p.exists():
                return np.load(p)
        raise FileNotFoundError(f"{name} single lam={lam} seed={seed}")
    if cond == "same" and lam == 0.3 and seed < 2:
        return np.load(Path("results/n11_field_control/features") / f"{name}_same_s{seed}.npz")
    return np.load(FEAT / fname(name, cond, lam, seed))


_base = {}


def d_ipc2(name, cond, lam, seed):
    if (name, seed) not in _base:
        b = load(name, "single", 0.0, seed)
        _base[(name, seed)] = m.capacities(b["F"], b["u"], 1)["xfit"]["IPC2"]
    f = load(name, cond, lam, seed)
    assert np.array_equal(f["u"], load(name, "single", 0.0, seed)["u"])
    return float(m.capacities(f["F"], f["u"], 1)["xfit"]["IPC2"] - _base[(name, seed)])


def analyse():
    R = {}
    for n in SITES:
        conds = [("single", 0.1)]
        if n in REPLICA:
            conds += [("same", 0.1), ("opp", 0.1), ("rep", 0.1), ("opp", 0.05), ("single", 0.3), ("same", 0.3)]
        else:
            conds += [("bulk", 0.1)]
        if n in ("H08", "G3"):
            conds += [("uniform", 0.1)]
        R[n] = {f"{c}@{l:g}": [d_ipc2(n, c, l, s) for s in SEEDS] for c, l in conds}
    mean = {n: {k: float(np.mean(v)) for k, v in R[n].items()} for n in R}
    for n in R:
        print(n, "  ".join(f"{k} {mean[n][k]:+.3f}" for k in R[n]))
    diff = lambda n, a, b: [x - y for x, y in zip(R[n][a], R[n][b])]  # noqa: E731
    s_minus = {n: diff(n, "single@0.1", "same@0.1") for n in REPLICA}
    o_minus = {n: diff(n, "opp@0.1", "same@0.1") for n in REPLICA}
    c5 = {n: float(np.mean(diff(n, "single@0.1", "opp@0.05"))) for n in SINGLE_REPLICA}
    rep_ratio = [mean[n]["rep@0.1"] / mean[n]["single@0.1"] for n in REPLICA]
    claims = dict(
        C1=all(np.mean(s_minus[n]) >= 0.20 for n in REPLICA)
        and sum(x > 0 for n in REPLICA for x in s_minus[n]) >= 22,
        C2=all(mean[n]["same@0.1"] <= 0.12 for n in REPLICA)
        and float(np.mean([mean[n]["same@0.1"] for n in REPLICA])) <= 0.07,
        C3=all(np.mean(o_minus[n]) >= 0.25 for n in REPLICA) and all(x > 0 for n in REPLICA for x in o_minus[n]),
        C4=0.7 <= float(np.mean(rep_ratio)) <= 1.3,
        C5=all(abs(v) <= 0.10 for v in c5.values()),
        C6=sum(mean[n]["same@0.3"] > mean[n]["same@0.1"] for n in REPLICA) >= 5,
        K1=abs(mean["H12"]["single@0.1"]) <= 0.10 and abs(mean["H12"]["bulk@0.1"]) <= 0.10,
    )
    summary = dict(
        single_minus_same={n: float(np.mean(v)) for n, v in s_minus.items()},
        single_minus_same_cells_positive=int(sum(x > 0 for n in REPLICA for x in s_minus[n])),
        opp_minus_same={n: float(np.mean(v)) for n, v in o_minus.items()},
        same_at_0p1={n: mean[n]["same@0.1"] for n in REPLICA},
        same_at_0p1_mean=float(np.mean([mean[n]["same@0.1"] for n in REPLICA])),
        rep_ratio_mean=float(np.mean(rep_ratio)),
        single0p1_minus_opp0p05=c5,
        same_ratio_report={n: mean[n]["same@0.1"] / mean[n]["single@0.1"] for n in REPLICA},
    )
    print(json.dumps(dict(claims=claims, summary=summary), indent=1, default=bool))
    (OUT / "evaluation.json").write_text(json.dumps(
        dict(per_seed=R, means=mean, claims=claims, summary=summary), indent=1, default=bool))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    FEAT.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        selftest()
    elif a.analyse:
        analyse()
    else:
        js = [j for j in jobs_all() if not (FEAT / fname(*j)).exists()]
        print(f"{len(js)} jobs to run", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(run_job, js), 1):
                print(f"  {i}/{len(js)} {r['layout']} {r['cond']} lam={r['lam']:g} s={r['seed']} "
                      f"{r['secs']:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
