"""Field-placement control at N=11 (pre-registration: results/n11_field_control/PREREGISTRATION.md).

The single-site defect lam*Sz_5 is replaced by a set of local z fields {site: h}.  Conditions, all at
lam = 0.3 (seeds 0, 1):
  same : +lam on site 5 and +lam on every sandwiched site (restores the lam=0 replica degeneracy)
  opp  : +lam on site 5 and -lam on every sandwiched site
  rep  : +lam on every sandwiched site only (site 5 free)
  bulk : +lam on one non-input, non-sandwiched site only (tier-0 control)
The lam=0 and single-defect (lam on site 5) features are taken from the existing runs.

Run:      python scripts/n11_field_control.py --workers 4
Analyse:  python scripts/n11_field_control.py --analyse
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

LAM = 0.3
SEEDS = (0, 1)
OUT = Path("results/n11_field_control")
FEAT = OUT / "features"
OLD = {"F2": "results/n11_followup/features", "G3": "results/n11_followup/features",
       "F6": "results/n11_followup/features"}
SITES = {"H08": (0, 2, 4, 6, 10), "H15": (1, 3, 4, 6, 9), "F2": (3, 4, 6, 7, 9),
         "G3": (0, 1, 4, 6, 8), "H01": (0, 1, 2, 4, 6), "F6": (0, 4, 6, 8, 9), "H12": (0, 4, 6, 7, 8)}
TIER = {"H08": 2, "H15": 2, "F2": 2, "G3": 1, "H01": 1, "F6": 1, "H12": 0}
BULK_SITE = {"H12": 2}


def sandwiched(sites):
    s = set(sites)
    return [j for j in range(1, 10) if j != 5 and j not in s and j - 1 in s and j + 1 in s]


def fields(name, cond):
    sw = sandwiched(SITES[name])
    if cond == "same":
        return {5: LAM, **{j: LAM for j in sw}}
    if cond == "opp":
        return {5: LAM, **{j: -LAM for j in sw}}
    if cond == "rep":
        return {j: LAM for j in sw}
    if cond == "bulk":
        return {BULK_SITE[name]: LAM}
    if cond == "single":
        return {5: LAM}
    raise ValueError(cond)


def jobs_all():
    out = [(n, c, s) for s in SEEDS for n in SITES if TIER[n] > 0 for c in ("same", "opp", "rep")]
    out += [(n, "bulk", s) for s in SEEDS for n in BULK_SITE]
    return out


class FieldPropagator:
    """exp(-i H tau) block-wise for H = XXZ + sum_j h_j Sz_j (all fields conserve total Sz)."""

    def __init__(self, n_sites, J, Delta, tau, h):
        from scipy.linalg import eigh
        from qrc_xxz.hamiltonian import xxz_defect_sector_hamiltonian
        from qrc_xxz.operators import site_bits
        from qrc_xxz.reservoir import BlockPropagator
        self.n_sites = n_sites
        self.blocks = []
        for n_up in range(n_sites + 1):
            H, states = xxz_defect_sector_hamiltonian(n_sites, J, Delta, 0.0, n_up, defect_site=5)
            for a, st in enumerate(states):
                bits = site_bits(int(st), n_sites)
                H[a, a] += sum(v * (0.5 if bits[j] == 0 else -0.5) for j, v in h.items())
            E, V = eigh(H)
            self.blocks.append((np.asarray(states, dtype=np.int64), V, np.exp(-1j * E * tau)))
        self.__class__ = type("FieldPropagatorBP", (BlockPropagator,), {})


def make_qrc(enc, h):
    from qrc_xxz.reservoir import ExactResetQRC
    q = ExactResetQRC(n_sites=m.N, Delta=m.DELTA, lam=0.0, tau=m.TAU, theta=m.THETA, encoded_sites=enc,
                      defect_site=5, encode_axis="x", readout=("x", "y", "z", "zz"))
    q.U = FieldPropagator(m.N, 1.0, m.DELTA, m.TAU, h)
    return q


def run_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from qrc_xxz.tasks import iid_uniform_input
    name, cond, seed = job
    enc = SITES[name]
    u = iid_uniform_input(m.T, seed=seed)
    t0 = time.time()
    F = make_qrc(enc, fields(name, cond)).transform_sequence(np.repeat(u[:, None], len(enc), axis=1))
    np.savez_compressed(FEAT / f"{name}_{cond}_s{seed}.npz", F=F, u=u)
    return dict(layout=name, cond=cond, seed=seed, secs=time.time() - t0)


def selftest():
    """Single-defect field via FieldPropagator must reproduce ExactResetQRC(lam) on a short sequence."""
    from qrc_xxz.reservoir import ExactResetQRC
    from qrc_xxz.tasks import iid_uniform_input
    enc = SITES["H15"]
    u = iid_uniform_input(40, seed=0)
    seq = np.repeat(u[:, None], 5, axis=1)
    a = make_qrc(enc, {5: LAM}).transform_sequence(seq)
    b = ExactResetQRC(n_sites=m.N, Delta=m.DELTA, lam=LAM, tau=m.TAU, theta=m.THETA, encoded_sites=enc,
                      defect_site=5, encode_axis="x", readout=("x", "y", "z", "zz")).transform_sequence(seq)
    err = float(np.abs(a - b).max())
    print(f"selftest max|diff| = {err:.2e}")
    assert err < 1e-10


def old_path(name, lam, seed):
    d = Path(OLD.get(name, "results/n11_replica2/features"))
    return d / f"{name}_lam{lam:g}_s{seed}.npz"


def analyse():
    res = {}
    for name in SITES:
        conds = ["single"] + (["same", "opp", "rep"] if TIER[name] > 0 else ["bulk"])
        r = dict(tier=TIER[name], sites=SITES[name], sandwiched=sandwiched(SITES[name]))
        for c in conds:
            d = []
            for s in SEEDS:
                b = np.load(old_path(name, 0.0, s))
                f = np.load(old_path(name, LAM, s) if c == "single" else FEAT / f"{name}_{c}_s{s}.npz")
                cb = m.capacities(b["F"], b["u"], 1)["xfit"]["IPC2"]
                cf = m.capacities(f["F"], f["u"], 1)["xfit"]["IPC2"]
                d.append(cf - cb)
            r[c] = dict(d=float(np.mean(d)), per_seed=[float(x) for x in d])
        for c in conds[1:]:
            r[c]["ratio"] = r[c]["d"] / r["single"]["d"] if abs(r["single"]["d"]) > 1e-9 else float("nan")
        res[name] = r
        print(name, f"tier{TIER[name]}", "  ".join(f"{c} {r[c]['d']:+.3f}" for c in conds),
              "  ratios " + " ".join(f"{c} {r[c]['ratio']:.2f}" for c in conds[1:]))
    t = [n for n in SITES if TIER[n] > 0]
    same = [res[n]["same"]["ratio"] for n in t]
    opp = [res[n]["opp"]["d"] - res[n]["single"]["d"] for n in t]
    rep = [res[n]["rep"]["ratio"] for n in t]
    claims = dict(
        F1=all(x < 0.35 for x in same) and float(np.mean(same)) < 0.25,
        F2=float(np.mean(opp)) >= 0.0,
        F3=0.5 <= float(np.mean(rep)) <= 1.5,
        F4=res["H12"]["bulk"]["d"] < 0.25,
        mean_same_ratio=float(np.mean(same)), mean_opp_minus_single=float(np.mean(opp)),
        mean_rep_ratio=float(np.mean(rep)))
    print(json.dumps(claims, indent=1))
    (OUT / "evaluation.json").write_text(json.dumps(dict(layouts=res, claims=claims), indent=1))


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
        js = [j for j in jobs_all() if not (FEAT / f"{j[0]}_{j[1]}_s{j[2]}.npz").exists()]
        print(f"{len(js)} jobs to run", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(run_job, js), 1):
                print(f"  {i}/{len(js)} {r['layout']} {r['cond']} s={r['seed']} {r['secs']:.0f}s "
                      f"(total {time.time() - t0:.0f}s)", flush=True)
