"""Replication at other chain lengths and replica specificity
(pre-registration: results/replication_specificity/PREREGISTRATION.md).

Part A (N=9, secondary N=7): field-placement conditions on mechanically enumerated layouts.
Part B (N=11): decoy and off-pair fields on the six replica layouts of scripts/n11_field_control2.py.

Model: open XXZ chain (J=1, Delta=0.5) plus local z fields {site: h}, reset injection of the same input
on all input sites, theta=1, tau=1, T=2000, readout X, Y, Z on every site and ZZ on every bond.

Conditions ({site: h}; p = field site of the layout, R = its replica sites, d = decoy site):
  zero       : no field
  single(l)  : {p: l}
  same(l)    : {p: l, R: +l}
  opp(l)     : {p: l, R: -l}
  rep(l)     : {R: +l}
  decoy(l)   : {p: l, d: +l}
  bulkfree(l): {d: l}
  bulkall(l) : +l on every non-input site except p and R      (N=11 only)
  bgsingle(l): bulkall(l) plus {p: l}                          (N=11 only)
  bgsame(l)  : bulkall(l) plus {p: l, R: +l}                   (N=11 only; +l on every non-input site)
  centre(l)  : {centre: l}                                    (family X only, reported)

  python scripts/replication_specificity.py --selftest
  python scripts/replication_specificity.py --list
  python scripts/replication_specificity.py --benchmark     (throwaway seed 1000, nothing is saved)
  python scripts/replication_specificity.py --workers 4     (run all missing jobs)
  python scripts/replication_specificity.py --analyse       (writes evaluation.json)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core per job; must be set before numpy is imported

import numpy as np  # noqa: E402

sys.path.insert(0, "scripts")
import n11_replica2 as m  # noqa: E402  (capacities: xfit, delays 1..8, ridge 1e-3, washout 100)

J, DELTA, TAU, THETA, T = 1.0, m.DELTA, m.TAU, m.THETA, m.T
LAM = 0.1
SEEDS_A = tuple(range(8))
SEEDS_B = tuple(range(4))
OUT = Path("results/replication_specificity")
FEAT = OUT / "features"
N11 = {"H08": (0, 2, 4, 6, 10), "H15": (1, 3, 4, 6, 9), "F2": (3, 4, 6, 7, 9),
       "G3": (0, 1, 4, 6, 8), "H01": (0, 1, 2, 4, 6), "F6": (0, 4, 6, 8, 9)}
N11_FC2 = Path("results/n11_field_control2/features")
N11_OLD = [Path(p) for p in ("results/n11_replica2/features", "results/n11_followup/features",
                             "results/n11_lam_scan/features")]


# ---------------------------------------------------------------- layouts
def sandwiched(n, sites):
    """Non-input interior sites whose two neighbours are both input sites."""
    s = set(sites)
    return [j for j in range(1, n - 1) if j not in s and j - 1 in s and j + 1 in s]


def mirror_classes(n, k):
    """One representative (the lexicographically smaller tuple) of every mirror pair of k-site input
    sets that exclude the centre site; mirror-symmetric sets are dropped."""
    c = n // 2
    out = []
    for s in itertools.combinations(range(n), k):
        if c in s:
            continue
        mir = tuple(sorted(n - 1 - i for i in s))
        if mir > s:
            out.append(s)
    return out


def decoy_site(n, sites, p, replicas):
    """Non-input, non-sandwiched site (not p) closest to the mirror image, about p, of the replica nearest p.
    Ties: nearer to p, then smaller index.  None if no such site exists."""
    if not replicas:
        return None
    r0 = min(replicas, key=lambda r: (abs(r - p), r))
    target = 2 * p - r0
    sw = set(sandwiched(n, sites))
    cand = [j for j in range(n) if j not in sites and j != p and j not in sw]
    return min(cand, key=lambda j: (abs(j - target), abs(j - p), j)) if cand else None


def _layout(name, n, sites, family, p, replicas, part):
    c = n // 2
    dist = [abs(r - p) for r in replicas]
    tier = 0 if not replicas else (2 if max(dist) >= 3 else 1)
    if family == "X":
        tier = None  # tiers are defined for a centre field site only
    dec = decoy_site(n, sites, p, replicas) if family in ("C", "B") else None
    r0 = min(replicas, key=lambda r: (abs(r - p), r)) if replicas else None
    return dict(name=name, n=n, sites=tuple(sites), family=family, part=part, p=p, replicas=list(replicas),
                tier=tier, block=bool(any(x == 3 for x in dist)), centre=c, decoy=dec,
                matched=bool(dec is not None and dec == 2 * p - r0))  # decoy is the mirror image of the replica


def build_layouts():
    """Family C: inputs on both neighbours of the centre site (field site p = centre).
    Family X: centre not sandwiched, exactly two sandwiched sites elsewhere (p = the one nearer the centre,
    ties to the smaller index; the other is its replica).  Family B: the six N=11 replica layouts."""
    L = {}
    for n, ks, part in ((9, (4, 5), "A9"), (7, (3, 4), "A7")):
        c = n // 2
        for k in ks:
            for s in mirror_classes(n, k):
                tag = "".join(map(str, s))
                if c - 1 in s and c + 1 in s:
                    L[f"N{n}_{tag}"] = _layout(f"N{n}_{tag}", n, s, "C", c, [j for j in sandwiched(n, s) if j != c], part)
                elif n == 9 and len(sandwiched(n, s)) == 2:
                    sw = sorted(sandwiched(n, s), key=lambda j: (abs(j - c), j))
                    L[f"N{n}X_{tag}"] = _layout(f"N{n}X_{tag}", n, s, "X", sw[0], [sw[1]], "AX")
    for name, s in N11.items():
        L[name] = _layout(name, 11, s, "B", 5, [j for j in sandwiched(11, s) if j != 5], "B")
    return L


LAYOUTS = build_layouts()
REP9 = [k for k, v in LAYOUTS.items() if v["part"] == "A9" and v["replicas"]]
NON9 = [k for k, v in LAYOUTS.items() if v["part"] == "A9" and not v["replicas"]]
REP7 = [k for k, v in LAYOUTS.items() if v["part"] == "A7" and v["replicas"]]
NON7 = [k for k, v in LAYOUTS.items() if v["part"] == "A7" and not v["replicas"]]
XFAM = [k for k, v in LAYOUTS.items() if v["part"] == "AX"]
BFAM = [k for k, v in LAYOUTS.items() if v["part"] == "B"]
DEC9 = [k for k in REP9 if LAYOUTS[k]["matched"]]        # decoy at the replica's distance from p
DEC9_FAR = [k for k in REP9 if not LAYOUTS[k]["matched"]]


def fields(name, cond, lam):
    L = LAYOUTS[name]
    p, R, d = L["p"], L["replicas"], L["decoy"]
    if cond == "zero":
        return {}
    if cond == "single":
        return {p: lam}
    if cond == "same":
        return {p: lam, **{j: lam for j in R}}
    if cond == "opp":
        return {p: lam, **{j: -lam for j in R}}
    if cond == "rep":
        return {j: lam for j in R}
    if cond == "decoy":
        return {p: lam, d: lam}
    if cond == "bulkfree":
        return {d: lam}
    bulk = {j: lam for j in range(L["n"]) if j not in L["sites"] and j != p and j not in R}
    if cond == "bulkall":
        return bulk
    if cond == "bgsingle":
        return {**bulk, p: lam}
    if cond == "bgsame":
        return {**bulk, p: lam, **{j: lam for j in R}}
    if cond == "centre":
        return {L["centre"]: lam}
    raise ValueError(cond)


def conditions(name):
    L = LAYOUTS[name]
    if L["part"] == "B":
        return [("zero", 0.0), ("single", LAM), ("same", LAM), ("rep", LAM),
                ("decoy", LAM), ("bulkfree", LAM), ("bulkall", LAM), ("bgsingle", LAM), ("bgsame", LAM)]
    if L["part"] == "AX":
        return [("zero", 0.0), ("single", LAM), ("same", LAM), ("opp", LAM), ("rep", LAM),
                ("single", 0.05), ("opp", 0.05), ("centre", LAM)]
    cs = [("zero", 0.0), ("single", 0.05), ("single", LAM), ("single", 0.3)]
    if L["replicas"]:
        cs += [("same", LAM), ("opp", LAM), ("rep", LAM), ("opp", 0.05), ("same", 0.3)]
        if L["decoy"] is not None:
            cs += [("decoy", LAM), ("bulkfree", LAM)]
    return cs


def seeds_of(name):
    return SEEDS_B if LAYOUTS[name]["part"] == "B" else SEEDS_A


def fname(name, cond, lam, seed):
    return f"{name}_{cond}_lam{lam:g}_s{seed}.npz"


def existing(name, cond, lam, seed):
    """Path of a feature file for this job, from this run or (N=11 only) from earlier runs; else None."""
    p = FEAT / fname(name, cond, lam, seed)
    if p.exists():
        return p
    if LAYOUTS[name]["part"] != "B":
        return None
    cands = []
    if cond in ("zero", "single"):
        cands += [d / f"{name}_lam{lam:g}_s{seed}.npz" for d in N11_OLD]
    if cond in ("single", "same", "rep"):
        cands.append(N11_FC2 / fname(name, cond, lam, seed))
    for q in cands:
        if q.exists():
            return q
    return None


def jobs_all():
    js = [(n, c, lam, s) for n in LAYOUTS for s in seeds_of(n) for c, lam in conditions(n)]
    return sorted(js, key=lambda j: (LAYOUTS[j[0]]["n"], j[3]))  # small chains first, seed-major


# ---------------------------------------------------------------- simulation
def make_propagator(n, h):
    """exp(-i H tau), H = XXZ + sum_j h_j Sz_j, block-wise in the total-Sz sectors."""
    from scipy.linalg import eigh
    from qrc_xxz.hamiltonian import xxz_defect_sector_hamiltonian
    from qrc_xxz.operators import site_bits
    from qrc_xxz.reservoir import BlockPropagator
    U = BlockPropagator.__new__(BlockPropagator)
    U.n_sites = n
    U.blocks = []
    for n_up in range(n + 1):
        H, states = xxz_defect_sector_hamiltonian(n, J, DELTA, 0.0, n_up, defect_site=n // 2)
        for a, st in enumerate(states):
            bits = site_bits(int(st), n)
            H[a, a] += sum(v * (0.5 if bits[j] == 0 else -0.5) for j, v in h.items())
        E, V = eigh(H)
        U.blocks.append((np.asarray(states, dtype=np.int64), V, np.exp(-1j * E * TAU)))
    return U


def make_qrc(n, enc, h):
    from qrc_xxz.reservoir import ExactResetQRC
    q = ExactResetQRC(n_sites=n, Delta=DELTA, lam=0.0, tau=TAU, theta=THETA, encoded_sites=enc,
                      defect_site=n // 2, encode_axis="x", readout=("x", "y", "z", "zz"))
    q.U = make_propagator(n, h)
    return q


def simulate(name, cond, lam, u):
    L = LAYOUTS[name]
    q = make_qrc(L["n"], L["sites"], fields(name, cond, lam))
    return q.transform_sequence(np.repeat(u[:, None], len(L["sites"]), axis=1))


def run_job(job):
    from qrc_xxz.tasks import iid_uniform_input
    name, cond, lam, seed = job
    assert seed in seeds_of(name)
    u = iid_uniform_input(T, seed=seed)
    t0 = time.time()
    F = simulate(name, cond, lam, u)
    assert F.shape == (T, 4 * LAYOUTS[name]["n"] - 1) and np.all(np.isfinite(F))
    tmp = FEAT / ("tmp_" + fname(name, cond, lam, seed))  # written under another name, then renamed:
    np.savez_compressed(tmp, F=F, u=u)                     # an interrupted run leaves no truncated job file
    os.replace(tmp, FEAT / fname(name, cond, lam, seed))
    return dict(layout=name, cond=cond, lam=lam, seed=seed, secs=time.time() - t0)


# ---------------------------------------------------------------- self-test and benchmark
def _dense_ops(n):
    sx = np.array([[0, 1], [1, 0]], dtype=complex) / 2
    sy = np.array([[0, -1j], [1j, 0]]) / 2
    sz = np.array([[1, 0], [0, -1]], dtype=complex) / 2

    def op(o, j):
        out = np.ones((1, 1), dtype=complex)
        for i in range(n):
            out = np.kron(out, o if i == j else np.eye(2))
        return out
    return [op(sx, j) for j in range(n)], [op(sy, j) for j in range(n)], [op(sz, j) for j in range(n)]


def _dense_U(n, h):
    from scipy.linalg import expm
    X, Y, Z = _dense_ops(n)
    H = sum(J * (X[j] @ X[j + 1] + Y[j] @ Y[j + 1]) + J * DELTA * Z[j] @ Z[j + 1] for j in range(n - 1))
    H = H + sum(v * Z[j] for j, v in h.items())
    return expm(-1j * H * TAU), (X, Y, Z)


def _dense_features(n, enc, h, u):
    """Independent density-matrix simulation (dense expm, explicit partial trace) of the reset reservoir."""
    from qrc_xxz.operators import single_qubit_rotation
    U, (X, Y, Z) = _dense_U(n, h)
    obs = [2 * o for o in X] + [2 * o for o in Y] + [2 * o for o in Z] + [4 * Z[j] @ Z[j + 1] for j in range(n - 1)]
    plus_i = np.array([1, 1j]) / np.sqrt(2)
    rho = np.ones((1, 1), dtype=complex)
    for _ in range(n):
        rho = np.kron(rho, np.outer(plus_i, plus_i.conj()))
    out = np.zeros((len(u), len(obs)))
    for t, ut in enumerate(u):
        phi = single_qubit_rotation("x", THETA * ut) @ plus_i
        P = np.outer(phi, phi.conj())
        for s in enc:  # reset site s: trace it out and re-prepare it in |phi>
            r = rho.reshape([2] * (2 * n))
            r = np.trace(r, axis1=s, axis2=n + s)                    # (n-1) + (n-1) axes
            r = np.multiply.outer(r, P)                              # new axes at the end: ket, bra of s
            r = np.moveaxis(r, [2 * n - 2, 2 * n - 1], [s, n + s])
            rho = r.reshape(2 ** n, 2 ** n)
        rho = U @ rho @ U.conj().T
        out[t] = [np.trace(rho @ o).real for o in obs]
    return out


def selftest():
    from qrc_xxz.reservoir import ExactResetQRC
    from qrc_xxz.tasks import iid_uniform_input
    # 0. layout table
    old = lambda s: [j for j in range(1, 10) if j != 5 and j not in s and j - 1 in s and j + 1 in s]  # noqa: E731
    for name, s in N11.items():
        assert LAYOUTS[name]["replicas"] == old(set(s)), name
    assert {n: LAYOUTS[n]["decoy"] for n in N11} == dict(H08=7, H15=8, F2=2, G3=3, H01=7, F6=3)
    assert (len(REP9), len(NON9), len(REP7), len(NON7), len(XFAM)) == (11, 5, 2, 2, 3)
    assert all(LAYOUTS[n]["matched"] for n in N11) and len(DEC9) == 6 and len(DEC9_FAR) == 5
    for n in N11:  # background conditions: bgsame = every non-input site, bgsingle = all of them but the replicas
        non_input = set(range(11)) - set(N11[n])
        assert set(fields(n, "bgsame", LAM)) == non_input
        assert set(fields(n, "bgsingle", LAM)) == non_input - set(LAYOUTS[n]["replicas"])
        assert set(fields(n, "bulkall", LAM)) == non_input - set(LAYOUTS[n]["replicas"]) - {5}
        assert set(fields(n, "same", LAM)) | set(fields(n, "bulkall", LAM)) == non_input
    # independent enumeration of the N=9 and N=7 families (no shared helper)
    for n, ks, want in ((9, (4, 5), (16, 3)), (7, (3, 4), (4, 0))):
        c, fam_c, fam_x, seen = n // 2, set(), set(), set()
        for k in ks:
            for s in itertools.combinations(range(n), k):
                mir = tuple(sorted(n - 1 - i for i in s))
                if c in s or mir == s or mir in seen:
                    continue
                seen.add(s)
                nsw = sum(1 for j in range(1, n - 1) if j not in s and j - 1 in s and j + 1 in s)
                if c - 1 in s and c + 1 in s:
                    fam_c.add(s)
                elif nsw == 2 and n == 9:
                    fam_x.add(s)
        assert (len(fam_c), len(fam_x)) == want
        assert fam_c == {L["sites"] for L in LAYOUTS.values() if L["n"] == n and L["family"] == "C"}
        assert fam_x == {L["sites"] for L in LAYOUTS.values() if L["n"] == n and L["family"] == "X"}
    for L in LAYOUTS.values():
        s = set(L["sites"])
        assert L["p"] not in s and not s & set(L["replicas"]) and L["decoy"] not in s | set(L["replicas"]) | {L["p"]}
        assert tuple(sorted(L["n"] - 1 - i for i in s)) != tuple(sorted(s)), "mirror symmetric"
        assert (L["family"] == "X") != (L["p"] in sandwiched(L["n"], s) and L["p"] == L["centre"])
    print("layout table checks passed")
    # 1. single field on the centre site reproduces ExactResetQRC(lam) (40 steps, throwaway seed 1000)
    u = iid_uniform_input(40, seed=1000)
    for name in ("N7_0245", "N9_01357", "H15"):
        L = LAYOUTS[name]
        seq = np.repeat(u[:, None], len(L["sites"]), axis=1)
        a = make_qrc(L["n"], L["sites"], fields(name, "single", LAM)).transform_sequence(seq)
        b = ExactResetQRC(n_sites=L["n"], Delta=DELTA, lam=LAM, tau=TAU, theta=THETA, encoded_sites=L["sites"],
                          defect_site=L["centre"], encode_axis="x",
                          readout=("x", "y", "z", "zz")).transform_sequence(seq)
        err = float(np.abs(a - b).max())
        print(f"single field vs ExactResetQRC  {name}: max|diff| = {err:.2e}")
        assert err < 1e-10
    # 2. multi-site field propagator against a dense exp(-iH tau)
    rng = np.random.default_rng(1000)
    for name, cond in (("N7_0245", "opp"), ("N9_01357", "same"), ("N9_02356", "decoy"), ("N9X_0257", "opp"),
                       ("H08", "decoy"), ("G3", "bulkall"), ("H15", "bgsingle"), ("H08", "bgsame")):
        n, h = LAYOUTS[name]["n"], fields(name, cond, LAM)
        psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        psi /= np.linalg.norm(psi)
        err = float(np.abs(_dense_U(n, h)[0] @ psi - make_propagator(n, h) @ psi).max())
        print(f"propagator vs dense expm       {name} {cond} {h}: max|diff| = {err:.2e}")
        assert err < 1e-10
    # 3. end-to-end features against an independent density-matrix simulation (30 steps)
    u = iid_uniform_input(30, seed=1001)
    for name, cond in (("N7_024", "same"), ("N7_0245", "decoy"), ("N9_01357", "opp"), ("N9X_02368", "same")):
        L = LAYOUTS[name]
        a = simulate(name, cond, LAM, u)
        b = _dense_features(L["n"], L["sites"], fields(name, cond, LAM), u)
        err = float(np.abs(a - b).max())
        wrong = float(np.abs(a - _dense_features(L["n"], L["sites"], fields(name, "single", LAM), u)).max())
        print(f"features vs density matrix     {name} {cond}: max|diff| = {err:.2e}  (wrong field: {wrong:.1e})")
        assert err < 1e-9 and wrong > 1e-4
    # 4. capacity estimator runs on a matrix of the N=9 and N=7 feature widths (random numbers, no simulation)
    for n in (7, 9):
        r = np.random.default_rng(1002)
        uu = r.uniform(-1, 1, 400)
        c = m.capacities(r.normal(size=(400, 4 * n - 1)), uu, 1)["xfit"]["IPC2"]
        assert np.isfinite(c)
    print("selftest passed")


def benchmark(steps=200):
    """Wall time per full job, extrapolated from a short run on throwaway seed 1000 (nothing is saved)."""
    from qrc_xxz.tasks import iid_uniform_input
    u = iid_uniform_input(steps, seed=1000)
    for name, st in (("N7_024", steps), ("N7_0245", steps), ("N9_0135", steps), ("N9_01357", steps), ("H08", 40)):
        t0 = time.time()
        simulate(name, "same", LAM, u[:st])
        dt = time.time() - t0
        print(f"{name}: {dt:.1f}s for {st} steps -> about {dt * T / st:.0f}s per job (T={T})")


# ---------------------------------------------------------------- analysis
_cache, _rank = {}, {}


def ipc2(name, cond, lam, seed):
    key = (name, cond, lam, seed)
    if key not in _cache:
        p = existing(name, cond, lam, seed)
        if p is None:
            raise FileNotFoundError(fname(name, cond, lam, seed))
        f = np.load(p)
        F, u = f["F"], f["u"]
        assert F.shape == (T, 4 * LAYOUTS[name]["n"] - 1) and np.all(np.isfinite(F)), p
        Fs = (F - F.mean(0)) / (F.std(0) + 1e-12)
        sv = np.linalg.svd(Fs[m.WASHOUT:] / np.sqrt(len(Fs) - m.WASHOUT), compute_uv=False)
        _rank[key] = int(np.sum(sv > 1e-8))
        _cache[key] = (float(m.capacities(F, u, 1)["xfit"]["IPC2"]), u)
    return _cache[key]


def most(x):
    """Seed-sign criterion: x > 0 in every seed, or in all but one seed when there are eight seeds."""
    x = np.asarray(x)
    return bool(np.sum(x > 0) >= len(x) - (1 if len(x) >= 8 else 0))


def d(name, cond, lam):
    """dIPC2 against the same layout and seed without field, one value per seed."""
    out = []
    for s in seeds_of(name):
        c, u = ipc2(name, cond, lam, s)
        c0, u0 = ipc2(name, "zero", 0.0, s)
        assert np.array_equal(u, u0)
        out.append(c - c0)
    return np.array(out)


def grade(ok):
    """ok: {layout: bool}.  'pass' if all hold; 'pass_but_one' if exactly one of at least six fails."""
    bad = [k for k, v in ok.items() if not v]
    g = "pass" if not bad else ("pass_but_one" if len(bad) == 1 and len(ok) >= 6 else "fail")
    return dict(grade=g, n=len(ok), failing=bad)


def pair_claims(names, R, mean):
    """Field-difference claims for a set of replica layouts (thresholds in the pre-registration)."""
    s, sa, op, rp = "single@0.1", "same@0.1", "opp@0.1", "rep@0.1"
    out = dict(
        gain={n: mean[n][s] >= 0.15 for n in names},
        cancel={n: mean[n][sa] <= 0.30 * mean[n][s] and most(R[n][s] - R[n][sa]) for n in names},
        sign={n: float(np.mean(R[n][op] - R[n][sa])) >= 0.20 and most(R[n][op] - R[n][sa]) for n in names},
        rep={n: 0.5 * mean[n][s] <= mean[n][rp] <= 1.5 * mean[n][s] and mean[n][s] > 0 for n in names})
    one = [n for n in names if len(LAYOUTS[n]["replicas"]) == 1]
    out["difference"] = {n: abs(mean[n][s] - mean[n]["opp@0.05"]) <= max(0.20 * mean[n][s], 0.05)
                         and abs(mean[n][s] - mean[n]["opp@0.05"]) < abs(mean[n]["single@0.05"] - mean[n]["opp@0.05"])
                         for n in one}
    return out


def ratio(a, b):
    """a / b for the reported ratios; nan when the denominator is not positive."""
    return a / b if b > 0 else float("nan")


def retention(n, mean):
    return ratio(mean[n]["decoy@0.1"] - mean[n]["same@0.1"], mean[n]["single@0.1"] - mean[n]["same@0.1"])


def decoy_claim(names, R, mean):
    return {n: mean[n]["decoy@0.1"] - mean[n]["same@0.1"] >= 0.60 * (mean[n]["single@0.1"] - mean[n]["same@0.1"])
            and mean[n]["single@0.1"] - mean[n]["same@0.1"] > 0
            and most(R[n]["decoy@0.1"] - R[n]["same@0.1"]) for n in names}


def background_claim(names, R, mean):
    """Unequal minus equal pair fields on top of the off-pair background keeps at least half of single - same."""
    return {n: float(np.mean(R[n]["bgsingle@0.1"] - R[n]["bgsame@0.1"]))
            >= 0.50 * (mean[n]["single@0.1"] - mean[n]["same@0.1"])
            and mean[n]["single@0.1"] - mean[n]["same@0.1"] > 0
            and most(R[n]["bgsingle@0.1"] - R[n]["bgsame@0.1"]) for n in names}


def analyse():
    missing = [fname(*j) for j in jobs_all() if existing(*j) is None]
    if missing:
        raise SystemExit(f"{len(missing)} feature files missing, e.g. {missing[:3]}; no evaluation written")
    R = {n: {f"{c}@{lam:g}": d(n, c, lam) for c, lam in conditions(n) if c != "zero"} for n in LAYOUTS}
    mean = {n: {k: float(v.mean()) for k, v in R[n].items()} for n in R}
    base = {n: float(np.mean([ipc2(n, "zero", 0.0, s)[0] for s in seeds_of(n)])) for n in LAYOUTS}
    for n in LAYOUTS:
        L = LAYOUTS[n]
        print(f"{n:11s} tier {L['tier'] if L['tier'] is not None else '-'} base {base[n]:.2f}  " + "  ".join(f"{k} {v:+.3f}" for k, v in mean[n].items()))
    claims = {}
    # Part A, N=9 family C
    pc = pair_claims(REP9, R, mean)
    claims.update(A1=grade(pc["gain"]), A2=grade(pc["cancel"]), A3=grade(pc["sign"]), A4=grade(pc["rep"]),
                  A5=grade(pc["difference"]))
    g_r = np.array([mean[n]["single@0.1"] for n in REP9])
    g_n = np.array([mean[n]["single@0.1"] for n in NON9])
    diff = float(g_r.mean() - g_n.mean())
    se = float(np.sqrt(g_r.var(ddof=1) / len(g_r) + g_n.var(ddof=1) / len(g_n)))
    claims["A6"] = dict(grade="pass" if diff >= 0.20 and diff >= 3 * se else "fail", diff=diff, se_between=se,
                        mean_replica=float(g_r.mean()), mean_no_replica=float(g_n.mean()))
    claims["K9"] = grade({n: mean[n]["single@0.1"] <= 0.10 for n in NON9})
    dec9 = DEC9 + DEC9_FAR
    claims["D9"] = grade(decoy_claim(DEC9, R, mean))
    # family X (off-centre pair) and N=7
    px = pair_claims(XFAM, R, mean)
    claims.update(X1=grade(px["gain"]), X2=grade(px["cancel"]), X3=grade(px["sign"]))
    p7 = pair_claims(REP7, R, mean)
    claims.update(S1=grade(p7["gain"]), S2=grade(p7["cancel"]), S3=grade(p7["sign"]), S4=grade(p7["rep"]),
                  S5=grade({n: mean[n]["single@0.1"] <= 0.10 for n in NON7}))
    # Part B
    claims["B1"] = grade(decoy_claim(BFAM, R, mean))
    add = {n: mean[n]["decoy@0.1"] - mean[n]["single@0.1"] - mean[n]["bulkfree@0.1"] for n in BFAM}
    claims["B2"] = grade({n: abs(v) <= 0.10 for n, v in add.items()})
    claims["B3"] = grade({n: abs(mean[n]["bulkfree@0.1"]) <= 0.15
                          and float(np.mean(R[n]["rep@0.1"] - R[n]["bulkfree@0.1"])) >= 0.20 for n in BFAM})
    claims["B4"] = grade(background_claim(BFAM, R, mean))
    tiers = {}
    for lam in ("0.1", "0.3"):
        for t in (0, 1, 2):
            v = [mean[n][f"single@{lam}"] for n in REP9 + NON9 if LAYOUTS[n]["tier"] == t]
            tiers[f"N9_tier{t}@{lam}"] = dict(n=len(v), mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
    reported = dict(
        tier_means=tiers,
        same_over_single={n: ratio(mean[n]["same@0.1"], mean[n]["single@0.1"]) for n in REP9 + REP7 + XFAM + BFAM},
        same_over_single_0p3={n: ratio(mean[n]["same@0.3"], mean[n]["single@0.3"]) for n in REP9 + REP7},
        retention={n: retention(n, mean) for n in dec9 + BFAM + [k for k in REP7 if LAYOUTS[k]["decoy"] is not None]},
        retention_corrected={n: ratio(mean[n]["decoy@0.1"] - mean[n]["bulkfree@0.1"] - mean[n]["same@0.1"],
                                      mean[n]["single@0.1"] - mean[n]["same@0.1"]) for n in dec9 + BFAM},
        additivity_gap_decoy=add,
        additivity_gap_replica={n: mean[n]["same@0.1"] - mean[n]["single@0.1"] - mean[n]["rep@0.1"] for n in BFAM},
        bulkfree={n: mean[n]["bulkfree@0.1"] for n in dec9 + BFAM},
        bulkall={n: mean[n]["bulkall@0.1"] for n in BFAM},
        background_pair_difference={n: float(np.mean(R[n]["bgsingle@0.1"] - R[n]["bgsame@0.1"])) for n in BFAM},
        bgsingle_minus_bulkall={n: float(np.mean(R[n]["bgsingle@0.1"] - R[n]["bulkall@0.1"])) for n in BFAM},
        bgsame_minus_bulkall={n: float(np.mean(R[n]["bgsame@0.1"] - R[n]["bulkall@0.1"])) for n in BFAM},
        decoy_claim_far_decoy={n: bool(v) for n, v in decoy_claim(DEC9_FAR, R, mean).items()},
        min_feature_rank={n: min(v for k, v in _rank.items() if k[0] == n) for n in LAYOUTS},
        rank_deficient_files=[fname(*k) for k, v in _rank.items() if v < 4 * LAYOUTS[k[0]]["n"] - 1],
        centre_field_family_X={n: mean[n]["centre@0.1"] for n in XFAM},
        single0p1_minus_opp0p05={n: mean[n]["single@0.1"] - mean[n]["opp@0.05"]
                                 for n in REP9 + REP7 + XFAM if len(LAYOUTS[n]["replicas"]) == 1})
    print(json.dumps(dict(claims=claims), indent=1))
    table = {n: {k: (list(v) if isinstance(v, tuple) else v) for k, v in L.items()} for n, L in LAYOUTS.items()}
    (OUT / "evaluation.json").write_text(json.dumps(dict(
        layouts=table, baseline_ipc2=base, per_seed={n: {k: v.tolist() for k, v in R[n].items()} for n in R},
        means=mean, claims=claims, reported=reported), indent=1, default=float))


def list_design():
    print(f"{'layout':11s} {'part':4s} {'N':>2s} {'inputs':16s} {'p':>2s} {'replicas':9s} tier block decoy conditions")
    for n, L in LAYOUTS.items():
        cs = " ".join(f"{c}({lam:g})" if c != "zero" else "zero" for c, lam in conditions(n))
        print(f"{n:11s} {L['part']:4s} {L['n']:2d} {str(L['sites']):16s} {L['p']:2d} {str(L['replicas']):9s} "
              f"{str(L['tier']) if L['tier'] is not None else '-':>4s} {str(L['block'])[0] if L['family'] != 'X' else '-':>5s} {str(L['decoy']) + ('' if L['matched'] or L['decoy'] is None else '*'):>5s} {cs}")
    js = jobs_all()
    todo = [j for j in js if existing(*j) is None]
    print("(* decoy is not the mirror image of the replica: reported, not part of claim D9)")
    print(f"\nseeds: Part A {SEEDS_A[0]}-{SEEDS_A[-1]}, Part B {SEEDS_B[0]}-{SEEDS_B[-1]}")
    for part in ("A9", "AX", "A7", "B"):
        a = [j for j in js if LAYOUTS[j[0]]["part"] == part]
        b = [j for j in todo if LAYOUTS[j[0]]["part"] == part]
        print(f"part {part}: {len(a)} feature files needed, {len(a) - len(b)} already present, {len(b)} to run")
    print(f"total to run: {len(todo)}")
    return todo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.list:
        list_design()
    elif a.benchmark:
        benchmark()
    elif a.analyse:
        analyse()
    else:
        FEAT.mkdir(parents=True, exist_ok=True)
        js = [j for j in jobs_all() if existing(*j) is None]
        print(f"{len(js)} jobs to run", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(run_job, js), 1):
                print(f"  {i}/{len(js)} {r['layout']} {r['cond']} lam={r['lam']:g} s={r['seed']} "
                      f"{r['secs']:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
