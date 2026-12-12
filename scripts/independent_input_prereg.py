"""Pre-registered scope test: do the near-duplicate structure and the weak-field IPC2 gain survive when the
input sites receive different input streams?
(pre-registration: results/independent_input_prereg/PREREGISTRATION.md)

Every earlier study injected the same scalar input on all input sites.  Here the columns of the (T, K) input
matrix differ.  The simulator is unchanged: ExactResetQRC.transform_sequence already takes one column per
input site (in ascending site order); earlier scripts passed K copies of one stream.

Input arms (per layout; c = iid_uniform_input(T, seed) is the stream of every earlier study):
  rho<x>   u^(k) = sqrt(rho) c + sqrt(1 - rho) v^(k), v^(k) i.i.d. uniform private streams; rho1 is the old model
  POS      stream A (= c) on the flanks of the fielded site p and of its partner r, stream B on the other input
  NEG      stream A on the flanks of r, stream B on the flanks of p and on the other input
  SPL      shared-flank layouts: A on the private flank of r and beyond it, B elsewhere (reported only)
  CTL      no-partner controls: B on the flanks of p, A elsewhere
Conditions: zero, single (+0.1 on p), same (+0.1 on p and r).

Capacity: sum of the cross-validated capacities of all degree-2 orthonormal Legendre products of the
independent sources of the arm over delays 1-8 (reduces to the earlier IPC2 at rho = 1).

Two-stage protocol:
  --stage1   zero-field jobs of every cell, gate checks on the zero files and on the reused N = 11 files,
             index u, baselines and floors per cell, stage-1 claims, budget rule -> predictions.json.
  --stage2   field jobs listed in predictions.json.  Refuses to start unless predictions.json is committed
             and scripts/, src/ are unchanged.
  --analyse  gains, claims, decision rules -> evaluation.json.  Refuses while a job file is missing; run once.
  --selftest layout table, streams, target basis, estimator, per-site inputs against an independent dense
             density-matrix simulation, rho = 1 reproduction of existing feature files, decision rules.
  --list     cells, job counts and compute estimate.

Scratch mode: with the environment variable INDEP_INPUT_OUT set, all output goes to that directory and the
git guards are skipped.  With INDEP_INPUT_FAKE=1 (scratch mode only) the new simulations are replaced by
random numbers so that the stages can be exercised end to end without producing any real result.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"  # one core per worker; must be set before numpy is imported

import numpy as np  # noqa: E402

sys.path.insert(0, "scripts")
import mechanism_prereg as mp  # noqa: E402  (index code, git helpers; imports the model code)

rs, m = mp.rs, mp.m
T, LAM, SEEDS, W0 = mp.T, mp.LAM, mp.SEEDS, mp.W0
KMAX, ALPHA = m.MAX_DELAY, m.ALPHA
REPO_OUT = Path("results/independent_input_prereg")
SCRATCH = "INDEP_INPUT_OUT" in os.environ
OUT = Path(os.environ["INDEP_INPUT_OUT"]) if SCRATCH else REPO_OUT
FAKE = os.environ.get("INDEP_INPUT_FAKE") == "1"
FEAT = OUT / "features"
PRED = OUT / "predictions.json"
EVAL = OUT / "evaluation.json"
RS_EVAL = Path("results/replication_specificity/evaluation.json")
GUARDED = ["scripts", "src", str(REPO_OUT / "PREREGISTRATION.md"), str(RS_EVAL)]
HASHED = ["scripts/independent_input_prereg.py", "scripts/mechanism_prereg.py",
          "scripts/replication_specificity.py", "scripts/n11_replica2.py", str(RS_EVAL)]

# ---------------------------------------------------------------- fixed constants of the pre-registration
RHOS9 = (1.0, 0.999, 0.99, 0.9, 0.5, 0.0)
RHOS11_NEW = (0.99, 0.0)                    # rho = 1 at N = 11 is read from existing files
SAME_RHOS9 = (1.0, 0.999, 0.99)
SAME_RHOS11 = (0.99,)
V_SEED, FLOOR_SEED, NOISE_SEED, B_SEED = 20261213, 20261214, 20261215, 20261216
PARTNER_MAX = 0.05                          # partner if u <= 0.05 (calibrated at rho = 1 only)
GAIN_MIN = 0.15                             # "gain" class
NULL_MAX = 0.05                             # |G| of a collapsed or control cell
RET_MAX = 0.15                              # per-layout retention bound in P1 / P2
RELRET_MAX, RELRET_ROBUST = 0.25, 0.50
CONTRAST_MAX = 0.03                         # mean G(partner) - mean G(control)
POS_RET_MIN, POS_NEG_MIN = 0.30, 0.25       # B2, B3
U_GONE, U_GONE_HALF, U_NEG_MIN = 0.50, 0.30, 0.30
I4_BAND = (0.6, 1.6)
NOISE_DRAWS, NOISE_MARGIN, NOISE_MIN_LAYOUTS = 4, 0.10, 7
P0_TOL, P0_GAIN_TOL, P0_PREFIX_TOL, PREFIX_STEPS = 1e-12, 1e-10, 1e-9, 25
BUDGET_S, PLAN_WORKERS, CONTENTION = 4.0 * 3600, 4, 1.3
EST = {(9, 4): 30.6, (9, 5): 16.1, (11, 5): 211.0}   # seconds per job under 4 workers; (N, inputs)
N11_DIRS = [Path(p) for p in ("results/replication_specificity/features", "results/n11_field_control2/features",
                              "results/n11_replica2/features", "results/n11_followup/features",
                              "results/n11_lam_scan/features")]

# name: (N, input sites, fielded site p, partner r or None, flank class)
_T = {
    "N9_0135": (9, (0, 1, 3, 5), 4, 2, "shared"), "N9_0357": (9, (0, 3, 5, 7), 4, 6, "shared"),
    "N9_01356": (9, (0, 1, 3, 5, 6), 4, 2, "shared"), "N9_01358": (9, (0, 1, 3, 5, 8), 4, 2, "shared"),
    "N9_12357": (9, (1, 2, 3, 5, 7), 4, 6, "shared"),
    "N9_02356": (9, (0, 2, 3, 5, 6), 4, 1, "disjoint"), "N9X_01368": (9, (0, 1, 3, 6, 8), 2, 7, "disjoint"),
    "N9X_0257": (9, (0, 2, 5, 7), 6, 1, "disjoint"), "N9X_02368": (9, (0, 2, 3, 6, 8), 1, 7, "disjoint"),
    "N9_0356": (9, (0, 3, 5, 6), 4, None, None), "N9_1235": (9, (1, 2, 3, 5), 4, None, None),
    "N9_01235": (9, (0, 1, 2, 3, 5), 4, None, None), "N9_03567": (9, (0, 3, 5, 6, 7), 4, None, None),
    "N9_12356": (9, (1, 2, 3, 5, 6), 4, None, None),
    "H15": (11, (1, 3, 4, 6, 9), 5, 2, "disjoint"), "H01": (11, (0, 1, 2, 4, 6), 5, 3, "shared"),
    "H12": (11, (0, 4, 6, 7, 8), 5, None, None),
}
LAY = {k: dict(name=k, n=v[0], sites=v[1], p=v[2], r=v[3], flank=v[4], K=len(v[1]),
               non=[j for j in range(v[0]) if j not in v[1]]) for k, v in _T.items()}
PART9 = [k for k, L in LAY.items() if L["n"] == 9 and L["r"] is not None]
CTRL9 = [k for k, L in LAY.items() if L["n"] == 9 and L["r"] is None]
PART11, CTRL11 = ["H15", "H01"], ["H12"]
SEL_MIN_GAIN = 0.60                         # selection rule of the N = 9 partner layouts (8-seed published mean)


def arm_of(rho):
    return f"rho{rho:g}"


def rho_of(arm):
    return float(arm[3:]) if arm.startswith("rho") else None


def block_arms(name):
    """Block-design arms of a layout: {arm: {input site: 'A' or 'B'}}."""
    L = LAY[name]
    p, r, s = L["p"], L["r"], L["sites"]
    fp = {p - 1, p + 1}
    if r is None:
        return {"CTL": {j: ("B" if j in fp else "A") for j in s}} if L["n"] == 9 and L["K"] == 5 else {}
    fr = {r - 1, r + 1}
    if L["flank"] == "disjoint":
        out = {"NEG": {j: ("A" if j in fr else "B") for j in s}}
        if set(s) - fp - fr:                # without a further input, POS is the rho = 1 model
            out["POS"] = {j: ("A" if j in fp | fr else "B") for j in s}
        return out if name != "H01" else {}
    if L["n"] != 9:
        return {}
    d = 1 if r > p else -1
    return {"SPL": {j: ("A" if (j - r) * d >= 1 else "B") for j in s}}


def cells():
    """All (layout, arm) cells; rho1 at N = 11 is a reused cell (no job)."""
    out = []
    for name, L in LAY.items():
        rhos = RHOS9 if L["n"] == 9 else (1.0,) + RHOS11_NEW
        out += [(name, arm_of(x)) for x in rhos]
        if name in PART9 + CTRL9 + ["H15"]:
            out += [(name, a) for a in block_arms(name)]
    return out


CELLS = cells()


def reused(name, arm):
    return LAY[name]["n"] == 11 and arm == "rho1"


def conds_of(name, arm):
    cs = ["zero", "single"]
    x = rho_of(arm)
    if LAY[name]["r"] is not None and x is not None and (
            x in (SAME_RHOS9 if LAY[name]["n"] == 9 else (1.0,) + SAME_RHOS11)):
        cs.append("same")
    return cs


_ARM11 = ["rho0", "NEG", "POS", "rho0.99"]


def _order(j):
    name, arm, cond, seed = j
    return (LAY[name]["n"], _ARM11.index(arm) if LAY[name]["n"] == 11 else 0, seed)


def jobs_of(conds):
    js = [(n, a, c, s) for n, a in CELLS if not reused(n, a) for c in conds_of(n, a) if c in conds for s in SEEDS]
    return sorted(js, key=_order)


def drop_units():
    """Budget rule: stage-2 blocks in the order in which they are dropped (none of them is primary)."""
    return [("N11 same at rho 0.99", [(n, "rho0.99", "same") for n in PART11]),
            ("N9 shared-flank split arm, single", [(n, "SPL", "single") for n in PART9 if LAY[n]["flank"] == "shared"]),
            ("H01 single at rho 0.99", [("H01", "rho0.99", "single")]),
            ("H12 single at rho 0.99", [("H12", "rho0.99", "single")])]


def fname(name, arm, cond, seed):
    return f"{name}_{arm}_{cond}_s{seed}.npz"


def fields(name, cond):
    L = LAY[name]
    if cond == "zero":
        return {}
    if cond == "single":
        return {L["p"]: LAM}
    if cond == "same":
        return {L["p"]: LAM, L["r"]: LAM}
    raise ValueError(cond)


# ---------------------------------------------------------------- inputs and sources
def common(seed):
    from qrc_xxz.tasks import iid_uniform_input
    return iid_uniform_input(T, seed=seed)


def inputs(name, arm, seed):
    """(U, S, labels): input matrix (T, K) in ascending site order, independent uniform sources (T, m) of the
    arm, and one label per source ('c', 'v<k>', 'A', 'B')."""
    L = LAY[name]
    K, c = L["K"], common(seed)
    x = rho_of(arm)
    if x is not None:
        V = np.random.default_rng([V_SEED, seed]).uniform(-1, 1, size=(T, K))
        U = np.sqrt(x) * c[:, None] + np.sqrt(1 - x) * V
        src, lab = [], []
        if x > 0:
            src.append(c[:, None])
            lab.append("c")
        if x < 1:
            src.append(V)
            lab += [f"v{k}" for k in range(K)]
        return U, np.concatenate(src, 1), lab
    asg = block_arms(name)[arm]
    B = np.random.default_rng([B_SEED, seed]).uniform(-1, 1, size=T)
    S = np.stack([c, B], 1)
    return S[:, ["AB".index(asg[j]) for j in L["sites"]]], S, ["A", "B"]


def component(a, b):
    if a[0] == "v" and b[0] == "v":
        return "vs" if a == b else "vx"
    return "".join(sorted(a[0] + b[0]))


# ---------------------------------------------------------------- capacity
def targets(S, labels=None):
    """Degree-2 orthonormal Legendre products of the sources over delays 1..KMAX: Y (T, M) and, per target,
    its component."""
    labels = labels or [f"v{i}" for i in range(S.shape[1])]
    var = [(i, d) for i in range(S.shape[1]) for d in range(1, KMAX + 1)]
    D = {v: np.roll(S[:, v[0]], v[1]) for v in var}
    Y, comp = [], []
    for a, b in itertools.combinations_with_replacement(var, 2):
        Y.append(np.sqrt(5) * 0.5 * (3 * D[a] ** 2 - 1) if a == b else 3 * D[a] * D[b])
        comp.append(component(labels[a[0]], labels[b[0]]))
    return np.array(Y).T, comp


def targets1(S):
    return np.array([np.sqrt(3) * np.roll(S[:, i], d) for i in range(S.shape[1]) for d in range(1, KMAX + 1)]).T


def caps(F, Y):
    """The xfit estimator of n11_replica2.capacities, vectorised over targets: rows W0 onward, 70/30 split and
    its reverse, train-standardised features, ridge with unpenalised intercept, clip to [0, 1], average."""
    F, Y = F[W0:], Y[W0:]
    n = len(F)
    ntr = int(0.7 * n)
    out = []
    for tr, te in ((np.arange(ntr), np.arange(ntr, n)), (np.arange(n - ntr, n), np.arange(0, n - ntr))):
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-12
        Ftr, Fte = (F[tr] - mu) / sd, (F[te] - mu) / sd
        ym = Y[tr].mean(0)
        W = np.linalg.solve(Ftr.T @ Ftr + ALPHA * np.eye(F.shape[1]), Ftr.T @ (Y[tr] - ym))
        c = 1 - np.mean((Y[te] - (Fte @ W + ym)) ** 2, 0) / np.var(Y[te], 0)
        out.append(np.clip(c, 0.0, 1.0))
    return 0.5 * (out[0] + out[1])


def caps_insample(F, Y):
    """In-sample ridge capacities on rows W0 onward (no split, no clipping)."""
    F, Y = F[W0:], Y[W0:]
    Fz = (F - F.mean(0)) / (F.std(0) + 1e-12)
    Yc = Y - Y.mean(0)
    W = np.linalg.solve(Fz.T @ Fz + ALPHA * np.eye(F.shape[1]), Fz.T @ Yc)
    return 1 - ((Yc - Fz @ W) ** 2).mean(0) / Yc.var(0)


def score(F, S, labels, seed):
    Y, comp = targets(S, labels)
    cp = caps(F, Y)
    out = dict(M=len(comp), tot=float(cp.sum()), deg1=float(caps(F, targets1(S)).sum()),
               n_above_0p05=int((cp > 0.05).sum()),
               comp={k: float(cp[[c == k for c in comp]].sum()) for k in sorted(set(comp))})
    Ys = targets(np.random.default_rng([FLOOR_SEED, seed]).uniform(-1, 1, size=S.shape))[0]
    out.update(floor=float(caps(F, Ys).sum()), ins=float(caps_insample(F, Y).sum()),
               ins_floor=float(caps_insample(F, Ys).sum()))
    return out


# ---------------------------------------------------------------- simulation
def simulate(name, cond, U):
    L = LAY[name]
    return rs.make_qrc(L["n"], L["sites"], fields(name, cond)).transform_sequence(U)


def dense_features_persite(n, enc, h, U):
    """Independent density-matrix simulation (dense expm, explicit partial trace) of the reset reservoir with
    one input value per input site: column k of U drives site enc[k]."""
    from qrc_xxz.operators import single_qubit_rotation
    Um, (X, Y, Z) = rs._dense_U(n, h)
    obs = [2 * o for o in X] + [2 * o for o in Y] + [2 * o for o in Z] + [4 * Z[j] @ Z[j + 1] for j in range(n - 1)]
    plus_i = np.array([1, 1j]) / np.sqrt(2)
    rho = np.ones((1, 1), dtype=complex)
    for _ in range(n):
        rho = np.kron(rho, np.outer(plus_i, plus_i.conj()))
    out = np.zeros((len(U), len(obs)))
    for t, ut in enumerate(U):
        for s, us in zip(enc, ut):
            phi = single_qubit_rotation("x", rs.THETA * us) @ plus_i
            r = rho.reshape([2] * (2 * n))
            r = np.trace(r, axis1=s, axis2=n + s)
            r = np.multiply.outer(r, np.outer(phi, phi.conj()))
            rho = np.moveaxis(r, [2 * n - 2, 2 * n - 1], [s, n + s]).reshape(2 ** n, 2 ** n)
        rho = Um @ rho @ Um.conj().T
        out[t] = [np.einsum("ij,ji->", rho, o).real for o in obs]
    return out


def fake_features(name, arm, cond, seed, S):
    """Random numbers with some duplicate and gain structure (scratch tests only; no physics).  The rho1 cells
    at N = 9 return the existing feature file, so that the gate is exercised."""
    L = LAY[name]
    n, p, r = L["n"], L["p"], L["r"]
    if arm == "rho1":
        return np.load(rs.FEAT / rs.fname(name, cond, 0.0 if cond == "zero" else LAM, seed))["F"]
    key = int(hashlib.sha256(f"{name}/{arm}".encode()).hexdigest()[:8], 16)
    g = lambda *k: np.random.default_rng([seed, key, *k])  # noqa: E731
    F = g(0).normal(size=(T, 4 * n - 1))
    F[:, 0] += 2.0 * 3 * np.roll(S[:, 0], 1) * np.roll(S[:, 0], 3)
    amp = {"rho0.999": 0.8, "POS": 0.8, "rho0.99": 0.35}.get(arm, 0.0)
    if r is not None and amp:
        F[:, mp.cols(n, p)] = F[:, mp.cols(n, r)] + (0.05 if amp > 0.5 else 0.15) * g(1).normal(size=(T, 3))
    if cond == "single" and amp and r is not None:
        F[:, p] += amp * 3 * np.roll(S[:, 0], 1) * np.roll(S[:, 0], 2)
    return F


def run_job(job):
    name, arm, cond, seed = job
    dst = FEAT / fname(*job)
    if dst.exists():
        return dict(job=job, secs=0.0, skipped=True)
    U, S, lab = inputs(name, arm, seed)
    t0 = time.time()
    F = fake_features(name, arm, cond, seed, S) if FAKE else simulate(name, cond, U)
    secs = time.time() - t0
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F))
    tmp = FEAT / ("tmp_" + fname(*job))       # written under another name, then renamed
    np.savez_compressed(tmp, F=F, U=U, secs=secs, fake=FAKE)
    os.replace(tmp, dst)
    return dict(job=job, secs=secs, skipped=False)


def log(msg):
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as fh:
        fh.write(msg + "\n")


def run_jobs(js, workers, tag):
    FEAT.mkdir(parents=True, exist_ok=True)
    todo = [j for j in js if not (FEAT / fname(*j)).exists()]
    log(f"{tag}: {len(js)} jobs, {len(js) - len(todo)} already present, {len(todo)} to run, {workers} workers"
        + (" [FAKE DATA]" if FAKE else ""))
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(run_job, todo), 1):
            log(f"  {i}/{len(todo)} {' '.join(map(str, r['job']))} {r['secs']:.0f}s (total {time.time() - t0:.0f}s)")
    return time.time() - t0


def old_path(name, cond, seed):
    """Existing rho = 1 feature file of an N = 11 layout (same input for all sites)."""
    cands = [d / f"{name}_{cond}_lam{0 if cond == 'zero' else LAM:g}_s{seed}.npz" for d in N11_DIRS]
    if cond in ("zero", "single"):
        cands += [d / f"{name}_lam{0 if cond == 'zero' else LAM:g}_s{seed}.npz" for d in N11_DIRS]
    for q in cands:
        if q.exists():
            return q
    raise SystemExit(f"no existing file for {name} {cond} seed {seed}")


def load(name, arm, cond, seed):
    """(F, S, labels) of a job; the stored input is checked against the regenerated streams."""
    U, S, lab = inputs(name, arm, seed)
    if reused(name, arm):
        d = np.load(old_path(name, cond, seed))
        assert np.array_equal(d["u"], S[:, 0]), (name, cond, seed)
    else:
        d = np.load(FEAT / fname(name, arm, cond, seed))
        assert np.array_equal(d["U"], U) and bool(d["fake"]) == FAKE, fname(name, arm, cond, seed)
    F = d["F"]
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F))
    return F, S, lab


def score_job(job):
    name, arm, cond, seed = job
    L = LAY[name]
    F, S, lab = load(*job)
    um = mp.u_matrix(F, L["n"], L["non"])
    return job, dict(score(F, S, lab, seed), u={str(t): um[(L["p"], t)] for t in L["non"] if t != L["p"]})


def score_all(js, workers):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(score_job, js, chunksize=4))


# ---------------------------------------------------------------- gate P0
def p0_file(job):
    """max |difference| between a rho1 file of this study (N = 9) and the replication_specificity file."""
    name, arm, cond, seed = job
    old = np.load(rs.FEAT / rs.fname(name, cond, 0.0 if cond == "zero" else LAM, seed))
    new = np.load(FEAT / fname(*job))
    return float(np.abs(new["F"] - old["F"]).max()), bool(np.array_equal(new["U"][:, 0], old["u"]))


def p0_prefix(arg):
    """Re-simulate the first steps of a reused N = 11 file through the code path of this study."""
    name, cond, seed = arg
    d = np.load(old_path(name, cond, seed))
    c = common(seed)
    F = simulate(name, cond, np.repeat(c[:PREFIX_STEPS, None], LAY[name]["K"], axis=1))
    return arg, float(np.abs(F - d["F"][:PREFIX_STEPS]).max()), bool(np.array_equal(d["u"], c))


def p0_prefixes(workers):
    args = [(n, c, s) for n in PART11 + CTRL11 for c in conds_of(n, "rho1") for s in SEEDS]
    if FAKE:
        args = args[::12]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(p0_prefix, args))
    return dict(files=len(res), max_diff=max(r[1] for r in res), input_equal=all(r[2] for r in res),
                ok=bool(max(r[1] for r in res) <= P0_PREFIX_TOL and all(r[2] for r in res)))


def p0_files(conds):
    js = [(n, "rho1", c, s) for n in PART9 + CTRL9 for c in conds_of(n, "rho1") if c in conds for s in SEEDS]
    res = [p0_file(j) for j in js]
    return dict(files=len(res), max_diff=max(r[0] for r in res), input_equal=all(r[1] for r in res),
                ok=bool(max(r[0] for r in res) <= P0_TOL and all(r[1] for r in res)))


# ---------------------------------------------------------------- claims
def grade(units, allow=True):
    """'pass' if all units hold; 'pass but one' if exactly one of at least six fails (and allow); else 'fail'."""
    units = [bool(x) for x in units]
    bad = len(units) - sum(units)
    if not units:
        return "no units"
    return "pass" if bad == 0 else ("pass but one" if allow and bad == 1 and len(units) >= 6 else "fail")


def ok(g):
    return g in ("pass", "pass but one")


def model_increment(flank, rho):
    """Quadratic-response increment of u over its rho = 1 value (pilot-calibrated; see pre-registration)."""
    return 1 - rho ** 2 if flank == "disjoint" else 1 - ((1 + rho) / 2) ** 2


def cell_index(sc, name, arm, cond="zero"):
    """Seed-mean u(p|t), then the minimum over the other non-input sites t."""
    L = LAY[name]
    um = {t: float(np.mean([sc[(name, arm, cond, s)]["u"][str(t)] for s in SEEDS])) for t in L["non"] if t != L["p"]}
    t = min(um, key=lambda k: (um[k], k))
    return dict(u=um[t], partner_site=t, u_given_r=um.get(L["r"]), partner=bool(um[t] <= PARTNER_MAX))


def stage1_claims(C):
    """C[(layout, arm)] -> dict with u.  Stage-1 claims for N = 9 (headline) and N = 11."""
    u = lambda n, a: C[(n, a)]["u"]  # noqa: E731
    out = {}
    for tag, part, ctrl, allow in (("N9", PART9, CTRL9, True), ("N11", PART11, CTRL11, False)):
        r = {}
        if tag == "N9":
            r["I1"] = grade([u(n, "rho0") >= U_GONE and u(n, "rho0.5") >= U_GONE_HALF for n in part])
            r["I2"] = grade([u(n, "rho0.99") < u(n, "rho0.9") < u(n, "rho0.5") < u(n, "rho0")
                             and u(n, "rho0.999") >= u(n, "rho1") - 0.002 for n in part])
            r["I3"] = grade([all(u(n, arm_of(x)) <= PARTNER_MAX for x in (1.0, 0.999, 0.99))
                             and u(n, "rho0.9") > PARTNER_MAX for n in part])
            r["I4"] = grade([I4_BAND[0] <= (u(n, arm_of(x)) - u(n, "rho1")) / model_increment(LAY[n]["flank"], x)
                             <= I4_BAND[1] for n in part for x in (0.999, 0.99, 0.9)])
        else:
            r["I1"] = grade([u(n, "rho0") >= U_GONE for n in part], allow)
            r["I2"] = grade([u(n, "rho1") - 0.002 <= u(n, "rho0.99") < u(n, "rho0") for n in part], allow)
            r["I3"] = grade([u(n, arm_of(x)) <= PARTNER_MAX for n in part for x in (1.0, 0.99)], allow)
            r["I4"] = grade([I4_BAND[0] <= (u(n, "rho0.99") - u(n, "rho1")) / model_increment(LAY[n]["flank"], 0.99)
                             <= I4_BAND[1] for n in part], allow)
        r["I5"] = grade([c["u"] >= U_GONE for (n, a), c in C.items() if n in ctrl], allow)
        r["I6"] = grade([(c["u"] <= PARTNER_MAX) if a == "POS" else (c["u"] >= U_NEG_MIN)
                         for (n, a), c in C.items() if n in part and a in ("POS", "NEG")], allow)
        out[tag] = r
    return out


def verdict(g, n_rho0_gain, relret0, n_neg_gain, rho0_min, neg_min):
    """Decision table (first matching row).  g: grades of P0, I1, I6, B1, B2, B3, P1."""
    if not ok(g["P0"]):
        return dict(code="INVALID", text="gate P0 failed; nothing is reported as a result")
    if n_rho0_gain >= rho0_min or relret0 >= RELRET_ROBUST or n_neg_gain >= neg_min:
        return dict(code="ROBUST", text="the gain is not specific to identical inputs"
                    + ("; a near-duplicate is not necessary outside identical inputs" if ok(g["I1"]) and ok(g["I6"])
                       else ""))
    if not ok(g["B2"]):
        return dict(code="NOT_INTERPRETABLE", text="no gain in the positive-control arm: the measure is not shown "
                    "to be sensitive with a second stream present; no collapse is interpreted")
    core = ok(g["B1"]) and ok(g["B3"])
    if core and ok(g["P1"]):
        if ok(g["I1"]) and ok(g["I6"]):
            return dict(code="SPECIFIC", text="the gain and the near-duplicate both require that the pair be driven "
                        "by the same stream; both vanish with independent inputs")
        return dict(code="GAIN_SPECIFIC_INDEX_FAILS", text="the gain requires a shared drive of the pair, but the "
                    "index does not behave as predicted; no statement about near-duplicates")
    if core:
        return dict(code="BLOCK_ONLY", text="the block design shows dependence on the shared drive of the pair; "
                    "the collapse with fully independent inputs is not established by the thresholds")
    if ok(g["P1"]):
        return dict(code="COLLAPSE_NOT_ATTRIBUTED", text="the gain collapses with independent inputs, but the block "
                    "design does not attribute the collapse to the pair's drive")
    return dict(code="PARTIAL", text="no clean classification; numbers are reported without a scope claim")


def gains(sc, name, arm, cond="single"):
    """Per-seed and mean differences of a field condition against zero field, same seed and streams."""
    a = [sc[(name, arm, cond, s)] for s in SEEDS]
    z = [sc[(name, arm, "zero", s)] for s in SEEDS]
    G = [x["tot"] - y["tot"] for x, y in zip(a, z)]
    B = [y["tot"] - y["floor"] for y in z]
    Gi = [(x["ins"] - x["ins_floor"]) - (y["ins"] - y["ins_floor"]) for x, y in zip(a, z)]
    Bi = [y["ins"] - y["ins_floor"] for y in z]
    return dict(G=float(np.mean(G)), G_per_seed=G, B=float(np.mean(B)), base=float(np.mean([y["tot"] for y in z])),
                floor=float(np.mean([y["floor"] for y in z])), M=z[0]["M"],
                G_ins=float(np.mean(Gi)), B_ins=float(np.mean(Bi)), d_deg1=float(np.mean([x["deg1"] - y["deg1"]
                                                                                           for x, y in zip(a, z)])),
                d_comp={k: float(np.mean([x["comp"][k] - y["comp"][k] for x, y in zip(a, z)])) for k in z[0]["comp"]})


def noise_gain(arg):
    """Analysis-only control: the rho = 1 features plus i.i.d. Gaussian noise whose per-feature sd equals that
    of F_zero(rho) - F_zero(1) (rows W0 onward); gain on the 36 targets of the common stream."""
    name, arm, seed = arg
    F0, S, lab = load(name, "rho1", "zero", seed)
    F1 = load(name, "rho1", "single", seed)[0]
    sd = (load(name, arm, "zero", seed)[0] - F0)[W0:].std(0)
    Y = targets(S, lab)[0]
    g = []
    for k in range(NOISE_DRAWS):
        r = np.random.default_rng([NOISE_SEED, seed, k])
        g.append(caps(F1 + r.normal(size=F1.shape) * sd, Y).sum() - caps(F0 + r.normal(size=F0.shape) * sd, Y).sum())
    return arg, float(np.mean(g)), float(np.median(sd / (F0[W0:].std(0) + 1e-12)))


def stage2_claims(R, tag, key="G"):
    """Claims on the gain table R[(layout, arm)] for N = 9 or N = 11.  key = 'G' (primary estimator) or 'G_ins'."""
    part, ctrl, allow = (PART9, CTRL9, True) if tag == "N9" else (PART11, CTRL11, False)
    bkey = "B" if key == "G" else "B_ins"
    G = lambda n, a: R[(n, a)][key]  # noqa: E731
    have = lambda n, a: (n, a) in R  # noqa: E731
    ret = lambda n, a: G(n, a) / G(n, "rho1")  # noqa: E731
    relpool = lambda a: sum(G(n, a) for n in part) / sum(R[(n, a)][bkey] for n in part)  # noqa: E731
    out, num = {}, {}
    disj = [n for n in part if have(n, "NEG")]
    pos = [n for n in part if have(n, "POS")]
    out["B1"] = grade([G(n, "NEG") <= NULL_MAX for n in disj], allow)
    out["B2"] = grade([G(n, "POS") >= GAIN_MIN and ret(n, "POS") >= POS_RET_MIN for n in pos], allow)
    out["B3"] = grade([G(n, "POS") - G(n, "NEG") >= POS_NEG_MIN for n in pos], allow)
    for cl, arms in (("P1", ["rho0"]), ("P2", ["rho0.5", "rho0.9"])):
        arms = [a for a in arms if have(part[0], a)]
        if not arms:
            continue
        per, pooled = [], []
        for a in arms:
            per += [G(n, a) <= NULL_MAX and ret(n, a) <= RET_MAX for n in part]
            rr = relpool(a) / relpool("rho1")
            contrast = float(np.mean([G(n, a) for n in part]) - np.mean([G(n, a) for n in ctrl]))
            num[a] = dict(RelRet=rr, contrast=contrast, Rel_pool=relpool(a),
                          n_gain=sum(G(n, a) >= GAIN_MIN for n in part))
            pooled += [rr <= RELRET_MAX, contrast <= CONTRAST_MAX]
        out[cl] = "pass" if ok(grade(per, allow)) and all(pooled) else "fail"
        if ok(out[cl]) and grade(per, allow) == "pass but one":
            out[cl] = "pass but one"
    if have(part[0], "rho0.999"):
        out["P3a"] = grade([G(n, "rho0.999") >= GAIN_MIN and ret(n, "rho0.999") >= 0.40 for n in part], allow)
        out["P3b"] = grade([ret(n, "rho0.99") <= 0.50 and G(n, "rho1") > G(n, "rho0.999") > G(n, "rho0.99")
                            >= G(n, "rho0.9") - 0.03 for n in part], allow)
    else:
        out["P3b"] = grade([ret(n, "rho0.99") <= 0.50 for n in part], allow)
    out["P4"] = grade([abs(r[key]) <= NULL_MAX for (n, a), r in R.items() if n in ctrl], allow)
    num["n_neg_gain"] = sum(G(n, "NEG") >= GAIN_MIN for n in disj)
    num["rel_pool_rho1"] = relpool("rho1")
    return out, num


# ---------------------------------------------------------------- guards
def guard(extra=()):
    """Stop unless the scripts, the model code, the pre-registration, the reference file (and `extra`) are
    committed and unchanged."""
    if SCRATCH:
        print("SCRATCH MODE: git guards skipped; nothing here is a registered result", flush=True)
        return "scratch"
    files = GUARDED + [str(x) for x in extra]
    dirty = mp.git("status", "--porcelain", "--", *files).strip()
    if dirty:
        raise SystemExit("uncommitted changes in guarded files:\n" + dirty)
    for f in [str(REPO_OUT / "PREREGISTRATION.md"), *HASHED, *map(str, extra)]:
        if not mp.git("ls-files", "--", f).strip():
            raise SystemExit(f"{f} is not committed")
    return mp.git("rev-parse", "HEAD").strip()


def check_layouts():
    """The layout table against replication_specificity and the selection rule of the pre-registration."""
    ev = json.loads(RS_EVAL.read_text())
    for name, L in LAY.items():
        s, p, r = set(L["sites"]), L["p"], L["r"]
        assert p not in s and {p - 1, p + 1} <= s and len(s) == L["K"]
        if name in rs.LAYOUTS:
            R = rs.LAYOUTS[name]
            assert (R["n"], R["sites"], R["p"], R["replicas"]) == (L["n"], L["sites"], p, [] if r is None else [r])
            assert rs.fields(name, "single", LAM) == fields(name, "single")
        if r is not None:
            assert r not in s and {r - 1, r + 1} <= s
            assert L["flank"] == ("shared" if {p - 1, p + 1} & {r - 1, r + 1} else "disjoint"), name
    one = [k for k, v in rs.LAYOUTS.items() if v["n"] == 9 and len(v["replicas"]) == 1
           and ev["means"][k]["single@0.1"] >= SEL_MIN_GAIN]
    assert sorted(one) == sorted(PART9) and sorted(rs.NON9) == sorted(CTRL9), (one, rs.NON9)
    assert block_arms("N9_02356") == {"NEG": {0: "A", 2: "A", 3: "B", 5: "B", 6: "B"},
                                      "POS": {0: "A", 2: "A", 3: "A", 5: "A", 6: "B"}}
    assert block_arms("N9X_0257") == {"NEG": {0: "A", 2: "A", 5: "B", 7: "B"}}
    assert block_arms("N9_0135") == {"SPL": {0: "A", 1: "A", 3: "B", 5: "B"}}
    assert block_arms("N9_12357") == {"SPL": {1: "B", 2: "B", 3: "B", 5: "B", 7: "A"}}
    assert block_arms("N9_03567") == {"CTL": {0: "A", 3: "B", 5: "B", 6: "A", 7: "A"}}
    assert block_arms("H15") == {"NEG": {1: "A", 3: "A", 4: "B", 6: "B", 9: "B"},
                                 "POS": {1: "A", 3: "A", 4: "A", 6: "A", 9: "B"}}
    assert not block_arms("H01") and not block_arms("H12") and not block_arms("N9_0356")
    return ev


def est_secs(js, measured=None):
    t = measured or EST
    return sum(t[(LAY[j[0]]["n"], LAY[j[0]]["K"])] for j in js)


def apply_budget(js, measured, stage1_wall):
    """Drop the listed non-primary blocks, in order, while the projected total wall time exceeds the budget."""
    proj = lambda x: stage1_wall + CONTENTION * est_secs(x, measured) / PLAN_WORKERS  # noqa: E731
    dropped = []
    for tag, unit in drop_units():
        if proj(js) <= BUDGET_S:
            break
        js = [j for j in js if j[:3] not in unit]
        dropped.append(tag)
    return js, dropped, proj(js)


# ---------------------------------------------------------------- stage 1
def stage1(workers):
    if FAKE and not SCRATCH:
        raise SystemExit("INDEP_INPUT_FAKE requires INDEP_INPUT_OUT")
    head = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    if PRED.exists():
        raise SystemExit(f"{PRED} exists; stage 1 is run once")
    check_layouts()
    js = jobs_of(("zero",))
    wall = run_jobs(js, workers, "stage 1 (zero field)")
    gate = dict(n9_zero_files=p0_files(("zero",)), n11_prefix=p0_prefixes(workers))
    log(f"gate P0 (stage-1 part): N=9 rho1 zero files max|diff| {gate['n9_zero_files']['max_diff']:.1e} "
        f"({gate['n9_zero_files']['files']} files); N=11 reused files, {PREFIX_STEPS}-step prefix max|diff| "
        f"{gate['n11_prefix']['max_diff']:.1e} ({gate['n11_prefix']['files']} files)")
    sc = score_all([(n, a, "zero", s) for n, a in CELLS for s in SEEDS], workers)
    C = {}
    for n, a in CELLS:
        z = [sc[(n, a, "zero", s)] for s in SEEDS]
        C[(n, a)] = dict(cell_index(sc, n, a), layout=n, arm=a, M=z[0]["M"],
                         base=float(np.mean([x["tot"] for x in z])), floor=float(np.mean([x["floor"] for x in z])),
                         B=float(np.mean([x["tot"] - x["floor"] for x in z])),
                         B_ins=float(np.mean([x["ins"] - x["ins_floor"] for x in z])),
                         base_comp={k: float(np.mean([x["comp"][k] for x in z])) for k in z[0]["comp"]},
                         base_deg1=float(np.mean([x["deg1"] for x in z])))
    claims = stage1_claims(C)
    secs = {}
    for j in js:
        secs.setdefault((LAY[j[0]]["n"], LAY[j[0]]["K"]), []).append(float(np.load(FEAT / fname(*j))["secs"]))
    measured = {k: float(np.mean(v)) for k, v in secs.items()}
    s2, dropped, proj = apply_budget(jobs_of(("single", "same")), measured, wall)
    pred = dict(
        meta=dict(head_at_stage1=head, fake=FAKE, scratch=SCRATCH, sha256={f: mp.sha(f) for f in HASHED},
                  lam=LAM, seeds=list(SEEDS), rows_from=W0,
                  constants=dict(PARTNER_MAX=PARTNER_MAX, GAIN_MIN=GAIN_MIN, NULL_MAX=NULL_MAX, RET_MAX=RET_MAX,
                                 RELRET_MAX=RELRET_MAX, RELRET_ROBUST=RELRET_ROBUST, CONTRAST_MAX=CONTRAST_MAX,
                                 POS_RET_MIN=POS_RET_MIN, POS_NEG_MIN=POS_NEG_MIN, U_GONE=U_GONE,
                                 U_GONE_HALF=U_GONE_HALF, U_NEG_MIN=U_NEG_MIN, I4_BAND=list(I4_BAND),
                                 NOISE_DRAWS=NOISE_DRAWS, NOISE_MARGIN=NOISE_MARGIN,
                                 NOISE_MIN_LAYOUTS=NOISE_MIN_LAYOUTS)),
        gate_stage1=gate, stage1_claims=claims,
        budget=dict(limit_s=BUDGET_S, workers_assumed=PLAN_WORKERS, contention=CONTENTION, stage1_wall_s=wall,
                    measured_secs_per_job={f"N{k[0]}_K{k[1]}": v for k, v in measured.items()},
                    projection_s=proj, dropped=dropped),
        cells=[C[k] for k in CELLS], jobs=[list(j) for j in s2])
    tmp = OUT / "tmp_predictions.json"
    tmp.write_text(json.dumps(pred, indent=1, default=float))
    os.replace(tmp, PRED)
    for tag in ("N9", "N11"):
        log(f"  stage-1 claims {tag}: " + "  ".join(f"{k} {v}" for k, v in claims[tag].items()))
    for n in PART9 + PART11:
        log(f"  u({n:10s}) " + "  ".join(f"{a} {C[(n, a)]['u']:.4f}" for nn, a in CELLS if nn == n))
    log(f"wrote {PRED}: {len(s2)} stage-2 jobs, projected total {proj / 3600:.2f} h on {PLAN_WORKERS} workers, "
        f"dropped blocks: {dropped or 'none'}")
    log("commit predictions.json and run.log before running --stage2")


# ---------------------------------------------------------------- stage 2
def load_pred(check=True):
    if not PRED.exists():
        raise SystemExit(f"{PRED} missing: run --stage1 first")
    pred = json.loads(PRED.read_text())
    if check:
        guard(extra=() if SCRATCH else (PRED,))
        for f, h in pred["meta"]["sha256"].items():
            if mp.sha(f) != h:
                raise SystemExit(f"{f} changed since stage 1")
        if pred["meta"]["fake"] != FAKE or (pred["meta"]["scratch"] and not SCRATCH):
            raise SystemExit("predictions.json was written in another mode (fake/scratch)")
    return pred


def stage2(workers):
    pred = load_pred()
    wall = run_jobs([tuple(j) for j in pred["jobs"]], workers, "stage 2 (field 0.1)")
    log(f"stage 2 finished in {wall:.0f}s")


# ---------------------------------------------------------------- analysis
def analyse(workers=4):
    pred = load_pred()
    if EVAL.exists():
        raise SystemExit(f"{EVAL} exists; the analysis is run once")
    s2 = [tuple(j) for j in pred["jobs"]]
    missing = [fname(*j) for j in jobs_of(("zero",)) + s2 if not (FEAT / fname(*j)).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} feature files missing, e.g. {missing[:3]}; no evaluation written")
    ev = check_layouts()
    have = set(jobs_of(("zero",)) + s2) | {(n, a, c, s) for n, a in CELLS if reused(n, a)
                                           for c in conds_of(n, a) for s in SEEDS}
    sc = score_all(sorted(have), workers)
    cond_ok = lambda n, a, c: all((n, a, c, s) in sc for s in SEEDS)  # noqa: E731
    P = {(c["layout"], c["arm"]): c for c in pred["cells"]}
    R, same = {}, {}
    for n, a in CELLS:
        if not cond_ok(n, a, "single"):
            continue
        R[(n, a)] = dict(gains(sc, n, a), layout=n, arm=a, u=P[(n, a)]["u"], partner=P[(n, a)]["partner"],
                         u_field=cell_index(sc, n, a, "single")["u"])
        assert abs(R[(n, a)]["B"] - P[(n, a)]["B"]) < 1e-9, (n, a)      # stage-1 numbers are reproduced
        if cond_ok(n, a, "same"):
            same[(n, a)] = gains(sc, n, a, "same")["G"]
    for (n, a), r in R.items():
        r["Rel"] = r["G"] / r["B"]
        r["Ret"] = r["G"] / R[(n, "rho1")]["G"]
        if (n, a) in same:
            r["G_same"] = same[(n, a)]
    # gate P0
    worst = 0.0
    for n in PART9 + CTRL9:
        for c in conds_of(n, "rho1")[1:]:
            mine = [sc[(n, "rho1", c, s)]["tot"] - sc[(n, "rho1", "zero", s)]["tot"] for s in SEEDS]
            worst = max(worst, float(np.abs(np.array(mine) - np.array(ev["per_seed"][n][f"{c}@0.1"][:len(SEEDS)])).max()))
    files = p0_files(("zero", "single", "same"))
    gate = dict(n9_files=files, n9_gain_max_diff=worst, stage1=pred["gate_stage1"],
                ok=bool(files["ok"] and worst <= P0_GAIN_TOL and pred["gate_stage1"]["n11_prefix"]["ok"]))
    # noise-matched control (analysis only)
    nargs = [(n, a, s) for n in PART9 for a in ("rho0.999", "rho0.99", "rho0.9") for s in SEEDS]
    nargs += [(n, "rho0.99", s) for n in PART11 for s in SEEDS if (n, "rho0.99") in R]
    with ProcessPoolExecutor(workers) as ex:
        for (n, a, s), g, rel in ex.map(noise_gain, nargs):
            R[(n, a)].setdefault("G_noise_per_seed", []).append(g)
            R[(n, a)].setdefault("noise_rel_sd", []).append(rel)
    for r in R.values():
        if "G_noise_per_seed" in r:
            r["G_noise"] = float(np.mean(r["G_noise_per_seed"]))
            r["below_noise"] = bool(max(r["G"], r["d_comp"]["cc"]) <= r["G_noise"] - NOISE_MARGIN)
    out = dict(gate=gate, stage1_claims=pred["stage1_claims"], dropped=pred["budget"]["dropped"])
    for tag, part, rho0_min, neg_min in (("N9", PART9, 6, 3), ("N11", PART11, 2, 1)):
        Rt = {k: v for k, v in R.items() if LAY[k[0]]["n"] == int(tag[1:])}
        cl, num = stage2_claims(Rt, tag)
        cl_ins, num_ins = stage2_claims(Rt, tag, "G_ins")
        g = dict(cl, P0="pass" if gate["ok"] or FAKE else "fail", **pred["stage1_claims"][tag])
        v = verdict(g, num["rho0"]["n_gain"], num["rho0"]["RelRet"], num["n_neg_gain"], rho0_min, neg_min)
        below = [Rt[(n, "rho0.99")]["below_noise"] for n in part if "below_noise" in Rt.get((n, "rho0.99"), {})]
        n1 = sum(below) >= (NOISE_MIN_LAYOUTS if tag == "N9" else len(part)) if below else None
        s1 = [Rt[(n, "rho0.999")]["G_same"] <= 0.30 * Rt[(n, "rho0.999")]["G"] for n in part
              if "G_same" in Rt.get((n, "rho0.999"), {})]
        s1 += [Rt[(n, "rho0.99")]["G_same"] <= 0.50 * Rt[(n, "rho0.99")]["G"] for n in part
               if "G_same" in Rt.get((n, "rho0.99"), {}) and Rt[(n, "rho0.99")]["G"] >= 0.10]
        s3 = [r["G"] >= GAIN_MIN for (n, a), r in Rt.items() if a == "rho0.99" and n in part and r["partner"]]
        fl = {f: dict(u={a: float(np.mean([Rt[(n, a)]["u"] for n in part if LAY[n]["flank"] == f]))
                         for a in ("rho0.99", "rho0.9") if (part[0], a) in Rt},
                      Ret={a: float(np.mean([Rt[(n, a)]["Ret"] for n in part if LAY[n]["flank"] == f]))
                           for a in ("rho0.999", "rho0.99") if (part[0], a) in Rt})
              for f in ("shared", "disjoint")}
        e1 = {k: cl_ins[k] for k in ("B1", "B2", "B3", "P1")}
        out[tag] = dict(
            primary={k: cl[k] for k in ("B1", "B2", "B3", "P1")}, verdict=v, numbers=num,
            secondary=dict(P2=cl.get("P2"), P3a=cl.get("P3a"), P3b=cl["P3b"], P4=cl["P4"],
                           N1=dict(below_noise=f"{sum(below)} of {len(below)}", specific_beyond_noise=n1,
                                   reading=("the decay with rho is faster than generic feature noise of the same size"
                                            if n1 else "the gain is not robust to feature perturbations of this size; "
                                            "the rho family does not isolate the duplicate structure")),
                           E1=dict(in_sample=e1, numbers=num_ins,
                                   agrees=bool(all(ok(e1[k]) == ok(cl[k]) for k in e1))),
                           S1=grade(s1, tag == "N9"),
                           S3=dict(partner_cells=len(s3), with_gain=int(sum(s3))), S4_flank_class=fl))
        if not out[tag]["secondary"]["E1"]["agrees"]:
            out[tag]["verdict"]["flag"] = "estimator-dependent"
    if out["N11"]["verdict"]["code"] != out["N9"]["verdict"]["code"]:
        out["N9"]["verdict"]["flag_N11"] = "not replicated at N=11"
    out["cells"] = list(R.values())
    out["meta"] = dict(fake=FAKE, scratch=SCRATCH, predictions_sha256=mp.sha(PRED))
    tmp = OUT / "tmp_evaluation.json"
    tmp.write_text(json.dumps(out, indent=1, default=float))
    os.replace(tmp, EVAL)
    log("analysis" + (" [FAKE DATA]" if FAKE else ""))
    log(f"  gate P0: {'pass' if gate['ok'] else 'FAIL'} (N=9 rho1 files max|diff| {files['max_diff']:.1e}, per-seed "
        f"gains max|diff| {worst:.1e}, N=11 prefix {pred['gate_stage1']['n11_prefix']['max_diff']:.1e})")
    for n, a in CELLS:
        if (n, a) in R:
            r = R[(n, a)]
            log(f"  {n:10s} {a:9s} u {r['u']:.4f}  M {r['M']:4d}  base {r['base']:.3f}  floor {r['floor']:.3f}  "
                f"G {r['G']:+.3f}  Ret {r['Ret']:+.2f}  G_ins {r['G_ins']:+.3f}"
                + (f"  same {r['G_same']:+.3f}" if "G_same" in r else "")
                + (f"  G_noise {r['G_noise']:+.3f}" if "G_noise" in r else ""))
    for tag in ("N9", "N11"):
        o = out[tag]
        log(f"  {tag} primary: " + "  ".join(f"{k} {v}" for k, v in o["primary"].items())
            + f"  | rho0: RelRet {o['numbers']['rho0']['RelRet']:+.3f}, contrast {o['numbers']['rho0']['contrast']:+.3f}")
        s = o["secondary"]
        log(f"  {tag} secondary: P2 {s['P2']}  P3a {s['P3a']}  P3b {s['P3b']}  P4 {s['P4']}  S1 {s['S1']}  "
            f"N1 below noise {s['N1']['below_noise']}  E1 {s['E1']['in_sample']}")
        log(f"  {tag} verdict: {o['verdict']['code']}: {o['verdict']['text']}"
            + "".join(f" [{o['verdict'][k]}]" for k in ("flag", "flag_N11") if k in o["verdict"]))
    log(f"wrote {EVAL}")


# ---------------------------------------------------------------- self-test and listing
def selftest():
    r = np.random.default_rng(1000)
    # 0. layouts, cells, jobs
    check_layouts()
    assert (len(PART9), len(CTRL9), len(CELLS)) == (9, 5, 110), len(CELLS)
    j1, j2 = jobs_of(("zero",)), jobs_of(("single", "same"))
    assert (len(j1), len(j2)) == (428, 544), (len(j1), len(j2))
    assert all(LAY[a[0]]["n"] <= LAY[b[0]]["n"] for a, b in zip(j1, j1[1:]))
    assert sum(len(u) for _, u in drop_units()) == 9
    print(f"layout checks passed: {len(PART9)} partner and {len(CTRL9)} control layouts at N=9, 3 at N=11; "
          f"{len(CELLS)} cells, {len(j1)} + {len(j2)} jobs")
    # 1. streams
    c = common(1000)
    for name in ("N9_0135", "N9_02356"):
        K = LAY[name]["K"]
        U, S, lab = inputs(name, "rho1", 1000)
        assert np.array_equal(U, np.repeat(c[:, None], K, axis=1)) and lab == ["c"] and np.array_equal(S[:, 0], c)
        U0, S0, lab0 = inputs(name, "rho0", 1000)
        assert np.array_equal(U0, S0) and len(lab0) == K
        for x in (0.999, 0.99, 0.9, 0.5):
            U, S, lab = inputs(name, arm_of(x), 1000)
            assert np.array_equal(S[:, 1:], S0) and S.shape[1] == K + 1
            cc = np.corrcoef(U.T)[np.triu_indices(K, 1)]
            assert np.all(np.abs(U.var(0) - 1 / 3) < 0.03) and np.all(np.abs(cc - x) < 0.06), (x, cc)
    U, S, lab = inputs("N9_02356", "NEG", 1000)
    assert np.array_equal(U[:, 0], c) and np.array_equal(U[:, 1], c) and np.array_equal(U[:, 2], S[:, 1])
    assert np.array_equal(U[:, 2], U[:, 4]) and abs(np.corrcoef(S.T)[0, 1]) < 0.06
    U, S, lab = inputs("N9_02356", "POS", 1000)
    assert all(np.array_equal(U[:, k], c) for k in range(4)) and np.array_equal(U[:, 4], S[:, 1])
    print("stream checks passed: rho1 equals the single-input matrix exactly, variance 1/3, correlation rho")
    # 2. target basis
    U, S, lab = inputs("N9_02356", "rho0.5", 1000)
    Y, comp = targets(S, lab)
    assert Y.shape[1] == 1176 and {k: comp.count(k) for k in set(comp)} == dict(cc=36, cv=320, vs=180, vx=640)
    assert len(targets(inputs("N9_0135", "rho0", 1000)[1])[1]) == 528 and len(targets(S[:, :2], ["A", "B"])[1]) == 136
    Gm = (Y[W0:] - Y[W0:].mean(0)).T @ (Y[W0:] - Y[W0:].mean(0)) / (T - W0)
    off = np.abs(Gm - np.diag(np.diag(Gm))).max()
    print(f"target basis (6 sources, 1176 targets): Gram diagonal {np.diag(Gm).min():.3f}..{np.diag(Gm).max():.3f}, "
          f"max |off-diagonal| {off:.3f} (sampling noise)")
    assert 0.85 < np.diag(Gm).min() and np.diag(Gm).max() < 1.15 and off < 0.15
    p2 = lambda x: np.sqrt(5) * 0.5 * (3 * x ** 2 - 1)  # noqa: E731
    lhs = p2(U[:, 2])                         # P2 of an input lies in the degree-2 slice of the sources
    rhs = 0.5 * p2(S[:, 0]) + 0.5 * p2(S[:, 3]) + np.sqrt(5 * 0.25) * 3 * S[:, 0] * S[:, 3]
    assert np.abs(lhs - rhs).max() < 1e-12
    # 3. estimator
    d = np.load(rs.FEAT / rs.fname("N9_0135", "single", LAM, 0))
    ref = m.capacities(d["F"], d["u"], 1)["xfit"]["IPC2"]
    mine = score(d["F"], d["u"][:, None], ["c"], 0)
    assert abs(mine["tot"] - ref) < 1e-10 and mine["M"] == 36 and abs(mine["comp"]["cc"] - ref) < 1e-10
    pick = [3, 100, 700]
    Fs = np.concatenate([Y[:, pick] + 0.05 * r.normal(size=(T, 3)), r.normal(size=(T, 20))], 1)
    cp = caps(Fs, Y)
    rest = np.delete(cp, pick)
    assert cp[pick].min() > 0.95 and rest.max() < 0.05, (cp[pick], rest.max())
    ci = caps_insample(Fs, Y)
    assert ci[pick].min() > 0.95 and abs(np.delete(ci, pick).mean() - 23 / (T - W0)) < 0.005
    print(f"estimator checks passed: equals capacities() of n11_replica2 at rho=1 (diff {abs(mine['tot'] - ref):.1e}); "
          f"planted targets recovered, null targets sum to {rest.sum():.3f} over {len(rest)} targets")
    # 4. per-site inputs against an independent dense density-matrix simulation (30 steps, throwaway seed)
    cases = [("N7", 7, (0, 2, 4), {3: LAM, 1: LAM}, 0.5), ("N7", 7, (0, 2, 4), {}, 0.0),
             ("N9_02356", 9, (0, 2, 3, 5, 6), {4: LAM}, 0.99), ("N9_02356", 9, (0, 2, 3, 5, 6), {4: LAM}, "NEG"),
             ("N9X_0257", 9, (0, 2, 5, 7), {6: LAM, 1: LAM}, 0.0)]
    for name, n, enc, h, x in cases:
        K = len(enc)
        if x == "NEG":
            U = inputs(name, "NEG", 1001)[0][:30]
        else:
            V = np.random.default_rng([V_SEED, 1001]).uniform(-1, 1, size=(T, K))
            U = (np.sqrt(x) * common(1001)[:, None] + np.sqrt(1 - x) * V)[:30]
        a = rs.make_qrc(n, enc, h).transform_sequence(U)
        err = float(np.abs(a - dense_features_persite(n, enc, h, U)).max())
        same_in = float(np.abs(a - rs._dense_features(n, enc, h, U[:, 0])).max())
        perm = float(np.abs(a - dense_features_persite(n, enc, h, np.roll(U, 1, axis=1))).max())
        wrong = float(np.abs(a - dense_features_persite(n, enc, {enc[0] + 1: 2 * LAM}, U)).max())
        print(f"per-site inputs vs density matrix  {name:9s} {str(x):4s} {len(h)} field(s): max|diff| = {err:.2e}  "
              f"(identical inputs {same_in:.1e}, permuted columns {perm:.1e}, wrong field {wrong:.1e})")
        assert err < 1e-9 and min(same_in, perm, wrong) > 1e-3
    # 5. rho = 1 reproduces existing feature files (full length) and the reused N = 11 files (prefix)
    for name, n, enc, cond, h in (("N7_024", 7, (0, 2, 4), "single", {3: LAM}),
                                  ("N9_0135", 9, (0, 1, 3, 5), "zero", {})):
        d = np.load(rs.FEAT / rs.fname(name, cond, LAM if h else 0.0, 0))
        U = np.sqrt(1.0) * common(0)[:, None] + np.sqrt(0.0) * np.random.default_rng([V_SEED, 0]).uniform(
            -1, 1, size=(T, len(enc)))
        F = rs.make_qrc(n, enc, h).transform_sequence(U)
        print(f"rho=1 reproduction of {rs.fname(name, cond, LAM if h else 0.0, 0)}: bit-for-bit "
              f"{np.array_equal(F, d['F'])}, max|diff| = {np.abs(F - d['F']).max():.1e}")
        assert np.array_equal(F, d["F"])
    assert np.array_equal(simulate("N9_0135", "zero", inputs("N9_0135", "rho1", 0)[0][:40]), d["F"][:40])
    for arg in (("H12", "single", 0), ("H12", "single", 2), ("H15", "zero", 1), ("H01", "same", 3)):
        _, err, eq = p0_prefix(arg)
        print(f"reused N=11 file {str(old_path(*arg)):62s} {PREFIX_STEPS}-step prefix: max|diff| = {err:.1e}")
        assert err <= P0_PREFIX_TOL and eq
    # 6. index on synthetic numbers, grading, decision table, budget rule
    n, non = 5, [1, 2, 3, 4]
    F = r.normal(size=(600, 4 * n - 1))
    F[:, mp.cols(n, 3)] = F[:, mp.cols(n, 1)] + 0.1 * r.normal(size=(600, 3))
    um = mp.u_matrix(F, n, non)
    assert 0.005 < um[(3, 1)] < 0.02 and um[(4, 1)] > 0.95
    assert grade([1] * 9) == "pass" and grade([1] * 8 + [0]) == "pass but one" and grade([1, 1, 0]) == "fail"
    assert grade([1] * 8 + [0], allow=False) == "fail" and grade([1] * 7 + [0, 0]) == "fail"
    assert abs(model_increment("disjoint", 0.9) - 0.19) < 1e-12 and abs(model_increment("shared", 0.9) - 0.0975) < 1e-12
    base = dict(P0="pass", I1="pass", I6="pass", B1="pass", B2="pass", B3="pass", P1="pass")
    v = lambda a=0, b=0.0, c=0, **k: verdict(dict(base, **k), a, b, c, 6, 3)["code"]  # noqa: E731
    assert v() == "SPECIFIC" and v(P1="pass but one") == "SPECIFIC" and v(P0="fail") == "INVALID"
    assert v(a=6) == "ROBUST" and v(b=0.5) == "ROBUST" and v(c=3) == "ROBUST" and v(a=5, b=0.49, c=2) == "SPECIFIC"
    assert v(B2="fail") == "NOT_INTERPRETABLE" and v(B2="fail", a=7) == "ROBUST"
    assert v(I1="fail") == "GAIN_SPECIFIC_INDEX_FAILS" and v(I6="fail") == "GAIN_SPECIFIC_INDEX_FAILS"
    assert v(P1="fail") == "BLOCK_ONLY" and v(B1="fail") == "COLLAPSE_NOT_ATTRIBUTED"
    assert v(B3="fail", P1="fail") == "PARTIAL"
    # claims on a synthetic gain table
    R = {}
    for name, arm in CELLS:
        if LAY[name]["n"] != 9:
            continue
        g = dict(rho1=0.7, **{"rho0.999": 0.45, "rho0.99": 0.1, "POS": 0.4}).get(arm, 0.004)
        g = g if LAY[name]["r"] is not None else 0.003
        R[(name, arm)] = dict(G=g, B=3.0 if arm == "rho1" else 1.0, G_ins=g, B_ins=3.0)
    cl, num = stage2_claims(R, "N9")
    assert all(cl[k] == "pass" for k in ("B1", "B2", "B3", "P1", "P2", "P3a", "P3b", "P4")), cl
    assert abs(num["rho0"]["RelRet"] - (0.004 / 1.0) / (0.7 / 3.0)) < 1e-12 and num["n_neg_gain"] == 0
    R[("N9_0135", "rho0")]["G"] = 0.2
    assert stage2_claims(R, "N9")[0]["P1"] == "pass but one"
    R[("N9_02356", "NEG")]["G"] = 0.3
    cl, num = stage2_claims(R, "N9")
    assert cl["B1"] == "fail" and cl["B3"] == "fail" and num["n_neg_gain"] == 1
    C = {(n_, a): dict(u=0.01 if (a in ("rho1", "rho0.999", "rho0.99", "POS") and LAY[n_]["r"] is not None) else 0.8)
         for n_, a in CELLS}
    s1c = stage1_claims(C)
    assert (s1c["N9"]["I1"], s1c["N9"]["I2"], s1c["N9"]["I3"], s1c["N9"]["I4"], s1c["N9"]["I5"],
            s1c["N9"]["I6"]) == ("pass", "fail", "pass", "fail", "pass", "pass"), s1c   # u flat below rho 0.9
    for n_ in PART9:
        C[(n_, "rho1")]["u"], C[(n_, "rho0.999")]["u"] = 0.005, 0.005 + model_increment(LAY[n_]["flank"], 0.999)
        C[(n_, "rho0.99")]["u"] = 0.005 + model_increment(LAY[n_]["flank"], 0.99)
        C[(n_, "rho0.9")]["u"], C[(n_, "rho0.5")]["u"] = 0.005 + model_increment(LAY[n_]["flank"], 0.9), 0.5
    assert all(x == "pass" for x in stage1_claims(C)["N9"].values()), stage1_claims(C)["N9"]
    js, dropped, proj = apply_budget(j2, EST, CONTENTION * est_secs(j1) / PLAN_WORKERS)
    assert not dropped and len(js) == 544 and proj < BUDGET_S
    slow = {k: 1.4 * x for k, x in EST.items()}
    js, dropped, proj = apply_budget(j2, slow, CONTENTION * est_secs(j1, slow) / PLAN_WORKERS)
    assert dropped == [t for t, _ in drop_units()][:len(dropped)] and dropped and len(js) < 544
    assert all(j in js for j in j2 if j[1] in ("rho0", "POS", "NEG") or (LAY[j[0]]["n"] == 9 and j[1] != "SPL"))
    print("index, grading, claim, decision-table and budget-rule checks passed")
    print("selftest passed")


def list_design():
    check_layouts()
    print("layout       N  inputs        p  r  flank     arms")
    for name, L in LAY.items():
        arms = [a for n, a in CELLS if n == name]
        print(f"{name:10s} {L['n']:3d}  {'-'.join(map(str, L['sites'])):12s} {L['p']:2d} "
              f"{'-' if L['r'] is None else L['r']:>2}  {L['flank'] or 'control':9s} " + " ".join(
                  a + ("*" if reused(name, a) else "") + ("+same" if "same" in conds_of(name, a) else "")
                  for a in arms))
    print("(* = existing files, no job)")
    for name in LAY:
        for a, asg in block_arms(name).items():
            print(f"  {name:10s} {a}: " + " ".join(f"{j}:{s}" for j, s in asg.items()))
    j1, j2 = jobs_of(("zero",)), jobs_of(("single", "same"))
    tot = 0.0
    for tag, js in (("stage 1 (zero)", j1), ("stage 2 (single)", [j for j in j2 if j[2] == "single"]),
                    ("stage 2 (same)", [j for j in j2 if j[2] == "same"])):
        for n in (9, 11):
            sub = [j for j in js if LAY[j[0]]["n"] == n]
            tot += est_secs(sub)
            print(f"{tag:17s} N={n:2d}: {len(sub):4d} jobs ({sum(1 for j in sub if not (FEAT / fname(*j)).exists())} to "
                  f"run), {est_secs(sub):7.0f} s nominal")
    print(f"total {len(j1) + len(j2)} jobs, {tot:.0f} s nominal -> {CONTENTION * tot / PLAN_WORKERS / 3600:.2f} h on "
          f"{PLAN_WORKERS} workers with contention factor {CONTENTION} (stage 1 "
          f"{CONTENTION * est_secs(j1) / PLAN_WORKERS / 3600:.2f} h, stage 2 "
          f"{CONTENTION * est_secs(j2) / PLAN_WORKERS / 3600:.2f} h; limit {BUDGET_S / 3600:.1f} h)")
    print("budget rule, drop order: " + "; ".join(f"{t} ({len(u) * len(SEEDS)} jobs)" for t, u in drop_units()))
    if PRED.exists():
        pred = load_pred(check=False)
        js = [tuple(j) for j in pred["jobs"]]
        print(f"stage 2 (from {PRED}): {len(js)} jobs, {sum(1 for j in js if not (FEAT / fname(*j)).exists())} to run; "
              f"dropped: {pred['budget']['dropped'] or 'none'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    for flag in ("stage1", "stage2", "analyse", "selftest", "list"):
        ap.add_argument("--" + flag, action="store_true")
    a = ap.parse_args()
    if not Path("scripts/independent_input_prereg.py").exists():
        raise SystemExit("run from the repository root")
    if a.selftest:
        selftest()
    elif a.list:
        list_design()
    elif a.stage1:
        stage1(a.workers)
    elif a.stage2:
        stage2(a.workers)
    elif a.analyse:
        analyse(a.workers)
    else:
        ap.print_help()
