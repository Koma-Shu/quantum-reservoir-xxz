"""Pre-registered control: is the loss of the weak-field IPC2 gain under a differential input drive tied to
the pair (fielded site p, near-duplicate partner r), or does any differently driven neighbourhood remove it?
(pre-registration: results/pair_control_prereg/PREREGISTRATION.md)

The study results/common_vs_differential_prereg/ found that the gain is lost when the flank inputs of p and
of r receive different streams (DIFF) and largely kept when both sites receive the same pair of streams.
Two readings were not separated there: (i) DIFF was also the only assignment in which every stream occupied
one contiguous stretch of the chain; (ii) no arm drove a neighbourhood that contains neither p nor r
differently from the rest.

Here every layout has six input sites in three neighbourhoods of two inputs each: the flanks of p, the flanks
of r, and a third pair of adjacent inputs c that flanks neither.  One neighbourhood at a time (the "odd" one)
receives mix = sqrt(rho) A + sqrt(1 - rho) V; the other four inputs receive A (A = iid_uniform_input(T, seed)
is the stream of every earlier study, V an independent private stream):

  ODDp<rho>  the flanks of p receive mix      (p and r driven differently)
  ODDr<rho>  the flanks of r receive mix      (p and r driven differently)
  ODDc<rho>  the third neighbourhood receives mix   (p and r driven alike; the control)
             also at rho = 0.8 (ten times the private variance) and, at N = 9, at rho = 0 (a stream of its own)
  rho1       A on every input (the model of the earlier studies; reference of every comparison)

The three ODD arms use the same two streams on the same number of inputs and differ only in which
neighbourhood is the odd one.  The odd neighbourhood splits the inputs into two contiguous stretches when it
lies at an end of the row of three, and into three stretches (stream A interrupted) when it lies in the
middle.  In four of the five test layouts the middle neighbourhood is that of p, so ODDp separates p from r
without contiguous streams, and ODDc is a contiguous cut that leaves p and r on the same side.

Conditions: zero, single (+0.1 on p).  Test seeds 4-11.  Calibration layouts N8_023567, N10_023457 and
N10_023567, seeds 100-107 (--pilot).

Two-stage protocol:
  --stage1   zero-field jobs of every cell, gate checks, manipulation checks (where each arm perturbs the
             features relative to rho1), index u, baselines, floors -> predictions.json, which also carries
             every threshold and the sha256 of every stage-1 feature file.
  --stage2   field jobs listed in predictions.json.  Refuses to start unless predictions.json is committed
             and the hashed files are unchanged.
  --analyse  gains, claims, decision table -> evaluation.json.  Refuses while a job file is missing; run once.
  --selftest layout rule, streams, estimator against capacities(), per-site inputs against an independent
             dense density-matrix simulation, reproduction of existing feature files, grading and decision
             table.
  --list     cells, job counts and compute estimate.
  --pilot    calibration runs on the three pilot layouts (scratch mode only).

Scratch mode: with the environment variable PAIRCTRL_OUT set, all output goes to that directory and the git
guards are skipped.  With PAIRCTRL_FAKE=1 (scratch mode only) the new simulations are replaced by random
numbers so that the stages can be exercised end to end without producing any real result.

Perturbation measure, gain estimators and helpers are imported from scripts/common_vs_differential_prereg.py
(cd); streams, target basis, capacity estimator and grading from scripts/independent_input_prereg.py (ii);
index and git helpers from scripts/mechanism_prereg.py (mp); model code from
scripts/replication_specificity.py (rs); capacities() of scripts/n11_replica2.py (m) is the reference
estimator.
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
import common_vs_differential_prereg as cd  # noqa: E402  (perturbation measure, gains; imports ii, mp, rs, m)

ii, mp, rs, m = cd.ii, cd.mp, cd.rs, cd.m
T, LAM, W0 = ii.T, ii.LAM, ii.W0
grade, ok, jsonable = ii.grade, ii.ok, cd.jsonable
SELF = "scripts/pair_control_prereg.py"
REPO_OUT = Path("results/pair_control_prereg")
SCRATCH = "PAIRCTRL_OUT" in os.environ
OUT = Path(os.environ["PAIRCTRL_OUT"]) if SCRATCH else REPO_OUT
FAKE = os.environ.get("PAIRCTRL_FAKE") == "1"
FEAT = OUT / "features"
PRED = OUT / "predictions.json"
EVAL = OUT / "evaluation.json"
RS_EVAL = ii.RS_EVAL
PREREG = str(REPO_OUT / "PREREGISTRATION.md")
GUARDED = ["scripts", "src", PREREG, str(RS_EVAL)]
HASHED_FIXED = [SELF, cd.SELF, "scripts/independent_input_prereg.py", "scripts/mechanism_prereg.py",
                "scripts/replication_specificity.py", "scripts/n11_replica2.py", str(RS_EVAL), PREREG]

# ---------------------------------------------------------------- fixed constants of the pre-registration
SEEDS = tuple(range(4, 12))                 # test seeds
GATE_SEEDS = (4, 5, 6, 7)                   # seeds of the re-run parent layout (existing files)
PILOT_SEEDS = tuple(range(100, 108))        # calibration seeds (never test seeds)
RHO = 0.98                                  # rho of the odd neighbourhood (2% private variance); primary
RHO_X = 0.8                                 # rho of the escalated control ODDc (20% private variance)
RHO_0 = 0.0                                 # control with a stream of its own on c (N = 9 only; secondary)
SPLIT = ("p", "r")                          # odd neighbourhoods that separate p from r
V_SEED, NOISE_SEED = 20261219, 20261220     # private stream V; noise-matched control
TEST9 = ["N9_023567", "N9_012457", "N9_023457"]
TEST11 = ["N11_014679", "N11_134678"]
TEST = TEST9 + TEST11
SIZES = (("N9", TEST9), ("N11", TEST11))
GATE_LAYOUT = "N9_02356"                    # five-input parent of N9_023567 with existing files (gate only)
PILOTS = ["N8_023567", "N10_023457", "N10_023567"]   # calibration layouts (never test layouts)
PILOT_EXTRA = ["ODDc0.9", "ODDc0.5", "ODDc0"]   # further control arms of the pilot (ODDc0 is a test arm at N = 9)
ELIG_MIN = 0.30                             # a layout is eligible if G(rho1) >= this (= D_MIN / D_REL)
MIN_ELIGIBLE = 2                            # V0: at least this many eligible layouts of a size
D_MIN, D_REL = 0.15, 0.50                   # C1: G(ODDc) - G(ODDx) at least D_MIN and at least D_REL * G(rho1)
CTRL_G_MIN, CTRL_RET_MIN = 0.15, 0.50       # C2: G(ODDc) at least this and Ret(ODDc) at least this
LOSS_MAX = 0.25                             # L1: Ret(ODDx) at most this; F1: Ret(ODDc) at most this
F_REL = 0.25                                # F1: |G(ODDc) - G(ODDx)| at most F_REL * G(rho1)
M_TOL = 0.15                                # M1 (input-level check): ratio of the all-feature perturbations within 1 +- this
SPARE_MAX = 0.35                            # M2: pert_pair(ODDc) / pert_pair(ODDx) at most this
P_MATCH = 0.85                              # M3: pert_p(ODDc) at least P_MATCH * pert_p(ODDr)
REACH_MIN = 0.50                            # memory class: max over non-pair non-input sites t of pert_t(ODDc)
                                            # at least REACH_MIN * pert_r(ODDr)
PARTNER_MAX = ii.PARTNER_MAX                # 0.05
U_DIFF_MIN = 0.015                          # D2: u(ODDx) - u(ODDc) at least this
NOISE_DRAWS = ii.NOISE_DRAWS                # draws of the noise-matched numbers (reported without a claim)
P0_TOL, P0_GAIN_TOL, P0_PREFIX_TOL, PREFIX_STEPS = ii.P0_TOL, ii.P0_GAIN_TOL, ii.P0_PREFIX_TOL, ii.PREFIX_STEPS
DENSE_SEED = 4                              # seed of the dense density-matrix prefix checks of the gate
DENSE_STEPS = {9: 25, 11: 10}               # their length; at N = 11 one check needs about 5.6 GB and 100 s
BUDGET_S, PLAN_WORKERS, CONTENTION = 3.0 * 3600, 4, 1.3
EST = {(8, 6): 3.1, (9, 6): 8.9, (10, 6): 22.8, (11, 6): 77.0, (9, 5): 16.7}   # s per job, 4 workers; (N, inputs)


def six_input_layouts(n):
    """Layout rule: all sets of six input sites on a chain of n sites (one of each mirror pair, mirror-symmetric
    sets dropped) with exactly two non-input sites that have an input on both sides, whose four flank inputs
    are distinct, and whose two remaining inputs are adjacent to each other."""
    out = []
    for s in itertools.combinations(range(n), 6):
        S = set(s)
        sw = [j for j in range(1, n - 1) if j not in S and j - 1 in S and j + 1 in S]
        if len(sw) != 2 or len({sw[0] - 1, sw[0] + 1, sw[1] - 1, sw[1] + 1}) != 4:
            continue
        c = sorted(S - {sw[0] - 1, sw[0] + 1, sw[1] - 1, sw[1] + 1})
        if c[1] - c[0] == 1 and tuple(sorted(n - 1 - i for i in s)) > s:
            out.append(s)
    return out


def _layout(name, n, sites):
    """p = the site with an input on both sides that is nearer the centre of the chain (ties: smaller index),
    r = the other one, c = the two inputs that flank neither; mid = the neighbourhood in the middle of the
    row of three ('p', 'r' or 'c')."""
    S = set(sites)
    sw = sorted([j for j in range(1, n - 1) if j not in S and j - 1 in S and j + 1 in S],
                key=lambda j: (abs(j - (n - 1) / 2), j))
    assert len(sw) == 2, name
    p, r = sw
    c = tuple(sorted(S - {p - 1, p + 1, r - 1, r + 1}))
    L = dict(name=name, n=n, sites=tuple(sites), p=p, r=r, c=c, K=len(sites),
             non=[j for j in range(n) if j not in S])
    if len(sites) == 6:
        pos = sorted([(p, "p"), (r, "r"), (sum(c) / 2, "c")])
        L.update(mid=pos[1][1], order="".join(x[1] for x in pos))
    return L


LAY = {name: _layout(name, n, s) for name, n, s in (
    ("N9_023567", 9, (0, 2, 3, 5, 6, 7)), ("N9_012457", 9, (0, 1, 2, 4, 5, 7)), ("N9_023457", 9, (0, 2, 3, 4, 5, 7)),
    ("N11_014679", 11, (0, 1, 4, 6, 7, 9)), ("N11_134678", 11, (1, 3, 4, 6, 7, 8)),
    ("N8_023567", 8, (0, 2, 3, 5, 6, 7)), ("N10_023457", 10, (0, 2, 3, 4, 5, 7)),
    ("N10_023567", 10, (0, 2, 3, 5, 6, 7)),
    (GATE_LAYOUT, 9, (0, 2, 3, 5, 6)))}
# existing five-input layouts (name in replication_specificity) of which a test layout is an extension by one
# input next to the fifth input; the N = 11 parents are contained as mirror images
PARENT = {"N9_023567": "N9_02356", "N11_014679": "H15", "N11_134678": "F2"}


def odd(x, rho=RHO):
    return f"ODD{x}{rho:g}"


def parse(arm):
    """(x, rho) with x in 'p', 'r', 'c' for an ODD arm; ('rho1', None) otherwise."""
    return (arm[3], float(arm[4:])) if arm.startswith("ODD") else (arm, None)


def odd_sites(name, x):
    L = LAY[name]
    return {"p": (L["p"] - 1, L["p"] + 1), "r": (L["r"] - 1, L["r"] + 1), "c": L["c"]}[x]


def contiguous(name, x):
    """True if the odd neighbourhood x lies at an end of the row of three (two contiguous stretches)."""
    return LAY[name]["mid"] != x


def arms_of(name):
    """Arms of a layout, in running order."""
    if name == GATE_LAYOUT:
        return ["rho1"]
    out = ["rho1", odd("c"), odd("p"), odd("r"), odd("c", RHO_X)]
    return out + (PILOT_EXTRA if name in PILOTS else [odd("c", RHO_0)] if LAY[name]["n"] == 9 else [])


CELLS = [(n, a) for n in [GATE_LAYOUT] + TEST for a in arms_of(n)]
PILOT_CELLS = [(n, a) for n in PILOTS for a in arms_of(n)]
_ARMS = arms_of(TEST11[0])


def seeds_of(name):
    return GATE_SEEDS if name == GATE_LAYOUT else PILOT_SEEDS if name in PILOTS else SEEDS


def _order(j):
    name, arm, cond, seed = j
    return (LAY[name]["n"], name == GATE_LAYOUT, _ARMS.index(arm) if LAY[name]["n"] == 11 else 0, name, seed)


def jobs_of(conds, cs=None):
    return sorted([(n, a, c, s) for n, a in (cs or CELLS) for c in conds for s in seeds_of(n)], key=_order)


def drop_units():
    """Budget rule: stage-2 blocks in the order in which they are dropped (none of them is primary)."""
    return [(f"single of the escalated control ODDc{RHO_X:g} at N = 11",
             [(n, odd("c", RHO_X), "single") for n in TEST11])]


def fname(name, arm, cond, seed):
    return f"{name}_{arm}_{cond}_s{seed}.npz"


def fields(name, cond):
    return {} if cond == "zero" else {LAY[name]["p"]: LAM}


# ---------------------------------------------------------------- inputs and sources
def private(seed):
    return np.random.default_rng([V_SEED, seed]).uniform(-1, 1, size=T)


def inputs(name, arm, seed):
    """(U, S, labels): input matrix (T, K) in ascending site order, independent uniform sources (T, m) and one
    label per source.  Every ODD arm is scored on the same two sources (A, V)."""
    L = LAY[name]
    A = ii.common(seed)
    x, rho = parse(arm)
    if x == "rho1":
        return np.repeat(A[:, None], L["K"], axis=1), A[:, None], ["A"]
    V = private(seed)
    mix = np.sqrt(rho) * A + np.sqrt(1 - rho) * V
    sel = odd_sites(name, x)
    assert len(sel) == 2 and set(sel) <= set(L["sites"]), (name, arm)
    return np.stack([mix if j in sel else A for j in L["sites"]], 1), np.c_[A, V], ["A", "v1"]


# ---------------------------------------------------------------- simulation and files
def simulate(name, cond, U):
    L = LAY[name]
    return rs.make_qrc(L["n"], L["sites"], fields(name, cond)).transform_sequence(U)


def fake_features(name, arm, cond, seed, S):
    """Random numbers with some duplicate and gain structure (scratch tests only; no physics).  The cells of
    the gate layout return the existing feature file, so that the file gate is exercised."""
    L = LAY[name]
    n, p, r = L["n"], L["p"], L["r"]
    if name == GATE_LAYOUT:
        return np.load(cd.rs_file(name, cond, seed))["F"]
    x, rho = parse(arm)
    key = int(hashlib.sha256(f"{name}/{arm}".encode()).hexdigest()[:8], 16)
    base = np.random.default_rng([seed, n, len(name)])                    # shared by the arms of a layout
    F = base.normal(size=(T, 4 * n - 1))
    F[:, 0] += 2.0 * 3 * np.roll(S[:, 0], 1) * np.roll(S[:, 0], 3)
    F[:, mp.cols(n, p)] = F[:, mp.cols(n, r)] + 0.03 * base.normal(size=(T, 3))
    if rho is not None:
        w = np.full(4 * n - 1, 0.09 if x == "c" else 0.086)
        w[mp.cols(n, p) + mp.cols(n, r)] = 0.01
        if x in SPLIT:                                                    # private noise breaks the pair
            w[mp.cols(n, p if x == "p" else r)] = 0.16
        F += np.sqrt((1 - rho) / (1 - RHO)) * w * np.random.default_rng([seed, key]).normal(size=F.shape)
    amp = 0.8 if rho is None else 0.0 if x in SPLIT else 0.75 if rho >= RHO else 0.45
    if cond == "single":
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


def load(name, arm, cond, seed):
    """(F, S, labels) of a job; the stored input is checked against the regenerated streams."""
    U, S, lab = inputs(name, arm, seed)
    d = np.load(FEAT / fname(name, arm, cond, seed))
    assert np.array_equal(d["U"], U) and bool(d["fake"]) == FAKE, fname(name, arm, cond, seed)
    F = d["F"]
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F))
    return F, S, lab


# ---------------------------------------------------------------- measures
def own_cols(name, x):
    """Columns of the directly driven features of the odd neighbourhood x: X, Y, Z of its two input sites and
    ZZ of every bond that contains one of them."""
    n, s = LAY[name]["n"], odd_sites(name, x)
    return sorted({k for j in s for k in mp.cols(n, j)} | {3 * n + b for b in range(n - 1) if b in s or b + 1 in s})


def pert_where(F, F1, name, x):
    """Where the perturbation of an ODD arm sits (relative to rho1, rows W0 onward): share_own = fraction of the
    summed squared feature difference that lies on own_cols; nonown = perturbation of all other features;
    mem = of the X, Y, Z of all non-input sites; mem_nonpair = of the non-input sites other than p and r (None
    if the layout has none)."""
    L = LAY[name]
    n, own = L["n"], own_cols(name, x)
    d2 = ((F - F1)[W0:] ** 2).mean(0)
    rest = [t for t in L["non"] if t not in (L["p"], L["r"])]
    return dict(share_own=float(d2[own].sum() / d2.sum()),
                nonown=cd.perturbation(F, F1, n, cols=[k for k in range(4 * n - 1) if k not in own]),
                mem=cd.perturbation(F, F1, n, L["non"]),
                mem_nonpair=cd.perturbation(F, F1, n, rest) if rest else None)


def score_job(job):
    """Capacities and index of one feature file; for a zero-field file of an ODD arm also the perturbation
    sizes relative to rho1 (cd.pert_profile: p, r, the pair, all features, every site, the ZZ block), the
    perturbation of the features of the two odd input sites, pert_where, and the p - r feature difference."""
    name, arm, cond, seed = job
    L = LAY[name]
    n, p, r = L["n"], L["p"], L["r"]
    F, S, lab = load(*job)
    um = mp.u_matrix(F, n, L["non"])
    out = dict(ii.score(F, S, lab, seed), u={str(t): um[(p, t)] for t in L["non"] if t != p})
    x, rho = parse(arm)
    if cond == "zero" and rho is not None:
        F1 = load(name, "rho1", "zero", seed)[0]
        pc, rc = mp.cols(n, p), mp.cols(n, r)
        out["pert"] = dict(cd.pert_profile(F, F1, L), own=cd.perturbation(F, F1, n, list(odd_sites(name, x))),
                           **pert_where(F, F1, name, x))
        out["pair_diff"] = float(np.sqrt(((F[W0:][:, pc] - F[W0:][:, rc]) ** 2).mean(0).sum() / F1[W0:][:, pc].var(0).sum()))
    return job, out


def score_all(js, workers):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(score_job, js, chunksize=2))


def cell_index(sc, name, arm, cond="zero"):
    """Seed-mean u(p|t); the minimum over the other non-input sites t, and the value for t = r."""
    L = LAY[name]
    um = {t: float(np.mean([sc[(name, arm, cond, s)]["u"][str(t)] for s in seeds_of(name)]))
          for t in L["non"] if t != L["p"]}
    t = min(um, key=lambda k: (um[k], k))
    return dict(u=um[t], partner_site=t, u_given_r=um[L["r"]], partner=bool(um[t] <= PARTNER_MAX),
                u_all={str(k): v for k, v in um.items()})


def cell_stage1(sc, name, arm):
    z = [sc[(name, arm, "zero", s)] for s in seeds_of(name)]
    c = dict(cell_index(sc, name, arm), layout=name, arm=arm, M=z[0]["M"],
             base=float(np.mean([x["tot"] for x in z])), floor=float(np.mean([x["floor"] for x in z])),
             B=float(np.mean([x["tot"] - x["floor"] for x in z])),
             base_AA=float(np.mean([x["comp"]["AA"] for x in z])), base_deg1=float(np.mean([x["deg1"] for x in z])))
    if "pert" in z[0]:
        mean = lambda k: np.mean([x["pert"][k] for x in z], axis=0)  # noqa: E731
        c["pert"] = {k: (None if z[0]["pert"][k] is None else mean(k).tolist() if k == "sites" else float(mean(k)))
                     for k in z[0]["pert"]}
        c["pert_per_seed"] = {k: [x["pert"][k] for x in z] for k in ("all", "pair")}
        c["pair_diff"] = float(np.mean([x["pair_diff"] for x in z]))
    return c


def manipulation(C, name, x):
    """Record of one unit (layout, split arm x), perturbations measured from rho1 at zero field:
    q = pert_all(ODDx) / pert_all(ODDc) (all 4N - 1 features), spare = pert_pair(ODDc) / pert_pair(ODDx).
    M1 (input-level check): |q - 1| <= M_TOL.  Most of pert_all sits on the features of the two odd input sites
    themselves, so q near 1 says that the same input manipulation was applied, not that the rest of the chain
    was perturbed alike.  M2: spare <= SPARE_MAX (the control leaves the pair nearly unperturbed).  The record
    also freezes where the perturbation of each arm sits (pert_where)."""
    d, c = C[(name, odd(x))]["pert"], C[(name, odd("c"))]["pert"]
    q, sp = d["all"] / c["all"], c["pair"] / d["pair"]
    where = {f"{k}_{tag}": v[k] for k in ("share_own", "nonown", "mem", "mem_nonpair") for tag, v in (("split", d), ("control", c))}
    return dict(layout=name, split=x, contiguous=contiguous(name, x), all_split=d["all"], all_control=c["all"],
                ratio=q, pair_split=d["pair"], pair_control=c["pair"], spare=sp, ratio_own=d["own"] / c["own"],
                ratio_zz=d["zz"] / c["zz"], upper=bool(q <= 1 + M_TOL), lower=bool(q >= 1 - M_TOL),
                spared=bool(sp <= SPARE_MAX), **where)


def fielded_site(C, name):
    """M3, one unit per layout: the control perturbs the features of the fielded site p at least P_MATCH times
    as much as ODDr does (the split arm whose odd neighbourhood is not that of p)."""
    c, d = C[(name, odd("c"))]["pert"]["p"], C[(name, odd("r"))]["pert"]["p"]
    return dict(layout=name, p_control=c, p_ODDr=d, ratio=c / d, holds=bool(c >= P_MATCH * d))


def reach(C, name):
    """Memory class, one record per layout: the control drives a non-input site outside the pair if the largest
    pert_t(ODDc) over the non-input sites t other than p and r is at least REACH_MIN * pert_r(ODDr)."""
    L = LAY[name]
    rest = [t for t in L["non"] if t not in (L["p"], L["r"])]
    ref = C[(name, odd("r"))]["pert"]["r"]
    if not rest:
        return dict(layout=name, site=None, site_control=None, r_ODDr=ref, ratio=None, holds=False)
    sites = C[(name, odd("c"))]["pert"]["sites"]
    t = max(rest, key=lambda k: (sites[k], -k))
    return dict(layout=name, site=t, site_control=sites[t], r_ODDr=ref, ratio=sites[t] / ref,
                u_p_given_site=C[(name, odd("c"))].get("u_all", {}).get(str(t)),
                holds=bool(sites[t] >= REACH_MIN * ref))


def own_stream(C, name):
    """Record of the control with a stream of its own on c (ODDc at rho = 0), where it was run: its perturbation
    of p, of r and of the pair, and the pair perturbation relative to the mean of the two split arms."""
    a = odd("c", RHO_0)
    if (name, a) not in C:
        return None
    v = C[(name, a)]["pert"]
    split = float(np.mean([C[(name, odd(x))]["pert"]["pair"] for x in SPLIT]))
    return dict(layout=name, c_between=LAY[name]["mid"] == "c", p=v["p"], r=v["r"], pair=v["pair"],
                pair_split=split, pair_ratio=v["pair"] / split, u=C[(name, a)]["u_given_r"])


def stage1_units(C, names):
    """Per-unit records of the stage-1 claims of the layouts `names`."""
    u = lambda n, a: C[(n, a)]["u_given_r"]  # noqa: E731
    return dict(M=[manipulation(C, n, x) for n in names for x in SPLIT],
                M3=[fielded_site(C, n) for n in names], reach=[reach(C, n) for n in names],
                own_stream=[q for q in (own_stream(C, n) for n in names) if q],
                D0=[dict(layout=n, u=u(n, "rho1"), holds=bool(u(n, "rho1") <= PARTNER_MAX)) for n in names],
                D1=[dict(layout=n, u=u(n, odd("c")), holds=bool(u(n, odd("c")) <= PARTNER_MAX)) for n in names],
                D2=[dict(layout=n, split=x, diff=u(n, odd(x)) - u(n, odd("c")),
                         holds=bool(u(n, odd(x)) - u(n, odd("c")) >= U_DIFF_MIN)) for n in names for x in SPLIT])


def stage1_grades(units, names):
    """Grades of the stage-1 claims restricted to the layouts `names` (no "pass but one")."""
    sel = lambda k: [q for q in units[k] if q["layout"] in names]  # noqa: E731
    g = lambda v: grade(v, allow=False)  # noqa: E731
    M = sel("M")
    return dict(M1=g([q["upper"] and q["lower"] for q in M]), M2=g([q["spared"] for q in M]),
                M3=g([q["holds"] for q in sel("M3")]),
                D0=g([q["holds"] for q in sel("D0")]), D1=g([q["holds"] for q in sel("D1")]),
                D2=g([q["holds"] for q in sel("D2")]))


def memory_class(units, names):
    """Layouts among `names` in which the control drives a non-input site outside the pair (frozen in stage 1)."""
    return [q["layout"] for q in units["reach"] if q["layout"] in names and q["holds"]]


def noise_gain(arg):
    """Analysis-only number (no claim): the rho1 features plus i.i.d. Gaussian noise whose per-feature sd equals
    that of F_zero(arm) - F_zero(rho1) (rows W0 onward); gain on the 36 targets of stream A."""
    name, arm, seed = arg
    F0, S, lab = load(name, "rho1", "zero", seed)
    F1 = load(name, "rho1", "single", seed)[0]
    sd = (load(name, arm, "zero", seed)[0] - F0)[W0:].std(0)
    Y = ii.targets(S, lab)[0]
    g = []
    for k in range(NOISE_DRAWS):
        r = np.random.default_rng([NOISE_SEED, seed, k])
        g.append(ii.caps(F1 + r.normal(size=F1.shape) * sd, Y).sum() - ii.caps(F0 + r.normal(size=F0.shape) * sd, Y).sum())
    return arg, float(np.mean(g))


# ---------------------------------------------------------------- claims and decision table
KEYS = {"G": "tot", "G_ins": "ins", "G_AA": "AA"}


def eligible(R, names):
    """Layouts with a reference gain: G(rho1) >= ELIG_MIN on the test seeds (always the cross-validated G)."""
    return [n for n in names if R[(n, "rho1")]["G"] >= ELIG_MIN]


def v0_grade(names_all, el):
    """V0: at least MIN_ELIGIBLE eligible layouts, one of them with the neighbourhood of p or r in the middle."""
    return "pass" if len(el) >= MIN_ELIGIBLE and any(LAY[n]["mid"] in SPLIT for n in el) else "fail"


def pc_claims(R, names, key="G", mem=()):
    """Claims of the layouts `names` (the eligible layouts of one size).  Unit of C1, F1, L1, X1 = one
    (layout, split arm) pair; unit of C2, C2m, K1, X0 = one layout; all judged on seed means.  A unit holds only
    if every inequality of the claim holds.  S1 has one unit per (layout, split arm, seed).  mem: the layouts
    of the memory class (C2m = C2 restricted to them)."""
    G = lambda n, a: R[(n, a)][key]  # noqa: E731
    g = lambda v: grade(v, allow=False)  # noqa: E731
    units = [(n, x) for n in names for x in SPLIT]
    lab = lambda n, x: f"{n}/{x}"  # noqa: E731
    con = {lab(n, x): G(n, odd("c")) - G(n, odd(x)) for n, x in units}
    rel = {lab(n, x): con[lab(n, x)] / G(n, "rho1") for n, x in units}
    ret = {a: {n: G(n, odd(a)) / G(n, "rho1") for n in names} for a in ("c",) + SPLIT}
    keeps = lambda n, a: G(n, odd(a)) >= CTRL_G_MIN and ret[a][n] >= CTRL_RET_MIN  # noqa: E731
    cl = dict(C1=g([con[lab(n, x)] >= D_MIN and rel[lab(n, x)] >= D_REL for n, x in units]),
              C2=g([keeps(n, "c") for n in names]), C2m=g([keeps(n, "c") for n in names if n in mem]),
              F1=g([abs(rel[lab(n, x)]) <= F_REL and ret["c"][n] <= LOSS_MAX for n, x in units]),
              L1=g([ret[x][n] <= LOSS_MAX for n, x in units]))
    kn = [n for n in names if LAY[n]["mid"] in SPLIT]
    end = lambda n: [x for x in SPLIT if x != LAY[n]["mid"]][0]  # noqa: E731
    cl["K1"] = g([keeps(n, LAY[n]["mid"]) and ret["c"][n] < CTRL_RET_MIN and ret[end(n)][n] < CTRL_RET_MIN for n in kn])
    for tag, flag in (("C1n", False), ("C1c", True)):       # C1 on the non-contiguous / contiguous split arms
        cl[tag] = g([con[lab(n, x)] >= D_MIN and rel[lab(n, x)] >= D_REL for n, x in units if contiguous(n, x) == flag])
    sign = [a > b for n, x in units for a, b in zip(R[(n, odd("c"))][key + "_per_seed"], R[(n, odd(x))][key + "_per_seed"])]
    cl["S1"] = g(sign)
    num = dict(contrast=con, contrast_rel=rel, G_control={n: G(n, odd("c")) for n in names}, Ret_control=ret["c"],
               Ret_split={lab(n, x): ret[x][n] for n, x in units}, S1_units=len(sign), S1_holding=int(sum(sign)),
               contiguous={lab(n, x): contiguous(n, x) for n, x in units},
               control_contiguous={n: contiguous(n, "c") for n in names})
    cx = odd("c", RHO_X)
    if names and all((n, cx) in R for n in names):          # escalated control (secondary)
        ce = {lab(n, x): G(n, cx) - G(n, odd(x)) for n, x in units}
        cl["X1"] = g([ce[k] >= D_MIN for k in ce])
        num.update(contrast_escalated=ce, Ret_control_escalated={n: G(n, cx) / G(n, "rho1") for n in names})
    c0 = odd("c", RHO_0)
    if names and all((n, c0) in R for n in names):          # control with a stream of its own (secondary)
        r0 = {n: G(n, c0) / G(n, "rho1") for n in names}
        cl["X0"] = g([G(n, c0) >= CTRL_G_MIN and r0[n] >= CTRL_RET_MIN for n in names if LAY[n]["mid"] == "c"])
        num.update(Ret_control_own_stream=r0, control_between_p_and_r={n: LAY[n]["mid"] == "c" for n in names})
    return cl, num


def pc_verdict(g):
    """Decision table (first matching row).  g: grades of P0, V0, M2, C1, C2, F1, K1."""
    if not ok(g["P0"]):
        return dict(row=1, code="INVALID", text="gate P0 failed; nothing is reported as a result")
    if not ok(g["V0"]):
        return dict(row=2, code="NO_REFERENCE_GAIN", text=f"fewer than two layouts of this size have a gain of at "
                    f"least {ELIG_MIN:g} at rho1 on the test seeds, or none of them has the neighbourhood of p or r "
                    "in the middle; the block is not interpreted for this size")
    if ok(g["C1"]) and ok(g["C2"]):
        return dict(row=3, code="PAIR_SPECIFIC", text="the gain is lost when the odd neighbourhood is that of p or "
                    "of r, with or without contiguous streams, and kept when it is the third neighbourhood")
    if ok(g["F1"]) and ok(g["M2"]):
        return dict(row=4, code="NEIGHBOURHOOD_GENERIC", text="driving the third neighbourhood differently removes "
                    "the gain as much as driving the neighbourhood of p or r differently, although the control "
                    "leaves the features of the pair nearly unperturbed; the loss is not specific to the pair")
    if not ok(g["M2"]):
        return dict(row=5, code="MANIPULATION_FAILED", text="in at least one unit the control perturbs the features "
                    "of the pair by more than the bound, and the control does not keep the gain everywhere; a loss "
                    "under the control may have reached the pair through the chain; the contrast is not interpreted")
    if ok(g["K1"]):
        return dict(row=6, code="CONTIGUITY", text="in every layout with the neighbourhood of p or r in the middle "
                    "the arm with non-contiguous streams keeps the gain and both arms with two contiguous stretches "
                    "lose it; the loss follows the contiguity of the streams, not the pair")
    if ok(g["C1"]):
        return dict(row=7, code="SPLIT_WORSE", text="the arms that separate p from r lose more gain than the "
                    "control in every unit, but in at least one layout the control does not keep the gain; no clean "
                    "attribution")
    if ok(g["C2"]):
        return dict(row=8, code="NO_CONTRAST", text="the control keeps the gain in every layout, but in at least "
                    "one unit an arm that separates p from r is not lower by the required margin")
    return dict(row=9, code="PARTIAL", text="no clean classification; numbers are reported without a claim")


SCOPE_MEMORY = ("in at least one layout the control drives a non-input site outside the pair at least half as "
                "strongly as a split arm drives r, and the gain is kept there: the loss is tied to the pair, not "
                "to any differently driven non-input site")
SCOPE_INPUT = ("control reached no memory site: in no eligible layout does the control drive a non-input site "
               "outside the pair; the result is established against a differently driven pair of inputs only")


def pc_flags(v, cl, s1, units, el, excluded, e1, e2):
    """Flags of a verdict (rows 3-9).  They qualify the wording and never change the code."""
    f = []
    if v["row"] <= 2:
        return f
    if v["code"] == "PAIR_SPECIFIC":
        v["scope"] = SCOPE_MEMORY if ok(cl["C2m"]) else SCOPE_INPUT
        if not ok(cl["C2m"]):
            f.append("control reached no memory site")
    if not ok(s1["M3"]):
        bad = [q["layout"] for q in units["M3"] if q["layout"] in el and not q["holds"]]
        f.append("control perturbs the fielded site less than ODDr (M3) in: " + ", ".join(bad))
    if not ok(s1["M1"]):
        f.append("input-level check M1 failed")
    if e1 != v["code"]:
        f.append(f"estimator-dependent (E1: {e1})")
    if e2 != v["code"]:
        f.append(f"target-set-dependent (E2: {e2})")
    if excluded:
        f.append("layouts without a reference gain excluded: " + ", ".join(excluded))
    return f


# ---------------------------------------------------------------- gate P0
def p0_files(conds):
    """max |difference| between the rho1 files of the gate layout and the replication_specificity files."""
    res = []
    for c in conds:
        for s in GATE_SEEDS:
            old, new = np.load(cd.rs_file(GATE_LAYOUT, c, s)), np.load(FEAT / fname(GATE_LAYOUT, "rho1", c, s))
            res.append((float(np.abs(new["F"] - old["F"]).max()), bool(np.array_equal(new["U"][:, 0], old["u"]))))
    return dict(files=len(res), max_diff=max(r[0] for r in res), input_equal=all(r[1] for r in res),
                ok=bool(max(r[0] for r in res) <= P0_TOL and all(r[1] for r in res)))


def p0_prefix(arg):
    """Re-simulate the first steps of an existing file of an N = 11 parent layout (seeds 0-3)."""
    name, cond, seed = arg
    d = np.load(ii.old_path(name, cond, seed))
    L = rs.LAYOUTS[name]
    A = ii.common(seed)
    U = np.repeat(A[:PREFIX_STEPS, None], len(L["sites"]), axis=1)
    F = rs.make_qrc(L["n"], L["sites"], {} if cond == "zero" else {L["p"]: LAM}).transform_sequence(U)
    return arg, float(np.abs(F - d["F"][:PREFIX_STEPS]).max()), bool(np.array_equal(d["u"], A))


def p0_prefixes(workers):
    args = [(n, c, s) for n in ("H15", "F2") for c in ("zero", "single") for s in range(4)]
    if FAKE:
        args = args[::7]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(p0_prefix, args))
    return dict(files=len(res), max_diff=max(r[1] for r in res), input_equal=all(r[2] for r in res),
                ok=bool(max(r[1] for r in res) <= P0_PREFIX_TOL and all(r[2] for r in res)))


def p0_dense(job):
    """First steps of a stored feature file against an independent dense density-matrix simulation."""
    name, arm, cond, seed = job
    L = LAY[name]
    k = DENSE_STEPS.get(L["n"], PREFIX_STEPS)
    F = np.load(FEAT / fname(*job))["F"][:k]
    D = ii.dense_features_persite(L["n"], L["sites"], fields(name, cond), inputs(name, arm, seed)[0][:k])
    return job, float(np.abs(F - D).max())


def p0_denses(cond, workers):
    """Dense checks at one condition, seed DENSE_SEED: the four primary arms of every N = 9 test layout; at
    N = 11, for memory reasons, one arm per layout (ODDc at zero field, ODDp with the field), one at a time."""
    args9 = [(n, a, cond, DENSE_SEED) for n in TEST9 for a in arms_of(n)[:4]]
    args11 = [(n, odd("c") if cond == "zero" else odd("p"), cond, DENSE_SEED) for n in TEST11]
    if FAKE:
        return dict(files=0, max_diff=0.0, ok=True, skipped="fake data")
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(p0_dense, args9))
    with ProcessPoolExecutor(1) as ex:
        res += list(ex.map(p0_dense, args11))
    return dict(files=len(res), max_diff=max(r[1] for r in res), ok=bool(max(r[1] for r in res) <= P0_PREFIX_TOL))


# ---------------------------------------------------------------- guards
def hashed_files():
    """Files whose sha256 is frozen in predictions.json: the scripts used, the reference file, the
    pre-registration and every tracked file under src/."""
    return HASHED_FIXED + sorted(mp.git("ls-files", "--", "src").split())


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
    for f in [*hashed_files(), *map(str, extra)]:
        if not mp.git("ls-files", "--", f).strip():
            raise SystemExit(f"{f} is not committed")
    return mp.git("rev-parse", "HEAD").strip()


def check_layouts():
    assert sorted(LAY[n]["sites"] for n in TEST9) == sorted(six_input_layouts(9))      # all three of the rule
    r11 = six_input_layouts(11)
    assert len(r11) == 15 and all(LAY[n]["sites"] in r11 for n in TEST11)
    mirror = lambda n, s: tuple(sorted(n - 1 - i for i in s))  # noqa: E731
    for name, par in PARENT.items():                      # a test layout = its parent plus one input of c
        L, P = LAY[name], rs.LAYOUTS[par]
        same = [x for x in L["c"] if tuple(sorted(set(L["sites"]) - {x})) == tuple(P["sites"])]
        mirr = [x for x in L["c"] if tuple(sorted(set(L["sites"]) - {x})) == mirror(P["n"], P["sites"])]
        assert L["n"] == P["n"] and len(same) + len(mirr) == 1, name
        pp, pr = (P["p"], P["replicas"][0]) if same else (P["n"] - 1 - P["p"], P["n"] - 1 - P["replicas"][0])
        assert (L["p"], L["r"]) == (pp, pr) and len(P["replicas"]) == 1, name
    with_parent = [s for s in r11 if any(
        (11, t) in {(v["n"], tuple(v["sites"])) for v in rs.LAYOUTS.values()} or
        (11, mirror(11, t)) in {(v["n"], tuple(v["sites"])) for v in rs.LAYOUTS.values()}
        for t in (tuple(sorted(set(s) - {x})) for x in _layout("x", 11, s)["c"]))]
    assert sorted(with_parent) == sorted(LAY[n]["sites"] for n in TEST11)
    for n in TEST + PILOTS:
        L = LAY[n]
        s, p, r, c = set(L["sites"]), L["p"], L["r"], L["c"]
        assert L["K"] == 6 and p not in s and r not in s and len(c) == 2 and c[1] - c[0] == 1
        assert len({p - 1, p + 1, r - 1, r + 1, *c}) == 6 and {p - 1, p + 1, r - 1, r + 1, *c} == s
        assert L["non"] == [j for j in range(L["n"]) if j not in s] and L["mid"] in "prc"
        assert [contiguous(n, x) for x in "prc"].count(False) == 1
    assert [LAY[n]["order"] for n in TEST] == ["rpc", "cpr", "rcp", "cpr", "rpc"]
    assert [LAY[n]["order"] for n in PILOTS] == ["rpc", "rcp", "rpc"]
    G = LAY[GATE_LAYOUT]
    assert (G["p"], G["r"], G["K"]) == (4, 1, 5) and G["sites"] == rs.LAYOUTS[GATE_LAYOUT]["sites"]
    assert all(cd.rs_file(GATE_LAYOUT, c, s).exists() for c in ("zero", "single") for s in GATE_SEEDS)
    known = {tuple(v["sites"]) for v in rs.LAYOUTS.values()} | {tuple(v["sites"]) for v in ii.LAY.values()}
    assert not any(LAY[n]["sites"] in known for n in TEST + PILOTS)          # no six-input layout was run before
    assert not set(PILOTS) & set(TEST) and not set(SEEDS) & set(PILOT_SEEDS) and set(GATE_SEEDS) <= set(SEEDS)
    assert not {LAY[n]["n"] for n in PILOTS} & {LAY[n]["n"] for n in TEST}
    return json.loads(Path(RS_EVAL).read_text())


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


def constants():
    return dict(SEEDS=list(SEEDS), GATE_SEEDS=list(GATE_SEEDS), RHO=RHO, RHO_X=RHO_X, RHO_0=RHO_0, ELIG_MIN=ELIG_MIN,
                MIN_ELIGIBLE=MIN_ELIGIBLE, D_MIN=D_MIN, D_REL=D_REL, CTRL_G_MIN=CTRL_G_MIN, CTRL_RET_MIN=CTRL_RET_MIN,
                LOSS_MAX=LOSS_MAX, F_REL=F_REL, M_TOL=M_TOL, SPARE_MAX=SPARE_MAX, P_MATCH=P_MATCH, REACH_MIN=REACH_MIN,
                PARTNER_MAX=PARTNER_MAX, U_DIFF_MIN=U_DIFF_MIN, NOISE_DRAWS=NOISE_DRAWS)


# ---------------------------------------------------------------- stage 1
def log_units(units, names, out=None):
    out = out or log
    f = lambda v: "none" if v is None else f"{v:.4f}"  # noqa: E731
    for q in units["M"]:
        if q["layout"] in names:
            out(f"  unit {q['layout']:10s} ODD{q['split']} ({'contiguous' if q['contiguous'] else 'non-contiguous'}) "
                f"against ODDc: all features {q['all_split']:.4f} / {q['all_control']:.4f} (q {q['ratio']:.3f}; M1 "
                f"{'holds' if q['upper'] and q['lower'] else 'FAILS'}); pair {q['pair_split']:.4f} / {q['pair_control']:.4f} "
                f"(spare {q['spare']:.3f}; M2 {'holds' if q['spared'] else 'FAILS'}); share on own sites and bonds "
                f"{q['share_own_split']:.2f} / {q['share_own_control']:.2f}; other features {q['nonown_split']:.4f} / "
                f"{q['nonown_control']:.4f}; non-input sites {q['mem_split']:.4f} / {q['mem_control']:.4f}; non-input "
                f"sites outside the pair {f(q['mem_nonpair_split'])} / {f(q['mem_nonpair_control'])}; ZZ block ratio "
                f"{q['ratio_zz']:.3f}")
    for q in units["M3"]:
        if q["layout"] in names:
            out(f"  M3 {q['layout']:10s} perturbation of the fielded site p: ODDc {q['p_control']:.4f}, ODDr "
                f"{q['p_ODDr']:.4f} (ratio {q['ratio']:.2f}; {'holds' if q['holds'] else 'FAILS'})")
    for q in units["reach"]:
        if q["layout"] in names:
            out(f"  memory class {q['layout']:10s} " + ("no non-input site outside the pair" if q["site"] is None else
                f"site {q['site']} under ODDc {q['site_control']:.4f}, r under ODDr {q['r_ODDr']:.4f} (ratio "
                f"{q['ratio']:.2f}; u(p|site) {f(q.get('u_p_given_site'))})") + f": {'in the class' if q['holds'] else 'not in the class'}")
    for q in units["own_stream"]:
        if q["layout"] in names:
            out(f"  ODDc{RHO_0:g} {q['layout']:10s} ({'c between p and r' if q['c_between'] else 'c at an end'}): pert of p "
                f"{q['p']:.4f}, of r {q['r']:.4f}, of the pair {q['pair']:.4f} ({q['pair_ratio']:.2f} of the split arms); "
                f"u(p|r) {q['u']:.4f}")


def stage1(workers):
    if FAKE and not SCRATCH:
        raise SystemExit("PAIRCTRL_FAKE requires PAIRCTRL_OUT")
    head = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    if PRED.exists():
        raise SystemExit(f"{PRED} exists; stage 1 is run once")
    if not SCRATCH and FEAT.exists() and any(FEAT.iterdir()):
        raise SystemExit(f"{FEAT} is not empty; remove the files of an earlier or interrupted run before stage 1")
    check_layouts()
    js = jobs_of(("zero",))
    wall = run_jobs(js, workers, "stage 1 (zero field)")
    gate = dict(parent_zero_files=p0_files(("zero",)), n11_prefix=p0_prefixes(workers), dense_zero=p0_denses("zero", workers))
    log(f"gate P0 (stage-1 part): {GATE_LAYOUT} rho1 zero files max|diff| {gate['parent_zero_files']['max_diff']:.1e} "
        f"({gate['parent_zero_files']['files']} files); existing H15 and F2 files, {PREFIX_STEPS}-step prefix max|diff| "
        f"{gate['n11_prefix']['max_diff']:.1e} ({gate['n11_prefix']['files']} checks); zero-field files of the test "
        f"layouts against the dense simulation, max|diff| {gate['dense_zero']['max_diff']:.1e} "
        f"({gate['dense_zero']['files']} checks)")
    sc = score_all(js, workers)
    C = {(n, a): cell_stage1(sc, n, a) for n, a in CELLS}
    units = stage1_units(C, TEST)
    grades = {tag: stage1_grades(units, names) for tag, names in SIZES}
    secs = {}
    for j in js:
        secs.setdefault((LAY[j[0]]["n"], LAY[j[0]]["K"]), []).append(float(np.load(FEAT / fname(*j))["secs"]))
    measured = {k: float(np.mean(v)) for k, v in secs.items()}
    s2, dropped, proj = apply_budget(jobs_of(("single",)), measured, wall)
    pred = dict(
        meta=dict(head_at_stage1=head, fake=FAKE, scratch=SCRATCH, sha256={f: mp.sha(f) for f in hashed_files()},
                  lam=LAM, rows_from=W0, workers=workers, constants=constants()),
        gate_stage1=gate, stage1_units=units, stage1_grades_all_layouts=grades,
        budget=dict(limit_s=BUDGET_S, workers_assumed=PLAN_WORKERS, workers_used=workers, contention=CONTENTION,
                    stage1_wall_s=wall, measured_secs_per_job={f"N{k[0]}_K{k[1]}": v for k, v in measured.items()},
                    projection_s=proj, dropped=dropped),
        cells=[C[k] for k in CELLS], jobs=[list(j) for j in s2],
        stage1_feature_sha256={fname(*j): mp.sha(FEAT / fname(*j)) for j in js})
    tmp = OUT / "tmp_predictions.json"
    tmp.write_text(json.dumps(jsonable(pred), indent=1, default=float))
    os.replace(tmp, PRED)
    log_units(units, TEST)
    for tag, names in SIZES:
        log(f"  stage-1 claims {tag} (all layouts; graded again on the eligible layouts in the analysis): "
            + "  ".join(f"{k} {v}" for k, v in grades[tag].items())
            + f"  memory class: {', '.join(memory_class(units, names)) or 'none'}")
    for n in TEST:
        log(f"  u(p|r) {n:10s} " + "  ".join(f"{a} {C[(n, a)]['u_given_r']:.4f}" for a in arms_of(n)))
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
        if sorted(pred["meta"]["sha256"]) != sorted(hashed_files()):
            raise SystemExit("the set of hashed files changed since stage 1")
        for f, h in pred["meta"]["sha256"].items():
            if mp.sha(f) != h:
                raise SystemExit(f"{f} changed since stage 1")
        if pred["meta"]["fake"] != FAKE or (pred["meta"]["scratch"] and not SCRATCH):
            raise SystemExit("predictions.json was written in another mode (fake/scratch)")
        if pred["meta"]["constants"] != jsonable(constants()):
            raise SystemExit("thresholds differ from those frozen in predictions.json")
        for f, h in pred["stage1_feature_sha256"].items():
            if not (FEAT / f).exists() or mp.sha(FEAT / f) != h:
                raise SystemExit(f"stage-1 feature file {f} is missing or differs from the one hashed in stage 1")
    return pred


def stage2(workers):
    pred = load_pred()
    wall = run_jobs([tuple(j) for j in pred["jobs"]], workers, "stage 2 (field 0.1)")
    log(f"stage 2 finished in {wall:.0f}s")


# ---------------------------------------------------------------- analysis
def gain_table(sc, cs, P=None):
    R = {}
    for n, a in cs:
        sd = seeds_of(n)
        if not all((n, a, "single", s) in sc for s in sd):
            continue
        R[(n, a)] = dict(cd.gains(sc, n, a, sd), layout=n, arm=a, u_field=cell_index(sc, n, a, "single")["u_given_r"])
        if P is not None:
            assert abs(R[(n, a)]["B"] - P[(n, a)]["B"]) < 1e-9, (n, a)      # stage-1 numbers are reproduced
            R[(n, a)].update(u=P[(n, a)]["u"], u_given_r=P[(n, a)]["u_given_r"])
    for (n, a), r in R.items():
        r["Ret"] = r["G"] / R[(n, "rho1")]["G"]
    return R


def add_noise(R, cs, workers):
    args = [(n, a, s) for n, a in cs if parse(a)[1] is not None and (n, a) in R for s in seeds_of(n)]
    with ProcessPoolExecutor(workers) as ex:
        for (n, a, s), g in ex.map(noise_gain, args):
            R[(n, a)].setdefault("G_noise_per_seed", []).append(g)
    for r in R.values():
        if "G_noise_per_seed" in r:
            r["G_noise"] = float(np.mean(r["G_noise_per_seed"]))


def pc_block(R, names, units, p0):
    """Eligible layouts, claims, numbers and code of one size.  units: stage-1 per-unit records."""
    el = eligible(R, names)
    s1 = stage1_grades(units, el)
    mem = memory_class(units, el)
    v0 = v0_grade(names, el)
    res = {}
    for key in KEYS:
        cl, num = pc_claims(R, el, key, mem)
        res[key] = dict(claims=cl, numbers=num, verdict=pc_verdict(dict(cl, P0=p0, V0=v0, **s1)))
    per_layout = {}
    for n in el:                                              # descriptive: the table applied to one layout alone
        cl1 = pc_claims(R, [n], "G", mem)[0]
        per_layout[n] = pc_verdict(dict(cl1, P0=p0, V0="pass", **stage1_grades(units, [n])))["code"]
    noise = {f"{n}/{x}": dict(G_AA=R[(n, odd(x))]["G_AA"], G_noise=R[(n, odd(x))]["G_noise"])
             for n in names for x in "cpr" if "G_noise" in R[(n, odd(x))]}
    o = dict(layouts=names, eligible=el, excluded=[n for n in names if n not in el], memory_class=mem,
             reference_gain={n: R[(n, "rho1")]["G"] for n in names}, V0=v0, stage1=s1,
             claims=res["G"]["claims"], numbers=res["G"]["numbers"], verdict=res["G"]["verdict"],
             per_layout_codes_descriptive=per_layout, noise_matched=noise,
             E1=dict(estimator="in-sample", claims=res["G_ins"]["claims"], code=res["G_ins"]["verdict"]["code"]),
             E2=dict(estimator="stream-A targets", claims=res["G_AA"]["claims"], code=res["G_AA"]["verdict"]["code"]))
    flags = pc_flags(o["verdict"], o["claims"], s1, units, el, o["excluded"], o["E1"]["code"], o["E2"]["code"])
    if flags:
        o["verdict"]["flags"] = flags
    return o


def cross_size(pc):
    """Flags of the headline (N = 9) from the N = 11 block, and the wording that the two blocks allow."""
    v9, v11 = pc["N9"]["verdict"], pc["N11"]["verdict"]
    if v9["row"] <= 2:
        return "none (the headline block is not interpreted)"
    if v11["row"] <= 2:
        v9.setdefault("flags", []).append(f"not tested at N=11 ({v11['code']})")
    elif v11["code"] != v9["code"]:
        v9.setdefault("flags", []).append(f"not replicated at N=11 ({v11['code']})")
    if v9["code"] != "PAIR_SPECIFIC":
        return "the wording of the earlier study stays (neighbourhoods of the two units)"
    if v11["code"] == "PAIR_SPECIFIC" and ok(pc["N9"]["claims"]["C2m"]) and ok(pc["N11"]["claims"]["C2m"]):
        return "the loss is tied to the pair, not to any differently driven non-input site (both sizes)"
    return "the loss is tied to the pair as against a differently driven pair of inputs; see the flags"


def analyse(workers=4):
    pred = load_pred()
    if EVAL.exists():
        raise SystemExit(f"{EVAL} exists; the analysis is run once")
    s2 = [tuple(j) for j in pred["jobs"]]
    js = jobs_of(("zero",)) + s2
    missing = [fname(*j) for j in js if not (FEAT / fname(*j)).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} feature files missing, e.g. {missing[:3]}; no evaluation written")
    ev = check_layouts()
    sc = score_all(sorted(js), workers)
    P = {(c["layout"], c["arm"]): c for c in pred["cells"]}
    R = gain_table(sc, CELLS, P)
    add_noise(R, CELLS, workers)
    # gate P0
    ref = np.array(ev["per_seed"][GATE_LAYOUT]["single@0.1"])[list(GATE_SEEDS)]
    worst = float(np.abs(np.array(R[(GATE_LAYOUT, "rho1")]["G_per_seed"]) - ref).max())
    files, dense = p0_files(("zero", "single")), p0_denses("single", workers)
    s1g = pred["gate_stage1"]
    gate = dict(parent_files=files, parent_gain_max_diff=worst, dense_single=dense, stage1=s1g,
                ok=bool(files["ok"] and worst <= P0_GAIN_TOL and dense["ok"] and s1g["n11_prefix"]["ok"]
                        and s1g["dense_zero"]["ok"]))
    p0 = "pass" if gate["ok"] or FAKE else "fail"
    out = dict(gate=gate, dropped=pred["budget"]["dropped"], stage1_grades_all_layouts=pred["stage1_grades_all_layouts"],
               pair_control={tag: pc_block(R, names, pred["stage1_units"], p0) for tag, names in SIZES})
    pc = out["pair_control"]
    out["headline_wording"] = cross_size(pc)
    out["cells"] = [dict(r, **{k: P[key][k] for k in ("pert", "pair_diff") if k in P[key]}) for key, r in R.items()]
    out["zero_only_cells"] = [P[k] for k in CELLS if k not in R]
    out["meta"] = dict(fake=FAKE, scratch=SCRATCH, predictions_sha256=mp.sha(PRED), constants=constants())
    tmp = OUT / "tmp_evaluation.json"
    tmp.write_text(json.dumps(jsonable(out), indent=1, default=float))
    os.replace(tmp, EVAL)
    log("analysis" + (" [FAKE DATA]" if FAKE else ""))
    log(f"  gate P0: {'pass' if gate['ok'] else 'FAIL'} ({GATE_LAYOUT} rho1 files max|diff| {files['max_diff']:.1e}, per-seed "
        f"gains max|diff| {worst:.1e}, H15 and F2 prefix {s1g['n11_prefix']['max_diff']:.1e}, dense simulation zero "
        f"{s1g['dense_zero']['max_diff']:.1e}, single {dense['max_diff']:.1e})")
    print_table(R, CELLS, P)
    log_units(pred["stage1_units"], TEST)
    for tag, names in SIZES:
        log_block(f"{tag}{' (headline)' if tag == 'N9' else ''}", pc[tag])
    log(f"  wording allowed: {out['headline_wording']}")
    log(f"wrote {EVAL}")


def log_block(title, o, out=None):
    out = out or log
    num = o["numbers"]
    out(f"  {title}: eligible {', '.join(o['eligible']) or 'none'}" + (f"; excluded {', '.join(o['excluded'])}" if o["excluded"] else "")
        + f"; memory class {', '.join(o['memory_class']) or 'none'}"
        + f"  V0 {o['V0']}  " + "  ".join(f"{k} {v}" for k, v in o["stage1"].items()))
    out("      " + "  ".join(f"{k} {v}" for k, v in o["claims"].items()) + f"  E1 {o['E1']['code']}  E2 {o['E2']['code']}")
    out("      contrast " + "  ".join(f"{k} {v:+.3f}{'' if num['contiguous'][k] else '*'}" for k, v in num["contrast"].items())
        + " | Ret(ODDc) " + "  ".join(f"{v:.2f}" for v in num["Ret_control"].values())
        + " | Ret(split) " + "  ".join(f"{v:.2f}" for v in num["Ret_split"].values())
        + (" | Ret(escalated ODDc) " + "  ".join(f"{v:.2f}" for v in num["Ret_control_escalated"].values())
           if "Ret_control_escalated" in num else "")
        + (" | Ret(ODDc with a stream of its own) " + "  ".join(f"{v:.2f}{'^' if num['control_between_p_and_r'][n] else ''}"
                                                              for n, v in num["Ret_control_own_stream"].items())
           + " (^ = c between p and r)" if "Ret_control_own_stream" in num else "") + f" | S1 {num['S1_holding']}/{num['S1_units']}"
        + "   (* = split arm with non-contiguous streams)")
    out("      per-layout codes (descriptive): " + "  ".join(f"{n} {c}" for n, c in o["per_layout_codes_descriptive"].items()))
    out(f"      verdict row {o['verdict']['row']}: {o['verdict']['code']}: {o['verdict']['text']}"
        + (f"; {o['verdict']['scope']}" if "scope" in o["verdict"] else "")
        + "".join(f" [{f}]" for f in o["verdict"].get("flags", [])))


def print_table(R, cs, P, out=None):
    out = out or log
    for n, a in cs:
        if (n, a) in R:
            r = R[(n, a)]
            pt = P[(n, a)].get("pert")
            x = parse(a)[0]
            kind = "" if pt is None else ("split" if x in SPLIT else "alike") + (", contiguous" if contiguous(n, x) else ", non-contiguous")
            out(f"  {n:10s} {a:9s} u(p|r) {P[(n, a)]['u_given_r']:.4f}  M {r['M']:3d}  zero-field total {P[(n, a)]['base']:.3f} "
                f"(stream-A targets {P[(n, a)]['base_AA']:.3f})  B {r['B']:.3f}  "
                f"G {r['G']:+.3f} (se {r['G_se']:.3f})  Ret {r['Ret']:+.2f}  G_AA {r['G_AA']:+.3f}  G_ins {r['G_ins']:+.3f}"
                + (f"  G_noise {r['G_noise']:+.3f}" if "G_noise" in r else "")
                + (f"  pert from rho1: all {pt['all']:.4f} pair {pt['pair']:.4f}  [{kind}]" if pt else ""))
        else:
            out(f"  {n:10s} {a:9s} u(p|r) {P[(n, a)]['u_given_r']:.4f}  M {P[(n, a)]['M']:3d}  B {P[(n, a)]['B']:.3f}  "
                f"(single not run)  pert from rho1: all {P[(n, a)]['pert']['all']:.4f} pair {P[(n, a)]['pert']['pair']:.4f}")


# ---------------------------------------------------------------- pilot (scratch only)
def pilot(workers):
    """Calibration on the pilot layouts and pilot seeds.  Nothing of this enters the test."""
    if not SCRATCH or FAKE:
        raise SystemExit("--pilot runs in scratch mode only (set PAIRCTRL_OUT), without PAIRCTRL_FAKE")
    OUT.mkdir(parents=True, exist_ok=True)
    check_layouts()
    js = jobs_of(("zero", "single"), PILOT_CELLS)
    run_jobs(js, workers, "pilot")
    sc = score_all(js, workers)
    P = {k: cell_stage1(sc, *k) for k in PILOT_CELLS}
    R = gain_table(sc, PILOT_CELLS, P)
    add_noise(R, PILOT_CELLS, workers)
    print_table(R, PILOT_CELLS, P)
    for k in PILOT_CELLS:
        if "pert" in P[k]:
            v = P[k]["pert"]
            log(f"  {k[0]:10s} {k[1]:9s} pair difference {P[k]['pair_diff']:.4f}  pert from rho1: p {v['p']:.4f} r {v['r']:.4f} "
                f"pair {v['pair']:.4f} all {v['all']:.4f} zz {v['zz']:.4f} own {v['own']:.4f} share_own {v['share_own']:.3f} "
                f"nonown {v['nonown']:.4f} mem {v['mem']:.4f} mem_nonpair {v['mem_nonpair'] if v['mem_nonpair'] is None else round(v['mem_nonpair'], 4)} sites "
                + " ".join(f"{y:.3f}" for y in v["sites"]))
    units = stage1_units(P, PILOTS)
    log_units(units, PILOTS)
    res = dict(cells=[dict(r, **P[k]) for k, r in R.items()], stage1_units=units, blocks={})
    for n in PILOTS:
        for q in units["M"]:
            if q["layout"] == n:
                x = q["split"]
                ps = {k: np.array(P[(n, odd(x))]["pert_per_seed"][k]) / np.array(P[(n, odd("c"))]["pert_per_seed"][k])
                      for k in ("all", "pair")}
                d = np.array(R[(n, odd("c"))]["G_per_seed"]) - np.array(R[(n, odd(x))]["G_per_seed"])
                dx = np.array(R[(n, odd("c", RHO_X))]["G_per_seed"]) - np.array(R[(n, odd(x))]["G_per_seed"])
                log(f"  {n} ODDc minus ODD{x}: all-feature ratio per seed {ps['all'].min():.3f}..{ps['all'].max():.3f}; "
                    f"pair ratio control/split per seed {(1 / ps['pair']).min():.3f}..{(1 / ps['pair']).max():.3f}; contrast "
                    f"{d.mean():+.3f} (per seed {d.min():+.3f}..{d.max():+.3f}, sd {d.std(ddof=1):.3f}); escalated control "
                    f"{dx.mean():+.3f} (per seed {dx.min():+.3f}..{dx.max():+.3f})")
        o = pc_block(R, [n], units, "pass")
        res["blocks"][n] = o
        log_block(f"pilot {n} alone (V0 needs two layouts and is not met by construction)", o)
    o = pc_block(R, PILOTS, units, "pass")
    res["blocks"]["all"] = o
    log_block("pilot, the three layouts together", o)
    (OUT / "pilot.json").write_text(json.dumps(jsonable(res), indent=1, default=float))
    for n in PILOTS:
        secs = [float(np.load(FEAT / fname(*j))["secs"]) for j in js if j[0] == n]
        log(f"pilot {n}: {len(secs)} jobs, {np.mean(secs):.1f} s per job")
    log(f"wrote {OUT / 'pilot.json'}")


# ---------------------------------------------------------------- self-test and listing
def selftest():
    r = np.random.default_rng(1000)
    # 0. layouts, cells, jobs
    check_layouts()
    j1, j2 = jobs_of(("zero",)), jobs_of(("single",))
    assert len(CELLS) == 29 and (len(j1), len(j2)) == (228, 228), (len(CELLS), len(j1), len(j2))
    assert all((odd("c", RHO_0) in arms_of(n)) == (LAY[n]["n"] == 9) for n in TEST)
    assert all(LAY[a[0]]["n"] <= LAY[b[0]]["n"] for a, b in zip(j1, j1[1:]))
    assert [(LAY[n]["p"], LAY[n]["r"], LAY[n]["c"], LAY[n]["mid"]) for n in TEST + PILOTS] == [
        (4, 1, (6, 7), "p"), (3, 6, (0, 1), "p"), (6, 1, (3, 4), "c"), (5, 8, (0, 1), "p"), (5, 2, (7, 8), "p"),
        (4, 1, (6, 7), "p"), (6, 1, (3, 4), "c"), (4, 1, (6, 7), "p")]
    assert len(jobs_of(("zero", "single"), PILOT_CELLS)) == 384
    assert own_cols("N9_023567", "c") == [6, 7, 15, 16, 24, 25, 32, 33, 34]       # sites 6, 7; bonds 5-6, 6-7, 7-8
    assert all(u[0] in TEST11 and u[2] == "single" and u[1] == odd("c", RHO_X) for _, unit in drop_units() for u in unit)
    print(f"layout checks passed: the three six-input layouts of the rule at N=9, the two of fifteen at N=11 that "
          f"extend an existing layout; {len(CELLS)} cells, {len(j1)} + {len(j2)} jobs; pilot layouts and seeds "
          f"disjoint from the test")
    # 1. streams
    for name in TEST + PILOTS:
        L = LAY[name]
        A, V = ii.common(1000), private(1000)
        at = {j: k for k, j in enumerate(L["sites"])}
        U1 = inputs(name, "rho1", 1000)[0]
        assert np.array_equal(U1, np.repeat(A[:, None], 6, axis=1))
        for rho in (RHO, RHO_X, 0.5, 0.0):
            mix = np.sqrt(rho) * A + np.sqrt(1 - rho) * V
            U = {}
            for x in "prc":
                U[x], S, lab = inputs(name, odd(x, rho), 1000)
                assert lab == ["A", "v1"] and np.array_equal(S[:, 0], A) and np.array_equal(S[:, 1], V)
                want = {at[j] for j in odd_sites(name, x)}
                assert all(np.array_equal(U[x][:, k], mix if k in want else A) for k in range(6)), (name, x, rho)
                assert sorted(U[x].sum(0).tolist()) == sorted(U["p"].sum(0).tolist())   # same streams, same counts
                runs = 1 + sum(1 for a, b in zip(range(5), range(1, 6)) if (a in want) != (b in want))
                assert runs == (2 if contiguous(name, x) else 3), (name, x)             # stretches along the chain
            fl = [at[j] for j in (L["p"] - 1, L["p"] + 1, L["r"] - 1, L["r"] + 1)]
            assert all(np.array_equal(U["c"][:, k], A) for k in fl)                     # control: p and r alike
            for x in SPLIT:                                # one site of the pair on mix (both flanks), the other on A
                assert sum(np.array_equal(U[x][:, k], mix) for k in fl) == 2
                assert np.array_equal(U[x][:, at[odd_sites(name, x)[0]]], U[x][:, at[odd_sites(name, x)[1]]])
            if 0 < rho < 1:
                cc = np.corrcoef(np.c_[A, mix].T)[0, 1]
                assert abs(cc - np.sqrt(rho)) < 0.03 and abs(mix.var() - 1 / 3) < 0.03
        for x in "prc":                                    # rho = 1 through inputs() is the single-input matrix, exactly
            assert np.array_equal(inputs(name, odd(x, 1), 1000)[0], U1), (name, x)
    assert abs(np.corrcoef(ii.common(1000), private(1000))[0, 1]) < 0.06
    assert not np.array_equal(private(1000), cd.flank_streams(1000, 0.5)[1][:, 0])     # a new private stream
    print("stream checks passed: ODDp, ODDr and ODDc use the same two streams on the same number of inputs and "
          "differ only in the odd neighbourhood; two stretches when it lies at an end, three when in the middle; "
          "rho=1 through inputs() gives the single-input matrix exactly in every arm")
    # 2. estimator: equal to capacities() of n11_replica2
    d = np.load(cd.rs_file("N9_0135", "single", 0))
    ref = m.capacities(d["F"], d["u"], 1)["xfit"]["IPC2"]
    one = ii.score(d["F"], d["u"][:, None], ["A"], 0)
    S2 = np.c_[d["u"], private(0)]
    two = ii.score(d["F"], S2, ["A", "v1"], 0)
    assert abs(one["tot"] - ref) < 1e-10 and one["M"] == 36 and abs(two["comp"]["AA"] - ref) < 1e-10
    assert two["M"] == 136 and set(two["comp"]) == {"AA", "Av", "vs"}
    Y, comp = ii.targets(S2, ["A", "v1"])
    assert {k: comp.count(k) for k in set(comp)} == dict(AA=36, Av=64, vs=36)
    pick = [3, 60, 120]
    Fs = np.concatenate([Y[:, pick] + 0.05 * r.normal(size=(T, 3)), r.normal(size=(T, 20))], 1)
    cp = ii.caps(Fs, Y)
    assert cp[pick].min() > 0.95 and np.delete(cp, pick).max() < 0.05
    print(f"estimator checks passed: equals capacities() of n11_replica2 on one source (diff {abs(one['tot'] - ref):.1e}) "
          f"and on the stream-A component of the 136-target set (diff {abs(two['comp']['AA'] - ref):.1e}); "
          f"targets of the unused source sum to {two['tot'] - two['comp']['AA']:.3f} on rho=1 features")
    # 3. perturbation measure on synthetic numbers
    n = 5
    F1 = r.normal(size=(600, 4 * n - 1))
    F2 = F1.copy()
    F2[:, mp.cols(n, 2)] += 0.1 * r.normal(size=(600, 3))
    pf = cd.pert_profile(F2, F1, dict(n=n, p=2, r=3))
    assert abs(pf["p"] - 0.1) < 0.01 and pf["r"] == 0.0 and abs(pf["pair"] - 0.1 / np.sqrt(2)) < 0.01
    assert abs(pf["all"] - 0.1 * np.sqrt(3 / 19)) < 0.005 and pf["zz"] == 0.0
    # 4. per-site inputs against an independent dense density-matrix simulation (30 steps, throwaway seed)
    name = PILOTS[0]
    L = LAY[name]
    for arm, cond, alt in ((odd("p"), "single", odd("r")), (odd("r"), "single", odd("c")),
                           (odd("c"), "zero", odd("p")), (odd("c", RHO_X), "single", odd("p", RHO_X))):
        U = inputs(name, arm, 1001)[0][:30]
        other = inputs(name, alt, 1001)[0][:30]
        h = fields(name, cond)
        a = simulate(name, cond, U)
        err = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], h, U)).max())
        swapped = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], h, other)).max())
        same_in = float(np.abs(a - rs._dense_features(L["n"], L["sites"], h, ii.common(1001)[:30])).max())
        wrong = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], {L["r"]: LAM}, U)).max())
        print(f"per-site inputs vs density matrix  {name} {arm:8s} {cond:6s}: max|diff| = {err:.2e}  "
              f"(inputs of {alt} {swapped:.1e}, identical inputs {same_in:.1e}, field on r {wrong:.1e})")
        assert err < 1e-9 and min(swapped, same_in, wrong) > 1e-4
    # 5. the simulation path reproduces existing feature files bit for bit (gate layout, full length) and the
    #    first steps of existing files of the N = 11 parents
    for cond, seed in (("zero", 4), ("single", 5)):
        U, S, lab = inputs(GATE_LAYOUT, "rho1", seed)
        d = np.load(cd.rs_file(GATE_LAYOUT, cond, seed))
        F = simulate(GATE_LAYOUT, cond, U)
        print(f"rho1 on {GATE_LAYOUT} reproduces {cd.rs_file(GATE_LAYOUT, cond, seed).name}: bit-for-bit "
              f"{np.array_equal(F, d['F'])}, max|diff| = {np.abs(F - d['F']).max():.1e}")
        assert np.array_equal(F, d["F"]) and np.array_equal(d["u"], S[:, 0])
    for arg in (("H15", "zero", 1), ("H15", "single", 2), ("F2", "zero", 0), ("F2", "single", 3)):
        _, err, eq = p0_prefix(arg)
        print(f"existing {arg[0]} file {str(ii.old_path(*arg)):58s} {PREFIX_STEPS}-step prefix: max|diff| = {err:.1e}")
        assert err <= P0_PREFIX_TOL and eq
    # 6. grading, manipulation checks, eligibility, decision table, budget rule on synthetic numbers
    assert grade([1] * 6, allow=False) == "pass" and grade([1] * 5 + [0], allow=False) == "fail"
    assert grade([1] * 47 + [0], allow=False) == "fail" and grade([], allow=False) == "no units" and not ok("no units")
    base = dict(P0="pass", V0="pass", M2="pass", C1="pass", C2="pass", F1="fail", K1="fail")
    v = lambda **k: pc_verdict(dict(base, **k))["code"]  # noqa: E731
    fr = dict(C1="fail", C2="fail", F1="pass")
    kk = dict(C1="fail", C2="fail", K1="pass")
    assert v() == "PAIR_SPECIFIC" and v(P0="fail") == "INVALID" and v(V0="fail") == "NO_REFERENCE_GAIN"
    assert v(P0="fail", V0="fail", M2="fail") == "INVALID" and v(M2="fail") == "PAIR_SPECIFIC"
    assert v(**fr) == "NEIGHBOURHOOD_GENERIC" and v(M2="fail", **fr) == "MANIPULATION_FAILED"
    assert v(**kk) == "CONTIGUITY" and v(M2="fail", **kk) == "MANIPULATION_FAILED" and v(K1="no units", C1="fail") == "NO_CONTRAST"
    assert v(C2="fail") == "SPLIT_WORSE" and v(C1="fail") == "NO_CONTRAST" and v(C1="fail", C2="fail") == "PARTIAL"
    assert v(C2="fail", M2="fail") == "MANIPULATION_FAILED" and v(C1="fail", M2="fail") == "MANIPULATION_FAILED"
    assert [pc_verdict(dict(base, **k))["row"] for k in (dict(P0="fail"), dict(V0="fail"), {}, fr, dict(M2="fail", C2="fail"),
            kk, dict(C2="fail"), dict(C1="fail"), dict(C1="fail", C2="fail"))] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    for combo in itertools.product(("pass", "fail"), repeat=7):                # every combination gives one row
        assert 1 <= pc_verdict(dict(zip(base, combo)))["row"] <= 9
    mk = lambda g: dict(G=g, G_per_seed=[g] * 8)  # noqa: E731
    R = {(n, "rho1"): mk(0.8) for n in TEST9}
    R.update({(n, odd("c")): mk(0.7) for n in TEST9})
    R.update({(n, odd(x)): mk(0.02) for n in TEST9 for x in SPLIT})
    cl, num = pc_claims(R, TEST9)
    assert {k: cl[k] for k in ("C1", "C2", "F1", "L1", "K1", "C1n", "C1c", "S1", "C2m")} == dict(
        C1="pass", C2="pass", F1="fail", L1="pass", K1="fail", C1n="pass", C1c="pass", S1="pass", C2m="no units")
    assert "X1" not in cl and "X0" not in cl and pc_claims(R, TEST9, mem=TEST9[:1])[0]["C2m"] == "pass"
    assert num["S1_units"] == 48 and len(num["contrast"]) == 6 and list(num["contiguous"].values()) == [False, True, False, True, True, True]
    assert list(num["control_contiguous"].values()) == [True, True, False]
    R[(TEST9[1], odd("r"))] = mk(0.7 - D_MIN + 0.01)
    assert pc_claims(R, TEST9)[0]["C1"] == "fail" and pc_claims(R, TEST9)[0]["C1n"] == "pass"   # one unit fails the claim
    R[(TEST9[1], odd("r"))] = mk(0.7 - D_REL * 0.8 + 0.01)                 # absolute margin met, relative missed
    cl = pc_claims(R, TEST9)[0]
    assert (cl["C1"], cl["C1c"], cl["L1"]) == ("fail", "fail", "fail")
    R[(TEST9[1], odd("r"))] = mk(0.02)
    R[(TEST9[2], odd("c"))] = mk(0.8 * CTRL_RET_MIN - 0.01)
    cl = pc_claims(R, TEST9, mem=TEST9[:1])[0]
    assert (cl["C2"], cl["C2m"]) == ("fail", "pass") and pc_claims(R, TEST9, mem=TEST9[2:])[0]["C2m"] == "fail"
    R[(TEST9[2], odd("c"))] = dict(G=0.7, G_per_seed=[0.7] * 7 + [0.0])
    assert pc_claims(R, TEST9)[0]["S1"] == "fail" and pc_claims(R, TEST9)[1]["S1_holding"] == 46
    R.update({(n, odd("c")): mk(0.03) for n in TEST9})
    cl = pc_claims(R, TEST9)[0]
    assert (cl["C1"], cl["C2"], cl["F1"], cl["K1"]) == ("fail", "fail", "pass", "fail")
    R.update({(n, odd("c")): mk(0.8 * LOSS_MAX - 0.01) for n in TEST9})       # control at Ret 0.24, split arms at 0.025
    assert pc_claims(R, TEST9)[0]["F1"] == "pass"
    R[(TEST9[0], odd("c"))] = mk(0.8 * LOSS_MAX + 0.01)                       # one control above the F1 bound
    assert pc_claims(R, TEST9)[0]["F1"] == "fail"
    R[(TEST9[0], odd("c"))] = mk(0.03)
    R[(TEST9[0], odd("p"))] = mk(0.03 - 0.8 * F_REL - 0.01)                   # a split arm far below the control
    assert pc_claims(R, TEST9)[0]["F1"] == "fail"
    R[(TEST9[0], odd("p"))] = mk(0.02)
    R.update({(n, odd("c")): mk(0.03) for n in TEST9})
    R.update({(n, odd(LAY[n]["mid"])): mk(0.6) for n in TEST9 if LAY[n]["mid"] in SPLIT})   # contiguity pattern
    cl = pc_claims(R, TEST9)[0]
    assert (cl["C1"], cl["F1"], cl["K1"]) == ("fail", "fail", "pass") and pc_claims(R, TEST9[2:])[0]["K1"] == "no units"
    R.update({(n, odd("c", RHO_X)): mk(0.4) for n in TEST9})
    assert pc_claims(R, TEST9)[0]["X1"] == "fail" and pc_claims(R, TEST9[2:])[0]["X1"] == "pass"
    R.update({(n, odd("c", RHO_0)): mk(0.45) for n in TEST9})             # X0: one unit, the layout with c in the middle
    cl, num = pc_claims(R, TEST9)
    assert cl["X0"] == "pass" and pc_claims(R, TEST9[:2])[0]["X0"] == "no units" and num["control_between_p_and_r"][TEST9[2]]
    R[(TEST9[2], odd("c", RHO_0))] = mk(0.8 * CTRL_RET_MIN - 0.01)
    assert pc_claims(R, TEST9)[0]["X0"] == "fail"
    R[(TEST9[0], "rho1")] = mk(ELIG_MIN - 0.01)                           # eligibility and V0
    assert eligible(R, TEST9) == TEST9[1:] and v0_grade(TEST9, TEST9[1:]) == "pass"
    assert v0_grade(TEST9, TEST9[2:]) == "fail" and v0_grade(TEST9, [TEST9[2], TEST9[2]]) == "fail"
    assert v0_grade(TEST11, TEST11) == "pass" and v0_grade(TEST11, TEST11[:1]) == "fail"
    assert abs(ELIG_MIN * D_REL - D_MIN) < 1e-12 and abs(ELIG_MIN * CTRL_RET_MIN - CTRL_G_MIN) < 1e-12

    def pt(name, a, b, pp=0.012, rr=0.001, far=0.0):
        sites = [0.0] * LAY[name]["n"]
        for t in LAY[name]["non"]:
            sites[t] = pp if t == LAY[name]["p"] else rr if t == LAY[name]["r"] else far
        return dict(all=a, pair=b, own=0.1, zz=0.1, p=pp, r=rr, sites=sites, share_own=0.9, nonown=0.03, mem=0.02,
                    mem_nonpair=far)

    C = {}
    for n in TEST:
        C[(n, "rho1")] = dict(u_given_r=0.004)
        C[(n, odd("c"))] = dict(pert=pt(n, 0.10, 0.01, far=0.16 * REACH_MIN + 0.001 if n == TEST9[0] else 0.003), u_given_r=0.005)
        C[(n, odd("p"))] = dict(pert=pt(n, 0.10 * (1 + M_TOL - 0.01), 0.11, pp=0.15), u_given_r=0.0051 + U_DIFF_MIN)
        C[(n, odd("r"))] = dict(pert=pt(n, 0.10 * (1 - M_TOL + 0.01), 0.01 / SPARE_MAX + 0.001, pp=0.012 / P_MATCH - 1e-4, rr=0.16),
                                u_given_r=0.045)
    for n in TEST9:
        C[(n, odd("c", RHO_0))] = dict(pert=pt(n, 0.8, 0.08, pp=0.08, rr=0.08), u_given_r=0.005)
    un = stage1_units(C, TEST)
    assert len(un["M"]) == 10 and len(un["D0"]) == 5 and len(un["D2"]) == 10 and len(un["M3"]) == 5 and len(un["reach"]) == 5
    assert len(un["own_stream"]) == 3 and abs(un["own_stream"][0]["pair_ratio"] - 0.08 / np.mean([0.11, 0.01 / SPARE_MAX + 0.001])) < 1e-12
    assert set(stage1_grades(un, TEST9).values()) == {"pass"} and set(stage1_grades(un, TEST11).values()) == {"pass"}
    assert memory_class(un, TEST) == TEST9[:1] and memory_class(un, TEST9[1:]) == [] and un["reach"][0]["site"] == 8
    assert all(k in un["M"][0] for k in ("share_own_split", "nonown_control", "mem_split", "mem_nonpair_control"))
    C[(TEST9[0], odd("c"))]["pert"]["sites"][8] = 0.16 * REACH_MIN - 0.001
    assert memory_class(stage1_units(C, TEST), TEST) == []
    C[("N9_012457", odd("r"))]["pert"]["p"] = 0.012 / P_MATCH + 1e-4          # ODDr reaches p more than the control
    g = stage1_grades(stage1_units(C, TEST), TEST9)
    assert (g["M3"], g["M1"], g["M2"]) == ("fail", "pass", "pass")
    C[("N9_012457", odd("p"))]["pert"]["all"] = 0.10 * (1 + M_TOL + 0.01)
    g = stage1_grades(stage1_units(C, TEST), TEST9)
    assert (g["M1"], g["M2"]) == ("fail", "pass")
    assert stage1_grades(stage1_units(C, TEST), ["N9_023567", "N9_023457"])["M1"] == "pass"     # graded on eligible layouts
    assert stage1_grades(stage1_units(C, TEST), TEST11)["M1"] == "pass"
    C[("N9_012457", odd("p"))]["pert"]["all"] = 0.10 * (1 - M_TOL - 0.01)
    assert stage1_grades(stage1_units(C, TEST), TEST9)["M1"] == "fail"
    C[("N9_012457", odd("c"))]["pert"]["pair"] = 0.11 * SPARE_MAX + 0.001
    C[("N9_012457", odd("c"))]["u_given_r"] = PARTNER_MAX + 0.001
    un = stage1_units(C, TEST)
    g = stage1_grades(un, TEST9)
    assert (g["M2"], g["D1"], g["D2"], g["D0"]) == ("fail", "fail", "fail", "pass")
    # flags and wording
    vd = lambda **k: pc_verdict(dict(base, **k))  # noqa: E731
    w = vd()
    f = pc_flags(w, dict(C2m="no units"), g, un, TEST9, [], "PAIR_SPECIFIC", "PAIR_SPECIFIC")
    assert f == ["control reached no memory site", "control perturbs the fielded site less than ODDr (M3) in: N9_012457",
                 "input-level check M1 failed"] and w["scope"] == SCOPE_INPUT
    w = vd()
    allpass = dict(M1="pass", M2="pass", M3="pass")
    assert pc_flags(w, dict(C2m="pass"), allpass, un, TEST9, [], "PAIR_SPECIFIC", "PAIR_SPECIFIC") == [] and w["scope"] == SCOPE_MEMORY
    assert pc_flags(vd(), dict(C2m="pass"), allpass, un, TEST9[1:], TEST9[:1], "PARTIAL", "NO_CONTRAST") == [
        "estimator-dependent (E1: PARTIAL)", "target-set-dependent (E2: NO_CONTRAST)",
        "layouts without a reference gain excluded: N9_023567"]
    w = vd(V0="fail")
    assert pc_flags(w, dict(C2m="no units"), g, un, [], TEST9, "x", "y") == [] and "scope" not in w
    blk = lambda c2m="pass", **k: dict(verdict=vd(**k), claims=dict(C2m=c2m))  # noqa: E731
    pcx = dict(N9=blk(), N11=blk())
    assert cross_size(pcx).startswith("the loss is tied to the pair, not to any") and "flags" not in pcx["N9"]["verdict"]
    pcx = dict(N9=blk(), N11=blk("no units"))
    assert cross_size(pcx).startswith("the loss is tied to the pair as against") and "flags" not in pcx["N9"]["verdict"]
    pcx = dict(N9=blk("no units"), N11=blk())
    assert cross_size(pcx).startswith("the loss is tied to the pair as against")
    pcx = dict(N9=blk(), N11=blk(V0="fail"))
    assert cross_size(pcx).startswith("the loss is tied to the pair as against")
    assert pcx["N9"]["verdict"]["flags"] == ["not tested at N=11 (NO_REFERENCE_GAIN)"]
    pcx = dict(N9=blk(), N11=blk(C1="fail"))
    cross_size(pcx)
    assert pcx["N9"]["verdict"]["flags"] == ["not replicated at N=11 (NO_CONTRAST)"]
    pcx = dict(N9=blk(C1="fail"), N11=blk())
    assert cross_size(pcx).startswith("the wording of the earlier study stays")
    pcx = dict(N9=blk(P0="fail"), N11=blk(P0="fail"))
    assert cross_size(pcx).startswith("none") and "flags" not in pcx["N9"]["verdict"]
    js, dropped, proj = apply_budget(j2, EST, CONTENTION * est_secs(j1) / PLAN_WORKERS)
    assert not dropped and len(js) == 228 and proj < BUDGET_S
    slow = {key: 3.6 * t for key, t in EST.items()}
    js, dropped, proj = apply_budget(j2, slow, CONTENTION * est_secs(j1, slow) / PLAN_WORKERS)
    assert dropped == [drop_units()[0][0]] and len(js) == 228 - 16
    assert all((j in js) == (j[:3] not in drop_units()[0][1]) for j in j2)
    assert jsonable(dict(a={0.98: np.float64(1.0)})) == {"a": {"0.98": 1.0}}
    assert sorted(hashed_files())[-1].startswith("src/") and PREREG in hashed_files() and cd.SELF in hashed_files()
    print("perturbation-measure, grading, manipulation-check, memory-class, eligibility, decision-table, flag, wording, "
          "budget-rule and hashed-file checks passed")
    print("selftest passed")


def list_design():
    check_layouts()
    print("layout       N  inputs          p  r  c     order  arms")
    for name in [GATE_LAYOUT] + TEST + PILOTS:
        L = LAY[name]
        note = "   (gate only)" if name == GATE_LAYOUT else "   (pilot only)" if name in PILOTS else ""
        print(f"{name:11s} {L['n']:2d}  {'-'.join(map(str, L['sites'])):14s} {L['p']:2d} {L['r']:2d}  "
              f"{','.join(map(str, L['c'])):5s} {L.get('order', '-'):5s}  " + " ".join(arms_of(name)) + note)
    for name in TEST:
        L = LAY[name]
        for x in "prc":
            U, S, lab = inputs(name, odd(x), 1000)
            tag = ["A" if np.array_equal(U[:, k], S[:, 0]) else "mix" for k in range(L["K"])]
            print(f"  {name:10s} ODD{x}: " + " ".join(f"{j}:{t}" for j, t in zip(L["sites"], tag))
                  + f"   [{'p and r driven differently' if x in SPLIT else 'p and r driven alike'}, "
                  + f"{'two contiguous stretches' if contiguous(name, x) else 'non-contiguous'}]")
    j1, j2 = jobs_of(("zero",)), jobs_of(("single",))
    tot = 0.0
    for tag, js in (("stage 1 (zero)", j1), ("stage 2 (single)", j2)):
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
    print("thresholds: " + json.dumps(jsonable(constants())))
    if PRED.exists():
        pred = load_pred(check=False)
        js = [tuple(j) for j in pred["jobs"]]
        print(f"stage 2 (from {PRED}): {len(js)} jobs, {sum(1 for j in js if not (FEAT / fname(*j)).exists())} to run; "
              f"dropped: {pred['budget']['dropped'] or 'none'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    for flag in ("stage1", "stage2", "analyse", "selftest", "list", "pilot"):
        ap.add_argument("--" + flag, action="store_true")
    a = ap.parse_args()
    if not Path(SELF).exists():
        raise SystemExit("run from the repository root")
    if a.selftest:
        selftest()
    elif a.list:
        list_design()
    elif a.pilot:
        pilot(a.workers)
    elif a.stage1:
        stage1(a.workers)
    elif a.stage2:
        stage2(a.workers)
    elif a.analyse:
        analyse(a.workers)
    else:
        ap.print_help()
