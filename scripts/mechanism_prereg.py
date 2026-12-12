"""Pre-registered test of the near-duplicate-partner mechanism
(pre-registration: results/mechanism_prereg/PREREGISTRATION.md).

Hypothesis: at lambda=0.1 a z field on one non-input site s raises IPC2 if and only if s has a near-duplicate
partner at zero field, as measured by a fixed similarity index computed from lambda=0 features only; equal
same-sign fields on s and its partner cancel the gain; a same-sign field on a non-partner does not.

Model, features and estimator are those of scripts/replication_specificity.py (imported): open XXZ chain,
J=1, Delta=0.5, tau=theta=1, T=2000, reset injection of the same input on all input sites, readout X, Y, Z
per site and ZZ per bond, capacities() of scripts/n11_replica2.py (xfit, delays 1-8, ridge 1e-3, washout 100).

Two-stage protocol:
  --stage1   zero-field runs of all new layouts (seeds 0-3), verification of every reused file, similarity
             index, classes, units, budget decision, full stage-2 job list -> predictions.json.
             No capacity is computed.
  --stage2   all lambda=0.1 jobs listed in predictions.json (skips existing files, atomic writes).
             Refuses to start unless predictions.json is committed and scripts/, src/ are unchanged.
  --analyse  evaluates the claims -> evaluation.json.  Refuses while any job file is missing.
  --selftest propagator and features against dense expm / density matrix, layout enumeration, index code.
  --list     layouts, index of the existing layouts, job counts and compute estimate.
  --smoke    one real N=7 job on throwaway seed 1000, scratch mode only.

Scratch mode: with the environment variable MECH_PREREG_OUT set, all output goes to that directory and the
git guards are skipped.  With MECH_PREREG_FAKE=1 (scratch mode only) the simulation is replaced by random
numbers so that the three stages can be exercised end to end without producing any real result.

Condition labels: "zero", or "f" + the field sites joined by "_" (field +0.1 on each), e.g. f4, f4_5.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"  # one core per worker; must be set before numpy is imported

import numpy as np  # noqa: E402

sys.path.insert(0, "scripts")
import replication_specificity as rs  # noqa: E402  (make_qrc, make_propagator, layouts of the earlier study)

m = rs.m
T, LAM = rs.T, 0.1
SEEDS = (0, 1, 2, 3)
W0 = m.MAX_DELAY + m.WASHOUT  # first row used by the capacity estimator (108)
REPO_OUT = Path("results/mechanism_prereg")
SCRATCH = "MECH_PREREG_OUT" in os.environ
OUT = Path(os.environ["MECH_PREREG_OUT"]) if SCRATCH else REPO_OUT
FAKE = os.environ.get("MECH_PREREG_FAKE") == "1"
FEAT = OUT / "features"
PRED = OUT / "predictions.json"
EVAL = OUT / "evaluation.json"
GUARDED = ["scripts", "src", str(REPO_OUT / "PREREGISTRATION.md")]
HASHED = ["scripts/mechanism_prereg.py", "scripts/replication_specificity.py", "scripts/n11_replica2.py"]

# ---------------------------------------------------------------- fixed constants of the pre-registration
SIM_MAX, DIS_MIN, NEAR_MAX = 0.02, 0.05, 0.15     # index classes; DISSIMILAR "near" band is [0.05, 0.15)
GAIN_MIN, NOGAIN_MAX = 0.15, 0.10                 # dIPC2 thresholds (A1 and K9 of the earlier study)
CANCEL, CROSS_KEEP, TRIPLE_TOL, TRIPLE_ABS = 0.25, 0.80, 0.25, 0.10
LIFT_SINGLE, LIFT_SAME = 1.3, (0.8, 1.2)
CAP_PAIR = {"N8": 40, "N10": 24}                  # maximum number of new multi-site conditions per block
MAX_TRIPLE = 6                                    # per block
BUDGET_S, PLAN_WORKERS = 4.5 * 3600, 4            # wall-clock limit of the projection, workers assumed
EST = {7: 7.0, 11: 200.0, (9, 5): 40.0, (9, 4): 21.0}   # seconds per job under 4 workers; (N, non-input sites)
N8_EXPLORED = {(0, 2, 3, 5), (0, 1, 3, 5), (0, 2, 4, 6), (0, 3, 5, 6)}  # exploratory N=8 layouts, excluded
N10_LIST = [(0, 2, 4, 7, 9), (0, 2, 3, 5, 9), (0, 2, 3, 6, 9), (0, 2, 4, 6, 8), (0, 2, 4, 7, 8), (0, 2, 3, 4, 8),
            (0, 3, 4, 5, 8), (0, 2, 4, 5, 7), (0, 2, 3, 4, 7), (0, 2, 3, 4, 6), (1, 3, 4, 6, 8), (1, 2, 4, 7, 8),
            (1, 2, 3, 7, 8), (1, 3, 4, 5, 7), (1, 2, 5, 6, 7), (1, 2, 4, 5, 6)]
N11_SITES = {"F8": (1, 3, 7, 9, 10), "Q1": (1, 3, 4, 7, 9), "F4": (1, 2, 4, 7, 9), "F1": (0, 3, 4, 6, 7)}
N11_DIRS = [Path(p) for p in ("results/n11_followup/features", "results/n11_confirm/features",
                              "results/n11_replica2/features", "results/n11_lam_scan/features")]
# Part F / tail: sites that receive a single-site field, and the multi-site conditions (role, sites)
F_SINGLE = {"F8": [4, 6, 2], "Q1": [0, 10, 2, 5, 6], "F4": [5, 6], "F1": [1, 2], "H15": [7]}
F_MULTI = {"F8": [("same", (4, 6)), ("cross", (4, 2)), ("triple", (4, 6, 2))],
           "Q1": [("same", (0, 10)), ("cross", (0, 2))],
           "F4": [("same", (5, 6))], "F1": [("same", (1, 2))], "H15": [("grey", (7, 8))]}
PARTLY_INFORMED = {("Q1", 5), ("F4", 5)}          # site 5 was fielded at lambda=0.3 and 1.0 (not at 0.1)
INDEX_SEEDS = {"Q1": (0, 1, 2)}                   # index of Q1 is frozen on its three existing zero files
BLOCK_ORDER = ["N8", "E", "EX", "F", "N10", "TF", "T8"]   # stage-2 job order; TF and T8 are the optional tail
# Classes of the fielded sites of the existing layouts, fixed in the pre-registration text (existing zero
# files only).  Stage 1 recomputes them and stops if any differs.
FROZEN_COMPACT = {  # layout: 'site+class' with S = SIMILAR, G = GREY, D = DISSIMILAR
    "N9_0135": "7D 8D", "N9_0235": "6D 8D", "N9X_0257": "3S 8D", "N9_0356": "1D 2D 7D 8D", "N9_0357": "1D 8D",
    "N9_1235": "0D 6D 7D 8D", "N9_1356": "0D 8D", "N9_01235": "6D 7D 8D", "N9_01356": "8D",
    "N9_01357": "2S 6S", "N9_01358": "7D", "N9X_01368": "5S", "N9_02356": "8D", "N9_02357": "1G 6S",
    "N9_02358": "6D", "N9X_02368": "5D", "N9_03567": "1D 2D 8D", "N9_12356": "0D 7D 8D", "N9_12357": "8G",
    "N7_024": "6D", "N7_124": "0D 5D 6D", "N7_0124": "5D 6D", "N7_0245": "", "F8": "4S 6S 2S",
    "Q1": "0S 10S 2S 5D 6D", "F4": "5S 6S", "F1": "1S 2S", "H15": "7G",
}
FROZEN = {n: {x[:-1]: dict(S="SIMILAR", G="GREY", D="DISSIMILAR")[x[-1]] for x in v.split()}
          for n, v in FROZEN_COMPACT.items()}


# ---------------------------------------------------------------- layouts
def classes(n, k):
    """One representative (the lexicographically smaller tuple) per mirror pair of k-site input sets;
    mirror-symmetric sets are dropped."""
    return [s for s in itertools.combinations(range(n), k) if tuple(sorted(n - 1 - i for i in s)) > s]


def _runs(n, s):
    s, out, j = set(s), [], 0
    while j < n:
        if j in s:
            j += 1
            continue
        a = j
        while j < n and j not in s:
            j += 1
        out.append((a, j - 1))
    return out


def n10_rule():
    """Geometry-only selection of the N=10 layouts (see pre-registration, Part N10)."""
    def sig(s):
        r = _runs(10, s)
        lo = sum(b - a + 1 for a, b in r if a == 0)
        hi = sum(b - a + 1 for a, b in r if b == 9)
        return (min(lo, hi), max(lo, hi), tuple(sorted(b - a + 1 for a, b in r if a != 0 and b != 9)))
    groups = defaultdict(list)
    for s in classes(10, 5):
        groups[sig(s)].append(s)
    out = []
    for g, v in sorted(groups.items()):
        if sum(1 for x in g[2] if x <= 2) + (g[0] == 1) + (g[1] == 1) >= 2:
            out.append(v[len(v) // 2])
    return out


def n8k3_rule():
    c = classes(8, 3)
    return [c[(len(c) * (2 * i + 1)) // 8] for i in range(4)]


def build_layouts():
    L = {}

    def add(name, n, sites, part):
        L[name] = dict(name=name, n=n, sites=tuple(sites), part=part,
                       non=[j for j in range(n) if j not in sites])
    for s in classes(8, 4):
        if s not in N8_EXPLORED:
            add("N8_" + "".join(map(str, s)), 8, s, "N8")
    for s in N10_LIST:
        add("N10_" + "".join(map(str, s)), 10, s, "N10")
    for name, v in rs.LAYOUTS.items():
        if v["n"] in (7, 9):
            add(name, v["n"], v["sites"], "EX" if name == "N9X_0257" else "E")
    for name, s in N11_SITES.items():
        add(name, 11, s, "F")
    add("H15", 11, rs.N11["H15"], "TF")
    for s in n8k3_rule():
        add("N8K3_" + "".join(map(str, s)), 8, s, "T8")
    return L


LAY = build_layouts()
NEW_PARTS = ("N8", "N10", "T8")       # layouts whose zero-field runs are made in stage 1
HEADLINE = ("N8", "N10")
TAIL = ("TF", "T8")


def label(sites):
    return "f" + "_".join(str(j) for j in sorted(sites))


def label_sites(lab):
    return [] if lab == "zero" else [int(x) for x in lab[1:].split("_")]


def fname(name, lab, seed):
    return f"{name}_zero_lam0_s{seed}.npz" if lab == "zero" else f"{name}_{lab}_lam{LAM:g}_s{seed}.npz"


def _old_field_table(name):
    """{frozenset(field sites): condition name} for the +0.1 conditions of the earlier study on this layout."""
    if name not in rs.LAYOUTS:
        return {}
    out = {}
    for c, lam in rs.conditions(name):
        if c == "zero" or lam != LAM:
            continue
        h = rs.fields(name, c, lam)
        if h and all(abs(v - LAM) < 1e-12 for v in h.values()):
            out.setdefault(frozenset(h), c)
    return out


OLD = {name: _old_field_table(name) for name in LAY}


def old_path(name, lab, seed):
    """Feature file of an earlier study for this job, or None."""
    if lab == "zero":
        if name in rs.LAYOUTS:
            return rs.existing(name, "zero", 0.0, seed)
        for d in N11_DIRS:
            q = d / f"{name}_lam0_s{seed}.npz"
            if q.exists():
                return q
        return None
    c = OLD[name].get(frozenset(label_sites(lab)))
    return rs.existing(name, c, LAM, seed) if c is not None else None


def path(name, lab, seed):
    """Feature file for a job: an earlier study's file if one exists, else this study's file (or None)."""
    if LAY[name]["part"] not in NEW_PARTS:
        q = old_path(name, lab, seed)
        if q is not None:
            return q
    p = FEAT / fname(name, lab, seed)
    return p if p.exists() else None


def index_seeds(name):
    return INDEX_SEEDS.get(name, SEEDS)


def sandwiched(name):
    return set(rs.sandwiched(LAY[name]["n"], LAY[name]["sites"]))


def signature(name, s):
    """Local motif of site s: distance to the nearest input on each side (capped at 3; 'e' if the chain end
    comes first), order-independent."""
    inp = LAY[name]["sites"]
    lo = [s - i for i in inp if i < s]
    hi = [i - s for i in inp if i > s]
    g = sorted(str(min(min(x), 3)) if x else "e" for x in (lo, hi))
    return f"N{LAY[name]['n']}:{g[0]}{g[1]}"


# ---------------------------------------------------------------- simulation
def fake_features(name, lab, u, seed):
    """Random numbers with the structure of the hypothesis (scratch tests only; no physics)."""
    L, sw, h = LAY[name], sandwiched(name), label_sites(lab)
    n = L["n"]
    key = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    common = np.random.default_rng([seed, key, 0]).normal(size=(len(u), 3))
    F = np.random.default_rng([seed, key, 1]).normal(size=(len(u), 4 * n - 1))
    for j in range(n):
        own = np.random.default_rng([seed, key, 2, j]).normal(size=(len(u), 3))
        v = common + 0.05 * own if j in sw else own
        if j in h:
            v = v + 0.5 * np.random.default_rng([seed, key, 3, j]).normal(size=(len(u), 3))
        F[:, [j, n + j, 2 * n + j]] = v
    return F


def simulate(name, lab, u):
    L = LAY[name]
    q = rs.make_qrc(L["n"], L["sites"], {j: LAM for j in label_sites(lab)})
    return q.transform_sequence(np.repeat(u[:, None], len(L["sites"]), axis=1))


def run_job(job):
    from qrc_xxz.tasks import iid_uniform_input
    name, lab, seed = job
    dst = FEAT / fname(name, lab, seed)
    if dst.exists():
        return dict(job=job, secs=0.0, skipped=True)
    u = iid_uniform_input(T, seed=seed)
    t0 = time.time()
    F = fake_features(name, lab, u, seed) if FAKE else simulate(name, lab, u)
    secs = time.time() - t0
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F))
    tmp = FEAT / ("tmp_" + fname(name, lab, seed))   # written under another name, then renamed
    np.savez_compressed(tmp, F=F, u=u, secs=secs, fake=FAKE)
    os.replace(tmp, dst)
    return dict(job=job, secs=secs, skipped=False)


def check_reused(arg):
    """Re-simulate the first 25 steps of a reused feature file and compare."""
    from qrc_xxz.tasks import iid_uniform_input
    name, lab, seed, p = arg
    f = np.load(p)
    F, u = f["F"], f["u"]
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F)), p
    assert np.array_equal(u, iid_uniform_input(T, seed=seed)), p
    return name, lab, seed, str(p), float(np.abs(simulate(name, lab, u[:25]) - F[:25]).max())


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
            n, lab, s = r["job"]
            log(f"  {i}/{len(todo)} {n} {lab} s={s} {r['secs']:.0f}s (total {time.time() - t0:.0f}s)")
    return time.time() - t0


# ---------------------------------------------------------------- similarity index
def load(name, lab, seed):
    p = path(name, lab, seed)
    if p is None:
        raise FileNotFoundError(fname(name, lab, seed))
    f = np.load(p)
    F, u = f["F"], f["u"]
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F)), p
    return F, u


def _unexplained(Y, A):
    """Mean over the columns of Y (variance >= 1e-12) of residual variance / variance after OLS on [1, A]."""
    A = np.c_[np.ones(len(A)), A]
    R = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
    v = Y.var(0)
    ok = v >= 1e-12
    return float(np.mean(R.var(0)[ok] / v[ok])) if ok.any() else float("nan")


def cols(n, s):
    return [s, n + s, 2 * n + s]


def u_matrix(F, n, non):
    """{(s, t): u(s|t)} on rows W0 onward."""
    F = F[W0:]
    return {(s, t): _unexplained(F[:, cols(n, s)], F[:, cols(n, t)]) for s in non for t in non if s != t}


def index(name, lab="zero", seeds=None):
    """Seed-mean u(s|t), joint index and total variance for the non-input sites of a layout."""
    L = LAY[name]
    n, non = L["n"], L["non"]
    U, UJ, V = [], [], []
    for seed in (seeds or index_seeds(name)):
        F = load(name, lab, seed)[0]
        U.append(u_matrix(F, n, non))
        G = F[W0:]
        UJ.append({s: _unexplained(G[:, cols(n, s)], G[:, [c for t in non if t != s for c in cols(n, t)]])
                   for s in non} if len(non) > 1 else {s: 1.0 for s in non})
        V.append({s: float(G[:, cols(n, s)].var(0).sum()) for s in non})
    mean = lambda ds: {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}  # noqa: E731
    return mean(U), mean(UJ), mean(V)


def klass(u):
    return "SIMILAR" if u <= SIM_MAX else ("DISSIMILAR" if u >= DIS_MIN else "GREY")


def site_table(name, U):
    """Per non-input site: u(s), primary partner, class, partner set."""
    out = {}
    for s in LAY[name]["non"]:
        v = sorted((U[(s, t)], t) for t in LAY[name]["non"] if t != s)
        if not v:
            out[s] = dict(u=1.0, partner=None, cls="DISSIMILAR", partners=[])
            continue
        out[s] = dict(u=v[0][0], partner=v[0][1], cls=klass(v[0][0]), partners=[t for x, t in v if x <= SIM_MAX])
    return out


def clusters(name, U):
    """Connected components (size >= 2) of the graph with an edge s-t when u(s|t) or u(t|s) <= SIM_MAX."""
    non = LAY[name]["non"]
    comp = {s: s for s in non}

    def find(a):
        while comp[a] != a:
            a = comp[a]
        return a
    for (s, t), x in U.items():
        if x <= SIM_MAX:
            comp[find(s)] = find(t)
    groups = defaultdict(list)
    for s in non:
        groups[find(s)].append(s)
    return sorted(sorted(g) for g in groups.values() if len(g) >= 2)


def is_clean_pair(name, U, pair):
    if len(pair) != 2:
        return False
    s, t = pair
    if U[(s, t)] > SIM_MAX or U[(t, s)] > SIM_MAX:
        return False
    return all(U[(a, r)] >= DIS_MIN and U[(r, a)] >= DIS_MIN
               for a in (s, t) for r in LAY[name]["non"] if r not in (s, t))


# ---------------------------------------------------------------- design: conditions and units
def design(name, U, UJ, V, U_half=None):
    """Sites, clusters, fielded sites and units of one layout, from its zero-field index."""
    L = LAY[name]
    part, sw, st = L["part"], sandwiched(name), site_table(name, U)
    cl = clusters(name, U)
    rep = lambda c: min(c, key=lambda s: (st[s]["u"], s))  # noqa: E731
    cinfo = []
    for c in cl:
        cinfo.append(dict(members=c, rep=rep(c), clean=is_clean_pair(name, U, c),
                          ns=bool(any(s not in sw for s in c))))
    of = {s: i for i, c in enumerate(cl) for s in c}
    if part in ("F", "TF"):
        single = list(F_SINGLE[name])
    elif part in ("E", "EX"):
        single = [s for s in L["non"] if frozenset([s]) not in OLD[name]]
    else:
        single = list(L["non"])
    sites = {}
    for s in L["non"]:
        inp = L["sites"]
        sites[str(s)] = dict(
            **st[s], fielded=s in single, blind=s in single and part != "EX",
            partly_informed=(name, s) in PARTLY_INFORMED, sandwiched=s in sw, signature=signature(name, s),
            cluster=of.get(s), var=V[s], joint=UJ[s], dist_input=min(abs(s - i) for i in inp),
            n_input_nb=sum(1 for i in (s - 1, s + 1) if i in inp),
            cls_half=[klass(min(h[(s, t)] for t in L["non"] if t != s)) for h in U_half] if U_half else None)

    def unit(role, ss):
        ss = tuple(int(x) for x in ss)
        d = dict(role=role, sites=list(ss), label=label(ss))
        if role == "same":
            c = sorted(ss)
            d.update(is_cluster=c in cl, clean=is_clean_pair(name, U, c), ns=bool(any(s not in sw for s in c)))
        elif role == "cross":
            a, b = ss
            d.update(valid=a in of and b in of and of[a] != of[b])
        elif role == "triple":
            a, a2, b = ss
            d.update(valid=is_clean_pair(name, U, sorted((a, a2))) and b in of and of[b] != of.get(a))
        elif role == "grey":
            d.update(valid=st[ss[0]]["cls"] == "GREY" and st[ss[0]]["partner"] == ss[1])
        return d

    tiers = defaultdict(list)   # tier -> units, in the priority order of the pre-registration
    if part in ("F", "TF"):
        for role, ss in F_MULTI[name]:
            tiers[0].append(unit(role, ss))
    elif part != "T8":
        order = sorted(range(len(cl)), key=lambda i: (not cinfo[i]["clean"], not cinfo[i]["ns"],
                                                      st[cinfo[i]["rep"]]["u"], cinfo[i]["rep"]))
        for i in order:
            c = cinfo[i]
            tiers[1 if c["clean"] and c["ns"] else (4 if c["clean"] else 5)].append(unit("same", c["members"]))
        if len(order) >= 2:
            A, B = cinfo[order[0]], cinfo[order[1]]
            tiers[2].append(unit("cross", (A["rep"], B["rep"])))
            if A["clean"]:
                a2 = [s for s in A["members"] if s != A["rep"]][0]
                tiers[3].append(unit("triple", (A["rep"], a2, B["rep"])))
        for s in L["non"]:
            if st[s]["cls"] == "GREY":
                tiers[6].append(unit("grey", (s, st[s]["partner"])))
    return dict(name=name, n=L["n"], inputs=list(L["sites"]), part=part, index_seeds=list(index_seeds(name)),
                u={f"{s}|{t}": x for (s, t), x in sorted(U.items())}, sites=sites, clusters=cinfo,
                single=single, tiers={str(k): v for k, v in sorted(tiers.items())})


def select_units(designs):
    """Apply the caps (blocks N8 and N10) in tier order, layouts in listed order; drop duplicate field sets
    and conditions that are single-site fields."""
    used = defaultdict(int)
    ntriple = defaultdict(int)
    for D in designs.values():
        D["units"] = []
    for tier in range(7):
        for name, D in designs.items():
            part = D["part"]
            for un in D["tiers"].get(str(tier), []):
                if len(un["sites"]) < 2 or any(x["label"] == un["label"] for x in D["units"]):
                    continue
                new = frozenset(un["sites"]) not in OLD[name]
                if part in CAP_PAIR and new:
                    if used[part] >= CAP_PAIR[part] or (un["role"] == "triple" and ntriple[part] >= MAX_TRIPLE):
                        continue
                    used[part] += 1
                    ntriple[part] += un["role"] == "triple"
                D["units"].append(dict(un, blind=new and part != "EX"))
    for D in designs.values():
        del D["tiers"]
        D["conditions"] = [label([s]) for s in D["single"]] + [un["label"] for un in D["units"]]
        # single-site runs of the earlier study that the units of this layout refer to (reused, not blind)
        D["reused_single"] = sorted({s for un in D["units"] for s in un["sites"]
                                     if s not in D["single"] and frozenset([s]) in OLD[D["name"]]})
        D["conditions"] += [label([s]) for s in D["reused_single"]]
    return designs


def jobs_of(D):
    """Stage-2 jobs of one layout: conditions without a file from an earlier study."""
    return [(D["name"], lab, s) for s in SEEDS for lab in D["conditions"]
            if frozenset(label_sites(lab)) not in OLD[D["name"]]]


def est_secs(name, measured):
    L = LAY[name]
    if L["part"] in NEW_PARTS:
        return measured[name]
    return EST[L["n"]] if L["n"] in EST else EST[(L["n"], len(L["non"]))]


def stage1_jobs():
    js = [(n, "zero", s) for n, L in LAY.items() if L["part"] in NEW_PARTS for s in SEEDS]
    js.sort(key=lambda j: (BLOCK_ORDER.index(LAY[j[0]]["part"]), j[2]))
    return js + [("Q1", "zero", 3)]


def reused_files(designs):
    out = []
    for name, D in designs.items():
        if D["part"] in NEW_PARTS:
            continue
        for lab in ["zero"] + D["conditions"]:
            for s in sorted(set(SEEDS) | set(index_seeds(name))):
                q = old_path(name, lab, s)
                if q is not None:
                    out.append((name, lab, s, q))
    return out


def compute_designs(names, with_half=False):
    designs = {}
    for name in names:
        U, UJ, V = index(name)
        half = None
        if with_half and LAY[name]["part"] in NEW_PARTS:
            half = [index(name, seeds=SEEDS[:2])[0], index(name, seeds=SEEDS[2:])[0]]
        designs[name] = design(name, U, UJ, V, half)
    return select_units(designs)


def frozen_table(designs):
    return {n: {str(s): D["sites"][str(s)]["cls"] for s in D["single"]}
            for n, D in designs.items() if D["part"] not in NEW_PARTS}


# ---------------------------------------------------------------- git guards
def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guard(extra=()):
    """Stop unless the script, the model code and the pre-registration (and `extra`) are committed, unchanged."""
    if SCRATCH:
        print("SCRATCH MODE: git guards skipped; nothing here is a registered result", flush=True)
        return "scratch"
    files = GUARDED + [str(x) for x in extra]
    dirty = git("status", "--porcelain", "--", *files).strip()
    if dirty:
        raise SystemExit("uncommitted changes in guarded files:\n" + dirty)
    for f in [str(REPO_OUT / "PREREGISTRATION.md"), "scripts/mechanism_prereg.py", *map(str, extra)]:
        if not git("ls-files", "--", f).strip():
            raise SystemExit(f"{f} is not committed")
    return git("rev-parse", "HEAD").strip()


# ---------------------------------------------------------------- stage 1
def stage1(workers):
    if FAKE and not SCRATCH:
        raise SystemExit("MECH_PREREG_FAKE requires MECH_PREREG_OUT")
    head = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    if PRED.exists():
        raise SystemExit(f"{PRED} exists; stage 1 is run once")
    wall = run_jobs(stage1_jobs(), workers, "stage 1 (zero field)")
    designs = compute_designs(list(LAY), with_half=True)
    got = frozen_table(designs)
    if FROZEN is not None and got != FROZEN:
        bad = [(n, s) for n in FROZEN for s in FROZEN[n] if got.get(n, {}).get(s) != FROZEN[n][s]]
        raise SystemExit(f"classes of existing layouts differ from the pre-registered table: {bad}")
    # every reused file is verified by a 25-step re-simulation (skipped for fake data)
    reuse = []
    files = reused_files(designs)
    if not FAKE:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(check_reused, files):
                reuse.append(r)
        worst = max(r[4] for r in reuse)
        log(f"reused files verified: {len(reuse)}, max |difference| over 25 steps = {worst:.2e}")
        if worst > 1e-9:
            raise SystemExit("a reused file does not match its re-simulation: "
                             + str([r for r in reuse if r[4] > 1e-9][:5]))
    # measured seconds per job of the new layouts (as run, i.e. under `workers` concurrent jobs)
    secs = defaultdict(list)
    for n, lab, s in stage1_jobs():
        secs[n].append(float(np.load(FEAT / fname(n, lab, s))["secs"]))
    measured = {n: float(np.mean(v)) for n, v in secs.items()}
    stage1_secs = float(sum(sum(v) for v in secs.values()))
    # budget rule: wall-clock projection only
    keep = [n for n in designs]
    dropped = []

    def projection(names):
        return (stage1_secs + sum(est_secs(n, measured) * len(jobs_of(designs[n])) for n in names)) / PLAN_WORKERS
    proj0 = projection(keep)
    order = [n for n in keep if LAY[n]["part"] in TAIL] + [n for n in reversed(keep) if LAY[n]["part"] == "N10"]
    if projection(keep) > BUDGET_S:   # the tail is dropped as a whole, then N=10 layouts from the end
        for n in [x for x in order if LAY[x]["part"] in TAIL]:
            keep.remove(n)
            dropped.append(n)
    for n in [x for x in order if LAY[x]["part"] == "N10"]:
        if projection(keep) <= BUDGET_S:
            break
        keep.remove(n)
        dropped.append(n)
    jobs = [j for n in keep for j in jobs_of(designs[n])]
    jobs.sort(key=lambda j: (BLOCK_ORDER.index(LAY[j[0]]["part"]), j[2]))
    pred = dict(
        meta=dict(head_at_stage1=head, fake=FAKE, scratch=SCRATCH, sha256={f: sha(f) for f in HASHED},
                  thresholds=dict(SIM_MAX=SIM_MAX, DIS_MIN=DIS_MIN, NEAR_MAX=NEAR_MAX, GAIN_MIN=GAIN_MIN,
                                  NOGAIN_MAX=NOGAIN_MAX, CANCEL=CANCEL, CROSS_KEEP=CROSS_KEEP,
                                  TRIPLE_TOL=TRIPLE_TOL, TRIPLE_ABS=TRIPLE_ABS, LIFT_SINGLE=LIFT_SINGLE,
                                  LIFT_SAME=list(LIFT_SAME)), lam=LAM, seeds=list(SEEDS), rows_from=W0),
        budget=dict(limit_s=BUDGET_S, workers_assumed=PLAN_WORKERS, stage1_wall_s=wall,
                    stage1_job_seconds=stage1_secs, measured_secs_per_job=measured,
                    projection_all_s=proj0, projection_kept_s=projection(keep), dropped_layouts=dropped),
        reused_files=[dict(layout=r[0], cond=r[1], seed=r[2], file=r[3], max_diff_25_steps=r[4]) for r in reuse],
        layouts={n: designs[n] for n in keep}, dropped={n: designs[n] for n in dropped},
        jobs=[list(j) for j in jobs])
    tmp = OUT / "tmp_predictions.json"
    tmp.write_text(json.dumps(pred, indent=1, default=float))
    os.replace(tmp, PRED)
    summary(pred)
    log(f"wrote {PRED}: {len(jobs)} stage-2 jobs, projected total {projection(keep) / 3600:.2f} h "
        f"on {PLAN_WORKERS} workers, dropped layouts: {dropped or 'none'}")
    log("commit predictions.json before running --stage2")


def summary(pred):
    cnt = defaultdict(lambda: defaultdict(int))
    for n, D in pred["layouts"].items():
        for s in D["single"]:
            cnt[D["part"]][D["sites"][str(s)]["cls"]] += 1
        for un in D["units"]:
            key = un["role"] + ("" if un["role"] != "same" else
                                ("_cleanNS" if un["clean"] and un["ns"] else "_cleanSS" if un["clean"] else "_other"))
            cnt[D["part"]][key] += 1
    for part in BLOCK_ORDER:
        if part in cnt:
            print(f"  {part:3s} " + "  ".join(f"{k} {v}" for k, v in sorted(cnt[part].items())), flush=True)


# ---------------------------------------------------------------- stage 2
def load_pred(check=True):
    if not PRED.exists():
        raise SystemExit(f"{PRED} missing: run --stage1 first")
    pred = json.loads(PRED.read_text())
    if check:
        guard(extra=() if SCRATCH else (PRED,))
        for f, h in pred["meta"]["sha256"].items():
            if sha(f) != h:
                raise SystemExit(f"{f} changed since stage 1")
        if pred["meta"]["fake"] != FAKE or (pred["meta"]["scratch"] and not SCRATCH):
            raise SystemExit("predictions.json was written in another mode (fake/scratch)")
    return pred


def stage2(workers):
    pred = load_pred()
    wall = run_jobs([tuple(j) for j in pred["jobs"]], workers, "stage 2 (lambda=0.1)")
    log(f"stage 2 finished in {wall:.0f}s")


# ---------------------------------------------------------------- analysis
_ipc = {}


def ipc2(name, lab, seed):
    key = (name, lab, seed)
    if key not in _ipc:
        F, u = load(name, lab, seed)
        Fs = (F - F.mean(0)) / (F.std(0) + 1e-12)
        sv = np.linalg.svd(Fs[m.WASHOUT:] / np.sqrt(len(Fs) - m.WASHOUT), compute_uv=False)
        _ipc[key] = (float(m.capacities(F, u, 1)["xfit"]["IPC2"]), u, int(np.sum(sv > 1e-8)))
    return _ipc[key]


def gain(name, lab):
    """dIPC2 against the same layout and seed without field, one value per seed."""
    out = []
    for s in SEEDS:
        c, u, _ = ipc2(name, lab, s)
        c0, u0, _ = ipc2(name, "zero", s)
        assert np.array_equal(u, u0)
        out.append(c - c0)
    return np.array(out)


def grade(ok, min_n=3, allow="one_if_six", hard=()):
    """ok: {unit: bool}.  untested below min_n; pass with no failure; pass_with_exceptions when the number of
    failures is within the allowance and no unit is in `hard`; fail otherwise."""
    bad = sorted(k for k, v in ok.items() if not v)
    n = len(ok)
    allowed = n // 20 if allow == "per20" else (1 if n >= 6 else 0)
    if n < min_n:
        g = "untested"
    elif not bad:
        g = "pass"
    elif len(bad) <= allowed and not hard:
        g = "pass_with_exceptions"
    else:
        g = "fail"
    return dict(grade=g, n=n, allowed=allowed, failing=bad, hard_failures=sorted(hard))


def auc(score, pos):
    """Probability that a positive has a higher score than a negative (ties count one half)."""
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    a, b = score[pos], score[~pos]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0]) if len(x) >= 3 else float("nan")


def analyse():
    pred = load_pred()
    if EVAL.exists():
        raise SystemExit(f"{EVAL} exists; the analysis is run once")
    lay = pred["layouts"]
    need = [(n, lab, s) for n, D in lay.items() for lab in ["zero"] + D["conditions"] for s in SEEDS]
    missing = [fname(*j) for j in need if path(*j) is None]
    if missing:
        raise SystemExit(f"{len(missing)} feature files missing, e.g. {missing[:3]}; no evaluation written")
    G = {n: {lab: gain(n, lab) for lab in D["conditions"]} for n, D in lay.items()}
    M = {n: {lab: float(v.mean()) for lab, v in G[n].items()} for n in G}
    base = {n: float(np.mean([ipc2(n, "zero", s)[0] for s in SEEDS])) for n in lay}

    # ---- units
    sites, pairs, crosses, triples, greys, others = [], [], [], [], [], []
    for n, D in lay.items():
        for s in D["single"]:
            S = D["sites"][str(s)]
            g = G[n][label([s])]
            sites.append(dict(id=f"{n}:{s}", layout=n, site=s, part=D["part"], N=D["n"], u=S["u"], cls=S["cls"],
                              blind=S["blind"], partly=S["partly_informed"], sandwiched=S["sandwiched"],
                              signature=S["signature"], var=S["var"], joint=S["joint"],
                              dist_input=S["dist_input"], n_input_nb=S["n_input_nb"],
                              gain=float(g.mean()), seeds_positive=int(np.sum(g > 0))))
        have = set(D["conditions"])
        for un in D["units"]:
            ss, lab = un["sites"], un["label"]
            uid = f"{n}:{lab}"
            common = dict(id=uid, layout=n, part=D["part"], N=D["n"], blind=un["blind"], sites=ss)
            if un["role"] == "same":
                rec = dict(common, clean=un["clean"], ns=un["ns"], same=M[n][lab])
                if all(label([s]) in have for s in ss):
                    sg = {s: G[n][label([s])] for s in ss}
                    rec.update(single={str(s): float(v.mean()) for s, v in sg.items()},
                               min_single=float(min(v.mean() for v in sg.values())),
                               diff_positive_all_seeds=bool(all(np.all(v - G[n][lab] > 0) for v in sg.values())))
                    if un["clean"]:
                        a, b = ss
                        u0 = {k: D["u"][f"{k[0]}|{k[1]}"] for k in ((a, b), (b, a))}  # stage-1 values
                        us = {(a, b): index(n, label([a]), SEEDS)[0][(a, b)],
                              (b, a): index(n, label([b]), SEEDS)[0][(b, a)]}
                        uq = index(n, lab, SEEDS)[0]
                        rec.update(lift_single={f"{x}|{y}": us[(x, y)] / u0[(x, y)] for x, y in u0},
                                   lift_same={f"{x}|{y}": uq[(x, y)] / u0[(x, y)] for x, y in u0})
                    pairs.append(rec)
                else:
                    others.append(dict(rec, note="single-site runs of some members not available"))
            elif un["role"] == "cross":
                a, b = ss
                crosses.append(dict(common, valid=un["valid"], cross=M[n][lab], single_a=M[n][label([a])],
                                    single_b=M[n][label([b])],
                                    additivity_gap=M[n][lab] - M[n][label([a])] - M[n][label([b])]))
            elif un["role"] == "triple":
                b = ss[2]
                triples.append(dict(common, valid=un["valid"], triple=M[n][lab], single_b=M[n][label([b])]))
            else:
                s = ss[0]
                greys.append(dict(common, valid=un["valid"], greysame=M[n][lab],
                                  single=M[n].get(label([s]))))

    def scope(x, sc):
        if not x["blind"]:
            return False
        if sc == "headline":
            return x["part"] in HEADLINE
        if sc == "pooled":
            return True
        if sc == "pooled_without_partly_informed":
            return not x.get("partly", False)
        if sc.startswith("N="):
            return x["N"] == int(sc[2:])
        return x["part"] == sc[5:]
    scopes = (["headline", "pooled", "pooled_without_partly_informed"]
              + [f"N={k}" for k in sorted({x["N"] for x in sites})]
              + [f"part:{p}" for p in BLOCK_ORDER if any(x["part"] == p and x["blind"] for x in sites)])

    def p6_pairs(sc):
        grp = defaultdict(lambda: ([], []))
        for x in sites:
            if scope(x, sc) and x["cls"] in ("SIMILAR", "DISSIMILAR"):
                grp[x["signature"]][x["cls"] == "DISSIMILAR"].append(x)
        out = {}
        for sig, (a, b) in sorted(grp.items()):
            for x, y in zip(a, b):
                out[f"{sig}|{x['id']}|{y['id']}"] = x["gain"] >= GAIN_MIN and y["gain"] <= NOGAIN_MAX
        return out

    def primary(sc):
        S = [x for x in sites if scope(x, sc)]
        sim = [x for x in S if x["cls"] == "SIMILAR"]
        dis = [x for x in S if x["cls"] == "DISSIMILAR"]
        P = [x for x in pairs if scope(x, sc) and x["clean"]]
        C = [x for x in crosses if scope(x, sc) and x["valid"]]
        Tr = [x for x in triples if scope(x, sc) and x["valid"]]
        ok1 = lambda x: x["gain"] >= GAIN_MIN and x["seeds_positive"] == len(SEEDS)  # noqa: E731
        ok3 = lambda x: (x["min_single"] > 0 and x["same"] <= CANCEL * x["min_single"]  # noqa: E731
                         and x["diff_positive_all_seeds"])
        ok5 = lambda x: (all(v >= LIFT_SINGLE for v in x["lift_single"].values())  # noqa: E731
                         and all(LIFT_SAME[0] <= v <= LIFT_SAME[1] for v in x["lift_same"].values()))
        out = dict(
            P1=grade({x["id"]: ok1(x) for x in sim}, 3, "per20"),
            P1_NS=grade({x["id"]: ok1(x) for x in sim if not x["sandwiched"]}, 6, "per20"),
            P2=grade({x["id"]: x["gain"] <= NOGAIN_MAX for x in dis}, 3, "per20",
                     hard=[x["id"] for x in dis if x["gain"] >= GAIN_MIN]),
            P2_near=grade({x["id"]: x["gain"] <= NOGAIN_MAX for x in dis if x["u"] < NEAR_MAX}, 6),
            P3=grade({x["id"]: ok3(x) for x in P}, 3),
            P3_NS=grade({x["id"]: ok3(x) for x in P if x["ns"]}, 5),
            P4_cross=grade({x["id"]: max(x["single_a"], x["single_b"]) > 0
                            and x["cross"] >= CROSS_KEEP * max(x["single_a"], x["single_b"]) for x in C}, 4),
            P4_triple=grade({x["id"]: abs(x["triple"] - x["single_b"])
                             <= max(TRIPLE_TOL * x["single_b"], TRIPLE_ABS) for x in Tr}, 3),
            P5=grade({x["id"]: ok5(x) for x in P}, 3),
            P6=grade(p6_pairs(sc), 5))
        g4 = [out["P4_cross"]["grade"], out["P4_triple"]["grade"]]
        out["P4"] = ("fail" if "fail" in g4 else "untested" if g4 == ["untested"] * 2 else
                     "partly_tested" if "untested" in g4 else
                     "pass" if g4 == ["pass"] * 2 else "pass_with_exceptions")
        out["counts"] = dict(similar=len(sim), dissimilar=len(dis), grey=len(S) - len(sim) - len(dis),
                             clean_pairs=len(P), cross=len(C), triple=len(Tr))
        return out
    claims = {sc: primary(sc) for sc in scopes}

    # ---- secondary (headline scope unless stated)
    H = [x for x in sites if scope(x, "headline")]
    Hn = [x for x in H if x["cls"] != "GREY"]
    pos = [x["gain"] >= GAIN_MIN for x in Hn]
    a_idx = auc([-x["u"] for x in Hn], pos)
    comp = {}
    for k in ("var", "dist_input", "n_input_nb", "sandwiched", "joint"):
        a = auc([float(x[k]) for x in Hn], pos)
        comp[k] = max(a, 1 - a) if a == a else a
    tested = ("var", "dist_input", "n_input_nb", "sandwiched")
    not_separated = [k for k in tested if not a_idx - comp[k] >= 0.10]
    s1 = dict(grade="untested" if a_idx != a_idx else
              ("pass" if a_idx >= 0.95 and not not_separated else "fail"),
              auc_index=a_idx, auc_competitors=comp, not_separated_from=not_separated, n=len(Hn))
    hv = {}
    for N in sorted({x["N"] for x in H}):
        q = np.quantile([x["var"] for x in H if x["N"] == N], 0.75)
        hv.update({x["id"]: x["gain"] <= NOGAIN_MAX for x in H
                   if x["N"] == N and x["cls"] == "DISSIMILAR" and x["var"] >= q})
    allb = [x for x in sites if scope(x, "pooled")]
    Pp = [x for x in pairs if x["blind"] and x["clean"]]
    rho = spearman([x["u"] for x in allb], [x["gain"] for x in allb])

    def confusion(cut):
        c = defaultdict(int)
        for x in allb:
            c[("partner" if x["u"] <= cut else "no_partner") + ("_gain" if x["gain"] >= GAIN_MIN else "_nogain")] += 1
        return dict(c)
    newsites = [S for D in lay.values() if D["part"] in NEW_PARTS for S in D["sites"].values() if S["cls_half"]]
    agree = float(np.mean([S["cls_half"][0] == S["cls_half"][1] for S in newsites])) if newsites else float("nan")
    grey_frac = float(np.mean([x["cls"] == "GREY" for x in H])) if H else float("nan")
    p2_fail = [x for x in allb if x["cls"] == "DISSIMILAR" and x["gain"] > NOGAIN_MAX]
    secondary = dict(
        S1_competitors=s1,
        S2_high_variance_negatives=grade(hv, 3),
        S3_two_sided_cancellation=grade({x["id"]: abs(x["same"]) <= max(CANCEL * x["min_single"], 0.10)
                                         for x in Pp}, 3),
        S4_spearman=dict(grade="untested" if rho != rho else ("pass" if rho <= -0.6 else "fail"),
                         rho=rho, n=len(allb)),
        S5_single_cut_confusion={"cut_0.05": confusion(0.05), "cut_0.032": confusion(0.032)},
        S6_index_stability=dict(grade="untested" if agree != agree else ("pass" if agree >= 0.95 else "fail"),
                                agreement=agree, n=len(newsites)),
        S7_joint_index_of_P2_failures=[dict(id=x["id"], u=x["u"], joint=x["joint"], gain=x["gain"])
                                       for x in p2_fail],
        S8_grey_fraction=dict(fraction=grey_frac, iff_untested_in_grey_band=bool(grey_frac > 0.25)))
    ranks = {n: min(ipc2(n, lab, s)[2] for lab in ["zero"] + D["conditions"] for s in SEEDS)
             for n, D in lay.items()}
    out = dict(
        claims=claims, secondary=secondary,
        units=dict(sites=sites, pairs=pairs, cross=crosses, triple=triples, grey=greys, other=others),
        reported=dict(baseline_ipc2=base, min_feature_rank=ranks,
                      rank_deficient_layouts=[n for n, r in ranks.items() if r < 4 * lay[n]["n"] - 1],
                      grey_sites=[x for x in sites if x["cls"] == "GREY"],
                      not_blind=[x for x in sites if not x["blind"]],
                      dropped_layouts=pred["budget"]["dropped_layouts"]),
        per_seed={n: {k: v.tolist() for k, v in G[n].items()} for n in G}, means=M,
        meta=dict(fake=FAKE, scratch=SCRATCH, predictions_sha256=sha(PRED)))
    for sc in ("headline", "pooled"):
        print(sc, json.dumps({k: (v if isinstance(v, str) else v.get("grade", v)) for k, v in claims[sc].items()}))
    print("secondary", json.dumps({k: v.get("grade") for k, v in secondary.items() if isinstance(v, dict)
                                   and "grade" in v}))
    tmp = OUT / "tmp_evaluation.json"
    tmp.write_text(json.dumps(out, indent=1, default=float))
    os.replace(tmp, EVAL)
    print(f"wrote {EVAL}")


# ---------------------------------------------------------------- self-test, smoke test, listing
def selftest():
    from qrc_xxz.tasks import iid_uniform_input
    # 0. layout enumeration
    assert len(classes(8, 4)) == 32 and N8_EXPLORED <= set(classes(8, 4))
    assert n10_rule() == N10_LIST, "N=10 selection rule does not reproduce the listed layouts"
    parts = defaultdict(int)
    for L in LAY.values():
        parts[L["part"]] += 1
        s = L["sites"]
        assert tuple(sorted(L["n"] - 1 - i for i in s)) != tuple(sorted(s)), "mirror symmetric"
        assert len(set(s)) == len(s) and all(0 <= i < L["n"] for i in s)
    assert dict(parts) == dict(N8=28, N10=16, E=22, EX=1, F=4, TF=1, T8=4), dict(parts)
    assert not any(L["sites"] == tuple(v["sites"]) for L in LAY.values() if L["part"] in NEW_PARTS
                   for v in rs.LAYOUTS.values() if v["n"] == L["n"])
    assert label_sites(label([5, 2])) == [2, 5] and label_sites("zero") == []
    assert signature("N8_0124", 3) == "N8:11" and signature("N8_0124", 7) == "N8:3e"
    for name in F_SINGLE:
        for s in F_SINGLE[name] + [x for _, ss in F_MULTI[name] for x in ss]:
            assert s in LAY[name]["non"], (name, s)
    print("layout table checks passed: " + ", ".join(f"{k} {v}" for k, v in parts.items()))
    # 1. propagator with fields against a dense exp(-iH tau)
    rng = np.random.default_rng(1000)
    for name, lab in (("N8_0124", "f3"), ("N8_1246", "f3_5"), ("N8K3_015", "f2_3_6"), ("N9X_01368", "f2_4_5"),
                      ("N10_02479", "f1_3"), ("N10_12456", "f0_3_7"), ("F8", "f2_4_6")):
        n, h = LAY[name]["n"], {j: LAM for j in label_sites(lab)}
        psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        psi /= np.linalg.norm(psi)
        err = float(np.abs(rs._dense_U(n, h)[0] @ psi - rs.make_propagator(n, h) @ psi).max())
        print(f"propagator vs dense expm       {name} {lab}: max|diff| = {err:.2e}")
        assert err < 1e-10
    # 2. end-to-end features against an independent density-matrix simulation (30 steps, throwaway seed)
    u = iid_uniform_input(30, seed=1001)
    for name, lab in (("N8_0124", "zero"), ("N8_1246", "f3_5"), ("N8K3_015", "f6"), ("N7_024", "f1_3")):
        L = LAY[name]
        a = simulate(name, lab, u)
        b = rs._dense_features(L["n"], L["sites"], {j: LAM for j in label_sites(lab)}, u)
        wrong = rs._dense_features(L["n"], L["sites"], {L["non"][-1]: 2 * LAM}, u)
        err, w = float(np.abs(a - b).max()), float(np.abs(a - wrong).max())
        print(f"features vs density matrix     {name} {lab}: max|diff| = {err:.2e}  (wrong field: {w:.1e})")
        assert err < 1e-9 and w > 1e-4
    # 3. index code on synthetic numbers: an exact duplicate, a noisy duplicate and an independent site
    r = np.random.default_rng(1002)
    n, non = 5, [1, 2, 3, 4]
    F = r.normal(size=(600, 4 * n - 1))
    F[:, cols(n, 2)] = 2.0 * F[:, cols(n, 1)] @ r.normal(size=(3, 3)) + 1.0
    F[:, cols(n, 3)] = F[:, cols(n, 1)] + 0.1 * r.normal(size=(600, 3))
    U = u_matrix(F, n, non)
    assert U[(2, 1)] < 1e-20 and U[(1, 2)] < 1e-20 and 0.005 < U[(3, 1)] < 0.02 and U[(4, 1)] > 0.95, U
    assert (klass(0.02), klass(0.0201), klass(0.0499), klass(0.05)) == ("SIMILAR", "GREY", "GREY", "DISSIMILAR")
    assert auc([3, 2, 1], [True, True, False]) == 1.0 and auc([1, 1], [True, False]) == 0.5
    g = grade({i: i > 0 for i in range(20)}, 3, "per20")
    assert g["grade"] == "pass_with_exceptions" and grade({1: False, 2: True, 3: True})["grade"] == "fail"
    assert grade({1: True})["grade"] == "untested"
    assert grade({i: True for i in range(40)}, 3, "per20", hard=["x"])["grade"] == "pass"
    assert grade({i: i > 0 for i in range(40)}, 3, "per20", hard=[0])["grade"] == "fail"
    c = m.capacities(r.normal(size=(400, 31)), r.uniform(-1, 1, 400), 1)["xfit"]["IPC2"]
    assert np.isfinite(c)
    print("index, grading and estimator checks passed")
    print("selftest passed")


def smoke():
    """One real job (N=7, throwaway seed 1000) through the stage-2 writer, in scratch mode."""
    from qrc_xxz.tasks import iid_uniform_input
    if not SCRATCH or FAKE:
        raise SystemExit("--smoke needs MECH_PREREG_OUT (and no MECH_PREREG_FAKE)")
    global SEEDS
    FEAT.mkdir(parents=True, exist_ok=True)
    job = ("N7_024", "f1_3", 1000)
    r1 = run_job(job)
    r2 = run_job(job)
    f = np.load(FEAT / fname(*job))
    F, u = f["F"], f["u"]
    assert not r1["skipped"] and r2["skipped"] and F.shape == (T, 27)
    assert not list(FEAT.glob("tmp_*")) and np.array_equal(u, iid_uniform_input(T, seed=1000))
    ref = rs._dense_features(7, LAY["N7_024"]["sites"], {1: LAM, 3: LAM}, u[:25])
    err = float(np.abs(F[:25] - ref).max())
    U = u_matrix(F, 7, LAY["N7_024"]["non"])
    assert err < 1e-9 and all(np.isfinite(v) for v in U.values())
    print(f"smoke: {fname(*job)} written in {r1['secs']:.1f}s, second call skipped, "
          f"first 25 steps vs density matrix {err:.2e}, index finite ({len(U)} site pairs)")


def list_design():
    print(f"{'layout':12s} {'part':4s} {'N':>2s} {'inputs':18s} non-input sites")
    for n, L in LAY.items():
        print(f"{n:12s} {L['part']:4s} {L['n']:2d} {str(L['sites']):18s} {L['non']}")
    s1 = stage1_jobs()
    print(f"\nstage 1: {len(s1)} zero-field jobs "
          f"({sum(1 for j in s1 if not (FEAT / fname(*j)).exists())} to run): "
          + ", ".join(f"{p} {sum(1 for j in s1 if LAY[j[0]]['part'] == p)}" for p in ("N8", "N10", "T8", "F")))
    if PRED.exists():
        pred = load_pred(check=False)
        js = [tuple(j) for j in pred["jobs"]]
        print(f"\nstage 2 (from {PRED}): {len(js)} jobs, "
              f"{sum(1 for j in js if not (FEAT / fname(*j)).exists())} to run; dropped layouts: "
              f"{pred['budget']['dropped_layouts'] or 'none'}")
        for p in BLOCK_ORDER:
            print(f"  {p:3s} {sum(1 for j in js if LAY[j[0]]['part'] == p)} jobs")
        summary(pred)
        return
    old = [n for n, L in LAY.items() if L["part"] not in NEW_PARTS]
    designs = compute_designs(old)
    print("\nexisting layouts (index from existing zero-field files; classes are fixed in the pre-registration)")
    tot = defaultdict(float)
    for n, D in designs.items():
        ss = " ".join(f"{s}:{D['sites'][str(s)]['cls'][:3]}({D['sites'][str(s)]['u']:.3g}->"
                      f"{D['sites'][str(s)]['partner']})" for s in D["single"])
        un = " ".join(f"{x['role']}{tuple(x['sites'])}" + ("" if x["blind"] else "*")
                      + ("[clean]" if x.get("clean") else "") + ("" if x.get("valid", True) else "[INVALID]")
                      for x in D["units"])
        js = jobs_of(D)
        tot[D["part"]] += len(js)
        tot[D["part"] + "_s"] += len(js) * est_secs(n, {})
        print(f"{n:12s} {D['part']:3s} single {ss or '-'} | {un or '-'} | {len(js)} jobs")
    print("(* = feature files exist from the earlier study: not blind, reused)")
    print("\nstage 2 job counts (existing layouts exact; new layouts: single-site jobs exact, multi-site capped)")
    rows = [("N8", 28 * 4 * 4, CAP_PAIR["N8"] * 4, 11 * 1.3), ("N10", 16 * 5 * 4, CAP_PAIR["N10"] * 4, 41 * 1.3),
            ("T8", 4 * 5 * 4, 0, 21 * 1.3)]
    total = 0.0
    for p, a, b, sec in rows:
        print(f"  {p:3s} single {a}, multi-site at most {b}: about {(a + b) * sec:.0f} core-s at most")
        total += (a + b) * sec
    for p in ("E", "EX", "F", "TF"):
        print(f"  {p:3s} {tot[p]:.0f} jobs: about {tot[p + '_s']:.0f} core-s")
        total += tot[p + "_s"]
    st1 = 28 * 4 * 11 * 1.3 + 16 * 4 * 41 * 1.3 + 16 * 21 * 1.3 + 200
    print(f"  stage 1 about {st1:.0f} core-s; total at most about {total + st1:.0f} core-s = "
          f"{(total + st1) / 4 / 3600:.2f} h on 4 workers (budget rule limit {BUDGET_S / 3600:.1f} h)")
    return designs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    for flag in ("stage1", "stage2", "analyse", "selftest", "list", "smoke"):
        ap.add_argument("--" + flag, action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.list:
        list_design()
    elif a.smoke:
        smoke()
    elif a.stage1:
        stage1(a.workers)
    elif a.stage2:
        stage2(a.workers)
    elif a.analyse:
        analyse()
    else:
        ap.print_help()
