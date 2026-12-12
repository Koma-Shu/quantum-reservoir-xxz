"""Pre-registered prospective comparison of three frozen models of the weak-field IPC2 gain
(pre-registration: results/model_comparison_prereg/PREREGISTRATION.md).

The earlier pre-registered test (scripts/mechanism_prereg.py) failed: a near-duplicate partner is close to
necessary for a gain but not sufficient.  Two post-hoc models (M-VD: variance x duplication; M-SEG: segment
length) and the original partner rule (M-P) are frozen here, form and coefficients, and compared on layouts
that have never been simulated with a field.

Target: mean over seeds 0-3 of dIPC2 for a +0.1 z field on one non-input site.  Model, features and estimator
are those of scripts/mechanism_prereg.py and scripts/replication_specificity.py (imported): open XXZ chain,
J=1, Delta=0.5, tau=theta=1, T=2000, reset injection, readout X, Y, Z per site and ZZ per bond,
capacities() of scripts/n11_replica2.py (xfit, delays 1-8, ridge 1e-3, washout 100).

Two-stage protocol:
  --stage1   checks the frozen coefficients against the committed training files, runs the zero-field jobs
             of all layouts (seeds 0-3), computes the zero-field predictors and the three frozen-model
             predictions per site, fixes the units of the secondary claims, applies the budget rule and
             writes predictions.json with the full stage-2 job list.  No capacity is computed.
  --stage2   all lambda=0.1 jobs listed in predictions.json (skips existing files, atomic writes).
             Refuses to start unless predictions.json is committed and scripts/, src/ are unchanged.
  --analyse  scores the models and evaluates the decision rules -> evaluation.json.  Refuses while any job
             file is missing; run once.
  --selftest layout rule, exclusion of every earlier layout, coefficient refit, geometry, scoring and
             decision rules on synthetic numbers, propagator and features against dense references.
  --list     layouts, geometry cells, job counts and compute estimate.

Scratch mode: with the environment variable MODEL_CMP_OUT set, all output goes to that directory and the git
guards are skipped.  With MODEL_CMP_FAKE=1 (scratch mode only) the simulation is replaced by random numbers so
that the three stages can be exercised end to end without producing any real result.

Condition labels: "zero", or "f" + the field site (field +0.1), e.g. f4.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"  # one core per worker; must be set before numpy is imported

import numpy as np  # noqa: E402

sys.path.insert(0, "scripts")
import mechanism_prereg as mp  # noqa: E402  (index code, layout helpers, git helpers; imports the model code)

rs, m = mp.rs, mp.m
T, LAM, SEEDS, W0 = mp.T, mp.LAM, mp.SEEDS, mp.W0
REPO_OUT = Path("results/model_comparison_prereg")
SCRATCH = "MODEL_CMP_OUT" in os.environ
OUT = Path(os.environ["MODEL_CMP_OUT"]) if SCRATCH else REPO_OUT
FAKE = os.environ.get("MODEL_CMP_FAKE") == "1"
FEAT = OUT / "features"
PRED = OUT / "predictions.json"
EVAL = OUT / "evaluation.json"
TRAIN = [Path("results/mechanism_prereg/evaluation.json"), Path("results/mechanism_prereg/predictions.json")]
GUARDED = ["scripts", "src", str(REPO_OUT / "PREREGISTRATION.md")] + [str(p) for p in TRAIN]
HASHED = ["scripts/model_comparison_prereg.py", "scripts/mechanism_prereg.py", "scripts/replication_specificity.py",
          "scripts/n11_replica2.py"] + [str(p) for p in TRAIN]

# ---------------------------------------------------------------- fixed constants of the pre-registration
MODELS = ("M-P", "M-SEG", "M-VD")
PARTNER_MAX = 0.05                 # partner(s) = 1 if u(s) <= 0.05
GAIN_MIN = 0.15                    # class threshold for predicted and observed mean dIPC2
# Frozen coefficients: ordinary least squares on the 267 blind single-site points of mechanism_prereg.
#   M-P   = c0 + c1*partner
#   M-SEG = c0 + partner*(c1 + c2*(seglen - 1))
#   M-VD  = c0 + partner*(c1 + c2*var + c3*L) + c4*edepth
COEF = {"M-P": (-0.039532286511111604, 0.30387990836344675),
        "M-SEG": (-0.03953228651111166, 0.46773824211278525, -0.17296157451319064),
        "M-VD": (-0.018493558573839095, -0.19550082640324237, 3.713228349958856, 0.09799509302539537,
                 -0.0585259158982311)}
# Sensitivity variant (never deciding): the same forms on 303 points (267 + 36 non-blind single-site points).
COEF303 = {"M-P": (-0.039233846887913044, 0.3725149351454282),
           "M-SEG": (-0.03923384688791256, 0.525987492599439, -0.2041733130414964),
           "M-VD": (-0.018281562996824437, -0.2041915881756152, 3.9204932476500907, 0.09159401032749533,
                    -0.05866639489504794)}
TRAIN_MEAN = 0.09021419121710178   # mean dIPC2 of the 267 training points
# Training range of the predictors (267 points); a new site outside it is flagged, with 10% tolerance on var.
TRAIN_RANGE = dict(u_min=8.029983073600158e-05, var_min=0.03092842521844155, var_max=0.19311690935409048,
                   seglen_max=4, edepth_max=3)
VAR_TOL = 0.10
BAND = (0.04, 0.06)                # u in this band: partner status is knife-edge; flagged
NEAR_CUT = 0.03                    # |prediction - 0.15| below this: predicted class is knife-edge
R2_FLOOR, R2_WEAK = 0.30, 0.50
NBOOT, BOOT_SEED, CI = 10000, 20261213, (2.5, 97.5)
SMALL_U = 0.002                    # small-u cell of the 3-site motif (claim S4)
MATCH_LOGU, MATCH_VAR, MATCH_TOL, MATCH_SHARE, MATCH_MIN = 0.1, 0.004, 0.10, 0.90, 10   # claim S5
BUDGET_S, PLAN_WORKERS, CONTENTION = 4.0 * 3600, 4, 1.3
EST = {(10, 5): 40.6, (9, 4): 30.6, (9, 5): 16.1, (8, 5): 6.0}   # seconds per job under 4 workers; (N, inputs)
BLOCK_ORDER = ["I4", "I3", "X", "D", "P8"]                       # stage-2 job order
PRIMARY_BLOCKS = ("I4", "I3", "X", "D")                          # P8 is reported only
# Input sets used by any earlier script or result that is not in a layout table importable here.
EXTRA_USED = {9: [(1, 3, 6, 8), (0, 2, 6, 7), (0, 3, 6), (0, 4, 6, 7), (0, 2, 4, 6, 8), (0, 2, 6, 8), (1, 3, 5, 7),
                  (0, 3, 5, 6)],
              8: sorted(mp.N8_EXPLORED)}
# Selection quotas (geometry only; see pre-registration, section 3).  Signature = (shorter edge run, longer
# edge run, sorted interior run lengths) of the non-input runs.
Q_I3 = {(10, 5): {(0, 0, (1, 1, 3)): 2, (0, 0, (2, 3)): 1, (0, 1, (1, 3)): 1, (1, 1, (3,)): 1},
        (9, 4): {(0, 0, (1, 1, 3)): 1, (0, 0, (2, 3)): 1, (1, 1, (3,)): 1},
        (9, 5): None}                                            # None: all classes
Q_D = {(10, 5): [(0, 0, (1, 1, 1, 2)), (0, 0, (1, 2, 2)), (0, 1, (1, 1, 2)), (0, 2, (1, 1, 1)), (1, 1, (1, 1, 1)),
                 (0, 1, (2, 2))],
       (9, 5): [(0, 0, (1, 1, 2)), (0, 1, (1, 1, 1)), (0, 0, (2, 2)), (0, 1, (1, 2)), (0, 2, (1, 1)), (1, 1, (1, 1))]}
Q_X = {(9, 5): [((1, 1, (2,)), None), ((0, 0, (2, 2)), None), ((0, 0, (1, 1, 2)), None), ((0, 2, (2,)), 2),
                ((0, 3, (1,)), 2), ((1, 2, (1,)), None), ((0, 1, (1, 2)), 4)],
       (10, 5): [((1, 1, (1, 2)), 2), ((1, 2, (2,)), 1)]}
# The result of the rule, written out; the self-test and stage 1 stop if the rule does not reproduce it.
FROZEN_LAYOUTS = {
    "I4": "N10_01679 N10_01278 N10_01678 N9_0167 N9_01278 N10_01249 N10_01349 N10_01279 N10_01238 N9_0168",
    "I3": "N10_01569 N10_01568 N10_02378 N10_01267 N10_01567 N10_01379 N10_02379 N10_01459 N10_01578 N10_12348 "
          "N9_0156 N9_0248 N9_0158 N9_1237 N9_01568 N9_01267 N9_01567 N9_01248 N9_01268 N9_01348 N9_01378 "
          "N9_02348 N9_01237 N9_04567",
    "D": "N10_02469 N10_01479 N10_02458 N10_02357 N10_12468 N10_01478 N9_02458 N9_02467 N9_01458 N9_01467 "
         "N9_02346 N9_12457",
    "X": "N9_12347 N9_12367 N9_01258 N9_01468 N9_01256 N9_03456 N9_01245 N9_02345 N9_12346 N9_12456 N9_13456 "
         "N9_01257 N9_01367 N9_02367 N9_03457 N10_12368 N10_12568 N10_12367",
    "P8": "N8_01267",
}
# Expected sign of MSE(M-SEG) - MSE(M-VD) per cell family, from the training data (+: M-VD better).
EXPECTED_SIGN = {"sandwiched": 1, "edge_single": 1, "int2": 1, "int3_end": 1, "int3_mid": 1, "int4_end": 1,
                 "int4_inner": -1, "edge_run_first": -1, "edge_run_deep": 1}


# ---------------------------------------------------------------- geometry
def mirror(n, s):
    return tuple(sorted(n - 1 - i for i in s))


def signature(n, s):
    r = mp._runs(n, s)
    lo = sum(b - a + 1 for a, b in r if a == 0)
    hi = sum(b - a + 1 for a, b in r if b == n - 1)
    return (min(lo, hi), max(lo, hi), tuple(sorted(b - a + 1 for a, b in r if a != 0 and b != n - 1)))


def flanks(n, s, a, b):
    """Lengths of the input blocks on the two sides of the non-input run [a, b] (0 at a chain end)."""
    s = set(s)
    lo, j = 0, a - 1
    while j >= 0 and j in s:
        lo, j = lo + 1, j - 1
    hi, j = 0, b + 1
    while j < n and j in s:
        hi, j = hi + 1, j + 1
    return lo, hi


def has_motif(n, s, length):
    """An interior run of this length whose two flanking input blocks both have length >= 2."""
    return any(a > 0 and b < n - 1 and b - a + 1 == length and min(flanks(n, s, a, b)) >= 2
               for a, b in mp._runs(n, s))


def geometry(n, inputs, s):
    """Geometry of non-input site s: run, flanks, cell family and motif keys (mirror-invariant)."""
    a, b = [r for r in mp._runs(n, inputs) if r[0] <= s <= r[1]][0]
    seglen, edge = b - a + 1, a == 0 or b == n - 1
    dist = min(abs(s - i) for i in inputs)
    lo, hi = flanks(n, inputs, a, b)
    if edge:
        fam = "edge_single" if seglen == 1 else ("edge_run_first" if dist == 1 else "edge_run_deep")
    elif seglen <= 2:
        fam = "sandwiched" if seglen == 1 else "int2"
    else:
        fam = f"int{seglen}_" + ("end" if dist == 1 else ("mid" if seglen == 3 else "inner"))
    pos = min((s - a, lo, hi), (b - s, hi, lo))
    return dict(run=[a, b], seglen=seglen, edge=bool(edge), dist_input=dist, edepth=(dist - 1) if edge else 0,
                flanks=sorted((lo, hi)), family=fam,
                motif=f"{'E' if edge else 'I'}{seglen}:{min(lo, hi)}-{max(lo, hi)}",
                site_motif=f"{'E' if edge else 'I'}{seglen}:{pos[0]}:{pos[1]}-{pos[2]}")


# ---------------------------------------------------------------- layouts
def used_sets():
    """{(n, input set)} of every layout that appears in an earlier script or result, with mirrors."""
    used = set()
    for v in rs.LAYOUTS.values():
        used.add((v["n"], tuple(sorted(v["sites"]))))
    for v in mp.LAY.values():
        used.add((v["n"], tuple(sorted(v["sites"]))))
    for table in (rs.N11, mp.N11_SITES):
        for s in table.values():
            used.add((11, tuple(sorted(s))))
    for n, sets in EXTRA_USED.items():
        used |= {(n, tuple(s)) for s in sets}
    for f in glob.glob("results/**/*args.json", recursive=True):
        d = json.loads(Path(f).read_text())
        e = d.get("encoded_sites") if isinstance(d, dict) else None
        if isinstance(e, str):
            e = [int(x) for x in e.split(",") if x.strip()]
        if e and d.get("n_sites"):
            used.add((int(d["n_sites"]), tuple(sorted(int(x) for x in e))))
    return used | {(n, mirror(n, s)) for n, s in used}


def pool(n, k, used):
    g = defaultdict(list)
    for s in mp.classes(n, k):
        if (n, s) not in used:
            g[signature(n, s)].append(s)
    return g


def quota(v, q):
    return [v[((2 * i + 1) * len(v)) // (2 * q)] for i in range(q)]


def select_layouts():
    """Geometry-only selection (pre-registration, section 3): list of (block, n, input set, rule)."""
    used = used_sets()
    out, seen = [], set()

    def add(block, n, s, rule):
        assert (n, s) not in seen and (n, s) not in used and mirror(n, s) != s
        seen.add((n, s))
        out.append((block, n, s, rule))

    P = {nk: pool(*nk, used) for nk in ((10, 5), (9, 4), (9, 5))}
    for (n, k), g in P.items():                                   # I4: both flanks >= 2
        for sg, v in sorted(g.items()):
            for s in v:
                if 4 in sg[2] and has_motif(n, s, 4):
                    add("I4", n, s, "DF4")
    ft = defaultdict(list)                                        # I4: one per other flank type, N = 10
    for sg, v in sorted(P[(10, 5)].items()):
        for s in v:
            if 4 in sg[2] and not has_motif(10, s, 4):
                a, b = [r for r in mp._runs(10, s) if r[1] - r[0] == 3 and r[0] > 0 and r[1] < 9][0]
                ft[tuple(sorted(flanks(10, s, a, b)))].append(s)
    for f, v in sorted(ft.items()):
        add("I4", 10, sorted(v)[0], f"flank type {f}: first of {len(v)}")
    add("I4", 9, (0, 1, 6, 8), "N=9 analogue of flank type (1, 2)")
    for (n, k), g in P.items():                                   # I3
        G = [(sg, v) for sg, v in sorted(g.items()) if 3 in sg[2] and 4 not in sg[2]]
        for sg, v in G:
            for s in v:
                if has_motif(n, s, 3):
                    add("I3", n, s, "DF3")
        for sg, v in G:
            r = [s for s in v if not has_motif(n, s, 3)]
            ps = r if Q_I3[(n, k)] is None else (quota(r, Q_I3[(n, k)][sg]) if sg in Q_I3[(n, k)] else [])
            for s in ps:
                add("I3", n, s, f"{len(ps)} of {len(r)} in {sg}")
    for (n, k), sigs in Q_D.items():                              # D
        for sg in sigs:
            v = [s for s in P[(n, k)][sg] if (n, s) not in seen]
            add("D", n, v[len(v) // 2], f"position {len(v) // 2} of {len(v)} in {sg}")
    for (n, k), items in Q_X.items():                             # X
        for sg, q in items:
            v = [s for s in P[(n, k)][sg] if (n, s) not in seen]
            ps = v if q is None else quota(v, q)
            for s in ps:
                add("X", n, s, f"{len(ps)} of {len(v)} in {sg}")
    add("P8", 8, (0, 1, 2, 6, 7), "N=8 probe (reported only)")
    return out


def lname(n, s):
    return f"N{n}_" + "".join(map(str, s))


def build_layouts():
    L = {}
    for block, n, s, rule in select_layouts():
        L[lname(n, s)] = dict(name=lname(n, s), n=n, sites=tuple(s), block=block, rule=rule,
                              non=[j for j in range(n) if j not in s])
    return L


LAY = build_layouts()


def drop_order():
    """Budget rule: layouts in the order in which they are dropped."""
    by = lambda b, f: [n for n, L in LAY.items() if L["block"] == b and f(L)]  # noqa: E731
    return (by("I4", lambda L: L["rule"] != "DF4")[::-1]
            + by("I3", lambda L: L["rule"] != "DF3" and L["n"] == 10)[::-1]
            + by("I3", lambda L: L["rule"] != "DF3" and L["n"] == 9)[::-1]
            + by("X", lambda L: True)[::-1] + by("D", lambda L: True)[::-1])


def label(s):
    return f"f{s}"


def fname(name, lab, seed):
    return f"{name}_zero_lam0_s{seed}.npz" if lab == "zero" else f"{name}_{lab}_lam{LAM:g}_s{seed}.npz"


# ---------------------------------------------------------------- frozen models
def model_inputs(u, var, seglen, edepth):
    p = 1.0 if u <= PARTNER_MAX else 0.0
    return p, (math.log10(PARTNER_MAX / u) if p else 0.0), var, seglen, edepth


def predict(u, var, seglen, edepth, coef=COEF):
    p, L, var, seglen, edepth = model_inputs(u, var, seglen, edepth)
    a, b, c = coef["M-P"], coef["M-SEG"], coef["M-VD"]
    return {"M-P": a[0] + a[1] * p,
            "M-SEG": b[0] + p * (b[1] + b[2] * (seglen - 1)),
            "M-VD": c[0] + p * (c[1] + c[2] * var + c[3] * L) + c[4] * edepth}


def design_row(model, u, var, seglen, edepth):
    p, L, var, seglen, edepth = model_inputs(u, var, seglen, edepth)
    return {"M-P": [1.0, p], "M-SEG": [1.0, p, p * (seglen - 1)], "M-VD": [1.0, p, p * var, p * L, edepth]}[model]


def training_table():
    """The single-site points of mechanism_prereg from its committed files: (n, inputs, site, u, var, gain,
    blind).  267 blind points (the fit) and 36 further points (sensitivity variant only)."""
    ev, pr = (json.loads(p.read_text()) for p in TRAIN)
    rows, have = [], set()
    for s in ev["units"]["sites"]:
        if s["blind"]:
            L = pr["layouts"][s["layout"]]
            have.add(s["id"])
            rows.append(dict(id=s["id"], layout=s["layout"], n=L["n"], inputs=tuple(L["inputs"]), site=s["site"],
                             u=s["u"], var=s["var"], gain=s["gain"], blind=True))
    for name, L in pr["layouts"].items():
        for lab, g in ev["means"][name].items():
            ss = lab[1:].split("_")
            if len(ss) == 1 and f"{name}:{ss[0]}" not in have:
                S = L["sites"][ss[0]]
                rows.append(dict(id=f"{name}:{ss[0]}", layout=name, n=L["n"], inputs=tuple(L["inputs"]),
                                 site=int(ss[0]), u=S["u"], var=S["var"], gain=g, blind=False))
    for r in rows:
        r.update(geometry(r["n"], r["inputs"], r["site"]))
        r["partner"] = r["u"] <= PARTNER_MAX
    return rows


def refit(rows):
    y = np.array([r["gain"] for r in rows])
    return {k: tuple(float(x) for x in np.linalg.lstsq(
        np.array([design_row(k, r["u"], r["var"], r["seglen"], r["edepth"]) for r in rows]), y, rcond=None)[0])
        for k in MODELS}


def check_frozen():
    """Refit the frozen coefficients from the committed training files; stop on any difference > 1e-9."""
    rows = training_table()
    blind = [r for r in rows if r["blind"]]
    if (len(blind), len(rows)) != (267, 303):
        raise SystemExit(f"training table has {len(blind)} blind and {len(rows)} points; expected 267 and 303")
    worst = 0.0
    for sub, ref in ((blind, COEF), (rows, COEF303)):
        got = refit(sub)
        worst = max([worst] + [abs(a - b) for k in MODELS for a, b in zip(got[k], ref[k])])
    part = [r for r in blind if r["partner"]]
    rng = dict(u_min=min(r["u"] for r in part), var_min=min(r["var"] for r in part),
               var_max=max(r["var"] for r in part), seglen_max=max(r["seglen"] for r in part),
               edepth_max=max(r["edepth"] for r in blind))
    worst = max([worst, abs(float(np.mean([r["gain"] for r in blind])) - TRAIN_MEAN)]
                + [abs(rng[k] - TRAIN_RANGE[k]) for k in rng])
    if worst > 1e-9:
        raise SystemExit(f"frozen coefficients or training range differ from the refit by {worst:.3e}")
    return worst


def flags(u, var, seglen, edepth):
    R, out = TRAIN_RANGE, []
    if u <= PARTNER_MAX:
        if u < R["u_min"]:
            out.append("u below training minimum")
        if not R["var_min"] * (1 - VAR_TOL) <= var <= R["var_max"] * (1 + VAR_TOL):
            out.append("var outside training range")
        if seglen > R["seglen_max"]:
            out.append("segment longer than in training")
    if edepth > R["edepth_max"]:
        out.append("edge depth beyond training")
    return out


# ---------------------------------------------------------------- simulation
def fake_features(name, lab, u, seed):
    """Random numbers with some duplicate structure (scratch tests only; no physics)."""
    L = LAY[name]
    n = L["n"]
    key = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    r = lambda *k: np.random.default_rng([seed, key, *k])  # noqa: E731
    F = r(1).normal(size=(len(u), 4 * n - 1))
    quad = np.roll(u, 1) * np.roll(u, 2)
    for a, b in mp._runs(n, L["sites"]):      # sandwiched sites and mirror pairs inside a run are duplicates
        for j in range(a, b + 1):
            common = r(0, 0 if a == b else a + 1, 0 if a == b else min(j, a + b - j)).normal(size=(len(u), 3))
            v = 0.2 * (common + 0.01 * (b - a + 1) * r(2, j).normal(size=(len(u), 3)))
            if lab == label(j):
                v = v + 0.05 * r(3, j).normal(size=(len(u), 3))
                v[:, 0] += (0.4 if a == b else 0.1) * quad
            F[:, mp.cols(n, j)] = v
    return F


def simulate(name, lab, u):
    L = LAY[name]
    q = rs.make_qrc(L["n"], L["sites"], {} if lab == "zero" else {int(lab[1:]): LAM})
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


def load(name, lab, seed):
    f = np.load(FEAT / fname(name, lab, seed))
    F, u = f["F"], f["u"]
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F)), fname(name, lab, seed)
    return F, u


def stage1_jobs():
    js = [(n, "zero", s) for n in LAY for s in SEEDS]
    js.sort(key=lambda j: (BLOCK_ORDER.index(LAY[j[0]]["block"]), j[2]))
    return js


# ---------------------------------------------------------------- zero-field predictors and predictions
def predictors(name):
    """Per non-input site: seed-mean u(s) (index of mechanism_prereg, section 3), partner site, total variance,
    and u(s) on the two seed halves."""
    L = LAY[name]
    n, non = L["n"], L["non"]
    U, V = [], []
    for seed in SEEDS:
        F = load(name, "zero", seed)[0]
        U.append(mp.u_matrix(F, n, non))
        V.append({s: float(F[W0:][:, mp.cols(n, s)].var(0).sum()) for s in non})
    out = {}
    for s in non:
        um = sorted((float(np.mean([d[(s, t)] for d in U])), t) for t in non if t != s)
        half = [min(float(np.mean([d[(s, t)] for d in U[i:i + 2]])) for t in non if t != s) for i in (0, 2)]
        out[s] = dict(u=um[0][0], partner_site=um[0][1], var=float(np.mean([d[s] for d in V])), u_half=half)
    return out


def site_record(name, s, x):
    L = LAY[name]
    g = geometry(L["n"], L["sites"], s)
    p = predict(x["u"], x["var"], g["seglen"], g["edepth"])
    return dict(id=f"{name}:{s}", layout=name, site=s, N=L["n"], block=L["block"], **x, **g,
                partner=bool(x["u"] <= PARTNER_MAX),
                L=model_inputs(x["u"], x["var"], g["seglen"], g["edepth"])[1],
                pred=p, pred303=predict(x["u"], x["var"], g["seglen"], g["edepth"], COEF303),
                pred_gain={k: bool(v >= GAIN_MIN) for k, v in p.items()},
                near_cut={k: bool(abs(v - GAIN_MIN) < NEAR_CUT) for k, v in p.items()},
                extrapolated=flags(x["u"], x["var"], g["seglen"], g["edepth"]),
                threshold_band=bool(BAND[0] <= x["u"] <= BAND[1]))


def secondary_cells(sites):
    """Units of the secondary claims, fixed from geometry and zero-field predictors only."""
    S = [x for x in sites if x["block"] in PRIMARY_BLOCKS]
    seg = defaultdict(list)
    for x in S:
        seg[(x["layout"], tuple(x["run"]))].append(x)
    df4 = lambda x: x["seglen"] == 4 and not x["edge"] and min(x["flanks"]) >= 2  # noqa: E731
    ids = lambda xs: [x["id"] for x in xs]  # noqa: E731
    mean = lambda xs, k: float(np.mean([x["pred"][k] for x in xs])) if xs else float("nan")  # noqa: E731
    i4 = [x for x in S if x["family"].startswith("int4") and not df4(x)]
    d4 = [x for x in S if df4(x)]
    e3 = [x for x in S if x["family"] == "int3_end"]
    s2_valid = bool(d4) and mean(d4, "M-VD") >= 0.08 and mean(d4, "M-SEG") <= 0.0
    motif = []
    for (lay, run), xs in sorted(seg.items()):
        ends = [x for x in xs if x["family"] == "int3_end"]
        if len(ends) == 2 and all(x["u"] <= SMALL_U for x in ends):
            motif.append(dict(layout=lay, run=list(run), ends=ids(ends), N=ends[0]["N"], flanks=ends[0]["flanks"],
                              scorable={k: bool(not any(x["near_cut"][k] for x in ends)
                                                and len({x["pred_gain"][k] for x in ends}) == 1) for k in MODELS},
                              pred_gain={k: bool(ends[0]["pred_gain"][k]) for k in MODELS}))
    pairs = []
    for a in S:
        for b in S:
            if (a["N"] == 9 and b["N"] == 10 and a["site_motif"] == b["site_motif"]
                    and abs(math.log10(a["u"]) - math.log10(b["u"])) <= MATCH_LOGU
                    and abs(a["var"] - b["var"]) <= MATCH_VAR):
                pairs.append([a["id"], b["id"]])
    return dict(
        S1_int4_other=dict(sites=ids(i4), inner=ids([x for x in i4 if x["family"] == "int4_inner"]),
                           predicted_gain={k: sum(x["pred_gain"][k] for x in i4) for k in MODELS}),
        S2_int4_long_flanks=dict(sites=ids(d4), valid=s2_valid,
                                 mean_prediction={k: mean(d4, k) for k in MODELS}),
        S3_int3=dict(ends_partnered=ids([x for x in e3 if x["partner"]]), ends_all=ids(e3),
                     middle=ids([x for x in S if x["family"] == "int3_mid"])),
        S4_small_u_motif=motif, S5_matched_pairs=pairs)


# ---------------------------------------------------------------- scoring and decision rules
def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    obs, hat = y >= GAIN_MIN, p >= GAIN_MIN
    sse = float(((y - p) ** 2).sum())
    tpr = float((obs & hat).sum() / obs.sum()) if obs.any() else float("nan")
    tnr = float((~obs & ~hat).sum() / (~obs).sum()) if (~obs).any() else float("nan")
    slope, icpt = (np.polyfit(p, y, 1) if np.ptp(p) > 0 else (float("nan"), float("nan")))
    return dict(n=len(y), R2=1 - sse / float(((y - y.mean()) ** 2).sum()),
                R2_training_mean=1 - sse / float(((y - TRAIN_MEAN) ** 2).sum()),
                MSE=sse / len(y), MAE=float(np.abs(y - p).mean()), bias=float((y - p).mean()),
                accuracy=float((obs == hat).mean()), false_pos=int((~obs & hat).sum()),
                false_neg=int((obs & ~hat).sum()), balanced_accuracy=0.5 * (tpr + tnr),
                calibration_slope=float(slope), calibration_intercept=float(icpt))


def boot_pair(y, pa, pb, groups, seed):
    """Paired cluster bootstrap of MSE_a - MSE_b, MAE_a - MAE_b and balanced accuracy b - a (all: positive
    favours b).  Clusters are drawn with replacement, all sites of a cluster kept together."""
    keys = sorted(set(groups))
    g = np.array([keys.index(k) for k in groups])
    G = len(keys)
    J = np.random.default_rng(seed).integers(0, G, (NBOOT, G))
    agg = lambda v: np.bincount(g, weights=np.asarray(v, float), minlength=G)[J].sum(1)  # noqa: E731
    nn = agg(np.ones(len(y)))
    obs = y >= GAIN_MIN

    def ba(p):
        hat = p >= GAIN_MIN
        with np.errstate(divide="ignore", invalid="ignore"):
            return 0.5 * (agg(obs & hat) / agg(obs) + agg(~obs & ~hat) / agg(~obs))
    ci = lambda v: ([float(x) for x in np.percentile(v[np.isfinite(v)], CI)]  # noqa: E731
                    if np.isfinite(v).any() else [float("nan")] * 2)
    return dict(clusters=G, mse=ci(agg((y - pa) ** 2 - (y - pb) ** 2) / nn),
                mae=ci(agg(np.abs(y - pa) - np.abs(y - pb)) / nn), bal_acc=ci(ba(pb) - ba(pa)))


def verdict(S, lay_ci, mot_ci, partner_ci=None):
    """Decision table of the pre-registration (section 6).  S: scores per model; lay_ci, mot_ci: bootstrap
    result of the pair (M-SEG, M-VD) over layouts and over motif classes (positive favours M-VD);
    partner_ci: {candidate: [layout result, motif result]} of the pairs (M-P, candidate)."""
    r2 = {k: S[k]["R2"] for k in MODELS}
    gen = {k: bool(r2[k] >= R2_FLOOR) for k in MODELS}
    out = dict(R2=r2, reaches_floor=gen)
    if not any(gen.values()):
        return dict(out, code="NONE_GENERALISES",
                    text="every model has R2 < 0.30 out of sample: none of the models generalises; no winner")
    if not gen["M-SEG"] and not gen["M-VD"]:
        return dict(out, code="CANDIDATES_DO_NOT_GENERALISE",
                    text="neither post-hoc model reaches R2 0.30; they add nothing prospectively to the partner rule")
    if partner_ci and all(c["mse"][1] < 0 for v in partner_ci.values() for c in v):
        return dict(out, code="PARTNER_RULE_NOT_IMPROVED",
                    text="the partner rule predicts better than both post-hoc models on new layouts")
    sep = {"M-VD": lay_ci["mse"][0] > 0 and mot_ci["mse"][0] > 0,
           "M-SEG": lay_ci["mse"][1] < 0 and mot_ci["mse"][1] < 0}
    for X, Y, sign in (("M-VD", "M-SEG", 1), ("M-SEG", "M-VD", -1)):
        if not sep[X]:
            continue
        # balanced-accuracy interval (M-VD minus M-SEG) excluding 0 in favour of the other model
        against = lay_ci["bal_acc"][1] < 0 if sign == 1 else lay_ci["bal_acc"][0] > 0
        if gen[X] and S[X]["MAE"] < S[Y]["MAE"] and not against and r2[X] > r2["M-P"]:
            weak = r2[X] < R2_WEAK
            return dict(out, code=f"{X}_WINS", weak=bool(weak),
                        text=f"{X} predicts better than {Y} on new layouts" + (" (generalises weakly)" if weak else ""))
        return dict(out, code="INCONCLUSIVE_METRIC_DEPENDENT", favoured_by_mse=X,
                    text=f"MSE favours {X} over {Y}, but the R2 floor, MAE, balanced accuracy or the comparison "
                         "with the partner rule do not agree; inconclusive")
    one = lay_ci["mse"][0] > 0 or mot_ci["mse"][0] > 0 or lay_ci["mse"][1] < 0 or mot_ci["mse"][1] < 0
    return dict(out, code="INCONCLUSIVE_NOT_SEPARATED", bootstraps_disagree=bool(one),
                text="the 95% interval of MSE(M-SEG) - MSE(M-VD) contains 0 in at least one of the two bootstraps; "
                     "M-SEG and M-VD are not separated" + (" (only one bootstrap excludes 0)" if one else ""))


def evaluate(rows, key="pred"):
    """Primary analysis.  rows: dicts with layout, motif, y and the model predictions under `key`."""
    y = np.array([r["y"] for r in rows])
    P = {k: np.array([r[key][k] for r in rows]) for k in MODELS}
    S = {k: scores(y, P[k]) for k in MODELS}
    lay, mot = [r["layout"] for r in rows], [r["motif"] for r in rows]
    pairs = {}
    for a, b in (("M-SEG", "M-VD"), ("M-P", "M-VD"), ("M-P", "M-SEG")):
        pairs[f"{a} - {b}"] = dict(mse_difference=S[a]["MSE"] - S[b]["MSE"], mae_difference=S[a]["MAE"] - S[b]["MAE"],
                                   layout_bootstrap=boot_pair(y, P[a], P[b], lay, BOOT_SEED),
                                   motif_bootstrap=boot_pair(y, P[a], P[b], mot, BOOT_SEED + 1))
    c = pairs["M-SEG - M-VD"]
    vy = float(y.var())
    return dict(n_sites=len(y), n_layouts=len(set(lay)), n_motif_classes=len(set(mot)), var_y=vy,
                observed_gain_share=float((y >= GAIN_MIN).mean()),
                accuracy_always_no_gain=float((y < GAIN_MIN).mean()), scores=S, pairs=pairs,
                confirmatory_interval_over_var_y=[x / vy for x in c["layout_bootstrap"]["mse"]],
                verdict=verdict(S, c["layout_bootstrap"], c["motif_bootstrap"],
                                {k: [pairs[f"M-P - {k}"][b] for b in ("layout_bootstrap", "motif_bootstrap")]
                                 for k in ("M-SEG", "M-VD")}))


def subset_scores(rows, key="pred"):
    if len(rows) < 3:
        return dict(n=len(rows))
    y = [r["y"] for r in rows]
    return {k: scores(y, [r[key][k] for r in rows]) for k in MODELS}


# ---------------------------------------------------------------- git guards
def guard(extra=()):
    """Stop unless the scripts, the model code, the pre-registration, the training files (and `extra`) are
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
    got = defaultdict(list)
    for n, L in LAY.items():
        got[L["block"]].append(n)
    if {b: " ".join(v) for b, v in got.items()} != FROZEN_LAYOUTS:
        raise SystemExit("the selection rule does not reproduce the layouts listed in the pre-registration")
    used = used_sets()
    for L in LAY.values():
        s = L["sites"]
        assert (L["n"], s) not in used and (L["n"], mirror(L["n"], s)) not in used, L["name"]
        assert mirror(L["n"], s) != s and len(set(s)) == len(s) and all(0 <= i < L["n"] for i in s)
        assert L["name"] not in mp.LAY and L["name"] not in rs.LAYOUTS
    for d in sorted(Path("results").glob("*/features")):      # no feature file of any earlier study for them
        if d.parent.name != REPO_OUT.name:
            assert not any(f.name.startswith(n + "_") for f in d.iterdir() for n in LAY), d
    return len(used)


# ---------------------------------------------------------------- stage 1
def projection(names, measured, stage1_wall):
    s2 = sum(len(LAY[n]["non"]) * len(SEEDS) * measured[n] for n in names)
    return stage1_wall + CONTENTION * s2 / PLAN_WORKERS


def apply_budget(measured, stage1_wall):
    keep, dropped = list(LAY), []
    for n in drop_order():
        if projection(keep, measured, stage1_wall) <= BUDGET_S:
            break
        keep.remove(n)
        dropped.append(n)
    return keep, dropped


def stage1(workers):
    if FAKE and not SCRATCH:
        raise SystemExit("MODEL_CMP_FAKE requires MODEL_CMP_OUT")
    head = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    if PRED.exists():
        raise SystemExit(f"{PRED} exists; stage 1 is run once")
    worst = check_frozen()
    nused = check_layouts()
    log(f"frozen coefficients reproduced from the training files (max difference {worst:.1e}); "
        f"{len(LAY)} layouts, none among the {nused} earlier input sets")
    wall = run_jobs(stage1_jobs(), workers, "stage 1 (zero field)")
    sites = {n: [site_record(n, s, x) for s, x in predictors(n).items()] for n in LAY}
    secs = {n: [float(np.load(FEAT / fname(n, "zero", s))["secs"]) for s in SEEDS] for n in LAY}
    measured = {n: float(np.mean(v)) for n, v in secs.items()}
    keep, dropped = apply_budget(measured, wall)
    jobs = [(n, label(s), seed) for n in keep for seed in SEEDS for s in LAY[n]["non"]]
    jobs.sort(key=lambda j: (BLOCK_ORDER.index(LAY[j[0]]["block"]), j[2]))
    kept_sites = [x for n in keep for x in sites[n]]
    pred = dict(
        meta=dict(head_at_stage1=head, fake=FAKE, scratch=SCRATCH, sha256={f: mp.sha(f) for f in HASHED},
                  lam=LAM, seeds=list(SEEDS), rows_from=W0, coefficients=COEF, coefficients_303=COEF303,
                  training_mean=TRAIN_MEAN, training_range=TRAIN_RANGE, refit_max_difference=worst,
                  constants=dict(PARTNER_MAX=PARTNER_MAX, GAIN_MIN=GAIN_MIN, VAR_TOL=VAR_TOL, BAND=list(BAND),
                                 NEAR_CUT=NEAR_CUT, R2_FLOOR=R2_FLOOR, R2_WEAK=R2_WEAK, NBOOT=NBOOT,
                                 BOOT_SEED=BOOT_SEED, SMALL_U=SMALL_U, MATCH_LOGU=MATCH_LOGU, MATCH_VAR=MATCH_VAR,
                                 MATCH_TOL=MATCH_TOL, MATCH_SHARE=MATCH_SHARE, MATCH_MIN=MATCH_MIN)),
        budget=dict(limit_s=BUDGET_S, workers_assumed=PLAN_WORKERS, contention=CONTENTION, stage1_wall_s=wall,
                    stage1_job_seconds=float(sum(map(sum, secs.values()))), measured_secs_per_job=measured,
                    projection_all_s=projection(list(LAY), measured, wall),
                    projection_kept_s=projection(keep, measured, wall), dropped_layouts=dropped),
        layouts={n: dict(n=LAY[n]["n"], inputs=list(LAY[n]["sites"]), block=LAY[n]["block"], rule=LAY[n]["rule"],
                         sites=sites[n]) for n in keep},
        dropped={n: dict(n=LAY[n]["n"], inputs=list(LAY[n]["sites"]), block=LAY[n]["block"], sites=sites[n])
                 for n in dropped},
        cells=secondary_cells(kept_sites), jobs=[list(j) for j in jobs])
    tmp = OUT / "tmp_predictions.json"
    tmp.write_text(json.dumps(pred, indent=1, default=float))
    os.replace(tmp, PRED)
    summary(pred)
    log(f"wrote {PRED}: {len(jobs)} stage-2 jobs, projected total "
        f"{pred['budget']['projection_kept_s'] / 3600:.2f} h on {PLAN_WORKERS} workers, "
        f"dropped layouts: {dropped or 'none'}")
    log("commit predictions.json and run.log before running --stage2")


def summary(pred):
    S = [x for D in pred["layouts"].values() for x in D["sites"] if x["block"] in PRIMARY_BLOCKS]
    log(f"  primary set: {len({x['layout'] for x in S})} layouts, {len(S)} sites, "
        f"{len({x['motif'] for x in S})} motif classes, {sum(x['partner'] for x in S)} with partner, "
        f"{sum(bool(x['extrapolated']) for x in S)} extrapolated, {sum(x['threshold_band'] for x in S)} in the "
        f"u band {BAND}")
    fam = defaultdict(list)
    for x in S:
        fam[x["family"]].append(x)
    for f in EXPECTED_SIGN:
        v = fam.get(f, [])
        if v:
            log(f"  {f:15s} n {len(v):3d}  partner {sum(x['partner'] for x in v):3d}  predicted gain: "
                + "  ".join(f"{k} {sum(x['pred_gain'][k] for x in v):3d}" for k in MODELS)
                + f"  mean |M-VD - M-SEG| {np.mean([abs(x['pred']['M-VD'] - x['pred']['M-SEG']) for x in v]):.3f}")
    c = pred["cells"]
    log(f"  cells: S1 {len(c['S1_int4_other']['sites'])} sites; S2 {len(c['S2_int4_long_flanks']['sites'])} sites, "
        f"valid {c['S2_int4_long_flanks']['valid']}; S3 {len(c['S3_int3']['ends_partnered'])} partnered ends, "
        f"{len(c['S3_int3']['middle'])} middle; S4 {len(c['S4_small_u_motif'])} segments; "
        f"S5 {len(c['S5_matched_pairs'])} matched pairs")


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
    wall = run_jobs([tuple(j) for j in pred["jobs"]], workers, "stage 2 (lambda=0.1)")
    log(f"stage 2 finished in {wall:.0f}s")


# ---------------------------------------------------------------- analysis
def gain(name, s):
    """dIPC2 against the same layout and seed without field, one value per seed."""
    out = []
    for seed in SEEDS:
        F, u = load(name, label(s), seed)
        F0, u0 = load(name, "zero", seed)
        assert np.array_equal(u, u0)
        out.append(float(m.capacities(F, u, 1)["xfit"]["IPC2"]) - float(m.capacities(F0, u0, 1)["xfit"]["IPC2"]))
    return out


def gain_layout(name):
    return name, {s: gain(name, s) for s in LAY[name]["non"]}


def share(xs, f):
    return float(np.mean([bool(f(x)) for x in xs])) if xs else float("nan")


def secondary(pred, R):
    """Secondary claims (section 7).  R: {site id: row with y}."""
    c = pred["cells"]
    rows = lambda ids: [R[i] for i in ids]  # noqa: E731
    hit = lambda x: x["y"] >= GAIN_MIN  # noqa: E731
    mae = lambda xs, k: float(np.mean([abs(x["y"] - x["pred"][k]) for x in xs])) if xs else float("nan")  # noqa: E731
    out = {}
    # S1: interior 4-site segments without two long flanks
    a, inner = rows(c["S1_int4_other"]["sites"]), rows(c["S1_int4_other"]["inner"])
    n_gain, n_neg = sum(map(hit, a)), sum(x["y"] < 0 for x in inner)
    out["S1a_no_gain"] = dict(grade="untested" if len(a) < 8 else ("pass" if n_gain <= len(a) // 10 else "fail"),
                              n=len(a), reaching_threshold=n_gain, allowed=len(a) // 10,
                              partnered_below_threshold_share=share([x for x in a if x["partner"]],
                                                                    lambda x: not hit(x)))
    out["S1b_inner_sites_lose"] = dict(
        grade="untested" if len(inner) < 5 else ("pass" if n_neg >= math.ceil(0.8 * len(inner)) else "fail"),
        n=len(inner), negative=n_neg, needed=math.ceil(0.8 * len(inner)),
        mean=float(np.mean([x["y"] for x in inner])) if inner else float("nan"))
    # S2: interior 4-site segments with both flanks >= 2
    d = rows(c["S2_int4_long_flanks"]["sites"])
    mu = float(np.mean([x["y"] for x in d])) if d else float("nan")
    ok = c["S2_int4_long_flanks"]["valid"] and len(d) >= 8
    out["S2_long_flank_4_segments"] = dict(
        valid=bool(ok), n=len(d), mean_observed=mu, mean_prediction=c["S2_int4_long_flanks"]["mean_prediction"],
        share_reaching_threshold=share(d, hit), mae={k: mae(d, k) for k in MODELS},
        M_SEG="untested" if not ok else ("falsified" if mu > 0.05 else "not falsified"),
        M_VD="untested" if not ok else ("falsified" if mu < 0.0 else "not falsified"))
    # S3: interior 3-site segments
    e, mid = rows(c["S3_int3"]["ends_partnered"]), rows(c["S3_int3"]["middle"])
    rho = mp.spearman([x["pred"]["M-VD"] for x in e], [x["y"] for x in e]) if len(e) >= 3 else float("nan")
    out["S3_SEG_ends_no_gain"] = dict(grade="untested" if len(e) < 8 else ("pass" if share(e, hit) <= 0.25 else "fail"),
                                      n=len(e), share_reaching_threshold=share(e, hit))
    out["S3_VD_ends"] = dict(grade="untested" if len(e) < 8 else
                             ("pass" if mae(e, "M-VD") < mae(e, "M-SEG") and rho > 0 else "fail"),
                             n=len(e), mae={k: mae(e, k) for k in MODELS}, spearman=rho)
    out["S3_middle_no_gain"] = dict(grade="untested" if len(mid) < 8 else
                                    ("pass" if sum(map(hit, mid)) <= len(mid) // 10 else "fail"),
                                    n=len(mid), reaching_threshold=sum(map(hit, mid)), allowed=len(mid) // 10)
    # S4: small-u 3-site motif, units = segments
    segs, per = [], {k: [] for k in MODELS}
    for g in c["S4_small_u_motif"]:
        ends = rows(g["ends"])
        obs = [bool(hit(x)) for x in ends]
        rec = dict(layout=g["layout"], N=g["N"], flanks=g["flanks"], gains=[x["y"] for x in ends],
                   observed="gain" if all(obs) else ("no gain" if not any(obs) else "mixed"))
        for k in MODELS:
            if g["scorable"][k]:
                per[k].append(all(o == g["pred_gain"][k] for o in obs))
        segs.append(rec)
    ends_all = [R[i] for g in c["S4_small_u_motif"] for i in g["ends"]]
    n = len(segs)
    both, none = sum(s["observed"] == "gain" for s in segs), sum(s["observed"] == "no gain" for s in segs)
    out["S4_small_u_3_site_motif"] = dict(
        segments=segs, mae={k: mae(ends_all, k) for k in MODELS},
        per_model={k: dict(grade="untested" if len(v) < 4 else
                           ("pass" if sum(v) >= math.ceil(0.75 * len(v)) else "fail"),
                           scorable=len(v), correct=int(sum(v)), needed=math.ceil(0.75 * len(v)))
                   for k, v in per.items()},
        reading=("untested" if n < 4 else "motif gains" if both >= math.ceil(0.75 * n) else
                 "motif does not gain" if none >= math.ceil(0.75 * n) else "mixed"),
        test_case_N9_0156=next((s for s in segs if s["layout"] == "N9_0156"), None))
    # S5: same zero-field predictors, same gain (N = 9 against N = 10)
    P = [(R[a], R[b]) for a, b in c["S5_matched_pairs"]]
    okp = share(P, lambda ab: abs(ab[0]["y"] - ab[1]["y"]) <= MATCH_TOL)
    out["S5_same_predictors_same_gain"] = dict(
        grade="untested" if len(P) < MATCH_MIN else ("pass" if okp >= MATCH_SHARE else "fail"), n=len(P),
        share_within_tolerance=okp, worst=sorted(([a["id"], b["id"], a["y"], b["y"]] for a, b in P),
                                                key=lambda v: -abs(v[2] - v[3]))[:10])
    return out


def analyse(workers=4):
    pred = load_pred()
    if EVAL.exists():
        raise SystemExit(f"{EVAL} exists; the analysis is run once")
    lay = pred["layouts"]
    need = [(n, lab, s) for n, D in lay.items() for lab in ["zero"] + [label(x["site"]) for x in D["sites"]]
            for s in SEEDS]
    missing = [fname(*j) for j in need if not (FEAT / fname(*j)).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} feature files missing, e.g. {missing[:3]}; no evaluation written")
    with ProcessPoolExecutor(workers) as ex:
        G = dict(ex.map(gain_layout, list(lay)))
    R = {}
    for n, D in lay.items():
        for x in D["sites"]:
            R[x["id"]] = dict(x, y=float(np.mean(G[n][x["site"]])), per_seed=G[n][x["site"]])
    prim = [r for r in R.values() if r["block"] in PRIMARY_BLOCKS]
    primary = evaluate(prim)
    by = lambda f: {str(k): subset_scores([r for r in prim if f(r) == k])  # noqa: E731
                    for k in sorted({f(r) for r in prim}, key=str)}
    fam = {}
    for f, sign in EXPECTED_SIGN.items():
        v = [r for r in prim if r["family"] == f]
        if len(v) < 3:
            continue
        y = np.array([r["y"] for r in v])
        a, b = (np.array([r["pred"][k] for r in v]) for k in ("M-SEG", "M-VD"))
        d = float(((y - a) ** 2).mean() - ((y - b) ** 2).mean())
        fam[f] = dict(n=len(v), layouts=len({r["layout"] for r in v}), mse_seg_minus_vd=d, expected_sign=sign,
                      sign_as_expected=bool(d * sign > 0),
                      layout_interval=boot_pair(y, a, b, [r["layout"] for r in v], BOOT_SEED)["mse"])
    reported = dict(
        by_block=by(lambda r: r["block"]), by_N=by(lambda r: r["N"]), by_family=by(lambda r: r["family"]),
        without_extrapolated=subset_scores([r for r in prim if not r["extrapolated"]]),
        without_threshold_band=subset_scores([r for r in prim if not r["threshold_band"]]),
        coefficients_303=evaluate(prim, "pred303"),
        per_seed={str(s): subset_scores([dict(r, y=r["per_seed"][i]) for r in prim]) for i, s in enumerate(SEEDS)},
        stratified_seg_minus_vd=fam,
        families_with_expected_sign=f"{sum(v['sign_as_expected'] for v in fam.values())} of {len(fam)}",
        probe_P8=[dict(id=r["id"], u=r["u"], var=r["var"], y=r["y"], pred=r["pred"]) for r in R.values()
                  if r["block"] == "P8"],
        dropped_layouts=pred["budget"]["dropped_layouts"])
    out = dict(primary=primary, secondary=secondary(pred, R), reported=reported, sites=list(R.values()),
               meta=dict(fake=FAKE, scratch=SCRATCH, predictions_sha256=mp.sha(PRED)))
    tmp = OUT / "tmp_evaluation.json"
    tmp.write_text(json.dumps(out, indent=1, default=float))
    os.replace(tmp, EVAL)
    log("analysis" + (" [FAKE DATA]" if FAKE else ""))
    for k in MODELS:
        s = primary["scores"][k]
        log(f"  {k:6s} R2 {s['R2']:+.3f}  MAE {s['MAE']:.3f}  accuracy {s['accuracy']:.3f}  balanced "
            f"{s['balanced_accuracy']:.3f}  FP {s['false_pos']}  FN {s['false_neg']}")
    c = primary["pairs"]["M-SEG - M-VD"]
    log(f"  MSE(M-SEG) - MSE(M-VD) = {c['mse_difference']:+.5f}; 95% interval over layouts "
        f"{c['layout_bootstrap']['mse']}, over motif classes {c['motif_bootstrap']['mse']}")
    log(f"  verdict: {primary['verdict']['code']}: {primary['verdict']['text']}")
    for k, v in out["secondary"].items():
        short = {a: b for a, b in v.items() if a in ("grade", "M_SEG", "M_VD", "reading", "n", "valid")}
        if "per_model" in v:
            short.update({k_: v["per_model"][k_]["grade"] for k_ in MODELS})
        log(f"  {k}: " + json.dumps(short))
    log(f"wrote {EVAL}")


# ---------------------------------------------------------------- self-test and listing
def selftest():
    from qrc_xxz.tasks import iid_uniform_input
    # 0. layouts: rule, exclusion of every earlier input set, counts
    nused = check_layouts()
    blocks = Counter(L["block"] for L in LAY.values())
    assert dict(blocks) == dict(I4=10, I3=24, D=12, X=18, P8=1), blocks
    assert sum(len(L["non"]) for L in LAY.values() if L["block"] != "P8") == 288
    assert set(drop_order()) <= set(LAY) and not any(LAY[n]["rule"] in ("DF4", "DF3") or n == "N8_01267"
                                                     for n in drop_order())
    assert (9, (0, 3, 5, 6)) in used_sets() and (10, mirror(10, mp.N10_LIST[0])) in used_sets()
    print(f"layout checks passed: {', '.join(f'{k} {v}' for k, v in blocks.items())}; "
          f"no layout among {nused} earlier input sets (mirrors included)")
    # 1. geometry
    g = geometry(10, (0, 1, 6, 7, 9), 2)
    assert (g["seglen"], g["edge"], g["family"], g["flanks"], g["edepth"]) == (4, False, "int4_end", [2, 2], 0)
    assert geometry(10, (0, 1, 6, 7, 9), 3)["family"] == "int4_inner"
    assert geometry(10, (0, 1, 6, 7, 9), 8)["family"] == "sandwiched"
    g = geometry(9, (0, 1, 2, 4, 5), 8)
    assert (g["family"], g["edepth"], g["seglen"], g["motif"]) == ("edge_run_deep", 2, 3, "E3:0-2")
    assert geometry(9, (0, 1, 5, 6), 2)["site_motif"] == geometry(9, (2, 3, 7, 8), 6)["site_motif"]
    assert geometry(9, (1, 2, 3, 4, 7), 0)["family"] == "edge_single" and has_motif(9, (0, 1, 5, 6), 3)
    assert geometry(8, (0, 1, 5, 6), 3)["family"] == "int3_mid" and not has_motif(10, (0, 1, 2, 4, 9), 4)
    # 2. frozen models: refit from the committed training files, hand-computed predictions
    worst = check_frozen()
    p = predict(0.005, 0.1, 2, 0)
    assert abs(p["M-P"] - 0.26434762185) < 1e-9 and abs(p["M-SEG"] - 0.25524438109) < 1e-9
    assert abs(p["M-VD"] - (-0.018493558573839095 - 0.19550082640324237 + 0.3713228349958856
                            + 0.09799509302539537)) < 1e-12
    q = predict(0.2, 0.1, 3, 2)
    assert q["M-P"] == COEF["M-P"][0] and q["M-SEG"] == COEF["M-SEG"][0]
    assert abs(q["M-VD"] - (COEF["M-VD"][0] + 2 * COEF["M-VD"][4])) < 1e-15
    assert flags(1e-5, 0.03, 4, 0) == ["u below training minimum"]
    assert flags(0.01, 0.02, 2, 0) == ["var outside training range"]
    assert flags(0.2, 0.5, 6, 4) == ["edge depth beyond training"]
    print(f"frozen coefficients reproduced from the 267 and 303 training points (max difference {worst:.1e})")
    # 3. scoring and decision rules on synthetic numbers
    r = np.random.default_rng(1000)
    tr = [x for x in training_table() if x["blind"]]

    def synth(truth, noise, mix=None):
        rows = []
        for x in tr:
            pr_ = predict(x["u"], x["var"], x["seglen"], x["edepth"])
            mu = pr_[truth] if mix is None else 0.5 * (pr_[mix[0]] + pr_[mix[1]])
            rows.append(dict(layout=x["layout"], motif=x["motif"], pred=pr_, y=mu + noise * r.normal()))
        return rows
    codes = {name: evaluate(synth(*a))["verdict"]["code"] for name, a in
             dict(vd=("M-VD", 0.05), seg=("M-SEG", 0.05), p=("M-P", 0.05), noise=("M-VD", 1.5),
                  mix=("M-VD", 0.05, ("M-SEG", "M-VD"))).items()}
    assert codes == dict(vd="M-VD_WINS", seg="M-SEG_WINS", p="PARTNER_RULE_NOT_IMPROVED", noise="NONE_GENERALISES",
                         mix="INCONCLUSIVE_NOT_SEPARATED"), codes
    S = lambda a, b, c, ma=0.1, mb=0.2: {"M-P": dict(R2=a, MAE=0.3), "M-SEG": dict(R2=b, MAE=mb),  # noqa: E731
                                         "M-VD": dict(R2=c, MAE=ma)}
    ci = lambda lo, hi, b=(-0.1, 0.1): dict(mse=[lo, hi], bal_acc=list(b))  # noqa: E731
    v = lambda *a: verdict(*a)["code"]  # noqa: E731
    assert v(S(0.2, 0.29, 0.1), ci(1, 2), ci(1, 2)) == "NONE_GENERALISES"
    assert v(S(0.31, 0.2, 0.1), ci(1, 2), ci(1, 2)) == "CANDIDATES_DO_NOT_GENERALISE"
    assert v(S(0.1, 0.2, 0.4), ci(1, 2), ci(1, 2)) == "M-VD_WINS"
    assert verdict(S(0.1, 0.2, 0.4), ci(1, 2), ci(1, 2))["weak"]
    assert v(S(0.1, 0.2, 0.6), ci(1, 2), ci(-1, 2)) == "INCONCLUSIVE_NOT_SEPARATED"
    assert v(S(0.1, 0.2, 0.6, ma=0.3), ci(1, 2), ci(1, 2)) == "INCONCLUSIVE_METRIC_DEPENDENT"
    assert v(S(0.1, 0.2, 0.6), ci(1, 2, (-0.2, -0.1)), ci(1, 2)) == "INCONCLUSIVE_METRIC_DEPENDENT"
    assert v(S(0.1, 0.6, 0.4, ma=0.3), ci(-2, -1), ci(-2, -1)) == "M-SEG_WINS"
    assert v(S(0.1, 0.6, 0.4, ma=0.3), ci(-2, -1, (0.1, 0.2)), ci(-2, -1)) == "INCONCLUSIVE_METRIC_DEPENDENT"
    assert v(S(0.5, 0.6, 0.4), ci(-1, 1), ci(-1, 1)) == "INCONCLUSIVE_NOT_SEPARATED"
    worse = {k: [ci(-2, -1), ci(-2, -1)] for k in ("M-SEG", "M-VD")}
    assert v(S(0.7, 0.6, 0.4), ci(-2, -1), ci(-2, -1), worse) == "PARTNER_RULE_NOT_IMPROVED"
    assert v(S(0.7, 0.6, 0.4, ma=0.3), ci(-2, -1), ci(-2, -1), dict(worse, **{"M-SEG": [ci(-2, 1), ci(-2, -1)]})) \
        == "INCONCLUSIVE_METRIC_DEPENDENT"
    s = scores([0.0, 0.2, 0.4, 0.1], [0.0, 0.2, 0.1, 0.3])
    assert (s["false_pos"], s["false_neg"], s["accuracy"], s["balanced_accuracy"]) == (1, 1, 0.5, 0.5)
    b1 = boot_pair(np.array([0.0, 1.0, 0.0, 1.0]), np.zeros(4), np.array([0.0, 1.0, 0.0, 1.0]), list("aabb"), 1)
    assert b1["clusters"] == 2 and b1["mse"] == [0.5, 0.5]
    # budget rule
    t = {n: EST[(L["n"], len(L["sites"]))] for n, L in LAY.items()}
    keep, dropped = apply_budget(t, 1800.0)
    assert not dropped and projection(keep, t, 1800.0) < BUDGET_S
    slow = {n: 1.25 * x for n, x in t.items()}
    keep, dropped = apply_budget(slow, 2250.0)
    assert dropped and dropped == drop_order()[:len(dropped)] and projection(keep, slow, 2250.0) <= BUDGET_S
    print("scoring, bootstrap, decision-table and budget-rule checks passed: "
          + ", ".join(f"{k}->{c}" for k, c in codes.items()))
    # 4. propagator with a field against a dense exp(-iH tau)
    for name, s in (("N8_01267", 3), ("N9_0156", 4), ("N10_01679", 3), ("N10_12368", 0)):
        n, h = LAY[name]["n"], {s: LAM}
        assert s in LAY[name]["non"]
        psi = r.normal(size=2 ** n) + 1j * r.normal(size=2 ** n)
        psi /= np.linalg.norm(psi)
        err = float(np.abs(rs._dense_U(n, h)[0] @ psi - rs.make_propagator(n, h) @ psi).max())
        print(f"propagator vs dense expm       {name} f{s}: max|diff| = {err:.2e}")
        assert err < 1e-10
    # 5. end-to-end features against an independent density-matrix simulation (30 steps, throwaway seed)
    u = iid_uniform_input(30, seed=1001)
    for name, lab in (("N8_01267", "zero"), ("N8_01267", "f4"), ("N9_01278", "f3")):
        L = LAY[name]
        a = simulate(name, lab, u)
        b = rs._dense_features(L["n"], L["sites"], {} if lab == "zero" else {int(lab[1:]): LAM}, u)
        wrong = rs._dense_features(L["n"], L["sites"], {L["non"][-1]: 2 * LAM}, u)
        err, w = float(np.abs(a - b).max()), float(np.abs(a - wrong).max())
        print(f"features vs density matrix     {name} {lab}: max|diff| = {err:.2e}  (wrong field: {w:.1e})")
        assert err < 1e-9 and w > 1e-4
    # 6. predictor code on synthetic numbers and the estimator
    n, non = 5, [1, 2, 3, 4]
    F = r.normal(size=(600, 4 * n - 1))
    F[:, mp.cols(n, 3)] = F[:, mp.cols(n, 1)] + 0.1 * r.normal(size=(600, 3))
    U = mp.u_matrix(F, n, non)
    assert 0.005 < U[(3, 1)] < 0.02 and U[(4, 1)] > 0.95
    assert np.isfinite(m.capacities(r.normal(size=(400, 31)), r.uniform(-1, 1, 400), 1)["xfit"]["IPC2"])
    print("selftest passed")


def list_design():
    print(f"{'layout':10s} {'block':5s} {'N':>2s} {'inputs':16s} {'non-input sites: family (flanks)':60s} rule")
    for n, L in LAY.items():
        g = [geometry(L["n"], L["sites"], s) for s in L["non"]]
        cells = " ".join(f"{s}:{x['family'].replace('edge_', 'e').replace('sandwiched', 'sw')}"
                         for s, x in zip(L["non"], g))
        print(f"{n:10s} {L['block']:5s} {L['n']:2d} {str(L['sites']):16s} {cells:60s} {L['rule']}")
    fam = Counter(geometry(L["n"], L["sites"], s)["family"] for L in LAY.values() if L["block"] != "P8"
                  for s in L["non"])
    print("\nprimary set (blocks I4, I3, X, D): "
          f"{sum(L['block'] != 'P8' for L in LAY.values())} layouts, {sum(fam.values())} sites; by family: "
          + ", ".join(f"{k} {fam[k]}" for k in EXPECTED_SIGN))
    print(f"\n{'block':5s} {'layouts':>7s} {'sites':>5s} {'stage-1 jobs':>12s} {'stage-2 jobs':>12s} "
          f"{'job-seconds':>11s}")
    tot = np.zeros(5)
    for b in BLOCK_ORDER:
        v = [L for L in LAY.values() if L["block"] == b]
        row = np.array([len(v), sum(len(L["non"]) for L in v), 4 * len(v), 4 * sum(len(L["non"]) for L in v),
                        sum(4 * (1 + len(L["non"])) * EST[(L["n"], len(L["sites"]))] for L in v)])
        tot += row
        print(f"{b:5s} {row[0]:7.0f} {row[1]:5.0f} {row[2]:12.0f} {row[3]:12.0f} {row[4]:11.0f}")
    print(f"{'total':5s} {tot[0]:7.0f} {tot[1]:5.0f} {tot[2]:12.0f} {tot[3]:12.0f} {tot[4]:11.0f}")
    t = {n: EST[(L["n"], len(L["sites"]))] for n, L in LAY.items()}
    s1 = sum(4 * x for x in t.values())
    print(f"\nestimate with the per-job times of the earlier run (4 workers): stage 1 {s1 / 4 / 3600:.2f} h, "
          f"all jobs {tot[4] / 4 / 3600:.2f} h without and {CONTENTION * tot[4] / 4 / 3600:.2f} h with the contention "
          f"factor {CONTENTION}; budget-rule projection {projection(list(LAY), t, s1 / 4) / 3600:.2f} h "
          f"(limit {BUDGET_S / 3600:.1f} h)")
    print("drop order of the budget rule: " + " ".join(drop_order()))
    s1j = stage1_jobs()
    print(f"\nstage 1: {len(s1j)} zero-field jobs ({sum(1 for j in s1j if not (FEAT / fname(*j)).exists())} to run)")
    if PRED.exists():
        pred = load_pred(check=False)
        js = [tuple(j) for j in pred["jobs"]]
        print(f"stage 2 (from {PRED}): {len(js)} jobs, {sum(1 for j in js if not (FEAT / fname(*j)).exists())} "
              f"to run; dropped layouts: {pred['budget']['dropped_layouts'] or 'none'}")
    else:
        print(f"stage 2: {int(tot[3])} jobs if no layout is dropped (fixed by stage 1)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    for flag in ("stage1", "stage2", "analyse", "selftest", "list"):
        ap.add_argument("--" + flag, action="store_true")
    a = ap.parse_args()
    if not Path("scripts/model_comparison_prereg.py").exists():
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
