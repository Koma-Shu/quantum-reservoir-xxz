"""Pre-registered final arm: does a private stream that reaches the fielded site p and its near-duplicate
partner r alike, and changes the features of each as much as a split arm changes its odd site, keep the
weak-field IPC2 gain?  (pre-registration: results/alike_arm_prereg/PREREGISTRATION.md)

The study results/pair_control_prereg/ found, on five layouts with six input sites, that a private stream
with 2% of the input variance removes the gain when it is mixed into the two inputs that flank p (ODDp) or
the two that flank r (ODDr), and leaves it when it is mixed into the third neighbourhood c (ODDc).  The
control ODDc changes the features of the pair only 5-13% as much as the split arms, so that study alone does
not separate where the perturbation is placed from how large it is at the pair.

This study adds one arm on the same five layouts and the same seeds:

  ALIKE0.98  all four flank inputs (p - 1, p + 1, r - 1, r + 1) receive the same
             mix = sqrt(0.98) A + sqrt(0.02) V; the two inputs of c receive A.

p and r are then driven by the same stream, and each of them is perturbed like the odd site of a split arm.
A is the stream of every earlier study, V a new private stream.  The arm is the control ODDc with the two
streams exchanged (mix on the pair and everywhere else, a 0.98-correlated copy of it on c); what it adds is
that the change of the pair features, measured from rho1, has the per-site size of the split arms.  It is a
size control within one design, not an independent test (pre-registration, sections 3 and 11).  The reference arm rho1 (A on every input)
and the split arms ODDp0.98, ODDr0.98 (and the control ODDc0.98, for description) are not simulated again:
their feature files of results/pair_control_prereg/features/ are read, never written.  The zero-field files
are checked against the sha256 frozen in that study's predictions.json.  Its field files were not hashed
there; they are hashed in stage 1 of this study, before any field simulation of the new arm, and checked
against these hashes afterwards.  In the same stage the per-seed gains computed from them must equal those
of that study's evaluation.json within 1e-9.

Conditions: zero, single (+0.1 on p).  Test seeds 4-11.  Calibration layouts N8_023567, N10_023457 and
N10_023567, seeds 100-107 (--pilot), as in the earlier study.

Two-stage protocol:
  --stage1   checks the reused files and sources against the frozen hashes, hashes the reused field files and
             compares their gains with the earlier evaluation, runs the 40 zero-field jobs of the new arm,
             gate checks, size check (per site of the pair, and for the pair, relative to each split arm),
             index u(p|r) -> predictions.json, which also carries every threshold and the sha256 of every file
             used or written so far.
  --stage2   the 40 field jobs of the new arm; writes their sha256 to stage2_feature_sha256.json.  Refuses to
             start unless predictions.json is committed and all hashed files are unchanged.
  --analyse  gains, claims, decision table -> evaluation.json (with the sha256 of the 40 field files).  Refuses
             while a job file is missing or differs from its hash; run once.
  --selftest layouts, streams, per-site inputs against an independent dense density-matrix simulation,
             reproduction of existing feature files, size check, grading and decision table.
  --list     cells, job counts, thresholds and compute estimate.
  --pilot    calibration runs on the three pilot layouts (scratch mode only); they include further doses and
             the arm ALLMIX (mixed stream on all six inputs), which are not part of the test.

Scratch mode: with the environment variable ALIKE_OUT set, all output goes to that directory and the git
guards are skipped.  With ALIKE_FAKE=1 or ALIKE_FAKE=2 (scratch mode only) the simulations of the new arm are
replaced by numbers made from the reused rho1 files and random noise, so that the stages can be exercised
end to end without producing any result (1: the made-up arm keeps a gain; 2: it has none).

Layouts, streams of the reused arms, model path, index and measures are imported from
scripts/pair_control_prereg.py (pc), which imports scripts/common_vs_differential_prereg.py (cd),
scripts/independent_input_prereg.py (ii), scripts/mechanism_prereg.py (mp) and
scripts/replication_specificity.py (rs).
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
if "PAIRCTRL_OUT" in os.environ or "PAIRCTRL_FAKE" in os.environ:
    raise SystemExit("unset PAIRCTRL_OUT and PAIRCTRL_FAKE: this study reads the registered files of pair_control_prereg")

import numpy as np  # noqa: E402

sys.path.insert(0, "scripts")
import pair_control_prereg as pc  # noqa: E402  (layouts, reused arms, model path; imports cd, ii, mp, rs)

cd, ii, mp, rs = pc.cd, pc.ii, pc.mp, pc.rs
T, LAM, W0 = pc.T, pc.LAM, pc.W0
grade, ok, jsonable = pc.grade, pc.ok, pc.jsonable
LAY, odd, fname, fields, seeds_of = pc.LAY, pc.odd, pc.fname, pc.fields, pc.seeds_of
SELF = "scripts/alike_arm_prereg.py"
REPO_OUT = Path("results/alike_arm_prereg")
SCRATCH = "ALIKE_OUT" in os.environ
OUT = Path(os.environ["ALIKE_OUT"]) if SCRATCH else REPO_OUT
FAKE = int(os.environ.get("ALIKE_FAKE", "0"))
FEAT = OUT / "features"
PRED = OUT / "predictions.json"
EVAL = OUT / "evaluation.json"
PREREG = str(REPO_OUT / "PREREGISTRATION.md")
REF_DIR = pc.REPO_OUT / "features"            # feature files of the earlier study (read only)
PC_PRED, PC_EVAL = str(pc.REPO_OUT / "predictions.json"), str(pc.REPO_OUT / "evaluation.json")
GUARDED = ["scripts", "src", PREREG, str(pc.RS_EVAL), pc.PREREG, PC_PRED, PC_EVAL]
HASHED_FIXED = [SELF, PREREG, *pc.HASHED_FIXED, PC_PRED, PC_EVAL]

# ---------------------------------------------------------------- fixed constants of the pre-registration
SEEDS, PILOT_SEEDS = pc.SEEDS, pc.PILOT_SEEDS    # test seeds 4-11; calibration seeds 100-107
TEST9, TEST11, TEST, SIZES, PILOTS = pc.TEST9, pc.TEST11, pc.TEST, pc.SIZES, pc.PILOTS
SPLIT = pc.SPLIT                                 # ("p", "r")
RHO = 0.98                                       # rho of the mixed stream (2% private variance), as in the split arms
V_SEED, NOISE_SEED = 20261221, 20261222          # private stream V of this study; noise-matched number
ELIG_MIN, MIN_ELIGIBLE = pc.ELIG_MIN, pc.MIN_ELIGIBLE    # 0.30; at least two eligible layouts of a size (V0)
SZ_LO, SZ_HI = 0.85, 1.15                        # size check: per-site ratios within these bounds; pair ratio >= SZ_LO
RET_MIN = 0.50                                   # K1: Ret(ALIKE) at least this
D_MIN = 0.15                                     # K2: G(ALIKE) - G(ODDx) at least this, for both split arms
LOSS_MAX = 0.25                                  # L1: Ret(ALIKE) at most this
PARTNER_MAX = pc.PARTNER_MAX                     # D1: u(p|r) under ALIKE at zero field at most this (0.05)
U_DIFF_MIN = pc.U_DIFF_MIN                       # D2: u(ODDx) - u(ALIKE) at least this (0.015)
NOISE_DRAWS = pc.NOISE_DRAWS
P0_PREFIX_TOL, REUSE_TOL = pc.P0_PREFIX_TOL, 1e-9
DENSE_SEED, DENSE_STEPS = pc.DENSE_SEED, pc.DENSE_STEPS
PLAN_WORKERS, CONTENTION = 4, 1.3
EST = {8: 3.1, 9: 8.3, 10: 22.8, 11: 76.2}       # seconds per job under 4 workers (measured in the earlier study)
PILOT_EXTRA_RHO = (0.99, 0.8)                    # further doses of the new arm, pilot only
S2_SHA = OUT / "stage2_feature_sha256.json"      # sha256 of the field files of the new arm, written by stage 2


def alike(rho=RHO):
    return f"ALIKE{rho:g}"


def allmix(rho=RHO):
    return f"ALLMIX{rho:g}"


ALIKE = alike()
ALLMIX = allmix()        # pilot only: the mixed stream on all six inputs, i.e. rho1 with the common stream renamed
REF_ARMS = ["rho1", odd("p"), odd("r"), odd("c")]            # reused arms (ODDc for description only)
CELLS = [(n, a) for n in TEST for a in REF_ARMS + [ALIKE]]
NEW_CELLS = [(n, ALIKE) for n in TEST]
PILOT_CELLS = [(n, a) for n in PILOTS for a in REF_ARMS + [ALIKE] + [alike(r) for r in PILOT_EXTRA_RHO] + [ALLMIX]]
# existing files of the earlier study that are simulated again in full and must be reproduced bit for bit
REPRO = dict(zero=[("N9_023567", odd("p"), "zero", 4), ("N9_012457", odd("r"), "zero", 7),
                   ("N9_023457", "rho1", "zero", 9), ("N11_014679", odd("r"), "zero", 5),
                   ("N11_134678", "rho1", "zero", 10)],
             single=[("N9_023567", odd("r"), "single", 6), ("N9_012457", "rho1", "single", 11),
                     ("N9_023457", odd("p"), "single", 8), ("N11_014679", "rho1", "single", 9),
                     ("N11_134678", odd("r"), "single", 4)])


def is_alike(arm):
    return arm.startswith("ALIKE")


def is_new(arm):
    """Arms simulated by this study (ALLMIX in the pilot only)."""
    return arm.startswith(("ALIKE", "ALLMIX"))


def flank_sites(name):
    L = LAY[name]
    return (L["p"] - 1, L["p"] + 1, L["r"] - 1, L["r"] + 1)


def alike_contiguous(name):
    """True if the four flank inputs form one stretch of the input row (c at an end of the row of three)."""
    return LAY[name]["mid"] != "c"


def jobs_of(conds, cs):
    return sorted([(n, a, c, s) for n, a in cs for c in conds for s in seeds_of(n)],
                  key=lambda j: (LAY[j[0]]["n"], j[0], j[1], j[2], j[3]))


def est_secs(js):
    return sum(EST[LAY[j[0]]["n"]] for j in js)


# ---------------------------------------------------------------- inputs
def private(seed):
    return np.random.default_rng([V_SEED, seed]).uniform(-1, 1, size=T)


def inputs(name, arm, seed):
    """(U, S, labels) as pc.inputs.  ALIKE<rho>: the four flank inputs of p and r receive the same
    mix = sqrt(rho) A + sqrt(1 - rho) V, the two inputs of c receive A; scored on the two sources (A, V).
    ALLMIX<rho> (pilot only): all six inputs receive mix."""
    if not is_new(arm):
        return pc.inputs(name, arm, seed)
    L, rho = LAY[name], float(arm[5:] if is_alike(arm) else arm[6:])
    A, V = ii.common(seed), private(seed)
    mix = np.sqrt(rho) * A + np.sqrt(1 - rho) * V
    sel = flank_sites(name) if is_alike(arm) else L["sites"]
    assert len(set(flank_sites(name))) == 4 and set(flank_sites(name)) | set(L["c"]) == set(L["sites"]), name
    return np.stack([mix if j in sel else A for j in L["sites"]], 1), np.c_[A, V], ["A", "v1"]


# ---------------------------------------------------------------- files
def path_of(job, pilot=False):
    """New-arm files (and, in the pilot, all files) live in this study's feature directory; the reused arms
    of the test are read from the feature directory of the earlier study."""
    assert pilot or not job[1].startswith("ALLMIX"), job          # ALLMIX is a pilot arm
    return (FEAT if pilot or is_new(job[1]) else REF_DIR) / fname(*job)


def load(job, pilot=False):
    """(F, S, labels) of a job; the stored input is checked against the regenerated streams."""
    name, arm, cond, seed = job
    U, S, lab = inputs(name, arm, seed)
    d = np.load(path_of(job, pilot))
    want_fake = bool(FAKE) and is_alike(arm) and not pilot
    assert np.array_equal(d["U"], U) and bool(d["fake"]) == want_fake, fname(*job)
    F = d["F"]
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F))
    return F, S, lab


def fake_features(job):
    """Made-up features of the new arm (scratch tests only; no physics): the reused rho1 file with the features
    of p and of r scaled by one common random factor per step, plus noise elsewhere.  With ALIKE_FAKE=2 the
    zero-field rho1 file is used for both conditions, so that the made-up arm has no gain."""
    name, arm, cond, seed = job
    L = LAY[name]
    n = L["n"]
    F = np.load(REF_DIR / fname(name, "rho1", "zero" if FAKE == 2 else cond, seed))["F"].copy()
    r = np.random.default_rng([seed, n, len(name), int(cond == "single" and FAKE == 2)])
    pr = mp.cols(n, L["p"]) + mp.cols(n, L["r"])
    mean = F[:, pr].mean(0)
    F[:, pr] = mean + (F[:, pr] - mean) * (1 + 0.15 * r.normal(size=(T, 1)))
    rest = [k for k in range(4 * n - 1) if k not in pr]
    F[:, rest] += 0.05 * F[:, rest].std(0) * r.normal(size=(T, len(rest)))
    return F


def run_job(arg):
    job, pilot = arg
    name, arm, cond, seed = job
    dst = path_of(job, pilot)
    assert dst.parent == FEAT, job                      # nothing is ever written to the earlier study
    if dst.exists():
        return dict(job=job, secs=0.0, skipped=True)
    U, S, lab = inputs(name, arm, seed)
    t0 = time.time()
    F = fake_features(job) if FAKE else pc.simulate(name, cond, U)
    secs = time.time() - t0
    assert F.shape == (T, 4 * LAY[name]["n"] - 1) and np.all(np.isfinite(F))
    tmp = FEAT / ("tmp_" + fname(*job))                 # written under another name, then renamed
    np.savez_compressed(tmp, F=F, U=U, secs=secs, fake=bool(FAKE))
    os.replace(tmp, dst)
    return dict(job=job, secs=secs, skipped=False)


def log(msg):
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as fh:
        fh.write(msg + "\n")


def run_jobs(js, workers, tag, pilot=False):
    FEAT.mkdir(parents=True, exist_ok=True)
    todo = [j for j in js if not path_of(j, pilot).exists()]
    log(f"{tag}: {len(js)} jobs, {len(js) - len(todo)} already present, {len(todo)} to run, {workers} workers"
        + (" [FAKE DATA]" if FAKE else ""))
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(run_job, [(j, pilot) for j in todo]), 1):
            log(f"  {i}/{len(todo)} {' '.join(map(str, r['job']))} {r['secs']:.0f}s (total {time.time() - t0:.0f}s)")
    return time.time() - t0


# ---------------------------------------------------------------- measures
def score_job(arg):
    """Capacities and index of one feature file; for a zero-field file also the p - r feature difference and,
    for any arm but rho1, the perturbation sizes relative to rho1 (cd.pert_profile: p, r, the pair, all
    features, every site, the ZZ block).  In the pilot, where the arm ALLMIX exists, also the perturbation of
    ALIKE relative to ALLMIX of the same rho."""
    job, pilot = arg
    name, arm, cond, seed = job
    L = LAY[name]
    n, p, r = L["n"], L["p"], L["r"]
    F, S, lab = load(job, pilot)
    um = mp.u_matrix(F, n, L["non"])
    out = dict(ii.score(F, S, lab, seed), u={str(t): um[(p, t)] for t in L["non"] if t != p})
    if cond == "zero":
        F1 = F if arm == "rho1" else load((name, "rho1", "zero", seed), pilot)[0]
        pcol, rcol = mp.cols(n, p), mp.cols(n, r)
        out["pair_diff"] = float(np.sqrt(((F[W0:][:, pcol] - F[W0:][:, rcol]) ** 2).mean(0).sum()
                                         / F1[W0:][:, pcol].var(0).sum()))
        if arm != "rho1":
            out["pert"] = cd.pert_profile(F, F1, L)
        ref = (name, allmix(float(arm[5:])), "zero", seed) if pilot and is_alike(arm) else None
        if ref and path_of(ref, True).exists():
            q = cd.pert_profile(F, load(ref, True)[0], L)
            out["pert_from_allmix"] = {k: q[k] for k in ("pair", "p", "r", "all")}
    return job, out


def cell_of(sc, name, arm):
    """pc.cell_stage1 plus the p - r feature difference of every arm (rho1 included) and, in the pilot, the
    perturbation of ALIKE measured from ALLMIX."""
    c = pc.cell_stage1(sc, name, arm)
    z = [sc[(name, arm, "zero", s)] for s in seeds_of(name)]
    c["pair_diff"] = float(np.mean([x["pair_diff"] for x in z]))
    if "pert_from_allmix" in z[0]:
        c["pert_from_allmix"] = {k: float(np.mean([x["pert_from_allmix"][k] for x in z])) for k in z[0]["pert_from_allmix"]}
    return c


def score_all(js, workers, pilot=False):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(score_job, [(j, pilot) for j in js], chunksize=2))


def size_units(C, names, arm=ALIKE):
    """Pair part of the size check, one unit per (layout, split arm x), zero field, perturbations measured
    from rho1: ratio = pert_pair(ALIKE) / pert_pair(ODDx).  lower (required): ratio >= SZ_LO; upper (decides
    the wording about the pair as a whole, never the code): ratio <= SZ_HI."""
    out = []
    for n in names:
        a = C[(n, arm)]
        for x in SPLIT:
            d = C[(n, odd(x))]
            per = np.array(a["pert_per_seed"]["pair"]) / np.array(d["pert_per_seed"]["pair"])
            q = a["pert"]["pair"] / d["pert"]["pair"]
            out.append(dict(layout=n, split=x, pair_alike=a["pert"]["pair"], pair_split=d["pert"]["pair"], ratio=q,
                            ratio_seed_min=float(per.min()), ratio_seed_max=float(per.max()),
                            lower=bool(q >= SZ_LO), upper=bool(q <= SZ_HI)))
    return out


def site_units(C, names, arm=ALIKE):
    """Per-site part of the size check (required), one unit per layout: pert_p(ALIKE) / pert_p(ODDp) and
    pert_r(ALIKE) / pert_r(ODDr), each compared with the site that the split arm perturbs most, both within
    SZ_LO..SZ_HI; balance = pert_p(ALIKE) / pert_r(ALIKE)."""
    out = []
    for n in names:
        a, dp, dr = C[(n, arm)]["pert"], C[(n, odd("p"))]["pert"], C[(n, odd("r"))]["pert"]
        qp, qr = a["p"] / dp["p"], a["r"] / dr["r"]
        out.append(dict(layout=n, p_alike=a["p"], r_alike=a["r"], p_ODDp=dp["p"], r_ODDr=dr["r"], ratio_p=qp,
                        ratio_r=qr, balance=a["p"] / a["r"], all_alike=a["all"],
                        within=bool(SZ_LO <= qp <= SZ_HI and SZ_LO <= qr <= SZ_HI)))
    return out


def stage1_units(C, names, arm=ALIKE):
    """Per-unit records of the zero-field checks of the layouts `names`."""
    u = lambda n, a: C[(n, a)]["u_given_r"]  # noqa: E731
    return dict(SZ=size_units(C, names, arm), sites=site_units(C, names, arm),
                D1=[dict(layout=n, u=u(n, arm), u_rho1=u(n, "rho1"), holds=bool(u(n, arm) <= PARTNER_MAX))
                    for n in names],
                D2=[dict(layout=n, split=x, diff=u(n, odd(x)) - u(n, arm),
                         holds=bool(u(n, odd(x)) - u(n, arm) >= U_DIFF_MIN)) for n in names for x in SPLIT],
                pair_diff=[dict(layout=n, alike=C[(n, arm)]["pair_diff"], rho1=C[(n, "rho1")]["pair_diff"],
                                **{f"ODD{x}": C[(n, odd(x))]["pair_diff"] for x in "prc"}) for n in names],
                control=[dict(layout=n, u_alike=u(n, arm), u_ODDc=u(n, odd("c")), pair_ODDc=C[(n, odd("c"))]["pert"]["pair"],
                              p_ODDc=C[(n, odd("c"))]["pert"]["p"], r_ODDc=C[(n, odd("c"))]["pert"]["r"],
                              **({"from_allmix": C[(n, arm)]["pert_from_allmix"]} if "pert_from_allmix" in C[(n, arm)] else {}))
                         for n in names])


def stage1_grades(units, names):
    """Grades of the zero-field checks restricted to the layouts `names` (every unit must hold)."""
    sel = lambda k: [q for q in units[k] if q["layout"] in names]  # noqa: E731
    g = lambda v: grade(v, allow=False)  # noqa: E731
    return dict(SZ_site=g([q["within"] for q in sel("sites")]), SZ_low=g([q["lower"] for q in sel("SZ")]),
                pair_within=g([q["upper"] for q in sel("SZ")]),          # wording only
                D1=g([q["holds"] for q in sel("D1")]), D2=g([q["holds"] for q in sel("D2")]))


def noise_gain(arg):
    """Analysis-only number (no claim): the rho1 features plus i.i.d. Gaussian noise whose per-feature sd equals
    that of F_zero(arm) - F_zero(rho1) (rows W0 onward); gain on the 36 targets of stream A."""
    name, arm, seed, pilot = arg
    F0, S, lab = load((name, "rho1", "zero", seed), pilot)
    F1 = load((name, "rho1", "single", seed), pilot)[0]
    sd = (load((name, arm, "zero", seed), pilot)[0] - F0)[W0:].std(0)
    Y = ii.targets(S, lab)[0]
    g = []
    for k in range(NOISE_DRAWS):
        r = np.random.default_rng([NOISE_SEED, seed, k])
        g.append(ii.caps(F1 + r.normal(size=F1.shape) * sd, Y).sum() - ii.caps(F0 + r.normal(size=F0.shape) * sd, Y).sum())
    return arg, float(np.mean(g))


def add_noise(R, cs, workers, pilot=False):
    args = [(n, a, s, pilot) for n, a in cs if is_alike(a) for s in seeds_of(n)]
    with ProcessPoolExecutor(workers) as ex:
        for (n, a, s, _), g in ex.map(noise_gain, args):
            R[(n, a)].setdefault("G_noise_per_seed", []).append(g)
    for r in R.values():
        if "G_noise_per_seed" in r:
            r["G_noise"] = float(np.mean(r["G_noise_per_seed"]))


# ---------------------------------------------------------------- claims and decision table
KEYS = pc.KEYS      # G (cross-validated total; primary), G_ins (in-sample), G_AA (the 36 targets of stream A)


def ak_claims(R, names, key="G", arm=ALIKE):
    """Claims of the layouts `names` (the eligible layouts of one size), judged on seed means.
    K1 (one unit per layout): Ret(ALIKE) >= RET_MIN.  K2 (one unit per layout and split arm):
    G(ALIKE) - G(ODDx) >= D_MIN.  L1 (per layout): Ret(ALIKE) <= LOSS_MAX.  S1 (per layout, split arm and
    seed): G(ALIKE) > G(ODDx).  Ret is always G / G(rho1) of the same layout and estimator."""
    G = lambda n, a: R[(n, a)][key]  # noqa: E731
    g = lambda v: grade(v, allow=False)  # noqa: E731
    units = [(n, x) for n in names for x in SPLIT]
    lab = lambda n, x: f"{n}/{x}"  # noqa: E731
    ret = {n: G(n, arm) / G(n, "rho1") for n in names}
    con = {lab(n, x): G(n, arm) - G(n, odd(x)) for n, x in units}
    sign = [a > b for n, x in units for a, b in zip(R[(n, arm)][key + "_per_seed"], R[(n, odd(x))][key + "_per_seed"])]
    cl = dict(K1=g([ret[n] >= RET_MIN for n in names]), K2=g([con[lab(n, x)] >= D_MIN for n, x in units]),
              L1=g([ret[n] <= LOSS_MAX for n in names]), S1=g(sign))
    num = dict(G_alike={n: G(n, arm) for n in names}, Ret_alike=ret, contrast=con,
               Ret_alike_seed_min={n: float(np.min(np.array(R[(n, arm)][key + "_per_seed"])
                                                   / np.array(R[(n, "rho1")][key + "_per_seed"]))) for n in names},
               Ret_split={lab(n, x): G(n, odd(x)) / G(n, "rho1") for n, x in units},
               Ret_control={n: G(n, odd("c")) / G(n, "rho1") for n in names if (n, odd("c")) in R},
               alike_minus_control={n: G(n, arm) - G(n, odd("c")) for n in names if (n, odd("c")) in R},
               S1_units=len(sign), S1_holding=int(sum(sign)))
    return cl, num


def ak_verdict(g):
    """Decision table (first matching row).  g: grades of P0, V0, D1, D2, SZ_site, SZ_low, K1, K2, L1."""
    if not ok(g["P0"]):
        return dict(row=1, code="INVALID", text="gate P0 failed; nothing is reported as a result")
    if not ok(g["V0"]):
        return dict(row=2, code="NO_REFERENCE_GAIN", text=f"fewer than two layouts of this size have a gain of at "
                    f"least {ELIG_MIN:g} at rho1; the arm is not interpreted for this size")
    if not (ok(g["D1"]) and ok(g["D2"])):
        return dict(row=3, code="NOT_ALIKE", text="in at least one layout the new arm does not leave p and r alike "
                    "at zero field (pair index above the bound, or not clearly below that of the split arms); the "
                    "arm is not a test of a perturbation applied alike and is not interpreted")
    if not (ok(g["SZ_site"]) and ok(g["SZ_low"])):
        return dict(row=4, code="SIZE_NOT_MATCHED", text="in at least one unit the new arm does not change a site of "
                    "the pair 0.85 to 1.15 times as much as the split arm changes its odd site, or changes the pair "
                    "as a whole less than 0.85 times as much; the arm does not control the size of the perturbation, "
                    "and its gain is reported without a claim")
    if ok(g["K1"]) and ok(g["K2"]):
        return dict(row=5, code="ALIKE_KEEPS", text="a private stream that reaches p and r alike keeps at least half "
                    "of the gain in every layout, and at least 0.15 more gain than either split arm, while it changes "
                    "each site of the pair as much as a split arm changes its odd site (within 0.85-1.15; change "
                    "measured from the rho1 features). The arm is the control ODDc with the two streams exchanged, so "
                    "this is a size control within one design that agrees with the registered ODDc result; it is "
                    "not an independent test")
    if ok(g["L1"]):
        return dict(row=6, code="LOSS_WHEN_ALIKE", text="a private stream that reaches p and r alike, and changes "
                    "each site of the pair as much as a split arm changes its odd site, removes the gain in every "
                    "layout; the loss in the split arms is then not shown to depend on driving p and r differently, "
                    "and this counts against the differential reading on these layouts")
    if ok(g["K1"]):
        return dict(row=7, code="KEEPS_WITHOUT_MARGIN", text="the new arm keeps at least half of the gain in every "
                    "layout, but in at least one unit it is not 0.15 above the split arm")
    return dict(row=8, code="PARTIAL", text="the new arm keeps less than half of the gain in at least one layout and "
                "does not lose it in every layout; a perturbation applied alike, of the per-site size of the split "
                "arms, is then not shown to be tolerated, and the numbers are reported without a claim")


SCOPE_SAME = ("each site of the pair is changed 0.85-1.15 times as much as in a split arm, and so is the pair as a "
              "whole")
SCOPE_LARGER = ("each site of the pair is changed 0.85-1.15 times as much as in a split arm; the pair as a whole is "
                "changed more than 1.15 times as much, because both sites are changed instead of one; 'of the same "
                "size' is used per site only")


def ak_flags(v, cl, s1, units, el, excluded, e1, e2):
    """Flags of a verdict (rows 3-8).  They qualify the wording and never change the code."""
    f = []
    if v["row"] <= 2:
        return f
    sz = [q["ratio"] for q in units["SZ"] if q["layout"] in el]
    if v["code"] == "ALIKE_KEEPS":
        v["scope"] = SCOPE_SAME if ok(s1["pair_within"]) else SCOPE_LARGER
    if v["row"] >= 5 and not ok(s1["pair_within"]):
        f.append(f"pair perturbation larger than in the split arms (ratio {min(sz):.2f} to {max(sz):.2f})")
    if v["row"] >= 5 and not ok(cl["S1"]):
        f.append("not above the split arms on every seed (S1)")
    if e1 != v["code"]:
        f.append(f"estimator-dependent (E1: {e1})")
    if e2 != v["code"]:
        f.append(f"target-set-dependent (E2: {e2})")
    if excluded:
        f.append("layouts without a reference gain excluded: " + ", ".join(excluded))
    return f


def ak_block(R, names, units, p0, arm=ALIKE):
    """Eligible layouts, claims, numbers and code of one size.  units: zero-field per-unit records."""
    el = pc.eligible(R, names)
    s1 = stage1_grades(units, el)
    v0 = pc.v0_grade(names, el)
    res = {}
    for key in KEYS:
        cl, num = ak_claims(R, el, key, arm)
        res[key] = dict(claims=cl, numbers=num, verdict=ak_verdict(dict(cl, P0=p0, V0=v0, **s1)))
    per_layout = {n: ak_verdict(dict(ak_claims(R, [n], "G", arm)[0], P0=p0, V0="pass", **stage1_grades(units, [n])))["code"]
                  for n in el}                              # descriptive: the table applied to one layout alone
    o = dict(layouts=names, eligible=el, excluded=[n for n in names if n not in el],
             reference_gain={n: R[(n, "rho1")]["G"] for n in names}, V0=v0, stage1=s1,
             claims=res["G"]["claims"], numbers=res["G"]["numbers"], verdict=res["G"]["verdict"],
             per_layout_codes_descriptive=per_layout,
             noise_matched={n: dict(G_AA=R[(n, arm)]["G_AA"], G_noise=R[(n, arm)]["G_noise"])
                            for n in names if "G_noise" in R[(n, arm)]},
             E1=dict(estimator="in-sample", claims=res["G_ins"]["claims"], code=res["G_ins"]["verdict"]["code"]),
             E2=dict(estimator="stream-A targets", claims=res["G_AA"]["claims"], code=res["G_AA"]["verdict"]["code"]))
    flags = ak_flags(o["verdict"], o["claims"], s1, units, el, o["excluded"], o["E1"]["code"], o["E2"]["code"])
    if flags:
        o["verdict"]["flags"] = flags
    return o


NOT_INDEP = ("This is a size control within one design: the arm is the earlier control ODDc with the two streams "
             "exchanged, the result agrees with that control and is not counted as an independent test")
W_BOTH = ("on the same five layouts and in one design, at both sizes: the private stream removes the gain when it "
          "reaches p and r differently and keeps at least half of it when it reaches them alike, with a change of "
          "the features that is {size}. " + NOT_INDEP)
W_N9 = ("at N = 9, in one design on the same three layouts: the private stream removes the gain when it reaches p "
        "and r differently and keeps at least half of it when it reaches them alike, with a change of the features "
        "that is {size}; not established at N = 11 (see the flag). " + NOT_INDEP)
W_AGAINST = ("at {where}, a private stream that reaches p and r alike and changes each site as much as a split arm "
             "removes the gain; the wording that the loss needs p and r to be driven differently is withdrawn for "
             "the six-input layouts of that size")
W_PARTIAL = ("at {where}, a private stream that reaches p and r alike and changes each site as much as a split arm "
             "costs more than half of the gain in at least one layout; the wording about differential drive carries "
             "this qualification, and the separation of size from placement is not established on these layouts")
W_STAYS = ("the separation of size from placement stays attributed to the earlier study on other layouts; the "
           "outcome of this arm is reported as a limitation")
SIZE_SAME = "of the same size at each site of the pair and for the pair as a whole"
SIZE_LARGER = "of the same size at each site of the pair and larger for the pair as a whole"


def cross_size(blocks):
    """Flags of the headline (N = 9) from the N = 11 block, and the wording that the two blocks allow."""
    v9, v11 = blocks["N9"]["verdict"], blocks["N11"]["verdict"]
    if v9["row"] <= 2:
        return "none (the headline block is not interpreted)"
    if v11["row"] <= 2:
        v9.setdefault("flags", []).append(f"not tested at N=11 ({v11['code']})")
    elif v11["code"] != v9["code"]:
        v9.setdefault("flags", []).append(f"not replicated at N=11 ({v11['code']})")
    against = {"LOSS_WHEN_ALIKE": W_AGAINST, "PARTIAL": W_PARTIAL}
    if v9["code"] == "ALIKE_KEEPS":
        both = v11["code"] == "ALIKE_KEEPS"
        same = v9["scope"] == SCOPE_SAME and (not both or v11["scope"] == SCOPE_SAME)
        w = (W_BOTH if both else W_N9).format(size=SIZE_SAME if same else SIZE_LARGER)
        return w + ("; " + against[v11["code"]].format(where="N = 11") if v11["code"] in against else "")
    if v9["code"] in against:
        where = "N = 9 and N = 11" if v11["code"] == v9["code"] else "N = 9"
        w = against[v9["code"]].format(where=where)
        other = v11["code"] in against and v11["code"] != v9["code"]
        return w + ("; " + against[v11["code"]].format(where="N = 11") if other else "")
    return W_STAYS + ("; " + against[v11["code"]].format(where="N = 11") if v11["code"] in against else "")


# ---------------------------------------------------------------- reused files and gate P0
def reused_jobs(cond):
    return jobs_of((cond,), [(n, a) for n in TEST for a in REF_ARMS])


def verify_reuse():
    """The earlier study is unchanged: its predictions.json is the one its evaluation was computed from, its
    hashed sources are unchanged, and every reused zero-field file has the sha256 frozen there.  Stops on any
    difference."""
    pp, pe = json.loads(Path(PC_PRED).read_text()), json.loads(Path(PC_EVAL).read_text())
    if mp.sha(PC_PRED) != pe["meta"]["predictions_sha256"] or pp["meta"]["fake"] or pe["meta"]["fake"] \
            or pp["meta"]["scratch"] or pe["meta"]["scratch"]:
        raise SystemExit("predictions.json and evaluation.json of pair_control_prereg do not belong together")
    for f, h in pp["meta"]["sha256"].items():
        if mp.sha(f) != h:
            raise SystemExit(f"{f} changed since stage 1 of pair_control_prereg")
    js = reused_jobs("zero")
    for j in js:
        f = fname(*j)
        if not (REF_DIR / f).exists() or mp.sha(REF_DIR / f) != pp["stage1_feature_sha256"].get(f):
            raise SystemExit(f"reused zero-field file {f} is missing or differs from the hash in {PC_PRED}")
    return dict(zero_files_verified=len(js), sources_verified=len(pp["meta"]["sha256"]),
                pair_control_predictions_sha256=mp.sha(PC_PRED), pair_control_evaluation_sha256=mp.sha(PC_EVAL))


def digest(sha):
    """One sha256 over a set of file hashes (name and hash per line, sorted by name)."""
    return hashlib.sha256("".join(f"{k} {v}\n" for k, v in sorted(sha.items())).encode()).hexdigest()


def hash_reused_field_files():
    js = reused_jobs("single")
    missing = [fname(*j) for j in js if not (REF_DIR / fname(*j)).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} reused field files missing, e.g. {missing[:3]}")
    return {fname(*j): mp.sha(REF_DIR / fname(*j)) for j in js}


def reuse_numbers(C):
    """max |difference| between the zero-field numbers of the reused cells computed here and those frozen in
    predictions.json of the earlier study."""
    old = {(c["layout"], c["arm"]): c for c in json.loads(Path(PC_PRED).read_text())["cells"]}
    d = []
    for n in TEST:
        for a in REF_ARMS:
            d += [abs(C[(n, a)][k] - old[(n, a)][k]) for k in ("B", "base", "u_given_r")]
            if a != "rho1":
                d += [abs(C[(n, a)]["pert"][k] - old[(n, a)]["pert"][k]) for k in ("p", "r", "pair", "all")]
    return dict(numbers=len(d), max_diff=float(max(d)), ok=bool(max(d) <= REUSE_TOL))


def reuse_gains(R):
    """max |difference| between the per-seed gains of the reused cells computed here and evaluation.json of the
    earlier study; and whether the eligible layouts are the same.  Run in stage 1 (frozen in predictions.json
    together with the hashes of the reused field files) and again in the analysis."""
    pe = json.loads(Path(PC_EVAL).read_text())
    old = {(c["layout"], c["arm"]): c for c in pe["cells"]}
    d = [float(np.abs(np.array(R[(n, a)][k + "_per_seed"]) - np.array(old[(n, a)][k + "_per_seed"])).max())
         for n in TEST for a in REF_ARMS for k in KEYS]
    same = all(pc.eligible(R, names) == pe["pair_control"][tag]["eligible"] for tag, names in SIZES)
    return dict(cells=len(d) // len(KEYS), max_diff=max(d), same_eligible=bool(same), ok=bool(max(d) <= REUSE_TOL and same))


def p0_repro(job):
    """Simulate an existing file of the earlier study again, in full, and compare bit for bit."""
    name, arm, cond, seed = job
    d = np.load(REF_DIR / fname(*job))
    U = inputs(name, arm, seed)[0]
    F = pc.simulate(name, cond, U)
    return job, bool(np.array_equal(F, d["F"]) and np.array_equal(U, d["U"])), float(np.abs(F - d["F"]).max())


def p0_repros(cond, workers):
    args = REPRO[cond][:1] if FAKE else REPRO[cond]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(p0_repro, args))
    return dict(files=[fname(*r[0]) for r in res], max_diff=max(r[2] for r in res), ok=all(r[1] for r in res))


def p0_dense(job):
    """First steps of a stored file of the new arm against an independent dense density-matrix simulation."""
    name, arm, cond, seed = job
    L = LAY[name]
    k = DENSE_STEPS[L["n"]]
    F = np.load(FEAT / fname(*job))["F"][:k]
    D = ii.dense_features_persite(L["n"], L["sites"], fields(name, cond), inputs(name, arm, seed)[0][:k])
    return job, float(np.abs(F - D).max())


def p0_denses(cond, workers):
    """Dense checks of the new files at one condition, seed DENSE_SEED: every test layout (N = 11 one at a
    time, for memory reasons)."""
    if FAKE:
        return dict(files=0, max_diff=0.0, ok=True, skipped="fake data")
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(p0_dense, [(n, ALIKE, cond, DENSE_SEED) for n in TEST9]))
    with ProcessPoolExecutor(1) as ex:
        res += list(ex.map(p0_dense, [(n, ALIKE, cond, DENSE_SEED) for n in TEST11]))
    return dict(files=len(res), max_diff=max(r[1] for r in res), ok=bool(max(r[1] for r in res) <= P0_PREFIX_TOL))


# ---------------------------------------------------------------- guards
def hashed_files():
    """Files whose sha256 is frozen in predictions.json: the scripts used, both pre-registrations, the result
    files of the earlier study and every tracked file under src/."""
    return HASHED_FIXED + sorted(mp.git("ls-files", "--", "src").split())


def guard(extra=()):
    """Stop unless the scripts, the model code, the pre-registrations and the result files of the earlier
    study (and `extra`) are committed and unchanged."""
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


def check_design():
    pc.check_layouts()
    for n in TEST + PILOTS:
        L = LAY[n]
        assert len(set(flank_sites(n))) == 4 and set(flank_sites(n)) | set(L["c"]) == set(L["sites"])
    assert [alike_contiguous(n) for n in TEST] == [True, True, False, True, True]
    assert not set(PILOTS) & set(TEST) and not set(SEEDS) & set(PILOT_SEEDS)
    assert len({V_SEED, NOISE_SEED, pc.V_SEED, pc.NOISE_SEED, cd.V_SEED, cd.NOISE_SEED, ii.V_SEED, ii.FLOOR_SEED,
                ii.NOISE_SEED, ii.B_SEED}) == 10          # a new private stream


def constants():
    return dict(SEEDS=list(SEEDS), RHO=RHO, V_SEED=V_SEED, ELIG_MIN=ELIG_MIN, MIN_ELIGIBLE=MIN_ELIGIBLE, SZ_LO=SZ_LO,
                SZ_HI=SZ_HI, RET_MIN=RET_MIN, D_MIN=D_MIN, LOSS_MAX=LOSS_MAX, PARTNER_MAX=PARTNER_MAX,
                U_DIFF_MIN=U_DIFF_MIN, NOISE_DRAWS=NOISE_DRAWS)


# ---------------------------------------------------------------- stage 1
def log_units(units, names, out=None):
    out = out or log
    for q in units["SZ"]:
        if q["layout"] in names:
            out(f"  size {q['layout']:10s} against ODD{q['split']}: pair perturbation {q['pair_alike']:.4f} / "
                f"{q['pair_split']:.4f} = {q['ratio']:.3f} (per seed {q['ratio_seed_min']:.3f} to {q['ratio_seed_max']:.3f}; "
                f"lower bound {'holds' if q['lower'] else 'FAILS'}, upper bound {'holds' if q['upper'] else 'FAILS'})")
    for q in units["sites"]:
        if q["layout"] in names:
            out(f"  sites {q['layout']:10s} p {q['p_alike']:.4f} against {q['p_ODDp']:.4f} under ODDp (ratio {q['ratio_p']:.3f}); "
                f"r {q['r_alike']:.4f} against {q['r_ODDr']:.4f} under ODDr (ratio {q['ratio_r']:.3f}); p / r {q['balance']:.3f}; "
                f"all features {q['all_alike']:.4f}: per-site size {'within' if q['within'] else 'OUTSIDE'} 0.85-1.15")
    for q, d in zip(units["D1"], units["pair_diff"]):
        if q["layout"] in names:
            d2 = [x for x in units["D2"] if x["layout"] == q["layout"]]
            out(f"  index {q['layout']:10s} u(p|r) new arm {q['u']:.4f} (rho1 {q['u_rho1']:.4f}; D1 {'holds' if q['holds'] else 'FAILS'}); "
                + "; ".join(f"ODD{x['split']} minus new arm {x['diff']:+.4f} (D2 {'holds' if x['holds'] else 'FAILS'})" for x in d2)
                + f"; p - r feature difference new arm {d['alike']:.4f}, rho1 {d['rho1']:.4f}, ODDp {d['ODDp']:.4f}, "
                  f"ODDr {d['ODDr']:.4f}, ODDc {d['ODDc']:.4f}")
    for q in units["control"]:
        if q["layout"] in names:
            out(f"  control {q['layout']:10s} ODDc from rho1: pair {q['pair_ODDc']:.4f} p {q['p_ODDc']:.4f} r {q['r_ODDc']:.4f}; "
                f"u(p|r) ODDc {q['u_ODDc']:.4f}, new arm {q['u_alike']:.4f}"
                + (f"; new arm from the all-inputs-mixed arm: pair {q['from_allmix']['pair']:.4f} p {q['from_allmix']['p']:.4f} "
                   f"r {q['from_allmix']['r']:.4f}" if "from_allmix" in q else ""))


def stage1(workers):
    if FAKE and not SCRATCH:
        raise SystemExit("ALIKE_FAKE requires ALIKE_OUT")
    head = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    if PRED.exists():
        raise SystemExit(f"{PRED} exists; stage 1 is run once")
    if not SCRATCH and FEAT.exists() and any(FEAT.iterdir()):
        raise SystemExit(f"{FEAT} is not empty; remove the files of an earlier or interrupted run before stage 1")
    check_design()
    reuse = verify_reuse()
    field_sha = hash_reused_field_files()
    log(f"reused files of pair_control_prereg: {reuse['zero_files_verified']} zero-field files and "
        f"{reuse['sources_verified']} source files agree with the sha256 frozen in {PC_PRED}; {len(field_sha)} field "
        "files hashed now (they were not hashed in that study)")
    js = jobs_of(("zero",), NEW_CELLS)
    wall = run_jobs(js, workers, "stage 1 (zero field, new arm)")
    allz = jobs_of(("zero",), CELLS)
    sc = score_all(allz + reused_jobs("single"), workers)      # reused field files: scored for the link below only
    C = {k: cell_of(sc, *k) for k in CELLS}
    ref_cells = [(n, a) for n in TEST for a in REF_ARMS]
    gate = dict(reuse=reuse, reuse_numbers=reuse_numbers(C), reuse_gains=reuse_gains(pc.gain_table(sc, ref_cells, C)),
                repro_zero=p0_repros("zero", workers), dense_zero=p0_denses("zero", workers))
    log(f"gate P0 (stage-1 part): zero-field numbers of the reused cells against the earlier study max|diff| "
        f"{gate['reuse_numbers']['max_diff']:.1e} ({gate['reuse_numbers']['numbers']} numbers); per-seed gains of the "
        f"{gate['reuse_gains']['cells']} reused cells, from the field files hashed now, against the earlier evaluation "
        f"max|diff| {gate['reuse_gains']['max_diff']:.1e}, same eligible layouts {gate['reuse_gains']['same_eligible']}; "
        f"{len(gate['repro_zero']['files'])} "
        f"existing zero-field files simulated again, bit for bit {gate['repro_zero']['ok']} (max|diff| "
        f"{gate['repro_zero']['max_diff']:.1e}); new files against the dense simulation max|diff| "
        f"{gate['dense_zero']['max_diff']:.1e} ({gate['dense_zero']['files']} checks)")
    units = stage1_units(C, TEST)
    grades = {tag: stage1_grades(units, names) for tag, names in SIZES}
    secs = {}
    for j in js:
        secs.setdefault(f"N{LAY[j[0]]['n']}", []).append(float(np.load(FEAT / fname(*j))["secs"]))
    s2 = jobs_of(("single",), NEW_CELLS)
    pred = dict(
        meta=dict(head_at_stage1=head, fake=FAKE, scratch=SCRATCH, sha256={f: mp.sha(f) for f in hashed_files()},
                  lam=LAM, rows_from=W0, workers=workers, constants=constants()),
        gate_stage1=gate, stage1_units=units, stage1_grades_all_layouts=grades,
        timing=dict(stage1_wall_s=wall, measured_secs_per_job={k: float(np.mean(v)) for k, v in secs.items()}),
        cells=[C[k] for k in CELLS], jobs=[list(j) for j in s2],
        stage1_feature_sha256={fname(*j): mp.sha(FEAT / fname(*j)) for j in js},
        reused_zero_sha256={fname(*j): mp.sha(REF_DIR / fname(*j)) for j in reused_jobs("zero")},
        reused_field_sha256=field_sha, reused_field_sha256_digest=digest(field_sha))
    tmp = OUT / "tmp_predictions.json"
    tmp.write_text(json.dumps(jsonable(pred), indent=1, default=float))
    os.replace(tmp, PRED)
    log_units(units, TEST)
    for tag, names in SIZES:
        log(f"  zero-field checks {tag}: " + "  ".join(f"{k} {v}" for k, v in grades[tag].items()))
    for n in TEST:
        log(f"  zero-field total {n:10s} " + "  ".join(f"{a} {C[(n, a)]['base']:.3f} (stream-A targets {C[(n, a)]['base_AA']:.3f})"
                                                       for a in REF_ARMS + [ALIKE]))
    log(f"sha256 over the hashes of the {len(field_sha)} reused field files: {digest(field_sha)}; over those of the "
        f"{len(js)} new zero-field files: {digest(pred['stage1_feature_sha256'])}")
    log(f"wrote {PRED}: {len(s2)} stage-2 jobs")
    log("commit predictions.json and run.log before running --stage2")


# ---------------------------------------------------------------- stage 2
def load_pred(check=True, extra=()):
    if not PRED.exists():
        raise SystemExit(f"{PRED} missing: run --stage1 first")
    pred = json.loads(PRED.read_text())
    if check:
        guard(extra=() if SCRATCH else (PRED, *extra))
        if sorted(pred["meta"]["sha256"]) != sorted(hashed_files()):
            raise SystemExit("the set of hashed files changed since stage 1")
        for f, h in pred["meta"]["sha256"].items():
            if mp.sha(f) != h:
                raise SystemExit(f"{f} changed since stage 1")
        if pred["meta"]["fake"] != FAKE or (pred["meta"]["scratch"] and not SCRATCH):
            raise SystemExit("predictions.json was written in another mode (fake/scratch)")
        if pred["meta"]["constants"] != jsonable(constants()):
            raise SystemExit("thresholds differ from those frozen in predictions.json")
        for key, d in (("stage1_feature_sha256", FEAT), ("reused_zero_sha256", REF_DIR), ("reused_field_sha256", REF_DIR)):
            for f, h in pred[key].items():
                if not (d / f).exists() or mp.sha(d / f) != h:
                    raise SystemExit(f"feature file {f} is missing or differs from the one hashed in stage 1")
    return pred


def stage2(workers):
    pred = load_pred()
    js = [tuple(j) for j in pred["jobs"]]
    wall = run_jobs(js, workers, "stage 2 (field 0.1, new arm)")
    sha = {fname(*j): mp.sha(FEAT / fname(*j)) for j in js}
    tmp = OUT / "tmp_stage2_feature_sha256.json"
    tmp.write_text(json.dumps(dict(fake=FAKE, scratch=SCRATCH, digest=digest(sha), files=sha), indent=1))
    os.replace(tmp, S2_SHA)
    log(f"stage 2 finished in {wall:.0f}s; sha256 of the {len(sha)} field files of the new arm written to {S2_SHA} "
        f"(sha256 over these hashes: {digest(sha)})")
    log(f"commit {S2_SHA.name} and run.log before running --analyse")


def check_stage2_files(js):
    """The field files of the new arm are those hashed at the end of stage 2.  Stops on any difference."""
    if not S2_SHA.exists():
        raise SystemExit(f"{S2_SHA} missing: stage 2 did not finish")
    d = json.loads(S2_SHA.read_text())
    want = sorted(fname(*j) for j in js)
    if sorted(d["files"]) != want or d["fake"] != FAKE or d["digest"] != digest(d["files"]):
        raise SystemExit(f"{S2_SHA} does not list the field files of the new arm of this run")
    for f, h in d["files"].items():
        if not (FEAT / f).exists() or mp.sha(FEAT / f) != h:
            raise SystemExit(f"field file {f} is missing or differs from the one hashed at the end of stage 2")
    return d


# ---------------------------------------------------------------- analysis
def print_table(R, cs, P, out=None):
    out = out or log
    for n, a in cs:
        r, pt = R[(n, a)], P[(n, a)].get("pert")
        out(f"  {n:10s} {a:9s} u(p|r) {P[(n, a)]['u_given_r']:.4f}  M {r['M']:3d}  zero-field total {P[(n, a)]['base']:.3f} "
            f"(stream-A targets {P[(n, a)]['base_AA']:.3f})  B {r['B']:.3f}  G {r['G']:+.3f} (se {r['G_se']:.3f})  "
            f"Ret {r['Ret']:+.2f}  G_AA {r['G_AA']:+.3f}  G_ins {r['G_ins']:+.3f}"
            + (f"  G_noise {r['G_noise']:+.3f}" if "G_noise" in r else "")
            + (f"  pert from rho1: all {pt['all']:.4f} pair {pt['pair']:.4f} p {pt['p']:.4f} r {pt['r']:.4f}" if pt else ""))


def log_block(title, o, out=None):
    out = out or log
    num = o["numbers"]
    out(f"  {title}: eligible {', '.join(o['eligible']) or 'none'}" + (f"; excluded {', '.join(o['excluded'])}" if o["excluded"] else "")
        + f"  V0 {o['V0']}  " + "  ".join(f"{k} {v}" for k, v in o["stage1"].items()))
    out("      " + "  ".join(f"{k} {v}" for k, v in o["claims"].items()) + f"  E1 {o['E1']['code']}  E2 {o['E2']['code']}")
    out("      Ret(new arm) " + "  ".join(f"{v:.2f}" for v in num["Ret_alike"].values())
        + " (lowest seed " + "  ".join(f"{v:.2f}" for v in num["Ret_alike_seed_min"].values()) + ")"
        + " | new arm minus split arm " + "  ".join(f"{k} {v:+.3f}" for k, v in num["contrast"].items())
        + " | Ret(split) " + "  ".join(f"{v:.2f}" for v in num["Ret_split"].values())
        + " | Ret(ODDc) " + "  ".join(f"{v:.2f}" for v in num["Ret_control"].values())
        + " | new arm minus ODDc " + "  ".join(f"{v:+.3f}" for v in num["alike_minus_control"].values())
        + f" | S1 {num['S1_holding']}/{num['S1_units']}")
    out("      per-layout codes (descriptive): " + "  ".join(f"{n} {c}" for n, c in o["per_layout_codes_descriptive"].items()))
    out(f"      verdict row {o['verdict']['row']}: {o['verdict']['code']}: {o['verdict']['text']}"
        + (f"; {o['verdict']['scope']}" if "scope" in o["verdict"] else "")
        + "".join(f" [{f}]" for f in o["verdict"].get("flags", [])))


def analyse(workers=4):
    pred = load_pred(extra=(S2_SHA,))
    if EVAL.exists():
        raise SystemExit(f"{EVAL} exists; the analysis is run once")
    js = jobs_of(("zero", "single"), CELLS)
    missing = [fname(*j) for j in js if not path_of(j).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} feature files missing, e.g. {missing[:3]}; no evaluation written")
    check_design()
    verify_reuse()
    s2sha = check_stage2_files([tuple(j) for j in pred["jobs"]])
    sc = score_all(js, workers)
    P = {(c["layout"], c["arm"]): c for c in pred["cells"]}
    R = pc.gain_table(sc, CELLS, P)
    add_noise(R, CELLS, workers)
    s1g = pred["gate_stage1"]
    gains, repro, dense = reuse_gains(R), p0_repros("single", workers), p0_denses("single", workers)
    gate = dict(reuse_gains=gains, repro_single=repro, dense_single=dense, stage1=s1g,
                ok=bool(gains["ok"] and repro["ok"] and dense["ok"] and s1g["reuse_numbers"]["ok"]
                        and s1g["reuse_gains"]["ok"] and s1g["repro_zero"]["ok"] and s1g["dense_zero"]["ok"]))
    p0 = "pass" if gate["ok"] or (FAKE and gains["ok"] and repro["ok"] and s1g["reuse_gains"]["ok"]) else "fail"
    out = dict(gate=gate, stage1_grades_all_layouts=pred["stage1_grades_all_layouts"],
               alike={tag: ak_block(R, names, pred["stage1_units"], p0) for tag, names in SIZES})
    out["headline_wording"] = cross_size(out["alike"])
    out["cells"] = [dict(r, **{k: P[key][k] for k in ("pert", "pair_diff") if k in P[key]}) for key, r in R.items()]
    out["stage2_feature_sha256"] = s2sha["files"]
    out["meta"] = dict(fake=FAKE, scratch=SCRATCH, predictions_sha256=mp.sha(PRED), constants=constants(),
                       stage2_feature_sha256_digest=s2sha["digest"], stage2_sha256_file_sha256=mp.sha(S2_SHA))
    tmp = OUT / "tmp_evaluation.json"
    tmp.write_text(json.dumps(jsonable(out), indent=1, default=float))
    os.replace(tmp, EVAL)
    log("analysis" + (" [FAKE DATA]" if FAKE else ""))
    log(f"  gate P0: {p0} (gains of the reused cells against the earlier study max|diff| {gains['max_diff']:.1e}, same "
        f"eligible layouts {gains['same_eligible']}, in stage 1 {s1g['reuse_gains']['max_diff']:.1e}; existing field files simulated again bit for bit {repro['ok']}; new "
        f"files against the dense simulation: zero {s1g['dense_zero']['max_diff']:.1e}, single {dense['max_diff']:.1e}; "
        f"stage-1 part: numbers {s1g['reuse_numbers']['max_diff']:.1e}, zero-field files bit for bit {s1g['repro_zero']['ok']})")
    print_table(R, CELLS, P)
    log_units(pred["stage1_units"], TEST)
    for tag, names in SIZES:
        log_block(f"{tag}{' (headline)' if tag == 'N9' else ''}", out["alike"][tag])
    log(f"  wording allowed: {out['headline_wording']}")
    log(f"wrote {EVAL}")


# ---------------------------------------------------------------- pilot (scratch only)
def pilot(workers):
    """Calibration on the pilot layouts and pilot seeds.  Nothing of this enters the test.  The reference arms
    are simulated unless their files (from the pilot of the earlier study) are already in the scratch directory."""
    if not SCRATCH or FAKE:
        raise SystemExit("--pilot runs in scratch mode only (set ALIKE_OUT), without ALIKE_FAKE")
    OUT.mkdir(parents=True, exist_ok=True)
    check_design()
    js = jobs_of(("zero", "single"), PILOT_CELLS)
    run_jobs(js, workers, "pilot", pilot=True)
    sc = score_all(js, workers, pilot=True)
    P = {k: cell_of(sc, *k) for k in PILOT_CELLS}
    R = pc.gain_table(sc, PILOT_CELLS, P)
    add_noise(R, PILOT_CELLS, workers, pilot=True)
    print_table(R, PILOT_CELLS, P)
    res = dict(cells=[dict(r, **{k: P[key][k] for k in ("pert", "pert_from_allmix", "pair_diff", "base", "base_AA", "u_given_r")
                                 if k in P[key]})
                      for key, r in R.items()], doses={})
    for arm in [ALIKE] + [alike(r) for r in PILOT_EXTRA_RHO]:
        units = stage1_units(P, PILOTS, arm)
        log(f"new arm {arm}")
        log_units(units, PILOTS)
        blocks = {}
        for n in PILOTS:
            for x in SPLIT:
                d = np.array(R[(n, arm)]["G_per_seed"]) - np.array(R[(n, odd(x))]["G_per_seed"])
                log(f"  {n} {arm} minus ODD{x}: {d.mean():+.3f} (per seed {d.min():+.3f} to {d.max():+.3f}, sd {d.std(ddof=1):.3f})")
            rs_ = np.array(R[(n, arm)]["G_per_seed"]) / np.array(R[(n, "rho1")]["G_per_seed"])
            log(f"  {n} {arm} Ret per seed {rs_.min():.2f} to {rs_.max():.2f}")
            blocks[n] = ak_block(R, [n], units, "pass", arm)
            log_block(f"pilot {n} alone (V0 needs two layouts and is not met by construction)", blocks[n])
        blocks["all"] = ak_block(R, PILOTS, units, "pass", arm)
        log_block("pilot, the three layouts together", blocks["all"])
        res["doses"][arm] = dict(stage1_units=units, blocks=blocks)
    (OUT / "pilot.json").write_text(json.dumps(jsonable(res), indent=1, default=float))
    for n in PILOTS:
        secs = [float(np.load(FEAT / fname(*j))["secs"]) for j in js if j[0] == n and is_alike(j[1])]
        log(f"pilot {n}: {len(secs)} jobs of the new arm, {np.mean(secs):.1f} s per job")
    log(f"wrote {OUT / 'pilot.json'}")


# ---------------------------------------------------------------- self-test and listing
def selftest():
    r = np.random.default_rng(1000)
    # 0. design
    check_design()
    j1, j2 = jobs_of(("zero",), NEW_CELLS), jobs_of(("single",), NEW_CELLS)
    assert len(CELLS) == 25 and (len(j1), len(j2)) == (40, 40) and len(reused_jobs("zero")) == 160
    assert all(path_of(j).parent == FEAT for j in j1 + j2) and all(path_of(j).parent == REF_DIR for j in reused_jobs("single"))
    assert len(jobs_of(("zero", "single"), PILOT_CELLS)) == 3 * 8 * 2 * 8
    assert [flank_sites(n) for n in TEST] == [(3, 5, 0, 2), (2, 4, 5, 7), (5, 7, 0, 2), (4, 6, 7, 9), (4, 6, 1, 3)]
    assert not any(a == b for a in REPRO["zero"] for b in REPRO["single"]) and all(
        j[2] == c and j[1] in REF_ARMS and j[0] in TEST and j[3] in SEEDS for c in REPRO for j in REPRO[c])
    print(f"design checks passed: {len(NEW_CELLS)} new cells, {len(j1)} + {len(j2)} new jobs, {2 * len(reused_jobs('zero'))} "
          "reused files; new files are written only to this study's directory")
    # 1. streams
    for name in TEST + PILOTS:
        L = LAY[name]
        A, V = ii.common(1000), private(1000)
        at = {j: k for k, j in enumerate(L["sites"])}
        for rho in (RHO, 0.99, 0.8, 0.0):
            mix = np.sqrt(rho) * A + np.sqrt(1 - rho) * V
            U, S, lab = inputs(name, alike(rho), 1000)
            assert lab == ["A", "v1"] and np.array_equal(S[:, 0], A) and np.array_equal(S[:, 1], V)
            fl = [at[j] for j in flank_sites(name)]
            assert all(np.array_equal(U[:, k], mix) for k in fl) and all(np.array_equal(U[:, at[j]], A) for j in L["c"])
            runs = 1 + sum(1 for a, b in zip(range(5), range(1, 6)) if (a in fl) != (b in fl))
            assert runs == (2 if alike_contiguous(name) else 3), name
            for x in SPLIT:                    # the odd inputs of a split arm carry the mixed stream in the new arm too
                Ux = pc.inputs(name, odd(x, rho), 1000)[0]
                mixed = [k for k in range(6) if not np.array_equal(Ux[:, k], A)]
                assert set(mixed) <= set(fl) and (len(mixed) == 2 or rho == 1)
            if 0 < rho < 1:
                assert abs(np.corrcoef(A, mix)[0, 1] - np.sqrt(rho)) < 0.03 and abs(mix.var() - 1 / 3) < 0.03
            # the arm is the control ODDc with the streams exchanged: with W = sqrt(1 - rho) A - sqrt(rho) V the
            # inputs of c are sqrt(rho) mix + sqrt(1 - rho) W and all other inputs are mix
            W = np.sqrt(1 - rho) * A - np.sqrt(rho) * V
            assert np.allclose(np.sqrt(rho) * mix + np.sqrt(1 - rho) * W, A, atol=1e-12)
            assert set(fl) == {k for k in range(6) if k not in [at[j] for j in pc.odd_sites(name, "c")]}
            Um = inputs(name, allmix(rho), 1000)[0]
            assert all(np.array_equal(Um[:, k], mix) for k in range(6))
        assert np.array_equal(inputs(name, alike(1), 1000)[0], pc.inputs(name, "rho1", 1000)[0])
        assert np.array_equal(inputs(name, odd("p"), 1000)[0], pc.inputs(name, odd("p"), 1000)[0])
    assert not np.array_equal(private(1000), pc.private(1000)) and abs(np.corrcoef(private(1000), pc.private(1000))[0, 1]) < 0.06
    assert abs(np.corrcoef(ii.common(1000), private(1000))[0, 1]) < 0.06
    print("stream checks passed: the four flank inputs carry one mixed stream, the two inputs of c carry A; the "
          "private stream is new; rho=1 gives the single-input matrix exactly")
    # 2. per-site inputs against an independent dense density-matrix simulation (30 steps, throwaway seed)
    name = PILOTS[0]
    L = LAY[name]
    for cond in ("zero", "single"):
        U = inputs(name, ALIKE, 1001)[0][:30]
        h = fields(name, cond)
        a = pc.simulate(name, cond, U)
        err = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], h, U)).max())
        swapped = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], h, pc.inputs(name, odd("p"), 1001)[0][:30])).max())
        same_in = float(np.abs(a - rs._dense_features(L["n"], L["sites"], h, ii.common(1001)[:30])).max())
        print(f"per-site inputs vs density matrix  {name} {ALIKE} {cond:6s}: max|diff| = {err:.2e}  "
              f"(inputs of ODDp {swapped:.1e}, identical inputs {same_in:.1e})")
        assert err < 1e-9 and min(swapped, same_in) > 1e-4
    # 3. the reused files are those of the earlier study, and its simulation path reproduces one bit for bit
    reuse = verify_reuse()
    job, eq, err = p0_repro(REPRO["zero"][0])
    print(f"reused files: {reuse['zero_files_verified']} zero-field files and {reuse['sources_verified']} sources agree "
          f"with the frozen sha256; {fname(*job)} simulated again: bit-for-bit {eq}, max|diff| = {err:.1e}")
    assert eq
    sc = dict(score_job((j, False)) for j in [(TEST[0], a, "zero", 4) for a in ("rho1", odd("p"))])
    old = {(c["layout"], c["arm"]): c for c in json.loads(Path(PC_PRED).read_text())["cells"]}
    assert abs(sc[(TEST[0], odd("p"), "zero", 4)]["pert"]["pair"] - old[(TEST[0], odd("p"))]["pert_per_seed"]["pair"][0]) < REUSE_TOL
    # 4. made-up features: p and r stay alike, the pair is perturbed
    Lt = LAY[TEST[0]]
    F1 = np.load(REF_DIR / fname(TEST[0], "rho1", "zero", 4))["F"]
    old_fake = globals()["FAKE"]
    globals()["FAKE"] = 1
    Ff = fake_features((TEST[0], ALIKE, "zero", 4))
    globals()["FAKE"] = old_fake
    pf = cd.pert_profile(Ff, F1, Lt)
    assert 0.1 < pf["pair"] < 0.2 and mp.u_matrix(Ff, 9, Lt["non"])[(Lt["p"], Lt["r"])] < 0.02
    # 5. size check, zero-field grades, decision table, flags and wording on synthetic numbers
    def cell(pair, p, rr, u, pd=0.05):
        return dict(pert=dict(pair=pair, p=p, r=rr, all=0.1), pert_per_seed=dict(pair=[pair] * 8), u_given_r=u, pair_diff=pd)

    def table(pair_alike=0.15, u_alike=0.005, p_alike=0.152, r_alike=0.149):
        C = {}
        for n in TEST:
            C[(n, "rho1")] = dict(u_given_r=0.004, pair_diff=0.05)
            C[(n, odd("p"))] = cell(0.112, 0.156, 0.012, 0.043)
            C[(n, odd("r"))] = cell(0.107, 0.012, 0.152, 0.040)
            C[(n, odd("c"))] = cell(0.01, 0.013, 0.0003, 0.0045)
            C[(n, ALIKE)] = cell(pair_alike, p_alike, r_alike, u_alike)
        return C

    un = stage1_units(table(), TEST)
    assert len(un["SZ"]) == 10 and len(un["sites"]) == 5 and len(un["D1"]) == 5 and len(un["D2"]) == 10
    assert len(un["control"]) == 5 and un["pair_diff"][0]["rho1"] == 0.05
    assert stage1_grades(un, TEST9) == dict(SZ_site="pass", SZ_low="pass", pair_within="fail", D1="pass", D2="pass")
    assert abs(un["SZ"][0]["ratio"] - 0.15 / 0.112) < 1e-12 and abs(un["sites"][0]["ratio_p"] - 0.152 / 0.156) < 1e-12
    g = stage1_grades(stage1_units(table(pair_alike=0.107 * SZ_HI - 1e-4), TEST), TEST11)
    assert (g["SZ_low"], g["pair_within"]) == ("pass", "pass")
    g = stage1_grades(stage1_units(table(pair_alike=0.112 * SZ_LO - 1e-4), TEST), TEST9)
    assert (g["SZ_low"], g["pair_within"]) == ("fail", "pass")        # below the bound against ODDp only
    C = table(pair_alike=0.11)
    C[(TEST9[1], ALIKE)]["pert"]["pair"] = 0.112 * SZ_HI + 1e-4       # one layout above the upper bound
    assert stage1_grades(stage1_units(C, TEST), TEST9)["pair_within"] == "fail"
    assert stage1_grades(stage1_units(C, TEST), [TEST9[0], TEST9[2]])["pair_within"] == "pass"   # graded on eligible layouts
    g = stage1_grades(stage1_units(table(u_alike=PARTNER_MAX + 0.001), TEST), TEST9)
    assert (g["D1"], g["D2"]) == ("fail", "fail")
    g = stage1_grades(stage1_units(table(u_alike=0.040 - U_DIFF_MIN + 0.001), TEST), TEST9)
    assert (g["D1"], g["D2"]) == ("pass", "fail")
    for kw in (dict(p_alike=0.156 * SZ_HI + 0.001), dict(p_alike=0.156 * SZ_LO - 0.001), dict(r_alike=0.152 * SZ_HI + 0.001),
               dict(r_alike=0.152 * SZ_LO - 0.001)):                  # per-site size on both sides, for p and for r
        assert stage1_grades(stage1_units(table(**kw), TEST), TEST9)["SZ_site"] == "fail"
    assert stage1_grades(stage1_units(table(p_alike=0.156 * SZ_HI - 0.001, r_alike=0.152 * SZ_LO + 0.001), TEST), TEST9)["SZ_site"] == "pass"
    C = table()
    C[(TEST9[1], ALIKE)]["pert"]["p"] = 0.1                           # one layout outside; graded on eligible layouts
    assert stage1_grades(stage1_units(C, TEST), TEST9)["SZ_site"] == "fail"
    assert stage1_grades(stage1_units(C, TEST), [TEST9[0], TEST9[2]])["SZ_site"] == "pass"
    assert grade([1] * 6, allow=False) == "pass" and grade([1] * 5 + [0], allow=False) == "fail" and not ok("no units")
    base = dict(P0="pass", V0="pass", D1="pass", D2="pass", SZ_site="pass", SZ_low="pass", K1="pass", K2="pass", L1="fail")
    v = lambda **k: ak_verdict(dict(base, **k))["code"]  # noqa: E731
    lose = dict(K1="fail", K2="fail", L1="pass")
    assert v() == "ALIKE_KEEPS" and v(P0="fail") == "INVALID"
    assert v(V0="fail") == "NO_REFERENCE_GAIN" and v(D1="fail") == "NOT_ALIKE" and v(D2="fail") == "NOT_ALIKE"
    assert v(SZ_low="fail") == "SIZE_NOT_MATCHED" and v(SZ_site="fail") == "SIZE_NOT_MATCHED"
    assert v(SZ_low="fail", **lose) == "SIZE_NOT_MATCHED" and v(SZ_site="fail", **lose) == "SIZE_NOT_MATCHED"
    assert v(**lose) == "LOSS_WHEN_ALIKE"                             # a loss at matched per-site size has its own row
    assert v(K2="fail") == "KEEPS_WITHOUT_MARGIN" and v(K1="fail", K2="fail") == "PARTIAL" and v(K1="fail") == "PARTIAL"
    assert v(P0="fail", V0="fail", D1="fail") == "INVALID" and v(D1="fail", SZ_low="fail") == "NOT_ALIKE"
    assert [ak_verdict(dict(base, **k))["row"] for k in (dict(P0="fail"), dict(V0="fail"), dict(D2="fail"), dict(SZ_site="fail"),
            {}, lose, dict(K2="fail"), dict(K1="fail"))] == [1, 2, 3, 4, 5, 6, 7, 8]
    seen = set()
    for combo in itertools.product(("pass", "fail"), repeat=9):               # every combination gives one row
        seen.add(ak_verdict(dict(zip(base, combo)))["row"])
    assert seen == set(range(1, 9))
    assert "pair_within" not in base                                          # the pair upper bound never changes a code
    mk = lambda x: dict(G=x, G_per_seed=[x] * 8)  # noqa: E731
    R = {(n, "rho1"): mk(0.6) for n in TEST9}
    R.update({(n, odd("c")): mk(0.6) for n in TEST9})
    R.update({(n, odd(x)): mk(0.03) for n in TEST9 for x in SPLIT})
    R.update({(n, ALIKE): mk(0.5) for n in TEST9})
    cl, num = ak_claims(R, TEST9)
    assert cl == dict(K1="pass", K2="pass", L1="fail", S1="pass") and num["S1_units"] == 48 and len(num["contrast"]) == 6
    assert all(abs(x + 0.1) < 1e-12 for x in num["alike_minus_control"].values())
    R[(TEST9[1], ALIKE)] = mk(0.6 * RET_MIN - 0.01)                       # one layout below half
    assert ak_claims(R, TEST9)[0]["K1"] == "fail" and ak_claims(R, TEST9)[0]["K2"] == "pass"
    R[(TEST9[1], ALIKE)] = mk(0.5)
    R[(TEST9[1], odd("r"))] = mk(0.5 - D_MIN + 0.01)                      # one split arm too close
    assert (ak_claims(R, TEST9)[0]["K1"], ak_claims(R, TEST9)[0]["K2"]) == ("pass", "fail")
    R[(TEST9[1], odd("r"))] = mk(0.03)
    R[(TEST9[2], ALIKE)] = dict(G=0.5, G_per_seed=[0.6] * 7 + [0.0])
    assert ak_claims(R, TEST9)[0]["S1"] == "fail" and ak_claims(R, TEST9)[1]["S1_holding"] == 46
    R.update({(n, ALIKE): mk(0.6 * LOSS_MAX - 0.01) for n in TEST9})
    assert ak_claims(R, TEST9)[0]["L1"] == "pass"
    R[(TEST9[0], ALIKE)] = mk(0.6 * LOSS_MAX + 0.01)
    assert ak_claims(R, TEST9)[0]["L1"] == "fail"
    R[(TEST9[0], "rho1")] = mk(ELIG_MIN - 0.01)
    assert pc.eligible(R, TEST9) == TEST9[1:] and abs(ELIG_MIN * RET_MIN - D_MIN) < 1e-12
    un = stage1_units(table(), TEST)
    s1 = stage1_grades(un, TEST9)
    w = ak_verdict(dict(base, **s1))
    f = ak_flags(w, dict(S1="pass"), s1, un, TEST9, [], "ALIKE_KEEPS", "ALIKE_KEEPS")
    assert w["scope"] == SCOPE_LARGER and f == ["pair perturbation larger than in the split arms (ratio 1.34 to 1.40)"]
    un2 = stage1_units(table(pair_alike=0.11), TEST)
    s2 = stage1_grades(un2, TEST9)
    w = ak_verdict(dict(base, **s2))
    f = ak_flags(w, dict(S1="fail"), s2, un2, TEST9[1:], TEST9[:1], "PARTIAL", "ALIKE_KEEPS")
    assert w["scope"] == SCOPE_SAME and f == [
        "not above the split arms on every seed (S1)", "estimator-dependent (E1: PARTIAL)",
        "layouts without a reference gain excluded: N9_023567"]
    w = ak_verdict(dict(base, **s1, **lose))
    f = ak_flags(w, dict(S1="fail"), s1, un, TEST9, [], "LOSS_WHEN_ALIKE", "PARTIAL")
    assert w["row"] == 6 and "scope" not in w and f == [
        "pair perturbation larger than in the split arms (ratio 1.34 to 1.40)", "not above the split arms on every seed (S1)",
        "target-set-dependent (E2: PARTIAL)"]
    w = ak_verdict(dict(base, V0="fail"))
    assert ak_flags(w, dict(S1="pass"), s1, un, [], TEST9, "x", "y") == [] and "scope" not in w

    def blk(scope=SCOPE_SAME, **k):
        vd = ak_verdict(dict(base, **k))
        if vd["code"] == "ALIKE_KEEPS":
            vd["scope"] = scope
        return dict(verdict=vd)

    b = dict(N9=blk(), N11=blk())
    assert cross_size(b) == W_BOTH.format(size=SIZE_SAME) and "flags" not in b["N9"]["verdict"]
    assert "not counted as an independent test" in cross_size(b)
    assert cross_size(dict(N9=blk(), N11=blk(SCOPE_LARGER))) == W_BOTH.format(size=SIZE_LARGER)
    assert cross_size(dict(N9=blk(SCOPE_LARGER), N11=blk())) == W_BOTH.format(size=SIZE_LARGER)
    b = dict(N9=blk(), N11=blk(K1="fail"))
    assert cross_size(b) == W_N9.format(size=SIZE_SAME) + "; " + W_PARTIAL.format(where="N = 11")
    assert b["N9"]["verdict"]["flags"] == ["not replicated at N=11 (PARTIAL)"]
    b = dict(N9=blk(), N11=blk(**lose))
    assert cross_size(b) == W_N9.format(size=SIZE_SAME) + "; " + W_AGAINST.format(where="N = 11")
    b = dict(N9=blk(), N11=blk(V0="fail"))
    assert cross_size(b) == W_N9.format(size=SIZE_SAME) and b["N9"]["verdict"]["flags"] == ["not tested at N=11 (NO_REFERENCE_GAIN)"]
    b = dict(N9=blk(**lose), N11=blk())
    assert cross_size(b) == W_AGAINST.format(where="N = 9") and b["N9"]["verdict"]["flags"] == ["not replicated at N=11 (ALIKE_KEEPS)"]
    assert cross_size(dict(N9=blk(**lose), N11=blk(**lose))) == W_AGAINST.format(where="N = 9 and N = 11")
    assert cross_size(dict(N9=blk(**lose), N11=blk(K1="fail"))) == W_AGAINST.format(where="N = 9") + "; " + W_PARTIAL.format(where="N = 11")
    assert cross_size(dict(N9=blk(K1="fail"), N11=blk(K1="fail"))) == W_PARTIAL.format(where="N = 9 and N = 11")
    assert cross_size(dict(N9=blk(K1="fail"), N11=blk())) == W_PARTIAL.format(where="N = 9")
    assert cross_size(dict(N9=blk(SZ_site="fail"), N11=blk())) == W_STAYS
    assert cross_size(dict(N9=blk(D1="fail"), N11=blk(**lose))) == W_STAYS + "; " + W_AGAINST.format(where="N = 11")
    assert cross_size(dict(N9=blk(K2="fail"), N11=blk(K2="fail"))) == W_STAYS
    b = dict(N9=blk(P0="fail"), N11=blk(P0="fail"))
    assert cross_size(b).startswith("none") and "flags" not in b["N9"]["verdict"]
    assert digest(dict(b="2", a="1")) == digest(dict(a="1", b="2")) != digest(dict(a="1", b="3")) and len(digest({})) == 64
    hf = hashed_files()
    assert all(f in hf for f in (SELF, PREREG, pc.SELF, pc.PREREG, PC_PRED, PC_EVAL)) and sorted(hf)[-1].startswith("src/")
    assert len(set(hf)) == len(hf) and jsonable(constants())["RHO"] == 0.98
    _ = r
    print("size-check, zero-field-grade, claim, decision-table, flag, wording and hashed-file checks passed")
    print("selftest passed")


def list_design():
    check_design()
    print("layout       N  inputs          p  r  c     order  flank inputs (mixed stream in the new arm)")
    for name in TEST + PILOTS:
        L = LAY[name]
        print(f"{name:11s} {L['n']:2d}  {'-'.join(map(str, L['sites'])):14s} {L['p']:2d} {L['r']:2d}  "
              f"{','.join(map(str, L['c'])):5s} {L['order']:5s}  {','.join(map(str, sorted(flank_sites(name))))}"
              + ("   (pilot only)" if name in PILOTS else ""))
    for name in TEST:
        L = LAY[name]
        for arm in (ALIKE, odd("p"), odd("r"), odd("c")):
            U, S, lab = inputs(name, arm, 1000)
            tag = ["A" if np.array_equal(U[:, k], S[:, 0]) else "mix" for k in range(L["K"])]
            print(f"  {name:10s} {arm:9s}: " + " ".join(f"{j}:{t}" for j, t in zip(L["sites"], tag))
                  + ("   [new; " + ("one stretch" if alike_contiguous(name) else "two stretches around c") + "]"
                     if is_alike(arm) else "   [reused]"))
    j1, j2 = jobs_of(("zero",), NEW_CELLS), jobs_of(("single",), NEW_CELLS)
    for tag, js in (("stage 1 (zero)", j1), ("stage 2 (single)", j2)):
        print(f"{tag}: {len(js)} new jobs, simulation about {CONTENTION * est_secs(js) / PLAN_WORKERS / 60:.0f} min on "
              f"{PLAN_WORKERS} workers (gate checks and scoring come on top; see the pre-registration)")
    print(f"reused, read only: {len(reused_jobs('zero'))} zero-field and {len(reused_jobs('single'))} field files of "
          f"{REF_DIR}")
    print("thresholds: " + json.dumps(jsonable(constants())))
    if PRED.exists():
        pred = load_pred(check=False)
        js = [tuple(j) for j in pred["jobs"]]
        print(f"stage 2 (from {PRED}): {len(js)} jobs, {sum(1 for j in js if not path_of(j).exists())} to run")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    for flag in ("stage1", "stage2", "analyse", "selftest", "list", "pilot"):
        ap.add_argument("--" + flag, action="store_true")
    a = ap.parse_args()
    if not Path(SELF).exists():
        raise SystemExit("run from the repository root")
    if FAKE not in (0, 1, 2) or (FAKE and not SCRATCH):
        raise SystemExit("ALIKE_FAKE is 1 or 2 and requires ALIKE_OUT")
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
