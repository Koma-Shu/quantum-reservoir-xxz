"""Pre-registered test: is the weak-field IPC2 gain lost because the fielded site and its partner are driven
differently, or because any input perturbation of that size removes it?
(pre-registration: results/common_vs_differential_prereg/PREREGISTRATION.md)

The earlier study results/independent_input_prereg/ found that partially decorrelating all input streams
removes the gain about as fast as feature noise of the same size does, so that family of inputs could not
separate the two readings.  Here private streams are mixed into the four flank inputs of the fielded site p
and its partner r in ways that differ in what they do to the pair (A = iid_uniform_input(T, seed) is the
stream of every earlier study, V1 and V2 are independent private streams, mix_i = sqrt(rho) A + sqrt(1-rho) V_i;
the fifth input always receives A, except in REF):

  DIFF<rho>  both flanks of p receive mix_1, both flanks of r receive mix_2       (p and r driven differently)
  SPLa<rho>  the lower flank of p and of r receives mix_1, the upper flank mix_2   (p and r driven alike)
  SPLb<rho>  as SPLa, with the two streams exchanged on the flanks of r            (p and r driven alike)
  COM<rho>   all four flanks receive mix_1                                         (upper reference)
  REF<rho>   every input receives mix_1 (zero field only; a reference trajectory for the manipulation check)
  rho1       A on every input (the model of the earlier studies)

DIFF and SPL use the same streams on the same number of inputs.  At equal rho a split arm perturbs the features
of p and r less than DIFF (the two flanks of a site deviate independently, not together), so the primary
comparison is DIFF<rho> against SPL<rho_s> with 1 - rho_s = 2 (1 - rho), and the match of the perturbation
sizes is a pre-registered manipulation check measured at zero field.  A second, separate block repeats the
POS / NEG arms of independent_input_prereg with new seeds.

Conditions: zero, single (+0.1 on p).  Test seeds 4-7.  Calibration layout N8_02356, seeds 100-107 (--pilot).

Two-stage protocol:
  --stage1   zero-field jobs of every cell, gate checks, manipulation check (size of the feature perturbation
             of p and r in each arm relative to rho1 and to REF), index u, baselines, floors -> predictions.json,
             which also carries every threshold and the sha256 of every stage-1 feature file.
  --stage2   field jobs listed in predictions.json.  Refuses to start unless predictions.json is committed
             and the hashed files are unchanged.
  --analyse  gains, claims, decision tables -> evaluation.json.  Refuses while a job file is missing; run once.
  --selftest layout and stream checks, estimator against capacities(), per-site inputs against an independent
             dense density-matrix simulation, rho = 1 reproduction of existing feature files through every
             arm, grading and decision tables.
  --list     cells, job counts and compute estimate.
  --pilot    calibration runs on N8_02356 (scratch mode only).

Scratch mode: with the environment variable COMDIFF_OUT set, all output goes to that directory and the git
guards are skipped.  With COMDIFF_FAKE=1 (scratch mode only) the new simulations are replaced by random
numbers so that the stages can be exercised end to end without producing any real result.

Model code, streams of the block arms, target basis, estimators and grading are imported from
scripts/independent_input_prereg.py (ii), scripts/mechanism_prereg.py (mp) and
scripts/replication_specificity.py (rs); capacities() of scripts/n11_replica2.py (m) is the reference estimator.
"""
from __future__ import annotations

import argparse
import hashlib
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
import independent_input_prereg as ii  # noqa: E402  (streams, targets, estimators, grading; imports mp, rs, m)

mp, rs, m = ii.mp, ii.rs, ii.m
T, LAM, W0 = ii.T, ii.LAM, ii.W0
grade, ok = ii.grade, ii.ok
SELF = "scripts/common_vs_differential_prereg.py"
REPO_OUT = Path("results/common_vs_differential_prereg")
SCRATCH = "COMDIFF_OUT" in os.environ
OUT = Path(os.environ["COMDIFF_OUT"]) if SCRATCH else REPO_OUT
FAKE = os.environ.get("COMDIFF_FAKE") == "1"
FEAT = OUT / "features"
PRED = OUT / "predictions.json"
EVAL = OUT / "evaluation.json"
RS_EVAL = ii.RS_EVAL
PREREG = str(REPO_OUT / "PREREGISTRATION.md")
GUARDED = ["scripts", "src", PREREG, str(RS_EVAL)]
HASHED_FIXED = [SELF, "scripts/independent_input_prereg.py", "scripts/mechanism_prereg.py",
                "scripts/replication_specificity.py", "scripts/n11_replica2.py", str(RS_EVAL), PREREG]

# ---------------------------------------------------------------- fixed constants of the pre-registration
SEEDS = (4, 5, 6, 7)                        # test seeds
PILOT_SEEDS = tuple(range(100, 108))        # calibration seeds (never test seeds)
PILOT = "N8_02356"                          # calibration layout (never a test layout)
RHOS = (0.99, 0.9)                          # rho of the DIFF arm
RHO_PRIMARY = 0.99
MATCH = {0.99: 0.98, 0.9: 0.8}              # rho_s of the size-matched split arm: 1 - rho_s = 2 (1 - rho)
ORIENT = ("a", "b")                         # the two orientations of the split arm
KINDS = ("COM", "DIFF", "SPLa", "SPLb", "REF")
FLANK_STREAM = dict(COM=(0, 0, 0, 0), DIFF=(0, 0, 1, 1), SPLa=(0, 1, 0, 1), SPLb=(0, 1, 1, 0))  # p-1, p+1, r-1, r+1
V_SEED, NOISE_SEED = 20261217, 20261218     # private streams V1, V2; noise-matched control
CD9 = ["N9_02356", "N9X_01368", "N9X_02368"]
CD_LAYOUTS = CD9 + ["H15"]
SIZES = (("N9", CD9), ("N11", ["H15"]))
SPLIT_RHOS = {8: RHOS, 9: RHOS, 11: (0.99,)}   # rho values at which a size has split and REF arms
REP_POS = ["N9_02356", "N9X_01368", "N9X_02368"]
REP_NEG = REP_POS + ["N9X_0257"]
# thresholds of the common-versus-differential block, per rho of the DIFF arm (calibrated on the pilot layout)
D_MIN = {0.99: 0.15, 0.9: 0.10}             # C1: G(SPL) - G(DIFF) at least this
SPL_G_MIN = {0.99: 0.15, 0.9: 0.15}         # C2: G(SPL) at least this ...
SPL_RET_MIN = {0.99: 0.30, 0.9: 0.20}       # ... and Ret(SPL) at least this
D_NULL = 0.05                               # "no contrast": |G(SPL) - G(DIFF)| at most this
M_TOL = 0.15                                # manipulation check: DIFF / SPL perturbation ratio within 1 +- this
PARTNER_MAX = ii.PARTNER_MAX                # 0.05
U_DIFF_MIN = {0.99: 0.015, 0.9: 0.15}       # D2: u(DIFF) - u(SPL) at least this
NOISE_DRAWS, NOISE_MARGIN = ii.NOISE_DRAWS, ii.NOISE_MARGIN
# thresholds of the replication block: those of independent_input_prereg, unchanged
GAIN_MIN, NULL_MAX, POS_RET_MIN, POS_NEG_MIN = ii.GAIN_MIN, ii.NULL_MAX, ii.POS_RET_MIN, ii.POS_NEG_MIN
U_NEG_MIN = ii.U_NEG_MIN
P0_TOL, P0_GAIN_TOL, P0_PREFIX_TOL, PREFIX_STEPS = ii.P0_TOL, ii.P0_GAIN_TOL, ii.P0_PREFIX_TOL, ii.PREFIX_STEPS
BUDGET_S, PLAN_WORKERS, CONTENTION = 3.0 * 3600, 4, 1.3
EST = {(8, 5): 5.8, (9, 4): 30.6, (9, 5): 16.7, (11, 5): 211.0}   # seconds per job under 4 workers; (N, inputs)

LAY = {k: ii.LAY[k] for k in CD_LAYOUTS + ["N9X_0257"]}
LAY[PILOT] = dict(name=PILOT, n=8, sites=(0, 2, 3, 5, 6), p=4, r=1, flank="disjoint", K=5, non=[1, 4, 7])


def parse(arm):
    """(kind, rho): kind in KINDS with its rho, or ('rho1' | 'POS' | 'NEG', None)."""
    for k in KINDS:
        if arm.startswith(k):
            return k, float(arm[len(k):])
    return arm, None


def spl(o, rho):
    return f"SPL{o}{rho:g}"


def arms_of(name):
    """Arms of the common-versus-differential block of a layout, in running order."""
    out = ["rho1"]
    for x in RHOS:
        if x in SPLIT_RHOS[LAY[name]["n"]]:
            out += [f"DIFF{x:g}"] + [spl(o, MATCH[x]) for o in ORIENT] + [f"COM{x:g}"] + [spl(o, x) for o in ORIENT]
            out += [f"REF{x:g}", f"REF{MATCH[x]:g}"]
        else:
            out += [f"DIFF{x:g}", f"COM{x:g}"]
    return out


def zero_only(arm):
    return parse(arm)[0] == "REF"


def cells():
    out = []
    for n in CD_LAYOUTS:
        out += [(n, a) for a in arms_of(n)]
        if n in REP_POS:
            out += [(n, "POS"), (n, "NEG")]
    return out + [("N9X_0257", "NEG")]


CELLS = cells()
PILOT_CELLS = [(PILOT, a) for a in arms_of(PILOT)]
_ARM11 = arms_of("H15")


def _order(j):
    name, arm, cond, seed = j
    return (LAY[name]["n"], _ARM11.index(arm) if LAY[name]["n"] == 11 else 0, seed)


def jobs_of(conds, cs=None, seeds=SEEDS):
    return sorted([(n, a, c, s) for n, a in (cs or CELLS) for c in conds for s in seeds
                   if c == "zero" or not zero_only(a)], key=_order)


def drop_units():
    """Budget rule: stage-2 blocks in the order in which they are dropped (none of them is primary)."""
    return [("H15 single at rho 0.9 (COM and DIFF)", [("H15", "COM0.9", "single"), ("H15", "DIFF0.9", "single")]),
            ("H15 single of the split arms at rho 0.99", [("H15", spl(o, 0.99), "single") for o in ORIENT]),
            ("H15 single of COM at rho 0.99", [("H15", "COM0.99", "single")])]


def fname(name, arm, cond, seed):
    return f"{name}_{arm}_{cond}_s{seed}.npz"


def fields(name, cond):
    return {} if cond == "zero" else {LAY[name]["p"]: LAM}


# ---------------------------------------------------------------- inputs and sources
def flank_streams(seed, rho):
    """(A, V, mix): common stream, private streams V (T, 2) and the two mixed streams (T, 2)."""
    A = ii.common(seed)
    V = np.random.default_rng([V_SEED, seed]).uniform(-1, 1, size=(T, 2))
    return A, V, np.sqrt(rho) * A[:, None] + np.sqrt(1 - rho) * V


def inputs(name, arm, seed):
    """(U, S, labels): input matrix (T, K) in ascending site order, independent uniform sources (T, m) and one
    label per source.  Every arm with private streams is scored on the same three sources (A, V1, V2), whether
    or not V2 drives an input."""
    L = LAY[name]
    kind, rho = parse(arm)
    if kind in ("POS", "NEG"):
        return ii.inputs(name, arm, seed)
    if kind == "rho1":
        A = ii.common(seed)
        return np.repeat(A[:, None], L["K"], axis=1), A[:, None], ["A"]
    A, V, mix = flank_streams(seed, rho)
    if kind == "REF":
        col = {j: mix[:, 0] for j in L["sites"]}
    else:
        flanks = (L["p"] - 1, L["p"] + 1, L["r"] - 1, L["r"] + 1)
        assert len(set(flanks)) == 4 and set(flanks) <= set(L["sites"]), name
        which = dict(zip(flanks, FLANK_STREAM[kind]))
        col = {j: (mix[:, which[j]] if j in which else A) for j in L["sites"]}
    return np.stack([col[j] for j in L["sites"]], 1), np.c_[A, V], ["A", "v1", "v2"]


# ---------------------------------------------------------------- simulation and files
def simulate(name, cond, U):
    L = LAY[name]
    return rs.make_qrc(L["n"], L["sites"], fields(name, cond)).transform_sequence(U)


def rs_file(name, cond, seed):
    """Existing rho = 1 feature file of an N = 9 layout (replication_specificity, seeds 0-7)."""
    return rs.FEAT / rs.fname(name, cond, 0.0 if cond == "zero" else LAM, seed)


def fake_features(name, arm, cond, seed, S):
    """Random numbers with some duplicate and gain structure (scratch tests only; no physics).  The rho1 cells
    at N = 9 return the existing feature file, so that the gate is exercised."""
    L = LAY[name]
    n, p, r = L["n"], L["p"], L["r"]
    if arm == "rho1" and n == 9:
        return np.load(rs_file(name, cond, seed))["F"]
    kind, rho = parse(arm)
    key = int(hashlib.sha256(f"{name}/{arm}".encode()).hexdigest()[:8], 16)
    g = lambda *k: np.random.default_rng([seed, key, *k])  # noqa: E731
    base = np.random.default_rng([seed, n])                               # shared by the arms of a layout
    F = base.normal(size=(T, 4 * n - 1))
    F[:, 0] += 2.0 * 3 * np.roll(S[:, 0], 1) * np.roll(S[:, 0], 3)
    dup = 0.03 * base.normal(size=(T, 3))
    a = {"rho1": 0.0, "POS": 0.05, "NEG": 1.0}.get(kind, {0.99: 0.1, 0.98: 0.1, 0.9: 0.3, 0.8: 0.45}.get(rho, 0.3))
    e1 = g(1).normal(size=(T, 3))
    e2 = g(2).normal(size=(T, 3)) if kind in ("DIFF", "NEG") else e1     # private noise breaks the pair
    rc = F[:, mp.cols(n, r)].copy()
    F[:, mp.cols(n, p)] = rc + dup + a * e1
    F[:, mp.cols(n, r)] = rc + a * e2
    amp = {"rho1": 0.8, "COM": 0.7, "SPLa": 0.5, "SPLb": 0.5, "POS": 0.6, "DIFF": 0.1}.get(kind, 0.0)
    if rho is not None and rho < 0.95:
        amp = 0.0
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
def perturbation(F, Fref, n, sites=None, cols=None):
    """Root of (mean squared difference from the reference features, summed over the columns) / (variance of
    the reference features, summed over the same columns), rows W0 onward.  sites: X, Y, Z columns of these
    sites; cols: explicit columns; neither: all 4N - 1 features."""
    c = cols if cols is not None else [k for s in sites for k in mp.cols(n, s)] if sites is not None \
        else list(range(F.shape[1]))
    d = (F - Fref)[W0:][:, c]
    return float(np.sqrt((d ** 2).mean(0).sum() / Fref[W0:][:, c].var(0).sum()))


def pert_profile(F, Fref, L):
    """Perturbation sizes of F relative to Fref: p, r, the pair (six columns of p and r together), all
    features, every site separately and the ZZ block."""
    n, p, r = L["n"], L["p"], L["r"]
    return dict(p=perturbation(F, Fref, n, [p]), r=perturbation(F, Fref, n, [r]), pair=perturbation(F, Fref, n, [p, r]),
                all=perturbation(F, Fref, n), sites=[perturbation(F, Fref, n, [j]) for j in range(n)],
                zz=perturbation(F, Fref, n, cols=list(range(3 * n, 4 * n - 1))))


def has_ref(name, rho):
    return rho in SPLIT_RHOS[LAY[name]["n"]] or rho in [MATCH[x] for x in SPLIT_RHOS[LAY[name]["n"]]]


def score_job(job):
    """Capacities and index of one feature file; for a zero-field file of an arm with private streams also the
    perturbation sizes relative to rho1 and (where the layout has it) to the REF arm of the same rho."""
    name, arm, cond, seed = job
    L = LAY[name]
    n, p, r = L["n"], L["p"], L["r"]
    F, S, lab = load(*job)
    um = mp.u_matrix(F, n, L["non"])
    out = dict(ii.score(F, S, lab, seed), u={str(t): um[(p, t)] for t in L["non"] if t != p})
    kind, rho = parse(arm)
    if cond == "zero" and kind in KINDS:
        F1 = load(name, "rho1", "zero", seed)[0]
        pc, rc = mp.cols(n, p), mp.cols(n, r)
        out["pert"] = dict(rho1=pert_profile(F, F1, L))
        out["pair_diff"] = float(np.sqrt(((F[W0:][:, pc] - F[W0:][:, rc]) ** 2).mean(0).sum() / F1[W0:][:, pc].var(0).sum()))
        if kind != "REF" and has_ref(name, rho):
            out["pert"]["REF"] = pert_profile(F, load(name, f"REF{rho:g}", "zero", seed)[0], L)
    return job, out


def score_all(js, workers):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(score_job, js, chunksize=2))


def cell_index(sc, name, arm, seeds=SEEDS, cond="zero"):
    """Seed-mean u(p|t); the minimum over the other non-input sites t, and the value for t = r."""
    L = LAY[name]
    um = {t: float(np.mean([sc[(name, arm, cond, s)]["u"][str(t)] for s in seeds])) for t in L["non"] if t != L["p"]}
    t = min(um, key=lambda k: (um[k], k))
    return dict(u=um[t], partner_site=t, u_given_r=um[L["r"]], partner=bool(um[t] <= PARTNER_MAX))


def cell_stage1(sc, name, arm, seeds=SEEDS):
    z = [sc[(name, arm, "zero", s)] for s in seeds]
    c = dict(cell_index(sc, name, arm, seeds), layout=name, arm=arm, M=z[0]["M"],
             base=float(np.mean([x["tot"] for x in z])), floor=float(np.mean([x["floor"] for x in z])),
             B=float(np.mean([x["tot"] - x["floor"] for x in z])),
             B_ins=float(np.mean([x["ins"] - x["ins_floor"] for x in z])),
             base_AA=float(np.mean([x["comp"]["AA"] for x in z])), base_deg1=float(np.mean([x["deg1"] for x in z])))
    if "pert" in z[0]:
        mean = lambda ref, k: np.mean([x["pert"][ref][k] for x in z], axis=0)  # noqa: E731
        c["pert"] = {ref: {k: (mean(ref, k).tolist() if k == "sites" else float(mean(ref, k))) for k in z[0]["pert"][ref]}
                     for ref in z[0]["pert"]}
        c["pert_pair_per_seed"] = {ref: [x["pert"][ref]["pair"] for x in z] for ref in z[0]["pert"]}
        c["pair_diff"] = float(np.mean([x["pair_diff"] for x in z]))
    return c


def manipulation(C, name, rho, o):
    """Manipulation check of one unit (layout, orientation) at one rho of the DIFF arm: ratios
    q = pert_pair(DIFF<rho>) / pert_pair(SPL<o><rho_s>), once with both perturbations measured from rho1 and
    once with each measured from the REF arm of its own rho.  upper: both q <= 1 + M_TOL (DIFF is not the larger
    perturbation); lower: both q >= 1 - M_TOL (the split arm is not the larger perturbation)."""
    d, s = C[(name, f"DIFF{rho:g}")]["pert"], C[(name, spl(o, MATCH[rho]))]["pert"]
    q = {ref: d[ref]["pair"] / s[ref]["pair"] for ref in ("rho1", "REF")}
    return dict(layout=name, rho=rho, orient=o, diff={k: d[k]["pair"] for k in q}, split={k: s[k]["pair"] for k in q},
                ratio=q, ratio_p_r={ref: [d[ref][k] / s[ref][k] for k in ("p", "r")] for ref in q},
                ratio_same_rho={ref: d[ref]["pair"] / C[(name, spl(o, rho))]["pert"][ref]["pair"] for ref in q},
                upper=bool(all(v <= 1 + M_TOL for v in q.values())), lower=bool(all(v >= 1 - M_TOL for v in q.values())))


def m1_grades(units):
    """Grades of the manipulation check over (layout, orientation) units: two-sided, upper side, lower side."""
    return dict(grade=grade([q["upper"] and q["lower"] for q in units], allow=False),
                upper=grade([q["upper"] for q in units], allow=False), lower=grade([q["lower"] for q in units], allow=False))


def stage1_claims(C):
    """Stage-1 claims per size and rho.  Units: (layout, orientation) pairs."""
    out = {}
    for tag, names in SIZES:
        r = {}
        for x in SPLIT_RHOS[LAY[names[0]]["n"]]:
            man = [manipulation(C, n, x, o) for n in names for o in ORIENT]
            r[f"M1@{x:g}"] = dict(m1_grades(man), units=man)
            u = lambda n, a: C[(n, a)]["u_given_r"]  # noqa: E731
            r[f"D1@{x:g}"] = grade([u(n, spl(o, MATCH[x])) <= PARTNER_MAX for n in names for o in ORIENT], allow=False)
            r[f"D2@{x:g}"] = grade([u(n, f"DIFF{x:g}") - u(n, spl(o, MATCH[x])) >= U_DIFF_MIN[x]
                                    for n in names for o in ORIENT], allow=False)
        out[tag] = r
    out["REP"] = dict(RI6=grade([(C[(n, "POS")]["u"] <= PARTNER_MAX) for n in REP_POS]
                                + [(C[(n, "NEG")]["u"] >= U_NEG_MIN) for n in REP_NEG], allow=False))
    return out


KEYS = {"G": "tot", "G_ins": "ins", "G_AA": "AA"}


def gains(sc, name, arm, seeds=SEEDS):
    """Per-seed and mean differences single - zero (same seed and streams) for the three estimators:
    G (cross-validated total), G_ins (in-sample, floor-corrected), G_AA (the 36 targets of stream A alone)."""
    a = [sc[(name, arm, "single", s)] for s in seeds]
    z = [sc[(name, arm, "zero", s)] for s in seeds]
    per = dict(G=[x["tot"] - y["tot"] for x, y in zip(a, z)],
               G_ins=[(x["ins"] - x["ins_floor"]) - (y["ins"] - y["ins_floor"]) for x, y in zip(a, z)],
               G_AA=[x["comp"]["AA"] - y["comp"]["AA"] for x, y in zip(a, z)])
    out = {k: float(np.mean(v)) for k, v in per.items()}
    out.update({k + "_per_seed": v for k, v in per.items()})
    out.update(G_se=float(np.std(per["G"], ddof=1) / np.sqrt(len(seeds))),
               B=float(np.mean([y["tot"] - y["floor"] for y in z])), M=z[0]["M"],
               d_deg1=float(np.mean([x["deg1"] - y["deg1"] for x, y in zip(a, z)])),
               d_comp={k: float(np.mean([x["comp"][k] - y["comp"][k] for x, y in zip(a, z)])) for k in z[0]["comp"]})
    return out


def noise_gain(arg):
    """Analysis-only control: the rho1 features plus i.i.d. Gaussian noise whose per-feature sd equals that of
    F_zero(arm) - F_zero(rho1) (rows W0 onward); gain on the 36 targets of stream A."""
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


# ---------------------------------------------------------------- claims and decision tables
def cd_claims(R, names, rho, key="G", seeds=SEEDS, allow_s1=True):
    """Claims of the common-versus-differential block for the layouts `names` at one rho of the DIFF arm.
    Unit of C1, C2, F1 = one (layout, orientation) pair, judged on seed means; the split arm of a unit is
    SPL<orientation><rho_s>, rho_s = MATCH[rho].  A unit holds only if every inequality of the claim holds.
    V0 has one unit per layout; S1 one unit per (layout, orientation, seed)."""
    d, one = f"DIFF{rho:g}", "rho1"
    G = lambda n, a: R[(n, a)][key]  # noqa: E731
    units = [(n, o) for n in names for o in ORIENT]
    lab = lambda n, o: f"{n}/{o}"  # noqa: E731
    con = {lab(n, o): G(n, spl(o, MATCH[rho])) - G(n, d) for n, o in units}
    gs = {lab(n, o): G(n, spl(o, MATCH[rho])) for n, o in units}
    ret = {lab(n, o): G(n, spl(o, MATCH[rho])) / G(n, one) for n, o in units}
    cl = dict(V0=grade([R[(n, one)]["G"] >= GAIN_MIN for n in names], allow=False),
              C1=grade([con[k] >= D_MIN[rho] for k in con], allow=False),
              C2=grade([gs[k] >= SPL_G_MIN[rho] and ret[k] >= SPL_RET_MIN[rho] for k in con], allow=False),
              F1=grade([abs(con[k]) <= D_NULL and ret[k] < SPL_RET_MIN[rho] for k in con], allow=False))
    sign = [x > y for n, o in units
            for x, y in zip(R[(n, spl(o, MATCH[rho]))][key + "_per_seed"], R[(n, d)][key + "_per_seed"])]
    cl["S1"] = grade(sign, allow=allow_s1)
    num = dict(contrast=con, G_SPL=gs, Ret_SPL=ret, Ret_DIFF={n: G(n, d) / G(n, one) for n in names},
               S1_units=len(sign), S1_holding=int(sum(sign)))
    if all((n, f"COM{rho:g}") in R for n in names):
        num["Ret_COM"] = {n: G(n, f"COM{rho:g}") / G(n, one) for n in names}
    if all((n, spl(o, rho)) in R for n, o in units):       # same-rho split arm (secondary)
        ci = {lab(n, o): G(n, spl(o, rho)) - G(n, d) for n, o in units}
        ri = {lab(n, o): G(n, spl(o, rho)) / G(n, one) for n, o in units}
        cl["C1i"] = grade([ci[k] >= D_MIN[rho] for k in ci], allow=False)
        gi = {lab(n, o): G(n, spl(o, rho)) for n, o in units}
        cl["C2i"] = grade([gi[k] >= SPL_G_MIN[rho] and ri[k] >= SPL_RET_MIN[rho] for k in ci], allow=False)
        num.update(contrast_same_rho=ci, Ret_SPL_same_rho=ri)
    return cl, num


def cd_verdict(g):
    """Decision table of the common-versus-differential block (first matching row).
    g: grades of P0, V0, M1U (upper side of the manipulation check), M1L (lower side), C1, C2, F1."""
    if not ok(g["P0"]):
        return dict(row=1, code="INVALID", text="gate P0 failed; nothing is reported as a result")
    if not ok(g["V0"]):
        return dict(row=2, code="NO_REFERENCE_GAIN", text="in at least one layout the gain at rho1 on the test "
                    "seeds is below 0.15, so retention is undefined; the block is not interpreted")
    if ok(g["C1"]) and ok(g["C2"]) and ok(g["M1U"]):
        return dict(row=3, code="PAIR_SPECIFIC", text="the gain is kept when the flanks of p and r are decorrelated "
                    "alike and reduced when they are decorrelated from each other, although the differential arm "
                    "does not perturb the features of the pair more")
    if ok(g["F1"]) and ok(g["M1L"]):
        return dict(row=4, code="FRAGILE_GENERIC", text="decorrelating the flanks of p and r alike removes the "
                    "gain as much as decorrelating them from each other, although the split arm does not perturb "
                    "the features of the pair more; the loss is not specific to the differential drive of the pair")
    if not (ok(g["M1U"]) and ok(g["M1L"])):
        return dict(row=5, code="MANIPULATION_FAILED", text="in at least one unit the perturbation sizes of the "
                    "pair differ between the split and the differential arm by more than the tolerance, in the "
                    "direction that matters; the contrast is not interpreted")
    if ok(g["C1"]):
        return dict(row=6, code="DIFFERENTIAL_WORSE", text="the differential arm loses more gain than the split "
                    "arm in every unit, but in at least one unit the split arm does not keep the gain; no clean "
                    "attribution")
    if ok(g["C2"]):
        return dict(row=7, code="NO_CONTRAST", text="the split arm keeps the gain in every unit, but in at least "
                    "one unit the differential arm is not lower by the required margin")
    return dict(row=8, code="PARTIAL", text="no clean classification; numbers are reported without a claim")


def rep_claims(R, key="G"):
    """Replication block: B1, B2, B3 of independent_input_prereg with unchanged thresholds, seeds 4-7.
    Unit = one layout, judged on seed means; B2 is one unit per layout (both inequalities must hold)."""
    G = lambda n, a: R[(n, a)][key]  # noqa: E731
    ret = {n: G(n, "POS") / G(n, "rho1") for n in REP_POS}
    cl = dict(RB1=grade([G(n, "NEG") <= NULL_MAX for n in REP_NEG], allow=False),
              RB2=grade([G(n, "POS") >= GAIN_MIN and ret[n] >= POS_RET_MIN for n in REP_POS], allow=False),
              RB3=grade([G(n, "POS") - G(n, "NEG") >= POS_NEG_MIN for n in REP_POS], allow=False))
    return cl, dict(Ret_POS=ret, POS_minus_NEG={n: G(n, "POS") - G(n, "NEG") for n in REP_POS})


def rep_verdict(g):
    """Decision table of the replication block (first matching row).  g: grades of P0, RB1, RB2, RB3."""
    if not ok(g["P0"]):
        return dict(row=1, code="R_INVALID", text="gate P0 failed; nothing is reported as a result")
    if not ok(g["RB2"]):
        return dict(row=2, code="R_SENSITIVITY_NOT_MET", text="the positive-control criterion is missed again; "
                    "the block design is not interpreted")
    if ok(g["RB1"]) and ok(g["RB3"]):
        return dict(row=3, code="R_BLOCK_CONFIRMED", text="on new seeds the gain is present when p and r share a "
                    "stream next to a second independent stream and absent when they are on different streams")
    return dict(row=4, code="R_NOT_ATTRIBUTED", text="the positive control passes, but the NEG arm or the "
                "POS - NEG difference misses its criterion")


# ---------------------------------------------------------------- gate P0
def p0_files(conds):
    """max |difference| between the N = 9 rho1 files of this study and the replication_specificity files."""
    res = []
    for n in CD9:
        for c in conds:
            for s in SEEDS:
                old, new = np.load(rs_file(n, c, s)), np.load(FEAT / fname(n, "rho1", c, s))
                res.append((float(np.abs(new["F"] - old["F"]).max()), bool(np.array_equal(new["U"][:, 0], old["u"]))))
    return dict(files=len(res), max_diff=max(r[0] for r in res), input_equal=all(r[1] for r in res),
                ok=bool(max(r[0] for r in res) <= P0_TOL and all(r[1] for r in res)))


def p0_prefix(arg):
    """Re-simulate the first steps of an existing H15 file (seeds 0-3) through the code path of this study,
    with the inputs of one arm evaluated at rho = 1 by the function inputs()."""
    cond, seed, kind = arg
    d = np.load(ii.old_path("H15", cond, seed))
    U, S, lab = inputs("H15", f"{kind}1", seed)
    F = simulate("H15", cond, U[:PREFIX_STEPS])
    return arg, float(np.abs(F - d["F"][:PREFIX_STEPS]).max()), bool(np.array_equal(d["u"], S[:, 0]))


def p0_prefixes(workers):
    args = [(c, s, k) for c in ("zero", "single") for s in range(4) for k in KINDS]
    if FAKE:
        args = args[::13]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(p0_prefix, args))
    return dict(files=len(res), max_diff=max(r[1] for r in res), input_equal=all(r[2] for r in res),
                ok=bool(max(r[1] for r in res) <= P0_PREFIX_TOL and all(r[2] for r in res)))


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
    ev = ii.check_layouts()
    for n in CD_LAYOUTS + [PILOT]:
        L = LAY[n]
        s, p, r = set(L["sites"]), L["p"], L["r"]
        assert L["flank"] == "disjoint" and L["K"] == 5 and p not in s and r not in s
        assert {p - 1, p + 1, r - 1, r + 1} <= s and len({p - 1, p + 1, r - 1, r + 1}) == 4
        assert L["non"] == [j for j in range(L["n"]) if j not in s]
    assert all(n in ii.PART9 for n in REP_NEG) and "POS" not in ii.block_arms("N9X_0257")
    assert all(set(ii.block_arms(n)) == {"POS", "NEG"} for n in REP_POS)
    assert PILOT not in ii.LAY and PILOT not in rs.LAYOUTS and not set(SEEDS) & set(PILOT_SEEDS)
    assert not set(SEEDS) & set(ii.SEEDS) and all(rs_file(n, c, s).exists() for n in REP_POS
                                                    for c in ("zero", "single") for s in SEEDS)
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


def constants():
    return dict(SEEDS=list(SEEDS), RHOS=list(RHOS), RHO_PRIMARY=RHO_PRIMARY, MATCH=MATCH, D_MIN=D_MIN,
                SPL_G_MIN=SPL_G_MIN, SPL_RET_MIN=SPL_RET_MIN, D_NULL=D_NULL, M_TOL=M_TOL, PARTNER_MAX=PARTNER_MAX, U_DIFF_MIN=U_DIFF_MIN,
                NOISE_DRAWS=NOISE_DRAWS, NOISE_MARGIN=NOISE_MARGIN, GAIN_MIN=GAIN_MIN, NULL_MAX=NULL_MAX,
                POS_RET_MIN=POS_RET_MIN, POS_NEG_MIN=POS_NEG_MIN, U_NEG_MIN=U_NEG_MIN)


def jsonable(x):
    if isinstance(x, dict):
        return {(f"{k:g}" if isinstance(k, float) else str(k)): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x


# ---------------------------------------------------------------- stage 1
def stage1(workers):
    if FAKE and not SCRATCH:
        raise SystemExit("COMDIFF_FAKE requires COMDIFF_OUT")
    head = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    if PRED.exists():
        raise SystemExit(f"{PRED} exists; stage 1 is run once")
    if not SCRATCH and FEAT.exists() and any(FEAT.iterdir()):
        raise SystemExit(f"{FEAT} is not empty; remove the files of an earlier or interrupted run before stage 1")
    check_layouts()
    js = jobs_of(("zero",))
    wall = run_jobs(js, workers, "stage 1 (zero field)")
    gate = dict(n9_zero_files=p0_files(("zero",)), n11_prefix=p0_prefixes(workers))
    log(f"gate P0 (stage-1 part): N=9 rho1 zero files max|diff| {gate['n9_zero_files']['max_diff']:.1e} "
        f"({gate['n9_zero_files']['files']} files); existing H15 files, {PREFIX_STEPS}-step prefix through every arm "
        f"at rho=1 max|diff| {gate['n11_prefix']['max_diff']:.1e} ({gate['n11_prefix']['files']} checks)")
    sc = score_all(js, workers)
    C = {(n, a): cell_stage1(sc, n, a) for n, a in CELLS}
    claims = stage1_claims(C)
    secs = {}
    for j in js:
        secs.setdefault((LAY[j[0]]["n"], LAY[j[0]]["K"]), []).append(float(np.load(FEAT / fname(*j))["secs"]))
    measured = {k: float(np.mean(v)) for k, v in secs.items()}
    s2, dropped, proj = apply_budget(jobs_of(("single",)), measured, wall)
    pred = dict(
        meta=dict(head_at_stage1=head, fake=FAKE, scratch=SCRATCH, sha256={f: mp.sha(f) for f in hashed_files()},
                  lam=LAM, rows_from=W0, workers=workers, constants=constants()),
        gate_stage1=gate, stage1_claims=claims,
        budget=dict(limit_s=BUDGET_S, workers_assumed=PLAN_WORKERS, workers_used=workers, contention=CONTENTION,
                    stage1_wall_s=wall, measured_secs_per_job={f"N{k[0]}_K{k[1]}": v for k, v in measured.items()},
                    projection_s=proj, dropped=dropped),
        cells=[C[k] for k in CELLS], jobs=[list(j) for j in s2],
        stage1_feature_sha256={fname(*j): mp.sha(FEAT / fname(*j)) for j in js})
    tmp = OUT / "tmp_predictions.json"
    tmp.write_text(json.dumps(jsonable(pred), indent=1, default=float))
    os.replace(tmp, PRED)
    for tag, names in SIZES:
        for x in SPLIT_RHOS[LAY[names[0]]["n"]]:
            for q in claims[tag][f"M1@{x:g}"]["units"]:
                log(f"  manipulation check {q['layout']:10s} DIFF{x:g} against SPL{q['orient']}{MATCH[x]:g}: perturbation "
                    f"of the pair from rho1 {q['diff']['rho1']:.4f} / {q['split']['rho1']:.4f} (ratio {q['ratio']['rho1']:.3f}); "
                    f"from REF {q['diff']['REF']:.4f} / {q['split']['REF']:.4f} (ratio {q['ratio']['REF']:.3f}); "
                    f"upper {'holds' if q['upper'] else 'FAILS'}, lower {'holds' if q['lower'] else 'FAILS'}")
        log(f"  stage-1 claims {tag}: " + "  ".join(
            f"{k} {v['grade'] + ' (upper ' + v['upper'] + ', lower ' + v['lower'] + ')' if isinstance(v, dict) else v}"
            for k, v in claims[tag].items()))
    log(f"  stage-1 claims replication block: RI6 {claims['REP']['RI6']}")
    for n in CD_LAYOUTS + ["N9X_0257"]:
        log(f"  u(p|r) {n:10s} " + "  ".join(f"{a} {C[(nn, a)]['u_given_r']:.4f}" for nn, a in CELLS if nn == n))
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
def gain_table(sc, cs, seeds, P=None):
    R = {}
    for n, a in cs:
        if not all((n, a, "single", s) in sc for s in seeds):
            continue
        R[(n, a)] = dict(gains(sc, n, a, seeds), layout=n, arm=a, u_field=cell_index(sc, n, a, seeds, "single")["u_given_r"])
        if P is not None:
            assert abs(R[(n, a)]["B"] - P[(n, a)]["B"]) < 1e-9, (n, a)      # stage-1 numbers are reproduced
            R[(n, a)].update(u=P[(n, a)]["u"], u_given_r=P[(n, a)]["u_given_r"])
    for (n, a), r in R.items():
        if (n, "rho1") in R:
            r["Ret"] = r["G"] / R[(n, "rho1")]["G"]
    return R


def add_noise(R, cs, seeds, workers):
    args = [(n, a, s) for n, a in cs if parse(a)[0] in KINDS and (n, a) in R for s in seeds]
    with ProcessPoolExecutor(workers) as ex:
        for (n, a, s), g in ex.map(noise_gain, args):
            R[(n, a)].setdefault("G_noise_per_seed", []).append(g)
    for r in R.values():
        if "G_noise_per_seed" in r:
            r["G_noise"] = float(np.mean(r["G_noise_per_seed"]))


def cd_block(R, tag, names, x, m1, p0):
    """Claims, numbers, codes of one size at one rho of the DIFF arm.  m1: stage-1 record of M1 (grades, units)."""
    res = {}
    for key in KEYS:
        cl, num = cd_claims(R, names, x, key, allow_s1=(tag == "N9"))
        res[key] = dict(claims=cl, numbers=num, verdict=cd_verdict(dict(cl, P0=p0, M1U=m1["upper"], M1L=m1["lower"])))
    n1 = [R[(n, spl(o, MATCH[x]))]["G_AA"] >= R[(n, spl(o, MATCH[x]))]["G_noise"] + NOISE_MARGIN
          for n in names for o in ORIENT if "G_noise" in R[(n, spl(o, MATCH[x]))]]
    per_layout = {}
    for n in names:                                           # descriptive: the table applied to one layout alone
        mu = m1_grades([u for u in m1["units"] if u["layout"] == n])
        cl1 = cd_claims(R, [n], x, "G", allow_s1=False)[0]
        per_layout[n] = cd_verdict(dict(cl1, P0=p0, M1U=mu["upper"], M1L=mu["lower"]))["code"]
    o = dict(M1={k: m1[k] for k in ("grade", "upper", "lower")}, claims=res["G"]["claims"], numbers=res["G"]["numbers"],
             verdict=res["G"]["verdict"], per_layout_codes_descriptive=per_layout, N1=grade(n1, allow=False),
             E1=dict(estimator="in-sample", claims=res["G_ins"]["claims"], code=res["G_ins"]["verdict"]["code"]),
             E2=dict(estimator="stream-A targets", claims=res["G_AA"]["claims"], code=res["G_AA"]["verdict"]["code"]))
    if o["E1"]["code"] != o["verdict"]["code"]:
        o["verdict"]["flags"] = [f"estimator-dependent (E1: {o['E1']['code']})"]
    return o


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
    R = gain_table(sc, CELLS, SEEDS, P)
    add_noise(R, CELLS, SEEDS, workers)
    # gate P0
    worst = 0.0
    for n in CD9:
        ref = np.array(ev["per_seed"][n]["single@0.1"])[list(SEEDS)]
        worst = max(worst, float(np.abs(np.array(R[(n, "rho1")]["G_per_seed"]) - ref).max()))
    files = p0_files(("zero", "single"))
    gate = dict(n9_files=files, n9_gain_max_diff=worst, stage1=pred["gate_stage1"],
                ok=bool(files["ok"] and worst <= P0_GAIN_TOL and pred["gate_stage1"]["n11_prefix"]["ok"]))
    p0 = "pass" if gate["ok"] or FAKE else "fail"
    out = dict(gate=gate, stage1_claims=pred["stage1_claims"], dropped=pred["budget"]["dropped"], common_vs_differential={})
    for tag, names in SIZES:
        o = {}
        for x in RHOS:
            if x not in SPLIT_RHOS[LAY[names[0]]["n"]]:
                o[f"rho{x:g}"] = dict(verdict=dict(code="NOT_EVALUATED", text="no split arm at this size and rho; the "
                                                   "COM and DIFF cells are reported without a claim"))
                continue
            o[f"rho{x:g}"] = dict(cd_block(R, tag, names, x, pred["stage1_claims"][tag][f"M1@{x:g}"], p0),
                                  D1=pred["stage1_claims"][tag][f"D1@{x:g}"], D2=pred["stage1_claims"][tag][f"D2@{x:g}"])
        out["common_vs_differential"][tag] = o
    cd = out["common_vs_differential"]
    hp = f"rho{RHO_PRIMARY:g}"
    if cd["N11"][hp]["verdict"]["code"] != cd["N9"][hp]["verdict"]["code"]:
        cd["N9"][hp]["verdict"].setdefault("flags", []).append("not replicated at N=11")
    cl, num = rep_claims(R)
    cl_ins, num_ins = rep_claims(R, "G_ins")
    out["replication_block"] = dict(
        claims=cl, numbers=num, RI6=pred["stage1_claims"]["REP"]["RI6"], verdict=rep_verdict(dict(cl, P0=p0)),
        E1=dict(estimator="in-sample", claims=cl_ins, numbers=num_ins, code=rep_verdict(dict(cl_ins, P0=p0))["code"]),
        N9X_02368_Ret_POS=num["Ret_POS"]["N9X_02368"],
        N9X_02368_Ret_POS_at_least_0p30=bool(num["Ret_POS"]["N9X_02368"] >= POS_RET_MIN))
    if out["replication_block"]["E1"]["code"] != out["replication_block"]["verdict"]["code"]:
        out["replication_block"]["verdict"]["flags"] = ["estimator-dependent"]
    out["cells"] = [dict(r, **{k: P[key][k] for k in ("pert", "pair_diff") if k in P[key]}) for key, r in R.items()]
    out["zero_only_cells"] = [P[k] for k in CELLS if zero_only(k[1])]
    out["meta"] = dict(fake=FAKE, scratch=SCRATCH, predictions_sha256=mp.sha(PRED), constants=constants())
    tmp = OUT / "tmp_evaluation.json"
    tmp.write_text(json.dumps(jsonable(out), indent=1, default=float))
    os.replace(tmp, EVAL)
    log("analysis" + (" [FAKE DATA]" if FAKE else ""))
    log(f"  gate P0: {'pass' if gate['ok'] else 'FAIL'} (N=9 rho1 files max|diff| {files['max_diff']:.1e}, per-seed "
        f"gains max|diff| {worst:.1e}, H15 prefix {pred['gate_stage1']['n11_prefix']['max_diff']:.1e})")
    print_table(R, CELLS, P)
    for tag, names in SIZES:
        for x in RHOS:
            o = cd[tag][f"rho{x:g}"]
            if "claims" not in o:
                log(f"  {tag} rho {x:g}: {o['verdict']['code']}")
                continue
            log_block(f"{tag} DIFF{x:g} against SPL{MATCH[x]:g}{' (primary)' if x == RHO_PRIMARY else ' (secondary)'}", o)
    rb = out["replication_block"]
    log("  replication block: " + "  ".join(f"{k} {v}" for k, v in rb["claims"].items()) + f"  RI6 {rb['RI6']}  "
        f"E1 {rb['E1']['code']} | Ret(POS) " + "  ".join(f"{n} {v:.3f}" for n, v in rb["numbers"]["Ret_POS"].items())
        + " | POS-NEG " + "  ".join(f"{v:+.3f}" for v in rb["numbers"]["POS_minus_NEG"].values()))
    log(f"      verdict row {rb['verdict']['row']}: {rb['verdict']['code']}: {rb['verdict']['text']}"
        + "".join(f" [{f}]" for f in rb["verdict"].get("flags", [])))
    log(f"wrote {EVAL}")


def log_block(title, o, out=None):
    out = out or log
    num = o["numbers"]
    out(f"  {title}: M1 {o['M1']['grade']} (upper {o['M1']['upper']}, lower {o['M1']['lower']})  "
        + "  ".join(f"{k} {v}" for k, v in o["claims"].items())
        + "".join(f"  {k} {o[k]}" for k in ("D1", "D2", "N1") if k in o) + f"  E1 {o['E1']['code']}  E2 {o['E2']['code']}")
    out("      contrast " + "  ".join(f"{k} {v:+.3f}" for k, v in num["contrast"].items())
        + " | Ret(SPL) " + "  ".join(f"{v:.2f}" for v in num["Ret_SPL"].values())
        + " | Ret(DIFF) " + "  ".join(f"{v:.2f}" for v in num["Ret_DIFF"].values())
        + (" | Ret(COM) " + "  ".join(f"{v:.2f}" for v in num["Ret_COM"].values()) if "Ret_COM" in num else ""))
    if "contrast_same_rho" in num:
        out("      same-rho split arm: contrast " + "  ".join(f"{v:+.3f}" for v in num["contrast_same_rho"].values())
            + " | Ret " + "  ".join(f"{v:.2f}" for v in num["Ret_SPL_same_rho"].values()))
    out("      per-layout codes (descriptive): " + "  ".join(f"{n} {c}" for n, c in o["per_layout_codes_descriptive"].items()))
    out(f"      verdict row {o['verdict']['row']}: {o['verdict']['code']}: {o['verdict']['text']}"
        + "".join(f" [{f}]" for f in o["verdict"].get("flags", [])))


def print_table(R, cs, P, out=None):
    out = out or log
    for n, a in cs:
        if (n, a) in R:
            r = R[(n, a)]
            pt = P[(n, a)].get("pert")
            out(f"  {n:10s} {a:9s} u(p|r) {P[(n, a)]['u_given_r']:.4f}  M {r['M']:3d}  B {r['B']:.3f}  "
                f"G {r['G']:+.3f} (se {r['G_se']:.3f})  " + (f"Ret {r['Ret']:+.2f}" if "Ret" in r else "Ret     -")
                + f"  G_AA {r['G_AA']:+.3f}  G_ins {r['G_ins']:+.3f}"
                + (f"  G_noise {r['G_noise']:+.3f}" if "G_noise" in r else "")
                + (f"  pert of the pair from rho1 {pt['rho1']['pair']:.4f}" if pt else "")
                + (f" from REF {pt['REF']['pair']:.4f}" if pt and "REF" in pt else ""))
        elif zero_only(a):
            out(f"  {n:10s} {a:9s} u(p|r) {P[(n, a)]['u_given_r']:.4f}  M {P[(n, a)]['M']:3d}  B {P[(n, a)]['B']:.3f}  "
                f"(zero field only)  pert of the pair from rho1 {P[(n, a)]['pert']['rho1']['pair']:.4f}")


# ---------------------------------------------------------------- pilot (scratch only)
def pilot(workers):
    """Calibration on the pilot layout and pilot seeds.  Nothing of this enters the test."""
    if not SCRATCH or FAKE:
        raise SystemExit("--pilot runs in scratch mode only (set COMDIFF_OUT), without COMDIFF_FAKE")
    from itertools import combinations
    OUT.mkdir(parents=True, exist_ok=True)
    check_layouts()
    js = jobs_of(("zero", "single"), PILOT_CELLS, PILOT_SEEDS)
    run_jobs(js, workers, "pilot")
    sc = score_all(js, workers)
    P = {k: cell_stage1(sc, *k, seeds=PILOT_SEEDS) for k in PILOT_CELLS}
    R = gain_table(sc, PILOT_CELLS, PILOT_SEEDS, P)
    add_noise(R, PILOT_CELLS, PILOT_SEEDS, workers)
    print_table(R, PILOT_CELLS, P)
    for k in PILOT_CELLS:
        if "pert" in P[k]:
            log(f"  {k[1]:9s} pair difference {P[k]['pair_diff']:.4f}  " + "  ".join(
                f"pert from {ref}: p {v['p']:.3f} r {v['r']:.3f} pair {v['pair']:.3f} all {v['all']:.3f} zz {v['zz']:.3f} "
                f"sites {' '.join(f'{y:.3f}' for y in v['sites'])}" for ref, v in P[k]["pert"].items()))
    res = dict(cells=[dict(r, **P[k]) for k, r in R.items()], zero_only_cells=[P[k] for k in PILOT_CELLS if zero_only(k[1])],
               manipulation={}, blocks={})
    g1 = np.array(R[(PILOT, "rho1")]["G_per_seed"])
    sets = [list(c) for c in combinations(range(len(PILOT_SEEDS)), 4)]
    for x in RHOS:
        units = [manipulation(P, PILOT, x, o) for o in ORIENT]
        res["manipulation"][f"{x:g}"] = units
        for q in units:
            a = spl(q["orient"], MATCH[x])
            ps = {ref: np.array(P[(PILOT, f"DIFF{x:g}")]["pert_pair_per_seed"][ref]) / np.array(P[(PILOT, a)]["pert_pair_per_seed"][ref])
                  for ref in ("rho1", "REF")}
            log(f"  DIFF{x:g} against {a}: pair perturbation ratio from rho1 {q['ratio']['rho1']:.3f} (per seed "
                f"{ps['rho1'].min():.3f}..{ps['rho1'].max():.3f}), from REF {q['ratio']['REF']:.3f} (per seed "
                f"{ps['REF'].min():.3f}..{ps['REF'].max():.3f}); p, r separately from rho1 "
                f"{q['ratio_p_r']['rho1'][0]:.3f}, {q['ratio_p_r']['rho1'][1]:.3f}; same-rho split arm: "
                f"{q['ratio_same_rho']['rho1']:.3f} / {q['ratio_same_rho']['REF']:.3f}; upper {q['upper']} lower {q['lower']}")
            gd = np.array(R[(PILOT, f"DIFF{x:g}")]["G_per_seed"])
            for arm in (a, spl(q["orient"], x)):
                gsp = np.array(R[(PILOT, arm)]["G_per_seed"])
                d = gsp - gd
                c4 = [d[i].mean() for i in sets]
                r4 = [gsp[i].mean() / g1[i].mean() for i in sets]
                log(f"      {arm:9s} minus DIFF{x:g}: contrast {d.mean():+.3f} (per seed {d.min():+.3f}..{d.max():+.3f}, sd "
                    f"{d.std(ddof=1):.3f}; 4-seed subsets {min(c4):+.3f}..{max(c4):+.3f})  Ret {gsp.mean() / g1.mean():.3f} "
                    f"(4-seed subsets {min(r4):.3f}..{max(r4):.3f})")
        m1 = dict(m1_grades(units), units=units)
        o = cd_block(R, "pilot", [PILOT], x, m1, "pass")
        res["blocks"][f"{x:g}"] = o
        log_block(f"pilot DIFF{x:g} against SPL{MATCH[x]:g}", o)
    (OUT / "pilot.json").write_text(json.dumps(jsonable(res), indent=1, default=float))
    secs = [float(np.load(FEAT / fname(*j))["secs"]) for j in js]
    log(f"pilot: {len(js)} jobs, {np.mean(secs):.1f} s per job; wrote {OUT / 'pilot.json'}")


# ---------------------------------------------------------------- self-test and listing
def selftest():
    r = np.random.default_rng(1000)
    # 0. layouts, cells, jobs
    check_layouts()
    j1, j2 = jobs_of(("zero",)), jobs_of(("single",))
    assert len(CELLS) == 69 and (len(j1), len(j2)) == (276, 220), (len(CELLS), len(j1), len(j2))
    assert all(LAY[a[0]]["n"] <= LAY[b[0]]["n"] for a, b in zip(j1, j1[1:]))
    assert [j[1] for j in j1 if j[0] == "H15"][::4] == _ARM11 and not any(zero_only(j[1]) for j in j2)
    assert all(abs((1 - MATCH[x]) - 2 * (1 - x)) < 1e-12 for x in RHOS)
    assert len(jobs_of(("zero", "single"), PILOT_CELLS, PILOT_SEEDS)) == 240
    assert all(u[0] == "H15" and u[2] == "single" and u[1] not in ("rho1", "DIFF0.99", "SPLa0.98", "SPLb0.98")
               for _, unit in drop_units() for u in unit)
    print(f"layout checks passed: {len(CD_LAYOUTS)} common/differential layouts, {len(REP_POS)} POS and "
          f"{len(REP_NEG)} NEG replication layouts; {len(CELLS)} cells, {len(j1)} + {len(j2)} jobs; pilot layout and "
          f"seeds disjoint from the test")
    # 1. streams
    for name in CD_LAYOUTS + [PILOT]:
        L = LAY[name]
        A = ii.common(1000)
        at = {j: k for k, j in enumerate(L["sites"])}
        pl, pu, rl, ru = (at[L["p"] - 1], at[L["p"] + 1], at[L["r"] - 1], at[L["r"] + 1])
        rest = [k for k in range(5) if k not in (pl, pu, rl, ru)]
        assert len({pl, pu, rl, ru}) == 4 and len(rest) == 1
        U1 = inputs(name, "rho1", 1000)[0]
        assert np.array_equal(U1, np.repeat(A[:, None], 5, axis=1))
        for x in (0.99, 0.98, 0.9, 0.8):
            U = {}
            for k in KINDS:
                U[k], S, lab = inputs(name, f"{k}{x:g}", 1000)
                assert lab == ["A", "v1", "v2"] and np.array_equal(S[:, 0], A)
                assert np.array_equal(S[:, 1:], flank_streams(1000, x)[1])
            m1, m2 = (np.sqrt(x) * A[:, None] + np.sqrt(1 - x) * S[:, 1:]).T
            want = dict(COM={pl: m1, pu: m1, rl: m1, ru: m1}, DIFF={pl: m1, pu: m1, rl: m2, ru: m2},
                        SPLa={pl: m1, pu: m2, rl: m1, ru: m2}, SPLb={pl: m1, pu: m2, rl: m2, ru: m1},
                        REF={k: m1 for k in range(5)})
            for k in KINDS:
                assert all(np.array_equal(U[k][:, c], want[k].get(c, A)) for c in range(5)), (name, k, x)
            for k in ("DIFF", "SPLa", "SPLb"):     # the same streams on the same number of inputs
                assert sorted(U[k].sum(0).tolist()) == sorted(U["DIFF"].sum(0).tolist())
                assert sum(np.array_equal(U[k][:, c], m1) for c in range(5)) == 2
                assert sum(np.array_equal(U[k][:, c], m2) for c in range(5)) == 2
            for k in ("SPLa", "SPLb"):             # p and r each receive both streams; in DIFF each receives one
                assert not np.array_equal(U[k][:, pl], U[k][:, pu]) and not np.array_equal(U[k][:, rl], U[k][:, ru])
            assert np.array_equal(U["DIFF"][:, pl], U["DIFF"][:, pu]) and np.array_equal(U["DIFF"][:, rl], U["DIFF"][:, ru])
            cc = np.corrcoef(np.c_[A, m1, m2].T)
            assert abs(cc[0, 1] - np.sqrt(x)) < 0.02 and abs(cc[0, 2] - np.sqrt(x)) < 0.02 and abs(cc[1, 2] - x) < 0.03
            assert abs(m1.var() - 1 / 3) < 0.03 and abs(m2.var() - 1 / 3) < 0.03
        for k in KINDS:                            # rho = 1 through inputs() is the single-input matrix, exactly
            assert np.array_equal(inputs(name, f"{k}1", 1000)[0], U1), (name, k)
    assert abs(np.corrcoef(flank_streams(1000, 0.5)[1].T)[0, 1]) < 0.06
    Up, Sp, lp = inputs("N9_02356", "POS", 4)
    assert lp == ["A", "B"] and np.array_equal(Sp[:, 0], ii.common(4)) and np.array_equal(Up[:, 4], Sp[:, 1])
    assert all(np.array_equal(inputs(n, a, 5)[0], ii.inputs(n, a, 5)[0]) for n in REP_POS for a in ("POS", "NEG"))
    print("stream checks passed: DIFF, SPLa and SPLb use the same streams on the same number of inputs and differ "
          "only in their assignment to the flanks; equal marginals and correlation with A; rho=1 through inputs() "
          "gives the single-input matrix exactly in every arm")
    # 2. estimator: equal to capacities() of n11_replica2
    d = np.load(rs_file("N9_0135", "single", 0))
    ref = m.capacities(d["F"], d["u"], 1)["xfit"]["IPC2"]
    one = ii.score(d["F"], d["u"][:, None], ["A"], 0)
    S3 = np.c_[d["u"], flank_streams(0, 0.9)[1]]
    three = ii.score(d["F"], S3, ["A", "v1", "v2"], 0)
    assert abs(one["tot"] - ref) < 1e-10 and one["M"] == 36 and abs(three["comp"]["AA"] - ref) < 1e-10
    assert three["M"] == 300 and set(three["comp"]) == {"AA", "Av", "vs", "vx"}
    Y, comp = ii.targets(S3, ["A", "v1", "v2"])
    assert {k: comp.count(k) for k in set(comp)} == dict(AA=36, Av=128, vs=72, vx=64)
    pick = [3, 100, 250]
    Fs = np.concatenate([Y[:, pick] + 0.05 * r.normal(size=(T, 3)), r.normal(size=(T, 20))], 1)
    cp = ii.caps(Fs, Y)
    assert cp[pick].min() > 0.95 and np.delete(cp, pick).max() < 0.05
    print(f"estimator checks passed: equals capacities() of n11_replica2 on one source (diff {abs(one['tot'] - ref):.1e}) "
          f"and on the stream-A component of the 300-target set (diff {abs(three['comp']['AA'] - ref):.1e}); "
          f"targets of unused sources sum to {three['tot'] - three['comp']['AA']:.3f} on rho=1 features")
    # 3. perturbation measure on synthetic numbers
    n = 5
    F1 = r.normal(size=(600, 4 * n - 1))
    F2 = F1.copy()
    F2[:, mp.cols(n, 2)] += 0.1 * r.normal(size=(600, 3))
    assert abs(perturbation(F2, F1, n, [2]) - 0.1) < 0.01 and perturbation(F2, F1, n, [3]) == 0.0
    assert abs(perturbation(F2, F1, n) - 0.1 * np.sqrt(3 / 19)) < 0.005
    pf = pert_profile(F2, F1, dict(n=n, p=2, r=3))
    assert abs(pf["pair"] - 0.1 / np.sqrt(2)) < 0.01 and pf["zz"] == 0.0 and pf["r"] == 0.0 and len(pf["sites"]) == n
    assert pf["p"] == pf["sites"][2] == perturbation(F2, F1, n, [2])
    # 4. per-site inputs against an independent dense density-matrix simulation (30 steps, throwaway seed)
    L = LAY[PILOT]
    for arm, cond, alt in (("SPLa0.98", "single", "SPLb0.98"), ("SPLb0.8", "single", "DIFF0.8"),
                           ("DIFF0.9", "single", "SPLa0.9"), ("COM0.99", "zero", "DIFF0.99")):
        U = inputs(PILOT, arm, 1001)[0][:30]
        other = inputs(PILOT, alt, 1001)[0][:30]
        h = fields(PILOT, cond)
        a = simulate(PILOT, cond, U)
        err = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], h, U)).max())
        swapped = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], h, other)).max())
        same_in = float(np.abs(a - rs._dense_features(L["n"], L["sites"], h, ii.common(1001)[:30])).max())
        wrong = float(np.abs(a - ii.dense_features_persite(L["n"], L["sites"], {L["r"]: LAM}, U)).max())
        print(f"per-site inputs vs density matrix  {PILOT} {arm:8s} {cond:6s}: max|diff| = {err:.2e}  "
              f"(inputs of {alt} {swapped:.1e}, identical inputs {same_in:.1e}, field on r {wrong:.1e})")
        assert err < 1e-9 and min(swapped, same_in, wrong) > 1e-4
    # 5. rho = 1 through inputs() of every arm reproduces existing feature files bit for bit (full length).
    #    At rho = 1 every mixed stream is A itself, so this shows that the arm code assembles the input matrix
    #    correctly and that the simulation is deterministic; it does not test the arms at rho < 1 (step 4 does).
    for name, cond, seed, kind in (("N9_02356", "zero", 4, "COM"), ("N9_02356", "single", 4, "DIFF"),
                                   ("N9X_02368", "single", 5, "SPLa"), ("N9X_01368", "zero", 6, "SPLb"),
                                   ("N9X_01368", "single", 7, "REF")):
        U, S, lab = inputs(name, f"{kind}1", seed)
        d = np.load(rs_file(name, cond, seed))
        F = simulate(name, cond, U)
        print(f"rho=1 through the {kind:4s} arm reproduces {rs_file(name, cond, seed).name}: bit-for-bit "
              f"{np.array_equal(F, d['F'])}, max|diff| = {np.abs(F - d['F']).max():.1e}")
        assert np.array_equal(F, d["F"]) and np.array_equal(d["u"], S[:, 0])
    for arg in (("zero", 1, "SPLa"), ("single", 2, "DIFF"), ("single", 3, "SPLb")):
        _, err, eq = p0_prefix(arg)
        print(f"existing H15 file {str(ii.old_path('H15', arg[0], arg[1])):58s} {PREFIX_STEPS}-step prefix through "
              f"the {arg[2]} arm at rho=1: max|diff| = {err:.1e}")
        assert err <= P0_PREFIX_TOL and eq
    # 6. grading, manipulation check, decision tables, budget rule on synthetic numbers
    assert grade([1] * 3, allow=False) == "pass" and grade([1, 1, 0], allow=False) == "fail"
    assert grade([1] * 6, allow=False) == "pass" and grade([1] * 5 + [0], allow=False) == "fail"
    assert grade([1] * 24) == "pass" and grade([1] * 23 + [0]) == "pass but one" and grade([1] * 22 + [0, 0]) == "fail"
    assert grade([1, 1, 1, 0]) == "fail" and grade([1] * 5 + [0]) == "pass but one" and grade([1] * 4 + [0]) == "fail"
    base = dict(P0="pass", V0="pass", M1U="pass", M1L="pass", C1="pass", C2="pass", F1="fail")
    v = lambda **k: cd_verdict(dict(base, **k))["code"]  # noqa: E731
    fr = dict(C1="fail", C2="fail", F1="pass")
    assert v() == "PAIR_SPECIFIC" and v(P0="fail") == "INVALID" and v(V0="fail") == "NO_REFERENCE_GAIN"
    assert v(P0="fail", V0="fail", M1U="fail") == "INVALID" and v(M1U="fail") == "MANIPULATION_FAILED"
    assert v(M1L="fail") == "PAIR_SPECIFIC"                       # the split arm was the larger perturbation
    assert v(**fr) == "FRAGILE_GENERIC" and v(M1U="fail", **fr) == "FRAGILE_GENERIC"
    assert v(M1L="fail", **fr) == "MANIPULATION_FAILED" and v(M1U="fail", M1L="fail") == "MANIPULATION_FAILED"
    assert v(M1L="fail", C2="fail") == "MANIPULATION_FAILED" and v(M1U="fail", C1="fail", C2="fail") == "MANIPULATION_FAILED"
    assert v(C2="fail") == "DIFFERENTIAL_WORSE" and v(C1="fail") == "NO_CONTRAST" and v(C1="fail", C2="fail") == "PARTIAL"
    assert [cd_verdict(dict(base, **k))["row"] for k in (dict(P0="fail"), dict(V0="fail"), {}, fr, dict(M1U="fail"),
            dict(C2="fail"), dict(C1="fail"), dict(C1="fail", C2="fail"))] == [1, 2, 3, 4, 5, 6, 7, 8]
    rb = dict(P0="pass", RB1="pass", RB2="pass", RB3="pass")
    w = lambda **k: rep_verdict(dict(rb, **k))["code"]  # noqa: E731
    assert w() == "R_BLOCK_CONFIRMED" and w(P0="fail") == "R_INVALID" and w(RB2="fail") == "R_SENSITIVITY_NOT_MET"
    assert w(RB1="fail") == "R_NOT_ATTRIBUTED" and w(RB3="fail") == "R_NOT_ATTRIBUTED"
    assert w(RB2="fail", RB3="fail") == "R_SENSITIVITY_NOT_MET"
    names = CD9
    mk = lambda g: dict(G=g, G_per_seed=[g] * 4)  # noqa: E731
    x = RHO_PRIMARY
    sa, sb, dd = spl("a", MATCH[x]), spl("b", MATCH[x]), f"DIFF{x:g}"
    R = {(n, "rho1"): mk(0.8) for n in names}
    R.update({(n, a): mk(0.5) for n in names for a in (sa, sb)})
    R.update({(n, dd): mk(0.1) for n in names})
    cl, num = cd_claims(R, names, x)
    assert cl == dict(V0="pass", C1="pass", C2="pass", F1="fail", S1="pass") and num["S1_units"] == 24
    assert len(num["contrast"]) == 6 and "Ret_COM" not in num and "C1i" not in cl
    R[(names[0], sb)] = mk(0.1 + D_MIN[x] - 0.01)
    assert cd_claims(R, names, x)[0]["C1"] == "fail"                 # six units: one failure fails the claim
    R[(names[0], sb)] = mk(0.8 * SPL_RET_MIN[x] - 0.01)
    assert cd_claims(R, names, x)[0]["C2"] == "fail"
    R[(names[0], sb)] = dict(G=0.5, G_per_seed=[0.5, 0.5, 0.5, 0.05])
    assert cd_claims(R, names, x)[0]["S1"] == "pass but one" and cd_claims(R, names, x, allow_s1=False)[0]["S1"] == "fail"
    R.update({(n, a): mk(0.12) for n in names for a in (sa, sb)})
    R.update({(n, dd): mk(0.10) for n in names})
    cl = cd_claims(R, names, x)[0]
    assert (cl["C1"], cl["C2"], cl["F1"]) == ("fail", "fail", "pass")
    R.update({(n, spl(o, x)): mk(0.6) for n in names for o in ORIENT})
    R.update({(n, f"COM{x:g}"): mk(0.7) for n in names})
    cl, num = cd_claims(R, names, x)
    assert (cl["C1i"], cl["C2i"]) == ("pass", "pass") and abs(num["Ret_COM"][names[0]] - 0.875) < 1e-12
    R[(names[1], "rho1")] = mk(GAIN_MIN - 0.01)
    assert cd_claims(R, names, x)[0]["V0"] == "fail"
    R = {(n, "rho1"): mk(0.7) for n in REP_NEG}
    R.update({(n, "POS"): mk(0.4) for n in REP_POS})
    R.update({(n, "NEG"): mk(0.01) for n in REP_NEG})
    assert set(rep_claims(R)[0].values()) == {"pass"}
    R[("N9X_02368", "POS")] = mk(0.20)                               # Ret 0.286 < 0.30
    cl = rep_claims(R)[0]
    assert (cl["RB1"], cl["RB2"], cl["RB3"]) == ("pass", "fail", "fail")
    pt = lambda a, b: dict(rho1=dict(pair=a, p=a, r=a), REF=dict(pair=b, p=b, r=b))  # noqa: E731
    C = {}
    for n in CD_LAYOUTS:
        for xx in SPLIT_RHOS[LAY[n]["n"]]:
            C[(n, f"DIFF{xx:g}")] = dict(pert=pt(0.10 * (1 + M_TOL - 0.01), 0.10 * (1 - M_TOL + 0.01)),
                                         u_given_r=0.01 + U_DIFF_MIN[xx])
            for o in ORIENT:
                C[(n, spl(o, MATCH[xx]))] = dict(pert=pt(0.10, 0.10), u_given_r=0.01)
                C[(n, spl(o, xx))] = dict(pert=pt(0.07, 0.07), u_given_r=0.01)
    C.update({(n, "POS"): dict(u=0.02) for n in REP_POS})
    C.update({(n, "NEG"): dict(u=0.8) for n in REP_NEG})
    s1 = stage1_claims(C)
    assert set(s1["N9"]) == {f"{k}@{xx:g}" for k in ("M1", "D1", "D2") for xx in RHOS} and set(s1["N11"]) == {
        "M1@0.99", "D1@0.99", "D2@0.99"}
    assert all(s1[t][k] == "pass" for t in ("N9", "N11") for k in s1[t] if k[0] == "D"), s1
    assert all(s1[t][k][g] == "pass" for t in ("N9", "N11") for k in s1[t] if k[0] == "M" for g in ("grade", "upper", "lower"))
    assert len(s1["N9"]["M1@0.99"]["units"]) == 6 and len(s1["N11"]["M1@0.99"]["units"]) == 2 and s1["REP"]["RI6"] == "pass"
    C[("N9X_01368", "DIFF0.99")]["pert"]["REF"]["pair"] = 0.10 * (1 + M_TOL + 0.01)   # one reference is enough to fail
    s1 = stage1_claims(C)
    g = s1["N9"]["M1@0.99"]
    assert (g["grade"], g["upper"], g["lower"]) == ("fail", "fail", "pass") and s1["N9"]["M1@0.9"]["grade"] == "pass"
    assert s1["N11"]["M1@0.99"]["grade"] == "pass"
    assert m1_grades([u for u in g["units"] if u["layout"] == "N9_02356"])["grade"] == "pass"
    C[("N9X_01368", "DIFF0.99")]["pert"]["REF"]["pair"] = 0.10 * (1 - M_TOL - 0.01)
    g = stage1_claims(C)["N9"]["M1@0.99"]
    assert (g["grade"], g["upper"], g["lower"]) == ("fail", "pass", "fail")
    js, dropped, proj = apply_budget(j2, EST, CONTENTION * est_secs(j1) / PLAN_WORKERS)
    assert not dropped and len(js) == 220 and proj < BUDGET_S
    for f, k in ((1.45, 1), (1.6, 2)):
        slow = {key: f * t for key, t in EST.items()}
        js, dropped, proj = apply_budget(j2, slow, CONTENTION * est_secs(j1, slow) / PLAN_WORKERS)
        assert dropped == [u[0] for u in drop_units()[:k]] and len(js) == 220 - 8 * k and proj <= BUDGET_S, (f, dropped)
        gone = [u for _, unit in drop_units()[:k] for u in unit]
        assert all((j in js) == (j[:3] not in gone) for j in j2)
    assert jsonable(dict(a={0.99: np.float64(1.0)})) == {"a": {"0.99": 1.0}}
    assert sorted(hashed_files())[-1].startswith("src/") and PREREG in hashed_files() and len(hashed_files()) >= 15
    print("perturbation-measure, grading, manipulation-check, decision-table, budget-rule and hashed-file checks passed")
    print("selftest passed")


def list_design():
    check_layouts()
    print("layout       N  inputs        p  r  flanks of p / r   arms")
    for name in CD_LAYOUTS + ["N9X_0257", PILOT]:
        L = LAY[name]
        arms = [a for n, a in (CELLS if name != PILOT else PILOT_CELLS) if n == name]
        print(f"{name:10s} {L['n']:3d}  {'-'.join(map(str, L['sites'])):12s} {L['p']:2d} {L['r']:2d}  "
              f"{L['p'] - 1},{L['p'] + 1} / {L['r'] - 1},{L['r'] + 1}        " + " ".join(arms)
              + ("   (pilot only)" if name == PILOT else ""))
    print("REF arms are run at zero field only")
    for name in CD_LAYOUTS:
        L = LAY[name]
        for kind in KINDS:
            U, S, lab = inputs(name, f"{kind}0.9", 1000)
            mix = flank_streams(1000, 0.9)[2]
            tag = ["A" if np.array_equal(U[:, k], S[:, 0]) else "mix1" if np.array_equal(U[:, k], mix[:, 0]) else "mix2"
                   for k in range(L["K"])]
            print(f"  {name:10s} {kind:4s}: " + " ".join(f"{j}:{t}" for j, t in zip(L["sites"], tag)))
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
