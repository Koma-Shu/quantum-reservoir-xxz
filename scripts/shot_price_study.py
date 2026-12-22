"""Shot price of symmetry breaking: exact capacities, unlocking formula, SLD bound, trained readout.

Every (stage, N, layout, seed, kind, T) combination is one JSON file in the output directory; existing
files are skipped, so an interrupted study can be restarted with the same command.  Simulated features
and noise covariances are cached in OUT/cache.

S is the number of shots per setting per time step (three settings: X, Y, Z bases), so 3 S copies are
used per time step.  N >= 9 is reserved for the confirmatory run and needs --confirmatory.

Examples:
    python scripts/shot_price_study.py OUT --stage grid --n-sites 7 --layout 1,3,5 --seeds 0,1
    python scripts/shot_price_study.py OUT --stage sld --n-sites 5 --layout 1,3
    python scripts/shot_price_study.py OUT --stage trained --n-sites 7 --layout 1,3,5
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from qrc_xxz import shot_price as sp

DEGREES = (1, 2, 3)
X_GRID = (0.1, 1.0, 10.0, 1e2, 1e3, 1e4)


def reservoir(a, enc, kind, lam, keep=False):
    h = np.zeros(a.n_sites) if lam == 0 else sp.field_pattern(a.n_sites, kind, lam, a.field_site)
    return sp.ShotReservoir(n_sites=a.n_sites, Delta=a.Delta, tau=a.tau, theta=a.theta, encoded_sites=enc,
                            fields=h, keep_states=keep, memoryless=a.memoryless)


def inputs(a, enc, seed, T=None):
    """Broadcast scalar input; for the memoryless map one independent coordinate per mirror orbit."""
    rng = np.random.default_rng([seed, 20261222])
    T = (a.T if T is None else T) + a.washout
    if not a.memoryless:
        return rng.uniform(-1, 1, T), None
    orbits = sorted({min(s, a.n_sites - 1 - s) for s in enc})
    X = rng.uniform(-1, 1, (T, len(orbits)))
    return X[:, [orbits.index(min(s, a.n_sites - 1 - s)) for s in enc]], X


def target_sets(a, u, X):
    if a.memoryless:
        return {d: sp.product_targets(X[a.washout:], d) for d in DEGREES}
    return {d: sp.delay_targets(u, d, washout=a.washout) for d in DEGREES}


def tag(a, enc, seed):
    return f"N{a.n_sites}_{'-'.join(map(str, enc))}_s{seed}_T{a.T}_f{a.field_site}" + ("_memoryless" if a.memoryless else "")


def simulate(a, enc, seed, kind, lam):
    """Cached (features, Vbar, seconds)."""
    name = "zero" if lam == 0 else f"{kind.replace(':', '_').replace(',', '_')}_{lam:+g}"
    path = a.out / "cache" / f"{tag(a, enc, seed)}_{name}.npz"
    # physical parameters that are not part of the file name; a cache made with other values must not be reused
    params = np.array([a.Delta, a.tau, a.theta, a.washout], dtype=float)
    if path.exists():
        z = np.load(path)
        if "params" in z.files and not np.array_equal(z["params"], params):
            raise SystemExit(f"{path} was made with other Delta/tau/theta/washout; use a new output directory")
        return z["F"], z["V"], float(z["sec"])
    u, _ = inputs(a, enc, seed)
    t0 = time.time()
    r = reservoir(a, enc, kind, lam).simulate(u, washout=a.washout)
    sec = time.time() - t0
    V = r.mean_covariance()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, F=r.F, V=V, sec=sec, params=params)
    tmp.replace(path)
    return r.F, V, sec


def shot_cells(a, lam):
    cells = [("S", S) for S in a.shots]
    cells += [("x", x / lam ** 2) for x in X_GRID if x / lam ** 2 >= 1]
    return cells


def stage_grid(a, enc, seed, kind):
    u, X = inputs(a, enc, seed)
    Y = target_sets(a, u, X)
    Ysur = target_sets(a, *inputs(a, enc, seed + 10_000))           # independent inputs: pure bias
    F0, V0, sec = simulate(a, enc, seed, kind, 0.0)
    h = a.h
    Fp, Vp, _ = simulate(a, enc, seed, kind, h)
    Fm, Vm, _ = simulate(a, enc, seed, kind, -h)
    F1, V1 = (Fp - Fm) / (2 * h), (Vp - Vm) / (2 * h)
    F2, V2 = (Fp + Fm - 2 * F0) / h ** 2, (Vp + Vm - 2 * V0) / h ** 2
    Qe, Qo = sp.mirror_bases(a.n_sites)
    th = sp.CorrectedFormula(F0, F1, F2, V0, V1, V2, Qe, Qo)
    G0 = sp.gram(F0)
    c0 = {d: sp.block_covariances(F0, y) for d, y in Y.items()}
    s0 = {d: sp.block_covariances(F0, y) for d, y in Ysur.items()}
    cth = {d: th.covariances(y) for d, y in Y.items()}
    cco = {d: th.corrected_covariances(y) for d, y in Y.items()}
    f1e, f1o = sp.centred(F1) @ Qe, sp.centred(F1) @ Qo
    ev = np.linalg.eigvalsh(G0)
    meta = dict(rank0=int(np.sum(ev > 1e-12 * ev.max())), odd0=float(np.abs(F0 @ Qo).max()), noise_cross0=th.noise_cross,
                f1_even_rms=float(np.sqrt(np.mean(f1e ** 2))), f1_odd_rms=float(np.sqrt(np.mean(f1o ** 2))),
                sigma0_large_S=np.linalg.eigvalsh(th.schur(1e8)[0]).tolist(), sec_per_sim=sec)
    rows = []
    lams = list(a.lams) + ([-l for l in a.lams] if kind == "single" and a.both_signs else [])
    for lam in lams:
        F, V, _ = simulate(a, enc, seed, kind, lam)
        G = sp.gram(F)
        c = {d: sp.block_covariances(F, y) for d, y in Y.items()}
        s = {d: sp.block_covariances(F, y) for d, y in Ysur.items()}
        Flr, Vlr = F0 + lam * F1, V0 + lam * V1 + lam ** 2 / 2 * V2
        Glr = sp.gram(Flr)
        clr = {d: sp.block_covariances(Flr, y) for d, y in Y.items()}
        for grid, S in shot_cells(a, abs(lam)):
            M0, M = sp.resolvent(G0, V0, S), sp.resolvent(G, V, S)
            Mlr = sp.resolvent(Glr, Vlr, S)
            t0, t1 = sp.total_capacity(G0, V0, S), sp.total_capacity(G, V, S)
            Ge, Ve = Qe.T @ G @ Qe, Qe.T @ V @ Qe
            row = dict(lam=lam, S=S, x=S * lam ** 2, grid=grid, total0=t0, total=t1, exact=t1 - t0,
                       exact_over_even_block=t1 - sp.total_capacity(Ge, Ve, S),
                       formula=th.total_gain(lam, S), naive=th.naive_total(lam, S),
                       corrected=th.corrected_total(lam, S), corrected_noise=th.corrected_total(lam, S, False),
                       lr=sp.total_capacity(Glr, Vlr, S) - t0)
            Mf, Mn = th.gain_form(lam, S), th.naive_form(lam, S)
            Mc = th.corrected_form(lam, S)
            for d in DEGREES:
                b, e = sp.quad_capacity(M0, c0[d]), sp.quad_capacity(M, c[d])
                f, n = sp.quad_capacity(Mf, cth[d]), sp.quad_capacity(Mn, cth[d])
                l = sp.quad_capacity(Mlr, clr[d])
                bs, es = sp.quad_capacity(M0, s0[d]), sp.quad_capacity(M, s[d])
                row[f"d{d}"] = dict(base=b, exact=[e[0] - b[0], e[1] - b[1]], formula=f, naive=n,
                                    corrected=sp.quad_capacity(Mc, cco[d]),
                                    lr=[l[0] - b[0], l[1] - b[1]],
                                    surrogate_base=bs, surrogate_gain=[es[0] - bs[0], es[1] - bs[1]])
            rows.append(row)
    return dict(meta=meta, rows=rows)


def stage_esp(a, enc, seed, kind):
    u, _ = inputs(a, enc, seed)
    u = u[:501]
    out = {}
    for lam in (0.0, 0.3):
        h = np.zeros(a.n_sites) if lam == 0 else sp.field_pattern(a.n_sites, kind, lam, a.field_site)
        out[str(lam)] = sp.echo_state_distance(dict(n_sites=a.n_sites, Delta=a.Delta, tau=a.tau, theta=a.theta,
                                                    encoded_sites=enc, fields=h), u, (0, 50, 100, 300, 500))
    return out


def stage_sld(a, enc, seed, kind):
    """Bounds at rho_bar on the same histories as the exact capacities (needs all states in memory)."""
    u, _ = inputs(a, enc, seed)
    perm = sp.mirror_permutation(a.n_sites)
    Qe, Qo = sp.mirror_bases(a.n_sites)
    T = a.T

    def states(lam):
        r = reservoir(a, enc, kind, lam, keep=True).simulate(u, washout=a.washout)
        return r, sum(sp.density(A) for A in r.A) / T

    def even(M):
        return M - sp.odd_part(M, perm)

    t0 = time.time()
    r0, bar0 = states(0.0)
    met0 = sp.SLDMetric(bar0)
    k0 = sp.kernel_spectrum(sp.state_vectors(met0, (sp.density(A) - bar0 for A in r0.A)))
    rp, bp = states(a.h)
    rm, bm = states(-a.h)
    dbar = (bp - bm) / (2 * a.h)
    dot = lambda: ((sp.density(p) - sp.density(m)) / (2 * a.h) - dbar for p, m in zip(rp.A, rm.A))
    kdot = sp.kernel_spectrum(sp.state_vectors(met0, (sp.odd_part(D, perm) for D in dot())))
    th = sp.UnlockingFormula(r0.F, (rp.F - rm.F) / (2 * a.h), r0.mean_covariance(), Qe, Qo)
    del rp, rm
    G0, V0 = sp.gram(r0.F), r0.mean_covariance()
    rows = []
    meta = dict(chi2_zero=float(k0.sum()), chi2_dot_odd=float(kdot.sum()), kdot=kdot[::-1][:60].tolist(),
                kappa0=k0[::-1][:60].tolist(), min_p=float(met0.p.min()), dropped0=met0.dropped,
                traceA=float(np.trace(th.A)), trace_schur_large_S=float(np.trace(th.schur(1e8)[0])))
    for lam in a.lams:
        r, bar = states(lam)
        met = sp.SLDMetric(bar)
        k = sp.kernel_spectrum(sp.state_vectors(met, (sp.density(A) - bar for A in r.A)))
        # odd observables only: Var_rho_bar(A) >= Tr(rho_bar A^2)(1 - m) and Tr(rho_bar A^2) sees even(rho_bar)
        met_e = sp.SLDMetric(even(bar))
        m = met_e.norm2(sp.odd_part(bar, perm))
        ko = sp.kernel_spectrum(sp.state_vectors(met_e, (sp.odd_part(sp.density(A) - bar, perm) for A in r.A))) / (1 - m)
        G, V = sp.gram(r.F), r.mean_covariance()
        for S in a.shots:
            t = sp.total_capacity(G, V, S)
            z = sp.total_capacity(G0, V0, S)
            kl = 3 * S * lam ** 2 * kdot
            rows.append(dict(lam=lam, S=S, x=S * lam ** 2, total=t, total0=z, gain=t - z,
                             gain_over_even_block=t - sp.total_capacity(Qe.T @ G @ Qe, Qe.T @ V @ Qe, S),
                             odd_block=sp.total_capacity(Qo.T @ G @ Qo, Qo.T @ V @ Qo, S),
                             bound_total_linear=sp.linear_bound(k.sum(), S), bound_total_refined=sp.refined_bound(k, S),
                             bound_zero_refined=sp.refined_bound(k0, S), bound_zero_linear=sp.linear_bound(k0.sum(), S),
                             bound_odd_linear=sp.linear_bound(ko.sum(), S), bound_odd_refined=sp.refined_bound(ko, S),
                             bound_gain1_linear=float(kl.sum()), bound_gain1_refined=float(np.sum(kl / (1 + kl)))))
        meta[f"chi2_{lam:g}"] = float(k.sum())
        meta[f"kmax_{lam:g}"] = float(k.max())
        meta[f"odd_mean_{lam:g}"] = m
        meta[f"dropped_{lam:g}"] = met.dropped + met_e.dropped
    return dict(meta=meta, rows=rows, seconds=time.time() - t0)


def stage_bias(a, enc, seed, kind):
    """Dependence of in-sample and cross-fitted estimates on the number of histories."""
    u, _ = inputs(a, enc, seed)
    usur, _ = inputs(a, enc, seed + 10_000)
    lam = a.lams[0]
    r0, r1 = (reservoir(a, enc, kind, l).simulate(u, washout=a.washout) for l in (0.0, lam))
    rows, T = [], 1000
    Y = {d: sp.delay_targets(u, d, washout=a.washout) for d in DEGREES}
    Ys = {d: sp.delay_targets(usur, d, washout=a.washout) for d in DEGREES}
    while T <= a.T:
        n_seg = min(a.T // T, 8)
        for seg in range(n_seg):
            sl = slice(seg * T, (seg + 1) * T)
            sub = [sp.ShotRecord(a.n_sites, r.F[sl], r.P[sl]) for r in (r0, r1)]
            GV = [(sp.gram(r.F), r.mean_covariance()) for r in sub]
            for S in a.shots:
                tot = [sp.total_capacity(G, V, S) for G, V in GV]
                row = dict(T=T, seg=seg, S=S, lam=lam, total0=tot[0], total_gain=tot[1] - tot[0])
                for d in DEGREES:
                    for nm, YY in (("true", Y), ("surrogate", Ys)):
                        q = [sp.quad_capacity(sp.resolvent(G, V, S), sp.block_covariances(r.F, YY[d][sl])) for (G, V), r in zip(GV, sub)]
                        row[f"d{d}_{nm}"] = dict(base=q[0], gain=[q[1][0] - q[0][0], q[1][1] - q[0][1]])
                rows.append(row)
        T *= 4
    return dict(rows=rows)


def stage_trained(a, enc, seed, kind):
    """Multinomial shots, ridge readout, out-of-sample degree-2 capacity against the population value."""
    T = a.n_train + a.n_test
    u, _ = inputs(a, enc, seed, T)
    Y = sp.delay_targets(u, 2, washout=a.washout)
    ridges = np.logspace(-9, 1, 21)
    recs = {lam: reservoir(a, enc, kind, lam).simulate(u, washout=a.washout) for lam in (0.0, *a.lams)}
    pop = {}
    for lam, r in recs.items():
        G, V, cb = sp.gram(r.F), r.mean_covariance(), sp.block_covariances(r.F, Y)
        for S in a.shots:
            pop[lam, S] = sp.quad_capacity(sp.resolvent(G, V, S), cb)[1]
    rows = []
    for S in a.shots:
        for draw in range(a.draws):
            res = {}
            for i, (lam, r) in enumerate(recs.items()):
                X = r.sample(int(S), np.random.default_rng([seed, draw, int(S), i]))
                res[lam] = sp.trained_capacity(X, Y, a.n_train, a.n_train // 4, ridges)
            for lam in a.lams:
                rows.append(dict(S=S, lam=lam, draw=draw, pop0=pop[0.0, S], pop_gain=pop[lam, S] - pop[0.0, S],
                                 trained0=res[0.0]["sum"], trained_gain=res[lam]["sum"] - res[0.0]["sum"],
                                 clipped0=res[0.0]["sum_clipped"],
                                 clipped_gain=res[lam]["sum_clipped"] - res[0.0]["sum_clipped"]))
    return dict(rows=rows, n_train=a.n_train, n_test=a.n_test, ridges=ridges.tolist())


STAGES = dict(grid=stage_grid, esp=stage_esp, sld=stage_sld, bias=stage_bias, trained=stage_trained)


def main():
    fl = lambda s: tuple(float(x) for x in s.split(","))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--n-sites", type=int, required=True)
    ap.add_argument("--layout", action="append", required=True, help="mirror-symmetric input sites, e.g. 1,3,5")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--kinds", type=lambda s: s.split(";") if ":" in s else s.split(","), default=["opposite", "single"],
                    help="opposite,single,equal or 'custom:4=1,1=-0.5;custom:...'")
    ap.add_argument("--field-site", type=int, default=0)
    ap.add_argument("--lams", type=fl, default=(0.003, 0.01, 0.03, 0.1, 0.3))
    ap.add_argument("--shots", type=fl, default=tuple(10.0 ** k for k in range(2, 9)))
    ap.add_argument("--h", type=float, default=0.003, help="step of the central difference")
    ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--washout", type=int, default=300)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--memoryless", action="store_true")
    ap.add_argument("--both-signs", action="store_true", help="also run -lambda for the single field (P5)")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--confirmatory", action="store_true")
    a = ap.parse_args()
    if a.n_sites >= 9 and not a.confirmatory:
        ap.error("N >= 9 is reserved for the pre-registered confirmation (--confirmatory)")
    if a.memoryless and a.stage not in ("grid", "sld"):
        ap.error("--memoryless is available for the stages grid and sld")
    a.out.mkdir(parents=True, exist_ok=True)
    for lay in a.layout:
        enc = tuple(int(s) for s in lay.split(","))
        if a.stage in ("grid", "sld") and {a.n_sites - 1 - s for s in enc} != set(enc):
            ap.error(f"layout {enc} is not mirror symmetric")
        for seed in (int(s) for s in a.seeds.split(",")):
            for kind in a.kinds:
                extra = f"_ntr{a.n_train}" if a.stage == "trained" else ""
                path = a.out / f"{a.stage}_{tag(a, enc, seed)}{extra}_{kind.replace(':', '_').replace(',', '_')}.json"
                config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()
                          if k not in ("out", "layout", "seeds", "kinds")}
                config = json.loads(json.dumps(dict(config, layout=enc, seed=seed, kind=kind)))
                if path.exists():
                    if json.loads(path.read_text())["config"] != config:
                        raise SystemExit(f"{path} was made with another configuration; use a new output directory")
                    print("skip", path.name, flush=True)
                    continue
                t0 = time.time()
                res = STAGES[a.stage](a, enc, seed, kind)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(config=config, wall=time.time() - t0, result=res)))
                tmp.replace(path)
                print(f"{path.name} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
