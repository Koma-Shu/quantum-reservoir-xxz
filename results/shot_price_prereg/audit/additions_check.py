"""Feature-map task of the exploratory additions: criteria recomputed from the stored training files, and an
independent replication of one data seed (own simulation, own shots, own ridge, own first-order prediction).

Usage: python additions_check.py RESULTS_DIR OUT_JSON [replicate]
"""
import glob, json, sys
import numpy as np

res_dir, outp = sys.argv[1:3]
SHOTS = [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]
LAMS = [0.03, 0.1, 0.3, 1.0]
out = {}


def crossing(S, g, d):
    """First shot number at which g reaches d, linear interpolation in log S."""
    if g[0] >= d:
        return 0.0
    for i in range(1, len(S)):
        if g[i] >= d:
            return float(np.exp(np.log(S[i - 1]) + (d - g[i - 1]) / (g[i] - g[i - 1]) * np.log(S[i] / S[i - 1])))
    return None


for tau in ("3", "1"):
    runs = [json.load(open(p)) for p in sorted(glob.glob(f"{res_dir}/fmap_train_tau{tau}_seed*.json"))]
    pred = json.load(open(f"{res_dir}/fmap_predict_tau{tau}.json"))
    ver = json.load(open(f"{res_dir}/fmap_verdict_tau{tau}.json"))

    def tab(config, lam, key, nt=16000):
        a = np.full((len(runs), 3, 7), np.nan)
        for i, r in enumerate(runs):
            for q in r["rows"]:
                if q["config"] == config and q["lam"] == lam and q["n_train"] == nt:
                    a[i, q["draw"], SHOTS.index(q["S"])] = q[key]
        assert not np.isnan(a).any()
        return a

    def pcurve(ro, lam, key):
        z = sorted((r["S"], r[key]) for r in pred["rows"] if r["readout"] == ro and r["lam"] == lam and key in r)
        return np.array(z).T

    o = out[f"tau{tau}"] = dict(seeds=len(runs), draws=3, fits_L=int(tab("xz", 0.0, "r2").size))
    o["L_max_r2"] = float(tab("xz", 0.0, "r2").max())
    cells = []
    rng = np.random.default_rng(2024)
    for task, key, delta in (("regression", "r2", 0.05), ("classification", "acc", 0.02)):
        for ro in ("full", "xz"):
            for lam in LAMS:
                g = tab(ro, lam, key) - tab(ro, 0.0, key)
                gm = g.mean(axis=(0, 1))
                if task == "regression":
                    S, p = pcurve(ro, lam, "phi")
                else:
                    S, p = pcurve(ro, lam, "acc_first_order"); p = p - pcurve(ro, lam, "acc_base")[1]
                win = (S >= 1e2) & (S <= 1e5)
                s_pred_fine = crossing(S[win], p[win], delta)
                pg = np.array([p[np.argmin(np.abs(S - s))] for s in SHOTS])
                s_pred_grid = crossing(SHOTS, pg, delta)                     # prediction read on the coarse grid of the training
                s_tr = crossing(SHOTS, gm, delta)
                seedmeans = g.mean(axis=1)
                bs = []
                for _ in range(2000):
                    c = crossing(SHOTS, seedmeans[rng.integers(len(runs), size=len(runs))].mean(axis=0), delta)
                    bs.append(np.inf if c is None else c)
                ci = np.percentile(bs, [2.5, 97.5], method="nearest").tolist()
                per_seed = [crossing(SHOTS, sm, delta) for sm in seedmeans]
                c = dict(task=task, readout=ro, lam=lam, S_pred=s_pred_fine, S_pred_coarse=s_pred_grid, S_trained=s_tr, ci95=ci,
                         per_seed=per_seed, ratio=(s_tr / s_pred_fine if s_tr and s_pred_fine else None),
                         ratio_same_grid=(s_tr / s_pred_grid if s_tr and s_pred_grid else None),
                         max_dev_S_ge_1e3=float(np.abs(gm - pg)[2:].max()), max_gain=float(gm.max()),
                         max_dev_all_S=float(np.abs(gm - pg).max()))
                if task == "classification":
                    acc = tab(ro, lam, "acc").mean(axis=(0, 1))
                    pa = pcurve(ro, lam, "acc_first_order")
                    c["acc_err_S_ge_1e3"] = float(np.abs(acc - np.array([pa[1][np.argmin(np.abs(pa[0] - s))] for s in SHOTS]))[2:].max())
                if task == "regression":
                    Sn, q = pcurve(ro, lam, "naive")
                    c["S_naive"] = crossing(Sn, q, delta); c["S_pred_any"] = crossing(S, p, delta)
                st = [v for v in ver["cells"] if v["task"] == task and v["readout"] == ro and v["lam"] == lam][0]
                c["stored"] = dict(S_pred=st["S_pred"], S_trained=st["S_trained"], ci95=st["S_trained_ci95"], ratio=st["ratio"])
                cells.append(c)
    o["cells"] = cells
    sc = [c for c in cells if c["lam"] in (0.03, 0.1)]
    reg = [c for c in sc if c["task"] == "regression"]
    def h1ok(c, cap):
        if c["S_pred"] and 2e2 <= c["S_pred"] <= 5e4:
            return bool(c["S_trained"] and 0.5 <= c["ratio"] <= 2)
        if c["S_pred"] is None:
            return bool(c["max_gain"] < cap) if cap else None
        return None
    o["H1"] = [dict(readout=c["readout"], lam=c["lam"], S_pred=c["S_pred"], S_trained=c["S_trained"], ratio=c["ratio"], ratio_same_grid=c["ratio_same_grid"],
                    ci95=c["ci95"], per_seed=c["per_seed"], ok=h1ok(c, 0.07), max_gain=c["max_gain"]) for c in reg]
    o["H2_worst"] = max(c["max_dev_S_ge_1e3"] for c in reg)
    o["H2_worst_all_S"] = max(c["max_dev_all_S"] for c in reg)
    o["H3"] = [dict(lam=c["lam"], factor_pred_over_naive=c["S_pred_any"] / c["S_naive"], factor_trained_over_naive=(c["S_trained"] / c["S_naive"] if c["S_trained"] else None))
               for c in cells if c["task"] == "regression" and c["readout"] == "full" and c["S_pred_any"] and c["S_naive"]]
    cl = [c for c in sc if c["task"] == "classification"]
    o["H4"] = [dict(readout=c["readout"], lam=c["lam"], S_pred=c["S_pred"], S_trained=c["S_trained"], ratio=c["ratio"], ok=h1ok(c, None),
                    acc_err=c["acc_err_S_ge_1e3"], max_gain=c["max_gain"]) for c in cl]
    # W: 2 scores x 2 readouts x 7 shot numbers
    W = []
    for key in ("r2", "acc"):
        for ro, alts in (("full", ["full", "ext", "asym"]), ("xz", ["xz", "full_at_xz_copies"])):
            for i, S in enumerate(SHOTS):
                m = {l: tab(ro, l, key)[..., i] for l in LAMS}
                a = {n: tab(n, 0.0, key)[..., i] for n in alts}
                bl = max(m, key=lambda k: m[k].mean()); ba = max(a, key=lambda k: a[k].mean())
                d = (m[bl] - a[ba]).mean(axis=1)
                copies = {n: sorted({q["copies"] for r in runs for q in r["rows"] if q["config"] == n and q["S"] == S}) for n in (ro, *alts)}
                W.append(dict(score=key, readout=ro, S=S, best_lam=bl, best=float(m[bl].mean()), alt=ba, alt_value=float(a[ba].mean()),
                              diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), worth=bool(d.mean() > 0.02), copies=copies,
                              vs_same_readout=float(m[bl].mean() - a[alts[0]].mean())))
    o["W"] = W
    o["W_summary"] = dict(n=len(W), worth=sum(w["worth"] for w in W), max_diff_r2=max(w["diff"] for w in W if w["score"] == "r2"),
                          max_diff_acc=max(w["diff"] for w in W if w["score"] == "acc"),
                          copies_mismatch=[(w["readout"], w["S"], w["copies"]) for w in W if w["score"] == "r2" and len({tuple(v) for v in w["copies"].values()}) > 1])
    print(f"== tau = {tau}: {o['seeds']} data seeds, L: max test R2 of xz at lam = 0 over {o['fits_L']} fits = {o['L_max_r2']:.2e}")
    for h in o["H1"]:
        print("  H1", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items()})
    print("  H2 worst |gain - Phi|, S >= 1e3:", round(o["H2_worst"], 4), " all S:", round(o["H2_worst_all_S"], 4))
    print("  H3", o["H3"])
    for h in o["H4"]:
        print("  H4", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()})
    print("  W", {k: v for k, v in o["W_summary"].items() if k != "copies_mismatch"})
    print("  W copies that differ between the compared configurations:", o["W_summary"]["copies_mismatch"])
    for w in W:
        if w["score"] == "r2" and w["readout"] == "full" and w["S"] in (1e2, 1e3, 1e4, 1e5):
            print(f"    n = {3 * w['S']:.0e}: best field lam {w['best_lam']} {w['best']:.3f}; best alternative {w['alt']} {w['alt_value']:.3f}; diff {w['diff']:+.4f} +- {w['se']:.4f}")
    stv = json.load(open(f"{res_dir}/fmap_verdict_tau{tau}.json"))
    print("  stored verdict: L", stv["L"], "H1", stv["H1"], "H2", stv["H2"], "H4", stv["H4"], "W worth:", sum(w["worth"] for w in stv["W"]), "of", len(stv["W"]))

if "replicate" in sys.argv:
    import dm_sim as dm
    seed, tau, N = 0, 3.0, 5
    tabs = dm.outcome_tables(N)
    Rx, Ry = dm.basis_rotations(N)
    plus_i = np.array([1, 1j]) / np.sqrt(2)

    def probs(X, lam):
        ang = X[:, [0, 1, 2, 1, 0]]
        psi = np.ones((len(X), 1), complex)
        for j in range(N):
            q = np.cos(ang[:, j] / 2)[:, None] * plus_i[None, :] - 1j * np.sin(ang[:, j] / 2)[:, None] * (dm.PX @ plus_i)[None, :]
            psi = (psi[:, :, None] * q[:, None, :]).reshape(len(X), -1)
        psi = psi @ dm.step_unitary("xxz", N, lam, tau=tau).T
        P = [np.abs(psi @ R.T) ** 2 for R in (Rx, Ry)] + [np.abs(psi) ** 2]
        return [p / p.sum(axis=1, keepdims=True) for p in P]

    def target(X):
        y = np.sin(np.pi * X[:, 0]) * X[:, 1] + X[:, 2] ** 2
        return (y - 1 / 3) / np.sqrt(1 / 6 + 4 / 45)

    # (i) first-order prediction on the 50000 points of the protocol (seed 777), full readout
    X = np.random.default_rng(777).uniform(-1, 1, (50000, 3))
    y = target(X); y = (y - y.mean()) / y.std()
    def FV(lam):
        P = probs(X, lam)
        F = np.hstack([P[k] @ tabs[k] for k in range(3)])
        V = np.zeros((19, 19)); sl = [slice(0, 5), slice(5, 10), slice(10, 19)]
        for k in range(3):
            V[sl[k], sl[k]] = (tabs[k] * P[k].mean(axis=0)[:, None]).T @ tabs[k] - F[:, sl[k]].T @ F[:, sl[k]] / len(F)
        return F, V
    import audit_lib as al
    Qe, Qo = al.mirror_basis(N)
    F0, V0 = FV(0.0); Fp, Vp = FV(0.003); Fm, Vm = FV(-0.003)
    F1, V1 = (Fp - Fm) / 0.006, (Vp - Vm) / 0.006
    def phi(lam, S):
        e = (F0 - F0.mean(0)) @ Qe; o = lam * (F1 - F1.mean(0)) @ Qo
        Mee = e.T @ e / len(e) + Qe.T @ V0 @ Qe / S
        Meo = e.T @ o / len(e) + lam * Qe.T @ V1 @ Qo / S
        Moo = o.T @ o / len(e) + Qo.T @ V0 @ Qo / S
        Xm = np.linalg.solve(Mee, Meo)
        r = o.T @ y / len(y) - Xm.T @ (e.T @ y / len(y))
        return float(r @ np.linalg.solve(Moo - Meo.T @ Xm, r))
    pred = json.load(open(f"{res_dir}/fmap_predict_tau3.json"))
    dev = []
    for lam in LAMS:
        Fl, Vl = FV(lam)
        for S in SHOTS:
            st = [r for r in pred["rows"] if r["readout"] == "full" and r["lam"] == lam and r["S"] == S][0]
            c = lambda F, V: (lambda Fc: (lambda cc: float(cc @ np.linalg.solve(Fc.T @ Fc / len(y) + V / S, cc)))(Fc.T @ y / len(y)))(F - F.mean(0))
            dev.append((abs(phi(lam, S) - st["phi"]), abs(c(F0, V0) - st["base"]), abs(c(Fl, Vl) - c(F0, V0) - st["gain"])))
    out["replicate_prediction"] = dict(max_abs_dev_phi=max(d[0] for d in dev), max_abs_dev_base=max(d[1] for d in dev), max_abs_dev_exact_gain=max(d[2] for d in dev))
    print("== replication, prediction (full readout, 28 cells): max |Phi - stored|, |base - stored|, |exact gain - stored|:", out["replicate_prediction"])
    # (ii) trained readout, data seed 0, own shots
    X = np.random.default_rng([seed, 31]).uniform(-1, 1, (32000, 3))
    y = target(X)
    ridges = np.logspace(-9, 1, 21)
    def r2(A):
        a = 12000
        def fit(Xa, ya, r):
            mx, my = Xa.mean(0), ya.mean()
            w = np.linalg.solve((Xa - mx).T @ (Xa - mx) / len(Xa) + r * np.eye(Xa.shape[1]), (Xa - mx).T @ (ya - my) / len(Xa))
            return lambda Xb: (Xb - mx) @ w + my
        k = int(np.argmin([np.mean((fit(A[:a], y[:a], r)(A[a:16000]) - y[a:16000]) ** 2) for r in ridges]))
        return 1 - np.mean((fit(A[:16000], y[:16000], ridges[k])(A[16000:]) - y[16000:]) ** 2) / y[16000:].var()
    run0 = json.load(open(f"{res_dir}/fmap_train_tau3_seed0.json"))
    rows = []
    for lam in (0.0, 0.1, 1.0):
        P = probs(X, lam)
        for S in (1e3, 1e4, 1e5):
            mine = []
            for d in range(3):
                rng = np.random.default_rng([4242, int(lam * 1000), int(S), d])
                mine.append(r2(np.hstack([rng.multinomial(int(S), P[k]) @ tabs[k] / S for k in range(3)])))
            st = [q["r2"] for q in run0["rows"] if q["config"] == "full" and q["lam"] == lam and q["S"] == S and q["n_train"] == 16000]
            rows.append(dict(lam=lam, S=S, mine=float(np.mean(mine)), mine_sd=float(np.std(mine, ddof=1)), stored=float(np.mean(st)), stored_sd=float(np.std(st, ddof=1))))
            print(f"   full, lam {lam}, S {S:.0e}: test R2 own {rows[-1]['mine']:.4f} +- {rows[-1]['mine_sd']:.4f}   stored {rows[-1]['stored']:.4f} +- {rows[-1]['stored_sd']:.4f}")
    out["replicate_trained_seed0"] = rows
json.dump(out, open(outp, "w"), indent=1, default=float)
