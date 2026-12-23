"""Independent replication of one trained-readout run (E4): N = 7, inputs (1,3,5), XXZ chain, opposite field.

Own simulation (dm_sim), own multinomial shots (other random streams than the study), own ridge readout
and own population value.  Usage: python trained_check.py seed STORED_JSON OUT_JSON
"""
import json, sys
import numpy as np
import dm_sim as dm
import audit_lib as al

seed, stored, outp = int(sys.argv[1]), sys.argv[2], sys.argv[3]
N, layout, W, NTR, NTE = 7, [1, 3, 5], 300, 16000, 16000
T = NTR + NTE
u = dm.input_sequence(seed, T + W)
Y = al.degree2_targets(u, W, T)
ridges = np.logspace(-9, 1, 21)
shots = (1000, 10000, 100000)


def readout(X):
    """Ridge per target, chosen on the last quarter of the training steps; out-of-sample 1 - MSE/Var, summed."""
    a = NTR - NTR // 4
    def solve(Xa, Ya, r):
        mx, my = Xa.mean(0), Ya.mean(0)
        C = (Xa - mx).T @ (Xa - mx) / len(Xa)
        b = (Xa - mx).T @ (Ya - my) / len(Xa)
        Wt = np.linalg.solve(C + r * np.eye(len(C)), b)
        return lambda Xb: (Xb - mx) @ Wt + my
    val = np.stack([np.mean((solve(X[:a], Y[:a], r)(X[a:NTR]) - Y[a:NTR]) ** 2, axis=0) for r in ridges])
    best = val.argmin(axis=0)
    score = np.empty(Y.shape[1])
    for k in set(best):
        j = np.flatnonzero(best == k)
        pred = solve(X[:NTR], Y[:NTR], ridges[k])(X[NTR:])
        score[j] = 1 - np.mean((pred[:, j] - Y[NTR:, j]) ** 2, axis=0) / Y[NTR:, j].var(axis=0)
    return float(score.sum())


pop, trained = {}, {}
for i, lam in enumerate((0.0, 0.01, 0.1, 0.3)):
    res = dm.Reservoir(dm.step_unitary("xxz", N, lam), N, layout)
    F, V, P, _ = res.run(u, W)
    G, cb = al.cov(F), al.block_cov(F, Y)
    for S in shots:
        pop[lam, S] = float(al.crossfit(al.inv_sym(G + V / S), cb))
        for draw in range(5):
            rng = np.random.default_rng([777, seed, draw, S, i])
            X = np.hstack([rng.multinomial(S, P[:, k]) @ res.tabs[k] / S for k in range(3)])
            trained[lam, S, draw] = readout(X)
    print("done", lam, flush=True)
    del P
st = {}
for r in json.load(open(stored))["result"]["rows"]:
    st.setdefault((r["lam"], r["S"]), []).append(r)
rows = []
for (lam, S), rr in sorted(st.items()):
    S = int(S)
    mine_pop = pop[lam, S] - pop[0.0, S]
    mine_tr = [trained[lam, S, d] - trained[0.0, S, d] for d in range(5)]
    their_tr = [r["trained_gain"] for r in rr]
    tol = max(0.03, 0.15 * mine_pop)
    rows.append(dict(lam=lam, S=S, pop0_stored=rr[0]["pop0"], pop0_mine=pop[0.0, S], pop_gain_stored=rr[0]["pop_gain"], pop_gain_mine=mine_pop,
                     trained_gain_stored_mean=float(np.mean(their_tr)), trained_gain_mine_mean=float(np.mean(mine_tr)),
                     trained_gain_mine_sd=float(np.std(mine_tr, ddof=1)), trained0_mine=float(np.mean([trained[0.0, S, d] for d in range(5)])),
                     trained0_stored=float(np.mean([r["trained0"] for r in rr])),
                     informative=bool(mine_pop >= 0.10), dev_over_tol_mine=abs(np.mean(mine_tr) - mine_pop) / tol,
                     dev_over_tol_stored=abs(np.mean(their_tr) - rr[0]["pop_gain"]) / max(0.03, 0.15 * rr[0]["pop_gain"])))
    q = rows[-1]
    print(f"lam {lam:<5} S {S:<7} pop gain stored {q['pop_gain_stored']:.6f} mine {q['pop_gain_mine']:.6f} | trained gain stored {q['trained_gain_stored_mean']:.4f} mine {q['trained_gain_mine_mean']:.4f} +- {q['trained_gain_mine_sd']:.4f} | dev/tol stored {q['dev_over_tol_stored']:.2f} mine {q['dev_over_tol_mine']:.2f} {'informative' if q['informative'] else ''}")
inf = [q for q in rows if q["informative"]]
summary = dict(seed=seed, informative=len(inf), failing=sum(q["dev_over_tol_mine"] > 1 for q in inf), worst=max(q["dev_over_tol_mine"] for q in inf),
               forbidden=sum(q["trained_gain_mine_mean"] > 0.20 for q in rows if q["lam"] <= 0.0101 and q["S"] <= 10100),
               max_pop_difference=max(max(abs(q["pop0_stored"] - q["pop0_mine"]), abs(q["pop_gain_stored"] - q["pop_gain_mine"])) for q in rows))
print(summary)
json.dump(dict(summary=summary, rows=rows), open(outp, "w"), indent=1, default=float)
