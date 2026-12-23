"""Scores the declared criteria of Addition 2. python analyse_feature_map.py [tau]"""
import glob
import json
import sys
import numpy as np

SHOTS = [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]
LAMS = [0.03, 0.1, 0.3, 1.0]


def load(tau="3"):
    return (json.load(open(f"results/fmap_predict_tau{tau}.json")),
            [json.load(open(p)) for p in sorted(glob.glob(f"results/fmap_train_tau{tau}_seed*.json"))])


def table(runs, config, lam, key, n_train=16000):
    """(seeds, draws, S) array of test scores."""
    out = np.full((len(runs), 3, len(SHOTS)), np.nan)
    for i, r in enumerate(runs):
        for q in r["rows"]:
            if q["config"] == config and q["lam"] == lam and q["n_train"] == n_train:
                out[i, q["draw"], SHOTS.index(q["S"])] = q[key]
    return out


def crossing(S, g, delta):
    """First upward crossing, linear in log S; None if not reached, 0 if already above at the first point."""
    if g[0] >= delta:
        return 0.0
    for a in range(1, len(S)):
        if g[a] >= delta:
            t = (delta - g[a - 1]) / (g[a] - g[a - 1])
            return float(np.exp(np.log(S[a - 1]) + t * np.log(S[a] / S[a - 1])))
    return None


def curve(pred, readout, lam, key):
    z = sorted((r["S"], r[key]) for r in pred["rows"] if r["readout"] == readout and r["lam"] == lam and key in r)
    return np.array(z).T


def at_grid(pred, readout, lam, key):
    S, v = curve(pred, readout, lam, key)
    return np.array([v[np.argmin(np.abs(S - s))] for s in SHOTS])


def boot(gain, delta, rng, n=1000):
    """Bootstrap over data seeds of the crossing of the mean curve."""
    m = gain.mean(axis=1)
    c = [crossing(SHOTS, m[rng.integers(len(m), size=len(m))].mean(axis=0), delta) for _ in range(n)]
    c = [np.inf if v is None else v for v in c]
    return [float(v) if np.isfinite(v) else None for v in np.percentile(c, [2.5, 97.5], method="nearest")]


def main(tau):
    pred, runs = load(tau)
    rng, res = np.random.default_rng(0), dict(tau=tau, n_seeds=len(runs))
    xz0 = table(runs, "xz", 0.0, "r2")
    res["L"] = dict(max_abs_mean=float(np.abs(xz0.mean(axis=(0, 1))).max()), max_single=float(xz0.max()),
                    passed=bool(xz0.max() < 0.01))
    cells = []
    for task, key, base, pk, nk, delta in (("regression", "r2", None, "phi", "naive", 0.05),
                                           ("classification", "acc", "acc_base", "acc_first_order", None, 0.02)):
        for ro in ("full", "xz"):
            b = table(runs, ro, 0.0, key)
            for l in LAMS:
                g = table(runs, ro, l, key) - b
                S, p = curve(pred, ro, l, pk)
                if base:
                    p = p - curve(pred, ro, l, base)[1]
                keep = (S >= 1e2) & (S <= 1e5)
                S, p = S[keep], p[keep]
                pg = np.array([p[np.argmin(np.abs(S - s))] for s in SHOTS])
                meas, pr = crossing(SHOTS, g.mean(axis=(0, 1)), delta), crossing(S, p, delta)
                c = dict(task=task, readout=ro, lam=l, scored=l in (0.03, 0.1), S_pred=pr, S_trained=meas,
                         S_trained_ci95=boot(g, delta, rng), ratio=meas / pr if meas and pr else None,
                         gain=g.mean(axis=(0, 1)).tolist(), gain_sd_seeds=g.mean(axis=1).std(axis=0, ddof=1).tolist(),
                         predicted=pg.tolist(), max_dev_S_ge_1e3=float(np.abs(g.mean(axis=(0, 1)) - pg)[2:].max()))
                if nk:
                    Sn, q = curve(pred, ro, l, nk)
                    c["S_naive"] = crossing(Sn[(Sn >= 1e2) & (Sn <= 1e5)], q[(Sn >= 1e2) & (Sn <= 1e5)], delta)
                    lo = crossing(Sn, q, delta)
                    c["S_naive_any"] = lo
                    c["S_pred_any"] = crossing(*curve(pred, ro, l, pk), delta)
                else:
                    c["max_abs_accuracy_error_S_ge_1e3"] = float(np.abs(
                        table(runs, ro, l, "acc").mean(axis=(0, 1)) - at_grid(pred, ro, l, pk))[2:].max())
                if pr and 2e2 <= pr <= 5e4:
                    c["threshold_ok"] = bool(meas and 0.5 <= meas / pr <= 2)
                elif pr is None:
                    c["threshold_ok"] = bool(g.mean(axis=(0, 1)).max() < 0.07) if task == "regression" else None
                else:
                    c["threshold_ok"] = None
                cells.append(c)
                print(task[:5], ro, l, "pred", pr and round(pr), "trained", meas and round(meas), c["S_trained_ci95"],
                      "naive", c.get("S_naive") and round(c["S_naive"]), "ok", c["threshold_ok"], "maxdev %.4f" % c["max_dev_S_ge_1e3"],
                      "accerr", c.get("max_abs_accuracy_error_S_ge_1e3"))
    res["cells"] = cells
    sc = [c for c in cells if c["scored"]]
    reg, cl = [c for c in sc if c["task"] == "regression"], [c for c in sc if c["task"] == "classification"]
    res["H1"] = dict(passed=all(c["threshold_ok"] is not False for c in reg))
    res["H2"] = dict(worst=max(c["max_dev_S_ge_1e3"] for c in reg), passed=max(c["max_dev_S_ge_1e3"] for c in reg) <= 0.02)
    res["H3"] = [dict(lam=c["lam"], S_naive=c["S_naive_any"], S_pred=c["S_pred_any"], S_trained=c["S_trained"],
                      factor=c["S_pred_any"] / c["S_naive_any"]) for c in cells if c["task"] == "regression" and c["readout"] == "full"
                 and c["S_pred_any"] and c["S_naive_any"]]
    res["H4"] = dict(thresholds=all(c["threshold_ok"] is not False for c in cl),
                     worst_accuracy_error=max(c["max_abs_accuracy_error_S_ge_1e3"] for c in cl))
    res["H4"]["passed"] = res["H4"]["thresholds"] and res["H4"]["worst_accuracy_error"] <= 0.01
    worth = []
    for key in ("r2", "acc"):
        for ro, alts in (("full", ["full", "ext", "asym"]), ("xz", ["xz", "full_at_xz_copies"])):
            for i, S in enumerate(SHOTS):
                m = {l: table(runs, ro, l, key)[..., i] for l in LAMS}
                a = {n: table(runs, n, 0.0, key)[..., i] for n in alts}
                bl, ba = max(m, key=lambda k: m[k].mean()), max(a, key=lambda k: a[k].mean())
                d = (m[bl] - a[ba]).mean(axis=1)
                worth.append(dict(score=key, readout=ro, S=S, copies=S * (3 if ro == "full" else 2), best_lam=bl, best=float(m[bl].mean()),
                                  same_readout=float(a[alts[0]].mean()), best_alternative=ba, alternative=float(a[ba].mean()),
                                  all_alternatives={n: float(v.mean()) for n, v in a.items()}, difference=float(d.mean()),
                                  sd_seeds=float(d.std(ddof=1)) if len(d) > 1 else None, worth=bool(d.mean() > 0.02)))
                w = worth[-1]
                print(key, ro, "%.0e" % S, "best lam", bl, round(w["best"], 4), "alts", {k: round(v, 4) for k, v in w["all_alternatives"].items()}, w["worth"])
    res["W"] = worth
    res["classical"] = {d: {k: float(np.mean([r["classical"][d][k] for r in runs])) for k in ("r2", "acc")} for d in runs[0]["classical"]}
    res["n_train"] = [dict(readout=ro, lam=l, n_train=nt, score=k, S=S, mean=float(v.mean()))
                      for ro in ("full", "xz") for l in (0.0, 0.1) for nt in (1000, 4000, 16000) for k in ("r2", "acc")
                      for S, v in zip(SHOTS, np.moveaxis(table(runs, ro, l, k, nt), 2, 0))]
    json.dump(res, open(f"results/fmap_verdict_tau{tau}.json", "w"), indent=1)
    print({k: v for k, v in res.items() if k not in ("cells", "W", "n_train")})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "3")
