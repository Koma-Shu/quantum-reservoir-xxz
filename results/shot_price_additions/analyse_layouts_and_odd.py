"""Summaries of Additions 1 and 3 and scoring of their declared criteria."""
import glob
import json
import numpy as np
from scipy.stats import spearmanr

L = [json.load(open(p)) for p in sorted(glob.glob("results/layout_N*_s*.json"))]
out = dict(layouts=[], spearman={}, odd=[])
for n in (5, 7):
    keys = sorted({tuple(r["layout"]) for r in L if r["N"] == n}, key=lambda k: (len(k), k))
    for k in keys:
        rs = [r for r in L if r["N"] == n and tuple(r["layout"]) == k]
        s8, s4, a = (np.array([r[q][0] for r in rs]) for q in ("sigma_1e8", "sigma_1e4", "A"))
        worst = max(abs(c["phi"] / c["U"] - 1) for r in rs for c in r["check_lam001"])
        out["layouts"].append(dict(N=n, layout=k, seeds=len(rs), admitted=all(r["admitted"] for r in rs), esp=max(max(r["esp"].values()) for r in rs),
                                   a_max=float(a.mean()), sigma_max=float(s8.mean()), sigma_max_S1e4=float(s4.mean()),
                                   seed_ratio=float(s8.max() / s8.min()), ratio=float(a.mean() / s8.mean()),
                                   price_lam001=float(1e4 / s8.mean()), raw_price_lam001=float(1e4 / a.mean()),
                                   directions_below_1e6_lam003=[int(np.sum(np.array(r["sigma_1e4"]) * 9e-4 * 1e6 > 1)) for r in rs],
                                   directions_below_1e6_lam003_S1e8=[int(np.sum(np.array(r["sigma_1e8"]) * 9e-4 * 1e6 > 1)) for r in rs],
                                   e_min=float(min(r["E"][-1] for r in rs)), formula_worst_rel_error=worst))
        q = out["layouts"][-1]
        print(n, k, q["seeds"], "adm", q["admitted"], "esp %.0e a %.2e s8 %.2e s4 %.2e ratio %.3g price %.2g dirs %s seedratio %.2f err %.1e emin %.1e" % (
            q["esp"], q["a_max"], q["sigma_max"], q["sigma_max_S1e4"], q["ratio"], q["price_lam001"], q["directions_below_1e6_lam003_S1e8"], q["seed_ratio"], worst, q["e_min"]))
    ad = [q for q in out["layouts"] if q["N"] == n and q["admitted"]]
    for s in ("sigma_max", "sigma_max_S1e4"):
        r = spearmanr([q["a_max"] for q in ad], [q[s] for q in ad])
        out["spearman"][f"N{n}_{s}"] = dict(rho=float(r.statistic), p=float(r.pvalue), layouts=len(ad))
print(out["spearman"])
for p in sorted(glob.glob("results/odd_*.json")):
    d = json.load(open(p))
    for fold, r in enumerate(d["folds"]):
        F, B = np.array(r["F_crossfit"]), np.array(r["F_in_sample"])
        ok = F > r["floor"]
        for q, t in zip(r["per_target"], r["total"]):
            o, pr, b = (np.array(q[k])[ok] for k in ("optimal", "product", "bound"))
            n = q["n"]
            row = dict(layout=d["layout"], lam=d["lam"], fold=fold, n=n, n_s1=n * r["s1"], targets=int(ok.sum()),
                       optimal=[float(v) for v in (np.min(o / b), np.median(o / b), np.max(o / b))],
                       product=[float(v) for v in (np.min(pr / b), np.median(pr / b), np.max(pr / b))],
                       optimal_over_rigorous_bound_max=float(np.max(np.array(q["optimal"]) / np.array(q["bound_in_sample"]))),
                       below_half=int(np.sum(o / b < 0.5)), U_product=t["product"]["U"], U_residual_1=t["residual_eigen_1"]["U"],
                       U_residual_4=t["residual_eigen_4"]["U"], U_eigen_1=t["eigen_1"]["U"], random_U=t["random_U"], bound_linear=t["bound_linear"],
                       bound_odd=t["bound_odd"], bound_residual=t["bound_residual"], total_product=t["product"]["total"],
                       total_residual_1=t["residual_eigen_1"]["total"], total_residual_4=t["residual_eigen_4"]["total"],
                       # factors between the bound n chi_o^2 and the product readout
                       factor_overlap=r["chi2"] / t["residual_trace"], factor_one_observable=t["residual_trace"] / t["residual_top"],
                       factor_all=t["bound_linear"] / t["product"]["U"], attained_residual_1=t["residual_eigen_1"]["U"] / (n / 2 * t["residual_top"]))
            out["odd"].append(row)
            print(d["layout"], d["lam"], fold, "n %.0e ns1 %.2g" % (n, row["n_s1"]), "opt", np.round(row["optimal"], 3), "prod", np.round(row["product"], 4), "below", row["below_half"], "/", row["targets"],
                  "rig %.3f" % row["optimal_over_rigorous_bound_max"], "bound/U %.3g overlap %.3g oneobs %.3g att %.2f" % (row["factor_all"], row["factor_overlap"], row["factor_one_observable"], row["attained_residual_1"]),
                  "U1/Uprod %.3g" % (row["U_residual_1"] / row["U_product"]), "tot %.3f %.3f" % (row["total_product"], row["total_residual_1"]))
low = [r for r in out["odd"] if r["n_s1"] <= 1]
out["criterion_3"] = dict(passed=all(r["below_half"] == 0 for r in low), cells=len(low), targets_below_half=sum(r["below_half"] for r in low),
                          targets=sum(r["targets"] for r in low), smallest=min(r["optimal"][0] for r in low))
print(out["criterion_3"])
json.dump(out, open("results/summary_layouts_odd.json", "w"), indent=1)
