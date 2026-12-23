"""Recompute every cell of the grid files with audit_lib and compare with the stored values and verdicts.

Usage: python rescore.py CACHE JSONDIR OUTJSON  system [system ...]
system = N:layout:seeds:model   e.g. 9:1-3-5-7:0,1,2:   or 8:0-2-5-7:0,1:brickwork
"""
import json, sys, glob
import numpy as np
import audit_lib as al

cache, jdir, outp = sys.argv[1:4]
report = {}
for spec in sys.argv[4:]:
    N, lay, seeds, model = spec.split(":")
    N = int(N); layout = tuple(int(s) for s in lay.split("-"))
    kinds = ("opposite",) if model else ("opposite", "single")
    mine = dict(opposite=[], single=[]); stored = dict(opposite=[], single=[])
    maxdev = {}; ranks = []; nrows = {}
    for seed in (int(s) for s in seeds.split(",")):
        for kind in kinds:
            f = f"{jdir}/grid_N{N}_{lay}_s{seed}_T4000_f0_" + (f"{model}_" if model else "") + f"{kind}.json"
            j, sc = al.json_cells(f)
            lams = sorted({r["lam"] for r in j["result"]["rows"]}, key=lambda v: (v < 0, abs(v)))
            sysm = al.System(cache, N, layout, seed, kind, model)
            mc = sysm.cells(lams)
            assert set(mc) == set(sc), (set(mc) ^ set(sc))
            nrows[f"{seed}{kind}"] = (len(j["result"]["rows"]), len(sc))
            for k in mc:
                for part, names in (("total", ("g", "U", "Phi", "Psi", "Phi0", "naive", "C0")), ("d2", ("g", "Psi", "Phi0", "C0"))):
                    for q in names:
                        a, b = mc[k][part][q], sc[k][part][q]
                        scale = abs(mc[k]["total"]["C0"]) if q in ("g", "U", "Phi", "Psi", "Phi0") else abs(b)
                        d = abs(a - b)
                        key = f"{part}.{q}"
                        # absolute deviation, and deviation relative to the stored value
                        cur = maxdev.setdefault(key, [0.0, 0.0])
                        cur[0] = max(cur[0], d); cur[1] = max(cur[1], d / max(abs(b), 1e-300))
                mc[k]["seed"] = sc[k]["seed"] = seed
                mine[kind].append(mc[k]); stored[kind].append(sc[k])
            if kind == "opposite":
                r = sysm.ranks(); m = j["result"]["meta"]
                ranks.append(dict(seed=seed, rank0=r["rank0_eig"], rank0_sv12=r["rank0_sv12"], rank0_sv10=r["rank0_sv10"],
                                  rank_lam=r.get("rank_lam"), stored_rank0=m["rank0"], odd0=r["odd0"], cross0=r["cross0"],
                                  gap0=[r["sv0"][m["rank0"] - 1] / r["sv0"][0], r["sv0"][m["rank0"]] / r["sv0"][0]] if m["rank0"] < len(r["sv0"]) else None,
                                  gap_lam=r["sv_lam"][-1] / r["sv_lam"][0] if "sv_lam" in r else None,
                                  f1_even_rms=float(np.sqrt(np.mean(((sysm.F1 - sysm.F1.mean(0)) @ sysm.Qe) ** 2))),
                                  stored_f1_even_rms=m["f1_even_rms"], minU=min(c["total"]["U"] for c in mc.values())))
    # stored d2 U and Phi are not in the grid files: take mine for the stored-value verdict of H1 d2 / scale of H2 d2
    for kind in kinds:
        for a, b in zip(mine[kind], stored[kind]):
            b["d2"]["U"], b["d2"]["Phi"] = a["d2"]["U"], a["d2"]["Phi"]
    report[spec] = dict(rows=nrows, maxdev=maxdev, ranks=ranks,
                        verdict_recomputed=al.verdict_rows(mine["opposite"], mine["single"]),
                        verdict_stored_values=al.verdict_rows(stored["opposite"], stored["single"]))
    print("##", spec, "rows(stored, unique):", nrows)
    print("  max |mine-stored| (abs, rel):", {k: (f"{v[0]:.1e}", f"{v[1]:.1e}") for k, v in maxdev.items()})
    for k, v in report[spec]["verdict_recomputed"].items():
        w = report[spec]["verdict_stored_values"][k]
        print(f"  {k:12s} recomputed: n {v['n']:3d} fail {v['fail']:2d} worst {v['worst']:.4g}" + (f" skipped {v['skipped']}" if v.get("skipped") else "")
              + f"   | stored values: n {w['n']:3d} fail {w['fail']:2d} worst {w['worst']:.4g}")
    for r in ranks:
        print("  ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items() if k != "gap0"}, "gap0", r["gap0"])
json.dump(report, open(outp, "w"), indent=1, default=float)
