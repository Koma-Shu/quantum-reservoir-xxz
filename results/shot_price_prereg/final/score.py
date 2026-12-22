"""Frozen scoring of the registered predictions (PREREGISTRATION.md, section 5).

Usage:  OMP_NUM_THREADS=1 PYTHONPATH=REPO/src python3 score.py OUT REPO [--sizes 9,11] [--json verdict.json]

OUT   output directory of scripts/shot_price_study.py (grid_*.json, trained_*.json and cache/)
REPO  repository root (the study script is imported for the input sequences and the cache)

Quantities per cell (lambda, S), S = shots per setting per time step:
  g    exact gain against zero field,            C(lambda) - C(0)
  U    exact unlocking term,                      C(all features, lambda) - C(even block, lambda)
  Phi  first-order predictor of U (zero-field data, first-order response, first-order noise cross block)
  Psi  second-order predictor of g:  Phi + lambda^2 kappa(S)
  naive  sum of Lorentzians in the raw covariance A
"total" = sum over a complete set of targets; "d2" = 36 degree-2 delay targets, cross-fitted.
Nothing here is fitted.  Thresholds are the constants below and must not be edited after registration.
"""
import argparse, glob, importlib.util, json, sys
from pathlib import Path
import numpy as np

TOL = dict(
    H1=dict(total=0.01, d2=0.02),          # |Phi - U| <= tol * U, opposite, lambda <= 0.03, S >= 1e2
    H2=dict(total=0.01, d2=0.02),          # |Psi - g| <= tol * max(|g|, 0.05 Phi), same cells
    H3=dict(total=0.05, d2=0.10),          # as H2 at lambda = 0.1
    H4=dict(total=0.03, d2=0.03),          # single field, mean of +-lambda, lambda <= 0.03, S >= 1e5, as H2
    P3=3.0,                                # naive / U at x = 1, lambda <= 0.03: larger than this
    P4=dict(total=0.02, d2=0.02),          # collapse: |g(0.01) - g(0.03)| / g(0.01) at equal x >= 100, opposite
    E4_abs=0.03, E4_rel=0.15, E4_min_gain=0.10, E4_forbidden=0.20,
    ESP=1e-8,                              # admission: trace distance after 300 steps, at lambda = 0 and 0.3
)
SMALL = (0.003, 0.01, 0.03)
U_FLOOR = dict(total=1e-9, d2=1e-5)        # cells with U below this are skipped and counted


def load_study(repo):
    spec = importlib.util.spec_from_file_location("shot_price_study", Path(repo) / "scripts" / "shot_price_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cell_key(r):
    return (round(abs(r["lam"]), 9), float(f"{r['S']:.6g}"))


def degree2_unlocking(mod, out, cfg):
    """U and Phi for the degree-2 targets, recomputed from the cached features (no new simulation)."""
    sp = mod.sp
    a = argparse.Namespace(**{k: v for k, v in cfg.items() if k not in ("layout", "seed", "kind")}, out=Path(out))
    enc, seed, kind = tuple(cfg["layout"]), cfg["seed"], cfg["kind"]
    def cached(lam):
        name = "zero" if lam == 0 else f"{kind.replace(':', '_').replace(',', '_')}_{lam:+g}"
        p = Path(out) / "cache" / f"{mod.tag(a, enc, seed)}_{name}.npz"
        if not p.exists():
            raise SystemExit(f"missing cache file {p.name}: scoring never simulates")
        z = np.load(p)
        return z["F"], z["V"]
    u, X = mod.inputs(a, enc, seed)
    Y = mod.target_sets(a, u, X)[2]
    h = a.h
    (F0, V0), (Fp, Vp), (Fm, Vm) = cached(0.0), cached(h), cached(-h)
    Qe, Qo = sp.mirror_bases(a.n_sites)
    th = sp.CorrectedFormula(F0, (Fp - Fm) / (2 * h), (Fp + Fm - 2 * F0) / h ** 2, V0, (Vp - Vm) / (2 * h),
                             (Vp + Vm - 2 * V0) / h ** 2, Qe, Qo)
    cco = th.corrected_covariances(Y)
    res = {}
    if 0.1 in cfg["lams"]:
        sv = np.linalg.svd(sp.centred(cached(0.1)[0]), compute_uv=False)
        res["rank_0.1"] = int(np.sum(sv > 1e-10 * sv[0]))
    for lam in cfg["lams"]:
        F, V = cached(lam)
        G, c = sp.gram(F), sp.block_covariances(F, Y)
        Ge, Ve, ce = Qe.T @ G @ Qe, Qe.T @ V @ Qe, sp.block_covariances(F @ Qe, Y)
        for _, S in mod.shot_cells(a, abs(lam)):
            U = sp.quad_capacity(sp.resolvent(G, V, S), c)[1] - sp.quad_capacity(sp.resolvent(Ge, Ve, S), ce)[1]
            Phi = sp.quad_capacity(th.corrected_form(lam, S, False), cco)[1]
            res[(round(lam, 9), float(f"{S:.6g}"))] = (U, Phi)
    return res


def admitted(out, cfg):
    """Echo-state admission of a layout: None if no esp file exists, else (ok, largest distance at 300 steps)."""
    name = f"esp_N{cfg['n_sites']}_{'-'.join(map(str, cfg['layout']))}_s0_T{cfg['T']}_f{cfg['field_site']}"
    files = glob.glob(str(Path(out) / (name + "*opposite.json")))
    if not files:
        return None
    r = json.load(open(files[0]))["result"]
    d = max(v["300"] for v in r.values())
    return d < TOL["ESP"], d


def collect(out, mod, sizes):
    systems = {}
    for f in sorted(glob.glob(str(Path(out) / "grid_*.json"))):
        j = json.load(open(f))
        cfg = j["config"]
        if sizes and cfg["n_sites"] not in sizes:
            continue
        name = f"N{cfg['n_sites']} ({','.join(map(str, cfg['layout']))})" + (" memoryless" if cfg.get("memoryless") else "") \
            + (f" {cfg['model']}" if cfg.get("model") else "")
        sysd = systems.setdefault(name, dict(opposite=[], single=[], meta=[], esp=admitted(out, cfg)))
        if cfg["kind"] not in ("opposite", "single"):
            continue
        d2 = degree2_unlocking(mod, out, cfg) if cfg["kind"] == "opposite" else {}
        cells = {}
        for r in j["result"]["rows"]:
            cells.setdefault((np.sign(r["lam"]), *cell_key(r)), r)           # drops duplicates of the S and x grids
        for (sgn, lam, S), r in cells.items():
            q = dict(seed=cfg["seed"], sign=sgn, lam=lam, S=S, x=S * lam ** 2, grid=r["grid"])
            q["total"] = dict(g=r["exact"], U=r["exact_over_even_block"], Phi=r["corrected_noise"], Psi=r["corrected"],
                              Phi0=r["formula"], naive=r["naive"])
            q["d2"] = dict(g=r["d2"]["exact"][1], Psi=r["d2"]["corrected"][1], Phi0=r["d2"]["formula"][1])
            if d2:
                q["d2"]["U"], q["d2"]["Phi"] = d2[(lam, S)]
            sysd[cfg["kind"]].append(q)
        sysd["meta"].append(dict(seed=cfg["seed"], kind=cfg["kind"], n=cfg["n_sites"], rank_lam=d2.get("rank_0.1"), **{k: j["result"]["meta"][k] for k in
                                 ("rank0", "odd0", "noise_cross0", "f1_even_rms", "f1_odd_rms")}))
    return systems


def rel_h2(c, part):
    v = c[part]
    scale = max(abs(v["g"]), 0.05 * abs(v.get("Phi", v["Phi0"])))
    return abs(v["Psi"] - v["g"]) / scale


def score(systems):
    out = {}
    for name, s in systems.items():
        res = out.setdefault(name, {})
        res["esp"] = s["esp"]
        opp = [c for c in s["opposite"] if c["S"] >= 99.9]
        for part in ("total", "d2"):
            # H1
            cells = [c for c in opp if c["lam"] in SMALL and "U" in c[part]]
            keep = [c for c in cells if c[part]["U"] > U_FLOOR[part]]
            e = [abs(c[part]["Phi"] - c[part]["U"]) / c[part]["U"] for c in keep]
            res[f"H1 {part}"] = dict(n=len(keep), skipped=len(cells) - len(keep), worst=max(e, default=np.nan),
                                     fail=int(sum(x > TOL["H1"][part] for x in e)), tol=TOL["H1"][part])
            # H2, H3
            for tag, lams in (("H2", SMALL), ("H3", (0.1,))):
                cc = [c for c in opp if c["lam"] in lams]
                e = [rel_h2(c, part) for c in cc]
                res[f"{tag} {part}"] = dict(n=len(cc), worst=max(e, default=np.nan), fail=int(sum(x > TOL[tag][part] for x in e)),
                                            tol=TOL[tag][part])
            # H4: single field, mean over the two signs
            pairs = {}
            for c in s["single"]:
                if c["lam"] in SMALL and c["S"] >= 9.99e4:
                    pairs.setdefault((c["seed"], c["lam"], c["S"]), []).append(c)
            e = []
            for cc in pairs.values():
                if len(cc) == 2:
                    g = np.mean([c[part]["g"] for c in cc]); psi = np.mean([c[part]["Psi"] for c in cc])
                    phi = np.mean([c[part].get("Phi", c[part]["Phi0"]) for c in cc])
                    e.append(abs(psi - g) / max(abs(g), 0.05 * abs(phi)))
            res[f"H4 {part}"] = dict(n=len(e), worst=max(e, default=np.nan), fail=int(sum(x > TOL["H4"][part] for x in e)), tol=TOL["H4"][part])
            # P4 collapse
            byx = {}
            for c in s["opposite"]:
                if c["lam"] in (0.01, 0.03) and c["x"] >= 99.9:
                    byx.setdefault((c["seed"], float(f"{c['x']:.4g}")), {})[c["lam"]] = c[part]["g"]
            e = [abs(v[0.01] - v[0.03]) / abs(v[0.01]) for v in byx.values() if len(v) == 2]
            res[f"P4 {part}"] = dict(n=len(e), worst=max(e, default=np.nan), fail=int(sum(x > TOL["P4"][part] for x in e)), tol=TOL["P4"][part])
        # P3
        r3 = [c["total"]["naive"] / c["total"]["U"] for c in s["opposite"] if c["lam"] in SMALL and abs(c["x"] - 1) < 1e-4]
        res["P3"] = dict(n=len(r3), worst=min(r3, default=np.nan), fail=int(sum(x <= TOL["P3"] for x in r3)), tol=TOL["P3"])
        # descriptive: original P1 of the specification (first-order formula against the gain over zero field, x >= 10)
        e = [abs(c["total"]["Phi0"] - c["total"]["g"]) / abs(c["total"]["g"]) for c in s["opposite"] if c["lam"] in SMALL and c["x"] >= 9.99]
        res["(P1 original, total)"] = dict(n=len(e), worst=max(e, default=np.nan), fail=int(sum(x > 0.02 for x in e)), tol=0.02)
        # E1: generic equality of the rank bounds (N odd: 2N+1 even combinations; N even: 2N)
        n = s["meta"][0]["n"]
        r0 = [m["rank0"] for m in s["meta"]]
        rl = [m["rank_lam"] for m in s["meta"] if m["rank_lam"] is not None]
        want0 = 2 * n + 1 if n % 2 else 2 * n
        res["E1 rank(0)"] = dict(n=len(r0), worst=min(r0), fail=int(sum(x != want0 for x in r0)), tol=want0)
        res["E1 rank(0.1)"] = dict(n=len(rl), worst=min(rl, default=np.nan), fail=int(sum(x != 4 * n - 1 for x in rl)), tol=4 * n - 1)
        res["meta"] = s["meta"]
    return out


def score_trained(out, sizes):
    res = {}
    for f in sorted(glob.glob(str(Path(out) / "trained_*.json"))):
        j = json.load(open(f)); cfg = j["config"]
        if (sizes and cfg["n_sites"] not in sizes) or j["result"]["n_train"] != 16000:
            continue
        name = f"N{cfg['n_sites']} ({','.join(map(str, cfg['layout']))}) seed {cfg['seed']}"
        cells = {}
        for r in j["result"]["rows"]:
            cells.setdefault((r["lam"], r["S"]), []).append(r)
        inf = fail = forb = 0
        worst = 0.0
        for (lam, S), rr in cells.items():
            pop, tr = rr[0]["pop_gain"], float(np.mean([r["trained_gain"] for r in rr]))
            if pop >= TOL["E4_min_gain"]:
                inf += 1
                dev = abs(tr - pop)
                worst = max(worst, dev / max(TOL["E4_abs"], TOL["E4_rel"] * pop))
                fail += dev > max(TOL["E4_abs"], TOL["E4_rel"] * pop)
            if lam <= 0.0101 and S <= 1.01e4 and tr > TOL["E4_forbidden"]:
                forb += 1
        res[name] = dict(informative=inf, fail=int(fail), worst_over_tolerance=worst, forbidden_recovery=forb, cells=len(cells))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("repo")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    sizes = {int(s) for s in a.sizes.split(",") if s}
    mod = load_study(a.repo)
    res = score(collect(a.out, mod, sizes))
    tr = score_trained(a.out, sizes)
    overall = {}
    for name, r in res.items():
        esp = r.pop("esp")
        note = "no echo-state file" if esp is None else f"echo-state distance at 300 steps {esp[1]:.1e}: " + ("admitted" if esp[0] else "NOT ADMITTED, excluded from the verdict")
        print(f"\n{name}   [{note}]")
        for k, v in r.items():
            if k == "meta":
                m = v[0]
                print(f"   zero-field rank {m['rank0']} (2N+1 = {2 * m['n'] + 1}), odd features {max(x['odd0'] for x in v):.1e}, noise cross block {max(x['noise_cross0'] for x in v):.1e}")
                continue
            verdict = "n/a" if v["n"] == 0 else ("PASS" if v["fail"] == 0 else "FAIL")
            if not k.startswith("(") and (esp is None or esp[0]):
                overall.setdefault(k, []).append(verdict)
            extra = f", skipped {v['skipped']}" if v.get("skipped") else ""
            print(f"   {k:22s} cells {v['n']:4d}  failing {v['fail']:3d}  worst {v['worst']:.4g}  threshold {v['tol']}{extra}  {verdict}")
    print("\nTrained readout (16000 training steps)")
    for name, v in tr.items():
        print(f"   {name}: informative cells {v['informative']}/{v['cells']}, failing {v['fail']}, worst deviation/tolerance {v['worst_over_tolerance']:.2f}, forbidden recoveries {v['forbidden_recovery']}")
    print("\nVerdict per prediction (FAIL if any system fails)")
    for k, v in overall.items():
        vv = [x for x in v if x != "n/a"]
        print(f"   {k:12s} {'n/a' if not vv else ('FAIL' if 'FAIL' in vv else 'PASS')}")
    if a.json:
        json.dump(dict(grid=res, trained=tr, thresholds=TOL), open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
