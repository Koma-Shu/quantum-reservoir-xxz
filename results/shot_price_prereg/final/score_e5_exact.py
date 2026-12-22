"""Rows H1, H2, P3 and the check K8 of one generality system with the exact side in decimal arithmetic.

Usage:  PYTHONPATH=REPO/src python3 score_e5_exact.py SCORE_PY OUT REPO --system "N8 (0,2,5,7) brickwork" [--digits 70] [--json FILE]

Why.  The exact quantities of a cell are differences of two capacities of order ten:
    U = tr[(G + V/S)^-1 G] - tr[(G_ee + V_ee/S)^-1 G_ee],        g = C(lambda, S) - C(0, S).
In double precision each capacity carries a rounding error that grows with S (about 1e-9 at S = 1e7 and 5e-8 at
S = 1e9 for 23 features).  Where the unlocking term itself is that small, the registered relative errors and the
sign of U measure the rounding error and not the predictors.

What is done.  The cached features F and shot covariances V of the system and the targets are taken as they are
(binary numbers, converted without rounding).  Gram matrices, block covariances, inverses and traces are repeated
with ``--digits`` decimal digits, for the total and for the cross-fitted degree-2 targets, with the formulas of
score.py and of the grid stage.  The predictors Phi, Psi and the naive law are NOT recomputed: they stay the
double-precision numbers of the frozen code.  The frozen ``score.score`` is then applied twice to the same cells,
once with the stored exact side and once with the decimal one.  Thresholds, cells, skip rules and the definition of
every row are those of score.py (its sha256 is checked); nothing can be set here except the number of digits.

The even block uses the basis e_i + e_mirror(i) with integer entries; a capacity does not depend on the basis.
"""
import argparse, glob, json, sys
from decimal import Decimal as D, getcontext
from operator import mul
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_e5 import K8_FLOOR, load_score, make_admitted

ROWS = ("H1 total", "H1 d2", "H2 total", "H2 d2", "P3")


def dot(a, b):
    return sum(map(mul, a, b))


def columns(A):
    """Columns of a float array as lists of Decimal (exact conversion)."""
    return [[D(float(x)) for x in col] for col in np.asarray(A).T]


def centre(cols):
    return [[x - m for x in c] for c, m in ((c, sum(c) / len(c)) for c in cols)]


def inverse(A):
    """Gauss-Jordan with partial pivoting."""
    n = len(A)
    M = [list(r) + [D(int(i == k)) for k in range(n)] for i, r in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        piv = M[i][i]
        M[i] = [x / piv for x in M[i]]
        for r in range(n):
            if r != i and M[r][i] != 0:
                f = M[r][i]
                M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [r[n:] for r in M]


def frob(A, B):
    """tr(A B^T) = sum_ij A_ij B_ij."""
    return sum(dot(a, b) for a, b in zip(A, B))


def even_basis(n_sites):
    """Integer basis vectors e_i + e_mirror(i) of the mirror-even feature combinations (rows)."""
    n, nf = n_sites, 4 * n_sites - 1
    image = [b * n + n - 1 - i for b in range(3) for i in range(n)] + [3 * n + n - 2 - i for i in range(n - 1)]
    rows = []
    for i in range(nf):
        if image[i] >= i:
            v = [D(0)] * nf
            v[i] = v[image[i]] = D(1)
            rows.append(v)
    return rows


def compress(Q, A):
    """Q A Q^T for the rows Q."""
    QA = [[dot(q, col) for col in zip(*A)] for q in Q]
    return [[dot(r, q) for q in Q] for r in QA]


class Exact:
    """Exact-side quantities of one cached simulation: G, V, and c c^T summed over the degree-2 targets."""

    def __init__(self, F, V, Y, Q, n_blocks=10):
        T = len(F)
        cols = centre(columns(F))
        self.G = [[dot(a, b) / T for b in cols] for a in cols]
        self.V = [[D(float(x)) for x in r] for r in np.asarray(V)]
        Tb = T - T % n_blocks
        m = Tb // n_blocks
        fc, yc = centre(columns(F[:Tb])), centre(columns(Y[:Tb]))
        cb = [[[dot(f[k * m:(k + 1) * m], y[k * m:(k + 1) * m]) / m for y in yc] for f in fc] for k in range(n_blocks)]
        mean = [[sum(c[i][j] for c in cb) / n_blocks for j in range(len(yc))] for i in range(len(fc))]
        outer = lambda c: [[dot(a, b) for b in c] for a in c]
        self.W_full = outer(mean)                                   # in-sample: sum_y c c^T
        blocks = [outer(c) for c in cb]
        self.W_diag = [[sum(w[i][j] for w in blocks) for j in range(len(fc))] for i in range(len(fc))]
        self.K, self.Q = n_blocks, Q
        self.Ge, self.Ve = compress(Q, self.G), compress(Q, self.V)
        self.We_full, self.We_diag = compress(Q, self.W_full), compress(Q, self.W_diag)
        self.memo = {}

    def cell(self, S):
        """(total capacity, even-block total, cross-fitted degree-2 capacity, even-block degree-2 capacity) at S."""
        key = float(S)
        if key not in self.memo:
            s, out = D(key), []
            for G, V, Wf, Wd in ((self.G, self.V, self.W_full, self.W_diag), (self.Ge, self.Ve, self.We_full, self.We_diag)):
                M = inverse([[g + v / s for g, v in zip(gr, vr)] for gr, vr in zip(G, V)])
                K = self.K
                out += [frob(M, G), (K * K * frob(M, Wf) - frob(M, Wd)) / (K * (K - 1))]
            self.memo[key] = (out[0], out[2], out[1], out[3])
        return self.memo[key]


def exact_cells(score, study, out, cfg):
    """{(lam, S): (U_total, g_total, U_d2, g_d2)} of one grid file, keys as in score.cell_key."""
    a = argparse.Namespace(**{k: v for k, v in cfg.items() if k not in ("layout", "seed", "kind")}, out=Path(out))
    enc, seed, kind = tuple(cfg["layout"]), cfg["seed"], cfg["kind"]
    u, X = study.inputs(a, enc, seed)
    Y = study.target_sets(a, u, X)[2]
    Q = even_basis(a.n_sites)

    def load(lam):
        name = "zero" if lam == 0 else f"{kind}_{lam:+g}"
        z = np.load(Path(out) / "cache" / f"{study.tag(a, enc, seed)}_{name}.npz")
        return Exact(z["F"], z["V"], Y, Q)

    zero, res = load(0.0), {}
    for lam in cfg["lams"]:
        e = load(lam)
        for _, S in study.shot_cells(a, abs(lam)):
            t, te, d, de = e.cell(S)
            t0, _, d0, _ = zero.cell(S)
            res[(round(abs(lam), 9), float(f"{S:.6g}"))] = tuple(float(x) for x in (t - te, t - t0, d - de, d - d0))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("score_py"); ap.add_argument("out"); ap.add_argument("repo")
    ap.add_argument("--system", required=True, help='name as printed by score.py, e.g. "N8 (0,2,5,7) brickwork"')
    ap.add_argument("--digits", type=int, default=70)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    getcontext().prec = a.digits
    score = load_score(a.score_py)
    study = score.load_study(a.repo)
    score.admitted = make_admitted(score, study)
    n = int(a.system.split(" ")[0][1:])
    systems = score.collect(a.out, study, {n})
    if a.system not in systems:
        raise SystemExit(f"no system {a.system!r}; found: {', '.join(systems)}")
    double = systems[a.system]
    exact = dict(double, opposite=[dict(c, total=dict(c["total"]), d2=dict(c["d2"])) for c in double["opposite"]])
    for f in sorted(glob.glob(str(Path(a.out) / "grid_*.json"))):
        cfg = json.load(open(f))["config"]
        name = f"N{cfg['n_sites']} ({','.join(map(str, cfg['layout']))})" + (" memoryless" if cfg.get("memoryless") else "") \
            + (f" {cfg['model']}" if cfg.get("model") else "")
        if name != a.system or cfg["kind"] != "opposite":
            continue
        new = exact_cells(score, study, a.out, cfg)
        for c in exact["opposite"]:
            if c["seed"] == cfg["seed"]:
                c["total"]["U"], c["total"]["g"], U2, c["d2"]["g"] = new[(c["lam"], c["S"])]
                if "U" in c["d2"]:
                    c["d2"]["U"] = U2
    res = {tag: score.score({a.system: s})[a.system] for tag, s in (("double", double), ("decimal", exact))}
    esp = res["double"]["esp"]
    note = "no echo-state file" if esp is None else f"echo-state distance at 300 steps {esp[1]:.1e}: " + ("admitted" if esp[0] else "NOT ADMITTED")
    print(f"{a.system}   [{note}]   exact side with {a.digits} decimal digits against double precision")
    for tag, r in res.items():
        print(f" {tag}")
        for k in ROWS:
            v = r[k]
            verdict = "n/a" if v["n"] == 0 else ("PASS" if v["fail"] == 0 else "FAIL")
            extra = f", skipped {v['skipped']}" if v.get("skipped") else ""
            print(f"   {k:10s} cells {v['n']:4d}  failing {v['fail']:3d}  worst {v['worst']:.4g}  threshold {v['tol']}{extra}  {verdict}")
        U = [c["total"]["U"] for c in (double if tag == "double" else exact)["opposite"]]
        below = sum(u <= K8_FLOOR for u in U)
        r["K8"] = dict(n=len(U), smallest=min(U), fail=below)
        print(f"   K8         cells {len(U):4d}  at or below {K8_FLOOR:g}: {below:3d}  smallest U {min(U):.4e}  {'PASS' if below == 0 else 'VIOLATED'}")
    diff = [(abs(x["total"][q] - y["total"][q]), x["lam"], x["S"], q) for x, y in zip(double["opposite"], exact["opposite"]) for q in ("U", "g")]
    d, lam, S, q = max(diff)
    print(f" largest difference of the two evaluations (total): {d:.2e} in {q} at lambda = {lam:g}, S = {S:.4g}")
    if a.json:
        keep = lambda r: {k: r[k] for k in (*ROWS, "K8")}
        json.dump(dict(system=a.system, digits=a.digits, double=keep(res["double"]), decimal=keep(res["decimal"]),
                       cells=[dict(seed=c["seed"], lam=c["lam"], S=c["S"], total=c["total"], d2=c["d2"]) for c in exact["opposite"]]),
                  open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
