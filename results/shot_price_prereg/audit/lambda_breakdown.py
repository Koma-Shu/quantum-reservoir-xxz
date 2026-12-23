"""Worst H1 / H2 errors per lambda, and the identity that makes the lambda = h = 0.003 cells weak tests.

With central differences at +-h, F0 + h F1 + h^2 F2/2 = F(+h) identically (same for V).  At lambda = h the
predictors therefore receive the features of the very cell they predict; these cells test only the truncation
of the capacity functional at second order, not the extrapolation of the response from other data.
"""
import sys, json
import numpy as np
import audit_lib as al
cache = sys.argv[1]
out = {}
for N, layout, seeds, lams in ((9, (1, 3, 5, 7), (0, 1, 2), (0.003, 0.01, 0.03)), (9, (0, 2, 4, 6, 8), (0, 1, 2), (0.003, 0.01, 0.03)),
                               (11, (1, 3, 5, 7, 9), (0, 1, 2), (0.003, 0.01, 0.03)), (11, (0, 2, 4, 6, 8, 10), (0, 1, 2), (0.003, 0.01, 0.03))):
    name = f"N{N} {layout}"
    worst = {}
    ident = 0.0
    for seed in seeds:
        s = al.System(cache, N, layout, seed, "opposite")
        Fl, _ = s.load(0.003)
        ident = max(ident, np.abs((Fl - s.F0 - 0.003 * s.F1 - 0.003 ** 2 * s.F2 / 2)).max())
        for (sg, lam, S), c in s.cells(lams).items():
            if S < 99.9:
                continue
            for part in ("total", "d2"):
                v = c[part]
                w = worst.setdefault((lam, part), [0.0, 0.0, 0])
                if not (part == "d2" and v["U"] < 1e-5):
                    w[0] = max(w[0], abs(v["Phi"] - v["U"]) / v["U"])
                w[1] = max(w[1], abs(v["Psi"] - v["g"]) / max(abs(v["g"]), 0.05 * v["Phi"]))
                w[2] += 1
    out[name] = dict(identity_residual=float(ident), worst={f"{k[0]} {k[1]}": v for k, v in worst.items()})
    print(name, "max |F(h) - F0 - h F1 - h^2 F2/2| =", f"{ident:.1e}")
    for (lam, part), w in sorted(worst.items()):
        print(f"   lambda {lam:<6} {part:5s} cells {w[2]:3d}  worst H1 {w[0]:.2e}  worst H2 {w[1]:.2e}")
json.dump(out, open("out/lambda_breakdown.json", "w"), indent=1)
