"""Post hoc (not declared): population capacity of the regression target when a field is added on top of
the two alternatives without symmetry breaking, and for fields up to lam = 4."""
import json
import numpy as np
import feature_map_study as s
import fmap as f

X = np.random.default_rng(778).uniform(-1, 1, (50000, 3))
y, rows = f.standardise(s.targets(X)[:, 0]), []
for enc, m in (("orbit", s.ORBIT), ("asymmetric", s.ASYM)):
    for lam in (0.0, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0):
        P = f.probabilities(f.evolve(m(X), lam, 5, 3.0), 5)
        for k in ("full", "xz", "ext"):
            ro = f.Readout(5, k)
            F = f.features(P, ro)
            V = f.noise(P, F, ro)
            c = [f.capacity(F, V, y, S) for S in (1e2, 1e3, 1e4, 1e5, 1e6)]
            rows.append(dict(encoding=enc, lam=lam, readout=k, S=[1e2, 1e3, 1e4, 1e5, 1e6], capacity=c))
            print(enc, lam, k, np.round(c, 4))
json.dump(rows, open("results/posthoc_combination.json", "w"), indent=1)
