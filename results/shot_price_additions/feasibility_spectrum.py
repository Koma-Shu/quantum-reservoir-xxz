"""Target-blind feasibility scan (data seed 990): spectrum of the unlocked block against evolution time.

No target function is evaluated here.  Output: largest eigenvalues of A (raw) and Sigma (after removing
the overlap) at S = 1e4, for the readouts 'full' and 'xz'.
"""
import json
import numpy as np
import fmap as f

X = np.random.default_rng(990).uniform(-1, 1, (20000, 3))
ang, h, out = X[:, [0, 1, 2, 1, 0]], 0.003, []
for tau in (1.0, 2.0, 3.0, 4.0, 5.0):
    P = {l: f.probabilities(f.evolve(ang, l, 5, tau), 5) for l in (0, h, -h)}
    for k in ("full", "xz"):
        ro = f.Readout(5, k)
        F = {l: f.features(p, ro) for l, p in P.items()}
        V = {l: f.noise(P[l], F[l], ro) for l in P}
        pr = f.Predictor(F[0], (F[h] - F[-h]) / (2 * h), V[0], (V[h] - V[-h]) / (2 * h), ro)
        a, s = np.linalg.eigvalsh(pr.A)[::-1][:4], np.linalg.eigvalsh(pr.sigma(1e4)[0])[::-1][:4]
        out.append(dict(tau=tau, readout=k, a=a.tolist(), sigma=s.tolist(), e_min=float(np.linalg.eigvalsh(pr.E)[0])))
        print(tau, k, "a", a.round(5), "sigma", s.round(6), "e_min %.1e" % out[-1]["e_min"])
json.dump(out, open("results/feasibility_spectrum.json", "w"), indent=1)
