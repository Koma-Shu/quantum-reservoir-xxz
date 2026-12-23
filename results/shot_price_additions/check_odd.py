"""Independent checks of optimal_odd.py (reservoir N = 5, inputs (1,3), lam = 0.03)."""
import json
from functools import reduce
import numpy as np
from scipy.linalg import expm
import fmap as fm
import optimal_odd as o
from qrc_xxz import shot_price as sp

o.T = 1500
b = o.Family((1, 3), 0.03, 4)
m, out, rng = o.OddMetric(b), {}, np.random.default_rng(1)

# states: density-matrix propagation with explicit partial traces and matrix exponentials
U = expm(-1j * fm.hamiltonian(5, 0.03))
rho = np.eye(32) / 32
err = 0.0
for t, u in enumerate(b.u[:o.WASH + 50]):
    r = rho.reshape([2] * 10)
    red = np.einsum("abcdefbhdj->acefhj", r).reshape(8, 8)
    v = expm(-0.5j * u * fm.SX) @ np.array([1, 1j]) / np.sqrt(2)
    p = np.outer(v, v.conj())
    full = np.einsum("acefhj,bg,di->abcdefghij", red.reshape([2] * 6), p, p).reshape(32, 32)
    rho = U @ full @ U.conj().T
    if t >= o.WASH:
        err = max(err, np.abs(rho - b.rho[t - o.WASH]).max())
out["states_vs_density_matrix"] = float(err)

# Q norm by a direct solve in an explicit basis of odd observables
W = np.eye(32)[o.PERM]
basis = []
for i in range(32):
    for j in range(i, 32):
        for c in ((1,) if i == j else (1, 1j)):
            M = np.zeros((32, 32), complex)
            M[i, j], M[j, i] = c, np.conj(c)
            M = (M - W @ M @ W) / 2
            if np.abs(M).max() > 0:
                basis.append(M)
B = np.array(basis)
f = b.x @ o.flat(B).T
Q = np.einsum("aij,bji->ab", B @ b.bar_e, B, optimize=True).real
Q = (Q + Q.T) / 2 - np.outer(f.mean(0), f.mean(0))
c = sp.centred(f).T @ b.Y / o.T
F = np.sum(sp.centred(m.vectors(b.odd)).T @ b.Y / o.T * (sp.centred(m.vectors(b.odd)).T @ b.Y / o.T), axis=0)
Fd = np.array([ci @ np.linalg.pinv(Q, rcond=1e-10, hermitian=True) @ ci for ci in c.T])
out["odd_space_dimension"] = int(np.linalg.matrix_rank(o.flat(B)))
out["F_metric_vs_direct_relative"] = float(np.abs(F / Fd - 1).max())

# observable duality, projective sampling of one optimal observable, attainment at one copy
X = sp.centred(m.vectors(b.odd)).T @ b.Y / o.T
A = m.observable(X[:, 0])
g = b.feature(A)
out["duality"] = float(np.abs(g - m.vectors(b.odd) @ X[:, 0]).max() / g.std())
w, E = np.linalg.eigh(A)
p = np.einsum("ki,tkl,li->ti", E.conj(), b.rho, E, optimize=True).real.clip(0)
p /= p.sum(axis=1, keepdims=True)
out["shot_variance_vs_eigenbasis"] = float(abs(np.mean(p @ w ** 2 - (p @ w) ** 2) / b.shot_variance(A, g) - 1))
n = 5000
est = np.stack([rng.multinomial(n, p) @ w / n for _ in range(200)])
out["sampled_variance_ratio"] = float(np.mean(est.var(axis=0, ddof=1)) * n / b.shot_variance(A, g))
C1 = np.mean((g - g.mean()) * b.Y[:, 0]) ** 2 / (g.var() + b.shot_variance(A, g))
out["one_copy_capacity_over_F"] = float(C1 / F[0])

# product basis route against the reservoir code
tab = sp.setting_tables(5)
v = [b.setting(reduce(np.kron, [fm.ROT[k]] * 5), t) for k, t in zip("xyz", tab)]
out["product_features"] = float(np.abs(np.hstack([q[0] for q in v]) - b.F).max())
out["product_noise"] = float(max(np.abs(q[1] - b.V[s, s]).max() for q, s in zip(v, (slice(0, 5), slice(5, 10), slice(10, 19)))))
json.dump(out, open("results/check_odd.json", "w"), indent=1)
print(json.dumps(out, indent=1))
