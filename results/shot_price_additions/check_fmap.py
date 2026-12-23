"""Independent checks of fmap.py. Usage: PYTHONPATH=.:<reservoir package>/src python check_fmap.py"""
import itertools
import json
import numpy as np
from scipy.linalg import expm
import fmap as f
from qrc_xxz import shot_price as sp

rng, out, n = np.random.default_rng(5), {}, 5
X = rng.uniform(-1, 1, (40, 3))
orb, lam, tau = X[:, [0, 1, 2, 1, 0]], 0.37, 3.0
pauli = {"x": f.SX, "y": f.SY, "z": f.SZ}
ro = f.Readout(n, "ext")


def dense_state(a, lam):
    """Density matrix from single-qubit matrix exponentials and a Trotter-free dense exponential."""
    r = np.ones((1, 1), complex)
    ket = np.array([1, 1j]) / np.sqrt(2)
    for t in a:
        R = expm(-0.5j * t * f.SX)
        r = np.kron(r, R @ np.outer(ket, ket.conj()) @ R.conj().T)
    H = f.hamiltonian(n, 0.0).copy()
    H += lam / 2 * f.site_op(f.SZ / 2, 0, n) - lam / 2 * f.site_op(f.SZ / 2, n - 1, n)
    U = expm(-1j * tau * H)
    return U @ r @ U.conj().T


def dense_features(rho):
    v = []
    for b in "xyz":
        O = [f.site_op(pauli[b], j, n) for j in range(n)]
        v += [np.trace(rho @ o).real for o in O] + [np.trace(rho @ O[j] @ O[j + 1]).real for j in range(n - 1)]
    return np.array(v)


P = f.probabilities(f.evolve(orb, lam, n, tau), n)
F = f.features(P, ro)
out["features_vs_density_matrix"] = float(max(np.abs(dense_features(dense_state(a, lam)) - g).max() for a, g in zip(orb, F)))
r = sp.ShotReservoir(n_sites=n, Delta=0.5, tau=tau, theta=1.0, encoded_sites=range(n),
                     fields=sp.field_pattern(n, "opposite", lam), memoryless=True).simulate(orb)
full = f.Readout(n, "full")
Ff = f.features(P, full)
out["features_vs_reservoir_code"] = float(np.abs(r.F - Ff).max())
out["noise_vs_reservoir_code"] = float(np.abs(r.mean_covariance() - f.noise(P, Ff, full)).max())
# sampled covariance, one data point
one = {b: np.repeat(p[:1], 200000, axis=0) for b, p in P.items()}
smp = f.sample(one, 10, full, rng)
V1 = f.noise({b: p[:1] for b, p in P.items()}, Ff[:1], full)
out["sampled_covariance_max_abs_error"] = float(np.abs(np.cov(smp.T) * 10 - V1).max())
w = rng.normal(size=19)
out["readout_variance"] = float(abs(f.readout_variance(P, Ff, full, w)[0] - w @ V1 @ w))
# symmetry statements
W = np.zeros((32, 32))
for b in itertools.product((0, 1), repeat=n):
    W[int("".join(map(str, b[::-1])), 2), int("".join(map(str, b)), 2)] = 1
flip = np.ones((1, 1))
for _ in range(n):
    flip = np.kron(flip, expm(-0.5j * np.pi * f.SY))
r0 = dense_state(orb[0], 0)
out["trivial_action_mirror_defect"] = float(np.abs(W @ r0 @ W - r0).max())
RP = W @ flip
out["RP_covariance_defect_at_lam"] = float(np.abs(dense_state(-orb[0], lam) - RP @ dense_state(orb[0], lam) @ RP.conj().T).max())
free = rng.uniform(-1, 1, 5)
rf = dense_state(free, 0)
out["reversal_action_covariance_defect"] = float(np.abs(dense_state(free[::-1], 0) - W @ rf @ W).max())
big = rng.uniform(-1, 1, (20000, 5))
for name, a in (("orbit", big[:, [0, 1, 2, 1, 0]]), ("one_feature_per_site", big)):
    G = f.features(f.probabilities(f.evolve(a, 0.0, n, tau), n), full)
    out[f"odd_feature_rms_lam0_{name}"] = float(np.sqrt(np.mean((G @ full.Qo) ** 2)))
    out[f"even_feature_std_lam0_{name}"] = float((G @ full.Qe).std(axis=0).mean())
# predictor against the directly evaluated unlocking term
a, h = big[:, [0, 1, 2, 1, 0]], 0.003
y = f.standardise(np.sin(np.pi * big[:, 0]) * big[:, 1] + big[:, 2] ** 2)
rows = []
for kind in ("full", "xz"):
    q = f.Readout(n, kind)
    d = {}
    for l in (0, h, -h, 0.01, 0.03, 0.1):
        p = f.probabilities(f.evolve(a, l, n, tau), n)
        g = f.features(p, q)
        d[l] = g, f.noise(p, g, q)
    pr = f.Predictor(d[0][0], (d[h][0] - d[-h][0]) / (2 * h), d[0][1], (d[h][1] - d[-h][1]) / (2 * h), q)
    for l in (0.01, 0.03, 0.1):
        for S in (1e2, 1e3, 1e4, 1e5, 1e6):
            g, v = d[l]
            c = f.capacity(g, v, y, S)
            U = c - f.capacity(g @ q.Qe, q.Qe.T @ v @ q.Qe, y, S)
            rows.append(dict(readout=kind, lam=l, S=S, U=U, phi=pr.phi(y, l, S), naive=pr.naive(y, l, S),
                             gain=c - f.capacity(*d[0], y, S)))
            print(kind, l, "%.0e" % S, "U %.5f phi %.5f naive %.5f gain %.5f" % (U, rows[-1]["phi"], rows[-1]["naive"], rows[-1]["gain"]))
out["predictor_rows"] = rows
json.dump(out, open("results/check_fmap.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "predictor_rows"})
