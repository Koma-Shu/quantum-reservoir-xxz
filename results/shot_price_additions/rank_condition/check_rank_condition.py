"""Exploratory check (pilot size, N = 5) of the rank condition (R) of the first-order lemma:
every direction that enters supp(rhobar_e) for lambda != 0 does so at order lambda^2.
XXZ reservoir of the main text, opposite fields, exact density matrices, T histories.
Run with OMP_NUM_THREADS=1 (a few seconds).
"""
import numpy as np, sys
from scipy.linalg import expm
I2 = np.eye(2); sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1., -1]).astype(complex)
def run(N, inputs, lam, T=600, washout=200, seed=0, Delta=0.5):
    d = 2 ** N
    def op(o, j):
        out = np.eye(1)
        for k in range(N): out = np.kron(out, o if k == j else I2)
        return out
    H = sum(0.25 * (op(sx, j) @ op(sx, j + 1) + op(sy, j) @ op(sy, j + 1) + Delta * op(sz, j) @ op(sz, j + 1)) for j in range(N - 1))
    H = H + lam * 0.25 * (op(sz, 0) - op(sz, N - 1))
    U = expm(-1j * H); rest = [j for j in range(N) if j not in inputs]
    perm = np.argsort(rest + list(inputs))
    u = np.random.default_rng([seed, 20261222]).uniform(-1, 1, T + washout)
    py = np.array([1, 1j]) / np.sqrt(2); rho = np.eye(d) / d; acc = np.zeros((d, d), complex)
    for t in range(T + washout):
        r = rho.reshape((2,) * (2 * N)); idx = list(range(2 * N))
        for j in inputs: idx[N + j] = idx[j]
        red = np.einsum(r, idx, [j for j in rest] + [N + j for j in rest]).reshape(2 ** len(rest), -1)
        v = expm(-1j * u[t] * sx / 2) @ py; ph = np.outer(v, v.conj()); full = red
        for _ in inputs: full = np.kron(full, ph)
        full = full.reshape((2,) * (2 * N)).transpose(list(perm) + [N + q for q in perm]).reshape(d, d)
        rho = U @ full @ U.conj().T
        if t >= washout: acc += rho
    return acc / T
def mirror(N):
    d = 2 ** N; W = np.zeros((d, d))
    for i in range(d):
        b = format(i, f'0{N}b'); W[int(b[::-1], 2), i] = 1
    return W
for inputs in [(1, 3), (0, 2, 4)]:
    N = 5; W = mirror(N); r0 = run(N, inputs, 0.0); p0 = np.linalg.eigvalsh(r0); rk0 = int((p0 > 1e-12).sum())
    print(f"inputs {inputs}: rank rhobar(0) = {rk0}, p_min = {p0[p0 > 1e-12].min():.2e}, mirror defect {np.abs(W @ r0 @ W - r0).max():.1e}")
    rows = []
    for lam in [1e-3, 2e-3, 4e-3]:
        r = run(N, inputs, lam); re_ = (r + W @ r @ W) / 2; pe = np.sort(np.linalg.eigvalsh(re_))
        rows.append(pe[:2 ** N - rk0] / lam ** 2)
        print(f"  lam={lam}: rank rhobar = {int((np.linalg.eigvalsh(r) > 1e-12).sum())}; kernel-sector eigenvalues of rhobar_e / lam^2: min {rows[-1].min():.3e} max {rows[-1].max():.3e}; number above 1e-12/lam^2: {int((pe[:2 ** N - rk0] > 1e-12).sum())}")
    rows = np.array(rows); nz = rows[0] > 1e-6 * rows[0].max()
    print(f"  directions with eigenvalue ~ lam^2 (stable ratio within 5%): {int((np.abs(rows[2][nz] / rows[0][nz] - 1) < 0.05).sum())} of {int(nz.sum())} non-zero; exactly zero: {int((~nz).sum())}; kernel dimension {2 ** N - rk0}")
