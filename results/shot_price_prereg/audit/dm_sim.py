"""Independent density-matrix simulation of the reset-input reservoirs of the registration.

Written from Sections 2, 3 and 7 of PREREGISTRATION.md (and the resolutions of wording listed in
EXTENSIONS.md, Section 6).  No code of the package is imported.

Conventions: site 0 is the most significant bit; outcome value +1 for bit 0.  One time step:
  1. every input qubit is traced out and replaced by exp(-i theta u X / 2) |+i>,
  2. the step unitary is applied,
  3. the state is read: X, Y, Z on all sites, ZZ on neighbours (features), and the full outcome
     distributions of the three product bases (for the single-shot covariance and for sampling).
"""
import numpy as np
from scipy.linalg import expm

I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)
SWAP = np.eye(4)[[0, 2, 1, 3]].astype(complex)


def embed(N, site, op):
    """Operator on `site` (and following sites if op is larger than 2x2)."""
    k = int(np.log2(op.shape[0]))
    return np.kron(np.kron(np.eye(2 ** site), op), np.eye(2 ** (N - site - k)))


def zfield(N, hz):
    return sum(h * embed(N, j, PZ / 2) for j, h in enumerate(hz))


def bond(J, D):
    return J * (np.kron(PX, PX) + np.kron(PY, PY) + D * np.kron(PZ, PZ)) / 4


def opposite(N, lam):
    h = np.zeros(N); h[0], h[-1] = lam / 2, -lam / 2
    return h


def step_unitary(model, N, lam, kind="opposite", tau=1.0, g=1.0):
    hz = opposite(N, lam) if kind == "opposite" else np.eye(N)[0] * lam
    if model == "xxz":
        H = sum(embed(N, j, bond(1.0, 0.5)) for j in range(N - 1)) + zfield(N, hz)
        return expm(-1j * tau * H)
    if model == "randxxz":
        rng = np.random.default_rng(20261223)
        J, D = np.zeros(N - 1), np.zeros(N - 1)
        for j in range((N - 1) // 2):
            xi = rng.uniform(-1, 1); eta = rng.uniform(-1, 1)
            J[j] = J[N - 2 - j] = 1 + 0.3 * xi
            D[j] = D[N - 2 - j] = 0.5 * (1 + 0.3 * eta)
        H = sum(embed(N, j, bond(J[j], D[j])) for j in range(N - 1)) + zfield(N, hz)
        return expm(-1j * tau * H)
    if model == "tfim":
        H = sum(embed(N, j, np.kron(PZ, PZ)) for j in range(N - 1)) + g * sum(embed(N, j, PX) for j in range(N)) + zfield(N, hz)
        return expm(-1j * tau * H)
    if model == "brickwork":
        assert N % 2 == 0
        rng = np.random.default_rng(20261224)
        nb, c = N - 1, (N - 2) // 2                       # bonds 0..N-2, centre bond c
        Hb = {}
        for j in range(c + 1):
            M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            h = (M + M.conj().T) / 2
            Hb[j] = h / np.linalg.norm(h, 2)
        Hb[c] = (Hb[c] + SWAP @ Hb[c] @ SWAP) / 2
        gate = {j: expm(-1j * Hb[j]) for j in range(c + 1)}
        for j in range(c):
            gate[nb - 1 - j] = SWAP @ gate[j] @ SWAP
        U = np.eye(2 ** N, dtype=complex)
        for layer in (range(0, nb, 2), range(1, nb, 2)):
            for j in layer:
                U = embed(N, j, gate[j]) @ U
        rot = expm(-1j * lam / 4 * (embed(N, 0, PZ) - embed(N, N - 1, PZ)))
        return rot @ U
    raise ValueError(model)


def basis_rotations(N):
    """Unitaries that map the X and Y product eigenbases to the computational basis."""
    rx = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    ry = np.array([[1, -1j], [1, 1j]], dtype=complex) / np.sqrt(2)
    out = []
    for r in (rx, ry):
        R = np.ones((1, 1), dtype=complex)
        for _ in range(N):
            R = np.kron(R, r)
        out.append(R)
    return out


def outcome_tables(N):
    s = 1.0 - 2.0 * ((np.arange(2 ** N)[:, None] >> (N - 1 - np.arange(N))) & 1)
    return [s, s, np.hstack([s, s[:, :-1] * s[:, 1:]])]


class Reservoir:
    def __init__(self, U, N, inputs, theta=1.0):
        self.U, self.N, self.inp, self.theta = U, N, list(inputs), theta
        self.rest = [s for s in range(N) if s not in self.inp]
        order = self.rest + self.inp
        self.perm = order + [N + s for s in order]
        self.inv = list(np.argsort(self.perm))
        self.Rx, self.Ry = basis_rotations(N)
        self.tabs = outcome_tables(N)

    def initial(self, rest_state=None):
        plus_i = np.array([1, 1j]) / np.sqrt(2)
        psi = np.ones(1, dtype=complex)
        for _ in range(self.N):
            psi = np.kron(psi, plus_i)
        return np.outer(psi, psi.conj())

    def reset(self, rho, u):
        N, nr, ni = self.N, len(self.rest), len(self.inp)
        t = rho.reshape([2] * (2 * N)).transpose(self.perm).reshape(2 ** nr, 2 ** ni, 2 ** nr, 2 ** ni)
        sig = np.einsum("aibi->ab", t)
        a = self.theta * u
        q = (np.cos(a / 2) * I2 - 1j * np.sin(a / 2) * PX) @ (np.array([1, 1j]) / np.sqrt(2))
        phi = np.ones(1, dtype=complex)
        for _ in range(ni):
            phi = np.kron(phi, q)
        new = np.einsum("ab,i,j->aibj", sig, phi, phi.conj())
        return new.reshape([2] * (2 * N)).transpose(self.inv).reshape(2 ** N, 2 ** N)

    def step(self, rho, u):
        rho = self.reset(rho, u)
        return self.U @ rho @ self.U.conj().T

    def distributions(self, rho):
        px = np.einsum("ij,ij->i", self.Rx @ rho, self.Rx.conj()).real
        py = np.einsum("ij,ij->i", self.Ry @ rho, self.Ry.conj()).real
        pz = np.diagonal(rho).real
        return np.stack([p / p.sum() for p in (px, py, pz)])

    def run(self, u, washout, keep_p=True, rho=None):
        """Features (T, 4N-1), mean single-shot covariance and (optionally) distributions (T, 3, 2^N)."""
        N = self.N
        rho = self.initial() if rho is None else rho
        F, P = [], []
        Pbar = np.zeros((3, 2 ** N))
        for t, ut in enumerate(u):
            rho = self.step(rho, ut)
            if t >= washout:
                p = self.distributions(rho)
                F.append(np.concatenate([p[k] @ self.tabs[k] for k in range(3)]))
                Pbar += p
                if keep_p:
                    P.append(p)
        F = np.array(F)
        Pbar /= len(F)
        nf = 4 * N - 1
        V = np.zeros((nf, nf))
        sl = [slice(0, N), slice(N, 2 * N), slice(2 * N, nf)]
        for k in range(3):
            second = (self.tabs[k] * Pbar[k][:, None]).T @ self.tabs[k]       # history mean of E[t t^T]
            V[sl[k], sl[k]] = second - F[:, sl[k]].T @ F[:, sl[k]] / len(F)   # minus history mean of m m^T
        return F, V, (np.array(P) if keep_p else None), rho


def input_sequence(seed, n):
    return np.random.default_rng([seed, 20261222]).uniform(-1, 1, n)
