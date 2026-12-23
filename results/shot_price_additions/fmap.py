"""Memoryless feature map with independent data features on a mirror-symmetric spin chain.

State:  rho(x) = U_lam |phi(x)><phi(x)| U_lam^dagger,  |phi(x)> = prod_j R_x(theta * a_j(x)) |+i>,
        U_lam = exp(-i tau (H_XXZ + lam/2 (S^z_0 - S^z_{N-1}))).
Stand-alone vectorised pure-state code; the shot accounting is the one of the paper: S shots per
setting (global X, Y and Z product bases), features X_j, Y_j, Z_j and Z_j Z_{j+1}.
"""
import numpy as np
from scipy.linalg import expm

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)
ROT = {"x": np.array([[1, 1], [1, -1]]) / np.sqrt(2), "y": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
       "z": np.eye(2)}


def site_op(o, j, n):
    return np.kron(np.kron(np.eye(2 ** j), o), np.eye(2 ** (n - 1 - j)))


def hamiltonian(n, lam=0.0, Delta=0.5, J=1.0):
    """XXZ chain with opposite z fields +-lam/2 on the end sites."""
    H = sum(J / 4 * (site_op(SX, j, n) @ site_op(SX, j + 1, n) + site_op(SY, j, n) @ site_op(SY, j + 1, n)
                     + Delta * site_op(SZ, j, n) @ site_op(SZ, j + 1, n)) for j in range(n - 1))
    return H + lam / 4 * (site_op(SZ, 0, n) - site_op(SZ, n - 1, n))


def product_states(angles):
    """(T, n) rotation angles -> (T, 2^n) product states of R_x(angle)|+i>."""
    c, s = np.cos(angles / 2), np.sin(angles / 2)
    q = np.stack([c + s, 1j * (c - s)], axis=2) / np.sqrt(2)
    psi = np.ones((len(angles), 1), complex)
    for j in range(angles.shape[1]):
        psi = (psi[:, :, None] * q[:, j, None, :]).reshape(len(angles), -1)
    return psi


def spins(n):
    return 1.0 - 2.0 * ((np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))) & 1)


class Readout:
    """A set of settings; each has a basis and a (2^n, features) table of outcome functions."""

    def __init__(self, n, kind):
        s, zz = spins(n), spins(n)[:, :-1] * spins(n)[:, 1:]
        self.n, self.kind = n, kind
        self.settings = {"full": [("x", s), ("y", s), ("z", np.hstack([s, zz]))],
                         "xz": [("x", s), ("z", s)],
                         "ext": [("x", np.hstack([s, zz])), ("y", np.hstack([s, zz])), ("z", np.hstack([s, zz]))]}[kind]
        self.p = sum(t.shape[1] for _, t in self.settings)
        refl = np.zeros((self.p, self.p))
        i = 0
        for _, t in self.settings:
            for w in ([n] if t.shape[1] == n else [n, n - 1]):
                refl[i:i + w, i:i + w] = np.eye(w)[::-1]
                i += w
        w, v = np.linalg.eigh(refl)
        self.Qe, self.Qo = v[:, w > 0], v[:, w < 0]


def evolve(angles, lam, n, tau=1.0, Delta=0.5):
    return product_states(angles) @ expm(-1j * tau * hamiltonian(n, lam, Delta)).T


def probabilities(psi, n):
    """dict basis -> (T, 2^n) outcome probabilities."""
    out = {}
    for b in "xyz":
        R = np.ones((1, 1))
        for _ in range(n):
            R = np.kron(R, ROT[b])
        p = np.abs(psi @ R.T) ** 2
        out[b] = p / p.sum(axis=1, keepdims=True)
    return out


def features(P, ro):
    return np.hstack([P[b] @ t for b, t in ro.settings])


def noise(P, F, ro):
    """Data-averaged single-shot covariance (block diagonal over settings)."""
    V, i = np.zeros((ro.p, ro.p)), 0
    for b, t in ro.settings:
        s = slice(i, i + t.shape[1])
        V[s, s] = (t * P[b].mean(axis=0)[:, None]).T @ t - F[:, s].T @ F[:, s] / len(F)
        i = s.stop
    return V


def readout_variance(P, F, ro, w):
    """(T,) single-shot variance of the readout w . f at every data point."""
    v, i = np.zeros(len(F)), 0
    for b, t in ro.settings:
        s = slice(i, i + t.shape[1])
        v += P[b] @ (t @ w[s]) ** 2 - (F[:, s] @ w[s]) ** 2
        i = s.stop
    return np.clip(v, 0, None)


def sample(P, S, ro, rng):
    return np.hstack([rng.multinomial(int(S), P[b]) @ t / S for b, t in ro.settings])


def centre(F):
    return F - F.mean(axis=0)


class Predictor:
    """Unlocking term from zero-field features and first-order responses only (nothing fitted).

    Phi_y(lam, S) = x r^T (1 + x Sigma)^-1 r,  x = S lam^2, blocks whitened with the zero-field noise;
    the cross noise between even and odd features enters through its first derivative V1.
    """

    def __init__(self, F0, F1, V0, V1, ro):
        Ve, Vo = ro.Qe.T @ V0 @ ro.Qe, ro.Qo.T @ V0 @ ro.Qo
        We = ro.Qe @ np.linalg.inv(np.linalg.cholesky(Ve)).T
        Wo = ro.Qo @ np.linalg.inv(np.linalg.cholesky(Vo)).T
        self.e, self.a = centre(F0) @ We, centre(F1) @ Wo
        T = len(F0)
        self.E, self.A, self.B = self.e.T @ self.e / T, self.a.T @ self.a / T, self.e.T @ self.a / T
        self.nu = We.T @ V1 @ Wo

    def sigma(self, S):
        Be = self.B + self.nu / S
        KB = np.linalg.solve(self.E + np.eye(len(self.E)) / S, Be)
        s = self.A - Be.T @ KB
        return (s + s.T) / 2, KB

    def base(self, y, S):
        c = self.e.T @ y / len(y)
        return float(c @ np.linalg.solve(self.E + np.eye(len(c)) / S, c))

    def phi(self, y, lam, S):
        x = S * lam ** 2
        s, KB = self.sigma(S)
        r = self.a.T @ y / len(y) - KB.T @ (self.e.T @ y / len(y))
        return float(x * r @ np.linalg.solve(np.eye(len(s)) + x * s, r))

    def naive(self, y, lam, S):
        x = S * lam ** 2
        c = self.a.T @ y / len(y)
        return float(x * c @ np.linalg.solve(np.eye(len(c)) + x * self.A, c))


def capacity(F, V, y, S):
    Fc = centre(F)
    c = Fc.T @ y / len(y)
    return float(c @ np.linalg.lstsq(Fc.T @ Fc / len(y) + V / S, c, rcond=1e-13)[0])


def standardise(y):
    return (y - y.mean()) / y.std()
