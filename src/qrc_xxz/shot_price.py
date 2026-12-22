"""Shot-resolved capacity of a (nearly) mirror-symmetric quantum reservoir.

Shot accounting
---------------
Restart protocol.  For every time step the input history is replayed and the state is measured in
three *settings*, the global product bases X, Y and Z.  ``S`` always means shots **per setting per
time step**, so ``n = 3 S`` copies of the state are consumed per time step (the cost of replaying the
history is not included).  X-basis shots give the N estimators of <X_i>, Y-basis shots <Y_i>, and the
*same* Z-basis shots give <Z_i> and the N-1 nearest-neighbour <Z_i Z_{i+1}>.  Estimators from one
setting are correlated, estimators from different settings are independent.
Feature order: x (N), y (N), z (N), zz (N-1).

Population capacity
-------------------
With G = Cov(f), Vbar = history-averaged single-shot covariance, c_y = Cov(f, y):
``C_y(S) = c_y^T (G + Vbar/S)^{-1} c_y``.  "Total" is the sum over a complete orthonormal set of
zero-mean targets, ``C_tot(S) = tr[(G + Vbar/S)^{-1} G]``.

Finite T.  All averages are taken over T simulated histories.  The total then refers to the function
space of the *empirical* measure on these T histories, i.e. the (T-1)-dimensional space of zero-mean
vectors in R^T, not to L^2 of the input law.  Every matrix identity and every inequality used here
holds exactly for that empirical measure.  The value converges to the population value with an error
O(p/T) (p = number of features).  For individual targets the in-sample value c^T M c is biased upwards
by about tr(M G)/T per target; ``quad_capacity`` therefore also returns a block cross-fitted value.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import Iterable, Mapping, Sequence

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, solve_triangular

from .hamiltonian import xxz_defect_sector_hamiltonian
from .reservoir import _BASIS_ROTATION, BlockPropagator, ExactResetQRC
from .step_models import DensePropagator, step_unitary

N_SETTINGS = 3


# ---------------------------------------------------------------------------------------------
# exact channel with an arbitrary z-field pattern
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _field_sector_eigs(n_sites: int, J: float, Delta: float, fields: tuple):
    blocks = []
    h = np.asarray(fields, dtype=float)
    for n_up in range(n_sites + 1):
        H, states = xxz_defect_sector_hamiltonian(n_sites, J, Delta, 0.0, n_up, defect_site=0)
        bits = (np.asarray(states)[:, None] >> (n_sites - 1 - np.arange(n_sites))) & 1
        E, V = eigh(H + np.diag((0.5 - bits) @ h))
        blocks.append((np.asarray(states, dtype=np.int64), E, V))
    return tuple(blocks)


class FieldPropagator(BlockPropagator):
    """``exp(-i tau (H_XXZ + sum_j h_j S^z_j))`` for an arbitrary site pattern ``h``."""

    def __init__(self, n_sites: int, J: float, Delta: float, fields: Sequence[float], tau: float):
        self.n_sites = n_sites
        fields = tuple(float(x) for x in fields)
        if len(fields) != n_sites:
            raise ValueError("fields must have one entry per site")
        self.blocks = [(idx, V, np.exp(-1j * E * tau))
                       for idx, E, V in _field_sector_eigs(n_sites, float(J), float(Delta), fields)]


def spin_table(n_sites: int) -> np.ndarray:
    """(2^N, N) table of eigenvalues +-1 of a bit string."""
    return 1.0 - 2.0 * ((np.arange(2 ** n_sites)[:, None] >> (n_sites - 1 - np.arange(n_sites))) & 1)


def setting_tables(n_sites: int) -> list[np.ndarray]:
    """Single-shot outcome vectors (2^N, features) of the three settings x, y, z(+zz)."""
    s = spin_table(n_sites)
    return [s, s, np.hstack([s, s[:, :-1] * s[:, 1:]])]


@dataclass
class ShotReservoir(ExactResetQRC):
    """``ExactResetQRC`` with an arbitrary field pattern that also records outcome distributions.

    ``fields``          z field per site (multiplies S^z = sigma^z/2); ``None`` = zero field.
    ``keep_states``     also store the low-rank factors A_t with rho_t = A_t A_t^dagger.
    ``memoryless``      restart from the fixed initial state before *every* input: the
                        memoryless feature map / extreme-learning-machine special case.
    ``model``           "xxz" or one of ``step_models.MODELS``; ``tfim_g`` is the field g of "tfim".
    ``fields_x``        transverse field per site (multiplies the Pauli matrix X); ``None`` = none.
                        The XXZ chain without it uses the block propagator, everything else a dense unitary.
    """

    fields: Sequence[float] | None = None
    keep_states: bool = False
    memoryless: bool = False
    model: str = "xxz"
    tfim_g: float = 1.0
    fields_x: Sequence[float] | None = None

    def __post_init__(self):
        super().__post_init__()
        if tuple(self.readout) != ("x", "y", "z", "zz"):
            raise ValueError("ShotReservoir uses the fixed readout ('x','y','z','zz')")
        f = np.zeros(self.n_sites) if self.fields is None else np.asarray(self.fields, float)
        self.fields = tuple(f)
        if self.model == "xxz" and self.fields_x is None:
            self.U = FieldPropagator(self.n_sites, self.J, self.Delta, f, self.tau)
        else:
            self.U = DensePropagator(step_unitary(self.model, self.n_sites, f, self.tau, J=self.J, Delta=self.Delta,
                                                  g=self.tfim_g, fields_x=self.fields_x))
        self._tables = setting_tables(self.n_sites)
        h1 = self.n_sites // 2
        self._half = {}
        for b in "xy":
            R = []
            for m in (h1, self.n_sites - h1):
                r = np.ones((1, 1), dtype=complex)
                for _ in range(m):
                    r = np.kron(r, _BASIS_ROTATION[b])
                R.append(r)
            self._half[b] = R
        self._probs: list = []
        self._states: list = []

    def _measure(self, states, probs) -> np.ndarray:
        A = np.stack(states, axis=1) * np.sqrt(np.asarray(probs))
        P = [np.sum(np.abs(self._rotate(A, b)) ** 2, axis=1) for b in "xyz"]
        P = [p / p.sum() for p in P]
        self._probs.append(np.stack(P))
        if self.keep_states:
            self._states.append(A)
        return np.concatenate([p @ t for p, t in zip(P, self._tables)])

    def _rotate(self, A, b):
        if b == "z":
            return A
        L, R = self._half[b]
        k = A.shape[1]
        t = L @ A.reshape(L.shape[0], -1)
        return np.einsum("ij,ajk->aik", R, t.reshape(L.shape[0], R.shape[0], k), optimize=True).reshape(-1, k)

    def simulate(self, inputs: np.ndarray, washout: int = 0) -> "ShotRecord":
        """``inputs``: (T,) broadcast to every input site, or (T, n_in)."""
        u = np.asarray(inputs, float)
        if u.ndim == 1:
            u = np.repeat(u[:, None], len(self.encoded_sites), axis=1)
        self._probs, self._states = [], []
        if self.memoryless:
            F = np.vstack([self.transform_sequence(row[None, :]) for row in u])
        else:
            F = self.transform_sequence(u)
        P = np.array(self._probs[washout:])
        A = self._states[washout:] if self.keep_states else None
        self._probs, self._states = [], []
        return ShotRecord(self.n_sites, F[washout:], P, A)


@dataclass
class ShotRecord:
    """Exact features, outcome distributions (T, 3, 2^N) and optional state factors."""

    n_sites: int
    F: np.ndarray
    P: np.ndarray
    A: list | None = None

    def slices(self):
        n = self.n_sites
        return [slice(0, n), slice(n, 2 * n), slice(2 * n, 4 * n - 1)]

    def history_covariance(self, t: int) -> np.ndarray:
        """Exact single-shot covariance of all estimators for history ``t``."""
        nf = 4 * self.n_sites - 1
        V = np.zeros((nf, nf))
        for k, (sl, tab) in enumerate(zip(self.slices(), setting_tables(self.n_sites))):
            p = self.P[t, k]
            m = p @ tab
            V[sl, sl] = (tab * p[:, None]).T @ tab - np.outer(m, m)
        return V

    def mean_covariance(self) -> np.ndarray:
        """History average of ``history_covariance`` (computed without the loop)."""
        nf = 4 * self.n_sites - 1
        V = np.zeros((nf, nf))
        Pbar = self.P.mean(axis=0)
        for k, (sl, tab) in enumerate(zip(self.slices(), setting_tables(self.n_sites))):
            m = self.F[:, sl]
            V[sl, sl] = (tab * Pbar[k][:, None]).T @ tab - m.T @ m / len(m)
        return V

    def sample(self, S: int, rng: np.random.Generator) -> np.ndarray:
        """One multinomial draw of all estimators with ``S`` shots per setting per time step."""
        out = []
        for k, tab in enumerate(setting_tables(self.n_sites)):
            p = self.P[:, k] / self.P[:, k].sum(axis=1, keepdims=True)
            out.append(rng.multinomial(int(S), p) @ tab / S)
        return np.hstack(out)


# ---------------------------------------------------------------------------------------------
# targets and capacities
# ---------------------------------------------------------------------------------------------
def delay_targets(u: np.ndarray, degree: int, delays: Iterable[int] = range(1, 9), washout: int = 0) -> np.ndarray:
    """Products of normalised Legendre polynomials of delayed inputs, total degree ``degree``.

    Columns are centred and scaled to unit variance on the retained sample.  ``washout`` must be at
    least the largest delay.
    """
    delays = list(delays)
    if washout < max(delays):
        raise ValueError("washout must cover the largest delay")
    cols = np.stack([np.roll(u, k) for k in delays], axis=1)[washout:]
    return product_targets(cols, degree)


def product_targets(X: np.ndarray, degree: int) -> np.ndarray:
    """Same for arbitrary i.i.d. uniform[-1,1] coordinates ``X`` (T, d)."""
    out = []
    for combo in combinations_with_replacement(range(X.shape[1]), degree):
        y = np.ones(len(X))
        for k in set(combo):
            m = combo.count(k)
            y = y * legendre.legval(X[:, k], [0] * m + [1])
        y = y - y.mean()
        out.append(y / y.std())
    return np.stack(out, axis=1)


def centred(F: np.ndarray) -> np.ndarray:
    return F - F.mean(axis=0)


def gram(F: np.ndarray) -> np.ndarray:
    Fc = centred(F)
    return Fc.T @ Fc / len(Fc)


def block_covariances(F: np.ndarray, Y: np.ndarray, n_blocks: int = 10) -> np.ndarray:
    """(n_blocks, features, targets): Cov(f, y) on equal contiguous blocks (mean = full-sample value)."""
    T = len(F) - len(F) % n_blocks
    Fc, Yc = centred(F[:T]), Y[:T] - Y[:T].mean(axis=0)
    m = T // n_blocks
    return np.stack([Fc[k * m:(k + 1) * m].T @ Yc[k * m:(k + 1) * m] / m for k in range(n_blocks)])


def quad_capacity(M: np.ndarray, cb: np.ndarray) -> tuple[float, float]:
    """Sum over targets of c^T M c: ``(in-sample, cross-fitted)``.

    The cross-fitted value averages c_j^T M c_k over distinct blocks j != k, which removes the
    O(1/T) noise bias of the squared covariance.  (M itself is estimated on the full sample.)
    """
    K = len(cb)
    c = cb.mean(axis=0)
    full = float(np.sum(c * (M @ c)))
    diag = float(sum(np.sum(ck * (M @ ck)) for ck in cb))
    return full, (K * K * full - diag) / (K * (K - 1))


def resolvent(G: np.ndarray, V: np.ndarray, S: float) -> np.ndarray:
    M = np.linalg.inv(G + V / S)
    return (M + M.T) / 2


def total_capacity(G: np.ndarray, V: np.ndarray, S: float) -> float:
    return float(np.trace(cho_solve(cho_factor(G + V / S), G)))


# ---------------------------------------------------------------------------------------------
# mirror symmetry and the unlocking formula (Theorem 3)
# ---------------------------------------------------------------------------------------------
def mirror_bases(n_sites: int) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal bases (columns) of mirror-even and mirror-odd feature combinations."""
    n, nf = n_sites, 4 * n_sites - 1
    P = np.zeros((nf, nf))
    for b in range(3):
        for i in range(n):
            P[b * n + i, b * n + n - 1 - i] = 1
    for i in range(n - 1):
        P[3 * n + i, 3 * n + n - 2 - i] = 1
    w, v = np.linalg.eigh(P)
    return v[:, w > 0], v[:, w < 0]


@dataclass
class UnlockingFormula:
    """Theorem 3 from zero-field features, their first-order response and the zero-field noise.

    ``F0`` features at zero field, ``F1`` derivative with respect to the field strength, ``V0``
    history-averaged single-shot covariance at zero field.
    """

    F0: np.ndarray
    F1: np.ndarray
    V0: np.ndarray
    Qe: np.ndarray
    Qo: np.ndarray

    def __post_init__(self):
        Ve, Vo = self.Qe.T @ self.V0 @ self.Qe, self.Qo.T @ self.V0 @ self.Qo
        self.noise_cross = float(np.abs(self.Qe.T @ self.V0 @ self.Qo).max())
        Le, Lo = cholesky(Ve, lower=True), cholesky(Vo, lower=True)
        # whitened coordinates: e = F0 We, a = F1 Wo
        self.We = solve_triangular(Le, self.Qe.T, lower=True).T
        self.Wo = solve_triangular(Lo, self.Qo.T, lower=True).T
        self.e, self.a = centred(self.F0) @ self.We, centred(self.F1) @ self.Wo
        T = len(self.e)
        self.E, self.A, self.B = self.e.T @ self.e / T, self.a.T @ self.a / T, self.e.T @ self.a / T

    def covariances(self, Y: np.ndarray, n_blocks: int = 10) -> np.ndarray:
        """Blockwise covariances of (e, a) with the targets."""
        return block_covariances(np.hstack([self.e, self.a]), Y, n_blocks)

    def schur(self, S: float):
        eps = 1.0 / S
        I = np.eye(len(self.E))
        KB = np.linalg.solve(self.E + eps * I, self.B)
        Sig = self.A - self.B.T @ KB
        Sigt = self.A - KB.T @ (self.E + 2 * eps * I) @ KB
        return (Sig + Sig.T) / 2, (Sigt + Sigt.T) / 2, KB

    def total_gain(self, lam: float, S: float) -> float:
        x = S * lam ** 2
        Sig, Sigt, _ = self.schur(S)
        return float(x * np.trace(np.linalg.solve(np.eye(len(Sig)) + x * Sig, Sigt)))

    def gain_form(self, lam: float, S: float) -> np.ndarray:
        """Matrix M with  gain_y = c^T M c,  c = Cov((e, a), y)."""
        x = S * lam ** 2
        Sig, _, KB = self.schur(S)
        R = np.hstack([-KB.T, np.eye(len(Sig))])
        return x * R.T @ np.linalg.solve(np.eye(len(Sig)) + x * Sig, R)

    def naive_total(self, lam: float, S: float) -> float:
        """Same law with the raw covariance A instead of the Schur complement."""
        s = S * lam ** 2 * np.linalg.eigvalsh(self.A)
        return float(np.sum(s / (1 + s)))

    def naive_form(self, lam: float, S: float) -> np.ndarray:
        x = S * lam ** 2
        ne, no = len(self.E), len(self.A)
        M = np.zeros((ne + no, ne + no))
        M[ne:, ne:] = x * np.linalg.inv(np.eye(no) + x * self.A)
        return M


class CorrectedFormula(UnlockingFormula):
    """Unlocking formula with every O(lam^2) term at fixed S, for a perturbation of any mirror parity.

    Theorem 3 drops (i) the O(lam) even-odd block ``lam N1/S`` of the noise and (ii) the change of
    the even block.  (i) stays inside the same algebra with ``B -> B + N1/S`` in the inverse, so it is
    still a function of (S lam^2, S).  (ii) adds ``lam^2 kappa(S)``, which is *not* a function of
    S lam^2.  At small x both the gain and (ii) are proportional to lam^2, so the relative error of
    Theorem 3 there depends on S alone.  Terms odd in lam of a perturbation with a mirror-even part are
    not included; for a z field and a symmetric input law they vanish in the population
    (field -> -field is equivalent to u -> -u).

    ``F2, V1, V2``: second derivative of the features, first and second derivative of Vbar.
    """

    def __init__(self, F0, F1, F2, V0, V1, V2, Qe, Qo):
        super().__init__(F0, F1, V0, Qe, Qo)
        self.N1 = self.We.T @ V1 @ self.Wo
        self.e1, self.e2 = centred(F1) @ self.We, centred(F2) @ self.We / 2
        self.Ve1, self.Ve2 = self.We.T @ V1 @ self.We, self.We.T @ V2 @ self.We / 2
        self.stack = np.hstack([self.e, self.a, self.e1, self.e2])
        self.C = self.stack.T @ self.stack / len(self.stack)

    def covariances(self, Y, n_blocks=10):
        return block_covariances(self.stack[:, :len(self.E) + len(self.A)], Y, n_blocks)

    def corrected_covariances(self, Y, n_blocks=10):
        return block_covariances(self.stack, Y, n_blocks)

    def corrected_form(self, lam: float, S: float, even_block: bool = True) -> np.ndarray:
        """M with gain_y = c^T M c, c = Cov((e, a, e1, e2), y); the total is tr(M C)."""
        x, eps = S * lam ** 2, 1.0 / S
        ne, no = len(self.E), len(self.A)
        K = np.linalg.inv(self.E + eps * np.eye(ne))
        Bn = self.B + eps * self.N1
        D = np.linalg.inv(np.eye(no) + x * (self.A - Bn.T @ K @ Bn))
        R = np.hstack([-Bn.T @ K, np.eye(no)])
        n = 3 * ne + no
        M = np.zeros((n, n))
        M[:ne + no, :ne + no] = x * R.T @ D @ R
        if even_block:
            i0, i1, i2 = slice(0, ne), slice(ne + no, 2 * ne + no), slice(2 * ne + no, n)
            H1 = self.C[i0, i1] + self.C[i1, i0] + eps * self.Ve1
            H2 = self.C[i0, i2] + self.C[i2, i0] + self.C[i1, i1] + eps * self.Ve2
            l2 = lam ** 2
            M[i0, i0] += l2 * (K @ H1 @ K @ H1 @ K - K @ H2 @ K)
            M[i0, i1] -= l2 * K @ H1 @ K
            M[i1, i0] -= l2 * K @ H1 @ K
            M[i1, i1] += l2 * K
            M[i0, i2] += l2 * K
            M[i2, i0] += l2 * K
        return (M + M.T) / 2

    def corrected_total(self, lam: float, S: float, even_block: bool = True) -> float:
        return float(np.sum(self.corrected_form(lam, S, even_block) * self.C))


# ---------------------------------------------------------------------------------------------
# measurement-independent bound (Theorem 5)
# ---------------------------------------------------------------------------------------------
def density(A: np.ndarray) -> np.ndarray:
    return A @ A.conj().T


def mirror_permutation(n_sites: int) -> np.ndarray:
    idx = np.arange(2 ** n_sites)
    out = np.zeros_like(idx)
    for i in range(n_sites):
        out |= ((idx >> i) & 1) << (n_sites - 1 - i)
    return out


def odd_part(X: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return (X - X[np.ix_(perm, perm)]) / 2


class SLDMetric:
    """Bures/SLD metric at ``rho``:  ||X||^2 = sum_ij 2 |X_ij|^2 / (p_i + p_j)  in the eigenbasis.

    Equals ``max_A (Tr X A)^2 / Tr(rho A^2)`` over Hermitian A when X is supported where p_i + p_j > 0.
    Matrix elements with p_i + p_j <= tol are dropped; ``dropped`` accumulates their weight.
    """

    def __init__(self, rho: np.ndarray, tol: float = 1e-13):
        self.p, self.W = np.linalg.eigh((rho + rho.conj().T) / 2)
        s = np.clip(self.p, 0, None)[:, None] + np.clip(self.p, 0, None)[None, :]
        self.ok = s > tol
        self.g = np.where(self.ok, np.sqrt(2.0 / np.where(self.ok, s, 1.0)), 0.0)
        self.iu = np.triu_indices(len(rho), 1)
        self.dropped = 0.0

    def vector(self, X: np.ndarray) -> np.ndarray:
        """Real vector z(X) of length 4^N with z(X).z(Y) = <X, Y>_SLD for Hermitian X, Y."""
        R = self.W.conj().T @ X @ self.W
        self.dropped += float(np.sum(np.abs(R[~self.ok]) ** 2))
        R = R * self.g
        up = R[self.iu] * np.sqrt(2.0)
        return np.concatenate([np.diag(R).real, up.real, up.imag])

    def norm2(self, X: np.ndarray) -> float:
        v = self.vector(X)
        return float(v @ v)

    def rotate(self, X: np.ndarray) -> np.ndarray:
        return self.W.conj().T @ X @ self.W

    def factored_vector(self, terms: Iterable[tuple[float, np.ndarray]], shift: np.ndarray,
                        out: np.ndarray | None = None) -> np.ndarray:
        """``vector(sum_i c_i B_i B_i^dagger - X0)`` from the low-rank factors B_i and ``shift = rotate(X0)``."""
        R = -shift
        for c, B in terms:
            w = self.W.conj().T @ B
            R = R + (c * w) @ w.conj().T
        self.dropped += float(np.sum(np.abs(R[~self.ok]) ** 2))
        R *= self.g
        up = R[self.iu]
        out = np.empty(R.size) if out is None else out
        d, m = len(R), len(up)
        out[:d] = R.diagonal().real
        np.multiply(up.real, np.sqrt(2.0), out=out[d:d + m])
        np.multiply(up.imag, np.sqrt(2.0), out=out[d + m:])
        return out


def kernel_spectrum(Z: np.ndarray) -> np.ndarray:
    """Eigenvalues kappa of the averaged SLD kernel (1/T) Z^T Z (via the smaller side)."""
    K = Z @ Z.T if Z.shape[0] <= Z.shape[1] else Z.T @ Z
    K /= len(Z)
    return np.clip(np.linalg.eigvalsh(K), 0, None)


def odd_metric_correction(Z: np.ndarray, zm: np.ndarray) -> np.ndarray:
    """In place: SLD vectors at the even part of rho_bar -> vectors of the Q metric Var_rho_bar on odd observables.

    ``zm`` is the vector of the odd part of rho_bar.  From ||X||_Q^2 = |z|^2 + (z.zm)^2 / (1 - |zm|^2):
    z_Q = z + c (z.zm) zm with 2 c + c^2 |zm|^2 = 1 / (1 - |zm|^2).
    """
    m = float(zm @ zm)
    if m >= 1:
        raise ValueError("odd part of the mean state has norm >= 1")
    if m > 0:
        c = (1 / np.sqrt(1 - m) - 1) / m
        proj = c * (Z @ zm)
        for z, a in zip(Z, proj):                                   # row by row: no second array of the size of Z
            z += a * zm
    return Z


def target_norms(Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """F_y = ||E[y rho]||^2 for the columns of ``Y`` (centred, unit variance) from the vectors ``Z`` (T, 4^N)."""
    return np.sum((Y.T @ Z / len(Z)) ** 2, axis=1)


def target_capacities(F: np.ndarray, V: np.ndarray, S: float, Y: np.ndarray) -> np.ndarray:
    """In-sample C_y = c^T (G + V/S)^{-1} c per target: the exact capacity for the empirical measure."""
    c = centred(F).T @ Y / len(F)
    return np.sum(c * cho_solve(cho_factor(gram(F) + V / S), c), axis=0)


def linear_bound(chi2: float, S: float) -> float:
    """C_tot <= n E||rho(u) - rho_bar||^2,  n = 3 S copies per time step."""
    return N_SETTINGS * S * chi2


def saturating(t, S: float):
    """f_n(t) = n t / (1 + (n-1) t),  n = 3 S.  Per target: C_y <= f_n(F_y)."""
    n = N_SETTINGS * S
    return n * t / (1 + (n - 1) * t)


def refined_bound(kappa: np.ndarray, S: float, n_features: int | None = None) -> float:
    """C_tot <= sum_k n kappa_k / (1 + (n-1) kappa_k),  n = 3 S.

    With ``n_features`` the sum runs over the ``n_features`` largest kappa only, which bounds any readout with
    at most that many linearly independent features (interlacing); ``None`` bounds every readout.

    Any readout linear in n single-copy outcomes has history variance n^2 Var f_B and shot variance
    at least n E Var(B) with B the average observable, so its resolved capacity is at most the one of the
    metric (1 - 1/n) G + J/n, where J is the SLD quadratic form and kappa the spectrum of J^{-1} G.
    """
    k = kappa if n_features is None else np.sort(kappa)[::-1][:n_features]
    return float(np.sum(saturating(k, S)))


def noise_cross_singular_values(V: np.ndarray, Qe: np.ndarray, Qo: np.ndarray) -> np.ndarray:
    """varsigma_i: singular values of V_ee^{-1/2} V_eo V_oo^{-1/2} (independent of S)."""
    Le, Lo = cholesky(Qe.T @ V @ Qe, lower=True), cholesky(Qo.T @ V @ Qo, lower=True)
    X = solve_triangular(Le, Qe.T @ V @ Qo, lower=True)
    return np.linalg.svd(solve_triangular(Lo, X.T, lower=True), compute_uv=False)


def shared_shot_bound(s_odd: np.ndarray, varsigma: np.ndarray, S: float) -> tuple[float, float, float]:
    """``(bound, T1, T2)`` of the total unlocking term when even and odd features share shots.

    U_tot <= (sqrt(T1) + sqrt(T2))^2 with T1 = n_o chi_o^2 / ((1 - s_1^o)(1 - varsigma^2)) and
    T2 = sum_i varsigma_i^2 / (4 (1 - varsigma^2)).  All three settings carry odd features, so n_o = n = 3 S.
    ``s_odd`` is the spectrum of the odd sector in the Q metric; its sum is chi_o^2.
    """
    v = 1 - float(np.max(varsigma)) ** 2
    T1 = linear_bound(float(np.sum(s_odd)), S) / ((1 - float(np.max(s_odd))) * v)
    T2 = float(np.sum(np.asarray(varsigma) ** 2)) / (4 * v)
    return (np.sqrt(T1) + np.sqrt(T2)) ** 2, T1, T2


def state_vectors(metric: SLDMetric, matrices: Iterable[np.ndarray]) -> np.ndarray:
    return np.stack([metric.vector(X) for X in matrices])


# ---------------------------------------------------------------------------------------------
# trained readout on sampled shots
# ---------------------------------------------------------------------------------------------
def trained_capacity(F: np.ndarray, Y: np.ndarray, n_train: int, n_val: int,
                     ridges: Sequence[float]) -> dict:
    """Ridge readout; penalty chosen per target on the last ``n_val`` training steps, refitted on all
    ``n_train`` steps and scored on the remaining steps as 1 - MSE/Var (not clipped)."""
    def fit(Fa, Ya):
        mu, my = Fa.mean(0), Ya.mean(0)
        w, v = np.linalg.eigh((Fa - mu).T @ (Fa - mu) / len(Fa))
        c = v.T @ ((Fa - mu).T @ (Ya - my) / len(Fa))
        return mu, my, np.clip(w, 0, None), v, c

    def predict(model, Fb, r):
        mu, my, w, v, c = model
        return ((Fb - mu) @ v) @ (c / (w[:, None] + r)) + my

    a = n_train - n_val
    m1 = fit(F[:a], Y[:a])
    err = np.stack([np.mean((predict(m1, F[a:n_train], r) - Y[a:n_train]) ** 2, axis=0) for r in ridges])
    best = np.argmin(err, axis=0)
    m2 = fit(F[:n_train], Y[:n_train])
    Yt = Y[n_train:]
    score = np.empty(Y.shape[1])
    for k, r in enumerate(ridges):
        j = np.flatnonzero(best == k)
        if len(j):
            score[j] = 1 - np.mean((predict(m2, F[n_train:], r)[:, j] - Yt[:, j]) ** 2, axis=0) / Yt[:, j].var(axis=0)
    return dict(sum=float(score.sum()), sum_clipped=float(np.clip(score, 0, None).sum()),
                per_target=score.tolist(), ridge_index=best.tolist())


# ---------------------------------------------------------------------------------------------
def field_pattern(n_sites: int, kind: str, lam: float, site: int = 0) -> np.ndarray:
    """``opposite``: +lam/2 on ``site``, -lam/2 on its mirror image; ``single``: lam on ``site``;
    ``equal``: lam/2 on both; ``custom:4=1,1=-0.5``: lam times the listed site weights."""
    h = np.zeros(n_sites)
    if kind.startswith("custom:"):
        for item in kind[7:].split(","):
            j, w = item.split("=")
            h[int(j)] = lam * float(w)
        return h
    m = n_sites - 1 - site
    if m == site:
        raise ValueError("site must not be the centre")
    if kind == "opposite":
        h[site], h[m] = lam / 2, -lam / 2
    elif kind == "single":
        h[site] = lam
    elif kind == "equal":
        h[site] = h[m] = lam / 2
    else:
        raise ValueError(f"unknown field pattern {kind!r}")
    return h


def echo_state_distance(reservoir_kwargs: Mapping, inputs: np.ndarray, checkpoints: Sequence[int], seed: int = 0):
    """Trace-norm distance of the states reached from two initial states (product state and a random pure state of the non-input sites)."""
    a = ShotReservoir(**reservoir_kwargs, keep_states=True)
    b = ShotReservoir(**reservoir_kwargs, keep_states=True)
    d = b.sigma0.shape[0]
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    b.sigma0 = np.outer(v, v.conj())
    ra, rb = a.simulate(inputs), b.simulate(inputs)
    return {int(t): float(np.abs(np.linalg.eigvalsh(density(ra.A[t]) - density(rb.A[t]))).sum()) for t in checkpoints}
