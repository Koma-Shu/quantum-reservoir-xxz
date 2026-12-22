"""One-step unitaries of the generality models, as dense matrices.

Every model is mirror symmetric at zero field.  Conventions (S = sigma/2, capital letters = Pauli matrices):

``xxz``        H = sum_j J (S^x S^x + S^y S^y + Delta S^z S^z), the chain of the main study.
``tfim``       H = sum_j Z_j Z_{j+1} + g sum_j X_j.
``randxxz``    XXZ chain with J_j = 1 + 0.3 xi_j and Delta_j = 0.5 (1 + 0.3 eta_j) on the bonds j < (N-1)/2, the
               other half mirrored.  Bond term J_j (S^x S^x + S^y S^y + Delta_j S^z S^z), as in the package Hamiltonian.
``brickwork``  two-qubit gates exp(-i H_b) on the bonds 0, 2, 4, ... and then on 1, 3, 5, ... (N even).

A z field ``fields[j]`` multiplies S^z_j (so ``exp(-i tau h_j Z_j / 2)`` for a field alone); ``fields_x[j]``
multiplies the Pauli matrix X_j.  The Hamiltonian models add both to H.  The circuit has no Hamiltonian: the
field acts as the rotations ``exp(-i h_j Z_j / 2 - i b_j X_j)`` after the last gate of a step, before the readout.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.linalg import eigh

from .operators import PAULI_X, PAULI_Z, SX, SY, SZ, kron_all, op_on_site

MODELS = ("xxz", "tfim", "randxxz", "brickwork")
RANDXXZ_SEED, RANDXXZ_WIDTH = 20261223, 0.3
BRICKWORK_SEED = 20261224
SWAP = np.eye(4)[[0, 2, 1, 3]]


class DensePropagator:
    """A dense unitary with the interface of ``BlockPropagator``."""

    def __init__(self, U: np.ndarray):
        self.U = np.asarray(U, dtype=complex)
        self.n_sites = int(np.log2(len(self.U)))

    def __matmul__(self, psi: np.ndarray) -> np.ndarray:
        return self.U @ psi

    def apply_rho(self, rho: np.ndarray) -> np.ndarray:
        return self.U @ rho @ self.U.conj().T

    def dense(self) -> np.ndarray:
        return self.U.copy()


def _expm(H: np.ndarray, tau: float) -> np.ndarray:
    E, V = eigh(H)
    return (V * np.exp(-1j * tau * E)) @ V.conj().T


def randxxz_bonds(n_sites: int, Delta: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Mirror-symmetric (J_j, Delta_j) of the N-1 bonds; xi_0, eta_0, xi_1, eta_1, ... in this order."""
    n = n_sites - 1
    half = (n + 1) // 2                                             # bonds j < (N-1)/2, centre bond included for N even
    d = np.random.default_rng(RANDXXZ_SEED).uniform(-1, 1, (half, 2))
    J, D = np.empty(n), np.empty(n)
    for j in range(half):
        J[j] = J[n - 1 - j] = 1 + RANDXXZ_WIDTH * d[j, 0]
        D[j] = D[n - 1 - j] = Delta * (1 + RANDXXZ_WIDTH * d[j, 1])
    return J, D


def xxz_bond_hamiltonian(J: Sequence[float], Delta: Sequence[float]) -> np.ndarray:
    n = len(J) + 1
    H = 0
    for j in range(n - 1):
        H = H + J[j] * sum(w * op_on_site(n, j, s) @ op_on_site(n, j + 1, s) for w, s in ((1, SX), (1, SY), (Delta[j], SZ)))
    return H.toarray()


def tfim_hamiltonian(n_sites: int, g: float) -> np.ndarray:
    n = n_sites
    H = sum(op_on_site(n, j, PAULI_Z) @ op_on_site(n, j + 1, PAULI_Z) for j in range(n - 1))
    return (H + g * sum(op_on_site(n, j, PAULI_X) for j in range(n))).toarray()


def brickwork_generators(n_sites: int) -> list[np.ndarray]:
    """Bond generators H_b, b = 0..N-2 (first tensor factor = left site), in units with one application per step.

    For the bonds 0, 1, ..., N/2-1 in this order: M = a + i b with a, then b, standard normal 4x4 arrays,
    H = (M + M^dagger)/2 divided by its operator norm.  Bond N-2-j carries the swap conjugate of bond j.
    The centre bond N/2-1 carries (H + SWAP H SWAP)/2, not renormalised.
    """
    if n_sites % 2 or n_sites < 4:
        raise ValueError("the brickwork step is mirror symmetric for even n_sites >= 4 only")
    rng = np.random.default_rng(BRICKWORK_SEED)
    c = n_sites // 2 - 1
    out = [None] * (n_sites - 1)
    for j in range(c + 1):
        M = rng.normal(size=(4, 4))
        M = M + 1j * rng.normal(size=(4, 4))
        H = (M + M.conj().T) / 2
        H = H / np.abs(np.linalg.eigvalsh(H)).max()
        if j == c:
            out[c] = (H + SWAP @ H @ SWAP) / 2
        else:
            out[j], out[n_sites - 2 - j] = H, SWAP @ H @ SWAP
    return out


def brickwork_unitary(n_sites: int) -> np.ndarray:
    gates = [_expm(H, 1.0) for H in brickwork_generators(n_sites)]
    U = np.eye(2 ** n_sites, dtype=complex)
    for first in (0, 1):
        for b in range(first, n_sites - 1, 2):
            U = kron_all([np.eye(2 ** b), gates[b], np.eye(2 ** (n_sites - 2 - b))]) @ U
    return U


@lru_cache(maxsize=8)
def _zero_field(model: str, n_sites: int, J: float, Delta: float, g: float) -> np.ndarray:
    """Zero-field Hamiltonian, or the zero-field step unitary for the circuit."""
    if model == "xxz":
        return xxz_bond_hamiltonian([J] * (n_sites - 1), [Delta] * (n_sites - 1))
    if model == "tfim":
        return tfim_hamiltonian(n_sites, g)
    if model == "randxxz":
        return xxz_bond_hamiltonian(*randxxz_bonds(n_sites, Delta))
    if model == "brickwork":
        return brickwork_unitary(n_sites)
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def step_unitary(model: str, n_sites: int, fields: Sequence[float], tau: float, *, J: float = 1.0, Delta: float = 0.5,
                 g: float = 1.0, fields_x: Sequence[float] | None = None) -> np.ndarray:
    """Dense unitary of one time step with a site-resolved z field and, optionally, a transverse field."""
    n = n_sites
    bx = np.zeros(n) if fields_x is None else np.asarray(fields_x, float)
    base = _zero_field(model, n, float(J), float(Delta), float(g))
    local = [h * SZ + b * PAULI_X for h, b in zip(fields, bx)]
    if len(local) != n:
        raise ValueError("fields must have one entry per site")
    if model == "brickwork":
        if tau != 1.0:
            raise ValueError("the brickwork step has no evolution time (tau must be 1)")
        return kron_all([_expm(m, 1.0) for m in local]) @ base
    return _expm(base + sum(op_on_site(n, j, m) for j, m in enumerate(local)).toarray(), tau)


def model_parameters(model: str, n_sites: int, g: float = 1.0, Delta: float = 0.5) -> np.ndarray:
    """Numbers that fix a model beyond (Delta, tau, theta); stored in the cache to refuse a wrong reuse."""
    if model == "tfim":
        return np.array([g])
    if model == "randxxz":
        return np.concatenate(randxxz_bonds(n_sites, Delta))
    if model == "brickwork":
        H = np.concatenate([h.ravel() for h in brickwork_generators(n_sites)])
        return np.concatenate([H.real, H.imag])
    return np.zeros(0)
