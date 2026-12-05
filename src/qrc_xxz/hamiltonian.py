"""Heisenberg XXZ chain with an integrability-breaking perturbation.

    H = sum_{i=0}^{N-2} J ( S^x_i S^x_{i+1} + S^y_i S^y_{i+1} + Delta S^z_i S^z_{i+1} )  +  lam * V

with ``V`` one of (``perturbation`` argument)
    "defect"    : S^z_{defect_site}                       (single-site field, the thesis model)
    "nnn"       : sum_i S^z_i S^z_{i+2}                   (next-nearest-neighbour Ising coupling)
    "staggered" : sum_i (-1)^i S^z_i                      (staggered field)
All three conserve total S^z and (for the defect at the centre) reflection parity.

Open boundary conditions, spin-1/2 operators ``S = sigma/2`` (QuSpin ``pauli=False``).

* ``xxz_defect_hamiltonian``        — dense 2^N x 2^N matrix (what the legacy QRC code used)
* ``xxz_defect_sector_hamiltonian`` — restricted to a fixed number of up spins (S^z sector)
* ``parity_blocks``                 — further split a sector into reflection-even / odd blocks

Notes on the legacy code
------------------------
The legacy scripts put the defect on site ``(N+1)//2``.  For odd ``N`` the geometric centre is
``(N-1)//2``, so the legacy defect sits one site off centre.  An off-centre defect breaks the
reflection symmetry, which in turn makes a parity-projected (``pblock=1``) spectrum ill-defined.
``centre_site`` gives the correct centre; ``legacy_defect_site`` reproduces the old choice.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from .operators import SX, SY, SZ, op_on_site, reflect_state, sector_states, site_bits


def centre_site(n_sites: int) -> int:
    """Geometric centre of an odd-length open chain (``(N-1)//2``).

    Raises ``ValueError`` for even ``N``: an even chain has no reflection-symmetric site, so the
    parity-resolved level statistics used throughout this package are not defined.
    """
    if n_sites % 2 == 0:
        raise ValueError("centre_site is only defined for odd n_sites (even chains have no central site)")
    return (n_sites - 1) // 2


def legacy_defect_site(n_sites: int) -> int:
    """Defect position used by the 2024 thesis code (``(N+1)//2``, one site off centre)."""
    return (n_sites + 1) // 2


PERTURBATIONS = ("defect", "nnn", "staggered")


@lru_cache(maxsize=8)
def _xxz_parts(n_sites: int, J: float, Delta: float, defect_site: int, perturbation: str = "defect"):
    """Sparse (CSR, real) XXZ part and perturbation operator; densified on demand by the caller."""
    H0 = sp.csr_matrix((2 ** n_sites, 2 ** n_sites), dtype=complex)
    for i in range(n_sites - 1):
        H0 = H0 + J * (
            op_on_site(n_sites, i, SX) @ op_on_site(n_sites, i + 1, SX)
            + op_on_site(n_sites, i, SY) @ op_on_site(n_sites, i + 1, SY)
            + Delta * op_on_site(n_sites, i, SZ) @ op_on_site(n_sites, i + 1, SZ)
        )
    if perturbation == "defect":
        V = op_on_site(n_sites, defect_site, SZ)
    elif perturbation == "nnn":
        V = sp.csr_matrix((2 ** n_sites, 2 ** n_sites), dtype=complex)
        for i in range(n_sites - 2):
            V = V + op_on_site(n_sites, i, SZ) @ op_on_site(n_sites, i + 2, SZ)
    elif perturbation == "staggered":
        V = sp.csr_matrix((2 ** n_sites, 2 ** n_sites), dtype=complex)
        for i in range(n_sites):
            V = V + (-1) ** i * op_on_site(n_sites, i, SZ)
    else:
        raise ValueError(f"unknown perturbation {perturbation!r}; choose from {PERTURBATIONS}")
    return sp.csr_matrix(H0.real), sp.csr_matrix(V.real)


def xxz_defect_hamiltonian(n_sites: int, J: float, Delta: float, lam: float, defect_site: int | None = None,
                           perturbation: str = "defect") -> np.ndarray:
    """Dense real-symmetric Hamiltonian on the full 2^N space.

    ``defect_site`` defaults to the geometric centre (only used for ``perturbation="defect"``).
    The (lam-independent) XXZ part and the perturbation operator are cached, so sweeping ``lam``
    costs one matrix addition per value.
    """
    if defect_site is None:
        defect_site = centre_site(n_sites) if perturbation == "defect" else 0
    if not 0 <= defect_site < n_sites:
        raise IndexError(f"defect_site {defect_site} out of range for {n_sites} sites")
    H0, V = _xxz_parts(n_sites, float(J), float(Delta), int(defect_site), perturbation)
    return (H0 + lam * V).toarray()


def xxz_defect_sector_hamiltonian(
    n_sites: int, J: float, Delta: float, lam: float, n_up: int, defect_site: int | None = None,
    perturbation: str = "defect",
) -> tuple[np.ndarray, np.ndarray]:
    """Hamiltonian restricted to the subspace with ``n_up`` up spins.

    Returns ``(H, states)`` where ``states`` are the integer labels of the basis states.
    Hopping ``J (S^x S^x + S^y S^y) = J/2 (S^+ S^- + S^- S^+)`` flips antiparallel neighbours.
    """
    if defect_site is None:
        defect_site = centre_site(n_sites) if perturbation == "defect" else 0
    if not 0 <= defect_site < n_sites:
        raise IndexError(f"defect_site {defect_site} out of range for {n_sites} sites")
    if not 0 <= n_up <= n_sites:
        raise ValueError(f"n_up must be in [0, {n_sites}]")
    if perturbation not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation {perturbation!r}; choose from {PERTURBATIONS}")
    states = sector_states(n_sites, n_up)
    index = {int(s): i for i, s in enumerate(states)}
    dim = len(states)
    rows, cols, vals = [], [], []
    for a, s in enumerate(states):
        s = int(s)
        bits = site_bits(s, n_sites)
        sz = [0.5 if b == 0 else -0.5 for b in bits]
        diag = sum(J * Delta * sz[i] * sz[i + 1] for i in range(n_sites - 1))
        if perturbation == "defect":
            diag += lam * sz[defect_site]
        elif perturbation == "nnn":
            diag += lam * sum(sz[i] * sz[i + 2] for i in range(n_sites - 2))
        else:  # staggered
            diag += lam * sum((-1) ** i * sz[i] for i in range(n_sites))
        rows.append(a); cols.append(a); vals.append(diag)
        for i in range(n_sites - 1):
            if bits[i] != bits[i + 1]:
                t = s ^ (1 << (n_sites - 1 - i)) ^ (1 << (n_sites - 2 - i))
                rows.append(index[t]); cols.append(a); vals.append(J / 2)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim)).toarray()
    return H, states


def parity_blocks(H: np.ndarray, states: np.ndarray, n_sites: int, tol: float = 1e-10,
                  require_symmetric: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """Split a sector Hamiltonian into reflection-even and -odd blocks.

    Returns ``(H_even, H_odd, commutator_norm)`` with ``commutator_norm = max|HP - PH|``.
    The blocks are meaningful only if the Hamiltonian is reflection symmetric (defect exactly at
    the centre).  By default a ``ValueError`` is raised when ``commutator_norm > tol``; pass
    ``require_symmetric=False`` to get the (then merely projected) blocks anyway.
    """
    index = {int(s): i for i, s in enumerate(states)}
    dim = len(states)
    P = np.zeros((dim, dim))
    for i, s in enumerate(states):
        P[index[reflect_state(int(s), n_sites)], i] = 1.0
    comm = float(np.abs(H @ P - P @ H).max())
    if require_symmetric and comm > tol:
        raise ValueError(f"Hamiltonian is not reflection symmetric (max|[H,P]| = {comm:.3g}); "
                         "put the defect at centre_site(n_sites) or pass require_symmetric=False")
    w, v = np.linalg.eigh(P)
    V_even, V_odd = v[:, w > 0], v[:, w < 0]
    return V_even.T @ H @ V_even, V_odd.T @ H @ V_odd, comm
