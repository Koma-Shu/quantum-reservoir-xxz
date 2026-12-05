"""Spin-1/2 operators and Kronecker-product helpers.

Convention: qubit/site 0 is the *most significant* tensor factor, i.e. the full-space basis
state with integer index ``k`` has site ``i`` in state ``(k >> (N-1-i)) & 1`` (0 = up, 1 = down
for the eigenbasis of ``SZ`` with eigenvalues +1/2, -1/2).
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp

PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

SX = PAULI_X / 2
SY = PAULI_Y / 2
SZ = PAULI_Z / 2


def kron_all(mats: Iterable[np.ndarray]) -> np.ndarray:
    """Dense Kronecker product of a sequence of matrices, first factor most significant."""
    out = None
    for m in mats:
        out = np.asarray(m) if out is None else np.kron(out, m)
    if out is None:
        raise ValueError("kron_all needs at least one matrix")
    return out


def op_on_site(n_sites: int, site: int, op: np.ndarray, sparse: bool = True):
    """Operator ``op`` acting on ``site`` of an ``n_sites`` chain (identity elsewhere)."""
    if not 0 <= site < n_sites:
        raise IndexError(f"site {site} out of range for {n_sites} sites")
    if sparse:
        out = sp.identity(1, format="csr", dtype=complex)
        for i in range(n_sites):
            factor = sp.csr_matrix(op) if i == site else sp.identity(2, format="csr", dtype=complex)
            out = sp.kron(out, factor, format="csr")
        return out
    return kron_all([op if i == site else I2 for i in range(n_sites)])


def sector_states(n_sites: int, n_up: int) -> np.ndarray:
    """Sorted integer labels of all basis states with exactly ``n_up`` spins up (bit = 0)."""
    states = []
    for downs in combinations(range(n_sites), n_sites - n_up):
        k = 0
        for d in downs:
            k |= 1 << (n_sites - 1 - d)
        states.append(k)
    return np.array(sorted(states), dtype=np.int64)


def site_bits(state: int, n_sites: int) -> list[int]:
    """Bits of ``state`` ordered by site (site 0 first)."""
    return [(state >> (n_sites - 1 - i)) & 1 for i in range(n_sites)]


def reflect_state(state: int, n_sites: int) -> int:
    """Spatial reflection i -> N-1-i of a basis-state label."""
    r = 0
    for i in range(n_sites):
        if (state >> i) & 1:
            r |= 1 << (n_sites - 1 - i)
    return r


def single_site_expectations(psi: np.ndarray, n_sites: int, op: np.ndarray) -> np.ndarray:
    """<psi| op_l |psi> for every site ``l`` without building 2^N x 2^N operators.

    Works by reshaping the state into an N-leg tensor and contracting one leg at a time;
    O(N * 2^N) instead of O(N * 4^N).
    """
    t = np.asarray(psi).reshape([2] * n_sites)
    out = np.empty(n_sites)
    for l in range(n_sites):
        tl = np.moveaxis(t, l, 0)
        out[l] = np.vdot(tl, np.tensordot(op, tl, axes=([1], [0]))).real
    return out


def two_site_zz_expectations(psi: np.ndarray, n_sites: int, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """<psi| Z_i Z_j |psi> (Pauli Z) for the given site pairs, via diagonal weights."""
    p = np.abs(np.asarray(psi)) ** 2
    idx = np.arange(p.size)
    out = np.empty(len(pairs))
    for k, (i, j) in enumerate(pairs):
        zi = 1 - 2 * ((idx >> (n_sites - 1 - i)) & 1)
        zj = 1 - 2 * ((idx >> (n_sites - 1 - j)) & 1)
        out[k] = np.sum(p * zi * zj)
    return out


def rotation_diagonal(n_sites: int, angles: np.ndarray) -> np.ndarray:
    """Diagonal of ``⊗_n Rz(angle_n)`` with ``Rz(a) = diag(e^{-ia/2}, e^{ia/2})``."""
    d = np.ones(1, dtype=complex)
    for a in angles:
        d = np.kron(d, np.array([np.exp(-1j * a / 2), np.exp(1j * a / 2)]))
    return d


def single_qubit_rotation(axis: str, angle: float) -> np.ndarray:
    """``exp(-i angle/2 * sigma_axis)`` for axis in {'x','y','z'}."""
    sigma = {"x": PAULI_X, "y": PAULI_Y, "z": PAULI_Z}[axis.lower()]
    return np.cos(angle / 2) * I2 - 1j * np.sin(angle / 2) * sigma


def apply_single_qubit_gates(psi: np.ndarray, n_sites: int, gates: dict[int, np.ndarray]) -> np.ndarray:
    """Apply 2x2 ``gates[site]`` to the corresponding tensor legs of ``psi``."""
    t = np.asarray(psi).reshape([2] * n_sites)
    for site, g in gates.items():
        t = np.moveaxis(np.tensordot(g, np.moveaxis(t, site, 0), axes=([1], [0])), 0, site)
    return t.reshape(-1)
