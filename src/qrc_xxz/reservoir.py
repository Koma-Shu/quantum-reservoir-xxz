"""Quantum-reservoir feature maps.

``LegacyFeatureMap``
    A faithful, fast re-implementation of ``calculate_output_array`` from the 2024 thesis code.
    For every time step ``t`` it computes

        psi_t = Rz(theta * u_t) U(tau) |+i>^{⊗N},      f[t, l] = |<psi_t| X_l |psi_t>|^2

    i.e. the reservoir state is *reset to the initial product state at every step*.  As a
    consequence (see ``closed_form``) the features carry no memory and reduce to a fixed scalar
    nonlinearity of the instantaneous input.  Kept for reproducibility and as a baseline.

``SequentialQRC``
    What the thesis *text* (eq. 4.5) describes: the state is carried across time steps,

        psi_t = U(tau) U_enc(u_t) psi_{t-1},

    and after every step a set of observables is read out.  Pure-state (quantum-trajectory)
    simulation.  Options: encoding axis, read-out bases, nearest-neighbour ZZ correlators,
    finite measurement shots, single-qubit dephasing and *reset injection* of the input qubits.
    Reset and dephasing are non-unitary channels; they are simulated by stochastic unravelling
    (one trajectory per call), which is an unbiased sample of the channel but NOT its average.
    Use ``n_trajectories > 1`` to average read-outs over trajectories, or ``DensityMatrixQRC``
    for the exact channel at small N.

``DensityMatrixQRC``
    Exact simulation of the same reservoir on the density matrix (2^N x 2^N), including the
    exact reset channel ``rho -> Tr_sites(rho) ⊗ |phi_u><phi_u|`` and exact dephasing.  Cost per
    step is O(8^N); practical for N <= 10.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Sequence

import numpy as np
from scipy.linalg import eigh

from .hamiltonian import xxz_defect_hamiltonian, legacy_defect_site
from .operators import (
    I2, PAULI_X, PAULI_Y, PAULI_Z, apply_single_qubit_gates, op_on_site, rotation_diagonal,
    single_qubit_rotation, single_site_expectations, two_site_zz_expectations,
)

PLUS_I = np.array([1, 1j]) / np.sqrt(2)
# Unitaries mapping the x / y eigenbasis onto the computational (z) basis: V_b |b,±> = |0/1>
_BASIS_ROTATION = {
    "x": np.array([[1, 1], [1, -1]]) / np.sqrt(2),                 # Hadamard
    "y": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),               # S^† H up to phases
    "z": I2,
}


def plus_i_product_state(n_sites: int) -> np.ndarray:
    """``|+i>^{⊗N}`` with ``|+i> = (|0> + i|1>)/sqrt(2)`` (eigenstate of Pauli Y, eigenvalue +1)."""
    psi = PLUS_I
    for _ in range(n_sites - 1):
        psi = np.kron(psi, PLUS_I)
    return psi


@lru_cache(maxsize=8)
def _eig(n_sites: int, J: float, Delta: float, lam: float, defect_site: int, perturbation: str = "defect"):
    return eigh(xxz_defect_hamiltonian(n_sites, J, Delta, lam, defect_site, perturbation))


def propagator(n_sites: int, J: float, Delta: float, lam: float, tau: float, defect_site: int,
               perturbation: str = "defect") -> np.ndarray:
    """Dense ``U(tau) = exp(-i H tau)`` (hbar = 1) via the cached eigendecomposition of ``H``.
    Fine for N <= 11; use :class:`BlockPropagator` for larger chains."""
    E, V = _eig(n_sites, float(J), float(Delta), float(lam), int(defect_site), perturbation)
    return (V * np.exp(-1j * E * tau)) @ V.conj().T


@lru_cache(maxsize=8)
def _sector_eigs(n_sites: int, J: float, Delta: float, lam: float, defect_site: int, perturbation: str):
    """Eigendecomposition of every total-S^z block: list of (state indices, E, V)."""
    from .hamiltonian import xxz_defect_sector_hamiltonian
    blocks = []
    for n_up in range(n_sites + 1):
        H, states = xxz_defect_sector_hamiltonian(n_sites, J, Delta, lam, n_up, defect_site=defect_site, perturbation=perturbation)
        E, V = eigh(H)
        blocks.append((np.asarray(states, dtype=np.int64), E, V))
    return tuple(blocks)


class BlockPropagator:
    """``exp(-i H tau)`` applied block-by-block in the total-S^z sectors (H conserves S^z).

    Memory and time scale as ``sum_k dim_k^2`` (= C(2N, N) ~ 2^{2N}/sqrt(pi N)) instead of
    ``4^N``: N=11: 0.7M vs 4.2M, N=13: 10M vs 67M, N=15: 155M (2.5 GB complex128) vs 1.1G.
    Supports ``@`` on a state vector and ``apply_rho`` on a density matrix.
    """

    def __init__(self, n_sites, J, Delta, lam, tau, defect_site, perturbation="defect"):
        self.n_sites = n_sites
        self.blocks = []
        for idx, E, V in _sector_eigs(n_sites, float(J), float(Delta), float(lam), int(defect_site), perturbation):
            phase = np.exp(-1j * E * tau)
            self.blocks.append((idx, V, phase))

    def __matmul__(self, psi: np.ndarray) -> np.ndarray:
        """Apply U to a state vector, or to each column of a (2^N, k) matrix of states."""
        out = np.empty_like(psi, dtype=complex)
        for idx, V, phase in self.blocks:
            ph = phase if psi.ndim == 1 else phase[:, None]
            out[idx] = V @ (ph * (V.conj().T @ psi[idx]))
        return out

    def apply_rho(self, rho: np.ndarray) -> np.ndarray:
        """``U rho U^†`` (both sides block-wise)."""
        tmp = np.empty_like(rho, dtype=complex)
        for idx, V, phase in self.blocks:  # left multiply rows
            tmp[idx, :] = V @ (phase[:, None] * (V.conj().T @ rho[idx, :]))
        out = np.empty_like(rho, dtype=complex)
        for idx, V, phase in self.blocks:  # right multiply columns by U^†
            out[:, idx] = (tmp[:, idx] @ V) * phase.conj()[None, :] @ V.conj().T
        return out

    def dense(self) -> np.ndarray:
        D = 2 ** self.n_sites
        U = np.zeros((D, D), dtype=complex)
        for idx, V, phase in self.blocks:
            U[np.ix_(idx, idx)] = (V * phase) @ V.conj().T
        return U


def _check_sites(n_sites: int, encoded_sites: Sequence[int]) -> tuple[int, ...]:
    sites = tuple(int(s) for s in encoded_sites)
    if not sites:
        raise ValueError("encoded_sites must not be empty")
    if len(set(sites)) != len(sites) or not all(0 <= s < n_sites for s in sites):
        raise ValueError(f"encoded_sites {sites} must be distinct and in [0, {n_sites})")
    return sites


def _check_inputs(u_t: np.ndarray, n_inputs: int) -> np.ndarray:
    u_t = np.asarray(u_t, dtype=float).ravel()
    if u_t.shape[0] != n_inputs:
        raise ValueError(f"expected {n_inputs} inputs per time step (one per encoded site), got {u_t.shape[0]}")
    return u_t


@dataclass
class LegacyFeatureMap:
    """Faithful re-implementation of the thesis feature map (state reset at every step)."""

    n_sites: int = 11
    J: float = 1.0
    Delta: float = 0.5
    lam: float = 0.0
    tau: float = 1.0
    theta: float = np.pi / 90
    encoded_sites: Sequence[int] | None = None  # default: even sites 0,2,...,N-1
    defect_site: int | None = None  # default: legacy (N+1)//2

    def __post_init__(self):
        if self.encoded_sites is None:
            self.encoded_sites = tuple(range(0, self.n_sites, 2))
        self.encoded_sites = _check_sites(self.n_sites, self.encoded_sites)
        if self.defect_site is None:
            self.defect_site = legacy_defect_site(self.n_sites)
        U = propagator(self.n_sites, self.J, self.Delta, self.lam, self.tau, self.defect_site)
        self.phi = U @ plus_i_product_state(self.n_sites)
        self.phi_x = single_site_expectations(self.phi, self.n_sites, PAULI_X)
        self.phi_y = single_site_expectations(self.phi, self.n_sites, PAULI_Y)

    @property
    def n_features_per_step(self) -> int:
        return self.n_sites

    def _angles(self, u_t: np.ndarray) -> np.ndarray:
        a = np.zeros(self.n_sites)
        a[list(self.encoded_sites)] = self.theta * _check_inputs(u_t, len(self.encoded_sites))
        return a

    def transform_sequence(self, seq: np.ndarray) -> np.ndarray:
        """``seq``: (T, n_inputs) -> features (T, N), exactly as the legacy code computed them."""
        seq = np.atleast_2d(seq)
        out = np.zeros((seq.shape[0], self.n_sites))
        for t, u_t in enumerate(seq):
            psi = rotation_diagonal(self.n_sites, self._angles(u_t)) * self.phi
            out[t] = np.abs(single_site_expectations(psi, self.n_sites, PAULI_X)) ** 2
        return out

    def closed_form(self, seq: np.ndarray) -> np.ndarray:
        """Same features without any state vector: ``(cos a_l <X_l> - sin a_l <Y_l>)^2``.

        Because ``Rz(a)^† X Rz(a) = cos(a) X - sin(a) Y`` and the state before encoding is the
        input-independent ``phi = U(tau)|+i>^N``, feature ``l`` at time ``t`` depends only on the
        input fed to site ``l`` at time ``t``.  Unencoded sites give constants.
        """
        seq = np.atleast_2d(seq)
        a = np.stack([self._angles(u) for u in seq])
        return (np.cos(a) * self.phi_x - np.sin(a) * self.phi_y) ** 2

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        """(n_samples, T, n_inputs) -> flattened feature matrix (n_samples, T*N)."""
        return np.stack([self.closed_form(s).ravel() for s in sequences])

    def signal_amplitude(self) -> float:
        """Mean ``sqrt(<X_l>^2 + <Y_l>^2)`` over encoded sites — the feature scale set by tau."""
        amp = np.sqrt(self.phi_x ** 2 + self.phi_y ** 2)
        return float(amp[list(self.encoded_sites)].mean())


Axis = Literal["x", "y", "z"]
READOUTS = ("x", "y", "z", "zz")


def _validate_common(self):
    if self.encoded_sites is None:
        self.encoded_sites = tuple(range(0, self.n_sites, 2))
    self.encoded_sites = _check_sites(self.n_sites, self.encoded_sites)
    if self.defect_site is None:
        self.defect_site = legacy_defect_site(self.n_sites)
    if self.encode_axis not in ("x", "y", "z"):
        raise ValueError("encode_axis must be 'x', 'y' or 'z'")
    bad = set(self.readout) - set(READOUTS)
    if bad:
        raise ValueError(f"unknown readout(s) {bad}; allowed: {READOUTS}")
    if self.shots is not None and (int(self.shots) < 1 or int(self.shots) != self.shots):
        raise ValueError("shots must be None or a positive integer")
    if not 0.0 <= self.dephasing <= 0.5:
        raise ValueError("dephasing must be in [0, 0.5]")
    self.U = BlockPropagator(self.n_sites, self.J, self.Delta, self.lam, self.tau, self.defect_site, self.perturbation)
    self._pairs = [(i, i + 1) for i in range(self.n_sites - 1)]


def _n_features(self) -> int:
    n = sum(self.n_sites for r in self.readout if r in ("x", "y", "z"))
    if "zz" in self.readout:
        n += len(self._pairs)
    return n


def _input_state(axis: str, angle: float) -> np.ndarray:
    """Fresh input-qubit state ``R_axis(angle)|+i>`` used by reset injection."""
    return single_qubit_rotation(axis, angle) @ PLUS_I


def _sample_readout(psi: np.ndarray, n_sites: int, readout: Sequence[str], pairs, shots: int | None, rng) -> np.ndarray:
    """Read-out features from a pure state.

    ``shots=None``: exact expectation values.  Otherwise, for every basis b in {x, y, z} that is
    needed, the state is rotated into that basis and ``shots`` full bit-strings are sampled from
    |psi|^2; single-site means (and, for z, the ZZ correlators) are estimated from the *same*
    samples, so correlations between sites are preserved.  Each basis gets its own ``shots``
    budget (bases are mutually incompatible on one qubit), i.e. the total budget per step is
    ``shots * n_bases``.
    """
    feats = []
    if shots is None:
        for r in readout:
            if r == "zz":
                feats.append(two_site_zz_expectations(psi, n_sites, pairs))
            else:
                feats.append(single_site_expectations(psi, n_sites, {"x": PAULI_X, "y": PAULI_Y, "z": PAULI_Z}[r]))
        return np.concatenate(feats)
    samples = {}
    for b in ("x", "y", "z"):
        if b in readout or (b == "z" and "zz" in readout):
            rot = apply_single_qubit_gates(psi, n_sites, {s: _BASIS_ROTATION[b] for s in range(n_sites)})
            p = np.abs(rot) ** 2
            p = p / p.sum()
            idx = rng.choice(p.size, size=shots, p=p)
            bits = ((idx[:, None] >> (n_sites - 1 - np.arange(n_sites))) & 1)  # (shots, N), bit 0 = +1
            samples[b] = 1 - 2 * bits  # eigenvalues ±1
    for r in readout:
        if r == "zz":
            feats.append(np.array([(samples["z"][:, i] * samples["z"][:, j]).mean() for i, j in pairs]))
        else:
            feats.append(samples[r].mean(axis=0))
    return np.concatenate(feats)


@dataclass
class SequentialQRC:
    """Sequential quantum reservoir (pure-state trajectory simulation).

    Parameters
    ----------
    encode_axis : rotation axis used to inject ``theta * u`` (``'z'`` reproduces the thesis;
                  ``'x'``/``'y'`` change the S^z-sector populations, which ``'z'`` cannot).
    readout : observables measured after each step, any subset of ``{'x','y','z','zz'}``
              (``'zz'`` = nearest-neighbour Pauli ZZ correlators).
    shots : ``None`` for exact expectation values; an integer samples bit-strings (see
            ``_sample_readout``) — correlations between sites are preserved, each basis has its
            own ``shots`` budget.
    dephasing : per-step probability ``p`` of a phase flip (Pauli Z) on every site, applied
                stochastically after the unitary evolution (trajectory unravelling of the
                dephasing channel with Kraus operators sqrt(1-p) I, sqrt(p) Z).
    reset_probability : with ``reset_encoded``, the reset-and-inject step is applied with this
                        probability per time step (1.0 = always); otherwise the input is injected
                        by the unitary rotation.  Lets the strength of the non-unitarity be tuned.
    n_virtual : time multiplexing — the evolution ``U(tau)`` is split into ``n_virtual`` pieces
                ``U(tau/n_virtual)`` and the observables are read out after each piece, giving
                ``n_virtual`` times as many features per step (Fujii–Nakajima virtual nodes).
    reset_encoded : if True, the encoded sites are *reset* before injection, i.e. replaced by the
                    fresh state ``R_axis(theta u)|+i>`` (Fujii–Nakajima style input qubits).  The
                    reset channel ``rho -> Tr_s(rho) ⊗ |phi><phi|`` is unravelled exactly by a Y-basis
                    measurement of the site followed by a correcting X on the ``|-i>`` outcome
                    (``X|-i> = -i|+i>``); the outcome is drawn with its Born probability, so a single
                    trajectory is an unbiased sample of the channel (not a post-selection).
                    If False (thesis style) the rotation is applied to the current state and the
                    dynamics is unitary.
    n_trajectories : average read-outs over this many independent trajectories (only matters when
                     ``reset_encoded`` or ``dephasing > 0`` or ``shots`` make the run stochastic).
    seed : base seed.  Every call of ``transform_sequence`` uses a fresh generator derived from
           ``seed`` and ``sequence_index``, so results do not depend on call order.
    """

    n_sites: int = 11
    J: float = 1.0
    Delta: float = 0.5
    lam: float = 0.0
    tau: float = 1.0
    theta: float = np.pi / 90
    encoded_sites: Sequence[int] | None = None
    defect_site: int | None = None
    encode_axis: Axis = "z"
    readout: Sequence[str] = ("x", "y", "z")
    shots: int | None = None
    dephasing: float = 0.0
    reset_encoded: bool = False
    reset_probability: float = 1.0
    n_virtual: int = 1
    n_trajectories: int = 1
    seed: int = 0
    perturbation: str = "defect"  # "defect" | "nnn" | "staggered" (see hamiltonian.py)

    def __post_init__(self):
        _validate_common(self)
        if int(self.n_trajectories) < 1:
            raise ValueError("n_trajectories must be >= 1")
        if not 0.0 <= self.reset_probability <= 1.0:
            raise ValueError("reset_probability must be in [0, 1]")
        if int(self.n_virtual) < 1:
            raise ValueError("n_virtual must be >= 1")
        if self.n_virtual > 1:
            self.U = BlockPropagator(self.n_sites, self.J, self.Delta, self.lam, self.tau / self.n_virtual, self.defect_site, self.perturbation)
        self.psi0 = plus_i_product_state(self.n_sites)

    @property
    def n_features_per_step(self) -> int:
        return _n_features(self) * self.n_virtual

    @property
    def is_stochastic(self) -> bool:
        return self.reset_encoded or self.dephasing > 0 or self.shots is not None

    # -- channels on a pure state -------------------------------------------------------------
    def _reset_and_inject(self, psi: np.ndarray, u_t: np.ndarray, rng) -> np.ndarray:
        t = psi.reshape([2] * self.n_sites)
        for site, u in zip(self.encoded_sites, u_t):
            # Y-basis measurement of `site`: amplitudes along |+i>, |-i>
            tl = np.moveaxis(t, site, 0)
            a_plus = (PLUS_I.conj()[:, None] * tl.reshape(2, -1)).sum(0)
            minus_i = PLUS_I.conj()  # |-i> = (|0> - i|1>)/sqrt2
            a_minus = (minus_i.conj()[:, None] * tl.reshape(2, -1)).sum(0)
            p_plus = float(np.vdot(a_plus, a_plus).real)
            p_minus = float(np.vdot(a_minus, a_minus).real)
            rest = a_plus if rng.random() < p_plus / (p_plus + p_minus) else a_minus
            rest = rest / np.linalg.norm(rest)
            fresh = _input_state(self.encode_axis, self.theta * u)
            new = fresh[:, None] * rest[None, :]  # site in fresh state ⊗ conditional rest
            t = np.moveaxis(new.reshape([2] + [2] * (self.n_sites - 1)), 0, site)
        return t.reshape(-1)

    def _encode(self, psi: np.ndarray, u_t: np.ndarray, rng) -> np.ndarray:
        u_t = _check_inputs(u_t, len(self.encoded_sites))
        if self.reset_encoded and (self.reset_probability >= 1.0 or rng.random() < self.reset_probability):
            return self._reset_and_inject(psi, u_t, rng)
        if self.encode_axis == "z":  # diagonal: cheap path
            a = np.zeros(self.n_sites)
            a[list(self.encoded_sites)] = self.theta * u_t
            return rotation_diagonal(self.n_sites, a) * psi
        gates = {site: single_qubit_rotation(self.encode_axis, self.theta * u) for site, u in zip(self.encoded_sites, u_t)}
        return apply_single_qubit_gates(psi, self.n_sites, gates)

    def _dephase(self, psi: np.ndarray, rng) -> np.ndarray:
        if self.dephasing <= 0:
            return psi
        flips = np.nonzero(rng.random(self.n_sites) < self.dephasing)[0]
        if len(flips) == 0:
            return psi
        return apply_single_qubit_gates(psi, self.n_sites, {int(s): PAULI_Z for s in flips})

    def _run_one(self, seq: np.ndarray, rng) -> np.ndarray:
        psi = self.psi0.copy()
        out = np.zeros((seq.shape[0], self.n_features_per_step))
        nf = _n_features(self)
        for t, u_t in enumerate(seq):
            psi = self._encode(psi, u_t, rng)
            for v in range(self.n_virtual):
                psi = self.U @ psi
                out[t, v * nf:(v + 1) * nf] = _sample_readout(psi, self.n_sites, self.readout, self._pairs, self.shots, rng)
            psi = self._dephase(psi, rng)
        return out

    def transform_sequence(self, seq: np.ndarray, sequence_index: int = 0) -> np.ndarray:
        """(T, n_inputs) -> (T, n_features_per_step), averaged over ``n_trajectories``."""
        seq = np.atleast_2d(np.asarray(seq, dtype=float))
        streams = np.random.SeedSequence([int(self.seed), int(sequence_index)]).spawn(self.n_trajectories)
        acc = None
        for ss in streams:
            f = self._run_one(seq, np.random.default_rng(ss))
            acc = f if acc is None else acc + f
        return acc / self.n_trajectories

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        """(n_samples, T, n_inputs) -> (n_samples, T * n_features_per_step)."""
        return np.stack([self.transform_sequence(s, sequence_index=i).ravel() for i, s in enumerate(sequences)])


@dataclass
class DensityMatrixQRC:
    """Exact (channel-level) simulation of ``SequentialQRC`` on the density matrix.

    Same parameters and semantics as ``SequentialQRC`` except that reset and dephasing are
    applied exactly and read-outs are exact expectation values ``Tr(rho O)`` (no ``shots``).
    Memory O(4^N), time O(8^N) per step: use for N <= 10 or as a reference for the
    trajectory simulation.
    """

    n_sites: int = 9
    J: float = 1.0
    Delta: float = 0.5
    lam: float = 0.0
    tau: float = 1.0
    theta: float = np.pi / 90
    encoded_sites: Sequence[int] | None = None
    defect_site: int | None = None
    encode_axis: Axis = "z"
    readout: Sequence[str] = ("x", "y", "z")
    dephasing: float = 0.0
    reset_encoded: bool = False
    reset_probability: float = 1.0
    n_virtual: int = 1
    perturbation: str = "defect"
    shots: None = None  # for API symmetry; sampling is not implemented on the density matrix

    def __post_init__(self):
        if self.shots is not None:
            raise ValueError("DensityMatrixQRC does not support finite shots; use SequentialQRC")
        _validate_common(self)
        if not 0.0 <= self.reset_probability <= 1.0:
            raise ValueError("reset_probability must be in [0, 1]")
        if int(self.n_virtual) < 1:
            raise ValueError("n_virtual must be >= 1")
        if self.n_virtual > 1:
            self.U = BlockPropagator(self.n_sites, self.J, self.Delta, self.lam, self.tau / self.n_virtual, self.defect_site, self.perturbation)
        psi0 = plus_i_product_state(self.n_sites)
        self.rho0 = np.outer(psi0, psi0.conj())
        self._ops = {}
        for b, P in (("x", PAULI_X), ("y", PAULI_Y), ("z", PAULI_Z)):
            self._ops[b] = [op_on_site(self.n_sites, s, P, sparse=True) for s in range(self.n_sites)]
        self._ops["zz"] = [self._ops["z"][i] @ self._ops["z"][j] for i, j in self._pairs]

    @property
    def n_features_per_step(self) -> int:
        return _n_features(self) * self.n_virtual

    def _reset_site(self, rho: np.ndarray, site: int, phi: np.ndarray) -> np.ndarray:
        """``rho -> Tr_site(rho) ⊗ |phi><phi|`` on ``site`` (exact partial trace + re-preparation)."""
        n = self.n_sites
        t = rho.reshape([2] * (2 * n))
        # partial trace over `site` (ket leg `site`, bra leg n+site)
        red = np.trace(t, axis1=site, axis2=n + site)  # shape [2]*(2n-2)
        P = np.outer(phi, phi.conj())
        new = np.tensordot(P, red, axes=0)  # legs: (s_ket, s_bra, rest_ket..., rest_bra...)
        # move legs back: ket leg to position `site`, bra leg to position n+site
        new = np.moveaxis(new, 1, -1)       # (s_ket, rest_ket..., rest_bra..., s_bra)
        new = np.moveaxis(new, 0, site)     # ket leg into place
        new = np.moveaxis(new, -1, n + site)
        return new.reshape(2 ** n, 2 ** n)

    def _unitary_inject(self, rho: np.ndarray, u_t: np.ndarray) -> np.ndarray:
        gates = {site: single_qubit_rotation(self.encode_axis, self.theta * u) for site, u in zip(self.encoded_sites, u_t)}
        G = np.ones(1, dtype=complex)
        for s in range(self.n_sites):
            G = np.kron(G, gates.get(s, I2))
        return G @ rho @ G.conj().T

    def _encode(self, rho: np.ndarray, u_t: np.ndarray) -> np.ndarray:
        u_t = _check_inputs(u_t, len(self.encoded_sites))
        if self.reset_encoded:
            r = rho
            for site, u in zip(self.encoded_sites, u_t):
                r = self._reset_site(r, site, _input_state(self.encode_axis, self.theta * u))
            if self.reset_probability >= 1.0:
                return r
            return self.reset_probability * r + (1 - self.reset_probability) * self._unitary_inject(rho, u_t)
        return self._unitary_inject(rho, u_t)

    def _dephase(self, rho: np.ndarray) -> np.ndarray:
        if self.dephasing <= 0:
            return rho
        p = self.dephasing
        for s in range(self.n_sites):
            Z = self._ops["z"][s]
            rho = (1 - p) * rho + p * (Z @ rho @ Z)
        return rho

    def transform_sequence(self, seq: np.ndarray, sequence_index: int = 0) -> np.ndarray:
        seq = np.atleast_2d(np.asarray(seq, dtype=float))
        rho = self.rho0.copy()
        out = np.zeros((seq.shape[0], self.n_features_per_step))
        nf = _n_features(self)
        for t, u_t in enumerate(seq):
            rho = self._encode(rho, u_t)
            for v in range(self.n_virtual):
                rho = self.U.apply_rho(rho)
                feats = []
                for r in self.readout:
                    feats.append(np.array([float(np.real((O @ rho).diagonal().sum())) for O in self._ops[r]]))
                out[t, v * nf:(v + 1) * nf] = np.concatenate(feats)
            rho = self._dephase(rho)
        return out

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        return np.stack([self.transform_sequence(s, sequence_index=i).ravel() for i, s in enumerate(sequences)])


@dataclass
class ExactResetQRC:
    """Exact channel-level simulation of full reset injection, without density matrices.

    When every input qubit is reset at every step (``reset_encoded=True`` with
    ``reset_probability=1``), the state right after injection is a product
    ``sigma_rest ⊗ |Phi(u)><Phi(u)|`` of the non-input sites (``2^{N-n_in}``-dimensional mixed state)
    and the pure input state.  Diagonalising ``sigma_rest`` turns the channel into the unitary
    evolution of at most ``2^{N-n_in}`` pure states, so one step costs that many state-vector
    evolutions instead of an O(8^N) density-matrix update.  Results equal ``DensityMatrixQRC``
    (no dephasing, exact expectation values).
    """

    n_sites: int = 11
    J: float = 1.0
    Delta: float = 0.5
    lam: float = 0.0
    tau: float = 1.0
    theta: float = np.pi / 90
    encoded_sites: Sequence[int] | None = None
    defect_site: int | None = None
    encode_axis: Axis = "x"
    readout: Sequence[str] = ("x", "y", "z", "zz")
    perturbation: str = "defect"
    eig_cutoff: float = 1e-12

    # fields expected by _validate_common
    shots: None = None
    dephasing: float = 0.0

    def __post_init__(self):
        _validate_common(self)
        self.rest = tuple(s for s in range(self.n_sites) if s not in self.encoded_sites)
        self.order = self.rest + tuple(self.encoded_sites)      # axis order used to build states
        self.inverse = tuple(np.argsort(self.order))           # back to site order 0..N-1
        n_rest = len(self.rest)
        q = PLUS_I
        sigma = np.ones((1, 1), dtype=complex)
        for _ in range(n_rest):
            sigma = np.kron(sigma, np.outer(q, q.conj()))
        self.sigma0 = sigma

    @property
    def n_features_per_step(self) -> int:
        return _n_features(self)

    def _measure(self, states, probs) -> np.ndarray:
        feats = 0.0
        for p, psi in zip(probs, states):
            feats = feats + p * _sample_readout(psi, self.n_sites, self.readout, self._pairs, None, None)
        return feats

    def transform_sequence(self, seq: np.ndarray, sequence_index: int = 0) -> np.ndarray:
        seq = np.atleast_2d(np.asarray(seq, dtype=float))
        n = self.n_sites
        n_rest, n_in = len(self.rest), len(self.encoded_sites)
        sigma = self.sigma0
        out = np.zeros((seq.shape[0], self.n_features_per_step))
        for t, u_t in enumerate(seq):
            u_t = _check_inputs(u_t, n_in)
            phi = np.ones(1, dtype=complex)
            for u in u_t:
                phi = np.kron(phi, _input_state(self.encode_axis, self.theta * u))
            w, v = np.linalg.eigh(sigma)
            keep = w > self.eig_cutoff
            if not keep.any():                                   # never drop every component
                keep = w == w.max()
            w, v = w[keep], v[:, keep]
            cols = []
            for k in range(len(w)):
                full = np.kron(v[:, k], phi).reshape([2] * n)           # axes in self.order
                cols.append(np.transpose(full, self.inverse).reshape(-1))  # axes in site order
            evolved = self.U @ np.stack(cols, axis=1)                  # all states at once
            states = [evolved[:, k] for k in range(evolved.shape[1])]
            out[t] = self._measure(states, w)
            sigma = np.zeros((2 ** n_rest, 2 ** n_rest), dtype=complex)
            for p, psi in zip(w, states):
                m = np.transpose(psi.reshape([2] * n), self.order).reshape(2 ** n_rest, 2 ** n_in)
                sigma += p * (m @ m.conj().T)
            sigma = (sigma + sigma.conj().T) / 2
        return out

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        return np.stack([self.transform_sequence(s, sequence_index=i).ravel() for i, s in enumerate(sequences)])
