"""qrc_xxz — Quantum reservoir computing with a Heisenberg XXZ chain + single-site field defect.

A clean, tested, CPU-only re-implementation of the simulation code written for the master's
thesis "Quantum Reservoir Computing Utilizing Quantum Chaotic Systems with Heisenberg XXZ Spin
Chains" (Hokkaido University, 2024), plus the tools needed to brush the study up:

* :mod:`qrc_xxz.operators`   — spin-1/2 operators, Kronecker helpers, symmetry-sector bases
* :mod:`qrc_xxz.hamiltonian` — XXZ + defect Hamiltonians (full space and S^z / parity sectors)
* :mod:`qrc_xxz.reservoir`   — the legacy feature map (faithful), a sequential QRC with memory
                               (trajectory simulation) and an exact density-matrix version
* :mod:`qrc_xxz.tasks`       — memory capacity, IPC, NARMA, delayed XOR, Mackey–Glass
* :mod:`qrc_xxz.level_stats` — gap-ratio <r>, P(s) histograms, KL divergence, unfolding
* :mod:`qrc_xxz.data`        — UCI Robot Execution Failures loader
* :mod:`qrc_xxz.evaluation`  — repeated stratified cross-validation and classical baselines

Conventions
-----------
* Spin operators are ``S = sigma / 2`` (QuSpin ``pauli=False``), matching the legacy code.
  The thesis text (eq. 4.7) is written with Pauli matrices; energies there are 4x larger.
* Qubit 0 is the most-significant factor of every Kronecker product (``kron(q0, q1, ...)``),
  again matching the legacy code.
* ``hbar = 1``; evolution time ``tau`` is measured in units of ``1/J``.
"""

from .operators import SX, SY, SZ, PAULI_X, PAULI_Y, PAULI_Z, kron_all, op_on_site, sector_states
from .hamiltonian import xxz_defect_hamiltonian, xxz_defect_sector_hamiltonian, parity_blocks
from .reservoir import LegacyFeatureMap, SequentialQRC, DensityMatrixQRC, ExactResetQRC, plus_i_product_state
from .level_stats import gap_ratio, spacing_distribution, kl_to_references, R_POISSON, R_GOE, R_GOE_SURMISE
from .data import load_robot_failures
from .evaluation import repeated_cv_accuracy, baseline_table

__all__ = [
    "SX", "SY", "SZ", "PAULI_X", "PAULI_Y", "PAULI_Z", "kron_all", "op_on_site", "sector_states",
    "xxz_defect_hamiltonian", "xxz_defect_sector_hamiltonian", "parity_blocks",
    "LegacyFeatureMap", "SequentialQRC", "DensityMatrixQRC", "ExactResetQRC", "plus_i_product_state",
    "gap_ratio", "spacing_distribution", "kl_to_references", "R_POISSON", "R_GOE", "R_GOE_SURMISE",
    "load_robot_failures", "repeated_cv_accuracy", "baseline_table",
]

__version__ = "0.1.0"
