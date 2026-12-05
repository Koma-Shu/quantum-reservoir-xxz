import numpy as np
from scipy.linalg import eigh

from qrc_xxz.hamiltonian import (
    centre_site, legacy_defect_site, parity_blocks, xxz_defect_hamiltonian, xxz_defect_sector_hamiltonian,
)
from qrc_xxz.operators import SZ, op_on_site, sector_states


def test_sites():
    assert centre_site(11) == 5
    assert legacy_defect_site(11) == 6
    assert centre_site(15) == 7 and legacy_defect_site(15) == 8


def test_full_hamiltonian_is_real_symmetric_and_conserves_sz():
    n = 7
    H = xxz_defect_hamiltonian(n, 1.0, 0.5, 0.7)
    H_even_n = xxz_defect_hamiltonian(6, 1.0, 0.5, 0.7, defect_site=2)  # even N needs an explicit site
    assert np.allclose(H_even_n, H_even_n.T)
    assert np.allclose(H, H.T)
    Sz_tot = sum(op_on_site(n, i, SZ, sparse=False) for i in range(n)).real
    assert np.allclose(H @ Sz_tot, Sz_tot @ H)


def test_two_site_hamiltonian_explicit():
    # J(SxSx+SySy+Delta SzSz) + lam Sz_0 on 2 sites: singlet/triplet energies
    J, Delta, lam = 1.0, 0.5, 0.0
    H = xxz_defect_hamiltonian(2, J, Delta, lam, defect_site=0)
    E = np.sort(np.linalg.eigvalsh(H))
    # |uu>,|dd>: J*Delta/4 ; |ud>+|du>: -J*Delta/4 + J/2 ; |ud>-|du>: -J*Delta/4 - J/2
    expected = np.sort([J * Delta / 4, J * Delta / 4, -J * Delta / 4 + J / 2, -J * Delta / 4 - J / 2])
    assert np.allclose(E, expected)


def test_sector_hamiltonian_matches_full_space_block():
    n, nup = 7, 3
    J, Delta, lam = 1.0, 0.5, 0.4
    Hs, states = xxz_defect_sector_hamiltonian(n, J, Delta, lam, nup, defect_site=3)
    Hf = xxz_defect_hamiltonian(n, J, Delta, lam, defect_site=3)
    block = Hf[np.ix_(states, states)]
    assert np.allclose(Hs, block)
    # and the block is closed (no coupling to other sectors)
    others = np.setdiff1d(np.arange(2 ** n), states)
    assert np.allclose(Hf[np.ix_(states, others)], 0)


def test_parity_blocks_valid_only_for_centre_defect():
    n, nup = 7, 3
    H, st = xxz_defect_sector_hamiltonian(n, 1.0, 0.5, 0.6, nup, defect_site=centre_site(n))
    He, Ho, comm = parity_blocks(H, st, n)
    assert comm < 1e-12
    assert He.shape[0] + Ho.shape[0] == H.shape[0]
    E_blocks = np.sort(np.concatenate([eigh(He, eigvals_only=True), eigh(Ho, eigvals_only=True)]))
    assert np.allclose(E_blocks, eigh(H, eigvals_only=True))
    # off-centre defect breaks reflection symmetry
    H2, _ = xxz_defect_sector_hamiltonian(n, 1.0, 0.5, 0.6, nup, defect_site=legacy_defect_site(n))
    _, _, comm2 = parity_blocks(H2, st, n, require_symmetric=False)
    assert np.isclose(comm2, 0.6)


def test_even_n_and_bad_sites_are_rejected():
    import pytest
    with pytest.raises(ValueError):
        centre_site(8)
    with pytest.raises(IndexError):
        xxz_defect_hamiltonian(5, 1.0, 0.5, 0.1, defect_site=5)
    with pytest.raises(IndexError):
        xxz_defect_sector_hamiltonian(5, 1.0, 0.5, 0.1, 2, defect_site=-1)


def test_other_perturbations_match_full_space_and_keep_symmetries():
    n, nup = 7, 3
    for pert in ("nnn", "staggered"):
        Hs, st = xxz_defect_sector_hamiltonian(n, 1.0, 0.5, 0.4, nup, perturbation=pert)
        Hf = xxz_defect_hamiltonian(n, 1.0, 0.5, 0.4, perturbation=pert)
        assert np.allclose(Hs, Hf[np.ix_(st, st)])
        He, Ho, comm = parity_blocks(Hs, st, n)  # both perturbations are reflection symmetric for odd N
        assert comm < 1e-12
    H = xxz_defect_hamiltonian(2, 1.0, 0.5, 0.3, perturbation="staggered")
    assert np.allclose(np.diag(H), [0.125, -0.125 + 0.3, -0.125 - 0.3, 0.125])
