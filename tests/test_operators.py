import numpy as np

from qrc_xxz.operators import (
    PAULI_X, PAULI_Y, PAULI_Z, SZ, apply_single_qubit_gates, kron_all, op_on_site, reflect_state,
    rotation_diagonal, sector_states, single_qubit_rotation, single_site_expectations, site_bits,
    two_site_zz_expectations,
)


def random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return psi / np.linalg.norm(psi)


def test_op_on_site_sparse_matches_dense():
    for site in range(4):
        a = op_on_site(4, site, PAULI_Y, sparse=True).toarray()
        b = op_on_site(4, site, PAULI_Y, sparse=False)
        assert np.allclose(a, b)


def test_site0_is_most_significant():
    # Z on site 0 should be diag(+1 x 2^{N-1}, -1 x 2^{N-1})
    z0 = op_on_site(3, 0, PAULI_Z, sparse=False)
    assert np.allclose(np.diag(z0).real, [1, 1, 1, 1, -1, -1, -1, -1])
    assert site_bits(0b100, 3) == [1, 0, 0]


def test_single_site_expectations_match_dense():
    n = 5
    psi = random_state(n)
    for op in (PAULI_X, PAULI_Y, PAULI_Z):
        fast = single_site_expectations(psi, n, op)
        slow = [np.vdot(psi, op_on_site(n, l, op, sparse=False) @ psi).real for l in range(n)]
        assert np.allclose(fast, slow)


def test_two_site_zz_matches_dense():
    n = 5
    psi = random_state(n, 1)
    pairs = [(0, 1), (1, 3), (2, 4)]
    fast = two_site_zz_expectations(psi, n, pairs)
    for k, (i, j) in enumerate(pairs):
        zz = op_on_site(n, i, PAULI_Z, sparse=False) @ op_on_site(n, j, PAULI_Z, sparse=False)
        assert np.isclose(fast[k], np.vdot(psi, zz @ psi).real)


def test_rotation_diagonal_matches_kron_of_rz():
    angles = np.array([0.3, -1.2, 2.0])
    rz = [np.diag([np.exp(-1j * a / 2), np.exp(1j * a / 2)]) for a in angles]
    assert np.allclose(np.diag(kron_all(rz)), rotation_diagonal(3, angles))


def test_apply_single_qubit_gates_matches_dense():
    n = 4
    psi = random_state(n, 2)
    g1, g2 = single_qubit_rotation("x", 0.7), single_qubit_rotation("y", -0.4)
    fast = apply_single_qubit_gates(psi, n, {1: g1, 3: g2})
    slow = kron_all([np.eye(2), g1, np.eye(2), g2]) @ psi
    assert np.allclose(fast, slow)


def test_sector_states_count_and_magnetisation():
    n, nup = 6, 2
    st = sector_states(n, nup)
    assert len(st) == 15
    for s in st:
        assert sum(1 - b for b in site_bits(int(s), n)) == nup  # bit 0 == up


def test_reflect_state_is_involution():
    for s in range(2 ** 5):
        assert reflect_state(reflect_state(s, 5), 5) == s
    assert reflect_state(0b10000, 5) == 0b00001
