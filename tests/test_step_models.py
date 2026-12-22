import numpy as np
import pytest
from scipy.linalg import expm

from qrc_xxz import shot_price as sp
from qrc_xxz import step_models as sm
from qrc_xxz.operators import PAULI_X, PAULI_Z, SX, SZ, op_on_site

U = np.random.default_rng(3).uniform(-1, 1, 260)
W = 100
CASES = [("tfim", 5, (1, 3)), ("tfim", 5, (0, 2, 4)), ("randxxz", 5, (1, 3)), ("randxxz", 5, (0, 2, 4)),
         ("brickwork", 6, (1, 4)), ("brickwork", 6, (0, 2, 3, 5))]


def run(model, n, enc, h=None, **kw):
    return sp.ShotReservoir(n_sites=n, theta=1.0, encoded_sites=enc, fields=h, model=model, **kw).simulate(U, washout=W)


def test_dense_path_agrees_with_the_xxz_propagator():
    h = [0.3, -0.2, 0.0, 0.7, 1.1]
    D = sm.step_unitary("xxz", 5, h, 0.8, Delta=0.5)
    F = sp.FieldPropagator(5, 1.0, 0.5, h, 0.8)
    assert np.allclose(D, F.dense())
    x = np.random.default_rng(0).normal(size=(32, 3)) + 0j
    assert np.allclose(sm.DensePropagator(D) @ x, F @ x) and np.allclose(sm.DensePropagator(D) @ x[:, 0], F @ x[:, 0])
    a, b = run("xxz", 5, (1, 3), h), run("xxz", 5, (1, 3), h, fields_x=np.zeros(5))    # second: dense unitary
    assert isinstance(sp.ShotReservoir(n_sites=5, encoded_sites=(1, 3)).U, sp.FieldPropagator)
    assert np.allclose(a.F, b.F, atol=1e-10) and np.allclose(a.mean_covariance(), b.mean_covariance(), atol=1e-10)


def test_hamiltonian_models_against_explicit_operators():
    n, X, Z = 3, PAULI_X, PAULI_Z
    k = lambda *m: np.kron(np.kron(m[0], m[1]), m[2])
    I = np.eye(2)
    H = k(Z, Z, I) + k(I, Z, Z) + 0.5 * (k(X, I, I) + k(I, X, I) + k(I, I, X)) + 0.1 * k(Z, I, I) - 0.1 * k(I, I, Z)
    assert np.allclose(sm.step_unitary("tfim", 3, [0.2, 0, -0.2], 1.0, g=0.5), expm(-1j * H))
    # transverse field: coefficient of the Pauli matrix X
    H = sm.xxz_bond_hamiltonian([1, 1], [0.5, 0.5]) + 0.3 * k(X, I, I)
    assert np.allclose(sm.step_unitary("xxz", 3, [0, 0, 0], 1.0, fields_x=[0.3, 0, 0]), expm(-1j * H))


def test_random_bonds_are_the_registered_ones():
    d = np.random.default_rng(20261223).uniform(-1, 1, 6)           # xi0, eta0, xi1, eta1, xi2, eta2
    J, D = sm.randxxz_bonds(7)
    assert np.allclose(J[:3], 1 + 0.3 * d[::2]) and np.allclose(D[:3], 0.5 * (1 + 0.3 * d[1::2]))
    assert np.array_equal(J, J[::-1]) and np.array_equal(D, D[::-1])
    assert np.all(np.abs(J - 1) <= 0.3) and np.all(np.abs(D - 0.5) <= 0.15) and np.ptp(J) > 0.01
    # the draws do not depend on the size, so N = 5 uses the outer bonds of N = 7
    assert np.array_equal(sm.randxxz_bonds(5)[0][:2], J[:2])


def test_brickwork_gates():
    H = sm.brickwork_generators(8)
    assert len(H) == 7 and all(np.allclose(h, h.conj().T) for h in H)
    assert np.allclose([np.abs(np.linalg.eigvalsh(h)).max() for h in H[:3]], 1)
    assert np.allclose(H[3], sm.SWAP @ H[3] @ sm.SWAP) and np.abs(np.linalg.eigvalsh(H[3])).max() <= 1
    for j in range(3):
        assert np.allclose(H[6 - j], sm.SWAP @ H[j] @ sm.SWAP) and not np.allclose(H[6 - j], H[j])
    # layer order and gate placement, N = 4: bonds (0,1),(2,3), then (1,2), then the edge rotations
    h, lam = sm.brickwork_generators(4), 0.4
    g = [expm(-1j * x) for x in h]
    rot = np.kron(np.kron(expm(-1j * lam * PAULI_Z / 4), np.eye(4)), expm(1j * lam * PAULI_Z / 4))
    want = rot @ np.kron(np.kron(np.eye(2), g[1]), np.eye(2)) @ np.kron(g[0], g[2])
    assert np.allclose(sm.step_unitary("brickwork", 4, sp.field_pattern(4, "opposite", lam), 1.0), want)
    with pytest.raises(ValueError):
        sm.brickwork_generators(5)


@pytest.mark.parametrize("model,n", [("tfim", 5), ("randxxz", 5), ("brickwork", 6)])
def test_step_unitary_and_mirror_covariance(model, n):
    p = sp.mirror_permutation(n)
    mirror = lambda M: M[np.ix_(p, p)]
    step = lambda lam: sm.step_unitary(model, n, sp.field_pattern(n, "opposite", lam), 1.0)
    assert np.allclose(step(0.3) @ step(0.3).conj().T, np.eye(2 ** n))
    assert np.allclose(mirror(step(0.0)), step(0.0))
    assert np.allclose(mirror(step(0.3)), step(-0.3)) and not np.allclose(mirror(step(0.3)), step(0.3), atol=1e-3)


@pytest.mark.parametrize("model,n,enc", CASES)
def test_zero_field_locking(model, n, enc):
    Qe, Qo = sp.mirror_bases(n)
    assert Qe.shape[1] == (2 * n + 1 if n % 2 else 2 * n) and Qe.shape[1] + Qo.shape[1] == 4 * n - 1
    r = run(model, n, enc)
    assert np.abs(r.F @ Qo).max() < 1e-10 and np.abs(Qe.T @ r.mean_covariance() @ Qo).max() < 1e-10
    assert np.linalg.matrix_rank(sp.centred(r.F), tol=1e-9) <= Qe.shape[1]
    assert np.abs(run(model, n, enc, sp.field_pattern(n, "opposite", 0.3)).F @ Qo).max() > 1e-3


def test_common_input_shift_is_a_rotation_about_z():
    """Encoding exp(-i pi u Z/2), zero field: u -> u + c rotates every spin, so Z and ZZ do not change and X, Y rotate."""
    kw = dict(n_sites=5, theta=np.pi, encoded_sites=(1, 3), encode_axis="z")
    long = np.random.default_rng(5).uniform(-1, 1, 420)
    c = 0.3
    a = sp.ShotReservoir(**kw).simulate(long, washout=300).F
    b = sp.ShotReservoir(**kw).simulate(np.mod(long + c + 1, 2) - 1, washout=300).F
    assert np.allclose(a[:, 10:], b[:, 10:], atol=1e-9) and a[:, 10:].std() > 0.01
    x, y = a[:, :5], a[:, 5:10]
    assert np.allclose(b[:, :5], np.cos(np.pi * c) * x - np.sin(np.pi * c) * y, atol=1e-9)
