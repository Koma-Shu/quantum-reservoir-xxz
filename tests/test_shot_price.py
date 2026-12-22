import numpy as np
import pytest
from scipy.linalg import expm

from qrc_xxz.hamiltonian import xxz_defect_hamiltonian
from qrc_xxz.operators import SZ, op_on_site
from qrc_xxz.reservoir import DensityMatrixQRC, ExactResetQRC
from qrc_xxz import shot_price as sp

N, ENC = 5, (1, 3)
U = np.random.default_rng(3).uniform(-1, 1, 400)
W = 100


def rec(h=None, **kw):
    kw = dict(dict(encoded_sites=ENC), **kw)
    return sp.ShotReservoir(n_sites=N, theta=1.0, fields=h, **kw).simulate(U, washout=W)


@pytest.fixture(scope="module")
def base():
    return rec(keep_states=True)


def test_field_propagator_matches_dense_exponential():
    h = [0.3, -0.2, 0.0, 0.7, 1.1]
    H = xxz_defect_hamiltonian(N, 1.0, 0.5, 0.0) + sum(x * op_on_site(N, j, SZ).toarray() for j, x in enumerate(h))
    assert np.allclose(sp.FieldPropagator(N, 1.0, 0.5, h, 0.8).dense(), expm(-0.8j * H))


def test_features_match_package_channels():
    h = sp.field_pattern(N, "single", 0.4, site=0)
    F = rec(h).F
    seq = np.repeat(U[:, None], 2, axis=1)
    kw = dict(n_sites=N, theta=1.0, encoded_sites=ENC, lam=0.4, defect_site=0, encode_axis="x", readout=("x", "y", "z", "zz"))
    assert np.allclose(F, ExactResetQRC(**kw).transform_sequence(seq)[W:], atol=1e-10)
    assert np.allclose(F, DensityMatrixQRC(reset_encoded=True, **kw).transform_sequence(seq)[W:], atol=1e-10)


def test_shot_covariance_against_operators_and_mean(base):
    rho = sp.density(base.A[7])
    n = N
    P = {b: [op_on_site(n, i, m).toarray() for i in range(n)] for b, m in
         zip("xyz", (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])))}
    ops = P["x"] + P["y"] + P["z"] + [P["z"][i] @ P["z"][i + 1] for i in range(n - 1)]
    f = np.array([np.trace(rho @ O).real for O in ops])
    V = np.zeros((len(ops),) * 2)
    setting = [0] * n + [1] * n + [2] * (2 * n - 1)
    for i, A in enumerate(ops):
        for j, B in enumerate(ops):
            if setting[i] == setting[j]:
                V[i, j] = np.trace(rho @ A @ B).real - f[i] * f[j]
    assert np.allclose(base.F[7], f, atol=1e-10)
    assert np.allclose(base.history_covariance(7), V, atol=1e-10)
    assert np.allclose(base.mean_covariance(), np.mean([base.history_covariance(t) for t in range(len(base.F))], axis=0))


def test_sampling_has_the_exact_mean_and_covariance(base):
    r = sp.ShotRecord(N, np.repeat(base.F[:1], 40000, 0), np.repeat(base.P[:1], 40000, 0))
    x = r.sample(20, np.random.default_rng(0))
    assert np.abs(x.mean(0) - base.F[0]).max() < 5 / np.sqrt(20 * 40000)
    assert np.abs(20 * np.cov(x.T) - base.history_covariance(0)).max() < 0.05


def test_zero_field_locking_and_noise_block(base):
    Qe, Qo = sp.mirror_bases(N)
    assert Qe.shape[1] == 2 * N + 1 and Qo.shape[1] == 2 * N - 2
    assert np.abs(base.F @ Qo).max() < 1e-10
    assert np.abs(Qe.T @ base.mean_covariance() @ Qo).max() < 1e-10


def test_total_equals_sum_over_complete_target_set(base):
    G, V = sp.gram(base.F), base.mean_covariance()
    T = len(base.F)
    Q = np.linalg.qr(np.hstack([np.ones((T, 1)), np.random.default_rng(0).normal(size=(T, T - 1))]))[0][:, 1:] * np.sqrt(T)
    cb = sp.block_covariances(base.F, Q, 10)
    assert np.isclose(sp.quad_capacity(sp.resolvent(G, V, 1e4), cb)[0], sp.total_capacity(G, V, 1e4))


def test_unlocking_formula_is_the_block_identity(base):
    """With features F0 + lam*F1 and block-diagonal noise V0 the formula is exact at any lam."""
    Qe, Qo = sp.mirror_bases(N)
    F1 = np.random.default_rng(1).normal(size=base.F.shape) @ (Qo @ Qo.T) + base.F @ np.random.default_rng(2).normal(size=(19, 19)) @ (Qo @ Qo.T)
    V0 = base.mean_covariance()
    th = sp.UnlockingFormula(base.F, F1, V0, Qe, Qo)
    Y = sp.delay_targets(U, 2, washout=W)
    c, c0, cl = th.covariances(Y), sp.block_covariances(base.F, Y), None
    for lam, S in ((0.01, 1e3), (0.5, 1e5)):
        F = base.F + lam * F1
        G, G0 = sp.gram(F), sp.gram(base.F)
        assert np.isclose(th.total_gain(lam, S), sp.total_capacity(G, V0, S) - sp.total_capacity(G0, V0, S), rtol=1e-6)
        ex = np.subtract(sp.quad_capacity(sp.resolvent(G, V0, S), sp.block_covariances(F, Y)),
                         sp.quad_capacity(sp.resolvent(G0, V0, S), c0))
        assert np.allclose(sp.quad_capacity(th.gain_form(lam, S), c), ex, rtol=1e-6)
        assert th.naive_total(lam, S) >= th.total_gain(lam, S)


def test_sld_norm_is_the_variational_maximum():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = m @ m.conj().T
    rho /= np.trace(rho).real
    X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    X = X + X.conj().T
    from scipy.linalg import solve_sylvester
    L = solve_sylvester(rho, rho, 2 * X)
    n2 = sp.SLDMetric(rho).norm2(X)
    assert np.isclose(n2, np.trace(X @ L).real)
    for _ in range(50):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        A = A + A.conj().T
        assert np.trace(X @ A).real ** 2 / np.trace(rho @ A @ A).real <= n2 * (1 + 1e-12)


@pytest.mark.parametrize("memoryless", [False, True])
def test_measurement_independent_bound(memoryless):
    r = rec(sp.field_pattern(N, "single", 0.3), keep_states=True, memoryless=memoryless)
    rhos = [sp.density(a) for a in r.A]
    bar = np.mean(rhos, axis=0)
    met = sp.SLDMetric(bar)
    Z = sp.state_vectors(met, (x - bar for x in rhos))
    k = sp.kernel_spectrum(Z)
    assert k.max() <= 1 + 1e-9 and np.isclose(k.sum(), np.mean(np.sum(Z ** 2, 1)))
    for S in (1, 10, 1e3, 1e6):
        C = sp.total_capacity(sp.gram(r.F), r.mean_covariance(), S)
        assert C <= sp.refined_bound(k, S) * (1 + 1e-6)
        assert sp.refined_bound(k, S) <= sp.linear_bound(k.sum(), S) * (1 + 1e-9)


def test_memoryless_map_depends_on_current_input_only():
    q = sp.ShotReservoir(n_sites=N, theta=1.0, encoded_sites=ENC, memoryless=True)
    p = np.random.default_rng(0).permutation(50)
    assert np.allclose(q.simulate(U[:50]).F[p], q.simulate(U[:50][p]).F)


def test_cross_fitting_removes_the_noise_bias():
    rng = np.random.default_rng(0)
    F, Y = rng.normal(size=(2000, 10)), rng.normal(size=(2000, 300))
    full, cross = sp.quad_capacity(np.eye(10), sp.block_covariances(F, Y))
    assert np.isclose(full, 10 * 300 / 2000, rtol=0.15) and abs(cross) < 0.1


def test_echo_state_check():
    d = sp.echo_state_distance(dict(n_sites=N, theta=1.0, encoded_sites=ENC), U, (0, 300))
    assert d[300] < 1e-8 < d[0]


@pytest.mark.parametrize("kind", ["opposite", "single"])
def test_corrected_formula_is_exact_to_second_order(kind):
    """At fixed S the even-in-lambda part of the exact gain agrees with the corrected formula to O(lam^4).

    Fields well above the difference step h, so that the O(h^2) error of the derivatives is negligible."""
    h = 0.003
    r = {l: rec(sp.field_pattern(N, kind, l)) for l in (0.0, h, -h, 0.03, -0.03, 0.06, -0.06)}
    F, V = {l: x.F for l, x in r.items()}, {l: x.mean_covariance() for l, x in r.items()}
    th = sp.CorrectedFormula(F[0.0], (F[h] - F[-h]) / (2 * h), (F[h] + F[-h] - 2 * F[0.0]) / h ** 2,
                             V[0.0], (V[h] - V[-h]) / (2 * h), (V[h] + V[-h] - 2 * V[0.0]) / h ** 2, *sp.mirror_bases(N))
    tot = lambda l, S: sp.total_capacity(sp.gram(F[l]), V[l], S)
    gain = lambda l, S: (tot(l, S) + tot(-l, S)) / 2 - tot(0.0, S)
    err = [abs(gain(l, 1e2) - th.corrected_total(l, 1e2)) for l in (0.03, 0.06)]
    assert 12 < err[1] / err[0] < 20                     # O(lam^4) remainder where x << 1
    assert np.isclose(th.corrected_total(0.03, 1e4), gain(0.03, 1e4), rtol=0.02)   # x = 9, saturating


def test_custom_pattern():
    assert np.allclose(sp.field_pattern(N, "custom:4=0.5,1=-1", 0.2), [0, -0.2, 0, 0, 0.1])


def test_field_reversal_equals_input_reversal():
    """The pi rotation about y maps (h, u) -> (-h, -u); totals and parities are therefore even in the field."""
    a = sp.ShotReservoir(n_sites=N, theta=1.0, encoded_sites=ENC, fields=sp.field_pattern(N, "single", 0.2)).simulate(U, W)
    b = sp.ShotReservoir(n_sites=N, theta=1.0, encoded_sites=ENC, fields=sp.field_pattern(N, "single", -0.2)).simulate(-U, W)
    sign = np.array([-1] * N + [1] * N + [-1] * N + [1] * (N - 1))
    assert np.allclose(a.F, b.F * sign)
    assert np.isclose(sp.total_capacity(sp.gram(a.F), a.mean_covariance(), 1e3), sp.total_capacity(sp.gram(b.F), b.mean_covariance(), 1e3))
