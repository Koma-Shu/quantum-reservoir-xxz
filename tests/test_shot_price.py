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


# ---------------------------------------------------------------------------------------------
# measurement-independent bounds: truncation, copy accounting, shared shots
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def field_states():
    """Record at an opposite field, SLD vectors of all centred states, odd sector in the Q metric."""
    r = rec(sp.field_pattern(N, "opposite", 0.3), keep_states=True)
    rhos = [sp.density(a) for a in r.A]
    bar, perm = np.mean(rhos, axis=0), sp.mirror_permutation(N)
    met = sp.SLDMetric(bar)
    Z = sp.state_vectors(met, (x - bar for x in rhos))
    met_e, bar_o = sp.SLDMetric(bar - sp.odd_part(bar, perm)), sp.odd_part(bar, perm)
    Zo = sp.state_vectors(met_e, (sp.odd_part(x - bar, perm) for x in rhos))
    return dict(r=r, rhos=rhos, bar=bar, perm=perm, met=met, Z=Z, met_e=met_e, bar_o=bar_o, Zo=Zo, zm=met_e.vector(bar_o))


def test_factored_vectors_equal_dense_ones(field_states):
    s = field_states
    A, p = s["r"].A[5], s["perm"]
    v = s["met"].factored_vector([(1.0, A)], s["met"].rotate(s["bar"]))
    assert np.allclose(v, s["Z"][5], atol=1e-9)
    v = s["met_e"].factored_vector([(0.5, A), (-0.5, A[p])], s["met_e"].rotate(s["bar_o"]))
    assert np.allclose(v, s["Zo"][5], atol=1e-9)


def test_q_metric_is_the_variational_maximum(field_states):
    """||X||_Q^2 = max over odd A of (Tr X A)^2 / Var_rho_bar(A), with the mean of A subtracted."""
    s = field_states
    X = sp.odd_part(s["rhos"][3] - s["bar"], s["perm"])
    zq = sp.odd_metric_correction(s["Zo"][3:4].copy(), s["zm"])[0]
    n2 = float(zq @ zq)
    assert n2 > float(s["Zo"][3] @ s["Zo"][3]) * (1 + 1e-6)
    rng = np.random.default_rng(0)
    B = []
    for _ in range(40):
        M = rng.normal(size=X.shape) + 1j * rng.normal(size=X.shape)
        B.append(sp.odd_part(M + M.conj().T, s["perm"]))
    me = s["met_e"]                                                 # the maximiser: SLD of X + t * bar_o at the even part
    t = float(s["Zo"][3] @ s["zm"]) / (1 - float(s["zm"] @ s["zm"]))
    R = me.rotate(X + t * s["bar_o"]) * me.g ** 2
    L = me.W @ R @ me.W.conj().T
    var = lambda A: np.trace(s["bar"] @ A @ A).real - np.trace(s["bar"] @ A).real ** 2
    val = lambda A: np.trace(X @ A).real ** 2 / var(A)
    assert np.isclose(val(L), n2, rtol=1e-6)
    assert all(val(A) <= n2 * (1 + 1e-9) and val(L + 1e-3 * A) <= n2 * (1 + 1e-9) for A in B)


def test_truncated_bounds(field_states):
    s, (Qe, Qo) = field_states, sp.mirror_bases(N)
    r = s["r"]
    G, V, k = sp.gram(r.F), r.mean_covariance(), sp.kernel_spectrum(s["Z"])
    so = sp.kernel_spectrum(sp.odd_metric_correction(s["Zo"].copy(), s["zm"]))
    varsigma = sp.noise_cross_singular_values(V, Qe, Qo)
    assert 1e-3 < varsigma.max() < 1 and so.max() < 1
    for S in (1, 10, 1e2, 1e4, 1e6):
        C, p = sp.total_capacity(G, V, S), G.shape[0]
        assert C <= sp.refined_bound(k, S, p) <= min(p, sp.refined_bound(k, S))
        Co = sp.total_capacity(Qo.T @ G @ Qo, Qo.T @ V @ Qo, S)
        assert Co <= sp.refined_bound(so, S, Qo.shape[1]) <= min(Qo.shape[1], sp.linear_bound(so.sum(), S))
        U = C - sp.total_capacity(Qe.T @ G @ Qe, Qe.T @ V @ Qe, S)
        b, T1, T2 = sp.shared_shot_bound(so, varsigma, S)
        assert 0 < U <= b and np.isclose(b, T1 + T2 + 2 * np.sqrt(T1 * T2))
    # the truncation keeps the largest terms, whatever the order of the input
    assert np.isclose(sp.refined_bound(np.array([0.1, 0.5, 0.2]), 1, 2), sp.saturating(0.5, 1) + sp.saturating(0.2, 1))


def test_shared_shot_bound_needs_the_noise_term():
    """One odd feature without any signal: U comes from the shared-shot noise alone, below T2 but not below n chi_o^2 = 0."""
    V = np.array([[1.0, 0.6], [0.6, 1.0]])                          # even and odd feature of one setting
    varsigma = sp.noise_cross_singular_values(V, np.eye(2)[:, :1], np.eye(2)[:, 1:])
    assert np.isclose(varsigma[0], 0.6)
    best = 0.0
    for g in (0.1, 0.5, 1.0, 2.0):
        G = np.diag([g, 0.0])
        U = float(np.trace(np.linalg.solve(G + V, G))) - g / (g + 1)
        b, T1, T2 = sp.shared_shot_bound(np.zeros(3), varsigma, 1)
        assert T1 == 0 and 0 < U <= b == pytest.approx(T2)
        best = max(best, U / T2)
    assert best > 0.5


def _largest_ratio(s, S):
    """Largest C_y / f_n(F_y) over the targets that make C_y / F_y stationary in the span of the centred features."""
    r = s["r"]
    Fc = sp.centred(r.F)
    T = len(Fc)
    L = np.linalg.cholesky(sp.gram(r.F) + r.mean_covariance() / S)
    a = np.linalg.solve(L, Fc.T) / np.sqrt(T)                       # C_y = |a y|^2 / T for |y|^2 = T
    z = s["Z"] / np.sqrt(T)                                         # F_y = |z^T y|^2 / T
    q = np.linalg.svd(Fc, full_matrices=False)[0]
    A, K = (a @ q).T @ (a @ q), (z.T @ q).T @ (z.T @ q)
    from scipy.linalg import eigh
    Y = q @ eigh(A, K)[1]
    Y = Y / Y.std(axis=0)
    C, F = sp.target_capacities(r.F, r.mean_covariance(), S, Y), sp.target_norms(s["Z"], Y)
    return float(np.max(C / sp.saturating(F, S)))


def test_copy_accounting(field_states, monkeypatch):
    """S shots in each of the three settings are n = 3S copies: the per-target bound holds with 3S and fails with S."""
    assert sp.N_SETTINGS == 3
    assert _largest_ratio(field_states, 1) <= 1 + 1e-9
    monkeypatch.setattr(sp, "N_SETTINGS", 1)
    assert _largest_ratio(field_states, 1) > 1.05


def test_per_target_bound_for_delay_targets(field_states):
    r = field_states["r"]
    for d in (1, 2):
        Y = sp.delay_targets(U, d, washout=W)
        F = sp.target_norms(field_states["Z"], Y)
        X = np.einsum("t,tij->ij", Y[:, 0], np.array(field_states["rhos"])) / len(Y)
        assert np.isclose(F[0], field_states["met"].norm2(X), rtol=1e-6)
        for S in (1, 1e2, 1e4):
            C = sp.target_capacities(r.F, r.mean_covariance(), S, Y)
            full = sp.quad_capacity(sp.resolvent(sp.gram(r.F), r.mean_covariance(), S), sp.block_covariances(r.F, Y))[0]
            assert np.isclose(C.sum(), full) and np.all(C <= sp.saturating(F, S) * (1 + 1e-9))
