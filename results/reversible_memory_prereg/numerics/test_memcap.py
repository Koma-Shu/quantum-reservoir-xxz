"""Brute-force checks: python3 -m pytest -q test_memcap.py"""
import numpy as np, scipy.linalg as sla, itertools
import memcap as m
from manybody import Chain
S = np.array([1e1, 1e3, 1e5, 1e7])

def naive_K(L, g, T, t=1.0):          # complex, no gauge, plain loop
    h = np.diag(np.ones(L-1), 1); h = h+h.T; V = sla.expm(-1j*t*h); D = np.full((L, L), np.exp(-g)); np.fill_diagonal(D, 1)
    X = np.zeros((L, L), complex); X[0, 0] = 1; Ks = []; As = []; iu = np.triu_indices(L, 1)
    for _ in range(T):
        X = D*(V@X@V.conj().T); Ks.append(np.diag(X).real.copy())
        As.append(np.concatenate([np.diag(X).real, np.sqrt(2)*X[iu].real, np.sqrt(2)*X[iu].imag])); X[0] = 0; X[:, 0] = 0
    return np.array(Ks), np.array(As)

def mcK(K): return m.mc(np.linalg.svd(K, compute_uv=False)**2, S)

def test_finite_g_vs_naive():
    for g in (0.1, 0.7, 3.0):
        K, A = naive_K(6, g, 1500); r = m.finite_g(6, g, bilinears=True)
        assert np.allclose(m.mc(r['mu'], S), mcK(K), atol=1e-4); assert np.allclose(m.mc(r['mu_all'], S), mcK(A), atol=1e-4)

def test_full_dephasing_vs_naive_and_large_g():
    K, _ = naive_K(8, 60., 3000); a = m.mc(m.full_dephasing(8)['mu'], S)
    assert np.allclose(a, mcK(K), atol=1e-6); assert np.allclose(a, m.mc(m.finite_g(8, 60.)['mu'], S), atol=1e-4)

def test_coherent_vs_naive():
    K, _ = naive_K(6, 0., 3000); assert np.allclose(m.mc(m.coherent(6, 3000)['mu'], S), mcK(K), atol=1e-6)

def test_relaxation_time():
    for g in (0.2, 2.0):
        r = m.finite_g(8, g, smax=1e14); assert abs(r['T_relax']/m.T_relax(8, g)-1) < 0.02

def test_smith_general():
    rng = np.random.default_rng(0); B = rng.normal(size=(7, 7)); B *= .95/np.abs(np.linalg.eigvals(B)).max(); w = rng.normal(size=7); R = rng.normal(size=(5, 7))
    K = []; v = w.copy()
    for _ in range(2000): K.append(R@v); v = B@v
    assert np.allclose(m.mc(m.linear_mc(B, w, R), S), mcK(np.array(K)), atol=1e-6)

def test_walks_stochastic():
    for M in (m.biased_walk(9, .4, open_end=False), m.persistent_walk(9, .2)): assert np.allclose(M.sum(0), 1) and M.min() >= 0
    P = m.persistent_walk(9, .2); assert np.allclose(P.sum(1), 1)

def test_manybody_response_equals_two_point_equations():
    """2^L density matrices with Jordan-Wigner-free spin code: response of <Z_j> to a unit kick, also at eps=1 (exact linearity)."""
    L = 4
    for g in (0., 0.5):
        ch = Chain(L, g); K, _ = naive_K(L, g, 12)
        for eps in (0.1, 1.0):
            rho = np.eye(2**L)/2**L
            for n in range(12):
                rho = ch.step(rho, eps if n == 0 else 0.0)
                assert np.allclose(ch.z(rho), eps*K[n], atol=1e-12)

def test_mc_equals_regression():
    """sum over delays of optimal squared correlation = trace formula"""
    K, _ = naive_K(5, .5, 800); s = 1e3; C = K.T@K; cap = np.einsum('ti,ij,tj->', K, np.linalg.inv(C+np.eye(5)/s), K)
    assert abs(cap-m.mc(np.linalg.eigvalsh(C), s)[0]) < 1e-8

def test_biased_walk_vs_naive_and_bound():
    r = m.biased_walk_mc(12, .3); M = m.biased_walk(12, .3); x = M[:, 0]; K = []
    for _ in range(4000): K.append(x); y = x.copy(); y[0] = 0; x = M@y
    v = m.mc(r['mu'], S); assert np.allclose(v, mcK(np.array(K)), atol=1e-6)
    assert np.all(v <= m.bound(S, r['mumax_metric'], r['lam_min'], r['lam_max'], extra=1))

def test_pm1_walk_is_symmetric():
    L = 7; M = m.persistent_walk(L, .5); R = np.kron(np.eye(L), np.ones((1, 2))); N = R@M@(R.T/2); assert np.allclose(N, N.T); assert np.allclose(R@M@M@(R.T/2), N@N)
