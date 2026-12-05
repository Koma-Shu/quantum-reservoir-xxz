import numpy as np

from qrc_xxz.operators import PAULI_X, PAULI_Y, single_site_expectations
from qrc_xxz.reservoir import DensityMatrixQRC, LegacyFeatureMap, SequentialQRC, plus_i_product_state

N = 7
rng = np.random.default_rng(0)
SEQ = rng.integers(-50, 50, size=(5, 4)).astype(float)  # 5 steps, 4 inputs -> sites 0,2,4,6


def test_plus_i_is_y_eigenstate():
    psi = plus_i_product_state(N)
    assert np.isclose(np.linalg.norm(psi), 1)
    assert np.allclose(single_site_expectations(psi, N, PAULI_Y), 1.0)
    assert np.allclose(single_site_expectations(psi, N, PAULI_X), 0.0)


def test_legacy_closed_form_equals_state_vector_computation():
    fm = LegacyFeatureMap(n_sites=N, lam=0.8, tau=1.3)
    assert np.allclose(fm.transform_sequence(SEQ), fm.closed_form(SEQ))


def test_legacy_map_has_no_memory_and_constant_unencoded_sites():
    fm = LegacyFeatureMap(n_sites=N, lam=0.8, tau=1.3)
    f = fm.transform_sequence(SEQ)
    perm = rng.permutation(len(SEQ))
    assert np.allclose(fm.transform_sequence(SEQ[perm]), f[perm])  # rows just permute
    unencoded = [s for s in range(N) if s not in fm.encoded_sites]
    assert np.allclose(f[:, unencoded].std(axis=0), 0)


def test_legacy_tau_zero_gives_sin_squared():
    fm = LegacyFeatureMap(n_sites=N, lam=2.0, tau=0.0)
    # phi = |+i>^N: <X>=0, <Y>=1  ->  f = sin^2(theta*u) on encoded sites, 0 elsewhere
    f = fm.transform_sequence(SEQ)
    expected = np.zeros_like(f)
    expected[:, list(fm.encoded_sites)] = np.sin(fm.theta * SEQ) ** 2
    assert np.allclose(f, expected)


def test_sequential_has_memory():
    q = SequentialQRC(n_sites=N, lam=0.5, tau=1.0, theta=0.3)
    f = q.transform_sequence(SEQ)
    perm = rng.permutation(len(SEQ))
    assert not np.allclose(q.transform_sequence(SEQ[perm]), f[perm])


def test_sequential_feature_count_and_shots():
    exact = SequentialQRC(n_sites=N, readout=("x", "zz"), theta=0.3).transform_sequence(SEQ)
    q = SequentialQRC(n_sites=N, readout=("x", "zz"), theta=0.3, shots=200, seed=3)
    f = q.transform_sequence(SEQ)
    assert f.shape == (len(SEQ), N + (N - 1))
    # sampled values lie on the 2k/shots - 1 lattice, differ from exact, and are reproducible
    assert np.allclose((f + 1) * 100, np.round((f + 1) * 100))
    assert not np.allclose(f, exact)
    assert np.allclose(f, SequentialQRC(n_sites=N, readout=("x", "zz"), theta=0.3, shots=200, seed=3).transform_sequence(SEQ))
    assert not np.allclose(f, q.transform_sequence(SEQ, sequence_index=1))
    # with many shots the sample mean converges to the exact expectation
    big = SequentialQRC(n_sites=N, readout=("x", "zz"), theta=0.3, shots=20000, seed=3).transform_sequence(SEQ)
    assert np.abs(big - exact).max() < 0.05


def test_validation_errors():
    import pytest
    with pytest.raises(ValueError):
        SequentialQRC(n_sites=N, readout=("x", "xx"))
    with pytest.raises(ValueError):
        SequentialQRC(n_sites=N, encode_axis="w")
    with pytest.raises(ValueError):
        SequentialQRC(n_sites=N, encoded_sites=())
    with pytest.raises(ValueError):
        SequentialQRC(n_sites=N, encode_axis="x", theta=0.3).transform_sequence(SEQ[:, :3])  # 3 inputs, 4 sites


def test_reset_trajectory_average_matches_density_matrix_channel():
    """The Y-measure-and-replace unravelling averages to the exact reset channel."""
    n = 5
    rng2 = np.random.default_rng(5)
    seq = rng2.uniform(-1, 1, size=(4, 3))  # sites 0,2,4
    kw = dict(n_sites=n, lam=0.7, tau=1.0, theta=1.0, encode_axis="x", readout=("x", "y", "z", "zz"), reset_encoded=True)
    exact = DensityMatrixQRC(**kw).transform_sequence(seq)
    traj = SequentialQRC(n_trajectories=4000, seed=1, **kw).transform_sequence(seq)
    assert np.abs(traj - exact).max() < 0.05
    one = SequentialQRC(n_trajectories=1, seed=1, **kw).transform_sequence(seq)
    assert not np.allclose(one, exact)  # a single trajectory is a sample, not the mean


def test_density_matrix_matches_pure_state_without_channels():
    seq = SEQ[:3]
    kw = dict(n_sites=N, lam=0.4, tau=0.8, theta=0.3, encode_axis="y", readout=("x", "z", "zz"))
    assert np.allclose(DensityMatrixQRC(**kw).transform_sequence(seq), SequentialQRC(**kw).transform_sequence(seq))


def test_dephasing_average_matches_density_matrix_channel():
    n = 5
    seq = np.random.default_rng(6).uniform(-1, 1, size=(3, 3))
    kw = dict(n_sites=n, lam=0.3, tau=1.0, theta=0.8, encode_axis="x", readout=("x", "y", "z"), dephasing=0.2)
    exact = DensityMatrixQRC(**kw).transform_sequence(seq)
    traj = SequentialQRC(n_trajectories=4000, seed=2, **kw).transform_sequence(seq)
    assert np.abs(traj - exact).max() < 0.05


def test_sequential_x_encoding_runs_and_differs_from_z():
    qz = SequentialQRC(n_sites=N, encode_axis="z", theta=0.3)
    qx = SequentialQRC(n_sites=N, encode_axis="x", theta=0.3)
    assert not np.allclose(qz.transform_sequence(SEQ), qx.transform_sequence(SEQ))


def test_sequential_z_encoding_commutes_with_defect_for_zero_J():
    # With J=0 the Hamiltonian is lam*Sz only; Rz encoding then never changes <Z> -> all-Z readout constant
    q = SequentialQRC(n_sites=N, J=0.0, lam=1.0, encode_axis="z", readout=("z",), theta=0.3)
    f = q.transform_sequence(SEQ)
    assert np.allclose(f.std(axis=0), 0)


def test_virtual_nodes_and_partial_reset_match_density_matrix():
    n = 5
    seq = np.random.default_rng(7).uniform(-1, 1, size=(4, 3))
    kw = dict(n_sites=n, lam=0.5, tau=2.0, theta=1.0, encode_axis="x", readout=("x", "z", "zz"),
              reset_encoded=True, reset_probability=0.5, n_virtual=2)
    exact = DensityMatrixQRC(**kw).transform_sequence(seq)
    assert exact.shape == (4, 2 * (n + n + n - 1))
    traj = SequentialQRC(n_trajectories=4000, seed=3, **kw).transform_sequence(seq)
    assert np.abs(traj - exact).max() < 0.05
    # n_virtual=2 with tau=2 reads the same final state as n_virtual=1 with tau=2 (second block)
    kw1 = dict(kw, n_virtual=1, reset_probability=1.0)
    kw2 = dict(kw, n_virtual=2, reset_probability=1.0)
    a = DensityMatrixQRC(**kw1).transform_sequence(seq)
    b = DensityMatrixQRC(**kw2).transform_sequence(seq)
    assert np.allclose(a, b[:, a.shape[1]:])


def test_block_propagator_matches_dense():
    from qrc_xxz.reservoir import BlockPropagator, propagator
    n = 6
    for pert in ("defect", "nnn", "staggered"):
        site = 2
        U = propagator(n, 1.0, 0.5, 0.7, 1.3, site, pert)
        B = BlockPropagator(n, 1.0, 0.5, 0.7, 1.3, site, pert)
        assert np.allclose(B.dense(), U)
        psi = random_state = (np.random.default_rng(1).normal(size=2 ** n) + 1j * np.random.default_rng(2).normal(size=2 ** n))
        assert np.allclose(B @ psi, U @ psi)
        rho = np.outer(psi, psi.conj())
        assert np.allclose(B.apply_rho(rho), U @ rho @ U.conj().T)


def test_exact_reset_matches_density_matrix():
    from qrc_xxz.reservoir import ExactResetQRC
    n = 7
    seq = np.random.default_rng(11).uniform(-1, 1, size=(6, 3))
    kw = dict(n_sites=n, lam=0.8, tau=1.0, theta=1.0, encoded_sites=(0, 2, 6), defect_site=3,
              encode_axis="x", readout=("x", "y", "z", "zz"))
    exact = DensityMatrixQRC(reset_encoded=True, **kw).transform_sequence(seq)
    fast = ExactResetQRC(**kw).transform_sequence(seq)
    assert np.allclose(fast, exact, atol=1e-10)
