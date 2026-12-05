import numpy as np

from qrc_xxz.tasks import (
    classification_accuracy, delayed_xor, iid_uniform_input, ipc, mackey_glass, memory_capacity, narma,
)


def esn_features(u, n=30, rho=0.9, seed=0, leak=1.0):
    """Tiny echo state network used as a sanity reference."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, n)); W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
    win = rng.uniform(-1, 1, size=n)
    x = np.zeros(n); out = np.zeros((len(u), n))
    for t, ut in enumerate(u):
        x = (1 - leak) * x + leak * np.tanh(W @ x + win * ut)
        out[t] = x
    return out


def test_memory_capacity_of_delay_line_is_number_of_taps():
    u = iid_uniform_input(3000)
    F = np.stack([np.roll(u, k) for k in range(1, 6)], axis=1)  # perfect 5-tap delay line
    mc, caps = memory_capacity(F, u, max_delay=10)
    assert np.allclose(caps[:5], 1.0, atol=1e-6)
    assert caps[5:].max() < 0.05
    assert abs(mc - 5) < 0.1


def test_ipc_bounded_by_feature_count_and_degree_split():
    u = iid_uniform_input(4000, seed=1)
    F = np.stack([np.roll(u, 1), np.roll(u, 1) ** 2], axis=1)  # linear + quadratic of u_{t-1}
    out = ipc(F, u, max_degree=2, max_delay=3)
    assert out["total"] <= 2 + 0.05
    assert out["by_degree"][1] > 0.95 and out["by_degree"][2] > 0.95


def test_esn_has_memory():
    u = iid_uniform_input(3000, seed=2)
    F = esn_features(u)
    mc, _ = memory_capacity(F, u, max_delay=15)
    assert 3 < mc < 30


def test_delayed_xor_is_learnable_from_product_feature():
    u = iid_uniform_input(3000, seed=2)
    bits = (u > 0).astype(int)
    F = np.stack([u, np.roll(u, 1), u * np.roll(u, 1)], axis=1)  # sign(u_t u_{t-1}) = XNOR
    assert classification_accuracy(F, delayed_xor(bits, 1)) > 0.95
    assert classification_accuracy(F[:, :2], delayed_xor(bits, 1)) < 0.65  # linear features alone fail


def test_narma_and_mackey_glass_shapes():
    u = iid_uniform_input(500, seed=3, low=0.0, high=0.5)
    y = narma(u, order=10)
    assert y.shape == (500,) and np.isfinite(y).all()
    mg = mackey_glass(800)
    assert mg.shape == (800,) and mg.std() > 0.05
