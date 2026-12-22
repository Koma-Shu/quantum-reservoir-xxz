"""Decimal evaluation of the exact side (score_e5_exact.py) against the double-precision library functions."""
import sys
from decimal import getcontext
from pathlib import Path

import numpy as np

from qrc_xxz import shot_price as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "results" / "shot_price_prereg" / "final"))
import score_e5_exact as ex


def test_even_basis_spans_the_mirror_even_combinations():
    for n in (2, 5, 6):
        Qe, Qo = sp.mirror_bases(n)
        B = np.array(ex.even_basis(n), dtype=float)
        assert B.shape == (Qe.shape[1], 4 * n - 1) and np.abs(B @ Qo).max() < 1e-12
        assert np.linalg.matrix_rank(B) == len(B)


def test_decimal_cells_agree_with_double_precision():
    getcontext().prec = 50
    rng = np.random.default_rng(1)
    n, T = 2, 130
    F, Y = rng.normal(size=(T, 4 * n - 1)), rng.normal(size=(T, 5))
    R = rng.normal(size=(4 * n - 1,) * 2)
    V = R @ R.T + np.eye(4 * n - 1)
    Qe, _ = sp.mirror_bases(n)
    e = ex.Exact(F, V, Y, ex.even_basis(n))
    G = sp.gram(F)
    for S in (3.0, 1e3):
        want = (sp.total_capacity(G, V, S), sp.total_capacity(Qe.T @ G @ Qe, Qe.T @ V @ Qe, S),
                sp.quad_capacity(sp.resolvent(G, V, S), sp.block_covariances(F, Y))[1],
                sp.quad_capacity(sp.resolvent(Qe.T @ G @ Qe, Qe.T @ V @ Qe, S), sp.block_covariances(F @ Qe, Y))[1])
        assert np.allclose([float(x) for x in e.cell(S)], want, rtol=1e-10, atol=1e-12)


def test_decimal_unlocking_term_of_a_copied_feature_is_positive():
    """Odd feature = small multiple of an even one, read with independent noise: 0 < U << 1 at every S.

    This is the situation of edge inputs in the circuit model.  Double precision loses the sign at large S."""
    getcontext().prec = 60
    rng = np.random.default_rng(2)
    n, T, eps = 2, 200, 1e-3
    Qe, Qo = sp.mirror_bases(n)
    E = rng.normal(size=(T, Qe.shape[1]))
    O = np.zeros((T, Qo.shape[1]))
    O[:, 0] = eps * E[:, 0]
    F = E @ Qe.T + O @ Qo.T
    e = ex.Exact(F, np.eye(4 * n - 1), rng.normal(size=(T, 3)), ex.even_basis(n))
    U = [float(t - te) for t, te, _, _ in (e.cell(S) for S in (1e2, 1e6, 1e10, 1e13))]
    assert all(u > 0 for u in U) and U[0] > U[-1] and U[-1] < 1e-12
