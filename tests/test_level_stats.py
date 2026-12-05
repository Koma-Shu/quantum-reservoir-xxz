import numpy as np
from scipy.linalg import eigh

from qrc_xxz.hamiltonian import centre_site, parity_blocks, xxz_defect_sector_hamiltonian
from qrc_xxz.level_stats import R_GOE, R_POISSON, gap_ratio, kl_to_references


def test_gap_ratio_reference_ensembles():
    rng = np.random.default_rng(0)
    poisson = np.cumsum(rng.exponential(size=20000))
    assert abs(gap_ratio(poisson, fraction=1.0) - R_POISSON) < 0.01
    A = rng.normal(size=(1500, 1500))
    goe = eigh(A + A.T, eigvals_only=True)
    assert abs(gap_ratio(goe) - R_GOE) < 0.01


def test_parity_blocks_refuses_off_centre_defect():
    import pytest
    from qrc_xxz.hamiltonian import legacy_defect_site
    n, nup = 7, 3
    H, st = xxz_defect_sector_hamiltonian(n, 1.0, 0.5, 0.6, nup, defect_site=legacy_defect_site(n))
    with pytest.raises(ValueError):
        parity_blocks(H, st, n)
    He, Ho, comm = parity_blocks(H, st, n, require_symmetric=False)
    assert comm > 0.5


def test_unfold_is_monotone_and_renormalised():
    from qrc_xxz.level_stats import unfold, spacing_distribution
    rng = np.random.default_rng(1)
    A = rng.normal(size=(600, 600)); E = eigh(A + A.T, eigvals_only=True)
    x = unfold(E)
    assert np.all(np.diff(x) >= 0)
    hist, edges = spacing_distribution(E, bins=25)
    centres = (edges[:-1] + edges[1:]) / 2
    assert abs(np.sum(hist * np.diff(edges) * centres) - 1.0) < 0.1  # mean spacing ~1


def test_xxz_defect_transition_in_gap_ratio():
    n, nup = 11, 5
    def r_of(lam):
        H, st = xxz_defect_sector_hamiltonian(n, 1.0, 0.5, lam, nup, defect_site=centre_site(n))
        He, _, comm = parity_blocks(H, st, n)
        assert comm < 1e-12
        return gap_ratio(eigh(He, eigvals_only=True))
    r0, r_mid, r_big = r_of(0.0), r_of(0.5), r_of(20.0)
    assert r0 < 0.45                      # integrable
    assert r_mid > 0.48                   # chaotic window
    assert r_big < 0.45                   # re-entrant integrability when the defect decouples


def test_kl_direction_flips_with_chaos():
    n, nup = 11, 5
    out = {}
    for lam in (0.0, 0.5):
        H, st = xxz_defect_sector_hamiltonian(n, 1.0, 0.5, lam, nup, defect_site=centre_site(n))
        He, _, _ = parity_blocks(H, st, n)
        out[lam] = kl_to_references(eigh(He, eigvals_only=True), bins=20)
    assert out[0.0][0] < out[0.0][1]  # closer to Poisson when integrable
    assert out[0.5][1] < out[0.5][0]  # closer to GOE when chaotic


def test_sff_and_thouless_time_are_finite_for_goe():
    from qrc_xxz.level_stats import spectral_form_factor, thouless_time
    rng = np.random.default_rng(3)
    A = rng.normal(size=(800, 800)); E = eigh(A + A.T, eigvals_only=True)
    t = np.logspace(-2, np.log10(2 * np.pi), 100)
    K = spectral_form_factor(E, t)
    assert K.shape == t.shape and np.all(K >= 0)
    tt = thouless_time(E)  # experimental: only check it runs and returns a float
    assert isinstance(tt, float)
