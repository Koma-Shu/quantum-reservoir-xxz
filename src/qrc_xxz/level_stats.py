"""Spectral diagnostics of integrability breaking.

* ``gap_ratio``            — mean adjacent-gap ratio <r> (Oganesyan–Huse 2007; Atas et al. 2013).
                             No unfolding needed.  Poisson: 2 ln 2 - 1 ≈ 0.3863,  GOE ≈ 0.5307
                             (large-matrix value; the 3x3 surmise 4 - 2 sqrt 3 = 0.5359 is ~0.005 higher).
* ``unfold``               — polynomial unfolding of a spectrum (needed for P(s)).
* ``spacing_distribution`` — histogram of unfolded nearest-neighbour spacings.
* ``kl_to_references``     — KL divergence of P(s) to Poisson and GOE (Wigner surmise), the
                             quantity used in the thesis, now computed on unfolded spectra.

The thesis compared *raw* spacings normalised by their global mean inside an energy window
``|E| < 1.7`` to the Poisson / GOE curves.  Without unfolding the local density of states varies
across the window and the histogram is biased; the gap ratio avoids the problem entirely.
"""
from __future__ import annotations

import numpy as np

R_POISSON = 2 * np.log(2) - 1          # 0.38629... (exact)
R_GOE = 0.5307                         # large-matrix GOE value (Atas et al. 2013) — used everywhere in this package
R_GOE_SURMISE = 4 - 2 * np.sqrt(3)     # 0.53590: 3x3 Wigner-like surmise, ~0.005 above the large-N value
R_GUE = 0.5996                         # large-matrix GUE value; surmise 2 sqrt(3)/pi - 1/2 = 0.6027


def bulk(E: np.ndarray, fraction: float = 0.5) -> np.ndarray:
    """Central ``fraction`` of the sorted spectrum (discard spectral edges)."""
    E = np.sort(np.asarray(E, dtype=float))
    n = len(E)
    lo = int(round(n * (0.5 - fraction / 2)))
    hi = int(round(n * (0.5 + fraction / 2)))
    return E[lo:hi]


def gap_ratio(E: np.ndarray, fraction: float = 0.5, degeneracy_tol: float = 1e-10,
              return_n_discarded: bool = False):
    """Mean ratio ``min(d_n, d_{n+1}) / max(d_n, d_{n+1})`` of consecutive level spacings.

    Exact degeneracies (gaps below ``degeneracy_tol``) are discarded.  At ``lam = 0`` the XXZ
    chain has extra symmetries that produce many *exact* degeneracies, which this filter removes,
    whereas any ``lam > 0`` splits them into tiny-but-finite gaps that are kept and pull <r>
    below the Poisson value.  <r> is therefore discontinuous at ``lam = 0``; compare ``lam = 0``
    with ``lam -> 0`` with care (``return_n_discarded=True`` reports how many gaps were dropped).
    """
    E = bulk(E, fraction)
    d = np.diff(E)
    keep = d > degeneracy_tol
    n_discarded = int((~keep).sum())
    d = d[keep]
    if len(d) < 2:
        r_mean = float("nan")
    else:
        r = np.minimum(d[1:], d[:-1]) / np.maximum(d[1:], d[:-1])
        r_mean = float(r.mean())
    return (r_mean, n_discarded) if return_n_discarded else r_mean


def gap_ratio_values(E: np.ndarray, fraction: float = 0.5, degeneracy_tol: float = 1e-10) -> np.ndarray:
    """All individual ratios (for plotting P(r))."""
    E = bulk(E, fraction)
    d = np.diff(E)
    d = d[d > degeneracy_tol]
    return np.minimum(d[1:], d[:-1]) / np.maximum(d[1:], d[:-1])


def unfold(E: np.ndarray, degree: int = 7, fraction: float = 0.6) -> np.ndarray:
    """Polynomial unfolding: map energies through a smooth fit of the cumulative level count.

    The fit is done on standardised energies for numerical stability.  Returns the unfolded
    levels of the central ``fraction`` of the spectrum (sliced by index, not re-sorted), whose
    mean spacing is approximately 1; ``spacing_distribution`` renormalises exactly.  If the
    fitted staircase is not monotone on the kept window the degree is lowered step by step
    (down to 3); a ``ValueError`` is raised only if no degree works.
    """
    E = np.sort(np.asarray(E, dtype=float))
    x = (E - E.mean()) / E.std()
    counts = np.arange(1, len(E) + 1, dtype=float)
    n = len(E)
    lo = int(round(n * (0.5 - fraction / 2)))
    hi = int(round(n * (0.5 + fraction / 2)))
    for deg in range(degree, 2, -1):
        smooth = np.polyval(np.polyfit(x, counts, deg), x)
        kept = smooth[lo:hi]
        if np.all(np.diff(kept) >= -1e-12):  # non-decreasing (exact degeneracies give zero steps)
            return kept
    raise ValueError("no monotone polynomial unfolding found on the bulk window")


def spacing_distribution(E: np.ndarray, bins: np.ndarray | int = 50, s_max: float = 5.0, **unfold_kw):
    """Histogram (density) of unfolded nearest-neighbour spacings ``s`` in ``[0, s_max]``."""
    x = unfold(E, **unfold_kw)
    s = np.diff(x)
    s = s[s > 0]
    s = s / s.mean()
    edges = np.linspace(0, s_max, bins + 1) if np.isscalar(bins) else np.asarray(bins)
    hist, edges = np.histogram(s[s < s_max], bins=edges, density=True)
    return hist, edges


def poisson_pdf(s: np.ndarray) -> np.ndarray:
    return np.exp(-s)


def goe_pdf(s: np.ndarray) -> np.ndarray:
    """Wigner surmise for GOE."""
    return (np.pi / 2) * s * np.exp(-np.pi * s ** 2 / 4)


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def kl_to_references(E: np.ndarray, bins: int = 50, s_max: float = 5.0, **unfold_kw) -> tuple[float, float]:
    """``(D_KL(P||Poisson), D_KL(P||GOE))`` for the unfolded spacing histogram of ``E``."""
    hist, edges = spacing_distribution(E, bins=bins, s_max=s_max, **unfold_kw)
    centres = (edges[:-1] + edges[1:]) / 2
    return kl_divergence(hist, poisson_pdf(centres)), kl_divergence(hist, goe_pdf(centres))


def spectral_form_factor(E: np.ndarray, times: np.ndarray, fraction: float = 0.5, unfolded: bool = True) -> np.ndarray:
    """Spectral form factor ``K(t) = |sum_n w_n e^{-i x_n t}|^2 / D`` of the bulk ``fraction`` of the
    spectrum with a Gaussian edge filter ``w_n``.  If ``unfolded`` the unit-mean-spacing unfolded
    levels ``x_n`` are used, so ``t`` is in units of (Heisenberg time)/(2 pi) and the GOE ramp is
    ``K ≈ t/pi`` for ``t << 2 pi``.
    """
    x = unfold(E, fraction=fraction) if unfolded else bulk(E, fraction)
    x = x - x.mean()
    w = np.exp(-0.5 * (x / (x.std() + 1e-12)) ** 2)
    phases = np.exp(-1j * np.outer(times, x))
    return np.abs(phases @ w) ** 2 / np.sum(w ** 2)  # normalised so the plateau is 1


def thouless_time(E: np.ndarray, times: np.ndarray | None = None, fraction: float = 0.5, tol: float = 0.5) -> float:
    """EXPERIMENTAL — not yet validated (returns nan on a GOE test matrix with the current
    normalisation).  Intended estimate of the Thouless time in unfolded
    units: the earliest time after which the log-smoothed ``K(t)`` stays within ``tol`` of the
    GOE ramp ``min(t/pi, 1)``.  Do not use for results until the SFF normalisation has been
    checked against the analytic GOE form ``2 tau - tau ln(1 + 2 tau)``.
    """
    if times is None:
        times = np.logspace(-2, np.log10(2 * np.pi), 200)
    K = spectral_form_factor(E, times, fraction=fraction)
    # a single spectrum's SFF fluctuates by O(100%); smooth in log-time before comparing
    win = max(3, len(times) // 20)
    kernel = np.ones(win) / win
    K_s = np.exp(np.convolve(np.log(K + 1e-12), kernel, mode="same"))
    K_goe = np.minimum(times / np.pi, 1.0)
    ok = np.abs(np.log(K_s + 1e-12) - np.log(K_goe + 1e-12)) < tol
    for i in range(len(times)):
        if ok[i:].all():
            return float(times[i])
    return float("nan")
