"""Task-independent reservoir benchmarks: memory capacity, information processing capacity,
NARMA, delayed XOR / parity and Mackey–Glass.  All take a *feature matrix* ``F`` of shape
(T, n_features) produced by driving a reservoir with the input sequence ``u`` (T,).

Conventions follow Dambre et al. (Sci. Rep. 2, 514, 2012) and Jaeger (2002):
* inputs are i.i.d. uniform on [-1, 1]
* capacities use ridge-regularised linear read-out, a washout, and a train/test split;
  C = 1 - NMSE on the test part, clipped to [0, 1]
* total capacity is bounded by the number of linearly independent features
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Iterable

import numpy as np
from numpy.polynomial import legendre
from sklearn.linear_model import Ridge


# ----------------------------------------------------------------------------- inputs

def iid_uniform_input(T: int, seed: int = 0, low: float = -1.0, high: float = 1.0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(low, high, size=T)


def narma(u: np.ndarray, order: int = 10, alpha: float = 0.3, beta: float = 0.05, gamma: float = 1.5,
          delta: float = 0.1) -> np.ndarray:
    """NARMA-n target driven by ``u`` (which should lie in [0, 0.5] for NARMA-10 stability)."""
    T = len(u)
    y = np.zeros(T)
    for t in range(order, T - 1):
        y[t + 1] = alpha * y[t] + beta * y[t] * y[t - order + 1:t + 1].sum() + gamma * u[t - order + 1] * u[t] + delta
    return y


def delayed_xor(u_bits: np.ndarray, delay: int) -> np.ndarray:
    """``y_t = u_{t} XOR u_{t-delay}`` for a binary sequence (0/1)."""
    y = np.zeros_like(u_bits)
    y[delay:] = u_bits[delay:] ^ u_bits[:-delay]
    return y


def mackey_glass(T: int, tau: int = 17, beta: float = 0.2, gamma: float = 0.1, n: int = 10,
                 dt: float = 1.0, seed: int = 0, washout: int = 1000) -> np.ndarray:
    """Mackey–Glass series (Euler integration with step ``dt``), standard chaotic parameters."""
    rng = np.random.default_rng(seed)
    steps = int((T + washout) / dt)
    hist = int(tau / dt)
    x = np.zeros(steps + hist)
    x[:hist] = 1.2 + 0.1 * rng.normal(size=hist)
    for i in range(hist, steps + hist - 1):
        x[i + 1] = x[i] + dt * (beta * x[i - hist] / (1 + x[i - hist] ** n) - gamma * x[i])
    series = x[hist:][:: int(1 / dt)] if dt < 1 else x[hist:]
    return series[washout:washout + T]


# ----------------------------------------------------------------------------- read-out

def _fit_capacity(F: np.ndarray, y: np.ndarray, washout: int, train_frac: float, alpha: float) -> float:
    F, y = F[washout:], y[washout:]
    n_train = int(len(y) * train_frac)
    mu, sd = F[:n_train].mean(0), F[:n_train].std(0) + 1e-12
    Fz = (F - mu) / sd
    model = Ridge(alpha=alpha).fit(Fz[:n_train], y[:n_train])
    pred = model.predict(Fz[n_train:])
    yt = y[n_train:]
    var = np.var(yt)
    if var < 1e-15:
        return 0.0
    nmse = np.mean((pred - yt) ** 2) / var
    return float(np.clip(1 - nmse, 0.0, 1.0))


def memory_capacity(F: np.ndarray, u: np.ndarray, max_delay: int = 20, washout: int = 100,
                    train_frac: float = 0.7, alpha: float = 1e-3) -> tuple[float, np.ndarray]:
    """Linear short-term memory capacity ``MC = sum_k C_k``, ``C_k`` = capacity to recall ``u_{t-k}``."""
    caps = np.zeros(max_delay)
    for k in range(1, max_delay + 1):
        y = np.roll(u, k)
        caps[k - 1] = _fit_capacity(F[k:], y[k:], washout, train_frac, alpha)
    return float(caps.sum()), caps


def ipc(F: np.ndarray, u: np.ndarray, max_degree: int = 3, max_delay: int = 10, washout: int = 100,
        train_frac: float = 0.7, alpha: float = 1e-3, threshold: float = 0.0) -> dict:
    """Information processing capacity split by total Legendre degree.

    For every multiset of delays ``{k_1..k_d}`` (with repetition) up to ``max_degree`` terms and
    delays ``1..max_delay``, the target is ``prod_i P_{m_i}(u_{t-k_i})`` where ``m_i`` is the
    multiplicity of delay ``k_i`` (orthonormal Legendre polynomials on [-1,1]).  Returns per-degree
    totals and the grand total.  Capacities below ``threshold`` are discarded (Dambre et al. use a
    finite-sample significance threshold; 0 keeps everything).
    """
    T = len(u)
    totals = {d: 0.0 for d in range(1, max_degree + 1)}
    details = []
    for d in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(1, max_delay + 1), d):
            y = np.ones(T)
            for k in set(combo):
                m = combo.count(k)
                coeffs = np.zeros(m + 1); coeffs[m] = 1.0
                Pm = legendre.legval(np.roll(u, k), coeffs) * np.sqrt(2 * m + 1)  # orthonormal
                y = y * Pm
            kmax = max(combo)
            c = _fit_capacity(F[kmax:], y[kmax:], washout, train_frac, alpha)
            if c > threshold:
                totals[d] += c
                details.append((combo, c))
    return {"by_degree": totals, "total": float(sum(totals.values())), "details": details}


def task_nmse(F: np.ndarray, y: np.ndarray, washout: int = 100, train_frac: float = 0.7, alpha: float = 1e-3) -> float:
    """Normalised MSE of a ridge read-out on a generic target (NARMA, Mackey–Glass ...)."""
    return 1.0 - _fit_capacity(F, y, washout, train_frac, alpha)


def classification_accuracy(F: np.ndarray, y_bits: np.ndarray, washout: int = 100, train_frac: float = 0.7,
                            alpha: float = 1e-3) -> float:
    """Accuracy of a thresholded ridge read-out on a binary target (delayed XOR / parity)."""
    F, y = F[washout:], y_bits[washout:]
    n_train = int(len(y) * train_frac)
    mu, sd = F[:n_train].mean(0), F[:n_train].std(0) + 1e-12
    Fz = (F - mu) / sd
    model = Ridge(alpha=alpha).fit(Fz[:n_train], y[:n_train])
    pred = (model.predict(Fz[n_train:]) > 0.5).astype(int)
    return float((pred == y[n_train:]).mean())
