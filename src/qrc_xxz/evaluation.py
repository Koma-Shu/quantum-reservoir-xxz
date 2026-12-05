"""Evaluation helpers: repeated stratified cross-validation and classical baselines.

The legacy code reported the accuracy of a *single* random 2/3–1/3 split (the k-fold loop was
``break``-ed after the first fold).  With 164 samples that estimate has a standard error of
roughly ±0.06, which is larger than most differences in the thesis heat map.  Always report
repeated stratified k-fold means with their spread, and always include the baselines below.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def repeated_cv_accuracy(X: np.ndarray, y: np.ndarray, n_repeats: int = 5, k: int = 5, scale: bool = True,
                         C: float = 1.0, max_iter: int = 5000) -> tuple[float, float]:
    """Mean and std (over repeats) of k-fold CV accuracy of multinomial logistic regression."""
    accs = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=r)
        clf = LogisticRegression(C=C, max_iter=max_iter)
        model = make_pipeline(StandardScaler(), clf) if scale else clf
        accs.append(cross_val_score(model, X, y, cv=skf).mean())
    return float(np.mean(accs)), float(np.std(accs))


def summary_statistics_features(sequences: np.ndarray) -> np.ndarray:
    """Per-channel mean / std / min / max over time — a strong, cheap classical baseline."""
    return np.concatenate([sequences.mean(1), sequences.std(1), sequences.min(1), sequences.max(1)], axis=1)


def baseline_table(sequences: np.ndarray, y: np.ndarray, **cv_kw) -> dict[str, tuple[float, float]]:
    """Accuracy of classical baselines the quantum reservoir must beat."""
    _, counts = np.unique(y, return_counts=True)
    out = {"majority class": (float(counts.max() / len(y)), 0.0)}
    raw = sequences.reshape(len(sequences), -1)
    out["logreg on raw flattened inputs (scaled)"] = repeated_cv_accuracy(raw, y, scale=True, **cv_kw)
    out["logreg on raw flattened inputs (unscaled)"] = repeated_cv_accuracy(raw, y, scale=False, **cv_kw)
    out["logreg on per-channel mean/std/min/max"] = repeated_cv_accuracy(summary_statistics_features(sequences), y, **cv_kw)
    return out
