"""Reproduce the numbers quoted in docs/02_code_audit.md.

Usage:  python scripts/run_verification.py [path/to/lp5.data]
"""
from __future__ import annotations

import sys
import time

import numpy as np

from qrc_xxz.data import DEFAULT_PATH, load_robot_failures
from qrc_xxz.evaluation import baseline_table, repeated_cv_accuracy
from qrc_xxz.reservoir import LegacyFeatureMap, SequentialQRC


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    X, y = load_robot_failures(path)
    N, theta = 11, np.pi / 90
    print(f"lp5: {X.shape[0]} samples, {X.shape[1]} steps x {X.shape[2]} channels; value range [{X.min():.0f}, {X.max():.0f}]")
    print(f"max encoding angle theta*|u| = {theta * np.abs(X).max():.1f} rad  (theta = pi/90)\n")

    print("[1] legacy feature map: structure")
    fm = LegacyFeatureMap(n_sites=N, lam=5.0, tau=2.0)
    s = X[0]
    print("    max|state-vector features - closed form| =", f"{np.abs(fm.transform_sequence(s) - fm.closed_form(s)).max():.2e}")
    perm = np.random.default_rng(0).permutation(15)
    print("    time-shuffled input gives row-permuted features (no memory):", np.allclose(fm.transform_sequence(s[perm]), fm.transform_sequence(s)[perm]))
    F = np.stack([fm.transform_sequence(x) for x in X])
    print("    std of features on unencoded (odd) sites over all samples/time:", np.round(F[:, :, 1::2].std(axis=(0, 1)), 12))

    print("\n[2] feature amplitude sqrt(<X>^2+<Y>^2) of U(tau)|+i>^N (mean over encoded sites)")
    lams = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    print("     tau | " + " ".join(f"lam={l:>4}" for l in lams))
    for tau in [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]:
        print(f"    {tau:4.1f} | " + " ".join(f"{LegacyFeatureMap(n_sites=N, lam=l, tau=tau).signal_amplitude():8.3f}" for l in lams))

    print("\n[3] accuracy, 5x repeated stratified 5-fold CV (mean ± std over repeats)")
    for name, (m, sd) in baseline_table(X, y).items():
        print(f"    {name:48s}: {m:.3f} ± {sd:.3f}")
    for lam, tau in [(7.37, 2.63), (0.0, 2.0), (0.53, 1.0), (5.0, 7.37)]:
        F = LegacyFeatureMap(n_sites=N, lam=lam, tau=tau).transform(X)
        a = repeated_cv_accuracy(F, y, scale=False); b = repeated_cv_accuracy(F, y, scale=True)
        print(f"    legacy map lam={lam:5.2f} tau={tau:5.2f}  unscaled {a[0]:.3f} ± {a[1]:.3f} | scaled {b[0]:.3f} ± {b[1]:.3f}  (max feature {F.max():.2e})")
    t0 = time.time()
    for lam, tau in [(0.0, 1.0), (0.5, 1.0), (2.0, 1.0), (0.5, 3.0)]:
        F = SequentialQRC(n_sites=N, lam=lam, tau=tau).transform(X)
        b = repeated_cv_accuracy(F, y, scale=True)
        print(f"    sequential QRC (Rz, readout x,y,z) lam={lam:4.1f} tau={tau:4.1f}: {b[0]:.3f} ± {b[1]:.3f}")
    print(f"    (sequential: {time.time() - t0:.1f}s for 4 settings x {len(X)} samples)")


if __name__ == "__main__":
    main()
