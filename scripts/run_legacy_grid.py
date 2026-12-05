"""Fast reproduction of the thesis grid search (lambda x tau heat map) with the legacy feature map.

The original CuPy/threading implementation took ~62 h for a 20x20 grid; the closed form in
``LegacyFeatureMap.closed_form`` gives identical features in seconds, so the remaining cost is the
logistic-regression cross-validation.  Two heat maps are produced:

  * ``unscaled``  — logistic regression on raw features, as in the thesis (single-split -> here repeated CV)
  * ``scaled``    — same, with per-feature standardisation (removes the tau-dependent feature scale)

Usage:  python scripts/run_legacy_grid.py --grid 20 --repeats 3 --out results/legacy_grid
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from qrc_xxz.data import DEFAULT_PATH, load_robot_failures
from qrc_xxz.evaluation import repeated_cv_accuracy
from qrc_xxz.reservoir import LegacyFeatureMap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--n-sites", type=int, default=11)
    ap.add_argument("--grid", type=int, default=20)
    ap.add_argument("--lam-max", type=float, default=10.0)
    ap.add_argument("--tau-max", type=float, default=10.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results/legacy_grid")
    args = ap.parse_args()

    X, y = load_robot_failures(args.data)
    lams = np.linspace(0, args.lam_max, args.grid)
    taus = np.linspace(0, args.tau_max, args.grid)
    acc_unscaled = np.zeros((args.grid, args.grid))
    acc_scaled = np.zeros((args.grid, args.grid))
    amp = np.zeros((args.grid, args.grid))
    t0 = time.time()
    for i, lam in enumerate(lams):
        for j, tau in enumerate(taus):
            fm = LegacyFeatureMap(n_sites=args.n_sites, lam=lam, tau=tau)
            F = fm.transform(X)
            acc_unscaled[i, j] = repeated_cv_accuracy(F, y, n_repeats=args.repeats, k=args.folds, scale=False)[0]
            acc_scaled[i, j] = repeated_cv_accuracy(F, y, n_repeats=args.repeats, k=args.folds, scale=True)[0]
            amp[i, j] = fm.signal_amplitude()
        print(f"lam={lam:5.2f} done  ({time.time() - t0:6.1f}s)  mean acc unscaled={acc_unscaled[i].mean():.3f} scaled={acc_scaled[i].mean():.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(f"{out}_unscaled.csv", acc_unscaled, delimiter=",", fmt="%.4f")
    np.savetxt(f"{out}_scaled.csv", acc_scaled, delimiter=",", fmt="%.4f")
    np.savetxt(f"{out}_amplitude.csv", amp, delimiter=",", fmt="%.4f")
    json.dump({"lams": lams.tolist(), "taus": taus.tolist(), "repeats": args.repeats, "folds": args.folds,
               "seconds": time.time() - t0}, open(f"{out}_meta.json", "w"), indent=1)

    # correlations that summarise the heat maps
    tau_grid = np.broadcast_to(taus, acc_unscaled.shape)
    lam_grid = np.broadcast_to(lams[:, None], acc_unscaled.shape)
    def corr(a, b):
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    summary = {
        "corr(acc_unscaled, tau)": corr(acc_unscaled, tau_grid),
        "corr(acc_unscaled, lam)": corr(acc_unscaled, lam_grid),
        "corr(acc_unscaled, amplitude)": corr(acc_unscaled, amp),
        "corr(acc_scaled, tau)": corr(acc_scaled, tau_grid),
        "corr(acc_scaled, lam)": corr(acc_scaled, lam_grid),
        "acc_unscaled range": [float(acc_unscaled.min()), float(acc_unscaled.max())],
        "acc_scaled range": [float(acc_scaled.min()), float(acc_scaled.max())],
    }
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(f"{out}_summary.json", "w"), indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        for ax, M, title in zip(axes, [acc_unscaled, acc_scaled, amp],
                                ["Accuracy (unscaled features, as in thesis)", "Accuracy (standardised features)", "feature amplitude sqrt(<X>^2+<Y>^2)"]):
            im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis",
                           extent=[taus[0], taus[-1], lams[0], lams[-1]])
            ax.set_xlabel("tau  [1/J]"); ax.set_ylabel("lambda  [J]"); ax.set_title(title, fontsize=10)
            fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(f"{out}.png", dpi=130)
        print("wrote", f"{out}.png")
    except Exception as e:  # matplotlib optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
