"""Figures for the revised thesis that are not produced by the experiment scripts.

  results/thesis_revision/fig_model.png        model schematic (chain, defect, input sites, read-out)
  results/thesis_revision/fig_level_stats.png  gap ratio <r>(lambda) for N = 11, 13, 15
  results/thesis_revision/fig_axis.png         memory capacity vs lambda for Rx / Rz / Ry reset injection
  results/thesis_revision/fig_mc.png           memory capacity and quadratic IPC vs lambda for four tau (N = 11)
  results/thesis_revision/fig_control.png      2x2 control with asymmetric input layouts: centre/edge defect x
                                               two layouts (paired differences; data in results/stage_a/asym_*)

Usage: python scripts/make_thesis_figures.py
"""
from __future__ import annotations

import csv
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "thesis_revision"


def model_schematic():
    N = 11
    centre = 5
    inputs = (0, 2, 4, 6, 8, 10)
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for i in range(N):
        x = i
        colour = "#c0392b" if i == centre else ("#1f6f8b" if i in inputs else "#9aa5b1")
        ax.add_patch(Circle((x, 0), 0.32, color=colour, zorder=3))
        ax.text(x, -0.62, str(i), ha="center", va="top", fontsize=8, color="#333")
        if i < N - 1:
            ax.plot([x + 0.32, x + 0.68], [0, 0], color="#555", lw=2, zorder=2)
    for i in inputs:
        ax.add_patch(FancyArrowPatch((i, 1.25), (i, 0.4), arrowstyle="-|>", mutation_scale=10, color="#1f6f8b"))
    ax.text(5.0, 1.45, "input u_t: reset, then re-prepare  Rx(θu_t)|+i⟩  on sites 0, 2, 4, 6, 8, 10",
            ha="center", va="bottom", fontsize=9, color="#1f6f8b")
    ax.annotate("field defect  λ S^z  (centre site 5)", xy=(centre, -0.32), xytext=(centre, -1.35),
                ha="center", fontsize=9, color="#c0392b",
                arrowprops=dict(arrowstyle="-|>", color="#c0392b"))
    ax.text(10.9, 0.0, "  → evolve U(τ) = e^{-iHτ}\n  → read ⟨X_i⟩, ⟨Y_i⟩, ⟨Z_i⟩, ⟨Z_iZ_{i+1}⟩\n  → linear read-out",
            ha="left", va="center", fontsize=9, color="#333")
    ax.text(5.0, -2.0, "H = Σ J (S^x S^x + S^y S^y + Δ S^z S^z) + λ S^z_5 ,   J = 1, Δ = 0.5, open chain, N = 11",
            ha="center", fontsize=9)
    ax.set_xlim(-0.8, 15.5); ax.set_ylim(-2.3, 1.9); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "fig_model.png", dpi=160); plt.close(fig)


def level_stats():
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for n, m in ((11, "s"), (13, "o"), (15, "^")):
        p = ROOT / "results" / "level_stats" / f"level_stats_N{n}.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(open(p)))
        lam = [float(r["lam"]) for r in rows]
        r_ = [float(r["r_even_centre"]) for r in rows]
        xs = [l if l > 0 else 0.02 for l in lam]
        ax.plot(xs, r_, marker=m, lw=1.4, label=f"N = {n}")
    ax.axhline(0.3863, color="gray", ls="--", lw=1); ax.text(0.025, 0.389, "Poisson 0.386", fontsize=8, color="gray", ha="left", va="bottom")
    ax.axhline(0.5307, color="gray", ls=":", lw=1); ax.text(0.025, 0.533, "GOE 0.531", fontsize=8, color="gray", ha="left", va="bottom")
    ax.axvspan(0.2, 1.5, color="#f2c14e", alpha=0.18, lw=0)
    ax.set_xscale("log"); ax.set_xlabel("defect strength λ [J]   (λ = 0 plotted at 0.02)")
    ax.set_ylabel("mean gap ratio ⟨r⟩")
    ax.set_title("Level statistics, S^z sector, reflection-even block", fontsize=10)
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout(); fig.savefig(OUT / "fig_level_stats.png", dpi=160); plt.close(fig)


def axis_comparison():
    ex_x, ex_z = OUT / "exact_N11_tau1_summary.csv", OUT / "exact_rz_reset_summary.csv"
    if ex_x.exists() and ex_z.exists():
        rows = [dict(r, variant="axis:x") for r in _rows(ex_x)] + [dict(r, variant="axis:z") for r in _rows(ex_z)]
        rows += [r for r in _rows(OUT / "axis_summary.csv") if r["variant"] == "axis:y"]  # Ry: input not written
    else:
        rows = _rows(OUT / "axis_summary.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    labels = {"axis:x": "reset + Rx(θu)|+i⟩  (corrected)", "axis:z": "reset + Rz(θu)|+i⟩  (thesis encoding)",
              "axis:y": "reset + Ry(θu)|+i⟩  (= |+i⟩, input not written)"}
    for v, m in (("axis:x", "o"), ("axis:z", "s"), ("axis:y", "^")):
        sub = [r for r in rows if r["variant"] == v]
        xs = [float(r["lam"]) if float(r["lam"]) > 0 else 0.02 for r in sub]
        for ax, key in zip(axes, ("MC", "IPC_deg2")):
            if f"{key}_mean" in sub[0]:
                ax.errorbar(xs, [float(r[f"{key}_mean"]) for r in sub], yerr=[float(r[f"{key}_sem"]) for r in sub],
                            marker=m, capsize=2, lw=1.4, label=labels[v])
    for ax, ttl in zip(axes, ("linear memory capacity MC", "quadratic IPC (degree 2)")):
        ax.axvspan(0.2, 1.5, color="#f2c14e", alpha=0.18, lw=0)
        ax.set_xscale("log"); ax.set_xlabel("defect strength λ [J]   (λ = 0 plotted at 0.02)", fontsize=10)
        ax.set_title(ttl, fontsize=11)
    axes[0].legend(fontsize=8, loc="center left")
    fig.tight_layout(); fig.savefig(OUT / "fig_axis.png", dpi=160); plt.close(fig)


def _rows(*paths):
    out = []
    for p in paths:
        if p.exists():
            out += list(csv.DictReader(open(p)))
    return out


def _exact_grid():
    """Exact-channel rows of the main N = 11 grid: tau = 1 (5 input sequences), tau = 2, 4 (3 sequences)."""
    import json
    out = {}
    for name in ("exact_N11_tau1_raw.jsonl", "exact_N11_taus_raw.jsonl"):
        p = OUT / name
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            if (r["tau"] == 1.0 and r["seed"] < 5) or (r["tau"] in (2.0, 4.0) and r["seed"] < 3):
                out.setdefault((r["tau"], r["lam"]), []).append(r)
    return out


def mc_figure():
    grid = _exact_grid()
    if not grid:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for tau, m in ((1.0, "o"), (2.0, "s"), (4.0, "^")):
        lams = sorted(l for t, l in grid if t == tau)
        xs = [l if l > 0 else 0.02 for l in lams]
        for ax, key in zip(axes, ("MC", "IPC_deg2")):
            v = [np.array([r[key] for r in grid[(tau, l)]]) for l in lams]
            ax.errorbar(xs, [x.mean() for x in v], yerr=[x.std(ddof=1) / np.sqrt(len(x)) for x in v],
                        marker=m, capsize=2, lw=1.3, ms=4, label=f"τ = {tau:g}")
    for ax, ttl in zip(axes, ("linear memory capacity MC", "quadratic IPC (degree 2)")):
        ax.axvspan(0.2, 1.5, color="#f2c14e", alpha=0.18, lw=0)
        ax.set_xscale("log"); ax.set_xlabel("defect strength λ [J]   (λ = 0 plotted at 0.02)", fontsize=10)
        ax.set_title(ttl, fontsize=11); ax.tick_params(labelsize=9)
    axes[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_mc.png", dpi=160); plt.close(fig)


def _paired_diff(path, key, max_seed=3):
    rows = [r for r in csv.DictReader(open(path)) if float(r["tau"]) == 1.0 and int(float(r["seed"])) < max_seed]
    base = {r["seed"]: float(r[key]) for r in rows if float(r["lam"]) == 0.0}
    lams = sorted({float(r["lam"]) for r in rows if float(r["lam"]) > 0})
    m, e = [], []
    for lam in lams:
        d = np.array([float(r[key]) - base[r["seed"]] for r in rows if float(r["lam"]) == lam and r["seed"] in base])
        m.append(d.mean()); e.append(d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0)
    return lams, m, e


def control_figure():
    """2x2 control: defect at the centre (non-integrable) or edge (integrable) x two mirror-asymmetric input layouts.

    Only mirror-asymmetric layouts are used. With a mirror-symmetric layout (the same u_t is written to every
    input site) an edge defect lifts a feature-rank degeneracy present at lambda = 0, which by itself changes
    the capacities; the earlier version of this figure (edge defect, inputs 1,3,5,7,9) was confounded by this.
    """
    stage = ROOT / "results" / "stage_a"
    runs = (("asym_centre_S13479", "centre, inputs 1,3,4,7,9 (one neighbour is an input)", "o", "C0", "-"),
            ("asym_edge_S13479", "edge, inputs 1,3,4,7,9 (all neighbours are inputs)", "s", "C3", "-"),
            ("asym_centre_S02378", "centre, inputs 0,2,3,7,8 (no input neighbour)", "o", "C0", "--"),
            ("asym_edge_S02378", "edge, inputs 0,2,3,7,8 (no input neighbour)", "s", "C3", "--"))
    if not all((stage / f"{r[0]}_raw.csv").exists() for r in runs):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for name, lab, mk, col, ls in runs:
        for ax, key in zip(axes, ("MC", "IPC_deg2")):
            lams, m, e = _paired_diff(stage / f"{name}_raw.csv", key)
            ax.errorbar(lams, m, yerr=e, marker=mk, color=col, ls=ls, capsize=2, lw=1.4,
                        mfc=col if ls == "-" else "white", label=lab)
    for ax, ttl in zip(axes, ("change in linear memory capacity ΔMC", "change in quadratic IPC ΔIPC$_2$")):
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvspan(0.2, 1.5, color="#f2c14e", alpha=0.18, lw=0)
        ax.set_xscale("log"); ax.set_xlabel("defect strength λ [J]", fontsize=10)
        ax.set_title(ttl, fontsize=11)
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig_control.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model_schematic()
    level_stats()
    axis_comparison()
    mc_figure()
    control_figure()
    print("wrote", OUT / "fig_model.png", OUT / "fig_level_stats.png", OUT / "fig_axis.png")
