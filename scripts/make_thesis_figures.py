"""Figures for the revised thesis that are not produced by the experiment scripts.

  results/thesis_revision/fig_model.png        model schematic (chain, defect, input sites, read-out)
  results/thesis_revision/fig_level_stats.png  gap ratio <r>(lambda) for N = 11, 13, 15
  results/thesis_revision/fig_axis.png         memory capacity vs lambda for Rx / Rz / Ry reset injection

Usage: python scripts/make_thesis_figures.py
"""
from __future__ import annotations

import csv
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
    p = OUT / "axis_summary.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(open(p)))
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    labels = {"axis:x": "reset + Rx(θu)|+i⟩  (corrected)", "axis:z": "reset + Rz(θu)|+i⟩  (thesis encoding)",
              "axis:y": "reset + Ry(θu)|+i⟩  (= |+i⟩, input not written)"}
    for v, m in (("axis:x", "o"), ("axis:z", "s"), ("axis:y", "^")):
        sub = [r for r in rows if r["variant"] == v]
        xs = [float(r["lam"]) if float(r["lam"]) > 0 else 0.02 for r in sub]
        ax.errorbar(xs, [float(r["MC_mean"]) for r in sub], yerr=[float(r["MC_sem"]) for r in sub],
                    marker=m, capsize=2, lw=1.4, label=labels[v])
    ax.axvspan(0.2, 1.5, color="#f2c14e", alpha=0.18, lw=0)
    ax.set_xscale("log"); ax.set_xlabel("defect strength λ [J]   (λ = 0 plotted at 0.02)")
    ax.set_ylabel("memory capacity MC")
    ax.set_title("Encoding axis with reset injection (N = 11, τ = 1, 5 input sequences)", fontsize=10)
    ax.legend(fontsize=8, loc="center left")
    fig.tight_layout(); fig.savefig(OUT / "fig_axis.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model_schematic()
    level_stats()
    axis_comparison()
    print("wrote", OUT / "fig_model.png", OUT / "fig_level_stats.png", OUT / "fig_axis.png")
