"""Figures of the paper (PDF and PNG in figs/) from stored results; nothing is simulated.

Usage:  python3 make_figures.py REPO [DERIVED]

Fig. 1  unlocking term: exact, first-order prediction, raw-variance law (registered systems, N = 9, 11)
Fig. 2  gain: where first order alone fails, second-order term, dependence on lambda at fixed x, trained readout
Fig. 3  feature-map learning task (exploratory)
Fig. 4  layout map (exploratory)
Fig. 5  optimal odd observables (exploratory)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(sys.argv[1])
DER = Path(sys.argv[2] if len(sys.argv) > 2 else "derived")
PRE = REPO / "results" / "shot_price_prereg"
ADD = REPO / "results" / "shot_price_additions" / "results"
OUT = Path("figs")
OUT.mkdir(exist_ok=True)

# Okabe-Ito colours
BLUE, RED, GREEN, PINK, INK, GREY, ORANGE = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#222222", "#777777", "#E69F00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
                     "ytick.minor.width": 0.4, "lines.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42,
                     "mathtext.fontset": "dejavusans", "axes.titlelocation": "left", "legend.handlelength": 1.6})
LAM = {0.003: (GREEN, "o"), 0.01: (BLUE, "s"), 0.03: (RED, "^")}
SYS = [("N9 (1,3,5,7)", "N = 9, inner inputs"), ("N9 (0,2,4,6,8)", "N = 9, edge inputs"),
       ("N11 (1,3,5,7,9)", "N = 11, inner inputs"), ("N11 (0,2,4,6,8,10)", "N = 11, edge inputs")]
SHORT = {"N9 (1,3,5,7)": ("N = 9 inner", BLUE, "o", True), "N11 (1,3,5,7,9)": ("N = 11 inner", BLUE, "s", False),
         "N9 (0,2,4,6,8)": ("N = 9 edge", RED, "^", True), "N11 (0,2,4,6,8,10)": ("N = 11 edge", RED, "v", False)}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def decades(ax, axis="both"):
    loc = matplotlib.ticker.LogLocator(base=10, numticks=30)
    for a in ("x", "y"):
        if axis in (a, "both"):
            (ax.xaxis if a == "x" else ax.yaxis).set_minor_locator(matplotlib.ticker.NullLocator())


# ------------------------------------------------------------------------------------------------
def fig_unlocking():
    C = json.load(open(DER / "cells_main.json"))
    fig, ax = plt.subplots(3, 4, figsize=(7.0, 3.45), layout="constrained", sharex=True, sharey="row",
                           height_ratios=[1, 1, 0.72])
    for j, (name, title) in enumerate(SYS):
        cells = C[name]["opposite"]
        for i, part in enumerate(("total", "d2")):
            a = ax[i, j]
            q = sorted((c["x"], c[part]["naive"]) for c in cells if c["seed"] == 0 and c["lam"] <= 0.03)
            a.plot(*np.array(q).T, color=INK, ls=(0, (4, 2)), lw=1.0, zorder=1)
            for lam, (col, m) in LAM.items():
                q = sorted((c["x"], c[part]["U"], c[part]["Phi"]) for c in cells
                           if c["seed"] == 0 and c["lam"] == lam and c["S"] >= 99 and "U" in c[part] and c[part]["U"] > 0)
                x, u, p = np.array(q).T
                a.plot(x, p, color=col, lw=0.9, zorder=2)
                a.plot(x, u, m, color=col, ms=3.6, mec="white", mew=0.4, zorder=3)
            a.set(xscale="log", yscale="log")
            decades(a)
        a = ax[2, j]
        for part, filled, tol in (("total", True, 0.01), ("d2", False, 0.02)):
            q = [(c["x"], abs(c[part]["Phi"] - c[part]["U"]) / c[part]["U"]) for c in cells
                 if c["lam"] <= 0.03 and c["S"] >= 99 and "U" in c[part] and c[part]["U"] >= (1e-6 if part == "d2" else 0)]
            x, e = np.array(q).T
            a.plot(x, e, "o", ms=2.8, color=INK if filled else "none", mec=INK, mew=0.5, alpha=0.8, zorder=3 if filled else 2)
            a.axhline(tol, color=GREY, lw=0.6, ls="--" if filled else ":")
        a.set(xscale="log", yscale="log", ylim=(3e-8, 0.08), xlabel=r"$x=S\lambda^2$")
        a.set_xticks([1e-3, 1e-1, 1e1, 1e3, 1e5])
        decades(a)
        ax[0, j].set_title(title)
    ax[0, 0].set_ylabel(r"$U_{\rm tot}$")
    ax[1, 0].set_ylabel(r"$U$, degree 2")
    ax[2, 0].set_ylabel(r"$|\Phi-U|/U$")
    h = [plt.Line2D([], [], ls="", marker=m, color=c, ms=4, label=rf"exact, $\lambda={l:g}$") for l, (c, m) in LAM.items()]
    h += [plt.Line2D([], [], color=GREY, lw=0.9, label=r"prediction $\Phi$"), plt.Line2D([], [], color=INK, ls=(0, (4, 2)), lw=1.0, label="raw-variance law")]
    fig.legend(handles=h, loc="outside upper center", ncols=5, fontsize=7, columnspacing=1.4, handletextpad=0.4)
    h = [plt.Line2D([], [], ls="", marker="o", color=INK, ms=3, label="total"),
         plt.Line2D([], [], ls="", marker="o", color="none", mec=INK, mew=0.5, ms=3, label="degree 2")]
    ax[2, 0].legend(handles=h, loc="lower left", fontsize=6.3, ncols=2, bbox_to_anchor=(0.0, -0.03), borderaxespad=0.1, columnspacing=0.8, handletextpad=0.2)
    save(fig, "fig1_unlocking")


# ------------------------------------------------------------------------------------------------
def fig_gain():
    C = json.load(open(DER / "cells_main.json"))
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 2.95), layout="constrained")

    a = ax[0, 0]
    for name, (lab, col, m, solid) in SHORT.items():
        q = sorted((c["S"], abs(c["total"]["Phi0"] - c["total"]["g"]) / abs(c["total"]["g"])) for c in C[name]["opposite"]
                   if c["seed"] == 0 and c["lam"] == 0.03 and c["S"] >= 99)
        x, e = np.array(q).T
        a.plot(x, e, marker=m, color=col, ms=3.8, mfc=col if solid else "white", mec=col, mew=0.7, lw=0.9, ls="-" if solid else "--", label=lab)
    name = "N11 (0,2,4,6,8,10)"
    q = sorted((c["S"], abs(c["total"]["Psi"] - c["total"]["g"]) / max(abs(c["total"]["g"]), 0.05 * abs(c["total"]["Phi"])))
               for c in C[name]["opposite"] if c["seed"] == 0 and c["lam"] == 0.03 and c["S"] >= 99)
    a.plot(*np.array(q).T, marker="x", color=INK, ms=3.5, lw=0.8, label=r"N = 11 edge, with second order ($\Psi$)")
    a.axhline(0.02, color=GREY, lw=0.6, ls="--")
    a.axvspan(10 / 9e-4, 3e8, color=GREY, alpha=0.12, lw=0)
    a.text(2.2e8, 0.026, "2 %", fontsize=6, color=GREY, ha="right")
    a.set(xscale="log", yscale="log", xlim=(60, 3e8), ylim=(1e-7, 200), xlabel="shots per setting S",
          ylabel="rel. error against gain", title=r"(a) first order alone, $\lambda=0.03$")
    a.set_ylim(top=3e6)
    a.legend(loc="upper right", fontsize=6.2, labelspacing=0.2, borderaxespad=0.1, ncol=2, columnspacing=0.8)
    a.set_yticks([1e-6, 1e-4, 1e-2, 1e0, 1e2])
    decades(a)

    a = ax[0, 1]
    for name, col in (("N11 (1,3,5,7,9)", BLUE), ("N11 (0,2,4,6,8,10)", RED)):
        q = sorted((c["S"], c["total"]["U"], c["total"]["U"] - c["total"]["g"], c["total"]["Phi"], c["total"]["Phi"] - c["total"]["Psi"])
                   for c in C[name]["opposite"] if c["seed"] == 0 and c["lam"] == 0.03 and c["S"] >= 99)
        s, u, d, p, k = np.array(q).T
        a.plot(s, p, color=col, lw=0.9)
        a.plot(s, u, "o", color=col, ms=3.6, mec="white", mew=0.4)
        a.plot(s, k, color=col, lw=0.9, ls="--")
        a.plot(s, d, "D", color="white", mec=col, ms=3.2, mew=0.7)
    a.text(75, 3e-6, "edge gain negative here", fontsize=6.5, color=RED)
    a.text(4e6, 40.0, "inner", color=BLUE, fontsize=7)
    a.text(4e6, 0.02, "edge", color=RED, fontsize=7)
    a.set(xscale="log", yscale="log", xlim=(60, 3e8), xlabel="shots per setting S", ylabel="capacity",
          title=r"(b) unlocking term and second-order loss, N = 11")
    h = [plt.Line2D([], [], ls="-", marker="o", color=INK, ms=3.6, lw=0.9, label=r"$U_{\rm tot}$ (line: $\Phi$)"),
         plt.Line2D([], [], ls="--", marker="D", color=INK, mfc="white", ms=3.2, lw=0.9, label=r"$U_{\rm tot}-g_{\rm tot}$ (line: $-\lambda^2\kappa$)")]
    a.legend(handles=h, loc="upper left", fontsize=6.2, labelspacing=0.2, borderaxespad=0.1)
    a.set_ylim(top=2e4)
    decades(a)

    a = ax[1, 0]
    off = {"N9 (1,3,5,7)": 0.80, "N11 (1,3,5,7,9)": 0.93, "N9 (0,2,4,6,8)": 1.08, "N11 (0,2,4,6,8,10)": 1.25}
    for name, (lab, col, m, solid) in SHORT.items():
        for part in ("total", "d2"):
            byx = {}
            for c in C[name]["opposite"]:
                if c["lam"] in (0.01, 0.03) and c["x"] >= 99:
                    byx.setdefault((c["seed"], float(f"{c['x']:.3g}")), {})[c["lam"]] = c[part]["g"]
            q = [(k[1] * off[name], abs(v[0.01] - v[0.03]) / abs(v[0.01])) for k, v in byx.items() if len(v) == 2]
            x, e = np.array(q).T
            a.plot(x, e, m, ms=3.8 if part == "total" else 4.2, color=col if part == "total" else "white", mec=col, mew=0.7,
                   alpha=1.0, zorder=3 if part == "d2" else 2)
    a.axhline(0.02, color=GREY, lw=0.6, ls="--")
    a.text(2.4e4, 0.024, "2 %", fontsize=6, color=GREY, ha="right")
    a.annotate("N = 11 edge, degree 2", (140, 0.043), (210, 0.043), fontsize=6.5, color=RED, va="center")
    a.set(xscale="log", yscale="log", xlim=(50, 3e4), ylim=(1e-5, 6.0), xlabel=r"$x=S\lambda^2$",
          ylabel=r"$|\Delta g|\,/\,|g(0.01)|$", title=r"(c) two fields at equal $x$")
    a.set_xticks([1e2, 1e3, 1e4])
    h = [plt.Line2D([], [], ls="", marker=m, color=col, ms=3.8, label=lab) for lab, col, m, _ in SHORT.values()]
    h += [plt.Line2D([], [], ls="", marker="o", color=INK, ms=3.6, label="total"), plt.Line2D([], [], ls="", marker="o", color="white", mec=INK, mew=0.7, ms=3.6, label="degree 2")]
    a.legend(handles=h, loc="upper right", fontsize=6.2, ncols=3, labelspacing=0.2, columnspacing=0.7, handletextpad=0.2, borderaxespad=0.1)
    decades(a)

    a = ax[1, 1]
    p = np.linspace(0.0, 1.9, 200)
    tol = np.maximum(0.03, 0.15 * p)
    a.fill_between(p, -tol, tol, where=p >= 0.10, color=GREY, alpha=0.18, lw=0)
    a.axhline(0, color=GREY, lw=0.5)
    a.axvline(0.10, color=GREY, lw=0.5, ls=":")
    sty = {(9, 0): (BLUE, "o"), (9, 1): (BLUE, "s"), (7, 1): (GREEN, "^"), (7, 2): (GREEN, "v")}
    for f in sorted(glob.glob(str(PRE / "main" / "trained_*.json"))):
        j = json.load(open(f))
        key = (j["config"]["n_sites"], j["config"]["seed"])
        cells = {}
        for r in j["result"]["rows"]:
            cells.setdefault((r["lam"], r["S"]), []).append(r)
        pop = np.array([v[0]["pop_gain"] for v in cells.values()])
        tr = np.array([[r["trained_gain"] for r in v] for v in cells.values()])
        col, m = sty[key]
        a.errorbar(pop, tr.mean(axis=1) - pop, tr.std(axis=1, ddof=1), fmt=m, color=col, ms=3.8, mec="white", mew=0.4, elinewidth=0.7,
                   label=f"N = {key[0]}, sequence {key[1]}")
    a.text(1.45, 0.24, "tolerance", fontsize=6.5, color=GREY, ha="center")
    a.set(xlim=(-0.05, 1.9), ylim=(-0.33, 0.33), xlabel="population gain, degree 2", ylabel="trained $-$ population",
          title="(d) trained readout, 16000 steps")
    a.legend(loc="lower left", fontsize=6.2, ncols=2, labelspacing=0.2, columnspacing=0.7, handletextpad=0.2, borderaxespad=0.1)
    save(fig, "fig2_gain")


# ------------------------------------------------------------------------------------------------
SHOTS = [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]
FSTYLE = {0.03: (GREEN, "o"), 0.1: (BLUE, "s"), 0.3: (RED, "^"), 1.0: (PINK, "D")}


def table(runs, config, lam, key, n_train=16000):
    """(seeds, draws, S) array of test scores."""
    out = np.full((len(runs), 3, len(SHOTS)), np.nan)
    for i, r in enumerate(runs):
        for q in r["rows"]:
            if q["config"] == config and q["lam"] == lam and q["n_train"] == n_train:
                out[i, q["draw"], SHOTS.index(q["S"])] = q[key]
    return out


def curve(pred, readout, lam, key):
    z = sorted((r["S"], r[key]) for r in pred["rows"] if r["readout"] == readout and r["lam"] == lam and key in r)
    return np.array(z).T


def errorbar(ax, x, a, c, m, **k):
    s = a.mean(axis=1)
    ax.errorbar(x, s.mean(axis=0), s.std(axis=0, ddof=1), fmt=m, color=c, ms=3.8, mec="white", mew=0.4, elinewidth=0.8, **k)


def fig_feature_map():
    pred = json.load(open(ADD / "fmap_predict_tau3.json"))
    runs = [json.load(open(p)) for p in sorted(glob.glob(str(ADD / "fmap_train_tau3_seed*.json")))]
    S = np.array(SHOTS)
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 2.95), layout="constrained")
    for a, ro, t in ((ax[0, 0], "full", "(a) regression, X Y Z ZZ readout"), (ax[0, 1], "xz", "(b) regression, X Z readout")):
        for l in (0.03, 0.1, 0.3):
            c, m = FSTYLE[l]
            x, p = curve(pred, ro, l, "phi")
            k = (x >= 80) & (x <= 1.3e5)
            a.plot(x[k], p[k], color=c)
            errorbar(a, S, table(runs, ro, l, "r2") - table(runs, ro, 0.0, "r2"), c, m, label=rf"$\lambda={l:g}$")
        if ro == "full":
            x, p = curve(pred, ro, 0.1, "naive")
            k = (x >= 80) & (x <= 1.3e5)
            a.plot(x[k], p[k], color=BLUE, ls=(0, (1, 1.5)))
            a.annotate("raw-variance law,\n" + r"$\lambda=0.1$", (1.3e3, 0.083), (1.3e2, 0.125), color=INK, fontsize=6.5,
                       arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
            a.set_ylim(-0.005, 0.17)
        a.axhline(0.05, color=GREY, lw=0.6, ls="--")
        a.set(xscale="log", title=t, xlabel="shots per setting S", ylabel=r"gain in test $R^2$")
    h = [plt.Line2D([], [], color=INK, label="prediction (no fit)")]
    ax[0, 1].legend(handles=ax[0, 1].get_legend_handles_labels()[0] + h, loc="upper left", fontsize=6.3, labelspacing=0.2, borderaxespad=0.1)
    ax[0, 1].set_ylim(top=0.66)
    a = ax[1, 0]
    for l in (0.03, 0.1, 0.3):
        c, m = FSTYLE[l]
        x, p = curve(pred, "xz", l, "acc_first_order")
        a.plot(x[x >= 80], p[x >= 80], color=c)
        errorbar(a, S, table(runs, "xz", l, "acc"), c, m)
    errorbar(a, S, table(runs, "xz", 0.0, "acc"), INK, "v")
    a.annotate(r"$\lambda=0$", (1e5, 0.70), (5.5e4, 0.709), fontsize=7)
    a.set(xscale="log", xlim=(75, 1.6e5), title="(c) classification, X Z readout", xlabel="shots per setting S", ylabel="test accuracy")
    a = ax[1, 1]
    items = [("ext", 0.0, 3, GREEN, "o", "-", r"$\lambda=0$, XX and YY added"), ("full", 1.0, 3, PINK, "D", "-", r"$\lambda=1$, X Y Z ZZ"),
             ("asym", 0.0, 3, RED, "^", "-", r"$\lambda=0$, asymmetric encoding"), ("full", 0.0, 3, INK, "v", "-", r"$\lambda=0$, X Y Z ZZ"),
             ("xz", 1.0, 2, PINK, "D", "--", r"$\lambda=1$, X Z")]
    for cfg, l, q, c, m, ls, lab in items:
        v = table(runs, cfg, l, "r2").mean(axis=1)
        a.errorbar(q * S, v.mean(axis=0), v.std(axis=0, ddof=1), color=c, marker=m, ls=ls, ms=3.8, mec="white", mew=0.4, elinewidth=0.8, lw=1.0,
                   mfc="white" if ls == "--" else c, label=lab)
        if ls == "--":
            a.plot(q * S, v.mean(axis=0), m, ms=3.4, mfc="white", mec=c, mew=0.7, zorder=4)
    a.set(xscale="log", ylim=(0.15, 1.2), yticks=[0.25, 0.5, 0.75], title="(d) regression at equal cost", xlabel="copies of the state per data point n", ylabel=r"test $R^2$")
    a.legend(loc="upper left", fontsize=6.2, labelspacing=0.2, ncols=2, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.1)
    save(fig, "fig3_feature_map")


# ------------------------------------------------------------------------------------------------
def fig_layouts():
    d = json.load(open(ADD / "summary_layouts_odd.json"))["layouts"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.95), layout="constrained", sharey=True, width_ratios=[7, 15])
    for a, n in zip(ax, (5, 7)):
        q = sorted((r for r in d if r["N"] == n), key=lambda r: r["price_lam001"])
        for i, r in enumerate(q):
            c = RED if 0 in r["layout"] else BLUE
            al = 1.0 if r["admitted"] else 0.35
            a.plot([i, i], [r["raw_price_lam001"], r["price_lam001"]], color=GREY, lw=0.7, alpha=al, zorder=1)
            a.plot(i, r["raw_price_lam001"], "o", mfc="white", mec=c, ms=4.5, alpha=al)
            a.plot(i, r["price_lam001"], "o", color=c, ms=5, alpha=al)
        a.set(yscale="log", title=f"({'ab'[n == 7]}) N = {n}", xlim=(-0.6, len(q) - 0.4))
        a.set_xticks(range(len(q)), ["\n".join("■" if s in r["layout"] else "□" for s in range(n)) for r in q], linespacing=0.85, fontsize=6.5)
        a.tick_params(axis="x", length=0)
        a.set_yticks([1e4, 1e6, 1e8, 1e10, 1e12])
        decades(a, "y")
    fig.supxlabel("input layout (filled square: driven site; top: site 0)", fontsize=8)
    ax[0].set_ylabel("shots per setting to half-resolve the\n" + r"cheapest unlocked direction, $\lambda=0.01$")
    L = lambda **k: plt.Line2D([], [], ls="", marker="o", ms=4.5, **k)
    ax[1].legend(handles=[L(color=BLUE, label="field sites not driven"), L(color=RED, label="field sites driven"),
                          L(color=INK, label=r"$1/(\lambda^2\sigma_{\max})$, overlap removed"),
                          L(mfc="white", mec=INK, label=r"$1/(\lambda^2a_{\max})$, raw variance"),
                          L(color=INK, alpha=0.35, label="fails the admission test")], loc="upper left", fontsize=6.5)
    save(fig, "fig4_layout_map")


# ------------------------------------------------------------------------------------------------
def fig_odd():
    d = [r for r in json.load(open(ADD / "summary_layouts_odd.json"))["odd"] if r["lam"] == 0.01]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), layout="constrained")
    for a, lay, t in ((ax[0], [1, 3], "(a) N = 5, inputs on 1, 3"), (ax[1], [0, 2, 4], "(b) N = 5, inputs on 0, 2, 4")):
        r = [q for q in d if q["layout"] == lay]
        n = np.array(sorted({q["n"] for q in r}))
        g = lambda f: np.array([[f(q) for q in r if q["n"] == v] for v in n]).mean(axis=1)
        a.plot(n, g(lambda q: q["bound_odd"]), color=INK, label="bound, odd sector")
        a.plot(n, g(lambda q: q["U_residual_1"]), "-s", color=BLUE, ms=3.6, label="1 optimal odd observable")
        a.fill_between(n, g(lambda q: q["random_U"][0]), g(lambda q: q["random_U"][2]), color=GREY, alpha=0.35, lw=0, label="random product bases")
        a.plot(n, g(lambda q: q["U_product"]), "-o", color=RED, ms=3.6, label="X Y Z ZZ readout")
        a.set(xscale="log", yscale="log", title=t, xlabel="copies n", ylim=(3e-6, 1e2))
        a.set_xticks([1e3, 1e5, 1e7] if n.max() >= 1e7 else [1e3, 1e4, 1e5, 1e6])
        decades(a)
    ax[0].set_ylabel(r"unlocking term $U_{\rm tot}$ ($\lambda=0.01$)")
    ax[0].legend(loc="lower right", fontsize=6.2, labelspacing=0.2, borderaxespad=0.1)
    a = ax[2]
    for lay, c, m in (([1, 3], GREEN, "D"), ([0, 2, 4], PINK, "^")):
        r = [q for q in d if q["layout"] == lay]
        x = [q["n_s1"] for q in r if q["fold"] == 0]
        for k, ls in (("optimal", "-"), ("product", "--")):
            v = np.array([[q[k][1] for q in r if q["fold"] == f] for f in (0, 1)])
            a.plot(x, v.mean(axis=0), ls, marker=m, color=c, ms=3.6)
    a.axvline(1, ymin=0.3, color=GREY, lw=0.6, ls=":")
    a.set(xscale="log", yscale="log", ylim=(1e-4, 1.8), title="(c) per target, median", xlabel=r"$n\,s_1$", ylabel="capacity / bound")
    decades(a)
    a.legend(handles=[plt.Line2D([], [], color=INK, ls="-", label="optimal observable"), plt.Line2D([], [], color=INK, ls="--", label="X Y Z ZZ readout"),
                      plt.Line2D([], [], color=GREEN, ls="", marker="D", ms=3.6, label="inputs 1, 3"), plt.Line2D([], [], color=PINK, ls="", marker="^", ms=3.6, label="inputs 0, 2, 4")],
             fontsize=6.2, loc="lower left", labelspacing=0.2, borderaxespad=0.1)
    save(fig, "fig5_optimal_odd")


if __name__ == "__main__":
    fig_unlocking()
    fig_gain()
    fig_feature_map()
    fig_layouts()
    fig_odd()
