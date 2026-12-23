"""Figures of the three additions (PDF and PNG) from the JSON results."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyse_feature_map as an

BLUE, RED, GREEN, PINK, INK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#222222", "#777777"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
                     "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans", "axes.titlelocation": "left"})
STYLE = {0.03: (GREEN, "o"), 0.1: (BLUE, "s"), 0.3: (RED, "^"), 1.0: (PINK, "D")}


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=220)
    plt.close(fig)


def errorbar(ax, x, a, c, m, **k):
    s = a.mean(axis=1)
    ax.errorbar(x, s.mean(axis=0), s.std(axis=0, ddof=1), fmt=m, color=c, ms=4.2, mec="white", mew=0.5, elinewidth=0.9, **k)


def feature_map():
    pred, runs = an.load("3")
    S = np.array(an.SHOTS)
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.3), layout="constrained")
    for a, ro, t in ((ax[0, 0], "full", "(a) regression, X Y Z ZZ readout"), (ax[0, 1], "xz", "(b) regression, X Z readout")):
        for l in (0.03, 0.1, 0.3):
            c, m = STYLE[l]
            x, p = an.curve(pred, ro, l, "phi")
            k = (x >= 80) & (x <= 1.3e5)
            a.plot(x[k], p[k], color=c)
            errorbar(a, S, an.table(runs, ro, l, "r2") - an.table(runs, ro, 0.0, "r2"), c, m, label=rf"$\lambda={l:g}$")
        if ro == "full":
            x, p = an.curve(pred, ro, 0.1, "naive")
            k = (x >= 80) & (x <= 1.3e5)
            a.plot(x[k], p[k], color=BLUE, ls=(0, (1, 1.5)))
            a.annotate("raw-variance law,\n" + r"$\lambda=0.1$", (1.3e3, 0.083), (1.4e2, 0.125), color=INK, fontsize=7,
                       arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
            a.set_ylim(-0.005, 0.17)
        a.axhline(0.05, color=GREY, lw=0.6, ls="--")
        a.set(xscale="log", title=t, xlabel="shots per setting S", ylabel=r"gain in test $R^2$ over $\lambda=0$")
    h = [plt.Line2D([], [], color=INK, label="prediction (no fit)")]
    ax[0, 1].legend(handles=ax[0, 1].get_legend_handles_labels()[0] + h, loc="upper left")
    a = ax[1, 0]
    for l in (0.03, 0.1, 0.3):
        c, m = STYLE[l]
        x, p = an.curve(pred, "xz", l, "acc_first_order")
        a.plot(x[x >= 80], p[x >= 80], color=c)
        errorbar(a, S, an.table(runs, "xz", l, "acc"), c, m)
    errorbar(a, S, an.table(runs, "xz", 0.0, "acc"), INK, "v")
    a.annotate(r"$\lambda=0$", (1e5, 0.70), (6.0e4, 0.707), fontsize=7)
    a.set(xscale="log", xlim=(75, 1.6e5), title="(c) classification, X Z readout", xlabel="shots per setting S", ylabel="test accuracy")
    a = ax[1, 1]
    items = [("ext", 0.0, 3, GREEN, "o", "-", r"$\lambda=0$, adding XX and YY"), ("full", 1.0, 3, PINK, "D", "-", r"$\lambda=1$, X Y Z ZZ"),
             ("asym", 0.0, 3, RED, "^", "-", r"$\lambda=0$, asymmetric encoding"), ("full", 0.0, 3, INK, "v", "-", r"$\lambda=0$, X Y Z ZZ"),
             ("xz", 1.0, 2, PINK, "D", "--", r"$\lambda=1$, X Z")]
    for cfg, l, q, c, m, ls, lab in items:
        v = an.table(runs, cfg, l, "r2").mean(axis=1)
        a.errorbar(q * S, v.mean(axis=0), v.std(axis=0, ddof=1), color=c, marker=m, ls=ls, ms=4.2, mec="white", mew=0.5, elinewidth=0.9, lw=1.1, label=lab)
    a.set(xscale="log", ylim=(0.0, 0.85), title="(d) regression at equal cost", xlabel="copies of the state per data point n", ylabel=r"test $R^2$")
    a.legend(loc="lower right")
    save(fig, "fig_feature_map")


def layouts():
    d = json.load(open("results/summary_layouts_odd.json"))["layouts"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.5), layout="constrained", sharey=True, width_ratios=[7, 15])
    for a, n in zip(ax, (5, 7)):
        q = sorted((r for r in d if r["N"] == n), key=lambda r: r["price_lam001"])
        for i, r in enumerate(q):
            c = RED if 0 in r["layout"] else BLUE
            al = 1.0 if r["admitted"] else 0.35
            a.plot([i, i], [r["raw_price_lam001"], r["price_lam001"]], color=GREY, lw=0.7, alpha=al, zorder=1)
            a.plot(i, r["raw_price_lam001"], "o", mfc="white", mec=c, ms=5, alpha=al)
            a.plot(i, r["price_lam001"], "o", color=c, ms=5.5, alpha=al)
        a.set(yscale="log", title=f"({'ab'[n == 7]}) N = {n}", xlim=(-0.6, len(q) - 0.4), xlabel="input layout")
        a.set_xticks(range(len(q)), ["\n".join("■" if s in r["layout"] else "□" for s in reversed(range(n))) for r in q], linespacing=0.85, fontsize=7)
        a.tick_params(axis="x", length=0)
    ax[0].set_ylabel(r"shots per setting to half-resolve the cheapest" + "\n" + r"unlocked direction, $\lambda=0.01$")
    L = lambda **k: plt.Line2D([], [], ls="", marker="o", ms=5, **k)
    ax[1].legend(handles=[L(color=BLUE, label="field sites not driven"), L(color=RED, label="field sites driven"), L(color=INK, label=r"$1/(\lambda^2\sigma_{\max})$, overlap removed"),
                          L(mfc="white", mec=INK, label=r"$1/(\lambda^2a_{\max})$, raw variance"), L(color=INK, alpha=0.35, label="fails the admission test")], loc="upper left")
    save(fig, "fig_layout_map")


def odd():
    d = [r for r in json.load(open("results/summary_layouts_odd.json"))["odd"] if r["lam"] == 0.01]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.9), layout="constrained", width_ratios=[1, 1, 1])
    for a, lay, t in ((ax[0], [1, 3], "(a) inputs on 1, 3"), (ax[1], [0, 2, 4], "(b) inputs on 0, 2, 4")):
        r = [q for q in d if q["layout"] == lay]
        n = np.array(sorted({q["n"] for q in r}))
        g = lambda f: np.array([[f(q) for q in r if q["n"] == v] for v in n]).mean(axis=1)
        a.plot(n, g(lambda q: q["bound_odd"]), color=INK, label="bound, odd sector")
        a.plot(n, g(lambda q: q["U_residual_1"]), "-s", color=BLUE, ms=4, label="1 optimal odd observable")
        a.fill_between(n, g(lambda q: q["random_U"][0]), g(lambda q: q["random_U"][2]), color=GREY, alpha=0.35, lw=0, label="random product bases")
        a.plot(n, g(lambda q: q["U_product"]), "-o", color=RED, ms=4, label="X Y Z ZZ readout")
        a.set(xscale="log", yscale="log", title=t, xlabel="copies n", ylim=(3e-6, 1e2))
    ax[0].set_ylabel(r"unlocked capacity $U_{\rm tot}$ ($\lambda=0.01$)")
    ax[0].legend(loc="lower right", fontsize=6.5)
    a = ax[2]
    for lay, c, m, lab in (([1, 3], GREEN, "D", "inputs 1, 3"), ([0, 2, 4], PINK, "^", "inputs 0, 2, 4")):
        r = [q for q in d if q["layout"] == lay]
        x = [q["n_s1"] for q in r if q["fold"] == 0]
        for k, ls in (("optimal", "-"), ("product", "--")):
            v = np.array([[q[k][1] for q in r if q["fold"] == f] for f in (0, 1)])
            a.plot(x, v.mean(axis=0), ls, marker=m, color=c, ms=4)
    a.axvline(1, ymin=0.3, color=GREY, lw=0.6, ls=":")
    a.set(xscale="log", yscale="log", ylim=(1e-4, 1.8), title="(c) per target, median", xlabel=r"$n\,s_1$", ylabel="capacity / bound")
    a.legend(handles=[plt.Line2D([], [], color=INK, ls="-", label="optimal observable"), plt.Line2D([], [], color=INK, ls="--", label="X Y Z ZZ readout"),
                      plt.Line2D([], [], color=GREEN, ls="", marker="D", ms=4, label="inputs 1, 3"), plt.Line2D([], [], color=PINK, ls="", marker="^", ms=4, label="inputs 0, 2, 4")],
             fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    save(fig, "fig_optimal_odd")


if __name__ == "__main__":
    feature_map()
    layouts()
    odd()
