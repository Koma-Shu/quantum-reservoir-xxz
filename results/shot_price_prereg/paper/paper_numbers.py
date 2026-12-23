"""Every number quoted in main.tex, read from the result files, and the generated table bodies.

Usage:  python3 paper_numbers.py REPO [DERIVED] > numbers.txt

REPO     root of the reservoir package; the results are read from REPO/results/shot_price_prereg
         (registered study) and REPO/results/shot_price_additions (exploratory additions)
DERIVED  folder with cells_main.json and cells_e5.json written by derive_cells.py (default: derived)

Output: labelled lines on stdout (kept as numbers.txt) and LaTeX table bodies in gen/.
Nothing is simulated and nothing is fitted.  Section headings below name the source file of each block.
"""
import os
import sys

def main():
    import glob
    import json
    from pathlib import Path
    import numpy as np

    REPO = Path(sys.argv[1])
    DER = Path(sys.argv[2] if len(sys.argv) > 2 else "derived")
    PRE = REPO / "results" / "shot_price_prereg"
    ADD = REPO / "results" / "shot_price_additions" / "results"
    GEN = Path("gen")
    GEN.mkdir(exist_ok=True)
    SMALL = (0.003, 0.01, 0.03)


    def head(t):
        print("\n## " + t)


    def say(label, value):
        print(f"{label}: {value}")


    def pc(v, d=2):
        """Relative error as a percentage with d significant digits."""
        return f"{float(f'{100 * v:.{d}g}'):g}"


    def sci(v, d=1):
        """LaTeX form of a number in scientific notation."""
        m, e = f"{v:.{d}e}".split("e")
        return f"{m}\\times10^{{{int(e)}}}"


    def load(p):
        return json.load(open(p))


    # ------------------------------------------------------------------------------------------------
    head("Admission (echo-state distance after 300 steps, largest of lambda = 0 and 0.3); main/esp_*, ext/esp_*")
    for f in sorted(glob.glob(str(PRE / "main" / "esp_*.json"))) + sorted(glob.glob(str(PRE / "ext" / "esp_*.json"))):
        r = load(f)["result"]
        d = max(v["300"] for v in r.values())
        say(Path(f).name[4:].split("_s0")[0] + ("" if "_f0_opposite" in f else " " + f.split("_f0_")[1].split("_")[0]),
            f"{d:.1e} {'admitted' if d < 1e-8 else 'NOT ADMITTED'}")

    # ------------------------------------------------------------------------------------------------
    head("Registered verdicts, main study; main/verdict.json")
    V = load(PRE / "main" / "verdict.json")
    MAIN = {"A9": "N9 (1,3,5,7)", "B9": "N9 (0,2,4,6,8)", "C9": "N9 (0,1,7,8)",
            "A11": "N11 (1,3,5,7,9)", "B11": "N11 (0,2,4,6,8,10)", "C11": "N11 (0,1,2,8,9,10)"}
    ROWS = ["E1 rank(0)", "E1 rank(0.1)", "H1 total", "H1 d2", "H2 total", "H2 d2", "H3 total", "H3 d2", "H4 total", "H4 d2",
            "P3", "P4 total", "P4 d2", "(P1 original, total)"]
    for tag, name in MAIN.items():
        for k in ROWS:
            v = V["grid"][name][k]
            say(f"{tag} {k}", f"cells {v['n']} failing {v['fail']} worst {v['worst']:.4g} threshold {v['tol']}"
                + (f" skipped {v['skipped']}" if v.get("skipped") else ""))
    ADM = ["A9", "B9", "A11", "B11"]
    for k in ROWS[:-1]:
        w = [V["grid"][MAIN[t]][k] for t in ADM]
        say(f"study {k}", ("FAIL" if any(v["fail"] for v in w) else "PASS") + f", worst over admitted systems {max(v['worst'] for v in w):.4g}"
            + f", smallest {min(v['worst'] for v in w):.4g}, cells {sum(v['n'] for v in w)}")
    for k, v in V["trained"].items():
        say(f"E4 {k}", v)
    TR7 = load(PRE / "ext" / "verdict_E5.json")["trained"]
    for k, v in TR7.items():
        say(f"E4 {k}", v)
    for t in ADM + ["C9", "C11"]:
        m = V["grid"][MAIN[t]]["meta"]
        say(f"code checks {t}", f"K2 odd features {max(x['odd0'] for x in m):.1e}, noise cross block {max(x['noise_cross0'] for x in m):.1e}; "
            f"K3 rank {sorted({x['rank0'] for x in m})}; K4 even response rms, opposite fields {max(x['f1_even_rms'] for x in m if x['kind'] == 'opposite'):.1e}")

    # ------------------------------------------------------------------------------------------------
    head("Per-cell quantities of the main study; derived/cells_main.json (from the cached features, as in score.py)")
    C = load(DER / "cells_main.json")
    E5C = load(DER / "cells_e5.json")
    for t, name in MAIN.items():
        opp = C[name]["opposite"]
        sm = [c for c in opp if c["lam"] in SMALL]
        r3 = [c["total"]["naive"] / c["total"]["U"] for c in sm if abs(c["x"] - 1) < 1e-4]
        say(f"{t} raw-variance law over U at x = 1 (P3 cells)", f"{min(r3):.3g} to {max(r3):.3g}, {len(r3)} cells")
        r3 = [c["d2"]["naive"] / c["d2"]["U"] for c in sm if abs(c["x"] - 1) < 1e-4 and c["d2"]["U"] > 1e-5]
        if r3 and t in ADM:
            say(f"{t} same for degree 2 (descriptive)", f"{min(r3):.3g} to {max(r3):.3g}, {len(r3)} cells")
        h12 = [c for c in sm if c["S"] >= 99.9]
        say(f"{t} cells with negative total gain among the H2 cells", f"{sum(c['total']['g'] < 0 for c in h12)} of {len(h12)}")
        say(f"{t} cells with negative degree-2 gain among the H2 cells", f"{sum(c['d2']['g'] < 0 for c in h12)} of {len(h12)}")
        say(f"{t} K8 smallest total U over all cells", f"{min(c['total']['U'] for c in opp):.3g}")
        e = sorted(((abs(c["total"]["Phi0"] - c["total"]["g"]) / abs(c["total"]["g"]), c["seed"], c["lam"], c["S"]) for c in sm if c["x"] >= 9.99), reverse=True)
        say(f"{t} P1 failing cells (seed, lambda, S)", [(s, l, S, f"{100 * v:.1f}%") for v, s, l, S in e if v > 0.02])
        for part in ("total", "d2"):
            byx = {}
            for c in opp:
                if c["lam"] in (0.01, 0.03) and c["x"] >= 99.9:
                    byx.setdefault((c["seed"], float(f"{c['x']:.4g}")), {})[c["lam"]] = c[part]["g"]
            say(f"{t} P4 {part}: |g(0.01)-g(0.03)|/|g(0.01)| by (seed, x)",
                {k: f"{100 * abs(v[0.01] - v[0.03]) / abs(v[0.01]):.2f}%" for k, v in sorted(byx.items()) if len(v) == 2})
    h1 = [c for t in ADM for c in C[MAIN[t]]["opposite"] if c["lam"] in SMALL and c["S"] >= 99.9]
    say("largest S lambda^4 among the H1 cells", f"{max(c['S'] * c['lam'] ** 4 for c in h1):.3g}")
    say("largest and smallest x among the H1 cells", f"{max(c['x'] for c in h1):.3g}, {min(c['x'] for c in h1):.3g}")
    for t in ("B9", "B11", "A9", "A11"):
        for S in (1e4, 1e5, 1e6):
            e = {l: [abs(c["total"]["Phi0"] - c["total"]["g"]) / abs(c["total"]["g"]) for c in C[MAIN[t]]["opposite"]
                     if c["lam"] == l and c["S"] == S and c["seed"] == 0][0] for l in SMALL}
            say(f"{t} seed 0, first-order formula against the gain at S = {S:.0e}, lambda = 0.003, 0.01, 0.03", [f"{100 * v:.2f}%" for v in e.values()])
    for t in ("B9", "B11"):
        c = [c for c in C[MAIN[t]]["opposite"] if c["seed"] == 0 and c["lam"] == 0.03 and c["S"] in (1e2, 1e3, 1e4, 1e5)]
        say(f"{t} seed 0, lambda = 0.03: (S, gain, U)", [(c_["S"], f"{c_['total']['g']:.3g}", f"{c_['total']['U']:.3g}") for c_ in c])

    # ------------------------------------------------------------------------------------------------
    head("Spectra and shot prices per layout; derived/cells_main.json and cells_e5.json (mean over input sequences)")
    E5 = {"TFIM-i": "N7 (1,3,5) tfim", "TFIM-e": "N7 (0,2,4,6) tfim", "RAND-i": "N7 (1,3,5) randxxz", "RAND-e": "N7 (0,2,4,6) randxxz",
          "CIRC-i": "N8 (1,3,4,6) brickwork", "CIRC-e": "N8 (0,2,5,7) brickwork"}
    SITES = {**{t: n.split("(")[1].split(")")[0] for t, n in MAIN.items()}, **{t: n.split("(")[1].split(")")[0] for t, n in E5.items()}}
    price_rows = []
    for t, name in list(MAIN.items()) + list(E5.items()):
        sp = (C if t in MAIN else E5C)[name]["spectra"]
        smax, amax = np.mean([s["sigma_file"][0] for s in sp]), np.mean([s["a"][0] for s in sp])
        nd = [int(np.sum(np.array(s["sigma_file"]) * 9e-4 * 1e6 > 1)) for s in sp]
        opp = (C if t in MAIN else E5C)[name]["opposite"]
        r3 = [c["total"]["naive"] / c["total"]["U"] for c in opp if c["lam"] in SMALL and abs(c["x"] - 1) < 1e-4]
        say(f"{t} ({SITES[t]})", f"sigma_max {smax:.3g}, a_max {amax:.3g}, a_max/sigma_max {amax / smax:.3g}, price at lambda 0.01: {1e4 / smax:.3g} "
            f"(raw variance {1e4 / amax:.3g}), at 0.03: {1 / (9e-4 * smax):.3g}; directions below 1e6 shots at 0.03: {nd}; "
            f"seed spread of sigma_max {max(s['sigma_file'][0] for s in sp) / min(s['sigma_file'][0] for s in sp):.3g}; "
            f"e_min {min(s['e_min'] for s in sp):.2g}; sigma_max without noise cross block {np.mean([s['sigma'][0] for s in sp]):.3g}")
        if t in ("C9", "C11"):
            note = "\\footnotemark[1]"
        elif t == "CIRC-e":
            note = "\\footnotemark[2]"
        else:
            note = ""
        assert min(nd) == max(nd)
        price_rows.append(f"{t}{note} & {SITES[t]} & ${sci(1e4 / amax)}$ & ${sci(1e4 / smax)}$ & {min(nd)} & "
                          + (f"{min(r3):.1f}--{max(r3):.1f}" if max(r3) < 10 else f"{min(r3):.0f}--{max(r3):.0f}" if max(r3) < 1e3 else f"${sci(min(r3), 0)}$--${sci(max(r3), 0)}$") + "\\\\")
    (GEN / "price_rows_main.tex").write_text("\n".join(price_rows[:6]) + "\n\\hline\n" + "\n".join(price_rows[6:]) + "\n")

    # ------------------------------------------------------------------------------------------------
    head("Trained readout (E4), 16000 training steps, 5 shot draws; main/trained_*.json")
    for f in sorted(glob.glob(str(PRE / "main" / "trained_*.json"))):
        j = load(f)
        cells = {}
        for r in j["result"]["rows"]:
            cells.setdefault((r["lam"], r["S"]), []).append(r)
        name = f"N{j['config']['n_sites']} seed {j['config']['seed']}"
        dev, low, deficit = [], [], []
        for (lam, S), rr in sorted(cells.items()):
            pop, tr = rr[0]["pop_gain"], float(np.mean([r["trained_gain"] for r in rr]))
            if pop >= 0.10:
                dev.append((tr - pop, abs(tr - pop) / max(0.03, 0.15 * pop)))
            if lam <= 0.0101 and S <= 1.01e4:
                low.append(tr)
            deficit.append(1 - np.mean([r["trained0"] for r in rr]) / rr[0]["pop0"])
        say(name, f"informative cells {len(dev)} of {len(cells)}; trained minus population gain from {min(d[0] for d in dev):+.4f} to {max(d[0] for d in dev):+.4f}; "
            f"largest deviation over tolerance {max(d[1] for d in dev):.2f}; trained below population in {sum(d[0] < 0 for d in dev)} of {len(dev)}; "
            f"E4b trained gain at lambda 0.01, S <= 1e4: {min(low):+.4f} to {max(low):+.4f}; zero-field deficit of the trained degree-2 capacity "
            f"{100 * min(deficit):.1f}% to {100 * max(deficit):.1f}%")

    # ------------------------------------------------------------------------------------------------
    head("Bound stage, N = 9, seed 0, T = 1000 (code check K6 and descriptive ratios); ext/sld_*.json")
    for t, lay in (("A9", "1-3-5-7"), ("B9", "0-2-4-6-8")):
        j = load(PRE / "ext" / f"sld_N9_{lay}_s0_T1000_f0_opposite.json")["result"]
        m, rows = j["meta"], j["rows"]
        say(f"{t} K6 violations", m["violations"])
        say(f"{t} rank of the mean state, smallest eigenvalue on its support", f"{m['rank_bar0']}, {m['min_p_support']:.2g}")
        say(f"{t} finite-lambda chi_o^2 over its first-order value at lambda = 0.01, 0.03, 0.1",
            [f"{m[f'chi2_odd_over_first_order_{l}']:.3f}" for l in ("0.01", "0.03", "0.1")])
        say(f"{t} varsigma (largest) and T2 at lambda = 0.01, 0.03, 0.1",
            [(f"{max(m[f'varsigma_{l}']):.3g}", f"{[r['T2'] for r in rows if str(r['lam']) == l][0]:.2g}") for l in ("0.01", "0.03", "0.1")])
        for r in rows:
            say(f"{t} lambda {r['lam']} S {r['S']:.0e}",
                f"U {r['gain_over_even_block']:.3g}, gain {r['gain']:.3g}, odd block alone {r['odd_block']:.3g}; n chi_o^2 {r['bound_odd_linear']:.3g} "
                f"(over U: {r['bound_odd_linear'] / r['gain_over_even_block']:.3g}; over odd block: {r['bound_odd_linear'] / r['odd_block']:.3g}); "
                f"sector bound with p_o terms {r['bound_odd_truncated']:.3g} (over odd block: {r['bound_odd_truncated'] / r['odd_block']:.3g}); "
                f"shared-shot bound (d) {r['bound_unlock_shared']:.3g} (U over it: {r['gain_over_even_block'] / r['bound_unlock_shared']:.2g}); "
                f"total {r['total']:.2f}, total bound truncated at p {r['bound_total_truncated']:.2f}; "
                f"largest C_y/h_n(F_y): degree 1 {r['targets']['d1']['ratio']:.2f}, degree 2 {r['targets']['d2']['ratio']:.2f}")
        pos = [r for r in rows if r["lam"] <= 0.03]
        say(f"{t} n chi_o^2 over U, lambda <= 0.03", f"{min(r['bound_odd_linear'] / r['gain_over_even_block'] for r in pos):.3g} to {max(r['bound_odd_linear'] / r['gain_over_even_block'] for r in pos):.3g}")
        say(f"{t} n chi_o^2 over odd-block capacity, all rows", f"{min(r['bound_odd_linear'] / r['odd_block'] for r in rows):.3g} to {max(r['bound_odd_linear'] / r['odd_block'] for r in rows):.3g}")
        say(f"{t} largest U over bound (d), all rows", f"{max(r['gain_over_even_block'] / r['bound_unlock_shared'] for r in rows):.2g}")
        say(f"{t} largest C_y/h_n(F_y) over rows", f"degree 1 {max(r['targets']['d1']['ratio'] for r in rows):.2f}, degree 2 {max(r['targets']['d2']['ratio'] for r in rows):.2f}")

    # ------------------------------------------------------------------------------------------------
    head("Generality systems; ext/verdict_E5.json (ranks), ext/exact_*.json (double precision and 70 digits)")
    VE = load(PRE / "ext" / "verdict_E5.json")["grid"]
    EXF = {"TFIM-i": "tfim_135", "TFIM-e": "tfim_0246", "RAND-i": "rand_135", "RAND-e": "rand_0246", "CIRC-i": "circ_1346", "CIRC-e": "circ_0257"}
    EX = {t: load(PRE / "ext" / f"exact_{f}.json") for t, f in EXF.items()}
    for t, name in E5.items():
        g = VE[name]
        say(f"{t} E1a zero-field rank", f"{g['E1 rank(0)']['worst']} (predicted {g['E1 rank(0)']['tol']}), failing {g['E1 rank(0)']['fail']} of {g['E1 rank(0)']['n']}")
        say(f"{t} rank at lambda 0.1 (descriptive)", f"{g['E1 rank(0.1)']['worst']} (4N-1 = {g['E1 rank(0.1)']['tol']})")
        for k in ("H1 total", "H1 d2", "H2 total", "H2 d2", "P3", "K8"):
            a, b = EX[t]["double"][k], EX[t]["decimal"][k]
            f = lambda v: (f"cells {v['n']} failing {v['fail']} " + (f"smallest U {v['smallest']:.3g}" if k == "K8" else f"worst {v['worst']:.4g}")
                           + (f" skipped {v['skipped']}" if v.get("skipped") else ""))
            say(f"{t} {k}", f"double: {f(a)} | 70 digits: {f(b)}" + ("  [rounding-limited in double precision]" if a["fail"] != b["fail"] else ""))
        for k in ("H3 total", "H3 d2", "P4 total", "P4 d2", "(P1 original, total)"):
            say(f"{t} {k} (descriptive, double precision)", f"cells {g[k]['n']} failing {g[k]['fail']} worst {g[k]['worst']:.4g}")
        m = g["meta"]
        say(f"{t} code checks", f"K2 odd features {max(x['odd0'] for x in m):.1e}, noise cross {max(x['noise_cross0'] for x in m):.1e}, K4 {max(x['f1_even_rms'] for x in m):.1e}")
    c = [c for c in EX["CIRC-e"]["cells"] if c["lam"] in SMALL and c["S"] >= 99.9]
    bad = sorted(((abs(q["total"]["Psi"] - q["total"]["g"]) / max(abs(q["total"]["g"]), 0.05 * abs(q["total"]["Phi"])), q["seed"], q["lam"], q["S"],
                   q["total"]["g"], q["total"]["U"]) for q in c), reverse=True)[:3]
    say("CIRC-e worst H2 total cells at 70 digits (error, seed, lambda, S, g, U)", [(f"{100 * e:.2f}%", s, l, S, f"{g:.3g}", f"{u:.3g}") for e, s, l, S, g, u in bad])
    say("CIRC-e largest total U at 70 digits over all cells", f"{max(q['total']['U'] for q in EX['CIRC-e']['cells']):.3g}")
    u1 = load(PRE / "ext" / "u1_N7_1-3-5_s0_T4000_f0_enc-z_transverse.json")["result"]
    say("U(1) code check: largest change of zero-field Z, ZZ features under a shift; largest charge-1 residual of the response",
        f"{max(v['zero_field_change'] for v in u1['shifts'].values()):.1e}; {max(v['response_charge1_residual'] for v in u1['shifts'].values()):.1e}")

    # ------------------------------------------------------------------------------------------------
    # verdict tables
    def cell(v, kind="pc"):
        if v["n"] == 0:
            return "--"
        s = pc(v["worst"]) if kind == "pc" else (f"{v['worst']:.1f}" if v["worst"] < 10 else f"{v['worst']:.0f}")
        return f"\\textbf{{{s}}}" if v["fail"] else s


    def pair(a, b, kind="pc"):
        return f"{cell(a, kind)}/{cell(b, kind)}"


    def e5v(t, k):
        return EX[t]["decimal"][k]


    cols = ADM + list(E5)
    lines = []
    r = ["E1a/E1b"]
    for t in ADM:
        g = V["grid"][MAIN[t]]
        r.append(f"{g['E1 rank(0)']['worst']}/{g['E1 rank(0.1)']['worst']}")
    for t in E5:
        g = VE[E5[t]]
        r.append((f"\\textbf{{{g['E1 rank(0)']['worst']}}}" if g["E1 rank(0)"]["fail"] else f"{g['E1 rank(0)']['worst']}") + f"/({g['E1 rank(0.1)']['worst']})")
    r.append("PASS/PASS")
    lines.append(" & ".join(r) + "\\\\")
    for tag in ("H1", "H2"):
        r = [tag + " (\\%)"]
        r += [pair(V["grid"][MAIN[t]][f"{tag} total"], V["grid"][MAIN[t]][f"{tag} d2"]) for t in ADM]
        r += [pair(e5v(t, f"{tag} total"), e5v(t, f"{tag} d2"))
              + ("\\footnotemark[3]" if any(EX[t]["double"][f"{tag} {p}"]["fail"] != e5v(t, f"{tag} {p}")["fail"] for p in ("total", "d2")) else "") for t in E5]
        r.append("PASS/PASS")
        lines.append(" & ".join(r) + "\\\\")
    for tag in ("H3", "H4"):
        r = [tag + " (\\%)"] + [pair(V["grid"][MAIN[t]][f"{tag} total"], V["grid"][MAIN[t]][f"{tag} d2"]) for t in ADM] + ["n/s"] * 6 + ["PASS/PASS"]
        lines.append(" & ".join(r) + "\\\\")
    r = ["P3"] + [cell(V["grid"][MAIN[t]]["P3"], "ratio") for t in ADM] + [cell(e5v(t, "P3"), "ratio") for t in E5] + ["PASS"]
    lines.append(" & ".join(r) + "\\\\")
    r = ["P4 (\\%)"] + [pair(V["grid"][MAIN[t]]["P4 total"], V["grid"][MAIN[t]]["P4 d2"]) for t in ADM] + ["n/s"] * 6 + ["PASS/\\textbf{FAIL}"]
    lines.append(" & ".join(r) + "\\\\")
    tr = {**V["trained"], **TR7}
    assert not any(v["fail"] or v["forbidden_recovery"] for v in tr.values())
    r = ["E4a/E4b"] + [f"{max(v['worst_over_tolerance'] for k, v in tr.items() if k.startswith('N9')):.2f}/0"] + ["n/s"] * 9 + ["PASS/PASS"]
    lines.append(" & ".join(r) + "\\\\")
    lines.append("\\hline")
    r = (["P1 (\\%)"] + [cell(V["grid"][MAIN[t]]["(P1 original, total)"]) for t in ADM]
         + [cell(VE[E5[t]]["(P1 original, total)"]) for t in list(E5)[:-1]] + ["\\textbf{$10^4$}\\footnotemark[3]", "not scored"])
    assert 50 < VE[E5["CIRC-e"]]["(P1 original, total)"]["worst"] < 200
    lines.append(" & ".join(r) + "\\\\")
    (GEN / "verdict_rows.tex").write_text("\n".join(lines) + "\n")

    # counts table (appendix): failing/cells for all twelve systems
    lines = []
    allc = list(MAIN) + list(E5)
    for k, lab in (("E1 rank(0)", "E1a"), ("E1 rank(0.1)", "E1b"), ("H1 total", "H1 total"), ("H1 d2", "H1 degree 2"), ("H2 total", "H2 total"), ("H2 d2", "H2 degree 2"),
                   ("H3 total", "H3 total"), ("H3 d2", "H3 degree 2"), ("H4 total", "H4 total"), ("H4 d2", "H4 degree 2"), ("P3", "P3"), ("P4 total", "P4 total"),
                   ("P4 d2", "P4 degree 2"), ("(P1 original, total)", "P1 (descriptive)")):
        r = [lab]
        for t in allc:
            if t in MAIN:
                v = V["grid"][MAIN[t]][k]
            elif k in EX[t]["decimal"]:
                v = EX[t]["decimal"][k]
            else:
                v = VE[E5[t]][k]
            scored = t in MAIN or k in ("E1 rank(0)", "H1 total", "H1 d2", "H2 total", "H2 d2", "P3")
            s = "--" if v["n"] == 0 else f"{v['fail']}/{v['n']}"
            if v["fail"] and v["n"]:
                s = f"\\textbf{{{s}}}"
            r.append(s if scored else f"({s})")
        lines.append(" & ".join(r) + "\\\\")
    (GEN / "count_rows.tex").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------------------------------------
    head("Pilot (N = 5, 7); final/pilot_score.txt")
    pil = {}
    cur = None
    for ln in open(PRE / "final" / "pilot_score.txt"):
        if ln.startswith("N") and "memoryless" not in ln:
            cur = ln.split("   ")[0]
        elif ln.startswith("N"):
            cur = None
        elif cur and " cells " in ln and " failing " in ln and "threshold" in ln:
            k = ln[:26].strip()
            t = ln.split()
            pil.setdefault(k, []).append((cur, int(t[t.index("cells") + 1]), int(t[t.index("failing") + 1]), float(t[t.index("worst") + 1])))
    for k, v in pil.items():
        f = min if k == "P3" else max
        say(f"pilot {k}", f"cells {sum(x[1] for x in v)}, failing {sum(x[2] for x in v)}, worst {f(x[3] for x in v):.4g} in {[x[0] for x in v if x[3] == f(y[3] for y in v)][0]}")
    print("""carried over from the pilot report and the earlier checks, not recomputed here (raw files: pilot/, bound-stage fields: rerun of the current script):
      gain negative in 66 pilot cells; error of the first-order formula at S = 1e4 for N = 7 (0,2,4,6): 8.79%, 8.79%, 8.80% at lambda 0.003, 0.01, 0.03, and 0.12% at S = 1e5;
      first-order formula against U: 0.9% without and 0.12% with the noise cross block; Psi at lambda = 0.3: worst 12%;
      n lambda^2 E||rho_o-dot||^2 over the gain at lambda = 0.01, S = 1e4: 137 and 216 (inner inputs, N = 5, 7), 2.5e4 to 5.4e4 (edge inputs), at least 62 in every cell with positive gain;
      against the odd block alone: 18 to 325; C_y/h_n(F_y): 0.74 (degree-1 delay targets), 0.97 (current input) at S = 1e2, N = 5;
      T2 for N = 5 (1,3), lambda = 0.03: 2.0e-4 with the constant 1/4 of the theorem (8e-4 with the older constant 1);
      rank condition check and t_min = 1.2e-5, 1.0e-6; chi_o^2 below first order by 0.5%, 6.8% (lambda 0.03) and 5%, 22% (0.1) for the N = 5 layouts;
      memoryless one-input map: rank 4, Schur eigenvalues below 5e-6, gain 1.3e-6 against 0.085 from the raw-variance law;
      trained readout deficit 3 to 4.5% at zero field; degree-2 bias of about 1% at T = 4000 against T = 64000.""")

    # ------------------------------------------------------------------------------------------------
    head("Exploratory addition 2: feature map; additions/results/fmap_verdict_tau3.json, fmap_verdict_tau1.json, posthoc_combination.json, check_*.json")
    F3, F1 = load(ADD / "fmap_verdict_tau3.json"), load(ADD / "fmap_verdict_tau1.json")
    say("seeds, tau = 3 and tau = 1", f"{F3['n_seeds']}, {F1['n_seeds']}")
    say("L: largest test R^2 of the X Z readout at lambda = 0", f"{F3['L']['max_single']:.1e} (single fit), {F3['L']['max_abs_mean']:.1e} (largest |mean| over S)")
    fmt = lambda v: "none" if v is None else ("0" if v == 0 else f"{v:.3g}")
    thr = []
    for c in F3["cells"]:
        say(f"{c['task']} {c['readout']} lambda {c['lam']}" + ("" if c["scored"] else " (not scored)"),
            f"predicted S* {fmt(c['S_pred'])} (anywhere: {fmt(c.get('S_pred_any'))}), trained S* {fmt(c['S_trained'])} CI {[fmt(v) for v in c['S_trained_ci95']]}, "
            f"ratio {fmt(c['ratio'])}, raw-variance S* {fmt(c.get('S_naive_any'))}, max |trained - predicted| for S >= 1e3: {c['max_dev_S_ge_1e3']:.4f}, "
            f"criterion {c['threshold_ok']}")
        if c["lam"] in (0.03, 0.1, 0.3) and (c["task"] == "regression" or c["readout"] == "xz"):
            t = lambda v: "none" if v is None else f"${sci(v)}$"
            if not c["S_trained"]:
                ci = "--"
            else:
                lo, hi = c["S_trained_ci95"]
                ex = int(np.floor(np.log10(hi)))
                ci = f"$({lo / 10 ** ex:.1f}$--${hi / 10 ** ex:.1f})\\times10^{{{ex}}}$"
            if c["S_pred"] == 0:
                continue
            pred = t(c["S_pred"]) if c["S_pred"] else "none\\footnotemark[2]" if c.get("S_pred_any") else "none"
            if not any(c["task"].capitalize() in q for q in thr):
                thr.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{c['task'].capitalize()}}}}}\\\\")
            thr.append(f"{'$X,Y,Z,ZZ$' if c['readout'] == 'full' else '$X,Z$'} & {c['lam']:g}"
                       f"{'' if c['scored'] else chr(92) + 'footnotemark[1]'} & {pred} & {t(c['S_trained'])} & {ci} & {t(c.get('S_naive_any')) if c['task'] == 'regression' else '--'}\\\\")
    (GEN / "threshold_rows.tex").write_text("\n".join(thr) + "\n")
    say("H2 worst |trained gain - Phi|, S >= 1e3, scored cells", f"{F3['H2']['worst']:.4f}")
    say("H3 raw-variance threshold too early by", [f"{h['factor']:.1f} (lambda {h['lam']})" for h in F3["H3"]])
    say("H4 worst accuracy error", f"{F3['H4']['worst_accuracy_error']:.4f}")
    say("criteria tau = 3: L, H1, H2, H4", [F3["L"]["passed"], F3["H1"]["passed"], F3["H2"]["passed"], F3["H4"]["passed"]])
    say("criteria tau = 1: L, H1, H2, H4", [F1["L"]["passed"], F1["H1"]["passed"], F1["H2"]["passed"], F1["H4"]["passed"]])
    say("tau = 1: largest trained regression gain, readout full, any lambda and S", f"{max(max(c['gain']) for c in F1['cells'] if c['task'] == 'regression' and c['readout'] == 'full'):.4f}")
    W = F3["W"]
    say("W: comparisons, met", f"{len(W)}, {sum(w['worth'] for w in W)}")
    for key in ("r2", "acc"):
        for ro in ("full", "xz"):
            w = [x for x in W if x["score"] == key and x["readout"] == ro]
            say(f"W {key} {ro}: best field minus best alternative, by copies", [(f"{x['copies']:.0e}", f"{x['difference']:+.4f}", x["best_alternative"], x["best_lam"]) for x in w])
            say(f"W {key} {ro}: best field minus same readout without field", f"{min(x['best'] - x['same_readout'] for x in w):+.3f} to {max(x['best'] - x['same_readout'] for x in w):+.3f}")
    say("W largest advantage of symmetry breaking", f"R^2 {max(x['difference'] for x in W if x['score'] == 'r2'):+.4f}, accuracy {max(x['difference'] for x in W if x['score'] == 'acc'):+.4f}")
    wr = [x for x in W if x["score"] == "r2" and x["readout"] == "full" and x["S"] in (1e2, 1e3, 1e4, 1e5)]
    rows = [("No field", [x["same_readout"] for x in wr]), ("Best field ($\\lambda=1$)", [x["best"] for x in wr]),
            ("No field, asymmetric encoding", [x["all_alternatives"]["asym"] for x in wr]),
            ("No field, $XX$, $YY$ added", [x["all_alternatives"]["ext"] for x in wr])]
    (GEN / "worth_rows.tex").write_text("\n".join(lab + " & " + " & ".join(f"{v:.3f}" for v in vals) + "\\\\" for lab, vals in rows) + "\n")
    say("worth table: best lambda in every column", sorted({x["best_lam"] for x in wr}))
    for lab, vals in rows:
        say("worth table " + lab, [f"{v:.3f}" for v in vals])
    say("classical ridge on polynomials of the data: R^2, accuracy", {k: (round(v["r2"], 3), round(v["acc"], 3)) for k, v in F3["classical"].items()})
    PH = load(ADD / "posthoc_combination.json")
    get = lambda enc, lam, ro: [r["capacity"] for r in PH if r["encoding"] == enc and r["lam"] == lam and r["readout"] == ro][0]
    base = get("orbit", 0.0, "ext")
    for lam in (0.03, 0.1, 0.3, 1.0):
        say(f"post hoc, population: field lambda = {lam} added on top of the XX, YY readout, S = 1e2 .. 1e6", [f"{a - b:+.3f}" for a, b in zip(get("orbit", lam, "ext"), base)])
    ck = load(ADD / "check_fmap.json")
    say("code checks of the feature map", {k: f"{v:.1e}" for k, v in ck.items() if not isinstance(v, list)})
    say("first-order predictor against directly evaluated U, lambda <= 0.03 (largest absolute difference)",
        f"{max(abs(r['phi'] - r['U']) for r in ck['predictor_rows'] if r['lam'] <= 0.03):.1e}")
    sd = load(ADD / "check_seed_spread.json")
    say("exact capacity on the inputs of each seed against the trained gain (largest absolute difference)", f"{max(abs(r['trained'] - r['exact_test']) for r in sd):.4f}")
    fs = load(ADD / "feasibility_spectrum.json")
    say("largest eigenvalue of Sigma, readout full, tau = 1 and tau = 3", [f"{[r['sigma'][0] for r in fs if r['tau'] == t and r['readout'] == 'full'][0]:.2g}" for t in (1.0, 3.0)])

    # ------------------------------------------------------------------------------------------------
    head("Exploratory additions 1 and 3: layouts and optimal odd observables; additions/results/summary_layouts_odd.json, check_odd.json")
    S_ = load(ADD / "summary_layouts_odd.json")
    L = S_["layouts"]
    say("Spearman correlation of a_max and sigma_max over admitted layouts", {k: (round(v["rho"], 2), v["layouts"]) for k, v in S_["spearman"].items()})
    say("layouts not admitted", [(q["N"], q["layout"], f"{q['esp']:.1e}") for q in L if not q["admitted"]])
    adm = [q for q in L if q["admitted"]]
    drv = lambda q: 0 in q["layout"]
    ext = lambda q: len(q["layout"]) >= q["N"] - 1 and drv(q)
    g1, g2 = [q for q in adm if not drv(q)], [q for q in adm if drv(q) and not ext(q)]
    g3 = [q for q in adm if ext(q)]
    say("field sites not driven: layouts, price of the cheapest direction at lambda = 0.01", f"{len(g1)}, {min(q['price_lam001'] for q in g1):.3g} to {max(q['price_lam001'] for q in g1):.3g}")
    say("field sites driven (without the two extreme kinds): layouts, price", f"{len(g2)}, {min(q['price_lam001'] for q in g2):.3g} to {max(q['price_lam001'] for q in g2):.3g}")
    say("extreme layouts (all sites, or all but the centre): price", [(q["N"], q["layout"], f"{q['price_lam001']:.3g}") for q in g3])
    say("a_max / sigma_max, first group", f"{min(q['ratio'] for q in g1):.3g} to {max(q['ratio'] for q in g1):.3g}")
    say("a_max / sigma_max, second group", f"{min(q['ratio'] for q in g2):.3g} to {max(q['ratio'] for q in g2):.3g}")
    say("a_max / sigma_max, extreme layouts", [f"{q['ratio']:.3g}" for q in g3])
    say("price ratio between the groups (sigma)", f"{min(q['price_lam001'] for q in g2) / max(q['price_lam001'] for q in g1):.3g} to {max(q['price_lam001'] for q in g2) / min(q['price_lam001'] for q in g1):.3g}")
    say("price ratio between the groups (raw variance)", f"{min(q['raw_price_lam001'] for q in g2) / max(q['raw_price_lam001'] for q in g1):.3g} to {max(q['raw_price_lam001'] for q in g2) / min(q['raw_price_lam001'] for q in g1):.3g}")
    say("directions below 1e6 shots at lambda = 0.03: first group, second group and extreme", [sorted({v for q in g for v in q["directions_below_1e6_lam003_S1e8"]}) for g in (g1, g2 + g3)])
    say("seed ratio of sigma_max, admitted layouts (largest)", f"{max(q['seed_ratio'] for q in adm):.3g}")
    say("formula against directly computed U at lambda = 0.01, admitted layouts without full driving (largest relative error)",
        f"{max(q['formula_worst_rel_error'] for q in adm if len(q['layout']) < q['N']):.1e}; full driving: {max(q['formula_worst_rel_error'] for q in adm if len(q['layout']) == q['N']):.2g}")
    O = S_["odd"]
    say("criterion of addition 3", S_["criterion_3"])
    low = [r for r in O if r["n_s1"] <= 1]
    for lay in ([1, 3], [0, 2, 4]):
        q = [r for r in low if r["layout"] == lay]
        say(f"inputs {lay}: median capacity over bound for n s_1 <= 1, optimal odd observable", f"{min(r['optimal'][1] for r in q):.2f} to {max(r['optimal'][1] for r in q):.2f}")
        say(f"inputs {lay}: same, X Y Z ZZ readout", f"{min(r['product'][1] for r in q):.4f} to {max(r['product'][1] for r in q):.4f}")
        q = [r for r in O if r["layout"] == lay and r["lam"] == 0.01 and r["n"] == 3e3]
        say(f"inputs {lay}, n = 3e3, lambda = 0.01 (two folds): U of one residual odd observable with n/2 copies over U of the Pauli readout", [f"{r['U_residual_1'] / r['U_product']:.3g}" for r in q])
        say(f"inputs {lay}: n chi_o^2 over U of the Pauli readout; factor from overlap; factor from one observable; remainder",
            [(f"{r['factor_all']:.3g}", f"{r['factor_overlap']:.2f}", f"{r['factor_one_observable']:.2f}", f"{r['factor_all'] / r['factor_overlap'] / r['factor_one_observable']:.3g}") for r in q])
        say(f"inputs {lay}: median U of 200 random product bases over U of the Pauli bases", [f"{r['random_U'][1] / r['U_product']:.2f}" for r in q])
        for lam in (0.01, 0.03):
            q = [r for r in O if r["layout"] == lay and r["lam"] == lam and r["fold"] == 0]
            say(f"inputs {lay}, lambda = {lam}: total capacity, Pauli readout and with one residual odd observable on half of the copies, by n",
                [(f"{r['n']:.0e}", f"{r['total_product']:.2f}", f"{r['total_residual_1']:.2f}") for r in q])
    say("largest optimal-observable capacity over the bound evaluated on the same data", f"{max(r['optimal_over_rigorous_bound_max'] for r in O):.3f}")
    say("code checks of addition 3", {k: f"{v:.3g}" for k, v in load(ADD / "check_odd.json").items()})


def audit_block():
    """Numbers quoted from the independent audit report (carried over, not recomputed here)."""
    print("\n== audit findings quoted in the paper (carried over from the audit report, not recomputed) ==")
    for line in [
        "CIRC (0,2,5,7) H2 total: 256-bit predictor error in the two failing cells 5.3e-6, 5.1e-6; no failing cell in 66",
        "CIRC (0,2,5,7) H1 total: 60 of 66 cells scored (skip U <= 1e-9 in score.py); by the registration text 1 more cell fails, 1.10 %",
        "cells with lambda = 0.003 = difference step: 39 of 99 per system, 26 of 66 in generality systems; effective 60 and 40",
        "worst H1/H2 error at lambda = 0.003: 3e-7 to 7e-5; at lambda = 0.03: 2e-4 to 3.6e-3",
        "E4a replication (N = 7, sequence 1, other shot draws): 0.89 of tolerance at lambda = 0.01, S = 1e5",
        "E4b population gains 0.0016 to 0.017",
        "C11 not admitted: P4 total 5 of 6 worst 75 %, degree 2 4 of 6 worst 69 %; C9 passes every row",
        "additions: trained thresholds early by 10 to 24 % in scored cells; bootstrap resamples 5 seeds",
        "registration/run margins 44 s and 3 s (local clock)",
        "TFIM zero-field rank 4",
    ]:
        print("  " + line)


if __name__ == "__main__":
    main()
    audit_block()
