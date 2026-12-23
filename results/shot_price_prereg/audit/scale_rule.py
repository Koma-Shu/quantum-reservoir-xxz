"""How often the registered scale sc = max(|g|, 0.05 Phi) replaces |g| in H2/H3, and the plain relative error there."""
import sys, glob, json
import audit_lib as al
jdir = sys.argv[1]
out = {}
for lay, N in (("1-3-5-7", 9), ("0-2-4-6-8", 9), ("1-3-5-7-9", 11), ("0-2-4-6-8-10", 11)):
    n = repl = neg = 0; worst_plain = 0.0; worst_sc = 0.0
    for f in sorted(glob.glob(f"{jdir}/grid_N{N}_{lay}_s*_opposite.json")):
        _, cells = al.json_cells(f)
        for c in cells.values():
            if c["S"] < 99.9 or c["lam"] not in (0.003, 0.01, 0.03):
                continue
            t = c["total"]; n += 1
            neg += t["g"] < 0
            plain = abs(t["Psi"] - t["g"]) / abs(t["g"])
            worst_plain = max(worst_plain, plain)
            worst_sc = max(worst_sc, abs(t["Psi"] - t["g"]) / max(abs(t["g"]), 0.05 * t["Phi"]))
            repl += abs(t["g"]) < 0.05 * t["Phi"]
    out[f"N{N} ({lay})"] = dict(cells=n, scale_replaced=int(repl), negative_gain=int(neg), worst_registered=worst_sc, worst_plain_relative=worst_plain)
    print(f"N{N} ({lay}): H2 total cells {n}, scale replaced in {repl}, g < 0 in {neg}, worst registered {worst_sc:.3e}, worst plain |Psi-g|/|g| {worst_plain:.3e}")
json.dump(out, open("out/scale_rule.json", "w"), indent=1)
