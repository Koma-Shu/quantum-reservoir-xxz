"""Cause of the failing H2-total cells of the circuit with inputs (0,2,5,7): tables from the 256-bit recomputation."""
import json, sys
import numpy as np
import audit_lib as al

ext, cache = sys.argv[1:3]
ex = json.load(open(f"{ext}/exact_circ_0257.json"))
stored = {(c["seed"], c["lam"], c["S"]): c["total"] for c in ex["cells"]}
SMALL = (0.003, 0.01, 0.03)
h1 = lambda P, U: abs(P - U) / U
h2 = lambda P, g, phi: abs(P - g) / max(abs(g), 0.05 * phi)
out = {}
print("A. N = 8, inputs (0,2,5,7): registered step h = 0.003, cells with S >= 100, lambda <= 0.03")
rows = dict(a=[], b=[], c=[])
for seed in (0, 1):
    mp = json.load(open(f"out/mp_circ0257_s{seed}_h0.003.json"))
    dbl = al.System(cache, 8, (0, 2, 5, 7), seed, "opposite", "brickwork").cells([0.003, 0.01, 0.03, 0.1])
    for c in mp["cells"]:
        if c["lam"] not in SMALL or c["S"] < 99.9:
            continue
        t = stored[(seed, c["lam"], c["S"])]
        d = dbl[(1, c["lam"], c["S"])]["total"]
        assert abs(t["U"] - c["U"]) <= 1e-12 * abs(c["U"]) + 1e-25 and abs(t["g"] - c["g"]) <= 1e-12 * abs(c["g"]) + 1e-25
        rows["a"].append((seed, c["lam"], c["S"], c["U"], h1(t["Phi"], c["U"]), h2(t["Psi"], c["g"], t["Phi"])))      # stored double predictor
        rows["b"].append((seed, c["lam"], c["S"], c["U"], h1(c["Phi"], c["U"]), h2(c["Psi"], c["g"], c["Phi"])))      # 256-bit predictor
        rows["c"].append((seed, c["lam"], c["S"], c["U"], h1(d["Phi"], c["U"]), h2(d["Psi"], c["g"], d["Phi"])))      # second double implementation
for k, name in (("a", "exact 256 bit, predictor = stored double values of the study"),
                ("c", "exact 256 bit, predictor = independent double implementation (Schur complement, unwhitened)"),
                ("b", "exact 256 bit, predictor 256 bit")):
    r = rows[k]
    e1 = [x[4] for x in r]; e2 = [x[5] for x in r]
    e1f = [x[4] for x in r if x[3] > 1e-9]
    out[k] = dict(H1_all=dict(n=len(e1), fail=sum(x > 0.01 for x in e1), worst=max(e1)),
                  H1_floor=dict(n=len(e1f), fail=sum(x > 0.01 for x in e1f), worst=max(e1f)),
                  H2=dict(n=len(e2), fail=sum(x > 0.01 for x in e2), worst=max(e2)))
    print(f"  {name}\n     H1 total, all cells: {json.dumps(out[k]["H1_all"], default=float)}\n     H1 total, cells with U > 1e-9 only: {json.dumps(out[k]["H1_floor"], default=float)}\n     H2 total: {json.dumps(out[k]["H2"], default=float)}")
print("\n  cells with H1 or H2 error above 0.5% for the stored double predictor:")
print("   seed lam    S          U          | stored double: H1 err, H2 err | 2nd double impl.: H1, H2 | 256 bit: H1, H2")
for a, b, c in zip(rows["a"], rows["b"], rows["c"]):
    if max(a[4], a[5]) > 0.005:
        print(f"   {a[0]}    {a[1]:<6g} {a[2]:<10.4g} {a[3]:.4e} | {a[4]:.3e} {a[5]:.3e} | {c[4]:.3e} {c[5]:.3e} | {b[4]:.3e} {b[5]:.3e}")
print("\n  growth of the double-precision error with S at lambda = 0.003, seed 1 (H2 error; stored double | 256 bit):")
for a, b in zip(rows["a"], rows["b"]):
    if a[0] == 1 and a[1] == 0.003:
        print(f"   S {a[2]:<10.4g} {a[5]:.3e} | {b[5]:.3e}")

print("\nB. Dependence on the derivative step h (256-bit predictor and exact side)")
print("  N = 8, seed 1, -h taken as the mirror image of +h (check at h = 0.003: identical to the cached -h run to the digits shown)")
for hs in ("0.003", "0.01", "0.03"):
    mp = json.load(open(f"out/mp_circ0257_s1_h{hs}_mirror.json"))
    for lam in SMALL:
        cc = [c for c in mp["cells"] if c["lam"] == lam and c["S"] >= 99.9]
        if cc:
            e1 = max(h1(c["Phi"], c["U"]) for c in cc); e2 = max(h2(c["Psi"], c["g"], c["Phi"]) for c in cc)
            last = max(cc, key=lambda c: c["S"])
            print(f"   h {hs:<6} lambda {lam:<6g} worst H1 {e1:.3e}  worst H2 {e2:.3e}   at largest S = {last['S']:.4g}: H1 {h1(last['Phi'], last['U']):.3e} H2 {h2(last['Psi'], last['g'], last['Phi']):.3e}")
            out[f"N8_h{hs}_lam{lam}"] = dict(H1=e1, H2=e2)
a = json.load(open("out/mp_circ0257_s1_h0.003_mirror.json"))["cells"]; b = [c for c in json.load(open("out/mp_circ0257_s1_h0.003.json"))["cells"] if c["lam"] == 0.003]
print("   mirror check, largest relative difference of Psi:", max(abs(x["Psi"] - y["Psi"]) / abs(y["Psi"]) for x, y in zip(a, b)))
print("  N = 6 debug size, inputs (0,2,3,5), seed 0, independent simulation, three steps")
for hs in ("0.001", "0.003", "0.01"):
    mp = json.load(open(f"out/mp_n6_h{hs}.json"))
    dbl = al.System("out/sim6", 6, (0, 2, 3, 5), 0, "opposite", "brickwork", h=float(hs)).cells([0.003, 0.01, 0.03])
    for lam in SMALL:
        cc = [c for c in mp["cells"] if c["lam"] == lam and c["S"] >= 99.9]
        e1 = max(h1(c["Phi"], c["U"]) for c in cc); e2 = max(h2(c["Psi"], c["g"], c["Phi"]) for c in cc)
        d1 = max(h1(dbl[(1, c["lam"], c["S"])]["total"]["Phi"], c["U"]) for c in cc)
        d2 = max(h2(dbl[(1, c["lam"], c["S"])]["total"]["Psi"], c["g"], dbl[(1, c["lam"], c["S"])]["total"]["Phi"]) for c in cc)
        print(f"   h {hs:<6} lambda {lam:<6g} 256 bit: worst H1 {e1:.3e} worst H2 {e2:.3e} | double predictor against 256-bit exact: worst H1 {d1:.3e} worst H2 {d2:.3e}   smallest U {min(c['U'] for c in cc):.2e}")
        out[f"N6_h{hs}_lam{lam}"] = dict(H1=e1, H2=e2, H1_double=d1, H2_double=d2)
json.dump(out, open("out/circuit_cause.json", "w"), indent=1, default=float)
