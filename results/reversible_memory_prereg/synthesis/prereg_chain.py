"""Registered runner for the XX chain with reset (finite dephasing g per step, Z readouts).
Usage: OMP_NUM_THREADS=1 python3 prereg_chain.py OUT.json g L1 [L2 ...]
Uses numerics/memcap.py unchanged (finite_g with smax=1e6, valid for s <= 1e6). Prints MC at s = 1e2..1e6 and stores the spectrum."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "numerics"))
import memcap as m
out, g, Ls = sys.argv[1], float(sys.argv[2]), [int(x) for x in sys.argv[3:]]
rows = []
for L in Ls:
    t0 = time.time(); r = m.finite_g(L, g, smax=1e6)
    s = [1e2, 1e3, 1e4, 1e5, 1e6]; mc = m.mc(r['mu'], s)
    rows.append(dict(L=L, g=g, T=r['T'], T_relax=r['T_relax'], tail=r['tail'], mu=np.asarray(r['mu']).tolist(), s=s, MC=np.asarray(mc).tolist()))
    json.dump(rows, open(out, "w"))
    print(f"g={g} L={L} steps={r['T']} T_relax={r['T_relax']:.1f} MC(1e2..1e6)=" + " ".join(f"{x:.3f}" for x in mc) + f" [{time.time()-t0:.0f}s]", flush=True)
