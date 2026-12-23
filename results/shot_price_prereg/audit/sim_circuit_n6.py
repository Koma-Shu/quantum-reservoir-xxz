"""Debug-size circuit (N = 6, inputs 0,2,3,5, seed 0) with the independent simulator, for several derivative steps."""
import sys, numpy as np, dm_sim as dm
out = sys.argv[1]
u = dm.input_sequence(0, 4300)
for lam in (0.0, 0.001, -0.001, 0.003, -0.003, 0.01, -0.01, 0.03, -0.03):
    r = dm.Reservoir(dm.step_unitary("brickwork", 6, lam), 6, [0, 2, 3, 5])
    F, V, _, _ = r.run(u, 300, keep_p=False)
    name = "zero" if lam == 0 else f"opposite_{lam:+g}"
    np.savez(f"{out}/N6_0-2-3-5_s0_T4000_f0_brickwork_{name}.npz", F=F, V=V)
    print(name, F.shape, flush=True)
