"""Echo-state admission with the independent simulation: trace-norm distance of the states reached from two
initial states (all sites |+i>; a random pure state) on the input sequence of seed 0, zero field, N = 9."""
import sys, json
import numpy as np
import dm_sim as dm
N = 9
u = dm.input_sequence(0, 4300)[:501]
out = {}
for lay in ((1, 3, 5, 7), (0, 1, 7, 8)):
    r = dm.Reservoir(dm.step_unitary("xxz", N, 0.0), N, lay)
    a = r.initial()
    v = np.random.default_rng(5).normal(size=2 ** N) + 1j * np.random.default_rng(6).normal(size=2 ** N)
    v /= np.linalg.norm(v)
    d = a - np.outer(v, v.conj())          # the map is linear: propagate the difference
    res = {}
    for t in range(301):
        d = r.reset(d, u[t]); d = r.U @ d @ r.U.conj().T
        if t in (0, 50, 100, 200, 300):
            res[t] = float(np.abs(np.linalg.eigvalsh((d + d.conj().T) / 2)).sum())
    out[str(lay)] = res
    print(lay, {k: f"{x:.2e}" for k, x in res.items()}, flush=True)
json.dump(out, open("out/esp_check.json", "w"), indent=1)
