"""Timing probe for the budget of the registered runs.  Simulation only, 200 time steps, zero field.
The features are discarded; nothing but wall-clock seconds is printed or stored."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from qrc_xxz import shot_price as sp

for n, enc in [(9, (1, 3, 5, 7)), (9, (0, 2, 4, 6, 8)), (9, (0, 1, 7, 8)), (11, (1, 3, 5, 7, 9)), (11, (0, 2, 4, 6, 8, 10)), (11, (0, 1, 2, 8, 9, 10))]:
    u = np.random.default_rng(123).uniform(-1, 1, 260)
    r = sp.ShotReservoir(n_sites=n, Delta=0.5, tau=1.0, theta=1.0, encoded_sites=enc, fields=np.zeros(n))
    t0 = time.time(); r.simulate(u[:60]); t1 = time.time(); r.simulate(u); t2 = time.time()
    per = ((t2 - t1) - (t1 - t0)) / 200
    print(n, enc, f"{per*1000:.1f} ms per step, {per*4000:.0f} s per T=4000 run", flush=True)
