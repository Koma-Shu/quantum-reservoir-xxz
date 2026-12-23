"""Exploratory check of the rank condition (R) at N = 7 (one layout and input sequence per call).
Criterion fixed before the run: every new eigenvalue of the even mean state scales as lambda^2 within 5 % between 1e-3 and 1e-2.
Usage: python rank_condition_n7.py 1,3,5 0"""
import sys, re, json, numpy as np
from pathlib import Path
src = Path(__file__).with_name("check_rank_condition.py").read_text().split("for inputs in [(1, 3)")[0]
exec(src)
N, inputs, seed = 7, tuple(int(c) for c in sys.argv[1].split(",")), int(sys.argv[2])
W = mirror(N); lams = [1e-3, 3e-3, 1e-2, 3e-2]
r0 = run(N, inputs, 0.0, seed=seed); p0 = np.linalg.eigvalsh(r0); k = int((p0 < 1e-10 * p0[-1]).sum())
new = {}
for lam in lams:
    r = run(N, inputs, lam, seed=seed); new[lam] = np.linalg.eigvalsh((r + W @ r @ W) / 2)[:k] / lam ** 2
a, b = new[1e-3], new[1e-2]; nz = a > 1e-6 * a.max()
res = dict(inputs=inputs, seed=seed, rank0=128 - k, kernel=k, p_min=float(p0[k]), gap_below=float(abs(p0[:k]).max()), new_directions=int(nz.sum()),
           t_min=float(a[nz].min()), t_max=float(a.max()), worst_ratio_dev_1e3_1e2=float(np.abs(b[nz] / a[nz] - 1).max()), within5=int((np.abs(b[nz] / a[nz] - 1) < .05).sum()),
           worst_ratio_dev_1e3_3e3=float(np.abs(new[3e-3][nz] / a[nz] - 1).max()), largest_zero=float(np.abs(a[~nz]).max()) if (~nz).any() else 0.0)
print(json.dumps(res))
