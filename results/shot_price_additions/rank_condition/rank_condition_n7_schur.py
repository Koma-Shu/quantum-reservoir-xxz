"""Follow-up made after rank_condition_n7.py failed for (0,2,4,6): there t_max lambda^2 exceeds p_min, so sorted eigenvalues no longer
identify the new directions. Here the kernel of the zero-field mean state is fixed and the Schur complement
S = M_kk - M_ks M_ss^-1 M_sk (new weight, order lambda^2 under (R)) is followed instead. M = even mean state at lambda."""
import sys, json, numpy as np
from pathlib import Path
exec(Path(__file__).with_name("check_rank_condition.py").read_text().split("for inputs in [(1, 3)")[0])
N, inputs, seed = 7, tuple(int(c) for c in sys.argv[1].split(",")), int(sys.argv[2])
W = mirror(N); p, V = np.linalg.eigh(run(N, inputs, 0.0, seed=seed)); k = int((p < 1e-10 * p[-1]).sum()); K, Q = V[:, :k], V[:, k:]
out = dict(inputs=inputs, seed=seed, kernel=k, p_min=float(p[k])); ref = None
for lam in (3e-4, 1e-3, 3e-3, 1e-2, 3e-2):
    r = run(N, inputs, lam, seed=seed); M = (r + W @ r @ W) / 2
    ks = K.conj().T @ M @ Q; S = (K.conj().T @ M @ K - ks @ np.linalg.solve(Q.conj().T @ M @ Q, ks.conj().T)) / lam ** 2
    e = np.linalg.eigvalsh((S + S.conj().T) / 2)[::-1]
    out[f"{lam:g}"] = dict(trace=float(e.sum()), top=[float(f"{x:.4g}") for x in e[[0, 5, 10, 20, 25, 30, 31, 40]]], above_1em9=int((e > 1e-9).sum()), t_max_lam2_over_pmin=float(e[0] * lam ** 2 / p[k]))
print(json.dumps(out, indent=0))
