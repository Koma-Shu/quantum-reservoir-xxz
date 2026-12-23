"""Compare the independent density-matrix simulation with the cached features and covariances.

Usage: python physics_check.py CACHE model N layout seed lam nsteps [sample]
nsteps = number of retained time steps to simulate (after the washout of 300); the covariance is compared
only if nsteps = 4000 (the cache stores its history average).  With "sample", the shot covariance is also
estimated from multinomial draws.
"""
import sys, time, json
import numpy as np
import dm_sim as dm

cache, model, N, lay, seed, lam, nsteps = sys.argv[1:8]
N, seed, lam, nsteps = int(N), int(seed), float(lam), int(nsteps)
layout = [int(s) for s in lay.split("-")]
W = 300
u = dm.input_sequence(seed, 4000 + W)[:W + nsteps]
t0 = time.time()
res = dm.Reservoir(dm.step_unitary(model, N, lam), N, layout)
F, V, P, _ = res.run(u, W, keep_p="sample" in sys.argv)
tag = f"N{N}_{lay}_s{seed}_T4000_f0" + ("" if model == "xxz" else f"_{model}")
z = np.load(f"{cache}/{tag}_" + ("zero" if lam == 0 else f"opposite_{lam:+g}") + ".npz")
out = dict(system=f"{model} N={N} inputs {lay} seed {seed} lambda {lam}", steps=nsteps, seconds=round(time.time() - t0, 1),
           max_abs_feature_difference=float(np.abs(F - z["F"][:nsteps]).max()),
           feature_rms=float(np.sqrt(np.mean(z["F"][:nsteps] ** 2))))
if nsteps == 4000:
    out["max_abs_covariance_difference"] = float(np.abs(V - z["V"]).max())
    out["covariance_scale"] = float(np.abs(z["V"]).max())
if "sample" in sys.argv:
    # shot covariance by sampling: S shots per setting per history, unbiased sample covariance per history,
    # averaged over histories; compared with the cached analytic average.
    rng = np.random.default_rng(12345)
    S = 400
    nf = 4 * N - 1
    Vs = np.zeros((nf, nf)); Vs2 = np.zeros((nf, nf))
    sl = [slice(0, N), slice(N, 2 * N), slice(2 * N, nf)]
    for k in range(3):
        tab = res.tabs[k]
        for t in range(len(P)):
            n = rng.multinomial(S, P[t, k])
            m = n @ tab / S
            c = ((tab * n[:, None]).T @ tab / S - np.outer(m, m)) * S / (S - 1)
            Vs[sl[k], sl[k]] += c; Vs2[sl[k], sl[k]] += c ** 2
    Vs /= len(P); Vs2 /= len(P)
    se = np.sqrt(np.clip(Vs2 - Vs ** 2, 0, None) / len(P))
    Vref = z["V"] if nsteps == 4000 else V
    mask = np.zeros((nf, nf), bool)
    for s in sl:
        mask[s, s] = True
    zsc = (Vs - Vref)[mask] / np.where(se[mask] > 0, se[mask], np.inf)
    out["sampling"] = dict(shots_per_setting_per_history=S, histories=len(P), entries=int(mask.sum()),
                           max_abs_difference=float(np.abs(Vs - Vref)[mask].max()),
                           rms_z=float(np.sqrt(np.mean(zsc ** 2))), max_abs_z=float(np.abs(zsc).max()),
                           # estimator means of different settings are independent: cross blocks must vanish
                           cached_cross_setting_block_max=float(np.abs(z["V"][~mask]).max()))
    # variance of the S-shot estimator of one feature against V/S, over histories: mean over t of (xhat - f)^2 * S
    k = 2; tab = res.tabs[k]
    d2 = np.zeros(tab.shape[1])
    for t in range(len(P)):
        n = rng.multinomial(S, P[t, k])
        d2 += (n @ tab / S - F[t, sl[k]]) ** 2 * S
    out["sampling"]["z_block_diag_ratio_estimator_variance_over_V"] = (d2 / len(P) / np.diag(Vref)[sl[k]]).round(3).tolist()
print(json.dumps(out, indent=1))
