"""Does the scatter of the trained gain come from the finite data sample? Exact capacities (no shot sampling, no
training) of the regression target on the training-plus-test inputs of every data seed, full readout, S = 1e5."""
import json
import numpy as np
import feature_map_study as s
import fmap as f

ro, rows = f.Readout(5, "full"), []
for seed in range(5):
    X = np.random.default_rng([seed, 31]).uniform(-1, 1, (32000, 3))
    c = {}
    for part, Z in (("train", X[:16000]), ("test", X[16000:])):
        y = f.standardise(s.targets(Z)[:, 0])
        for l in (0.0, 0.1, 0.3):
            P = f.probabilities(f.evolve(s.ORBIT(Z), l, 5, 3.0), 5)
            F = f.features(P, ro)
            c[part, l] = f.capacity(F, f.noise(P, F, ro), y, 1e5)
    r = [q for q in json.load(open(f"results/fmap_train_tau3_seed{seed}.json"))["rows"] if q["config"] == "full" and q["S"] == 1e5 and q["n_train"] == 16000]
    m = {l: np.mean([q["r2"] for q in r if q["lam"] == l]) for l in (0.0, 0.1, 0.3)}
    for l in (0.1, 0.3):
        rows.append(dict(seed=seed, lam=l, trained=m[l] - m[0.0], exact_test=c["test", l] - c["test", 0.0], exact_train=c["train", l] - c["train", 0.0]))
        print({k: round(v, 4) for k, v in rows[-1].items()})
json.dump(rows, open("results/check_seed_spread.json", "w"), indent=1)
