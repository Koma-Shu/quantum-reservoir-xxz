"""Addition 2: trained linear readouts of a memoryless feature map against the first-order prediction.

python feature_map_study.py predict [tau]      population objects and predictions (data seed 777)
python feature_map_study.py train SEED [tau]   multinomial shots, ridge readout, one data seed
"""
import json
import sys
import numpy as np
from scipy.stats import norm
import fmap as f

N, LAMS, SHOTS = 5, (0.03, 0.1, 0.3, 1.0), (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5)
N_TRAIN, N_TEST, DRAWS, H = (1000, 4000, 16000), 16000, 3, 0.003
RIDGES = np.logspace(-9, 1, 21)
ORBIT = lambda X: X[:, [0, 1, 2, 1, 0]]
ASYM = lambda X: np.hstack([X, np.zeros((len(X), 2))])


def targets(X):
    """Columns: standardised regression target; +-1 label. Moments of the regression target are exact."""
    y = np.sin(np.pi * X[:, 0]) * X[:, 1] + X[:, 2] ** 2 - 1 / 3
    return np.stack([y / np.sqrt(1 / 6 + 4 / 45), np.where(X[:, 0] * X[:, 1] + 0.3 * X[:, 2] > 0, 1.0, -1.0)], axis=1)


def solve(F, y, V, S):
    Fc = f.centre(F)
    return np.linalg.solve(Fc.T @ Fc / len(F) + V / S, Fc.T @ (y - y.mean()) / len(y))


def accuracy(P0, F, V, lab, S, ro):
    """Accuracy of the least-squares readout with Gaussian readout noise; noise taken from P0."""
    w = solve(F, lab, V, S)
    mean = (F - F.mean(axis=0)) @ w + lab.mean()
    sd = np.sqrt(f.readout_variance(P0, f.features(P0, ro), ro, w) / S)
    return float(norm.cdf(lab * mean / np.maximum(sd, 1e-300)).mean())


def predict(tau, T=50000):
    X = np.random.default_rng(777).uniform(-1, 1, (T, 3))
    Y = targets(X)
    y = f.standardise(Y[:, 0])
    lab = Y[:, 1]
    ls = f.standardise(lab)
    out = dict(tau=tau, T=T, rows=[], spectra={}, degree2={})
    P = {l: f.probabilities(f.evolve(ORBIT(X), l, N, tau), N) for l in (0.0, H, -H, *LAMS)}
    leg = lambda u, k: (np.sqrt(3) * u, np.sqrt(5) * (3 * u ** 2 - 1) / 2)[k - 1]
    D2 = {"P2(x1)": leg(X[:, 0], 2), "P2(x2)": leg(X[:, 1], 2), "P2(x3)": leg(X[:, 2], 2),
          "x1x2": leg(X[:, 0], 1) * leg(X[:, 1], 1), "x1x3": leg(X[:, 0], 1) * leg(X[:, 2], 1),
          "x2x3": leg(X[:, 1], 1) * leg(X[:, 2], 1)}
    for kind in ("full", "xz"):
        ro = f.Readout(N, kind)
        F = {l: f.features(p, ro) for l, p in P.items()}
        V = {l: f.noise(P[l], F[l], ro) for l in P}
        F1, V1 = (F[H] - F[-H]) / (2 * H), (V[H] - V[-H]) / (2 * H)
        pr = f.Predictor(F[0.0], F1, V[0.0], V1, ro)
        ev = lambda M: np.linalg.eigvalsh(M)[::-1].tolist()
        out["spectra"][kind] = dict(E=ev(pr.E), A=ev(pr.A), sigma_1e4=ev(pr.sigma(1e4)[0]), sigma_1e8=ev(pr.sigma(1e8)[0]))
        out["degree2"][kind] = {k: dict(C0=pr.base(f.standardise(v), 1e12), phi_lam01_S1e5=pr.phi(f.standardise(v), 0.1, 1e5))
                                for k, v in D2.items()}
        for S in np.unique(np.concatenate([SHOTS, np.logspace(1.5, 8, 131)])):
            b, bl = f.capacity(F[0.0], V[0.0], y, S), f.capacity(F[0.0], V[0.0], ls, S)
            grid = S in SHOTS
            a0 = accuracy(P[0.0], F[0.0], V[0.0], lab, S, ro) if grid or S <= 2e5 else None
            for l in LAMS:
                row = dict(readout=kind, lam=l, S=float(S), base=b, phi=pr.phi(y, l, S), naive=pr.naive(y, l, S),
                           gain=f.capacity(F[l], V[l], y, S) - b, cls_base=bl, cls_phi=pr.phi(ls, l, S),
                           cls_naive=pr.naive(ls, l, S), cls_gain=f.capacity(F[l], V[l], ls, S) - bl)
                if a0 is not None:
                    row["acc_base"] = a0
                    row["acc_first_order"] = accuracy(P[0.0], F[0.0] + l * F1, V[0.0] + l * V1, lab, S, ro)
                    row["acc_exact"] = accuracy(P[l], F[l], V[l], lab, S, ro)
                out["rows"].append(row)
    return out


def ridge_scores(A, Y, n_train, n_test_from):
    """Test R^2 of column 0 and accuracy and R^2 of column 1."""
    def fit(Fa, Ya):
        mu, my = Fa.mean(0), Ya.mean(0)
        w, v = np.linalg.eigh(f.centre(Fa).T @ f.centre(Fa) / len(Fa))
        return mu, my, np.clip(w, 0, None), v, v.T @ (f.centre(Fa).T @ f.centre(Ya) / len(Fa))

    def pred(m, Fb, r):
        return ((Fb - m[0]) @ m[3]) @ (m[4] / (m[2][:, None] + r)) + m[1]

    a = n_train * 3 // 4
    m = fit(A[:a], Y[:a])
    err = np.stack([np.mean((pred(m, A[a:n_train], r) - Y[a:n_train]) ** 2, axis=0) for r in RIDGES])
    m, Yt = fit(A[:n_train], Y[:n_train]), Y[n_test_from:]
    q = np.stack([pred(m, A[n_test_from:], RIDGES[k])[:, j] for j, k in enumerate(np.argmin(err, axis=0))], axis=1)
    r2 = 1 - np.mean((q - Yt) ** 2, axis=0) / Yt.var(axis=0)
    return dict(r2=float(r2[0]), acc=float(np.mean(np.sign(q[:, 1]) == Yt[:, 1])), cls_r2=float(r2[1]))


def polynomial(X, d):
    from itertools import combinations_with_replacement as cw
    return np.stack([np.prod(X[:, list(c)], axis=1) for k in range(1, d + 1) for c in cw(range(3), k)], axis=1)


def train(seed, tau):
    nmax = max(N_TRAIN)
    X = np.random.default_rng([seed, 31]).uniform(-1, 1, (nmax + N_TEST, 3))
    Y = targets(X)
    P = {l: f.probabilities(f.evolve(ORBIT(X), l, N, tau), N) for l in (0.0, *LAMS)}
    Pa = f.probabilities(f.evolve(ASYM(X), 0.0, N, tau), N)
    # name, probabilities, readout, lam, shots per setting relative to S of the readout it is compared with
    conf = [(k, P[l], k, l, 1.0) for k in ("full", "xz") for l in (0.0, *LAMS)]
    conf += [("ext", P[0.0], "ext", 0.0, 1.0), ("asym", Pa, "full", 0.0, 1.0), ("full_at_xz_copies", P[0.0], "full", 0.0, 2 / 3)]
    rows = []
    for i, (name, p, kind, lam, m) in enumerate(conf):
        ro = f.Readout(N, kind)
        for S in SHOTS:
            for d in range(DRAWS):
                s = max(1, round(m * S))
                A = f.sample(p, s, ro, np.random.default_rng([seed, i, int(S), d]))
                for nt in N_TRAIN:
                    rows.append(dict(config=name, lam=lam, S=S, copies=s * len(ro.settings), draw=d, n_train=nt,
                                     **ridge_scores(A, Y, nt, nmax)))
    ref = {f"degree{d}": ridge_scores(polynomial(X, d), Y, nmax, nmax) for d in (1, 2, 3, 5)}
    return dict(tau=tau, seed=seed, rows=rows, classical=ref)


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "predict":
        tau = float(args[0]) if args else 3.0
        json.dump(predict(tau), open(f"results/fmap_predict_tau{tau:g}.json", "w"))
    else:
        tau = float(args[1]) if len(args) > 1 else 3.0
        json.dump(train(int(args[0]), tau), open(f"results/fmap_train_tau{tau:g}_seed{args[0]}.json", "w"))
