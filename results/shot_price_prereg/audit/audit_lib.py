"""Independent scorer for the registered shot-price study.

Written from the text of PREREGISTRATION.md (Sections 2, 3, 5).  It reads only the cached feature
arrays F (T x p) and history-averaged single-shot covariances V (p x p); it does not import the
package, the study script or score.py.

Definitions used (registration, Section 2):
  C_tot(lam, S) = tr[(G + V/S)^-1 G],     G = covariance of the features over the T histories
  C_y(lam, S)   = c^T (G + V/S)^-1 c,     c = Cov(f, y); degree 2: 36 products of normalised Legendre
                  polynomials of total degree 2 at delays 1..8, cross-fitted over 10 contiguous blocks
  g   = C(lam, S) - C(0, S)
  U   = C(all features, lam, S) - C(mirror-even block, lam, S)
  Phi = U evaluated on the first-order model: even features of zero field, odd features lam * dF/dlam,
        noise blocks V0_ee, V0_oo and cross block lam * dV_eo/dlam
  Psi = Phi + lam^2 kappa(S), kappa = second-order coefficient of the even-block capacity
  naive = sum_k x a_k / (1 + x a_k), a_k eigenvalues of the whitened covariance of the odd response
All derivatives: central differences at lam = +-0.003.
"""
import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

H = 0.003
X_GRID = (0.1, 1.0, 10.0, 1e2, 1e3, 1e4)
S_GRID = tuple(10.0 ** k for k in range(2, 9))


# ----------------------------------------------------------------------------------------------
def input_sequence(seed, n):
    return np.random.default_rng([seed, 20261222]).uniform(-1, 1, n)


def degree2_targets(u, washout, T, norm="sample"):
    """36 products of normalised Legendre polynomials of total degree 2 at delays 1..8."""
    t = np.arange(washout, washout + T)
    cols = []
    for i, j in combinations_with_replacement(range(1, 9), 2):
        if i == j:
            y = np.sqrt(5.0) * (3 * u[t - i] ** 2 - 1) / 2
        else:
            y = 3.0 * u[t - i] * u[t - j]
        cols.append(y)
    Y = np.stack(cols, axis=1)
    Y = Y - Y.mean(axis=0)
    if norm == "sample":
        Y = Y / Y.std(axis=0)
    return Y


def mirror_basis(N):
    """Orthonormal even and odd combinations of the features x(N), y(N), z(N), zz(N-1) under site reflection."""
    p = 4 * N - 1
    img = [b * N + (N - 1 - i) for b in range(3) for i in range(N)] + [3 * N + (N - 2 - i) for i in range(N - 1)]
    ev, od = [], []
    for i in range(p):
        j = img[i]
        if j == i:
            v = np.zeros(p); v[i] = 1; ev.append(v)
        elif j > i:
            v = np.zeros(p); v[i] = v[j] = np.sqrt(0.5); ev.append(v)
            w = np.zeros(p); w[i] = np.sqrt(0.5); w[j] = -np.sqrt(0.5); od.append(w)
    return np.array(ev).T, np.array(od).T


def cov(A, B=None):
    A = A - A.mean(axis=0)
    B = A if B is None else B - B.mean(axis=0)
    return A.T @ B / len(A)


def block_cov(F, Y, K=10):
    Fc, Yc = F - F.mean(axis=0), Y - Y.mean(axis=0)
    m = len(F) // K
    return np.stack([Fc[k * m:(k + 1) * m].T @ Yc[k * m:(k + 1) * m] / m for k in range(K)])


def crossfit(M, cb, cb2=None):
    """Mean over pairs of distinct blocks j != k of sum_y c_j^T M c'_k."""
    cb2 = cb if cb2 is None else cb2
    K = len(cb)
    s, s2 = cb.sum(axis=0), cb2.sum(axis=0)
    tot = np.sum(s * (M @ s2))
    diag = sum(np.sum(cb[k] * (M @ cb2[k])) for k in range(K))
    return (tot - diag) / (K * (K - 1))


def cap_total(G, V, S):
    return np.trace(np.linalg.solve(G + V / S, G))


def inv_sym(A):
    M = np.linalg.inv(A)
    return (M + M.T) / 2


# ----------------------------------------------------------------------------------------------
class System:
    """One layout, seed and field kind."""

    def __init__(self, cache, N, layout, seed, kind, model="", T=4000, washout=300, norm="sample", h=H):
        self.N, self.kind, self.seed = N, kind, seed
        self.tag = f"N{N}_{'-'.join(map(str, layout))}_s{seed}_T{T}_f0" + (f"_{model}" if model else "")
        self.cache = Path(cache)
        u = input_sequence(seed, T + washout)
        self.Y = degree2_targets(u, washout, T, norm)
        self.Qe, self.Qo = mirror_basis(N)
        self.F0, self.V0 = self.load(0.0)
        Fp, Vp = self.load(h)
        Fm, Vm = self.load(-h)
        self.F1, self.V1 = (Fp - Fm) / (2 * h), (Vp - Vm) / (2 * h)
        self.F2, self.V2 = (Fp + Fm - 2 * self.F0) / h ** 2, (Vp + Vm - 2 * self.V0) / h ** 2
        self._zero = {}

    def load(self, lam):
        name = "zero" if lam == 0 else f"{self.kind}_{lam:+g}"
        z = np.load(self.cache / f"{self.tag}_{name}.npz")
        return z["F"], z["V"]

    # exact side ------------------------------------------------------------------------------
    def exact_caps(self, F, V, S):
        """(C_tot, C_tot even block, C_d2, C_d2 even block)."""
        Qe = self.Qe
        G = cov(F)
        cb = block_cov(F, self.Y)
        Fe = F @ Qe
        Ge, Ve, ce = cov(Fe), Qe.T @ V @ Qe, block_cov(Fe, self.Y)
        return (cap_total(G, V, S), cap_total(Ge, Ve, S),
                crossfit(inv_sym(G + V / S), cb), crossfit(inv_sym(Ge + Ve / S), ce))

    def zero_caps(self, S):
        if S not in self._zero:
            self._zero[S] = self.exact_caps(self.F0, self.V0, S)
        return self._zero[S]

    # predictors ------------------------------------------------------------------------------
    def first_order(self, lam, S, noise_cross=True):
        """Phi (total, degree 2): unlocking term of the first-order model, by the Schur complement."""
        Qe, Qo = self.Qe, self.Qo
        e = (self.F0 - self.F0.mean(0)) @ Qe
        o = lam * (self.F1 - self.F1.mean(0)) @ Qo
        Gee, Geo, Goo = e.T @ e / len(e), e.T @ o / len(e), o.T @ o / len(e)
        Vee, Voo = Qe.T @ self.V0 @ Qe, Qo.T @ self.V0 @ Qo
        Veo = lam * Qe.T @ self.V1 @ Qo if noise_cross else 0.0
        Mee, Meo, Moo = Gee + Vee / S, Geo + Veo / S, Goo + Voo / S
        X = np.linalg.solve(Mee, Meo)                       # Mee^-1 Meo
        Sc = Moo - Meo.T @ X
        R = np.hstack([-X.T, np.eye(Qo.shape[1])])          # acts on (even, odd)
        Gfull = np.block([[Gee, Geo], [Geo.T, Goo]])
        tot = np.trace(np.linalg.solve(Sc, R @ Gfull @ R.T))
        cb = block_cov(np.hstack([e, o]), self.Y)
        rc = np.einsum("ij,kjy->kiy", R, cb)
        d2 = crossfit(inv_sym(Sc), rc)
        return tot, d2

    def kappa(self, S):
        """Second-order coefficient of the even-block capacity C_e(lam) = C_e(0) + lam k1 + lam^2 kappa."""
        Qe = self.Qe
        f0, f1, f2 = ((X - X.mean(0)) @ Qe for X in (self.F0, self.F1, self.F2 / 2))
        T = len(f0)
        G = [f0.T @ f0 / T, (f0.T @ f1 + f1.T @ f0) / T, (f1.T @ f1 + f0.T @ f2 + f2.T @ f0) / T]
        V = [Qe.T @ self.V0 @ Qe, Qe.T @ self.V1 @ Qe, Qe.T @ self.V2 @ Qe / 2]
        M = [g + v / S for g, v in zip(G, V)]
        K0 = inv_sym(M[0])
        K1 = -K0 @ M[1] @ K0                                 # series of (M0 + lam M1 + lam^2 M2)^-1
        K2 = -K0 @ (M[1] @ K1 + M[2] @ K0)
        Ks = [K0, K1, K2]
        tot = sum(np.trace(Ks[i] @ G[2 - i]) for i in range(3))
        c = [block_cov(f, self.Y) for f in (f0, f1, f2)]
        d2 = sum(crossfit(Ks[i], c[j], c[k]) for i in range(3) for j in range(3) for k in range(3) if i + j + k == 2)
        return tot, d2

    def naive(self, lam, S):
        Qo = self.Qo
        A = cov(self.F1 @ Qo)
        L = np.linalg.cholesky(Qo.T @ self.V0 @ Qo)
        a = np.linalg.eigvalsh(np.linalg.solve(L, np.linalg.solve(L, A).T))
        x = S * lam ** 2
        return float(np.sum(x * a / (1 + x * a)))

    # all cells -------------------------------------------------------------------------------
    def cells(self, lams):
        out = {}
        for lam in lams:
            F, V = self.load(lam)
            al = abs(lam)
            Ss = list(S_GRID) + [x / al ** 2 for x in X_GRID if x / al ** 2 >= 1]
            for S in Ss:
                key = (int(np.sign(lam)), round(al, 9), float(f"{S:.6g}"))
                if key in out:
                    continue                                  # cells of both grids are counted once
                C, Ce, D, De = self.exact_caps(F, V, S)
                C0, _, D0, _ = self.zero_caps(S)
                phi = self.first_order(lam, S)
                phi0 = self.first_order(lam, S, noise_cross=False)
                kap = self.kappa(S)
                out[key] = dict(lam=al, sign=key[0], S=key[2], S_raw=S, x=S * lam ** 2,
                                total=dict(g=C - C0, U=C - Ce, Phi=phi[0], Psi=phi[0] + lam ** 2 * kap[0], Phi0=phi0[0],
                                           naive=self.naive(lam, S), C0=C0),
                                d2=dict(g=D - D0, U=D - De, Phi=phi[1], Psi=phi[1] + lam ** 2 * kap[1], Phi0=phi0[1], C0=D0))
        return out

    def ranks(self, lam=0.1):
        ev = np.linalg.eigvalsh(cov(self.F0))
        sv0 = np.linalg.svd(self.F0 - self.F0.mean(0), compute_uv=False)
        r = dict(rank0_eig=int(np.sum(ev > 1e-12 * ev.max())), rank0_sv12=int(np.sum(sv0 > 1e-12 * sv0[0])),
                 rank0_sv10=int(np.sum(sv0 > 1e-10 * sv0[0])), sv0=sv0.tolist(),
                 odd0=float(np.abs(self.F0 @ self.Qo).max()), cross0=float(np.abs(self.Qe.T @ self.V0 @ self.Qo).max()))
        try:
            F, _ = self.load(lam)
            sv = np.linalg.svd(F - F.mean(0), compute_uv=False)
            r["rank_lam"] = int(np.sum(sv > 1e-10 * sv[0])); r["sv_lam"] = sv.tolist()
        except FileNotFoundError:
            pass
        return r


# ----------------------------------------------------------------------------------------------
# verdict rules of Section 5 (thresholds as registered)
# ----------------------------------------------------------------------------------------------
TOL = dict(H1=dict(total=0.01, d2=0.02), H2=dict(total=0.01, d2=0.02), H3=dict(total=0.05, d2=0.10),
           H4=dict(total=0.03, d2=0.03), P4=dict(total=0.02, d2=0.02), P3=3.0)
SMALL = (0.003, 0.01, 0.03)


def verdict_rows(opp, single):
    """opp, single: lists of cells (dicts with seed, sign, lam, S, x, total, d2).  Returns {row: summary}."""
    res = {}
    o = [c for c in opp if c["S"] >= 99.9]
    for part in ("total", "d2"):
        cc = [c for c in o if c["lam"] in SMALL and c[part].get("U") is not None]
        keep = [c for c in cc if not (part == "d2" and c[part]["U"] < 1e-5)]
        e = [abs(c[part]["Phi"] - c[part]["U"]) / c[part]["U"] for c in keep]
        res[f"H1 {part}"] = dict(n=len(keep), skipped=len(cc) - len(keep), fail=sum(x > TOL["H1"][part] or not x == x for x in e),
                                 worst=max(e, default=float("nan")))
        for tag, lams in (("H2", SMALL), ("H3", (0.1,))):
            cc = [c for c in o if c["lam"] in lams]
            e = [abs(c[part]["Psi"] - c[part]["g"]) / max(abs(c[part]["g"]), 0.05 * c[part]["Phi"]) for c in cc if c[part].get("Phi") is not None]
            res[f"{tag} {part}"] = dict(n=len(e), fail=sum(x > TOL[tag][part] for x in e), worst=max(e, default=float("nan")))
        pairs = {}
        for c in single:
            if c["lam"] in SMALL and c["S"] >= 9.99e4:
                pairs.setdefault((c["seed"], c["lam"], c["S"]), {})[c["sign"]] = c[part]
        e = []
        for v in pairs.values():
            if len(v) == 2 and all(q.get("Phi") is not None for q in v.values()):
                g, psi, phi = (np.mean([q[k] for q in v.values()]) for k in ("g", "Psi", "Phi"))
                e.append(abs(psi - g) / max(abs(g), 0.05 * phi))
        res[f"H4 {part}"] = dict(n=len(e), fail=sum(x > TOL["H4"][part] for x in e), worst=max(e, default=float("nan")))
        byx = {}
        for c in opp:
            if c["lam"] in (0.01, 0.03) and c["x"] >= 99.9:
                byx.setdefault((c["seed"], float(f"{c['x']:.4g}")), {})[c["lam"]] = c[part]["g"]
        e = [abs(v[0.01] - v[0.03]) / abs(v[0.01]) for v in byx.values() if len(v) == 2]
        res[f"P4 {part}"] = dict(n=len(e), fail=sum(x > TOL["P4"][part] for x in e), worst=max(e, default=float("nan")))
    r3 = [c["total"]["naive"] / c["total"]["U"] for c in opp if c["lam"] in SMALL and abs(c["x"] - 1) < 1e-4]
    res["P3"] = dict(n=len(r3), fail=sum(x <= TOL["P3"] for x in r3), worst=min(r3, default=float("nan")))
    e = [abs(c["total"]["Phi0"] - c["total"]["g"]) / abs(c["total"]["g"]) for c in opp if c["lam"] in SMALL and c["x"] >= 9.99]
    res["P1 original"] = dict(n=len(e), fail=sum(x > 0.02 for x in e), worst=max(e, default=float("nan")))
    return res


def json_cells(path):
    """Cells of a grid file of the study, duplicates of the two shot grids dropped; values as stored."""
    j = json.load(open(path))
    out = {}
    for r in j["result"]["rows"]:
        key = (int(np.sign(r["lam"])), round(abs(r["lam"]), 9), float(f"{r['S']:.6g}"))
        if key in out:
            continue
        out[key] = dict(lam=key[1], sign=key[0], S=key[2], x=r["S"] * r["lam"] ** 2,
                        total=dict(g=r["exact"], U=r["exact_over_even_block"], Phi=r["corrected_noise"], Psi=r["corrected"],
                                   Phi0=r["formula"], naive=r["naive"], C0=r["total0"]),
                        d2=dict(g=r["d2"]["exact"][1], Psi=r["d2"]["corrected"][1], Phi0=r["d2"]["formula"][1], C0=r["d2"]["base"][1]))
    return j, out
