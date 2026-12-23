"""Addition 3: how far optimal odd observables close the gap to the bound of the unlocked sector.

python optimal_odd.py LAYOUT LAM      e.g. 1,3 0.01      (PYTHONPATH must contain the reservoir package)
Observables are built on one input sequence (seed a) and evaluated on another (seed b); both orders are run.
"""
import json
import sys
import numpy as np
from qrc_xxz import shot_price as sp
import fmap as fm

N, D, T, WASH = 5, 32, 4000, 300
NGRID = (3e2, 3e3, 3e4, 3e5, 3e6)
PERM = sp.mirror_permutation(N)
h = lambda n, t: n * t / (1 + (n - 1) * t)


def flat(X):
    return np.concatenate([X.real.reshape(-1, D * D), X.imag.reshape(-1, D * D)], axis=1)


class Family:
    """States of one input sequence, split into mirror-even and mirror-odd parts."""

    def __init__(self, enc, lam, seed):
        self.u = np.random.default_rng([seed, 20261222]).uniform(-1, 1, T + WASH)
        r = sp.ShotReservoir(n_sites=N, Delta=0.5, tau=1.0, theta=1.0, encoded_sites=enc, keep_states=True,
                             fields=sp.field_pattern(N, "opposite", lam)).simulate(self.u, washout=WASH)
        self.rho = np.stack([sp.density(A) for A in r.A])
        self.bar = self.rho.mean(axis=0)
        self.odd = (self.rho - self.rho[:, PERM][:, :, PERM]) / 2
        self.bar_e = self.bar - sp.odd_part(self.bar, PERM)
        self.x, self.F, self.V = flat(self.rho), r.F, r.mean_covariance()
        self.Y = np.hstack([sp.delay_targets(self.u, d, washout=WASH) for d in (1, 2)])

    def feature(self, O):
        return self.x @ flat(O[None])[0]

    def shot_variance(self, O, f):
        """History-averaged variance of one projective measurement of O."""
        return float(np.trace(self.bar @ O @ O).real - np.mean(f ** 2))

    def setting(self, R, table):
        """Features and single-shot covariance of a product basis given by the 2^N rotation R."""
        ops = np.einsum("ka,ki,kb->iab", R.conj(), table, R, optimize=True)
        F = self.x @ flat(ops).T
        p = np.einsum("ka,ab,kb->k", R, self.bar, R.conj(), optimize=True).real
        return F, (table * p[:, None]).T @ table - F.T @ F / T


class OddMetric:
    """Q metric of the odd sector: real vectors z with z(X).z(X) = ||X||_Q^2, and their dual observables."""

    def __init__(self, fam):
        self.met = sp.SLDMetric(fam.bar_e)
        m = self.met.vector(sp.odd_part(fam.bar, PERM))
        self.m2 = float(m @ m)
        self.mhat, self.stretch = m / np.sqrt(self.m2), 1 / np.sqrt(1 - self.m2) - 1

    def vectors(self, X):
        W, g, iu = self.met.W, self.met.g, self.met.iu
        R = (W.conj().T @ X @ W) * g
        up = R[:, iu[0], iu[1]] * np.sqrt(2)
        z = np.concatenate([np.einsum("tii->ti", R).real, up.real, up.imag], axis=1)
        return z + self.stretch * np.outer(z @ self.mhat, self.mhat)

    def observable(self, v):
        """Hermitian odd A with Tr[A X] = v . z(X) for odd X."""
        v = v + self.stretch * (v @ self.mhat) * self.mhat
        k = len(self.met.iu[0])
        M = np.diag(v[:D].astype(complex))
        M[self.met.iu] = (v[D:D + k] + 1j * v[D + k:]) / np.sqrt(2)
        M = np.triu(M) + np.triu(M, 1).conj().T
        A = self.met.W @ (M * self.met.g) @ self.met.W.conj().T
        return sp.odd_part((A + A.conj().T) / 2, PERM)


def unlocked(Ge, Ve, Go, Vo, Geo, Veo, y=None):
    """(U_tot, C_tot of all, C_tot of the odd block); noise matrices already divided by shots."""
    G = np.block([[Ge, Geo], [Geo.T, Go]])
    V = np.block([[Ve, Veo], [Veo.T, Vo]])
    tot = lambda A, B: float(np.trace(np.linalg.solve(A + B, A)))
    a = tot(G, V)
    return a - tot(Ge, Ve), a, tot(Go, Vo)


def random_bases(fam, n_draws, seed):
    rng, tab = np.random.default_rng(seed), sp.setting_tables(N)[2]
    Qe, Qo = fm.Readout(N, "ext").Qe, fm.Readout(N, "ext").Qo
    out = np.zeros((n_draws, len(NGRID), 2))
    for d in range(n_draws):
        Fs, Vs = [], np.zeros((27, 27))
        for k in range(3):
            q = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            R = np.ones((1, 1))
            for j in (0, 1, 2, 1, 0):
                a = q[j]
                R = np.kron(R, np.array([a.conj(), [-a[1], a[0]]]))
            F, V = fam.setting(R, tab)
            Fs.append(F)
            Vs[9 * k:9 * k + 9, 9 * k:9 * k + 9] = V
        G = sp.gram(np.hstack(Fs))
        for i, n in enumerate(NGRID):
            V = Vs * 3 / n
            u = unlocked(Qe.T @ G @ Qe, Qe.T @ V @ Qe, Qo.T @ G @ Qo, Qo.T @ V @ Qo, Qe.T @ G @ Qo, Qe.T @ V @ Qo)
            out[d, i] = u[0], u[2]
    return out


def evaluate(a, b, n_random):
    """Build observables on family a, evaluate on family b."""
    Qe, Qo = sp.mirror_bases(N)
    ma, mb = OddMetric(a), OddMetric(b)
    Za, Zb_own, Zb = ma.vectors(a.odd), mb.vectors(b.odd), ma.vectors(b.odd)
    Za, Zb_own, Zb = sp.centred(Za), sp.centred(Zb_own), sp.centred(Zb)
    sb = np.linalg.eigvalsh(Zb_own.T @ Zb_own / T)[::-1]
    chi2, s1 = float(sb.sum()), float(sb[0])
    Xa, Xb, Xbo = Za.T @ a.Y / T, Zb.T @ b.Y / T, Zb_own.T @ b.Y / T
    Fcf, Fb = np.sum(Xa * Xb, axis=0), np.sum(Xbo ** 2, axis=0)
    # surrogate targets: a third, independent input sequence
    us = np.random.default_rng([99, 20261222]).uniform(-1, 1, (2, T + WASH))
    Ys = [np.hstack([sp.delay_targets(q, d, washout=WASH) for d in (1, 2)]) for q in us]
    floor = float(np.abs(np.sum((Za.T @ Ys[0] / T) * (Zb.T @ Ys[1] / T), axis=0)).max())
    Go, Vo = Qo.T @ sp.gram(b.F) @ Qo, Qo.T @ b.V @ Qo
    Ge, Ve = Qe.T @ sp.gram(b.F) @ Qe, Qe.T @ b.V @ Qe
    Geo, Veo = Qe.T @ sp.gram(b.F) @ Qo, Qe.T @ b.V @ Qo
    cb = sp.block_covariances(b.F @ Qo, b.Y)
    opt = []
    for j in range(a.Y.shape[1]):
        A = ma.observable(Xa[:, j])
        f = b.feature(A)
        opt.append((np.mean((f - f.mean()) * b.Y[:, j]), f.var(), b.shot_variance(A, f)))
    opt = np.array(opt)
    per, tot = [], []
    ea = sp.centred(a.F @ Qe)
    eb = sp.centred(b.F @ Qe)
    rnd = random_bases(b, n_random, 7)
    va, wa = np.linalg.eigh(Za.T @ Za / T)
    for i, n in enumerate(NGRID):
        prod = np.array([sp.quad_capacity(sp.resolvent(Go, Vo * 3, n), cb[:, :, j:j + 1])[1] for j in range(len(Fcf))])
        copt = opt[:, 0] ** 2 / (opt[:, 1] + opt[:, 2] / n)
        per.append(dict(n=n, optimal=copt.tolist(), product=prod.tolist(), bound=h(n, np.clip(Fcf, 0, 1)).tolist(),
                        bound_in_sample=h(n, Fb).tolist()))
        U, all_, odd = unlocked(Ge, Ve * 3 / n, Go, Vo * 3 / n, Geo, Veo * 3 / n)
        K = np.linalg.inv(Ge + Ve * 3 / n)
        resid = Zb_own - eb @ (K @ (eb.T @ Zb_own / T))
        rs = np.linalg.eigvalsh(resid.T @ resid / T)[::-1]
        rec = dict(n=n, residual_trace=float(rs.sum()), residual_top=float(rs[0]), product=dict(U=U, total=all_, odd=odd), bound_odd=float(np.sum(h(n, sb[sb > 0]))), bound_linear=n * chi2,
                   bound_residual=n / (1 - s1) * float(np.sum(resid ** 2) / T),
                   random_U=np.percentile(rnd[:, i, 0], [2.5, 50, 97.5, 100]).tolist(),
                   random_odd=np.percentile(rnd[:, i, 1], [2.5, 50, 97.5, 100]).tolist())
        # half of the copies on the even Pauli block, half on k odd observables
        S = n / 6
        Ka = np.linalg.inv(Qe.T @ (sp.gram(a.F) + a.V / S) @ Qe)
        Zr = Za - ea @ (Ka @ (ea.T @ Za / T))
        vr, wr = np.linalg.eigh(Zr.T @ Zr / T)
        for name, w in (("eigen", wa), ("residual_eigen", wr)):
            for k in (1, 2, 4):
                fs, vs = [], []
                for q in range(1, k + 1):
                    A = ma.observable(w[:, -q])
                    f = b.feature(A)
                    fs.append(f)
                    vs.append(b.shot_variance(A, f) * k / (n / 2))
                g = sp.gram(np.hstack([b.F @ Qe, np.stack(fs, axis=1)]))
                m = Qe.shape[1]
                r = unlocked(g[:m, :m], Ve / S, g[m:, m:], np.diag(vs), g[:m, m:], np.zeros((m, k)))
                rec[f"{name}_{k}"] = dict(U=r[0], total=r[1], odd=r[2])
        rec["even_half_total"] = sp.total_capacity(Ge, Ve, S)
        tot.append(rec)
    return dict(chi2=chi2, s1=s1, s=sb[:12].tolist(), odd_mean=mb.m2, F_crossfit=Fcf.tolist(), F_in_sample=Fb.tolist(), floor=floor,
                per_target=per, total=tot)


if __name__ == "__main__":
    enc, lam = tuple(int(s) for s in sys.argv[1].split(",")), float(sys.argv[2])
    fams = [Family(enc, lam, s) for s in (0, 1)]
    res = [evaluate(fams[0], fams[1], 200), evaluate(fams[1], fams[0], 200)]
    json.dump(dict(layout=enc, lam=lam, T=T, folds=res), open(f"results/odd_{'-'.join(map(str, enc))}_lam{lam:g}.json", "w"))
    for r in res:
        F = np.array(r["F_crossfit"])
        print("chi2 %.3e s1 %.3e floor %.1e targets above %d" % (r["chi2"], r["s1"], r["floor"], (F > r["floor"]).sum()))
        for p, t in zip(r["per_target"], r["total"]):
            ok = F > r["floor"]
            o, q = np.array(p["optimal"])[ok] / np.array(p["bound"])[ok], np.array(p["product"])[ok] / np.array(p["bound"])[ok]
            print("n %.0e n*s1 %.2g opt/bound %.3f..%.3f..%.3f prod/bound %.4f..%.4f" % (p["n"], p["n"] * r["s1"], o.min(), np.median(o), o.max(), np.median(q), q.max()),
                  {k: round(v["U"], 6) for k, v in t.items() if isinstance(v, dict)}, "bounds", round(t["bound_odd"], 5), round(t["bound_residual"], 5), "rand", np.round(t["random_U"], 5))
