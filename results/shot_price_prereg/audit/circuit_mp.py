"""Total-capacity quantities U, g, Phi, Psi of one system in 256-bit arithmetic (about 77 decimal digits).

Everything, including the predictors Phi and Psi, is recomputed from the cached arrays F and V, which are
taken as exact binary numbers.  Used to decide whether a failing cell is a rounding effect of the
double-precision predictor, an error of the finite-difference step, or a failure of the formula.

Usage: python circuit_mp.py CACHE TAG N h lam1,lam2,... OUT.json [mirror]
TAG e.g. N8_0-2-5-7_s0_T4000_f0_brickwork.  With "mirror", F(-h), V(-h) are taken as the mirror image of
F(+h), V(+h) (exact for the opposite field), so that any cached lambda can serve as the step h.
"""
import json, sys
from operator import mul
import numpy as np
import gmpy2
from gmpy2 import mpfr

gmpy2.get_context().precision = 256
X_GRID = (0.1, 1.0, 10.0, 1e2, 1e3, 1e4)
S_GRID = tuple(10.0 ** k for k in range(2, 9))


def image(N):
    return [b * N + (N - 1 - i) for b in range(3) for i in range(N)] + [3 * N + (N - 2 - i) for i in range(N - 1)]


def dot(a, b):
    return sum(map(mul, a, b))


def mpcols(F):
    cols = [[mpfr(float(x)) for x in c] for c in np.asarray(F).T]
    return [[x - m for x in c] for c, m in ((c, sum(c) / len(c)) for c in cols)]


def split(cols, N):
    """Even and odd (unnormalised) combinations of columns."""
    img = image(N)
    ev, od = [], []
    for i, j in enumerate(img):
        if j == i:
            ev.append(cols[i])
        elif j > i:
            ev.append([a + b for a, b in zip(cols[i], cols[j])])
            od.append([a - b for a, b in zip(cols[i], cols[j])])
    return ev, od


def split_matrix(V, N):
    """Q^T V Q in blocks (ee, eo, oo) for the same combinations."""
    img = image(N)
    p = len(img)
    Qe, Qo = [], []
    for i, j in enumerate(img):
        if j == i:
            v = [0] * p; v[i] = 1; Qe.append(v)
        elif j > i:
            v = [0] * p; v[i] = v[j] = 1; Qe.append(v)
            w = [0] * p; w[i] = 1; w[j] = -1; Qo.append(w)
    Vm = [[mpfr(float(x)) for x in r] for r in np.asarray(V)]
    def qvq(A, B):
        AV = [[dot(a, col) for col in zip(*Vm)] for a in A]
        return [[dot(r, b) for b in B] for r in AV]
    return qvq(Qe, Qe), qvq(Qe, Qo), qvq(Qo, Qo)


def gram(A, B):
    T = len(A[0])
    return [[dot(a, b) / T for b in B] for a in A]


def add(A, B, s=1):
    return [[x + s * y for x, y in zip(r, q)] for r, q in zip(A, B)]


def scal(A, s):
    return [[s * x for x in r] for r in A]


def tr_(A):
    return [list(r) for r in zip(*A)]


def mm(A, B):
    Bt = tr_(B)
    return [[dot(r, c) for c in Bt] for r in A]


def trace(A):
    return sum(A[i][i] for i in range(len(A)))


def inv(A):
    n = len(A)
    M = [list(r) + [mpfr(int(i == k)) for k in range(n)] for i, r in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        piv = M[i][i]
        M[i] = [x / piv for x in M[i]]
        for r in range(n):
            if r != i and M[r][i] != 0:
                f = M[r][i]
                M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [r[n:] for r in M]


def block(A, B, C):
    """[[A, B], [B^T, C]]"""
    return [ra + rb for ra, rb in zip(A, B)] + [rb + rc for rb, rc in zip(tr_(B), C)]


def capacity(G, V, S):
    return trace(mm(inv(add(G, scal(V, 1 / S))), G))


def main():
    cache, tag, N, h, lams, outp = sys.argv[1:7]
    N = int(N); hs = h; h = mpfr(h); lams = lams.split(",")
    mirror = "mirror" in sys.argv
    img = image(N)

    def load(name):
        z = np.load(f"{cache}/{tag}_{name}.npz")
        return z["F"], z["V"]

    F0, V0 = load("zero")
    Fp, Vp = load(f"opposite_+{hs}")
    if mirror:
        Fm, Vm = Fp[:, img], Vp[np.ix_(img, img)]
    else:
        Fm, Vm = load(f"opposite_-{hs}")
    e0, o0 = split(mpcols(F0), N)
    ep, op = split(mpcols(Fp), N)
    em, om = split(mpcols(Fm), N)
    V0s, Vps, Vms = (split_matrix(V, N) for V in (V0, Vp, Vm))
    comb = lambda A, B, C, a, b, c: [[a * x + b * y + c * z for x, y, z in zip(ca, cb, cc)] for ca, cb, cc in zip(A, B, C)]
    o1 = comb(op, om, o0, 1 / (2 * h), -1 / (2 * h), 0)
    e1 = comb(ep, em, e0, 1 / (2 * h), -1 / (2 * h), 0)
    e2 = comb(ep, em, e0, 1 / (2 * h * h), 1 / (2 * h * h), -1 / (h * h))          # F2 / 2
    Gee, Geo, Goo = gram(e0, e0), gram(e0, o1), gram(o1, o1)
    G1 = gram(e0, e1); G1 = add(G1, tr_(G1))
    G02 = gram(e0, e2); G2 = add(add(gram(e1, e1), G02), tr_(G02))
    Vee0, _, Voo0 = V0s
    V1eo = scal(add(Vps[1], Vms[1], -1), 1 / (2 * h))
    V1ee = scal(add(Vps[0], Vms[0], -1), 1 / (2 * h))
    V2ee = scal(add(add(Vps[0], Vms[0]), scal(V0s[0], 2), -1), 1 / (2 * h * h))    # V2 / 2
    ne, no = len(e0), len(o1)
    # zero-field exact capacity uses all features of the zero-field file
    G0full = block(gram(e0, e0), gram(e0, o0), gram(o0, o0)); V0full = block(*V0s)
    cells = []
    for ls in lams:
        lam = mpfr(ls); lf = float(ls)
        F, V = load(f"opposite_+{ls}")
        e, o = split(mpcols(F), N)
        Vs = split_matrix(V, N)
        Ge_, Geo_, Go_ = gram(e, e), gram(e, o), gram(o, o)
        Gfull, Vfull = block(Ge_, Geo_, Go_), block(*Vs)
        Ss = list(S_GRID) + [x / lf ** 2 for x in X_GRID if x / lf ** 2 >= 1]
        seen = set()
        for Sf in Ss:
            key = float(f"{Sf:.6g}")
            if key in seen:
                continue
            seen.add(key)
            S = mpfr(Sf)
            C = capacity(Gfull, Vfull, S); Ce = capacity(Ge_, Vs[0], S); C0 = capacity(G0full, V0full, S)
            U, g = C - Ce, C - C0
            # Phi: first-order model, Schur complement
            Mee = add(Gee, scal(Vee0, 1 / S))
            Meo = scal(add(Geo, scal(V1eo, 1 / S)), lam)
            Moo = add(scal(Goo, lam * lam), scal(Voo0, 1 / S))
            K0 = inv(Mee)
            Xm = mm(K0, Meo)
            Sc = add(Moo, mm(tr_(Meo), Xm), -1)
            R = [[-x for x in r] + [mpfr(int(i == k)) for k in range(no)] for i, r in enumerate(tr_(Xm))]
            Gs = block(Gee, scal(Geo, lam), scal(Goo, lam * lam))
            Phi = trace(mm(inv(Sc), mm(mm(R, Gs), tr_(R))))
            # Phi without the noise cross block (original first-order formula)
            Meo0 = scal(Geo, lam); X0 = mm(K0, Meo0); Sc0 = add(Moo, mm(tr_(Meo0), X0), -1)
            R0 = [[-x for x in r] + [mpfr(int(i == k)) for k in range(no)] for i, r in enumerate(tr_(X0))]
            Phi0 = trace(mm(inv(Sc0), mm(mm(R0, Gs), tr_(R0))))
            # kappa: second-order coefficient of the even-block capacity
            M1 = add(G1, scal(V1ee, 1 / S)); M2 = add(G2, scal(V2ee, 1 / S))
            K1 = scal(mm(mm(K0, M1), K0), -1)
            K2 = scal(mm(K0, add(mm(M1, K1), mm(M2, K0))), -1)
            kap = trace(mm(K0, G2)) + trace(mm(K1, G1)) + trace(mm(K2, Gee))
            lin = trace(mm(K0, G1)) + trace(mm(K1, Gee))                             # first-order coefficient (0 for opposite)
            Psi = Phi + lam * lam * kap
            cells.append(dict(lam=lf, S=key, U=float(U), g=float(g), Phi=float(Phi), Psi=float(Psi), Phi0=float(Phi0),
                              kappa=float(kap), even_linear=float(lin), even_change=float(Ce - capacity(Gee, Vee0, S)),
                              C=float(C)))
    json.dump(dict(tag=tag, h=hs, mirror=mirror, bits=256, cells=cells), open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
