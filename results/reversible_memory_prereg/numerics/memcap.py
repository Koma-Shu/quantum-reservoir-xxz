"""Finite-shot linear memory capacity (MC) of reset XX chains and related walks.

Model, one step per input u_t:  (1) site 0 is reset to (1+eps*u_t*Z)/2,  (2) hopping exp(-i h t) with h_{j,j+1}=1,
(3) dephasing: every coherence between two different sites is multiplied by c = exp(-g).
Linear response: X(tau) = L x L matrix, X_jj = d<Z_j>/d(eps u), X(1) = D(V e0 e0^T V^T), X(tau+1) = D(V P X P V^T),
P = projector on sites 1..L-1.  Gauge |j> -> i^j |j> makes V = expm(t A) real, A_{j,j+1}=1, A_{j+1,j}=-1.
MC(s) = sum_k mu_k/(mu_k+1/s), mu_k = (singular values of the delay x feature matrix K)^2, s = S*eps^2.
All Gram matrices are kept as square-root factors, so eigenvalues mu down to about 1e-28*mu_max are meaningful.
"""
import numpy as np, scipy.linalg as sla

def hop(L, t=1.0):
    A = np.diag(np.ones(L-1), 1); A = A - A.T
    return sla.expm(t*A)

def mc(mu, s):
    mu = np.asarray(mu); s = np.atleast_1d(np.asarray(s, float))
    return (mu[None, :]/(mu[None, :]+1/s[:, None])).sum(1)

class QRAccumulator:
    """Upper-triangular R with R^T R = sum of outer products of all rows seen."""
    def __init__(self, n, block=None):
        self.n = n; self.block = block or max(2*n, 256); self.buf = np.empty((self.block, n)); self.i = 0; self.R = np.zeros((0, n))
    def add(self, row):
        self.buf[self.i] = row; self.i += 1
        if self.i == self.block: self.flush()
    def flush(self):
        if self.i:
            self.R = np.linalg.qr(np.vstack([self.R, self.buf[:self.i]]), mode='r'); self.i = 0
    def mu(self):
        self.flush(); return np.linalg.svd(self.R, compute_uv=False)**2

# ---------- fully dephased chain: self-adjoint ----------
def dephased_ops(L, t=1.0):
    return hop(L, t)**2                       # symmetric doubly stochastic M

def gram_factor_sym(lam, w, nmax=60, tol=1e-17):
    """F with F F^T = sum_{n>=0} D^n w w^T D^n, D=diag(lam), |lam|<1 (squared Smith iteration, SVD-compressed)."""
    F = w[:, None].copy(); p = lam.copy()
    for _ in range(nmax):
        F2 = p[:, None]*F
        if np.linalg.norm(F2) < 1e-18*np.linalg.norm(F): break
        U, sv, _v = np.linalg.svd(np.hstack([F, F2]), full_matrices=False)
        k = sv > tol*sv[0]; F = U[:, k]*sv[k]; p = p*p
    return F

def full_dephasing(L, t=1.0):
    """returns mu, eigenvalues lam of B=PMP, mu_max of the state Gram X, |R|"""
    M = dephased_ops(L, t); lam, Q = np.linalg.eigh(M[1:, 1:]); w = Q.T@M[1:, 0]
    F = gram_factor_sym(lam, w); R = M[:, 1:]@Q
    K = np.hstack([M[:, :1], R@F])            # delay 1 is separate: it does not have the form R B^n w (see report)
    mu = np.linalg.svd(K, compute_uv=False)**2
    return dict(mu=mu, lam=lam, mumax_rest=(np.linalg.svd(R@F, compute_uv=False)[0])**2,
                normR2=np.linalg.norm(R, 2)**2, x1=np.linalg.svd(F, compute_uv=False)[0]**2, T_relax=-1/np.log(np.abs(lam).max()))

def bound(s, mumax, lam_min, lam_max, extra=0.0):
    """Theorem 1 right-hand side. extra=1 for reset injection with a non-positive step (separate first delay)."""
    d = 1-lam_max; dp = min(1.0, 1+lam_min); kap = (2-d)*(2-dp)/(d*dp); r = np.log(4*kap)/np.pi**2
    return extra+2+r*(np.log(4*np.asarray(s)*mumax)+1)

# ---------- finite dephasing ----------
def finite_g(L, g, t=1.0, bilinears=False, smax=1e10, Tmax=10**7, tailtol=1e-3):
    V = hop(L, t); c = np.exp(-g); q0 = QRAccumulator(L)
    iu = np.triu_indices(L, 1); q1 = QRAccumulator(L*(L+1)//2) if bilinears else None
    X = np.outer(V[:, 0], V[:, 0]); d = np.arange(L)
    def deph(X):
        dg = X[d, d].copy(); X *= c; X[d, d] = dg; return X
    X = deph(X); tau = 1; old = None; Trel = np.nan; W = V.copy(); W[:, 0] = 0
    chk = max(50, L*L//20)
    while tau <= Tmax:
        k = X[d, d]; q0.add(k)
        if bilinears: q1.add(np.concatenate([k, np.sqrt(2)*X[iu]]))
        if tau % chk == 0:
            n2 = (X*X).sum()
            if old is not None and 0 < n2 < old:
                Trel = 2*chk/np.log(old/n2)                 # amplitude relaxation time in steps
                if n2*Trel/2*smax < tailtol: break
            old = n2
        X = deph(W@X@W.T); tau += 1
    out = dict(mu=q0.mu(), T=tau, T_relax=Trel, tail=float((X*X).sum()*Trel/2))
    if bilinears: out['mu_all'] = q1.mu()
    return out

def superop(L, g, t=1.0):
    """B on real symmetric matrices with zero row/col 0 (basis e_ij sym, orthonormal); eigenvalues give the relaxation time."""
    V = hop(L, t); W = V[1:, 1:]; n = L-1; I, J = np.triu_indices(n); f = np.where(I == J, 1.0, np.sqrt(2.0))
    # <ij|W X W^T|kl>, orthonormal symmetric basis
    S = (W[np.ix_(I, I)]*W[np.ix_(J, J)]+W[np.ix_(I, J)]*W[np.ix_(J, I)])*np.outer(f, f)/2
    return np.where(I == J, 1.0, np.exp(-g))[:, None]*S

def T_relax(L, g, t=1.0):
    if np.isinf(g): r = np.abs(np.linalg.eigvalsh(dephased_ops(L, t)[1:, 1:])).max()
    elif g == 0: r = np.abs(np.linalg.eigvals(hop(L, t)[1:, 1:])).max()**2
    else: r = np.abs(np.linalg.eigvals(superop(L, g, t))).max()
    return -1/np.log(r)

# ---------- coherent chain ----------
def coherent(L, T, t=1.0, Vin=None):
    """truncated at T delays: K_T^T K_T <= K^T K, hence a lower bound on MC"""
    V = hop(L, t) if Vin is None else Vin; q = QRAccumulator(L); w = V[:, 0].copy()
    for _ in range(T):
        q.add(w*w); w[0] = 0; w = V@w
    tail = (np.abs(w)**2).sum()
    return dict(mu=q.mu(), T=T, survival=float(tail))

# ---------- classical walks ----------
def biased_walk(L, b, open_end=True):
    """birth-death step on 0..L-1: right (1+b)/4, left (1-b)/4, stay 1/2; left end reflecting, right end absorbing (open_end) or
    reflecting. A reflecting right end with b>0 traps the walker for a time exponential in L (unit eigenvalue numerically)."""
    p, q = (1+b)/4, (1-b)/4; M = np.diag(np.full(L, 0.5))+np.diag(np.full(L-1, p), -1)+np.diag(np.full(L-1, q), 1)
    M[0, 0] += q; M[-1, -1] += 0 if open_end else p; return M

def persistent_walk(L, f):
    """2L states (site, velocity). Flip velocity with prob f, then move one site; at a wall reverse velocity instead of moving."""
    n = 2*L; M = np.zeros((n, n))
    for j in range(L):
        for v in (0, 1):
            for v2, pr in ((v, 1-f), (1-v, f)):
                k = j+(1 if v2 == 0 else -1)
                tgt = (k*2+v2) if 0 <= k < L else (j*2+1-v2)
                M[tgt, j*2+v] += pr
    return M

def linear_mc(B, w, R, nmax=60, tol=1e-17):
    """mu for K(n)=R B^n w, n>=0, any stable B (squared Smith with matrix squaring)."""
    F = w.reshape(len(w), -1).copy(); P = B.copy()
    for _ in range(nmax):
        F2 = P@F
        if np.linalg.norm(F2) < 1e-15*np.linalg.norm(F): break
        U, sv, _v = np.linalg.svd(np.hstack([F, F2]), full_matrices=False)
        k = sv > tol*sv[0]; F = U[:, k]*sv[k]; P = P@P
    return np.linalg.svd(R@F, compute_uv=False)**2

def biased_walk_mc(L, b):
    """Direct time stepping. Returns mu and the Theorem-1 data in the metric where the walk is self-adjoint.
    Every birth-death chain is reversible: S^-1 M S symmetric, S = diag(r^j), r^2 = (1+b)/(1-b)."""
    M = biased_walk(L, b); q = QRAccumulator(L); x = M[:, 0].copy(); first = None; n = 0
    while True:
        q.add(x); n += 1
        if first is None: first = x@x
        if n % 200 == 0 and x@x < 1e-19/n: break
        x = x.copy(); x[0] = 0; x = M@x
    r = np.sqrt((1+b)/(1-b)); D = r**np.arange(L); Bs = (M[1:, 1:]*D[1:][None])/D[1:][:, None]
    assert np.allclose(Bs, Bs.T); lam, Q = np.linalg.eigh(Bs); w = Q.T@(M[1:, 0]/D[1:]); F = gram_factor_sym(lam, w)
    x1 = np.linalg.svd(F, compute_uv=False)[0]**2; R2 = np.linalg.norm(M[:, 1:]*D[1:][None], 2)**2
    return dict(mu=q.mu(), T=n, lam_min=lam.min(), lam_max=lam.max(), mumax_metric=x1*R2, T_relax=-1/np.log(np.abs(lam).max()))
