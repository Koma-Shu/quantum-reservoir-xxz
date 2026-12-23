"""Registered many-body runner: copy of check_instances/c5_mb8.py with a channel selector and timing.
Usage: OMP_NUM_THREADS=1 python3 prereg_mb.py N seed [A,WA,W,F,WF]"""
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, sys
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "check_instances"))
from c4_mb import ptm_noisy, ptm_unitary
N=int(sys.argv[1]); D=4**N; seed=int(sys.argv[2]) if len(sys.argv)>2 else 1
def hams(seed):
    rng=np.random.default_rng(seed); hs=[]
    for j in range(N-1):
        a=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); h=(a+a.conj().T)/2; h-=np.trace(h)/4*np.eye(4); hs.append(h/np.linalg.norm(h,2))
    return hs
def embed(M,j): return sp.kron(sp.kron(sp.identity(4**j),sp.csr_matrix(M)),sp.identity(4**(N-j-2))).tocsr()
hs=hams(seed); ev=list(range(0,N-1,2)); od=list(range(1,N-1,2))
Nz=[embed(ptm_noisy(h,0.3),j) for j,h in enumerate(hs)]; Wg=[embed(ptm_unitary(sla.expm(-1j*0.7*h)),j) for j,h in enumerate(hs)]
def seqapply(ms,v):
    for m in ms: v=m@v
    return v
Fseq=[Nz[j] for j in od]+[Nz[j] for j in ev]*2+[Nz[j] for j in od]
Wseq=[Wg[j] for j in od]+[Wg[j] for j in ev]; WTseq=[m.T.tocsr() for m in reversed(Wseq)]
F=lambda v: seqapply(Fseq,v); W=lambda v: seqapply(Wseq,v); WT=lambda v: seqapply(WTseq,v)
A=lambda v: (W(v)+WT(v))/2
chan={'reversible F':(F,True),'twin W F':(lambda v:W(F(v)),False),'reversible A=(W+W^T)/2':(A,True),'twin W A':(lambda v:W(A(v)),False),'W alone':(W,False)}
n1=4**(N-1); ss=[1e2,1e4,1e6,1e8]; mc=lambda mu,s: float((mu/(mu+1/s)).sum())
sel=sys.argv[3].split(',') if len(sys.argv)>3 else ['A','WA','W']
keys={'F':'reversible F','WF':'twin W F','A':'reversible A=(W+W^T)/2','WA':'twin W A','W':'W alone'}
import time
for name,(f,rev) in [(keys[k],chan[keys[k]]) for k in sel]:
    t0=time.time()
    y=np.zeros(D); y[3*n1]=1; y=f(y); rows=[]; prow=[]; Q=np.zeros((0,D)); Q2=np.zeros((0,n1)); n0=np.linalg.norm(y)
    def gs(Qb,v,tol):
        a=Qb@v; r=v-a@Qb; a2=Qb@r; r=r-a2@Qb; a=a+a2; nr=np.linalg.norm(r)
        if nr>tol: Qb=np.vstack([Qb,r[None]/nr]); a=np.append(a,nr)
        return Qb,a
    for t in range(60000):
        Q,a=gs(Q,y,1e-13*n0); rows.append(a); y[n1:]=0; Q2,b=gs(Q2,y[:n1],1e-13*n0); prow.append(b); y=f(y)
        if y@y<1e-24: break
    pad=lambda L_,m: np.array([np.pad(r_,(0,m-len(r_))) for r_ in L_])
    rows=pad(rows,len(Q)); prow=pad(prow,len(Q2))
    # singular values through the Gram matrix in delay space would square the condition number; use QR-free SVD on the (T x D) matrix
    K=np.array(rows); mu=np.linalg.svd(K,compute_uv=False)**2
    if mu is None:
        G=K@K.T; mu=np.clip(np.linalg.eigvalsh(G)[::-1],0,None)       # accurate only to ~1e-16 mu_1: enough for s<=1e8? flagged
    n=np.sqrt((K**2).sum(1)); T=len(n); rate=(n[-1]/n[T//2])**(1/(T-1-T//2))
    line=f"N={N} seed={seed} {name:24s} T={T:5d} T_relax={-1/np.log(rate):6.1f} MC={np.round([mc(mu,s) for s in ss],2)} |K(0)|^2={n[0]**2:.4f} sum_tau>=1|K|^2={np.sum(K[1:]**2):.4f}"
    if rev:
        Pw=np.array(prow); x1=np.linalg.svd(Pw,compute_uv=False)[0]**2      # lambda_1(X), X = sum_k B^k w w^T B^k, rows = B^k w
        import scipy.sparse.linalg as spla
        def mv(v):
            u=np.zeros(D); u[1:n1]=v[1:n1]; u=f(u); o=np.zeros(n1); o[1:]=u[1:n1]; return o
        op=spla.LinearOperator((n1,n1),matvec=mv,dtype=float)
        hi=spla.eigsh(op,k=1,which='LA',tol=1e-9,return_eigenvectors=False)[0]; lo=spla.eigsh(op,k=1,which='SA',tol=1e-9,return_eigenvectors=False)[0]
        d=1-hi; dp=min(1,1+lo); kap=(2-d)*(2-dp)/(d*dp); r=np.log(4*kap)/np.pi**2; bnd=[3+r*(np.log(4*s*x1)+1) for s in ss]
        line+=f" | lam in [{lo:.4f},{hi:.5f}] kappa={kap:.1f} x1={x1:.4f} bound={np.round(bnd,2)} MC/bound={np.round(np.array([mc(mu,s) for s in ss])/bnd,3)}"
    print(line+f" [{time.time()-t0:.0f}s]",flush=True)
