"""Independent N=4 recomputation of the many-body instance (family 1 of the instances report) with dense 256x256 superoperators built
from scratch. Only the random-number recipe for the bond Hamiltonians is copied (so that the same h_j are used).
Averaged noisy gate: Gauss-Hermite quadrature over the angle theta ~ Normal(0, theta0^2) of rho -> U(theta) rho U(theta)^dag."""
import numpy as np, scipy.linalg as sla, itertools
N=4; D=4**N
P1=[np.eye(2,dtype=complex),np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1]).astype(complex)]
P2=[np.kron(a,b) for a in P1 for b in P1]
def ptm_unitary(U): return np.array([[np.trace(p@U@q@U.conj().T).real/4 for q in P2] for p in P2])
def ptm_noisy(h,theta0,n=80):
    x,w=np.polynomial.hermite_e.hermegauss(n); w=w/w.sum()
    return sum(wi*ptm_unitary(sla.expm(-1j*theta0*xi*h)) for xi,wi in zip(x,w))
def embed(M,j):
    out=np.eye(1)
    return np.kron(np.kron(np.eye(4**j),M),np.eye(4**(N-j-2)))
def hams(seed):
    rng=np.random.default_rng(seed); hs=[]
    for j in range(N-1):
        a=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); h=(a+a.conj().T)/2; h-=np.trace(h)/4*np.eye(4); hs.append(h/np.linalg.norm(h,2))
    return hs
ev=[0,2]; od=[1]
def layers(hs,theta0,thetam):
    Nz=[embed(ptm_noisy(h,theta0),j) for j,h in enumerate(hs)]; Wg=[embed(ptm_unitary(sla.expm(-1j*thetam*h)),j) for j,h in enumerate(hs)]
    Lo=Nz[1]; Le=Nz[0]@Nz[2]; F=Lo@Le@Le@Lo; W=(Wg[0]@Wg[2])@Wg[1]        # W: odd bonds first, then even bonds
    return F,W
Pm=np.kron(np.diag([1.,0,0,0]),np.eye(4**(N-1))); eZ=np.zeros(D); eZ[3*4**(N-1)]=1
def kern(F,Tmax=20000,tol=1e-26):
    y=F@eZ; rows=[y[1:].copy()]
    for t in range(Tmax):
        y=F@(Pm@y); rows.append(y[1:].copy())
        if y@y<tol: break
    return np.array(rows)
def mc(mu,s): return float((mu/(mu+1/s)).sum())
ss=[1e2,1e4,1e6,1e8]
def report(name,F,rev):
    K=kern(F); mu=np.linalg.svd(K,compute_uv=False)**2; n=np.sqrt((K**2).sum(1)); T=len(n); rate=(n[-1]/n[T//2])**(1/(T-1-T//2))
    line=f"{name:28s} T={T:5d} T_relax={-1/np.log(rate):7.1f} MC={np.round([mc(mu,s) for s in ss],2)} trC={np.sum(K**2):.4f} |K(0)|^2={n[0]**2:.4f} sum_tau>=1|K|^2={np.sum(K[1:]**2):.4f} rank(1e-12)={int((mu>1e-12*mu[0]).sum())}"
    if rev:
        asym=np.abs(F-F.T).max(); B=Pm@F@Pm; B=(B+B.T)/2; lam=np.linalg.eigvalsh(B[1:4**(N-1),1:4**(N-1)])     # traceless part of the P-sector
        w=Pm@F@eZ; X=np.zeros((D,D)); v=w.copy()
        for t in range(20000):
            X+=np.outer(v,v); v=B@v
            if v@v<1e-30: break
        x1=np.linalg.eigvalsh(X)[-1]; d=1-lam.max(); dp=min(1,1+lam.min()); kap=(2-d)*(2-dp)/(d*dp); r=np.log(4*kap)/np.pi**2
        bnd=[1+2+r*(np.log(4*s*x1)+1) for s in ss]
        mu1=np.linalg.svd(K[1:],compute_uv=False)**2; k=np.arange(len(mu1)); rhs=4*x1*np.exp(-k/r); ok=mu1>1e-20*mu1[0]
        line+=f" | asym={asym:.1e} lam in [{lam.min():.4f},{lam.max():.5f}] kappa={kap:.1f} x1={x1:.4f} bound={np.round(bnd,2)} MC/bound={np.round(np.array([mc(mu,s) for s in ss])/bnd,3)} max decay ratio={np.max(mu1[ok]/rhs[ok]):.3f}"
    print(line,flush=True)
if __name__=="__main__":
    hs=hams(1); F,W=layers(hs,0.3,0.7)
    import sys
    sys.path.insert(0,'.')
    print("orthogonality of W:",np.abs(W@W.T-np.eye(D)).max()," Gauss-Hermite vs expm formula for the averaged gate: checked below")
    A=np.array([[np.trace(p@(-1j*(hs[0]@q-q@hs[0]))).real/4 for q in P2] for p in P2]); print("  max diff:",np.abs(ptm_noisy(hs[0],0.3)-sla.expm(0.09*A@A/2)).max())
    report("reversible theta0=0.3",F,True)
    report("twin A = W F",W@F,False)
    F9,_=layers(hs,0.8992,0.7); report("rev-matched theta0=0.8992",F9,True)
    report("W alone (noiseless coherent)",W,False)
    report("(W+W^T)/2 random fwd/back",(W+W.T)/2,True)
    report("palindrome F^.5 (W+W^T)/2 F^.5",None if False else sla.sqrtm(F).real@((W+W.T)/2)@sla.sqrtm(F).real,True)
    report("W (W+W^T)/2  (twin of it)",W@(W+W.T)/2,False)
    for th in [0.3,0.7,1.2,2.0]:
        Fs,_=layers(hs,th,0.7); report(f"reversible theta0={th}",Fs,True)
