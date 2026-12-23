"""python3 run.py {pb,pc,pd,pe,ph,phfull} [--L ..] [--g ..]; results in data/<name>.json (mu spectra are stored, so any s can be re-evaluated)."""
import argparse, json, time, os, numpy as np, memcap as m
HERE = os.path.dirname(os.path.abspath(__file__))
def save(name, rows):
    with open(f"{HERE}/data/{name}.json", "w") as f: json.dump(rows, f, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
S = 10.0**np.arange(1, 13)
def fmt(mu, s=(1e2, 1e4, 1e6, 1e8, 1e10)): return " ".join(f"{x:8.3f}" for x in m.mc(mu, s))
def pb(a):
    rows = []
    for L in a.L or [16, 32, 64, 128, 256, 512, 1024]:
        t0 = time.time(); r = m.full_dephasing(L); s = 10.0**np.arange(1, 25); M = m.mc(r['mu'], s)
        ub = m.bound(s, r['mumax_rest'], r['lam'].min(), r['lam'].max(), extra=1)
        rows.append(dict(L=L, mu=r['mu'], T_relax=r['T_relax'], lam_min=r['lam'].min(), lam_max_gap=1-r['lam'].max(), mumax=r['mumax_rest'], bound=ub)); save(a.out or "pb", rows)
        print(f"L={L:5d} Trel={r['T_relax']:.3e} lmin={r['lam'].min():.4f} mumax={r['mumax_rest']:.4f} MC(1e2,4,6,8,10)= {fmt(r['mu'])}  max MC/bound={np.max(M/ub):.3f} [{time.time()-t0:.0f}s]", flush=True)
def pc(a, bil=False, name="pc"):
    rows = []
    for g in a.g or [.05, .1, .2, .5, 1, 2, 5]:
        for L in a.L or ([8, 12, 16, 24, 32] if bil else [8, 12, 16, 24, 32, 48, 64, 96, 128]):
            t0 = time.time(); r = m.finite_g(L, g, bilinears=bil); r.update(L=L, g=g); rows.append(r); save(a.out or name, rows)
            print(f"g={g} L={L:4d} T={r['T']} Trel={r['T_relax']:.1f} Z: {fmt(r['mu'])}" + (f" | all: {fmt(r['mu_all'])}" if bil else "") + f" [{time.time()-t0:.0f}s]", flush=True)
def pd(a): pc(a, True, "pd")
def pe(a):
    rows = []
    for L in a.L or [16, 32, 64, 128, 256, 512, 1024]:
        T = max(20*L, 20000) if L < 512 else 20*L
        r = m.coherent(L, T); h = m.coherent(L, T//2); rows.append(dict(kind="coherent", L=L, mu=r['mu'], mu_half=h['mu'], T=T))
        print(f"coherent L={L} T={T} MC/L(1e2,1e4,1e6)=", m.mc(r['mu'], [1e2, 1e4, 1e6])/L, "half T:", m.mc(h['mu'], [1e2, 1e4, 1e6])/L, flush=True); save(a.out or "pe", rows)
    for b in (0, .05, .1, .2, .4, .8):
        for L in [16, 32, 64, 128, 256]:
            q = m.biased_walk_mc(L, b); s = [1e2, 1e4, 1e6, 1e8, 1e10]; q.update(kind="biased", b=b, L=L, bound=m.bound(s, q['mumax_metric'], q['lam_min'], q['lam_max'], extra=1)); rows.append(q)
            print(f"biased b={b} L={L} Trel={q['T_relax']:.1f} ln(mumax in metric)={np.log(q['mumax_metric']):.1f}: {fmt(q['mu'])} bound(1e4)={q['bound'][1]:.1f} max ratio={np.max(m.mc(q['mu'],s)/q['bound']):.3f}", flush=True); save(a.out or "pe", rows)
    for f in (.5, .2, .05, .02):
        for L in [16, 32, 64, 128, 256]:
            M = m.persistent_walk(L, f); P = np.diag(np.r_[0, 0, np.ones(2*L-2)]); w = np.zeros(2*L); w[:2] = .5   # reset site 0 (both velocities)
            R = np.kron(np.eye(L), np.ones((1, 2)))@M; mu = m.linear_mc(P@M@P, P@M@w, R)
            rows.append(dict(kind="persistent", f=f, L=L, mu=mu)); print(f"persistent f={f} L={L}: {fmt(mu)}", flush=True); save(a.out or "pe", rows)
def ph(a):
    from scipy.optimize import brentq
    rows = []; ss = 10.0**np.arange(1, 9)
    def mu_of(L, g, t):
        if g == 0: return m.coherent(L, 30*L**2 if L > 16 else 20000, t)['mu']
        return m.full_dephasing(L, t)['mu'] if np.isinf(g) else m.finite_g(L, g, t, smax=1e8)['mu']
    def put(L, g, t, tag, **k):
        mu = mu_of(L, g, t); T = m.T_relax(L, g, t); rows.append(dict(L=L, g=g, t=t, tag=tag, T_relax=T, mu=mu, **k)); save(a.out or "ph", rows)
        print(f"L={L:2d} g={g} t={t:.4f} Trel={T:9.1f} {tag:22s} MC(s=1e1..1e6)= " + " ".join(f"{x:6.2f}" for x in m.mc(mu, ss[:6])), flush=True)
    for L in a.L or [8, 16, 32]:
        T0 = m.T_relax(L, 0, 1.0)
        for g in (0, .05, .1, .2, .5, 1., 2., np.inf): put(L, g, 1.0, "same step t=1")
        for g in (.5, 2., np.inf):                    # same lifetime as the coherent chain, by a shorter hopping time
            if m.T_relax(L, g, 1.0) < T0: put(L, g, brentq(lambda t: m.T_relax(L, g, t)-T0, .02, 1.0, xtol=1e-6), "equal T_relax via t")
            else: print(f"L={L} g={g}: T_relax(t=1) already exceeds coherent {T0:.1f}")
        # same lifetime by a longer reversible chain (t=1)
        Ls = np.arange(4, 400); k = np.argmin([abs(m.T_relax(int(n), np.inf)-T0) for n in Ls]); put(int(Ls[k]), np.inf, 1.0, f"equal T_relax via L (ref {L})", ref=L)
        for g in (0, np.inf):
            for t in (.1, .2, .35, .5, .7, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0): put(L, g, t, "t scan")
def phfull(a):
    """L=8 full density matrix, binary input u=+-1, sampled bitstrings, regression with adjusted R^2."""
    from manybody import Chain
    rng = np.random.default_rng(7); L = (a.L or [8])[0]; T = 3000; wash = 400; rows = []; nd = 80
    for g in a.g or (0., 2.):
        ch = Chain(L, g); mu = m.coherent(L, 20000)['mu'] if g == 0 else m.finite_g(L, g)['mu']
        for eps in (.1, .3, 1.0):
            u = rng.choice([-1., 1.], size=T+wash); rho = np.eye(2**L)/2**L; P = np.zeros((T, 2**L)); t0 = time.time()
            for n in range(T+wash):
                rho = ch.step(rho, eps*u[n])
                if n >= wash: P[n-wash] = np.clip(np.diag(rho).real, 0, None)
            P /= P.sum(1, keepdims=True); Zm = P@ch.Z; var = 1-(Zm**2).mean()
            for S_ in (10**3, 10**4, 10**5, 10**6):
                F = np.array([rng.multinomial(S_, p) for p in P])@ch.Z/S_; A = np.c_[np.ones(T), F]; Q = np.linalg.qr(A)[0]; cap = 0
                for d in range(nd):
                    y = u[wash-d:wash-d+T]; r2 = 1-((y-Q@(Q.T@y))**2).sum()/((y-y.mean())**2).sum(); cap += 1-(1-r2)*(T-1)/(T-L-1)
                lin = m.mc(mu, S_*eps**2)[0]; rows.append(dict(L=L, g=g, eps=eps, S=S_, mc_full=cap, mc_lin=lin, mean_var=var)); save(a.out or "phfull", rows)
                print(f"L={L} g={g} eps={eps} S={S_:.0e} full+sampling MC={cap:.3f} linear-response={lin:.3f} ratio={cap/lin:.3f} mean var={var:.3f} [{time.time()-t0:.0f}s]", flush=True)
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--L", type=int, nargs="*"); p.add_argument("--g", type=float, nargs="*"); p.add_argument("--out")
    a = p.parse_args(); globals()[a.cmd](a)
