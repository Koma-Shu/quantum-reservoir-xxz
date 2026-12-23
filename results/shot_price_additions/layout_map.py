"""Addition 1: shot price of every mirror-symmetric input layout of the XXZ reservoir.

python layout_map.py N SEED [LAYOUT_INDEX ...]   (PYTHONPATH must contain the reservoir package)
"""
import itertools
import json
import sys
import time
import numpy as np
from qrc_xxz import shot_price as sp

T, WASH, H, XGRID = 4000, 300, 0.003, np.logspace(-1, 4, 26)


def layouts(n):
    orbits = [(j, n - 1 - j) if 2 * j != n - 1 else (j,) for j in range((n + 1) // 2)]
    return [tuple(sorted(s for o in c for s in o)) for k in range(1, len(orbits) + 1)
            for c in itertools.combinations(orbits, k)]


def run(n, enc, lam, u, keep=False):
    return sp.ShotReservoir(n_sites=n, Delta=0.5, tau=1.0, theta=1.0, encoded_sites=enc, keep_states=keep,
                            fields=sp.field_pattern(n, "opposite", lam)).simulate(u, washout=WASH)


class Pred(sp.UnlockingFormula):
    """First-order formula with the cross noise of the shared shots."""

    def set_cross(self, V1):
        self.nu = self.We.T @ V1 @ self.Wo

    def both(self, S):
        eps, I = 1 / S, np.eye(len(self.E))
        Be = self.B + eps * self.nu
        K = np.linalg.inv(self.E + eps * I)
        s = self.A - Be.T @ K @ Be
        t = self.A - Be.T @ K @ self.B - self.B.T @ K @ Be + Be.T @ K @ self.E @ K @ Be
        return (s + s.T) / 2, (t + t.T) / 2

    def total(self, lam, S):
        s, t = self.both(S)
        x = S * lam ** 2
        return float(x * np.trace(np.linalg.solve(np.eye(len(s)) + x * s, t)))


def main(n, seed, which):
    for i, enc in enumerate(layouts(n)):
        if which and i not in which:
            continue
        t0 = time.time()
        u = np.random.default_rng([seed, 20261222]).uniform(-1, 1, T + WASH)
        esp = {str(l): sp.echo_state_distance(dict(n_sites=n, Delta=0.5, tau=1.0, theta=1.0, encoded_sites=enc,
                                                   fields=sp.field_pattern(n, "opposite", l)), u[:301], (300,))[300]
               for l in (0.0, 0.3)}
        r = {l: run(n, enc, l, u) for l in (0.0, H, -H, 0.01)}
        F, V = {l: x.F for l, x in r.items()}, {l: x.mean_covariance() for l, x in r.items()}
        Qe, Qo = sp.mirror_bases(n)
        p = Pred(F[0.0], (F[H] - F[-H]) / (2 * H), V[0.0], Qe, Qo)
        p.set_cross((V[H] - V[-H]) / (2 * H))
        ev = lambda M: np.linalg.eigvalsh(M)[::-1].tolist()
        check = []
        G, V1 = sp.gram(F[0.01]), V[0.01]
        for S in (1e4, 1e6, 1e8):
            U = sp.total_capacity(G, V1, S) - sp.total_capacity(Qe.T @ G @ Qe, Qe.T @ V1 @ Qe, S)
            check.append(dict(S=S, U=U, phi=p.total(0.01, S), naive=p.naive_total(0.01, S)))
        res = dict(N=n, layout=enc, seed=seed, T=T, esp=esp, admitted=max(esp.values()) < 1e-8, A=ev(p.A), E=ev(p.E),
                   sigma_1e4=ev(p.both(1e4)[0]), sigma_1e8=ev(p.both(1e8)[0]), odd0=float(np.abs(F[0.0] @ Qo).max()),
                   U_of_x={str(l): [[float(x), p.total(l, x / l ** 2)] for x in XGRID] for l in (0.01, 0.03)}, check_lam001=check)
        json.dump(res, open(f"results/layout_N{n}_{'-'.join(map(str, enc))}_s{seed}.json", "w"))
        print(n, enc, seed, "esp %.1e a %.2e sigma %.2e  U/phi" % (max(esp.values()), res["A"][0], res["sigma_1e8"][0]),
              [round(c["phi"] / c["U"], 4) for c in check], "%.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), [int(a) for a in sys.argv[3:]])
