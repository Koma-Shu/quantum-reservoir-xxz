"""Gap-ratio <r> of the XXZ + central-defect chain vs. defect strength.

Usage:  python scripts/run_level_stats.py --n-sites 13 --out results/level_stats_N13.csv

Reports three columns so the effect of symmetry handling is visible:
  r_even_centre : defect at the true centre, reflection-even block of the S^z sector (correct);
                  Poisson 0.3863, GOE 0.5307 (large-matrix value, Atas et al. 2013)
  r_full_centre : defect at the centre, whole S^z sector (two parity blocks superposed -> biased)
  r_full_legacy : defect at the legacy site (N+1)//2 (no reflection symmetry left)
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np
from scipy.linalg import eigh

from qrc_xxz.hamiltonian import centre_site, legacy_defect_site, parity_blocks, xxz_defect_sector_hamiltonian
from qrc_xxz.level_stats import R_GOE, R_POISSON, gap_ratio, kl_to_references


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sites", type=int, default=13, help="odd number of sites (parity-resolved statistics)")
    ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--lams", type=str, default="0,0.05,0.1,0.2,0.3,0.5,0.7,1,1.5,2,3,5,7.5,10")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    n = args.n_sites
    if n % 2 == 0:
        raise SystemExit("--n-sites must be odd (even chains have no central site / reflection-symmetric defect)")
    nup = n // 2
    lams = [float(x) for x in args.lams.split(",")]
    rows = []
    t0 = time.time()
    print(f"N={n} Nup={nup} Delta={args.Delta}  (Poisson <r>={R_POISSON:.4f}, GOE <r>={R_GOE:.4f})")
    print(f"{'lam':>6} {'r_even_centre':>14} {'r_full_centre':>14} {'r_full_legacy':>14} {'KL_P':>8} {'KL_GOE':>8}")
    for lam in lams:
        Hc, st = xxz_defect_sector_hamiltonian(n, args.J, args.Delta, lam, nup, defect_site=centre_site(n))
        He, _, comm = parity_blocks(Hc, st, n)
        Ee = eigh(He, eigvals_only=True)
        r_even, n_disc = gap_ratio(Ee, return_n_discarded=True)
        r_full = gap_ratio(eigh(Hc, eigvals_only=True))
        Hl, _ = xxz_defect_sector_hamiltonian(n, args.J, args.Delta, lam, nup, defect_site=legacy_defect_site(n))
        r_leg = gap_ratio(eigh(Hl, eigvals_only=True))
        kl_p, kl_g = kl_to_references(Ee)
        rows.append(dict(lam=lam, r_even_centre=r_even, r_full_centre=r_full, r_full_legacy=r_leg, KL_poisson=kl_p, KL_goe=kl_g, n_degenerate_gaps_dropped=n_disc))
        print(f"{lam:6.2f} {r_even:14.4f} {r_full:14.4f} {r_leg:14.4f} {kl_p:8.3f} {kl_g:8.3f}   (exact degeneracies dropped: {n_disc})")
    print(f"done in {time.time() - t0:.1f}s")
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
