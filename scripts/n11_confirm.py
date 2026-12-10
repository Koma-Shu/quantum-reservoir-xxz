"""N=11 check of the defect-neighbourhood rule with several layouts per class and more input sequences.

All layouts have 5 input sites, are mirror-asymmetric (full feature rank) and keep the centre defect
(site 5) on a non-input site. Classes:
  P: both neighbours of the defect (4 and 6) are inputs
  Q: exactly one neighbour is an input
  R: no neighbour is an input
For each (layout, lambda, seed) the readout features are saved, so the capacities can be re-scored
with several estimators afterwards (``--analyse``):
  std   : 70/30 train/test split (project convention)
  xfit  : two-fold cross-fitting (70/30 and 30/70 with the test block first), averaged
  and both for delay windows 1..8 and 0..8.

Run:      python scripts/n11_confirm.py --workers 4
Analyse:  python scripts/n11_confirm.py --analyse --tag cloud
          (scores the feature files present on this machine, writes results/n11_confirm/capacities_<tag>.json,
           and summarises all capacities_*.json, so results from several machines can be merged via git)
Subset (e.g. to split between machines): --layouts P1,P2  --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N, DEFECT, DELTA, TAU, THETA, T = 11, 5, 0.5, 1.0, 1.0, 2000
LAYOUTS = {
    "P1": (0, 2, 4, 6, 8),
    "P2": (0, 4, 6, 7, 9),
    "P3": (1, 4, 6, 8, 9),
    "Q1": (1, 3, 4, 7, 9),
    "Q2": (0, 2, 4, 7, 9),
    "Q3": (0, 3, 6, 8, 9),
    "R1": (0, 2, 3, 7, 8),
    "R2": (1, 2, 7, 9, 10),
}
LAMS = (0.0, 0.3, 1.0)
SEEDS = tuple(range(6))
OUT = Path("results/n11_confirm")
FEAT = OUT / "features"
MAX_DELAY, WASHOUT, ALPHA = 8, 100, 1e-3


def _check_layouts():
    for name, s in LAYOUTS.items():
        assert DEFECT not in s and len(s) == 5, name
        assert set(s) != {N - 1 - i for i in s}, f"{name} is mirror symmetric"
        nb = sum(x in s for x in (DEFECT - 1, DEFECT + 1))
        assert nb == {"P": 2, "Q": 1, "R": 0}[name[0]], name


def run_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from qrc_xxz.reservoir import ExactResetQRC
    from qrc_xxz.tasks import iid_uniform_input
    name, lam, seed = job
    enc = LAYOUTS[name]
    u = iid_uniform_input(T, seed=seed)
    q = ExactResetQRC(n_sites=N, Delta=DELTA, lam=lam, tau=TAU, theta=THETA, encoded_sites=enc,
                      defect_site=DEFECT, encode_axis="x", readout=("x", "y", "z", "zz"))
    t0 = time.time()
    F = q.transform_sequence(np.repeat(u[:, None], len(enc), axis=1))
    np.savez_compressed(FEAT / f"{name}_lam{lam:g}_s{seed}.npz", F=F, u=u)
    return dict(layout=name, lam=lam, seed=seed, secs=time.time() - t0)


# ---------------------------------------------------------------- analysis
def _legendre_targets(u, max_delay, min_delay):
    """Degree-2 targets (normalised Legendre for u ~ U[-1,1]) with delays min_delay..max_delay."""
    ks = range(min_delay, max_delay + 1)
    tg = {}
    for k1, k2 in itertools.combinations_with_replacement(ks, 2):
        a, b = np.roll(u, k1), np.roll(u, k2)
        if k1 == k2:
            y = np.sqrt(5) * 0.5 * (3 * a ** 2 - 1)
        else:
            y = 3 * a * b
        tg[(k1, k2)] = y
    return tg


def _cap(Fz_tr, y_tr, Fz_te, y_te):
    A = Fz_tr.T @ Fz_tr + ALPHA * np.eye(Fz_tr.shape[1])
    # ridge with unpenalised intercept: centre y on train mean
    w = np.linalg.solve(A, Fz_tr.T @ (y_tr - y_tr.mean()))
    pred = Fz_te @ w + y_tr.mean()
    c = 1 - np.mean((y_te - pred) ** 2) / np.var(y_te)
    return float(np.clip(c, 0.0, 1.0))


def capacities(F, u, min_delay):
    kmax = MAX_DELAY
    tg = _legendre_targets(u, kmax, min_delay)
    sl = slice(kmax + WASHOUT, None)
    F, tg = F[sl], {k: v[sl] for k, v in tg.items()}
    n = len(F)
    ntr = int(0.7 * n)
    splits = {"std": (np.arange(ntr), np.arange(ntr, n)),
              "rev": (np.arange(n - ntr, n), np.arange(0, n - ntr))}
    out = {}
    for sname, (tr, te) in splits.items():
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-12
        Ftr, Fte = (F[tr] - mu) / sd, (F[te] - mu) / sd
        caps = {k: _cap(Ftr, y[tr], Fte, y[te]) for k, y in tg.items()}
        out[sname] = dict(IPC2=sum(caps.values()),
                          same=sum(c for (a, b), c in caps.items() if a == b),
                          cross=sum(c for (a, b), c in caps.items() if a != b),
                          d0=sum(c for (a, b), c in caps.items() if a == 0))
    out["xfit"] = {k: 0.5 * (out["std"][k] + out["rev"][k]) for k in out["std"]}
    return out


def analyse(tag):
    """Score every saved feature file here, write capacities_<tag>.json, then summarise all capacities_*.json."""
    rows = []
    for f in sorted(FEAT.glob("*.npz")):
        name, lamtag, stag = f.stem.split("_")
        lam, seed = float(lamtag[3:]), int(stag[1:])
        d = np.load(f)
        F, u = d["F"], d["u"]
        Fs = (F - F.mean(0)) / (F.std(0) + 1e-12)
        rank = int(np.linalg.matrix_rank(Fs[WASHOUT:], tol=1e-8 * np.sqrt(len(Fs))))
        rec = dict(layout=name, cls=name[0], lam=lam, seed=seed, rank=rank, n_feat=F.shape[1])
        for md in (1, 0):
            for est, v in capacities(F, u, md).items():
                for q, x in v.items():
                    rec[f"{est}_k{md}_{q}"] = x
        rows.append(rec)
        print(f.stem, rank, round(rec['std_k1_IPC2'], 3), flush=True)
    (OUT / f"capacities_{tag}.json").write_text(json.dumps(rows, indent=0))
    merged = {}
    for f in sorted(OUT.glob("capacities_*.json")):  # results from other machines
        for r in json.loads(f.read_text()):
            merged[(r["layout"], r["lam"], r["seed"])] = r
    summarize(list(merged.values()))


def summarize(rows):
    def se(x):
        return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    base = {(r["layout"], r["seed"]): r for r in rows if r["lam"] == 0.0}
    keys = [f"{e}_k{m}_{q}" for e in ("std", "xfit") for m in (1, 0) for q in ("IPC2", "cross", "same")]
    lines = ["layout,cls,lam,n,rank," + ",".join(f"d_{k},se_{k}" for k in keys)]
    cls_d = {}
    for name in LAYOUTS:
        for lam in LAMS[1:]:
            rs = [r for r in rows if r["layout"] == name and r["lam"] == lam and (name, r["seed"]) in base]
            if not rs:
                continue
            vals = []
            for k in keys:
                d = np.array([r[k] - base[(name, r["seed"])][k] for r in rs])
                vals += [f"{d.mean():+.4f}", f"{se(d):.4f}"]
                cls_d.setdefault((name[0], lam, k), []).append(d.mean())
            ranks = sorted({r["rank"] for r in rs} | {base[(name, r["seed"])]["rank"] for r in rs})
            lines.append(f"{name},{name[0]},{lam},{len(rs)},{'/'.join(map(str, ranks))}," + ",".join(vals))
    (OUT / "summary.csv").write_text("\n".join(lines) + "\n")
    # class level: mean over layouts, SE over layouts
    cl = ["cls,lam,n_layouts," + ",".join(f"{k},se_layouts" for k in keys)]
    for c in "PQR":
        for lam in LAMS[1:]:
            v = [cls_d.get((c, lam, k), []) for k in keys]
            if not v[0]:
                continue
            cl.append(f"{c},{lam},{len(v[0])}," + ",".join(f"{np.mean(x):+.4f},{se(np.array(x)):.4f}" for x in v))
    (OUT / "class_summary.csv").write_text("\n".join(cl) + "\n")
    print("\n".join(lines)); print(); print("\n".join(cl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--layouts", default=",".join(LAYOUTS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--tag", default="local", help="name of capacities_<tag>.json written by --analyse")
    a = ap.parse_args()
    _check_layouts()
    FEAT.mkdir(parents=True, exist_ok=True)
    if a.analyse:
        analyse(a.tag); return
    names, seeds = a.layouts.split(","), [int(s) for s in a.seeds.split(",")]
    # seed-major order so that complete seeds accumulate first
    jobs = [(n, lam, s) for s in seeds for n in names for lam in LAMS
            if not (FEAT / f"{n}_lam{lam:g}_s{s}.npz").exists()]
    print(f"{len(jobs)} jobs to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(run_job, jobs), 1):
            print(f"  {i}/{len(jobs)} {r['layout']} lam={r['lam']} s={r['seed']} {r['secs']:.0f}s "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
