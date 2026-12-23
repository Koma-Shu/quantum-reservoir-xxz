"""Per-cell values of the registered grids, as used by the frozen scoring script, plus spectra.

Usage:  OMP_NUM_THREADS=1 PYTHONPATH=REPO/src python3 derive_cells.py REPO OUT DEST.json [sizes]

REPO  root of the reservoir package (read only)
OUT   output directory of the registered run: grid_*.json and cache/ with the feature files
sizes comma-separated chain lengths (default 9,11)

No simulation is run.  The degree-2 unlocking term and its first-order predictor are recomputed from the
cached features by the functions of the registered score.py, exactly as for the verdict.  In addition the
eigenvalues of the raw whitened covariance A of the first-order odd response and of the Schur complement
(S = 1e8, without the noise cross block) are stored per input sequence, and the degree-2 raw-variance law
is copied from the grid files.  DEST.json is the only input of paper_numbers.py and make_figures.py that is not
a published result file.
"""
import argparse, glob, importlib.util, json, sys
from pathlib import Path
import numpy as np

repo, out, dest = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sizes = {int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "9,11").split(",")}
spec = importlib.util.spec_from_file_location("score", repo / "results" / "shot_price_prereg" / "final" / "score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
mod = score.load_study(repo)
sp = mod.sp
systems = score.collect(out, mod, sizes)
res = {name: dict(esp=s["esp"], opposite=s["opposite"], single=s["single"], spectra=[]) for name, s in systems.items()}

for f in sorted(glob.glob(str(out / "grid_*_opposite.json"))):
    j = json.load(open(f))
    cfg = j["config"]
    if cfg["n_sites"] not in sizes:
        continue
    name = f"N{cfg['n_sites']} ({','.join(map(str, cfg['layout']))})" + (f" {cfg['model']}" if cfg.get("model") else "")
    naive = {score.cell_key(r): r["d2"]["naive"][1] for r in j["result"]["rows"]}
    for c in res[name]["opposite"]:
        if c["seed"] == cfg["seed"]:
            c["d2"]["naive"] = naive[(c["lam"], c["S"])]
    a = argparse.Namespace(**{k: v for k, v in cfg.items() if k not in ("layout", "seed", "kind")}, out=out)
    enc, seed, h = tuple(cfg["layout"]), cfg["seed"], cfg["h"]
    load = lambda n: np.load(out / "cache" / f"{mod.tag(a, enc, seed)}_{n}.npz")
    z0, zp, zm = load("zero"), load(f"opposite_{h:+g}"), load(f"opposite_{-h:+g}")
    Qe, Qo = sp.mirror_bases(cfg["n_sites"])
    th = sp.UnlockingFormula(z0["F"], (zp["F"] - zm["F"]) / (2 * h), z0["V"], Qe, Qo)
    res[name]["spectra"].append(dict(seed=seed, a=np.linalg.eigvalsh(th.A)[::-1].tolist(),
                                     sigma=np.linalg.eigvalsh(th.schur(1e8)[0])[::-1].tolist(),
                                     sigma_file=sorted(j["result"]["meta"]["sigma0_large_S"], reverse=True),
                                     e_min=float(np.linalg.eigvalsh(th.E)[0])))
json.dump(res, open(dest, "w"), default=float)
print("written", dest, {k: len(v["opposite"]) for k, v in res.items()})
