"""Scoring of the generality systems with the frozen score.py, plus one correction.

Usage:  OMP_NUM_THREADS=1 PYTHONPATH=REPO/src python3 score_e5.py SCORE_PY OUT REPO [--sizes 7,8] [--json verdict_E5.json]

SCORE_PY is the registered score.py.  It is imported unchanged (its sha256 is checked), and its ``main`` does all
the work: thresholds, cells, formulas and output are the frozen ones.

What is corrected.  ``score.admitted`` looks for the echo-state file of a system with a pattern that contains N,
layout, seed, T and field site but not the model, and takes the first match.  With tfim and randxxz at the same N
and layouts in one output directory, both would be admitted or excluded on the randxxz file.  Here the
file is looked up by its full name, which includes the model.  For the xxz chain the two rules give the same file
when no other model is present.

What needs no correction.  The rank rule of score.py is already "2N+1 for N odd, 2N for N even" in the verdict
row "E1 rank(0)", so N = 8 is scored against 16.  Only the descriptive line "zero-field rank ... (2N+1 = 17)"
prints the odd-N expression for every N; it does not enter a verdict.

What is added.  score.py prints every row it can compute.  Registered for these systems are only E1a, H1, H2
and P3; H3, H4, P4 and the rank at lambda = 0.1 are descriptive.  A closing table lists the registered rows alone,
followed by the numbers of the code checks K2, K4 and K8 that the registration reads from the grid files
(largest odd feature and noise cross block at zero field, rms first-order response of the even features, smallest
total unlocking term and the number of cells below -1e-9).  These lines are printed for every generality system,
admitted or not; they change no verdict.
"""
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path

SCORE_SHA256 = "52b62dfcebd79fba6ac5bee06c3d30e6d37c3652d4c3c7424c01b25ee0879267"
REGISTERED = ("E1 rank(0)", "H1 total", "H1 d2", "H2 total", "H2 d2", "P3")
K8_FLOOR = -1e-9                                                    # registration, Section 4: U > -1e-9 in every cell


def load_score(path):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCORE_SHA256:
        raise SystemExit(f"{path} is not the registered score.py")
    spec = importlib.util.spec_from_file_location("frozen_score", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_admitted(score, study):
    def admitted(out, cfg):
        a = argparse.Namespace(**{k: v for k, v in cfg.items() if k not in ("layout", "seed", "kind")})
        f = Path(out) / f"esp_{study.tag(a, tuple(cfg['layout']), 0)}_opposite.json"
        if not f.exists():
            return None
        d = max(v["300"] for v in json.loads(f.read_text())["result"].values())
        return d < score.TOL["ESP"], d
    return admitted


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    score = load_score(sys.argv[1])
    repo = sys.argv[3]
    score.admitted = make_admitted(score, score.load_study(repo))
    frozen_score, kept, checks = score.score, {}, {}

    def keep(systems):
        res = frozen_score(systems)
        kept.update({n: dict(r) for n, r in res.items()})
        for n, s in systems.items():
            U = [c["total"]["U"] for c in s["opposite"]]
            m = [x for x in s["meta"] if x["kind"] == "opposite"]
            checks[n] = dict(K2_odd=max((x["odd0"] for x in m), default=float("nan")),
                             K2_cross=max((x["noise_cross0"] for x in m), default=float("nan")),
                             K4=max((x["f1_even_rms"] for x in m), default=float("nan")),
                             K8_min=min(U, default=float("nan")), K8_below=sum(u <= K8_FLOOR for u in U), cells=len(U))
        return res
    score.score = keep
    sys.argv = [sys.argv[1], *sys.argv[2:]]
    score.main()
    print("\nRegistered rows of the generality systems (other rows above are descriptive)")
    for name, r in kept.items():
        if len(name.split(" ")) < 3:                                # "N7 (1,3,5)" without a model name: xxz
            continue
        if r["esp"] is None or not r["esp"][0]:
            print(f"   {name}: " + ("no echo-state file, not scored" if r["esp"] is None else f"NOT ADMITTED (distance {r['esp'][1]:.1e})"))
            continue
        print(f"   {name}: " + ", ".join(f"{k} {'n/a' if r[k]['n'] == 0 else 'PASS' if r[k]['fail'] == 0 else 'FAIL'}" for k in REGISTERED))
    print("\nCode checks of the generality systems (opposite field, all seeds)")
    for name, c in checks.items():
        if len(name.split(" ")) < 3:
            continue
        print(f"   {name}: K2 odd features {c['K2_odd']:.1e}, noise cross block {c['K2_cross']:.1e}; K4 even response rms {c['K4']:.1e}; "
              f"K8 smallest U {c['K8_min']:.3e}, cells at or below {K8_FLOOR:g}: {c['K8_below']} of {c['cells']}")


if __name__ == "__main__":
    main()
