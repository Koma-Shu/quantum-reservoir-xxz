# Reproducing the study

Run everything from the repository root with `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src`.
The committed results were made with Python 3.13, numpy 2.5.3, scipy 1.18.1 and scikit-learn 1.9.1 (`requirements-lock.txt` in this folder).
D stands for `results/shot_price_prereg`.

## 1. Tables, numbers and figures of the paper (no simulation, seconds)

    mkdir -p work && cp -r D/paper/* work/ && cd work
    python paper_numbers.py .. derived > numbers.txt      # also writes the table bodies in gen/
    python make_figures.py .. derived                     # writes figs/

`paper/derived/*.json` holds per-cell values computed by `derive_cells.py` from the raw files and the feature cache.
The lines of `paper_numbers.py` marked as carried over (pilot, rank condition, audit) are fixed text. Their sources are
`pilot/`, `../shot_price_additions/rank_condition/` and `audit/out/`.

## 2. The verdict

`final/score.py` needs, besides the committed JSON files, the simulated features (`cache/*.npz`, 378 MB).
**They are not in this repository.** Without them the script stops with "missing cache file".
The simulation commands of Section 12 of `PREREGISTRATION.md` rebuild them (about half an hour on 4 cores for what the scorer needs). For the scorer it is enough to run the grids with `--kinds opposite`:

    S="python scripts/shot_price_study.py OUT --confirmatory --stage grid --kinds opposite"
    $S --n-sites 9 --layout 1,3,5,7 --layout 0,2,4,6,8 --layout 0,1,7,8 --seeds 0,1,2
    $S --n-sites 11 --lams 0.003,0.01,0.03,0.1 --layout 1,3,5,7,9 --layout 0,2,4,6,8,10 --seeds 0,1,2
    $S --n-sites 11 --lams 0.003,0.01,0.03,0.1 --layout 0,1,2,8,9,10 --seeds 0,1

Then compare, put the committed JSON files next to the new cache, and score:

    python D/compare_runs.py OUT D/main
    cp D/main/*.json OUT/
    python D/final/score.py OUT . --sizes 9,11

The generality systems (`ext/`) work the same way; their commands are in Section 14 of the registration.

## 3. What agreement to expect

- Reruns are not always bit-identical. Features differ by about 1e-14 between machines, and capacities by up to about 5e-7. `compare_runs.py` uses the tolerance 1e-6 (absolute) plus 1e-6 (relative).
- In a rerun from a fresh clone every verdict row came out the same. The printed worst error of one row changed (H1 degree 2 of the non-admitted layout (0,1,2,8,9,10): 1.6e-5 against 3.9e-5, threshold 0.02).
- The hashes in `main/cache_sha256.txt` and `ext/cache_sha256.txt` identify the original cache files. Each file also stores its run time, so a rebuilt file has another hash even when the features are equal. Use `compare_runs.py` instead.

## 4. Versions of the code

- The hashes in the registration refer to commit `91bc2f5`. Check out that commit to verify them.
- The amendment (Section 14) replaced `shot_price.py`, `shot_price_study.py` and `test_shot_price.py` before the generality runs. `final/score.py` was not changed.

## 5. Pilot and small checks

    python scripts/shot_price_study.py OUT --stage grid --both-signs --n-sites 5 --layout 1,3 --layout 0,2,4 --seeds 0,1
    python scripts/shot_price_study.py OUT --stage grid --both-signs --n-sites 7 --layout 1,3,5 --layout 0,2,4,6 --seeds 0,1
    python scripts/shot_price_study.py OUT --stage sld --kinds opposite --n-sites 5 --layout 1,3 --layout 0,2,4
    python scripts/shot_price_study.py OUT --stage grid --memoryless --both-signs --kinds opposite --n-sites 5 --layout 1,3 --seeds 0
    python scripts/shot_price_study.py OUT --stage grid --confirmatory --kinds opposite --n-sites 9 --layout 1,3,5,7 --seeds 0 --lams 0.01,0.03 --h 0.001

- The options of every run are in the `config` block of its JSON file.
- The fourth command is the memoryless example in which nothing is unlocked (`pilot/memoryless_scalar/`).
- The last command is the step-size check (`../shot_price_additions/step_size/`; also with `--h 0.002` and `0.006`).
- `pilot/sld_*.json` come from an earlier version of the script and lack some fields that the current one writes.

## 6. Files that are cited but not included

- `theory_final.md` (the theory note; its hash is in the README), `numerics/pilot.md`, `numerics_check/check.md` and the files under `check/` named in `EXTENSIONS.md`.
- `EXTENSIONS.md` also quotes hashes of superseded versions of scripts that were never committed. The registered `test_score_exact.py` is the version with the hash given in `PREREGISTRATION.md`.
- `audit/circuit_mp.py` needs `gmpy2` (`pip install -e ".[audit]"`).
