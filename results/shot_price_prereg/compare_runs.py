"""Compare JSON files of a rerun with the committed ones, number by number.

Usage: python compare_runs.py NEW_DIR COMMITTED_DIR [atol] [rtol]     (defaults 1e-6, 1e-6)
A number agrees if |new - old| <= atol + rtol * max(|new|, |old|).  Timing fields and the config block are ignored.
Exit code 1 if any number disagrees or no file could be compared.  Fields present on one side only are listed, not failed.
"""
import json, math, sys
from pathlib import Path

SKIP = {"wall", "seconds", "seconds_sim", "sec_per_sim", "sec", "config"}


def walk(a, b, path, pairs, notes):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            if k in SKIP:
                continue
            if k in a and k in b:
                walk(a[k], b[k], f"{path}/{k}", pairs, notes)
            else:
                notes.add(f"field {k} only in the {'new' if k in a else 'committed'} file")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            pairs.append((math.inf, path))
        for x, y in zip(a, b):
            walk(x, y, path + "/*", pairs, notes)
    elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
        if math.isnan(a) and math.isnan(b) or a == b:
            pairs.append((0.0, path))
        else:
            d = abs(a - b)
            pairs.append((math.inf if math.isnan(d) else d / (ATOL + RTOL * max(abs(a), abs(b))), path))
    else:
        pairs.append((0.0 if a == b else math.inf, path))


new, old = Path(sys.argv[1]), Path(sys.argv[2])
ATOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
RTOL = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6
n = bad = 0
for f in sorted(new.glob("*.json")):
    g = old / f.name
    if not g.exists():
        print(f"{f.name}: no committed file")
        continue
    pairs, notes = [], set()
    walk(json.loads(f.read_text()), json.loads(g.read_text()), "", pairs, notes)
    worst = max(pairs)
    n += 1
    bad += worst[0] > 1
    print(f"{f.name}: {len(pairs)} values, worst deviation {worst[0]:.2g} of the tolerance ({worst[1]}) {'FAIL' if worst[0] > 1 else 'ok'}")
    for t in sorted(notes):
        print("   ", t)
print(f"{n} files compared, {bad} outside the tolerance")
sys.exit(1 if bad or not n else 0)
