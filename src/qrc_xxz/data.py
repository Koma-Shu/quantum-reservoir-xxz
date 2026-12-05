"""UCI Robot Execution Failures dataset (Lopes & Camarinha-Matos, 1999).

Each record is a label line followed by 15 lines of 6 tab-separated integers (Fx Fy Fz Tx Ty Tz)
and two blank lines (18 lines per record).  ``lp5.data`` has 164 records in 5 classes.

Download with ``scripts/download_data.sh`` (source: https://archive.ics.uci.edu/dataset/138).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "robot+execution+failures" / "lp5.data"
UCI_URL = "https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip"


def load_robot_failures(path: str | Path = DEFAULT_PATH, normalise: str | None = None):
    """Return ``(sequences, labels)`` with ``sequences`` of shape (n_samples, 15, 6).

    ``normalise``:
        ``None``       — raw integers (what the legacy code used despite its function name)
        ``'global'``   — divide every channel by the global max |value| (keeps angles small)
        ``'channel'``  — z-score each of the 6 channels over all samples and time steps
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_data.sh first")
    lines = path.read_text().splitlines()
    labels, seqs = [], []
    i = 0
    while i < len(lines):
        label = lines[i].strip()
        if label and not label.split("\t")[0].lstrip("-").isdigit():
            block = lines[i + 1:i + 16]
            rows = [list(map(int, l.strip().split("\t"))) for l in block]
            if len(rows) != 15 or any(len(r) != 6 for r in rows):
                raise ValueError(f"malformed record '{label}' at line {i + 1}: expected 15 rows x 6 values")
            seqs.append(rows)
            labels.append(label)
            i += 16
        else:
            i += 1
    X = np.asarray(seqs, dtype=float)
    y = np.asarray(labels)
    if normalise == "global":
        X = X / np.abs(X).max()
    elif normalise == "channel":
        mu = X.mean(axis=(0, 1), keepdims=True)
        sd = X.std(axis=(0, 1), keepdims=True)
        X = (X - mu) / np.where(sd > 0, sd, 1.0)
    elif normalise is not None:
        raise ValueError(f"unknown normalise={normalise!r}")
    return X, y
