"""Keep only the columns of a new descriptor library that the existing families do not already carry.

Used before a new library (e.g. another lab's features) joins a category: a column is dropped when it is
constant, when it is nearly identical (|Pearson r| >= threshold) to any existing column, or when it
duplicates an earlier kept column of the same new family. Labels are never used, so this step cannot leak
the target.
"""
from __future__ import annotations

import numpy as np


def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    std = X.std(axis=0)
    ok = std > 1e-12
    Z = np.zeros_like(X)
    Z[:, ok] = (X[:, ok] - X[:, ok].mean(axis=0)) / std[ok]
    return Z, ok


def redundant_columns(new: np.ndarray, existing: np.ndarray, threshold: float = 0.95) -> list[dict]:
    """One record per column of `new`: kept, or why it was dropped (constant / existing / within)."""
    n = len(new)
    Zn, ok_new = _standardize(new)
    Ze, _ = _standardize(existing)
    vs_existing = np.abs(Zn.T @ Ze) / n                  # constant columns give 0
    best_existing = vs_existing.argmax(axis=1) if Ze.shape[1] else np.zeros(Zn.shape[1], int)
    records, kept = [], []
    for j in range(Zn.shape[1]):
        r_existing = float(vs_existing[j, best_existing[j]]) if Ze.shape[1] else 0.0
        if not ok_new[j]:
            records.append({"column": j, "status": "constant"})
            continue
        if r_existing >= threshold:
            records.append({"column": j, "status": "existing", "match": int(best_existing[j]), "r": round(r_existing, 4)})
            continue
        if kept:
            within = np.abs(Zn[:, kept].T @ Zn[:, j]) / n
            k = int(within.argmax())
            if within[k] >= threshold:
                records.append({"column": j, "status": "within", "match": kept[k], "r": round(float(within[k]), 4)})
                continue
        kept.append(j)
        records.append({"column": j, "status": "kept", "max_r_existing": round(r_existing, 4)})
    return records
