"""Load a dataset prepared and featurized by the agent (mutagent/tools/prepare.py, featurize.py).

prepared/<dataset>/mutations_annotated.tsv gives the rows (labels in "label", chains in pdb + chain) and
features/<dataset>/X_<dataset>_<family>.npy one matrix per family in the same row order, NaN rows where a row
could not be featurized. A row is used when it is mapped, has a label and has finite values in every requested
family; `keep` lists those rows (indices into the annotated table), and every array returned covers only them.
Groups are protein chains, or the groups of a group table: sequence-identity clusters keyed by chain, or, for a
deep mutational scan of one protein, position groups keyed by row.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def read_annotated(prepared: str | Path) -> list[dict]:
    with open(Path(prepared) / "mutations_annotated.tsv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_groups(path: str | Path) -> tuple[str, dict[str, str]]:
    """A group table, and what its first column keys the groups by. "chain" is the usual one: the
    sequence-identity clusters of prepared_clusters.py, one group per protein chain. "row_id" keys them by row
    instead, which is what a deep mutational scan needs -- it is one protein scanned position by position, so
    every row shares a chain and grouping by chain would leave a single group."""
    lines = Path(path).read_text().splitlines()
    key = lines[0].split("\t")[0].strip() if lines else "chain"
    return key, dict(line.split("\t")[:2] for line in lines[1:] if line.strip())


def train_rows(official_split: str | Path | None) -> set[int] | None:
    """Row ids of the training part of an official split (official_split.json written by prepare), or None."""
    if not official_split:
        return None
    return {int(i) for i in json.loads(Path(official_split).read_text())["train"]}


def load_dataset(prepared: str | Path, feature_dir: str | Path, dataset: str, families: list[str],
                 clusters: str | Path | None = None, exclude_chains: set[str] | None = None, require_label: bool = True,
                 rows_wanted: set[int] | None = None) -> dict:
    """rows_wanted: only these row ids are used (the training rows of a dataset with an official blind test, so that
    selection and cross-validation never see the blind rows)."""
    rows = read_annotated(prepared)
    raw = {f: np.load(Path(feature_dir) / f"X_{dataset}_{f}.npy") for f in families}
    for f, X in raw.items():
        if len(X) != len(rows):
            raise ValueError(f"{f}: {len(X)} feature rows for {len(rows)} annotated rows")
    chains = np.array([f"{r['pdb']}_{r['chain']}" for r in rows])
    keep = np.array([r["status"] == "mapped" and (not require_label or r["label"] not in ("", None)) for r in rows])
    for X in raw.values():
        keep &= np.isfinite(X).all(axis=1)
    if exclude_chains:
        keep &= ~np.isin(chains, sorted(exclude_chains))
    if rows_wanted is not None:
        keep &= np.array([int(r["row_id"]) in rows_wanted for r in rows])
    idx = np.where(keep)[0]
    out = {"keep": idx, "rows": rows, "blocks": {f: X[idx].astype(np.float64) for f, X in raw.items()},
           "y": np.array([float(rows[i]["label"]) if rows[i]["label"] not in ("", None) else np.nan for i in idx]),
           "chains": chains[idx]}
    if clusters:
        key, cmap = read_groups(clusters)
        keyed = np.array([r["row_id"] for r in rows])[idx] if key == "row_id" else out["chains"]
        missing = sorted(set(keyed) - set(cmap))
        if missing:
            raise ValueError(f"{key}s without a group: {missing[:10]}")
        out["clusters"] = np.array([cmap[k] for k in keyed])
    return out
