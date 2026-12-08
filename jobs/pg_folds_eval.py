#!/usr/bin/env python3
"""Score feature sets on ProteinGym's own cross-validation folds, the folds its supervised benchmark ranks methods on.

ProteinGym ships every assay's single substitutions with three prescribed 5-fold assignments: fold_random_5 (mutations
dealt at random), fold_modulo_5 (positions dealt by their index modulo 5) and fold_contiguous_5 (five contiguous
stretches of the sequence). This script reads those columns from the converted table (proteingym/pg_to_table.py,
row i = row_id i of the prepared dataset), so a model here is trained and tested on exactly the rows the published
methods were. Nothing of the agent is used or changed; the model is gbt_eval's GBT with its settings.

fit:   one assay, one scheme, one feature set: for each fold, fit on the other four with each seed and predict the
       fold; saves pg_<dataset>_<scheme>_<set>.npy (rows x seeds, NaN where a row is not usable).
score: every saved prediction of the out-dir, scored on the ensemble (mean over seeds): Spearman pooled over all
       folds and the mean of the five per-fold Spearmans, a 95% CI that resamples mutated positions, and the paired
       difference to a baseline set on the same resamples. The sets of one assay and scheme are scored on the rows
       all of them predict (a family can lack a few rows); how many were left out is recorded.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from prepared_data import load_dataset, read_annotated, read_groups
from gbt_eval import GBT_SETTINGS, fit_predict
from mutagent.tools.tasks import spearman

SCHEMES = ("fold_random_5", "fold_modulo_5", "fold_contiguous_5")


def read_folds(table: str | Path, rows: list[dict], scheme: str) -> np.ndarray:
    """Fold of every annotated row, from the converted ProteinGym table; its row i must be row_id i, same mutation."""
    with open(table, encoding="utf-8", newline="") as handle:
        pg = list(csv.DictReader(handle))
    folds = np.full(len(rows), -1)
    for i, r in enumerate(rows):
        k = int(r["row_id"])
        if k >= len(pg) or pg[k]["mutant"] != r["mut"]:
            raise ValueError(f"row_id {k}: {r['mut']} in the prepared rows, "
                             f"{pg[k]['mutant'] if k < len(pg) else 'nothing'} in {table}")
        if r["label"] not in ("", None) and abs(float(pg[k]["DMS_score"]) - float(r["label"])) > 1e-9:
            raise ValueError(f"row_id {k} ({r['mut']}): label {r['label']} vs DMS_score {pg[k]['DMS_score']}")
        folds[i] = int(pg[k][scheme])
    return folds


def run_fit(args: argparse.Namespace) -> None:
    families = args.feature_set.split("+")
    data = load_dataset(args.prepared, args.feature_dir, args.dataset, families)
    X = np.concatenate([data["blocks"][f] for f in families], axis=1).astype(np.float32)
    y, keep = data["y"], data["keep"]
    folds = read_folds(args.fold_table, data["rows"], args.scheme)[keep]
    seeds = [args.seed + i for i in range(args.seeds)]
    jobs = [(k, s) for k in sorted(set(folds)) for s in seeds]
    preds = Parallel(n_jobs=args.n_jobs)(delayed(fit_predict)(X[folds != k], y[folds != k], X[folds == k], s, args.n_trees)
                                         for k, s in jobs)
    out = np.full((len(data["rows"]), len(seeds)), np.nan)
    for (k, s), p in zip(jobs, preds):
        out[keep[folds == k], seeds.index(s)] = p
    path = Path(args.out_dir) / f"pg_{args.dataset}_{args.scheme}_{args.feature_set}.npy"
    np.save(path, out)
    ens = out[keep].mean(axis=1)
    per_fold = [spearman(ens[folds == k], y[folds == k]) for k in sorted(set(folds))]
    print(json.dumps({"dataset": args.dataset, "scheme": args.scheme, "set": args.feature_set, "rows": int(len(y)),
                      "fold_sizes": [int((folds == k).sum()) for k in sorted(set(folds))],
                      "spearman_pooled": spearman(ens, y), "spearman_fold_mean": float(np.mean(per_fold))}), flush=True)


def _score(pred: np.ndarray, y: np.ndarray, folds: np.ndarray, rows: np.ndarray | None = None) -> tuple[float, float]:
    """Pooled and fold-mean Spearman of the rows given (all rows when None)."""
    if rows is None:
        rows = np.arange(len(y))
    p, t, f = pred[rows], y[rows], folds[rows]
    return spearman(p, t), float(np.mean([spearman(p[f == k], t[f == k]) for k in np.unique(f)]))


def run_score(args: argparse.Namespace) -> None:
    out = {}
    for path in sorted(Path(args.out_dir).glob("pg_*.npy")):
        stem = path.stem[3:]
        scheme = next(s for s in SCHEMES if f"_{s}_" in stem)
        dataset, feature_set = stem.split(f"_{scheme}_")
        rows = read_annotated(Path(args.prepared_root) / dataset)
        pred = np.load(path)
        ok = np.isfinite(pred).all(axis=1)
        idx = np.where(ok)[0]
        y = np.array([float(rows[i]["label"]) for i in idx])
        folds = read_folds(Path(args.table_dir) / f"{dataset}.csv", rows, scheme)[idx]
        _, groups = read_groups(Path(args.table_dir) / f"{dataset}_positions.tsv")
        position = np.array([groups[rows[i]["row_id"]] for i in idx])
        out.setdefault(dataset, {}).setdefault(scheme, {})[feature_set] = {
            "pred": pred[idx].mean(axis=1), "y": y, "folds": folds, "position": position, "row_ids": idx}
    rng = np.random.default_rng(args.seed)
    report = {}
    for dataset, by_scheme in out.items():
        for scheme, sets in by_scheme.items():
            common = sorted(set.intersection(*(set(v["row_ids"].tolist()) for v in sets.values())))
            n_rows = len(read_annotated(Path(args.prepared_root) / dataset))
            for v in sets.values():
                at = np.isin(v["row_ids"], common)
                for key in ("pred", "y", "folds", "position", "row_ids"):
                    v[key] = v[key][at]
            first = next(iter(sets.values()))
            members = [np.where(first["position"] == g)[0] for g in np.unique(first["position"])]
            samples = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                       for _ in range(args.resamples)]
            boots = {fs: np.array([_score(v["pred"], v["y"], v["folds"], s) for s in samples]) for fs, v in sets.items()}
            entry = {}
            for fs, v in sets.items():
                pooled, fold_mean = _score(v["pred"], v["y"], v["folds"])
                b = boots[fs]
                entry[fs] = {"pooled": pooled, "fold_mean": fold_mean, "n": int(len(v["y"])), "left_out": n_rows - len(common),
                             "pooled_ci": np.percentile(b[:, 0], [2.5, 97.5]).tolist(),
                             "fold_mean_ci": np.percentile(b[:, 1], [2.5, 97.5]).tolist()}
                if args.baseline in sets and fs != args.baseline:
                    d = b - boots[args.baseline]
                    base = _score(sets[args.baseline]["pred"], v["y"], v["folds"])
                    entry[fs]["vs_baseline"] = {"pooled": pooled - base[0], "pooled_ci": np.percentile(d[:, 0], [2.5, 97.5]).tolist(),
                                                "fold_mean": fold_mean - base[1], "fold_mean_ci": np.percentile(d[:, 1], [2.5, 97.5]).tolist()}
            report.setdefault(dataset, {})[scheme] = entry
    Path(args.report).write_text(json.dumps(report, indent=1))
    print(f"scored {sum(len(s) for d in report.values() for s in d.values())} predictions of {len(report)} assays -> {args.report}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["fit", "score"])
    parser.add_argument("--prepared", default="", help="fit: the agent-prepared dataset folder")
    parser.add_argument("--feature-dir", default="")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--fold-table", default="", help="fit: the converted ProteinGym table with the fold columns")
    parser.add_argument("--scheme", choices=SCHEMES)
    parser.add_argument("--feature-set", default="", help="families joined by '+'")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", type=int, default=10, help="fit: seeds averaged, seed .. seed + seeds - 1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--n-trees", type=int, default=GBT_SETTINGS["n_estimators"], help="only for smoke tests")
    parser.add_argument("--prepared-root", default="", help="score: folder holding every assay's prepared folder")
    parser.add_argument("--table-dir", default="", help="score: folder of the converted tables and position tables")
    parser.add_argument("--baseline", default="esm+saafec")
    parser.add_argument("--resamples", type=int, default=500)
    parser.add_argument("--report", default="", help="score: JSON written here")
    return parser.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_fit(a) if a.mode == "fit" else run_score(a)
