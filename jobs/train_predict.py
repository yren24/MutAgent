#!/usr/bin/env python3
"""Final model and prediction mode of MutAgent.

train    GBT with the settings of gbt_eval.py on every usable row of a prepared, featurized dataset, one
         model per seed (default 10), using the given families concatenated in the given order. The model folder
         holds gbt_seed<s>.joblib and model.json (families, column counts, training dataset and rows, label
         definition, settings), so predictions can be traced back to the data and code that made them.
predict  The ensemble mean and standard deviation over the seeds for every row of another prepared dataset (labels
         not needed). Rows without features are kept in the output with an empty prediction and the reason.

Classification (train --classes -1,0,1): GradientBoostingClassifier with the same settings. Predictions are the class
with the highest mean probability over the seeds, its probability's standard deviation over the seeds, and the mean
probability of every class (columns p<class>).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor

import sys

for _root in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):   # mutagent/ next to or above
    if (_root / "mutagent").is_dir():
        sys.path.insert(0, str(_root))
        break
from mutagent.tools.tasks import make_model  # noqa: E402
from prepared_data import load_dataset, read_annotated  # noqa: E402

GBT_SETTINGS = dict(n_estimators=4000, learning_rate=0.01, max_depth=7, min_samples_split=5, subsample=0.5, max_features="sqrt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--families", help="train: comma-separated families, in the order the columns are stacked")
    parser.add_argument("--exclude-chains", default="", help="train: chains to leave out (comma list)")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trees", type=int, default=GBT_SETTINGS["n_estimators"], help="only for smoke tests")
    parser.add_argument("--n-jobs", type=int, default=5)
    parser.add_argument("--out", help="predict: output TSV")
    parser.add_argument("--classes", default="", help="train: comma-separated class labels for a classification task")
    parser.add_argument("--antisymmetric", action="store_true", help="train, regression: add the reverse of every mutation")
    parser.add_argument("--decision", choices=["argmax", "prior"], default="argmax",
                        help="train, classification: prior = class probabilities divided by the training class frequencies")
    return parser.parse_args()


def fit(X: np.ndarray, y: np.ndarray, seed: int, n_trees: int, classes: tuple = (), balance: bool = False):
    if classes:
        return make_model("gbt_classifier", {**GBT_SETTINGS, "n_estimators": n_trees}, seed, classes, balance).fit(X, y)
    return GradientBoostingRegressor(**{**GBT_SETTINGS, "n_estimators": n_trees}, random_state=seed).fit(X, y)


def train(args: argparse.Namespace) -> None:
    families = args.families.split(",")
    exclude = {c for c in args.exclude_chains.split(",") if c}
    data = load_dataset(args.prepared, args.feature_dir, args.dataset, families, exclude_chains=exclude)
    X = np.concatenate([data["blocks"][f] for f in families], axis=1).astype(np.float32)
    y = np.asarray(data["y"], float)
    seeds = [args.seed + i for i in range(args.seeds)]
    classes = tuple(float(c) for c in args.classes.split(",") if c)
    if args.antisymmetric:
        if classes:
            raise SystemExit("--antisymmetric is for regression (ddG) labels")
        from feature_inversion import invert
        X = np.concatenate([X, np.concatenate([invert(f, data["blocks"][f]) for f in families], axis=1).astype(np.float32)])
        y = np.concatenate([y, -y])
    balance = bool(classes) and args.decision == "prior"
    models = Parallel(n_jobs=args.n_jobs)(delayed(fit)(X, y, s, args.n_trees, classes, balance) for s in seeds)
    out = Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    for s, m in zip(seeds, models):
        joblib.dump(m, out / f"gbt_seed{s}.joblib", compress=3)
    report = json.loads((Path(args.prepared) / "prepare_report.json").read_text())
    meta = {"families": families, "columns": {f: int(data["blocks"][f].shape[1]) for f in families}, "seeds": seeds,
            "settings": {**GBT_SETTINGS, "n_estimators": args.n_trees}, "training_dataset": args.dataset,
            "training_rows": int(len(data["y"])), "excluded_chains": sorted(exclude), "label": report.get("label", {}),
            "training_rows_sha1": hashlib.sha1(",".join(map(str, data["keep"])).encode()).hexdigest(),
            "task": "classification" if classes else "regression", "classes": list(classes),
            "decision": args.decision if classes else None, "antisymmetric": bool(args.antisymmetric),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"trained {len(models)} models on {len(data['y'])} rows of {args.dataset} with {families} -> {out}")


def predict(args: argparse.Namespace) -> None:
    meta = json.loads((Path(args.model_dir) / "model.json").read_text())
    families = meta["families"]
    data = load_dataset(args.prepared, args.feature_dir, args.dataset, families, require_label=False)
    for f in families:
        if data["blocks"][f].shape[1] != meta["columns"][f]:
            raise SystemExit(f"{f}: {data['blocks'][f].shape[1]} columns, the model was trained with {meta['columns'][f]}")
    X = np.concatenate([data["blocks"][f] for f in families], axis=1).astype(np.float32)
    classes = meta.get("classes", [])
    preds = np.array([joblib.load(Path(args.model_dir) / f"gbt_seed{s}.joblib").predict(X) for s in meta["seeds"]]) if len(X) else np.zeros((0, 0))
    if classes:   # seeds x rows x classes: the most probable class, its probability's sd over seeds, every class probability
        mean = preds.mean(axis=0) if len(X) else np.zeros((0, len(classes)))
        best = np.argmax(mean, axis=1)
        by_row = {int(i): (f"{classes[best[k]]:g}", f"{preds[:, k, best[k]].std():.4f}", [f"{p:.4f}" for p in mean[k]])
                  for k, i in enumerate(data["keep"])}
    else:
        by_row = {int(i): (f"{preds[:, k].mean():.4f}", f"{preds[:, k].std():.4f}", []) for k, i in enumerate(data["keep"])}
    rows = read_annotated(args.prepared)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle, delimiter="\t", lineterminator="\n")
        w.writerow(["row_id", "pdb", "chain", "mutation", "prediction", "prediction_sd", "label", "note"] + [f"p{c:g}" for c in classes])
        for i, r in enumerate(rows):
            mutation = f"{r['wt_aa']}{r['author_resid']}{r['mt_aa']}"
            if i in by_row:
                w.writerow([r["row_id"], r["pdb"], r["chain"], mutation, by_row[i][0], by_row[i][1], r["label"], ""] + by_row[i][2])
            else:
                note = r["status"] if r["status"] != "mapped" else "no features"
                w.writerow([r["row_id"], r["pdb"], r["chain"], mutation, "", "", r["label"], note] + [""] * len(classes))
    what = f"classes {classes}" if classes else f"sign {meta['label'].get('sign', '?')}"
    print(f"predicted {len(by_row)} of {len(rows)} rows with {Path(args.model_dir).name} ({meta['label'].get('name', 'label')}, "
          f"{what}) -> {out}")


def main() -> None:
    args = parse_args()
    train(args) if args.mode == "train" else predict(args)


if __name__ == "__main__":
    main()
