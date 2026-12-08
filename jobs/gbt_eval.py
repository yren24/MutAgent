#!/usr/bin/env python3
"""Gradient boosting on agent-prepared datasets: cross-validation repeats, their merge, and test sets.

Settings: scikit-learn GradientBoostingRegressor with 4000 trees, learning rate 0.01, max_depth 7, min_samples_split 5,
subsample 0.5, max_features 'sqrt', no tuning. Trees are insensitive to monotone rescaling, so no scaling is applied.

cv5:      one repeat r (seed 42 + r) of random or grouped 5-fold CV on the training rows (--split protein: protein
          chains; --split cluster: the groups of --clusters); the folds are fitted in parallel.
external: a test set (a separate prepared dataset, or test rows cut from the training table); 10 seeds (42-51) are
          fitted in parallel and averaged.
merge:    stacks the cv5 repeats into gbt_cv5_<set>_<split>_oof.txt (seed columns, ensemble, experimental).

--antisymmetric (regression): the training rows are augmented with the reverse of every mutation
(feature_inversion.invert, ddG -> -ddG). In cv5 the held-out fold is scored forward; in external mode every test
mutation is predicted in both directions and the metrics are forward, reverse and total (both directions together)
Pearson / RMSE, the anti-symmetry correlation r_f-r = PCC(forward prediction, reverse prediction) and the bias
<delta> = mean(forward + reverse) / 2.

Classification (--metric balanced_accuracy --classes ...): GradientBoostingClassifier with the same settings predicts
class probabilities; repeats / seeds are averaged as probabilities, and the text files hold the ensemble probability
of every class followed by the label. --score-weight-cap N scores each protein as at most N mutations (used for the
new-protein CV, not for test sets).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

import sys

for _root in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):   # mutagent/ next to or above
    if (_root / "mutagent").is_dir():
        sys.path.insert(0, str(_root))
        break
from mutagent.tools.selection import protein_folds  # noqa: E402
from mutagent.tools.tasks import REGRESSION, Metric, capped_weights, make_model  # noqa: E402


GBT_SETTINGS = dict(n_estimators=4000, learning_rate=0.01, max_depth=7, min_samples_split=5,
                    subsample=0.5, max_features="sqrt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cv5", "external", "merge"])
    parser.add_argument("--prepared", required=True, help="agent-prepared training / cv5 dataset; feature-set names are families")
    parser.add_argument("--feature-dir", default="")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--test-prepared", default="", help="external mode with prepared datasets: the test set")
    parser.add_argument("--test-feature-dir", default="")
    parser.add_argument("--test-dataset", default="")
    parser.add_argument("--exclude-chains", default="", help="training chains to leave out (comma list or @file), e.g. homologs of the test set")
    parser.add_argument("--train-rows", default="", help="cv5 / merge: official_split.json; cross-validate its training rows only")
    parser.add_argument("--official-split", default="", help="external with prepared data: official_split.json of the training "
                        "table; train on its 'train' row ids and test on its 'test' row ids (same prepared table on both sides)")
    parser.add_argument("--feature-set", required=True, help="blocks joined by '+'")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=["random", "protein", "cluster"], help="cv5 / merge")
    parser.add_argument("--clusters", default="", help="cv5 --split cluster: group table (prepared_clusters.py, or the dataset's own groups)")
    parser.add_argument("--repeat", type=int, default=0, help="cv5: repeat index r, seed = seed + r")
    parser.add_argument("--repeats", type=int, default=10, help="merge: number of repeats")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test", help="external mode: name of the test set (used in the output names)")
    parser.add_argument("--seeds", type=int, default=10, help="external: number of seeds averaged")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=5)
    parser.add_argument("--n-trees", type=int, default=GBT_SETTINGS["n_estimators"], help="only for smoke tests")
    parser.add_argument("--tag", default="", help="suffix for output names")
    parser.add_argument("--metric", choices=["pearson", "spearman", "balanced_accuracy"], default="pearson")
    parser.add_argument("--classes", default="", help="classification: comma-separated class labels, e.g. -1,0,1")
    parser.add_argument("--decision", choices=["argmax", "prior"], default="argmax",
                        help="classification: prior = class probabilities divided by the training class frequencies")
    parser.add_argument("--score-weight-cap", type=float, default=0.0, help="cv5: each protein scores as at most this many rows")
    parser.add_argument("--antisymmetric", action="store_true",
                        help="prepared regression: train with reverse mutations added (cv5: in every training fold, the held-out "
                             "fold is scored forward; external: both directions are scored)")
    args = parser.parse_args()
    args.task = Metric(args.metric) if args.metric in REGRESSION else \
        Metric(args.metric, tuple(float(c) for c in args.classes.split(",")), args.decision)
    return args


def masked_metrics(pred: np.ndarray, true: np.ndarray, task: Metric | None = None, w: np.ndarray | None = None) -> dict:
    """Metrics over rows with a prediction and a label (regression: Pearson, Spearman, RMSE; classification:
    balanced accuracy, accuracy, GC2 and normalized GC2, weighted when `w` is given)."""
    if task is None or not task.classification:
        ok = np.isfinite(pred) & np.isfinite(true)
        return {**regression_metrics(pred[ok], true[ok]), "n": int(ok.sum())}
    ok = np.isfinite(pred).all(axis=1) & np.isfinite(true)
    return task.report(pred[ok], true[ok], None if w is None else w[ok])


def regression_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Pearson, Spearman and RMSE."""
    from scipy import stats
    return {"pearson": float(stats.pearsonr(pred, true)[0]), "spearman": float(stats.spearmanr(pred, true)[0]),
            "rmse": float(np.sqrt(np.mean((pred - true) ** 2)))}


def headline(result: dict, task: Metric) -> str:
    return f"{task.name} {result[task.name]:.4f}"


def row_weights(rows: list[dict], cap: float) -> np.ndarray | None:
    """Scoring weights of every annotated row: each protein chain counts as at most `cap` rows."""
    return capped_weights(np.array([f"{r['pdb']}_{r['chain']}" for r in rows]), cap)


def _chains(arg: str) -> set[str]:
    if not arg:
        return set()
    text = Path(arg[1:]).read_text() if arg.startswith("@") else arg
    return {c.strip() for c in text.replace("\n", ",").split(",") if c.strip()}


def prepared_cv5(args: argparse.Namespace):
    from prepared_data import load_dataset, train_rows
    data = load_dataset(args.prepared, args.feature_dir, args.dataset, args.feature_set.split("+"),
                        args.clusters if args.split == "cluster" else None, rows_wanted=train_rows(args.train_rows))
    families = args.feature_set.split("+")
    X = np.concatenate([data["blocks"][f] for f in families], axis=1).astype(np.float32)
    groups = data["clusters"] if args.split == "cluster" else data["chains"]
    X_rev = None
    if getattr(args, "antisymmetric", False):
        from feature_inversion import invert
        X_rev = np.concatenate([invert(f, data["blocks"][f]) for f in families], axis=1).astype(np.float32)
    return X, data["y"], groups, data["keep"], len(data["rows"]), X_rev


def augmented(X: np.ndarray, y: np.ndarray, X_rev: np.ndarray | None, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Training rows, plus their reverse mutations (label negated) when X_rev is given."""
    if X_rev is None:
        return X[rows], y[rows]
    return np.concatenate([X[rows], X_rev[rows]]), np.concatenate([y[rows], -np.asarray(y[rows], float)])


def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, seed: int, n_trees: int,
                task: Metric | None = None) -> np.ndarray:
    if task is not None and task.classification:   # class probabilities, columns in task.classes order
        model = make_model("gbt_classifier", {**GBT_SETTINGS, "n_estimators": n_trees}, seed, task.classes, task.balance)
    else:
        model = GradientBoostingRegressor(**{**GBT_SETTINGS, "n_estimators": n_trees}, random_state=seed)
    model.fit(X_train, y_train)
    return model.predict(X_eval)


def run_cv5(args: argparse.Namespace) -> None:
    X, y, groups, keep, n_rows, X_rev = prepared_cv5(args)
    if X_rev is not None and args.task.classification:
        raise SystemExit("--antisymmetric is for regression (ddG) labels")
    seed = args.seed + args.repeat
    splits = (protein_folds(groups, args.folds, seed) if args.split in ("protein", "cluster")
              else list(KFold(n_splits=args.folds, shuffle=True, random_state=seed).split(X)))
    preds = Parallel(n_jobs=args.n_jobs)(delayed(fit_predict)(*augmented(X, y, X_rev, tr), X[te], seed, args.n_trees, args.task)
                                         for tr, te in splits)
    oof = np.full((n_rows,) + preds[0].shape[1:], np.nan)
    for (_, te), pred in zip(splits, preds):
        oof[keep[te]] = pred
    np.save(Path(args.out_dir) / f"gbt_cv5_{args.feature_set}{args.tag}_{args.split}_r{args.repeat}.npy", oof)
    print(f"repeat {args.repeat}: " + json.dumps({k: v for k, v in masked_metrics(oof[keep], y, args.task).items() if k != "confusion"}))


def run_merge(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    w = None
    # labels of the annotated table; rows without a label (or outside --train-rows) are NaN
    from prepared_data import read_annotated, train_rows
    rows = read_annotated(args.prepared)
    wanted = train_rows(args.train_rows)
    y = np.array([float(r["label"]) if r["label"] not in ("", None) and (wanted is None or int(r["row_id"]) in wanted)
                  else np.nan for r in rows])
    files = [out_dir / f"gbt_cv5_{args.feature_set}{args.tag}_{args.split}_r{r}.npy" for r in range(args.repeats)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing repeats: {missing}")
    oof = np.stack([np.load(f) for f in files])
    ensemble = oof.mean(axis=0)
    if args.score_weight_cap:   # each protein counts as at most `cap` of the rows actually scored
        scored = np.isfinite(ensemble.reshape(len(y), -1)).all(axis=1) & np.isfinite(y)
        w = np.zeros(len(y))
        w[scored] = capped_weights(np.array([f"{r['pdb']}_{r['chain']}" for r in rows])[scored], args.score_weight_cap)
    task = args.task
    reps = [{"seed": args.seed + r, **masked_metrics(oof[r], y, task, w)} for r in range(args.repeats)]
    keys = ("pearson", "spearman", "rmse") if not task.classification else ("balanced_accuracy", "accuracy", "gc2", "normalized_gc2")
    name = f"gbt_cv5_{args.feature_set}{args.tag}_{args.split}"
    result = {"learner": "gbt" if not task.classification else "gbt_classifier", "settings": GBT_SETTINGS,
              "feature_set": args.feature_set, "split": args.split,
              "metric": task.name, "score_weight_cap": args.score_weight_cap or None,
              "repeats": args.repeats, "ensemble": masked_metrics(ensemble, y, task, w),
              "repeat_mean": {k: float(np.mean([r[k] for r in reps])) for k in keys},
              "per_repeat": reps}
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if task.classification:   # ensemble probability per class, then the label
        np.savetxt(out_dir / f"{name}_oof.txt", np.column_stack([ensemble, y]),
                   header=" ".join(f"p{c:g}" for c in task.classes) + " experimental", fmt="%.6f")
    else:
        np.savetxt(out_dir / f"{name}_oof.txt", np.column_stack([oof.T, ensemble, y]),
                   header=" ".join(f"seed{r['seed']}" for r in reps) + " ensemble experimental", fmt="%.6f")
    print(f"{name}: ensemble {headline(result['ensemble'], task)}, repeat mean {result['repeat_mean'][keys[0]]:.4f}")


def _rows_subset(data: dict, row_ids: list[int]) -> dict:
    """Keep only the usable rows whose row_id is listed (arrays aligned with data['keep'] are cut to match)."""
    wanted = {int(i) for i in row_ids}
    sel = np.array([k for k, i in enumerate(data["keep"]) if int(data["rows"][i]["row_id"]) in wanted], dtype=int)
    out = dict(data)
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == len(data["keep"]):
            out[key] = value[sel]
    out["blocks"] = {f: X[sel] for f, X in data["blocks"].items()}
    return out


def prepared_external(args: argparse.Namespace) -> dict:
    from prepared_data import load_dataset
    families = args.feature_set.split("+")
    train = load_dataset(args.prepared, args.feature_dir, args.dataset, families, exclude_chains=_chains(args.exclude_chains))
    test = load_dataset(args.test_prepared, args.test_feature_dir, args.test_dataset, families)
    if args.official_split:
        split = json.loads(Path(args.official_split).read_text())
        train, test = _rows_subset(train, split["train"]), _rows_subset(test, split["test"])
    stack = lambda d: np.concatenate([d["blocks"][f] for f in families], axis=1).astype(np.float32)
    n = len(test["rows"])
    y_test = np.array([float(r["label"]) if r["label"] not in ("", None) else np.nan for r in test["rows"]])
    out = {"X_train": stack(train), "y_train": train["y"], "X_fwd": stack(test), "keep": test["keep"], "n": n, "y_test": y_test,
           "block_dims": [train["blocks"][f].shape[1] for f in families], "excluded_chains": sorted(_chains(args.exclude_chains))}
    if args.antisymmetric:
        from feature_inversion import invert
        reverse = lambda d: np.concatenate([invert(f, d["blocks"][f]) for f in families], axis=1).astype(np.float32)
        out["X_train"] = np.concatenate([out["X_train"], reverse(train)])
        out["y_train"] = np.concatenate([train["y"], -np.asarray(train["y"], float)])
        out["X_rev"] = reverse(test)
    return out


def antisymmetry_metrics(forward: np.ndarray, reverse: np.ndarray, y: np.ndarray) -> dict:
    """Forward, reverse (label -y) and total Pearson / RMSE, and the anti-symmetry of the two predictions."""
    ok = np.isfinite(forward) & np.isfinite(reverse) & np.isfinite(y)
    f, r, t = forward[ok], reverse[ok], y[ok]
    total = masked_metrics(np.concatenate([f, r]), np.concatenate([t, -t]))
    return {"forward": masked_metrics(f, t), "reverse": masked_metrics(r, -t), "total": total,
            "r_fr": float(np.corrcoef(f, r)[0, 1]), "delta": float(np.mean(f + r) / 2), "n": int(ok.sum())}


def run_external(args: argparse.Namespace) -> None:
    data = prepared_external(args)
    seeds = [args.seed + i for i in range(args.seeds)]
    task = args.task
    if args.antisymmetric:
        if task.classification:
            raise SystemExit("--antisymmetric is for regression (ddG) test sets")
        run_external_antisymmetric(args, data, seeds)
        return
    preds = Parallel(n_jobs=args.n_jobs)(delayed(fit_predict)(data["X_train"], data["y_train"], data["X_fwd"], s, args.n_trees, task)
                                         for s in seeds)
    full = np.full((len(seeds), data["n"]) + np.shape(preds[0])[1:], np.nan)
    full[:, data["keep"]] = np.array(preds)
    ensemble = full.mean(axis=0)
    name = f"gbt_{args.test}_{args.feature_set}{args.tag}"
    result = {"learner": "gbt" if not task.classification else "gbt_classifier", "settings": GBT_SETTINGS, "test": args.test,
              "feature_set": args.feature_set, "metric": task.name,
              "train_rows": int(len(data["y_train"])), "excluded_training_chains": data["excluded_chains"],
              "test_rows_without_features": int(data["n"] - len(data["keep"])),
              "ensemble": masked_metrics(ensemble, data["y_test"], task)}
    (Path(args.out_dir) / f"{name}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if task.classification:
        np.savetxt(Path(args.out_dir) / f"{name}_predictions.txt", np.column_stack([ensemble, data["y_test"]]),
                   header=" ".join(f"p{c:g}" for c in task.classes) + " experimental", fmt="%.6f")
    else:
        np.savetxt(Path(args.out_dir) / f"{name}_predictions.txt", np.column_stack([full.T, ensemble, data["y_test"]]),
                   header=" ".join(f"seed{s}" for s in seeds) + " ensemble experimental", fmt="%.6f")
    print(f"{name}: ensemble {headline(result['ensemble'], task)} on {result['ensemble']['n']} rows")


def run_external_antisymmetric(args: argparse.Namespace, data: dict, seeds: list[int]) -> None:
    k = len(data["keep"])
    both = np.concatenate([data["X_fwd"], data["X_rev"]])
    preds = np.array(Parallel(n_jobs=args.n_jobs)(delayed(fit_predict)(data["X_train"], data["y_train"], both, s, args.n_trees)
                                                  for s in seeds))
    forward, reverse = np.full((len(seeds), data["n"]), np.nan), np.full((len(seeds), data["n"]), np.nan)
    forward[:, data["keep"]], reverse[:, data["keep"]] = preds[:, :k], preds[:, k:]
    ens_f, ens_r = forward.mean(axis=0), reverse.mean(axis=0)
    name = f"gbt_{args.test}_{args.feature_set}{args.tag}_antisym"
    result = {"learner": "gbt", "settings": GBT_SETTINGS, "test": args.test, "feature_set": args.feature_set,
              "protocol": "training set plus reverse mutations; test scored forward, reverse and total",
              "train_rows": int(len(data["y_train"])), "excluded_training_chains": data["excluded_chains"],
              "test_rows_without_features": int(data["n"] - k), "ensemble": antisymmetry_metrics(ens_f, ens_r, data["y_test"])}
    (Path(args.out_dir) / f"{name}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savetxt(Path(args.out_dir) / f"{name}_predictions.txt", np.column_stack([ens_f, ens_r, data["y_test"]]),
               header="forward_ensemble reverse_ensemble experimental_forward", fmt="%.6f")
    e = result["ensemble"]
    print(f"{name}: total {e['total']['pearson']:.4f}, forward {e['forward']['pearson']:.4f}, "
          f"reverse {e['reverse']['pearson']:.4f}, r_f-r {e['r_fr']:.3f}, delta {e['delta']:.3f}")


def main() -> None:
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    {"cv5": run_cv5, "external": run_external, "merge": run_merge}[args.mode](args)


if __name__ == "__main__":
    main()
