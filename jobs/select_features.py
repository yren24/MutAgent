#!/usr/bin/env python3
"""Nested, cost-aware forward selection of feature families on an agent-prepared dataset.

run:       one outer fold of one repeat (protein, cluster or random outer folds, seed 42 + repeat);
           writes the selection path and the outer-fold predictions of every prefix as JSON.
summarize: combines the folds of every repeat: outer-fold score of the final selections, accuracy
           against compute budget, and how often each family was selected.

Regression (default) is scored by Pearson (or --metric spearman). Classification (--metric balanced_accuracy
--classes ... with --learner gbt_classifier) predicts class probabilities and is scored by balanced accuracy;
--score-weight-cap N makes every protein count as at most N mutations when scoring (training still uses every row).

Families are the X_<dataset>_<family>.npy matrices written by featurize.py (--feature-dir); with --level category
each category of the cost table is one unit. The algorithm lives in mutagent/tools/selection.py; costs in
mutagent/knowledge/costs.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# mutagent/ next to this script (the link in jobs/) or one level up
for _root in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (_root / "mutagent").is_dir():
        sys.path.insert(0, str(_root))
        break
from mutagent.tools.selection import (CostModel, LateFusionEvaluator, RefitEvaluator, nested_selection,  # noqa: E402
                                         protein_folds, recost, summarize_nested)
from mutagent.tools.tasks import REGRESSION, Metric, capped_weights, make_model  # noqa: E402

GBT = {"gbt": dict(n_estimators=4000, learning_rate=0.01, max_depth=7, min_samples_split=5, subsample=0.5, max_features="sqrt"),
       "gbt_fast": dict(n_estimators=1000, learning_rate=0.04, max_depth=7, min_samples_split=5, subsample=0.5, max_features="sqrt")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "summarize"])
    parser.add_argument("--prepared", required=True, help="dataset prepared by the agent (mutations_annotated.tsv); with --feature-dir")
    parser.add_argument("--feature-dir", default="", help="X_<dataset>_<family>.npy written by featurize.py")
    parser.add_argument("--train-rows", default="", help="official_split.json: select on its training rows only")
    parser.add_argument("--antisymmetric", action="store_true",
                        help="regression: add the reverse of every training mutation in every fit (technique reverse_augmentation)")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--families", required=True, help="comma-separated family (or, with --level category, category) names")
    parser.add_argument("--level", choices=["family", "category"], default="family",
                        help="category: each category of the cost table (its member families concatenated) is one unit")
    parser.add_argument("--costs", required=True)
    parser.add_argument("--recost", default="", help="summarize: recompute path costs with this cost table (gain paths only)")
    parser.add_argument("--evaluator", choices=["late", "refit"], default="late")
    parser.add_argument("--learner", choices=["gbt", "gbt_fast", "ridge", "gbt_classifier"], default="gbt")
    parser.add_argument("--metric", choices=["pearson", "spearman", "balanced_accuracy"], default="pearson")
    parser.add_argument("--classes", default="", help="classification: comma-separated class labels, e.g. -1,0,1")
    parser.add_argument("--decision", choices=["argmax", "prior"], default="argmax",
                        help="classification: prior = class probabilities divided by the training class frequencies")
    parser.add_argument("--n-trees", type=int, default=0, help="override the number of trees (only for smoke tests; 0 keeps the learner's)")
    parser.add_argument("--score-weight-cap", type=float, default=0.0,
                        help="weight rows so that each protein counts as at most this many mutations when scoring (0: off)")
    parser.add_argument("--criterion", choices=["ratio", "gain"], default="ratio")
    parser.add_argument("--stop-rule", choices=["ci", "estimate"], default="ci",
                        help="ci: lower 95%% bound of the gain > 0 (pre-registered); estimate: point estimate > 0 (exploratory)")
    parser.add_argument("--split", choices=["protein", "cluster", "random"], default="protein",
                        help="protein: outer and inner folds keep each PDB chain together; "
                             "cluster: they keep each sequence-identity cluster (--clusters) together (new protein families); "
                             "random: mutation-level folds (seen proteins)")
    parser.add_argument("--clusters", default="", help="group table for --split cluster (prepared_clusters.py, or the dataset's own groups)")
    parser.add_argument("--boot-groups", default="",
                        help="--split random: a group table whose groups the gain intervals resample in place of protein "
                             "chains; the folds stay mutation-level. A deep mutational scan is one protein, and resampling "
                             "its single chain gives every bootstrap sample the whole set and an interval of zero width")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=10, help="summarize: number of repeats")
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--outer-k", type=int, default=5)
    parser.add_argument("--inner-k", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--min-gain", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=5)
    parser.add_argument("--budgets", default="1,5,10,20,50,100,200,500,1000,2000")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", default="")
    return parser.parse_args()


def make_factory(learner: str, classes: tuple = (), n_trees: int = 0, balance: bool = False):
    if learner == "ridge":
        from sklearn.linear_model import Ridge
        return lambda seed: Ridge(alpha=10.0)
    params = GBT["gbt" if learner == "gbt_classifier" else learner]
    if n_trees:
        params = {**params, "n_estimators": n_trees}
    return lambda seed: make_model(learner, params, seed, classes, balance)


def task_metric(args: argparse.Namespace) -> Metric:
    if args.metric in REGRESSION:   # a regression metric scores the predictions themselves and brings no classes
        return Metric(args.metric)
    if not args.classes:
        raise SystemExit(f"--metric {args.metric} needs --classes")
    return Metric(args.metric, tuple(float(c) for c in args.classes.split(",")), args.decision)


def load_prepared(args: argparse.Namespace, names: list[str]):
    """Blocks, labels and groups of an agent-prepared dataset; rows without features or label are left out."""
    from prepared_data import load_dataset, train_rows
    members = json.loads(Path(args.costs).read_text())["categories"] if args.level == "category" else {n: [n] for n in names}
    families = sorted({m for n in names for m in members[n]})
    # the groups: identity clusters (or the dataset's own groups) for the cluster split; for the random split the folds
    # ignore them and only the gain intervals resample them, protein chains unless --boot-groups names others
    table = args.clusters if args.split == "cluster" else args.boot_groups if args.split == "random" else ""
    data = load_dataset(args.prepared, args.feature_dir, args.dataset, families, table or None,
                        rows_wanted=train_rows(args.train_rows))
    blocks = {n: np.concatenate([data["blocks"][m] for m in members[n]], axis=1) for n in names}
    blocks_rev = None
    if args.antisymmetric:   # a category's reverse is the reverse of each member family
        from feature_inversion import invert
        blocks_rev = {n: np.concatenate([invert(m, data["blocks"][m]) for m in members[n]], axis=1) for n in names}
    return blocks, data["y"], data["clusters"] if table else data["chains"], data["chains"], blocks_rev


def run(args: argparse.Namespace) -> None:
    names = args.families.split(",")
    costs = CostModel.from_json(args.costs, names, level=args.level)
    metric = task_metric(args)
    if args.boot_groups and args.split != "random":
        raise SystemExit("--boot-groups is for --split random")
    blocks, y, groups, chains, blocks_rev = load_prepared(args, names)
    if blocks_rev is not None and (metric.classification or args.evaluator != "refit"):
        raise SystemExit("--antisymmetric needs a regression label and the refit evaluator")
    weights = capped_weights(chains, args.score_weight_cap)
    seed = args.seed + args.repeat
    if args.split in ("protein", "cluster"):
        outer = protein_folds(groups, args.outer_k, seed)[args.outer_fold]
    else:   # mutation-level folds
        from sklearn.model_selection import KFold
        outer = list(KFold(n_splits=args.outer_k, shuffle=True, random_state=seed).split(y))[args.outer_fold]
    Evaluator = LateFusionEvaluator if args.evaluator == "late" else RefitEvaluator
    factory = make_factory(args.learner, metric.classes, args.n_trees, metric.balance)
    evaluator = Evaluator(blocks, y, factory, seed=seed, scale=args.learner == "ridge", n_jobs=args.n_jobs,
                          **({"blocks_rev": blocks_rev} if blocks_rev is not None else {}))
    [result] = nested_selection(evaluator, costs, y, groups, [outer], inner_k=args.inner_k, seed=seed * 100 + args.outer_fold,
                                inner_split="random" if args.split == "random" else "protein", metric=metric,
                                criterion=args.criterion, n_boot=args.n_boot, min_gain=args.min_gain, stop_rule=args.stop_rule,
                                weights=weights)
    out = Path(args.out_dir) / f"select{args.tag}_r{args.repeat}_f{args.outer_fold}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "settings": {k: v for k, v in vars(args).items() if k not in {"out_dir"}},
        "exploratory": args.stop_rule != "ci",
        "fold": args.outer_fold, "repeat": args.repeat, "fits": evaluator.fits, "n_rows": len(y),
        "test_idx": result["test_idx"].tolist(), "y_test": y[result["test_idx"]].tolist(),
        "weights_test": None if weights is None else weights[result["test_idx"]].tolist(),
        "train_mean": result["train_mean"], "steps": result["steps"],
        "prefix_predictions": [p.tolist() for p in result["prefix_predictions"]]}, indent=1))
    print(f"repeat {args.repeat} fold {args.outer_fold}: selected {[s['family'] for s in result['steps']]} "
          f"({evaluator.fits} model fits)")


def summarize(args: argparse.Namespace) -> None:
    y = None   # labels (and scoring weights) travel with the fold files
    budgets = [float(b) for b in args.budgets.split(",")]
    metric, weights = task_metric(args), None
    per_repeat, all_folds, run_settings = [], [], set()
    for r in range(args.repeats):
        files = [Path(args.out_dir) / f"select{args.tag}_r{r}_f{k}.json" for k in range(args.outer_k)]
        if not all(f.exists() for f in files):
            continue
        folds = []
        for f in files:
            d = json.loads(f.read_text())
            run_settings.add((d["settings"].get("split", "protein"), d["settings"].get("stop_rule", "ci")))
            folds.append({"test_idx": np.array(d["test_idx"]), "train_mean": d["train_mean"], "steps": d["steps"],
                          "prefix_predictions": [np.array(p) for p in d["prefix_predictions"]]})
        if y is None:
            ds = [json.loads(f.read_text()) for f in files]
            y = np.zeros(ds[0]["n_rows"])
            for d in ds:
                y[np.array(d["test_idx"], dtype=int)] = d["y_test"]
            if ds[0].get("weights_test") is not None:
                weights = np.zeros(ds[0]["n_rows"])
                for d in ds:
                    weights[np.array(d["test_idx"], dtype=int)] = d["weights_test"]
        if args.recost:
            if args.criterion != "gain":
                raise SystemExit("--recost is only valid for paths selected with --criterion gain")
            folds = recost(folds, CostModel.from_json(args.recost, args.families.split(","), level=args.level))
        per_repeat.append(summarize_nested(folds, y, budgets, metric, weights))
        all_folds += folds
    if not per_repeat:
        raise SystemExit("no complete repeat found")
    # split and stop rule are those the folds were run with (the summarize flags only describe the request)
    if len(run_settings) != 1:
        raise SystemExit(f"folds of {args.tag} were run with different (split, stop rule): {sorted(run_settings)}")
    [(split, stop_rule)] = run_settings
    if stop_rule != args.stop_rule:
        raise SystemExit(f"folds of {args.tag} used stop rule {stop_rule}, not {args.stop_rule}")
    families = sorted({fam for s in per_repeat for fam in s["selection_frequency"]})
    def mean_or_none(values: list) -> float | None:
        return None if any(v is None for v in values) else float(np.mean(values))

    finals = [s["final_score"] for s in per_repeat]
    curve = []
    for i, b in enumerate(budgets):
        point = {"budget_s_per_mutation": b, "score": mean_or_none([s["budget_curve"][i]["score"] for s in per_repeat]),
                 "folds_with_features": float(np.mean([s["budget_curve"][i]["folds_with_features"] for s in per_repeat]))}
        curve.append(point if metric.classification else {**point, "pearson": point["score"]})
    summary = {
        "split": split,
        "stop_rule": stop_rule,
        "exploratory": stop_rule != "ci",
        "repeats": len(per_repeat),
        "metric": metric.name,
        "final_score_mean": mean_or_none(finals),
        "final_score_per_repeat": finals,
        **({} if metric.classification else {"final_pearson_mean": mean_or_none(finals), "final_pearson_per_repeat": finals}),
        "budget_curve_mean": curve,
        "selection_frequency": {fam: float(np.mean([any(st["family"] == fam for st in f["steps"]) for f in all_folds])) for fam in families},
        "selected_sets": [[st["family"] for st in f["steps"]] for f in all_folds],
    }
    out = Path(args.out_dir) / f"select{args.tag}_summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("repeats", "metric", "final_score_mean", "selection_frequency")}, indent=1))
    for p in summary["budget_curve_mean"]:
        r = "n/a (some folds have no affordable family)" if p["score"] is None else f"{p['score']:.3f}"
        print(f"  budget {p['budget_s_per_mutation']:>7g} s/mutation: {metric.name} {r}")


def main() -> None:
    args = parse_args()
    run(args) if args.mode == "run" else summarize(args)


if __name__ == "__main__":
    main()
