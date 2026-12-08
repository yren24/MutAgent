"""Nested, protein-grouped, cost-aware forward selection of feature families.

Outer loop: protein-grouped folds; each outer test fold only scores the whole selection procedure.
Inner loop: protein-grouped folds inside the outer training part; all choices are made here.

Forward selection (inner loop): starting from no family, every candidate is added in turn and scored by
the pooled inner out-of-fold score (Pearson for regression, balanced accuracy for classification; see
tools/tasks.py). Its gain over the current set gets a 95% protein-chain bootstrap interval; a candidate is eligible only if the lower bound exceeds `min_gain`. Among eligible candidates
the one with the largest gain per added cost (criterion "ratio") or the largest gain ("gain") is kept.
Selection stops when no candidate is eligible.

Costs are seconds per mutation. Upstream steps shared by several families (mutant structure, PQR,
PSI-BLAST) are paid once, when the first family that needs them is added. Families in the same group
are alternative versions of one descriptor; at most one of them can be selected.

Two evaluators define how a subset of families is turned into predictions:
  RefitEvaluator       concatenates the families and fits one model (concat fusion);
  LateFusionEvaluator  fits one model per family once and averages their predictions (late fusion),
                       so scoring a new subset costs no extra training.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .tasks import PEARSON, Metric


# --------------------------------------------------------------------------------------------- costs

@dataclass(frozen=True)
class Family:
    name: str
    cost: float                              # seconds per mutation for this family's own computation
    prerequisites: tuple[str, ...] = ()      # shared upstream steps, each paid once
    group: str | None = None                 # alternatives of one descriptor; at most one is selected
    measured: bool = True                    # False when the cost is only an estimate


@dataclass
class CostModel:
    families: dict[str, Family]
    step_costs: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path, names: list[str] | None = None, level: str = "family") -> "CostModel":
        """Families from the cost table; with level="category" each category becomes one unit whose cost is the
        sum of its members' own costs and whose prerequisites are the union of theirs."""
        data = json.loads(Path(path).read_text())
        fams = {f["name"]: Family(f["name"], float(f["cost"]), tuple(f.get("prerequisites", ())), f.get("group"),
                                  bool(f.get("measured", True))) for f in data["families"]}
        if level == "category":
            fams = {c: Family(c, sum(fams[m].cost for m in members),
                              tuple(sorted({p for m in members for p in fams[m].prerequisites})), None,
                              all(fams[m].measured for m in members))
                    for c, members in data["categories"].items()}
        elif level != "family":
            raise ValueError(level)
        if names is not None:
            missing = [n for n in names if n not in fams]
            if missing:
                raise KeyError(f"no cost entry for {missing}")
            fams = {n: fams[n] for n in names}
        return cls(fams, {k: float(v["cost"]) for k, v in data.get("steps", {}).items()})

    def marginal(self, name: str, selected: list[str]) -> float:
        paid = {p for s in selected for p in self.families[s].prerequisites}
        new = set(self.families[name].prerequisites) - paid
        return self.families[name].cost + sum(self.step_costs[p] for p in new)

    def total(self, selected: list[str]) -> float:
        steps = {p for s in selected for p in self.families[s].prerequisites}
        return sum(self.families[s].cost for s in selected) + sum(self.step_costs[p] for p in steps)


# ------------------------------------------------------------------------------------------- splits

def protein_folds(groups: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffle the groups (seeded), then deal each to the currently smallest fold."""
    chains, counts = np.unique(groups, return_counts=True)
    order = np.random.RandomState(seed).permutation(len(chains))
    sizes = np.zeros(n_folds, dtype=int)
    fold_of = {}
    for i in order:
        fold = int(np.argmin(sizes))
        fold_of[chains[i]] = fold
        sizes[fold] += counts[i]
    fold_ids = np.array([fold_of[g] for g in groups])
    return [(np.where(fold_ids != f)[0], np.where(fold_ids == f)[0]) for f in range(n_folds)]


def random_folds(n: int, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Mutation-level folds (proteins may appear on both sides): the 'seen protein' scenario."""
    order = np.random.RandomState(seed).permutation(n)
    parts = np.array_split(order, n_folds)
    return [(np.sort(np.concatenate(parts[:f] + parts[f + 1:])), np.sort(parts[f])) for f in range(n_folds)]


def chain_bootstrap(groups: np.ndarray, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    picks = rng.integers(0, len(members), size=(n, len(members)))
    return [np.concatenate([members[g] for g in pick]) for pick in picks]


# --------------------------------------------------------------------------------------- evaluators

class Evaluator(Protocol):
    def oof(self, subset: tuple[str, ...], train_idx: np.ndarray, inner_folds: list) -> np.ndarray: ...
    def fit_predict(self, subset: tuple[str, ...], train_idx: np.ndarray, test_idx: np.ndarray) -> np.ndarray: ...


ModelFactory = Callable[[int], object]   # seed -> object with fit(X, y) and predict(X) (values, or class probabilities)


def _fit_predict(blocks: dict[str, np.ndarray], subset: tuple[str, ...], y: np.ndarray, tr: np.ndarray,
                 te: np.ndarray, make_model: ModelFactory, seed: int, scale: bool,
                 blocks_rev: dict[str, np.ndarray] | None = None) -> np.ndarray:
    X = np.concatenate([blocks[f] for f in subset], axis=1)
    X_tr, X_te, y_tr = X[tr], X[te], y[tr]
    if blocks_rev is not None:   # reverse mutations (label negated) join the training part only
        X_tr = np.concatenate([X_tr, np.concatenate([blocks_rev[f] for f in subset], axis=1)[tr]])
        y_tr = np.concatenate([y_tr, -np.asarray(y_tr, float)])
    if scale:   # train-only scaling, test clipped to the training range (as scale_with_train)
        mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
        sd[sd == 0] = 1.0
        X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd
        X_te = np.clip(X_te, X_tr.min(axis=0), X_tr.max(axis=0))
    model = make_model(seed)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


class RefitEvaluator:
    """Concatenate the families of a subset and fit one model per fold (cached by subset and fold)."""

    def __init__(self, blocks: dict[str, np.ndarray], y: np.ndarray, make_model: ModelFactory, seed: int = 0,
                 scale: bool = False, n_jobs: int = 1, blocks_rev: dict[str, np.ndarray] | None = None) -> None:
        self.blocks, self.y, self.make_model, self.seed, self.scale, self.n_jobs = blocks, y, make_model, seed, scale, n_jobs
        self.blocks_rev = blocks_rev   # reverse-mutation features: added to every training part (reverse_augmentation)
        self.cache: dict = {}
        self.fits = 0

    def _run(self, subset: tuple[str, ...], pairs: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
        keys = [(tuple(sorted(subset)), tr.tobytes(), te.tobytes()) for tr, te in pairs]
        todo = [(k, p) for k, p in zip(keys, pairs) if k not in self.cache]
        if todo:
            from joblib import Parallel, delayed
            outs = Parallel(n_jobs=self.n_jobs)(delayed(_fit_predict)(
                self.blocks, tuple(sorted(subset)), self.y, tr, te, self.make_model, self.seed, self.scale, self.blocks_rev)
                for _, (tr, te) in todo)
            for (k, _), o in zip(todo, outs):
                self.cache[k] = o
            self.fits += len(todo)
        return [self.cache[k] for k in keys]

    def oof(self, subset, train_idx, inner_folds):
        pairs = [(train_idx[a], train_idx[b]) for a, b in inner_folds]
        outs = self._run(subset, pairs)
        pred = np.empty((len(train_idx),) + outs[0].shape[1:])   # one value, or one probability per class
        for (_, b), out in zip(inner_folds, outs):
            pred[b] = out
        return pred

    def fit_predict(self, subset, train_idx, test_idx):
        return self._run(subset, [(train_idx, test_idx)])[0]


class LateFusionEvaluator:
    """One model per family, trained once per fold; a subset's prediction is the mean of its families'."""

    def __init__(self, blocks: dict[str, np.ndarray], y: np.ndarray, make_model: ModelFactory, seed: int = 0,
                 scale: bool = False, n_jobs: int = 1) -> None:
        self.single = RefitEvaluator(blocks, y, make_model, seed, scale, n_jobs)

    @property
    def fits(self) -> int:
        return self.single.fits

    def oof(self, subset, train_idx, inner_folds):
        return np.mean([self.single.oof((f,), train_idx, inner_folds) for f in subset], axis=0)

    def fit_predict(self, subset, train_idx, test_idx):
        return np.mean([self.single.fit_predict((f,), train_idx, test_idx) for f in subset], axis=0)


# ---------------------------------------------------------------------------------------- selection

@dataclass
class Step:
    family: str
    inner_pearson: float      # the inner score (named for the regression case; balanced accuracy for classification)
    gain: float
    gain_ci_low: float
    marginal_cost: float
    cumulative_cost: float


def forward_select(evaluator: Evaluator, costs: CostModel, y: np.ndarray, groups: np.ndarray, train_idx: np.ndarray,
                   inner_folds: list, criterion: str = "ratio", cost_floor: float = 1.0, min_gain: float = 0.0,
                   n_boot: int = 500, max_size: int | None = None, seed: int = 0, stop_rule: str = "ci",
                   metric: Metric = PEARSON, weights: np.ndarray | None = None) -> list[Step]:
    """Greedy cost-aware forward selection on the inner folds of one training part.

    The empty set is scored as a constant prediction (training mean: Pearson 0; training class frequencies:
    balanced accuracy of always predicting the majority class). `weights` (one per row of the whole dataset)
    weight every score, e.g. to cap how much one protein counts.

    stop_rule "ci" (pre-registered): a candidate is eligible only if the lower 95% bound of its gain exceeds
    min_gain. stop_rule "estimate" (exploratory, added after the first results): the point estimate of the
    gain must exceed min_gain.
    """
    if criterion not in ("ratio", "gain"):
        raise ValueError(criterion)
    if stop_rule not in ("ci", "estimate"):
        raise ValueError(stop_rule)
    y_tr = y[train_idx]
    w_tr = None if weights is None else weights[train_idx]
    boots = chain_bootstrap(groups[train_idx], n_boot, np.random.default_rng(seed))

    def scores(pred: np.ndarray) -> tuple[float, np.ndarray]:
        return (metric.score(pred, y_tr, w_tr),
                np.array([metric.score(pred[b], y_tr[b], None if w_tr is None else w_tr[b]) for b in boots]))

    selected: list[str] = []
    const = metric.constant(y_tr)
    current_r, current_boot = scores(np.broadcast_to(const, (len(train_idx),) + np.shape(const)))
    steps = []
    while max_size is None or len(selected) < max_size:
        used = {costs.families[s].group for s in selected} - {None}
        candidates = [f for f in costs.families if f not in selected and costs.families[f].group not in used]
        best = None
        for f in candidates:
            pred = evaluator.oof(tuple(selected + [f]), train_idx, inner_folds)
            r, boot = scores(pred)
            low = float(np.percentile(boot - current_boot, 2.5))
            mc = costs.marginal(f, selected)
            gain = r - current_r
            score = gain / max(mc, cost_floor) if criterion == "ratio" else gain
            eligible = (low if stop_rule == "ci" else gain) > min_gain
            if eligible and (best is None or score > best[0]):
                best = (score, f, r, gain, low, mc, boot)
        if best is None:
            break
        _, f, r, gain, low, mc, boot = best
        selected.append(f)
        current_r, current_boot = r, boot
        steps.append(Step(f, r, gain, low, mc, costs.total(selected)))
    return steps


def nested_selection(evaluator: Evaluator, costs: CostModel, y: np.ndarray, groups: np.ndarray,
                     outer_folds: list[tuple[np.ndarray, np.ndarray]], inner_k: int = 5, seed: int = 0,
                     inner_split: str = "protein", metric: Metric = PEARSON, **select_kwargs) -> list[dict]:
    """Run forward selection inside every outer training part and predict its outer test part with every
    prefix of the selected path (so accuracy can be read at any compute budget).

    inner_split "protein" keeps each protein in one inner fold (new-protein scenario); "random" splits
    mutations (seen-protein scenario). Gain intervals always resample whole proteins."""
    if inner_split not in ("protein", "random"):
        raise ValueError(inner_split)
    results = []
    for k, (tr, te) in enumerate(outer_folds):
        if inner_split == "protein":
            inner = protein_folds(groups[tr], inner_k, seed + 1000 + k)
        else:
            inner = random_folds(len(tr), inner_k, seed + 1000 + k)
        steps = forward_select(evaluator, costs, y, groups, tr, inner, seed=seed + k, metric=metric, **select_kwargs)
        prefix = [evaluator.fit_predict(tuple(s.family for s in steps[:j + 1]), tr, te) for j in range(len(steps))]
        const = metric.constant(y[tr])   # the prediction of a fold without affordable features
        results.append({"fold": k, "train_idx": tr, "test_idx": te,
                        "train_mean": const.tolist() if isinstance(const, np.ndarray) else const,
                        "steps": [asdict(s) for s in steps], "prefix_predictions": prefix})
    return results


def recost(fold_results: list[dict], costs: CostModel) -> list[dict]:
    """Recompute cumulative costs of stored selection paths with another cost table (e.g. measured costs).
    Valid for paths chosen by accuracy alone (criterion "gain"); "ratio" paths depend on the costs used."""
    out = []
    for f in fold_results:
        steps, chosen = [], []
        for s in f["steps"]:
            chosen.append(s["family"])
            steps.append({**s, "marginal_cost": costs.marginal(s["family"], chosen[:-1]), "cumulative_cost": costs.total(chosen)})
        out.append({**f, "steps": steps})
    return out


def summarize_nested(fold_results: list[dict], y: np.ndarray, budgets: list[float], metric: Metric = PEARSON,
                     weights: np.ndarray | None = None) -> dict:
    """Outer-fold scores of the final selections, accuracy against budget, and selection frequency.

    Where an outer fold has no affordable family it can only predict its training mean (or class frequencies);
    pooling such constant folds gives a meaningless score, so it is reported as None together with the share of
    folds that had features. "final_pearson" and the curve's "pearson" hold the score under its old name for
    regression; classification results carry only "final_score" / "score".
    """
    n = len(y)
    shape = np.shape(fold_results[0]["train_mean"]) if fold_results else ()

    def score_at(limit: float | None) -> tuple[float | None, float]:
        pred, covered = np.empty((n,) + shape), 0
        for f in fold_results:
            usable = [j for j, s in enumerate(f["steps"]) if limit is None or s["cumulative_cost"] <= limit]
            pred[f["test_idx"]] = f["prefix_predictions"][usable[-1]] if usable else f["train_mean"]
            covered += bool(usable)
        share = covered / len(fold_results)
        return (metric.score(pred, y, weights) if share == 1.0 else None), share

    families = sorted({s["family"] for f in fold_results for s in f["steps"]})
    frequency = {fam: float(np.mean([any(s["family"] == fam for s in f["steps"]) for f in fold_results])) for fam in families}
    final, final_share = score_at(None)
    curve = []
    for b in budgets:
        r, share = score_at(b)
        point = {"budget_s_per_mutation": b, "score": r, "folds_with_features": share}
        curve.append({**point, "pearson": r} if not metric.classification else point)
    out = {} if metric.classification else {"final_pearson": final}
    return {
        **out,
        "metric": metric.name,
        "final_score": final,
        "folds_with_features": final_share,
        "budget_curve": curve,
        "selection_frequency": dict(sorted(frequency.items(), key=lambda kv: -kv[1])),
        "selected_per_fold": [[s["family"] for s in f["steps"]] for f in fold_results],
        "final_cost_per_fold": [f["steps"][-1]["cumulative_cost"] if f["steps"] else 0.0 for f in fold_results],
    }
