"""Regression and classification behind one interface.

Regression: one predicted value per mutation. Stability and melting temperature are scored by Pearson's r; a
deep mutational scan by Spearman's rho, the metric its published benchmarks rank on.
Classification (a class label per mutation): one probability per class per mutation, so that the predictions of
several seeds or several families can be averaged as for regression; scored by the balanced accuracy of the most
probable class (the mean of the per-class recalls).

Decision rule (Metric.decision): "argmax" takes the class of highest probability; "prior" first divides each class
probability by that class's frequency in the training rows of the fit and renormalizes (the posterior the model would
give if the classes were equally frequent), which is the rule that suits balanced accuracy when the classes are
imbalanced. ProbaClassifier applies it when the model is built with balance=True, so selection, CV, external tests
and final models all score and average the corrected probabilities, and the training rows of each fit set its own
class frequencies.

Scores can take per-row weights. capped_weights() gives every protein at most `cap` mutations' worth of weight,
which keeps one heavily mutated protein from deciding the score of a new-protein fold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Metric:
    name: str = "pearson"              # "pearson", "spearman" or "balanced_accuracy"
    classes: tuple[float, ...] = ()    # classification: the labels, in the order of the probability columns
    decision: str = "argmax"           # classification: "argmax" or "prior" (see the module docstring)

    @property
    def balance(self) -> bool:
        """Whether classifiers for this task rescale their probabilities by the training class frequencies."""
        return self.classification and self.decision == "prior"

    @property
    def classification(self) -> bool:
        return self.name not in REGRESSION

    def score(self, pred: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
        if self.name == "pearson":
            return pearson(pred, y, w)
        if self.name == "spearman":
            return spearman(pred, y, w)
        if self.name == "balanced_accuracy":
            return balanced_accuracy(self.predicted_class(pred), y, self.classes, w)
        raise ValueError(self.name)

    def predicted_class(self, prob: np.ndarray) -> np.ndarray:
        return np.asarray(self.classes, dtype=float)[np.argmax(prob, axis=1)]

    def constant(self, y_train: np.ndarray):
        """What a model without features predicts: the training mean, or the training class frequencies."""
        if not self.classification:
            return float(y_train.mean())
        return np.array([np.mean(y_train == c) for c in self.classes])

    def report(self, pred: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> dict:
        """The headline score plus the other numbers usually reported for this kind of task."""
        if not self.classification:
            return {"pearson": pearson(pred, y, w), "spearman": spearman(pred, y, w), "n": int(len(y))}
        yhat = self.predicted_class(pred)
        cm = confusion(yhat, y, self.classes, w)
        return {"balanced_accuracy": balanced_accuracy(yhat, y, self.classes, w),
                "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0,
                "gc2": gc2(cm), "normalized_gc2": gc2(_row_normalized(cm)), "n": int(len(y)),
                "confusion": cm.tolist()}


PEARSON = Metric()
REGRESSION = ("pearson", "spearman")


def metric_from(spec) -> Metric:
    """None or "pearson" -> Pearson; "spearman" -> Spearman; {"name": "balanced_accuracy", "classes": [-1, 0, 1]}
    -> classification. A deep mutational scan is scored by Spearman: its assays are monotone but far from linear,
    with a crowd of dead variants at the floor, and the published benchmarks rank on it."""
    if spec in (None, "", "pearson"):
        return PEARSON
    if spec == "spearman":
        return Metric("spearman")
    if isinstance(spec, str):
        raise ValueError(f"metric {spec!r} needs its classes")
    decision = spec.get("decision", "argmax")
    if decision not in DECISIONS:
        raise ValueError(f"decision {decision!r}: expected one of {DECISIONS}")
    return Metric(spec["name"], tuple(float(c) for c in spec.get("classes", ())), decision)


DECISIONS = ("argmax", "prior")


def pearson(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        if np.std(a) == 0 or np.std(b) == 0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    w = w / w.sum()
    da, db = a - np.sum(w * a), b - np.sum(w * b)
    va, vb = np.sum(w * da * da), np.sum(w * db * db)
    return 0.0 if va == 0 or vb == 0 else float(np.sum(w * da * db) / np.sqrt(va * vb))


def spearman(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    """Pearson's r between the ranks, ties averaged, so the weights carry over unchanged."""
    return pearson(_ranks(np.asarray(a, dtype=float)), _ranks(np.asarray(b, dtype=float)), w)


def _ranks(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=np.float64)
    ranks[order] = np.arange(len(v), dtype=np.float64)
    sorted_v = v[order]
    start = 0
    for stop in range(1, len(v) + 1):   # a run of equal values shares their mean rank
        if stop == len(v) or sorted_v[stop] != sorted_v[start]:
            if stop - start > 1:
                ranks[order[start:stop]] = ranks[order[start:stop]].mean()
            start = stop
    return ranks


def balanced_accuracy(yhat: np.ndarray, y: np.ndarray, classes, w: np.ndarray | None = None) -> float:
    """Mean recall over the classes present in y (with weights: weighted recall)."""
    w = np.ones(len(y)) if w is None else w
    recalls = []
    for c in classes:
        mask = y == c
        total = w[mask].sum()
        if total > 0:
            recalls.append(w[mask & (yhat == c)].sum() / total)
    return float(np.mean(recalls)) if recalls else 0.0


def confusion(yhat: np.ndarray, y: np.ndarray, classes, w: np.ndarray | None = None) -> np.ndarray:
    """Rows: true class, columns: predicted class (weighted counts)."""
    w = np.ones(len(y)) if w is None else w
    return np.array([[w[(y == t) & (yhat == p)].sum() for p in classes] for t in classes], dtype=float)


def _row_normalized(cm: np.ndarray) -> np.ndarray:
    rows = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)


def gc2(cm: np.ndarray) -> float:
    """Generalized squared correlation (GC2) of a confusion matrix."""
    total = cm.sum()
    if total == 0 or cm.shape[0] < 2:
        return 0.0
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / total
    ok = expected > 0
    return float(np.sum((cm[ok] - expected[ok]) ** 2 / expected[ok]) / (total * (cm.shape[0] - 1)))


def capped_weights(groups: np.ndarray, cap: float | None) -> np.ndarray | None:
    """Weight min(1, cap / rows of the group) per row: each group (protein) counts at most `cap` rows."""
    if not cap:
        return None
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return np.minimum(1.0, cap / counts[inverse])


class ProbaClassifier:
    """Wraps a scikit-learn classifier so that predict() returns one probability column per class of `classes`
    (a class missing from a training part gets probability 0), whatever classes that part happened to contain.
    With balance=True the probabilities are divided by the class frequencies of the training rows and renormalized."""

    def __init__(self, model, classes, balance: bool = False) -> None:
        self.model, self.classes, self.balance = model, [float(c) for c in classes], balance
        self.prior: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ProbaClassifier":
        self.model.fit(X, y)
        self.prior = np.array([np.mean(np.asarray(y, dtype=float) == c) for c in self.classes])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        prob = self.model.predict_proba(X)
        out = np.zeros((len(X), len(self.classes)))
        for j, c in enumerate(self.model.classes_):
            out[:, self.classes.index(float(c))] = prob[:, j]
        if self.balance:
            seen = self.prior > 0
            out[:, seen] /= self.prior[seen]
            out /= out.sum(axis=1, keepdims=True)
        return out


def make_model(learner: str, params: dict, seed: int, classes=(), balance: bool = False):
    """GradientBoostingRegressor for regression, or the classifier with the same settings wrapped as above."""
    if learner.endswith("_classifier"):
        from sklearn.ensemble import GradientBoostingClassifier
        return ProbaClassifier(GradientBoostingClassifier(**params, random_state=seed), classes, balance)
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(**params, random_state=seed)
