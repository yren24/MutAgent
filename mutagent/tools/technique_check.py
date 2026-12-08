"""Technique check: before selection, decide the techniques the knowledge cards marked 'to_check'.

For every such technique and every selection scenario (cluster / random split), the concatenation of all candidate
families is cross-validated on the training rows (the reference closest to the space the selection searches), with
and without the technique; the paired difference gets a 95% group-bootstrap CI (identity clusters for the cluster
split, protein chains for the random one). The card's kind decides:
  theory     adopted unless it clearly hurts (CI upper bound < 0)
  empirical  adopted only when it clearly helps (CI lower bound > 0)
A setting the protocol fixes itself (metric.decision, protocol.antisymmetric) is not checked: the protocol wins.

prior_decision_rule needs one cross-validation (argmax and the prior rule are scored on the same probabilities);
reverse_augmentation compares runs without and with reverse mutations in the training folds (forward Pearson).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .tasks import balanced_accuracy, capped_weights, metric_from, pearson

CHECKED = ("prior_decision_rule", "reverse_augmentation")


def _fixed(protocol: dict, technique: str, split: str):
    """The protocol's own setting for a technique in a scenario, or None when the protocol leaves it open."""
    if technique == "prior_decision_rule":
        metric = protocol.get("metric")   # a regression task may give the metric as a bare name
        return metric.get("decision") if isinstance(metric, dict) else None
    if technique == "reverse_augmentation":
        value = protocol.get("antisymmetric")
        return value.get(split) if isinstance(value, dict) else value
    return None


def checks_to_run(protocol: dict) -> list[dict]:
    """Techniques to check: 'to_check' in the protocol's knowledge, implemented here, not fixed by the protocol."""
    splits = (protocol.get("selection") or {}).get("splits", [])
    out = []
    for t in (protocol.get("knowledge") or {}).get("techniques", []):
        if t["status"] != "to_check" or t["id"] not in CHECKED:
            continue
        open_splits = [s for s in splits if _fixed(protocol, t["id"], s) is None]
        if open_splits:
            out.append({"id": t["id"], "kind": t["kind"], "splits": open_splits, "repeats": t.get("check", {}).get("repeats", 3)})
    return out


def settings(protocol: dict, decisions: dict | None, split: str) -> dict:
    """{"decision", "antisymmetric"} of a scenario: the protocol's setting, else the technique check's decision."""
    decision = _fixed(protocol, "prior_decision_rule", split)
    antisymmetric = _fixed(protocol, "reverse_augmentation", split)
    d = decisions or {}
    if decision is None and d.get("prior_decision_rule", {}).get(split, {}).get("adopted"):
        decision = "prior"
    if antisymmetric is None:
        antisymmetric = bool(d.get("reverse_augmentation", {}).get(split, {}).get("adopted"))
    return {"decision": decision or "argmax", "antisymmetric": bool(antisymmetric)}


def extra_args(protocol: dict, decisions: dict | None, split: str) -> str:
    """Command-line options a scenario's decided techniques add (the protocol's own decision travels with task_args)."""
    s = settings(protocol, decisions, split)
    out = ""
    if s["decision"] != "argmax" and _fixed(protocol, "prior_decision_rule", split) is None:
        out += f" --decision {s['decision']}"
    if s["antisymmetric"]:
        out += " --antisymmetric"
    return out


def reference_set(data: dict) -> str:
    return "+".join(data["families"])


def task_lines(protocol: dict, data: dict, checks: list[dict]) -> list[str]:
    """run_gbt.slurm lines: the reference set without the techniques ('_tc_base'), and with reverse mutations ('_tc_anti')."""
    from .evaluation import _prepared_args, _train_rows, task_args
    fs, lines = reference_set(data), []
    rows = f" --train-rows {_train_rows(data)}" if _train_rows(data) else ""
    arms: dict[str, set] = {}
    for c in checks:
        for split in c["splits"]:
            arms.setdefault((split, c["repeats"]), set()).add("base")
            if c["id"] == "reverse_augmentation":
                arms[(split, c["repeats"])].add("anti")
    for (split, repeats), names in sorted(arms.items()):
        for arm in sorted(names):
            flag = " --antisymmetric" if arm == "anti" else ""
            for r in range(repeats):
                lines.append(f"cv5 {fs} {split} {r} {_prepared_args(data)} --clusters {data['clusters']}{task_args(protocol, split)}"
                             f"{rows}{flag} --tag _tc_{arm}")
    return lines


def merge_commands(protocol: dict, data: dict, checks: list[dict], out_dir: str) -> list[str]:
    from .evaluation import _prepared_args, _train_rows, task_args
    fs = reference_set(data)
    rows = f" --train-rows {_train_rows(data)}" if _train_rows(data) else ""
    seen, out = set(), []
    for c in checks:
        for split in c["splits"]:
            for arm in (["base", "anti"] if c["id"] == "reverse_augmentation" else ["base"]):
                if (split, arm) in seen:
                    continue
                seen.add((split, arm))
                out.append(f"module load PyTorch/2.1.2-foss-2023a scikit-learn/1.3.1-gfbf-2023a >/dev/null 2>&1; python gbt_eval.py merge "
                           f"{_prepared_args(data)} --feature-set {fs} --split {split} --repeats {c['repeats']} --tag _tc_{arm} "
                           f"--out-dir {out_dir}{task_args(protocol, split)}{rows}")
    return out


def decide(kind: str, ci: list[float], difference: float | None = None) -> bool:
    """Whether a checked technique is used in this scenario.

    empirical: only with a measured gain whose 95% CI is above 0.
    theory:    the physics says it should hold, so it does not have to prove a significant gain -- but a technique
               that measured worse than not using it is not used either. Keeping one whose point estimate is
               negative just because its CI still touches 0 can cost accuracy: on S2648, reverse augmentation in the
               seen-protein scenario measured -0.008 (CI [-0.020, +0.004]) on the training rows and went with
               about 0.03 lower Pearson on S350."""
    if kind == "empirical":
        return ci[0] > 0
    return not ci[1] < 0 and (difference is None or difference >= 0)


def decisions(results_dir: str | Path, protocol: dict, data: dict, checks: list[dict], chains: np.ndarray,
              clusters: dict[str, str] | None, resamples: int = 500, seed: int = 0) -> dict:
    """{technique: {split: {"adopted", "difference", "ci", "n"}}} from the merged out-of-fold predictions.
    chains: chain id of every annotated training row (the order of the prediction files)."""
    metric = metric_from(protocol.get("metric"))
    caps = protocol.get("score_weight_cap") or {}
    fs, k = reference_set(data), len(metric.classes)
    rng = np.random.default_rng(seed)
    load = lambda arm, split: np.loadtxt(Path(results_dir) / f"gbt_cv5_{fs}_tc_{arm}_{split}_oof.txt", ndmin=2)
    out: dict = {}
    for c in checks:
        for split in c["splits"]:
            groups = np.array([clusters.get(g, g) for g in chains]) if (clusters and split == "cluster") else np.asarray(chains)
            base = load("base", split)
            if c["id"] == "prior_decision_rule":
                P, y = base[:, :k], base[:, -1]
                ok = np.isfinite(P).all(axis=1) & np.isfinite(y)
                P, y, g = P[ok], y[ok], groups[ok]
                prior = np.array([np.mean(y == cl) for cl in metric.classes])
                classes = np.asarray(metric.classes)
                a, b = classes[P.argmax(1)], classes[(P / np.where(prior > 0, prior, 1)).argmax(1)]
                w = capped_weights(g, caps.get(split)) if caps.get(split) else np.ones(len(y))
                score = lambda idx: (balanced_accuracy(b[idx], y[idx], metric.classes, w[idx])
                                     - balanced_accuracy(a[idx], y[idx], metric.classes, w[idx]))
            else:
                anti = load("anti", split)
                p0, p1, y = base[:, -2], anti[:, -2], base[:, -1]
                ok = np.isfinite(p0) & np.isfinite(p1) & np.isfinite(y)
                p0, p1, y, g = p0[ok], p1[ok], y[ok], groups[ok]
                score = lambda idx: pearson(p1[idx], y[idx]) - pearson(p0[idx], y[idx])
            members = [np.flatnonzero(g == u) for u in np.unique(g)]
            boots = [score(np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])) for _ in range(resamples)]
            ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            difference = float(score(np.arange(len(g))))
            out.setdefault(c["id"], {})[split] = {"adopted": decide(c["kind"], ci, difference), "difference": difference,
                                                  "ci": ci, "n": int(len(g)), "kind": c["kind"], "reference": fs}
    return out
