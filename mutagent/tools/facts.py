"""Facts of a run, computed by code, that the conditions of the knowledge cards are evaluated on.

Nothing here is a judgement of the language model: label type and class fractions come from the training rows, protein
dominance from their protein ids, the scenario of every test set from how many of its rows sit on training proteins,
and invertibility from the descriptor cards. The one property a model may propose (for a task without a card) is
whether its label is antisymmetric; until a person confirms it, the task card marks it "unconfirmed" and the fact is
reported as such, so conditions that need it evaluate to unknown instead of true or false.
"""
from __future__ import annotations

from collections import Counter

SEEN_FRACTION_THRESHOLD = 0.5   # technique card primary_scenario


def _labelled(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("status", "mapped") == "mapped" and r.get("label") not in ("", None)]


def seen_fraction(test_rows: list[dict], train_rows: list[dict]) -> float:
    """Share of test rows whose protein (PDB id) also occurs among the training rows."""
    train = {r["pdb"] for r in train_rows}
    rows = _labelled(test_rows) or test_rows
    return sum(r["pdb"] in train for r in rows) / len(rows) if rows else 0.0


def primary_scenario(seen: float, threshold: float = SEEN_FRACTION_THRESHOLD) -> str:
    """'random' (seen proteins) when most test rows sit on training proteins, otherwise 'cluster' (new proteins)."""
    return "random" if seen >= threshold else "cluster"


def run_facts(task: str, task_card: dict, label: dict, metric: dict | str | None, train_rows: list[dict],
              tests: dict[str, dict], candidates: list[str], feature_cards: dict[str, dict]) -> dict:
    """train_rows: annotated rows of the training part; tests: {name: {"rows": [...], "subset_of_train": bool}}.
    metric: the protocol's, as a mapping or, for a regression task, as a bare name."""
    facts: dict = {"task.name": task}
    facts["label.type"] = label.get("type") or task_card.get("label_type")
    antisymmetric = task_card.get("antisymmetric")
    facts["label.antisymmetric"] = "unconfirmed" if task_card.get("status", "active") != "active" else antisymmetric
    named = metric if isinstance(metric, str) else (metric or {}).get("name")
    facts["metric.name"] = named or task_card.get("metric")
    rows = _labelled(train_rows)
    facts["data.n_train"] = len(rows)
    if rows:
        proteins = Counter(r["pdb"] for r in rows)
        facts["data.n_proteins"] = len(proteins)
        facts["data.top2_protein_fraction"] = round(sum(n for _, n in proteins.most_common(2)) / len(rows), 4)
    if facts["label.type"] == "classification" and rows:
        counts = Counter(float(r["label"]) for r in rows)
        fractions = {f"{c:g}": round(n / len(rows), 4) for c, n in sorted(counts.items())}
        facts["classes.fractions"] = fractions
        facts["classes.min_fraction"] = min(fractions.values())
    cards = [feature_cards.get(f, {}) for f in candidates]
    facts["families.all_invertible"] = bool(candidates) and all(c.get("inversion") for c in cards)
    facts["families.all_inversions_exact"] = bool(candidates) and all(c.get("inversion_exact") for c in cards)
    facts["families.with_known_issues"] = sorted(f for f, c in zip(candidates, cards) if c.get("known_issues"))
    subset = False
    for name, test in tests.items():
        seen = round(seen_fraction(test["rows"], train_rows), 4)
        facts[f"tests.{name}.seen_fraction"] = seen
        facts[f"tests.{name}.primary_scenario"] = primary_scenario(seen)
        facts[f"tests.{name}.subset_of_train"] = bool(test.get("subset_of_train"))
        subset |= bool(test.get("subset_of_train"))
    facts["tests.any_subset_of_train"] = subset
    return facts
