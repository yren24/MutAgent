"""Turn the selections of all outer folds into one recommended combination, by a fixed rule.

Rule (fixed before it is applied to a new task): a unit enters the recommendation when it is selected in at
least `threshold` of the outer folds. Families that carry similar information and replace one another
(e.g. the topology families) form one unit, counted as selected when any member is; the member selected
most often represents the unit. Ties go to the member listed first.

When no unit reaches the threshold (every outer fold picked something, but no unit consistently), the unit selected
most often is recommended alone (ties: alphabetical); "no features" is not a model. The validation then tests the
borderline units against it on the training rows.
"""
from __future__ import annotations

from collections import Counter


def recommend(selected_sets: list[list[str]], interchangeable: dict[str, list[str]],
              threshold: float = 0.5) -> dict:
    n = len(selected_sets)
    if not n:
        raise ValueError("no selections")
    unit_of = {f: unit for unit, members in interchangeable.items() for f in members}
    picks = Counter(f for s in selected_sets for f in set(s))
    units = sorted({unit_of.get(f, f) for f in picks})
    rows = []
    for unit in units:
        members = interchangeable.get(unit, [unit])
        freq = sum(any(f in s for f in members) for s in selected_sets) / n
        representative = max(members, key=lambda f: (picks[f], -members.index(f)))
        rows.append({"unit": unit, "frequency": round(freq, 3), "representative": representative,
                     "members": {f: round(picks[f] / n, 3) for f in members if picks[f]},
                     "recommended": freq >= threshold})
    rows.sort(key=lambda r: (-r["frequency"], r["unit"]))
    rule = f"unit selected in >= {threshold:.0%} of {n} outer folds; interchangeable families counted as one unit"
    fallback = bool(rows) and not any(r["recommended"] for r in rows)
    if fallback:
        rows[0]["recommended"] = True
        rule += f"; no unit reached {threshold:.0%}, so the most frequent one ({rows[0]['unit']}) is recommended"
    return {"rule": rule, "families": [r["representative"] for r in rows if r["recommended"]], "units": rows,
            "fallback": fallback}

