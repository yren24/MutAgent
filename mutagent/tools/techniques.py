"""Technique cards (knowledge/technique_cards.json): when a technique applies, and what the run does about it.

A card's condition is evaluated on the run facts (tools/facts.py) with three outcomes: true, false, or unknown (a fact
is missing or still 'unconfirmed'). The kind of the card decides what follows when it applies:

  rule       applied directly (e.g. score_weight_cap, blind_rows_excluded, primary_scenario)
  theory     applied by default; the technique check on the training rows only drops it when it clearly hurts
  empirical  applied only when the technique check on the training rows shows a gain (CI lower bound > 0)

Unknown conditions are reported ("would apply if ... were confirmed") and fall back to the card's
default_if_unconfirmed, so an unconfirmed property never switches a technique on silently.
"""
from __future__ import annotations

OPS = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
       "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b, "in": lambda a, b: a in b}


def holds(condition: dict, facts: dict) -> tuple[bool | None, list[str]]:
    """(True / False / None for unknown, the facts that were missing or unconfirmed)."""
    if condition.get("always"):
        return True, []
    if "all" in condition or "any" in condition:
        parts = [holds(c, facts) for c in condition.get("all", condition.get("any", []))]
        values, unknown = [v for v, _ in parts], [u for _, us in parts for u in us]
        if "all" in condition:
            value = False if False in values else (None if None in values else True)
        else:
            value = True if True in values else (None if None in values else False)
        return value, unknown
    if "not" in condition:
        value, unknown = holds(condition["not"], facts)
        return (None if value is None else not value), unknown
    name = condition["fact"]
    value = facts.get(name)
    if value is None or value == "unconfirmed":
        return None, [name]
    op = next(k for k in OPS if k in condition)
    try:
        return bool(OPS[op](value, condition[op])), []
    except TypeError:
        return None, [name]


def assess(cards: list[dict], facts: dict) -> list[dict]:
    """One entry per active card: whether it applies and what the run does with it."""
    out = []
    for card in cards:
        if card.get("status", "active") != "active":
            continue
        applies, unknown = holds(card.get("applies_if", {"always": True}), facts)
        kind = card.get("kind", "empirical")
        if applies is None:
            status = "unconfirmed"
        elif not applies:
            status = "not_applicable"
        elif kind == "rule":
            status = "applied"
        else:
            status = "to_check"   # theory: on unless the check finds harm; empirical: off unless the check finds a gain
        entry = {"id": card["id"], "kind": kind, "status": status, "action": card.get("action", {})}
        if unknown:
            entry["unknown_facts"] = sorted(set(unknown))
        if status == "to_check":
            entry["check"] = card.get("check", {})
            entry["default"] = kind == "theory"
        if status == "unconfirmed":
            entry["default"] = bool(card.get("default_if_unconfirmed", False))
        out.append(entry)
    return out


def summary_lines(assessment: list[dict]) -> list[str]:
    """Plain lines for the report."""
    text = {"applied": "applied (rule)", "to_check": "applies; checked on the training rows before selection",
            "not_applicable": "does not apply", "unconfirmed": "would apply if {facts} were confirmed; off for now"}
    return [f"{a['id']}: " + text[a["status"]].format(facts=", ".join(a.get("unknown_facts", []))) for a in assessment]
