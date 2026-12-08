"""Cards the language model proposes after a run, for a person to approve (design phase G).

What the agent knows about this kind of work lives in cards: pitfalls (a problem, how to detect, repair and verify
it) and techniques (a method, when it applies and how to check it). They were all written by hand. After a run the
model has seen something nobody wrote down yet — a problem that cost 40 rows, a setting that mattered — and can
propose a card for it.

A proposal is not knowledge. Every card arrives with status "proposed" and changes nothing: the conditions of a
technique card are machine-checkable facts, so code first refuses any card whose conditions it cannot evaluate,
whose id already exists, or whose fields do not fit the shape of the cards in use. What survives is written to
<runs_dir>/proposed_cards.json for a person to read; `cli approve-card` moves one into the knowledge base.

The run that proposes a card never benefits from it. That is the point: a card has to be read, and the next run
is where it can first matter.
"""
from __future__ import annotations

import json
from pathlib import Path

PITFALL_FIELDS = ("id", "title", "description", "check", "detect", "repair", "verify")
TECHNIQUE_FIELDS = ("id", "title", "kind", "rationale", "applies_if", "action")
KINDS = ("rule", "theory", "empirical")
CONDITION_KEYS = ("all", "any", "always", "fact")

SCHEMA = {"type": "object", "required": ["pitfalls", "techniques", "summary"], "properties": {
    "summary": {"type": "string"},
    "pitfalls": {"type": "array", "description": "problems this run met that no card describes yet", "items": {
        "type": "object", "required": ["id", "title", "description", "detect", "repair", "verify"], "properties": {
            "id": {"type": "string", "description": "short snake_case name"}, "title": {"type": "string"},
            "description": {"type": "string", "description": "what happened, with the numbers of this run"},
            "check": {"type": "string", "description": "the data check that would find it"},
            "detect": {"type": "string"}, "repair": {"type": "string"}, "verify": {"type": "string"}}}},
    "techniques": {"type": "array", "description": "methods worth trying on a future task of this kind", "items": {
        "type": "object", "required": ["id", "title", "kind", "rationale", "applies_if", "action"], "properties": {
            "id": {"type": "string"}, "title": {"type": "string"},
            "kind": {"type": "string", "enum": list(KINDS)},
            "rationale": {"type": "string"},
            "applies_if": {"type": "object", "description": "conditions on run facts, e.g. "
                           "{\"all\": [{\"fact\": \"label.type\", \"eq\": \"regression\"}]}"},
            "action": {"type": "object", "description": "what it changes in the protocol"},
            "evidence": {"type": "string", "description": "what in this run suggests it"}}}}}}


def _conditions(applies_if: dict) -> list[dict]:
    """Every leaf condition of a card's applies_if, so their facts can be checked."""
    if not isinstance(applies_if, dict):
        return []
    if "fact" in applies_if:
        return [applies_if]
    out: list[dict] = []
    for key in ("all", "any"):
        for item in applies_if.get(key, []) or []:
            out += _conditions(item)
    return out


def check_pitfall(card: dict, known: set[str]) -> list[str]:
    problems = [f"missing {f}" for f in PITFALL_FIELDS if f not in ("check",) and not str(card.get(f, "")).strip()]
    if card.get("id") in known:
        problems.append(f"a pitfall with id {card.get('id')!r} exists already")
    return problems


def check_technique(card: dict, known: set[str], facts: dict) -> list[str]:
    problems = [f"missing {f}" for f in TECHNIQUE_FIELDS if not card.get(f)]
    if card.get("id") in known:
        problems.append(f"a technique with id {card.get('id')!r} exists already")
    if card.get("kind") not in KINDS:
        problems.append(f"kind must be one of {', '.join(KINDS)}")
    applies = card.get("applies_if") or {}
    if not isinstance(applies, dict) or not (set(applies) & set(CONDITION_KEYS)):
        problems.append("applies_if must be {\"always\": true} or hold conditions under \"all\" / \"any\"")
    elif not applies.get("always"):
        conditions = _conditions(applies)
        if not conditions:
            problems.append("applies_if holds no conditions")
        for condition in conditions:
            if condition.get("fact") not in facts:
                problems.append(f"applies_if uses {condition.get('fact')!r}, which is not a fact this run computes")
    if not isinstance(card.get("action"), dict) or not card["action"]:
        problems.append("action must say what the technique changes")
    if card.get("kind") in ("theory", "empirical") and not card.get("check"):
        problems.append("a theory or empirical technique needs a check; only a rule applies without one")
    return problems


def review(answer: dict, pitfalls: list[dict], techniques: list[dict], facts: dict) -> dict:
    """Split what the model proposed into cards that could be used and cards code refuses, with the reason."""
    known_p = {p.get("id") for p in pitfalls}
    known_t = {t.get("id") for t in techniques}
    accepted, refused = [], []
    for card in (answer.get("pitfalls") or [])[:3]:
        problems = check_pitfall(card, known_p)
        entry = {"type": "pitfall", **card, "status": "proposed"}
        (refused if problems else accepted).append({**entry, "problems": problems} if problems else entry)
    for card in (answer.get("techniques") or [])[:3]:
        problems = check_technique(card, known_t, facts)
        entry = {"type": "technique", **card, "status": "proposed"}
        (refused if problems else accepted).append({**entry, "problems": problems} if problems else entry)
    return {"summary": str(answer.get("summary", ""))[:600], "accepted": accepted, "refused": refused}


def write(folder: str | Path, run: str, proposals: dict) -> Path:
    """Append this run's proposals to <folder>/proposed_cards.json, which a person reads."""
    path = Path(folder) / "proposed_cards.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    entries.append({"run": run, **proposals})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n")
    return path


def approve(memory, proposal: dict) -> dict:
    """Move one approved card into the knowledge base. The card keeps who approved it and when."""
    import time
    card = {k: v for k, v in proposal.items() if k not in ("type", "problems", "status")}
    card["status"] = "active"
    card["approved_by"], card["approved"] = "human", time.strftime("%Y-%m-%d")
    if proposal["type"] == "pitfall":
        memory.add_pitfall({**card, "valid": True})
    else:
        cards = memory.technique_cards()
        if any(c.get("id") == card["id"] for c in cards):
            raise ValueError(f"technique {card['id']!r} exists already")
        memory._write("technique_cards", cards + [card])
    return card
