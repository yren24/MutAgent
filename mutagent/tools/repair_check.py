"""What a repair program is allowed to change, checked by code after it has run (design phase F).

The language model writes the program; these rules decide whether its output is used. They are deliberately strict,
because a repair that quietly drops inconvenient rows or edits labels would bias every number that follows:

  labels_unchanged      a row that stays keeps its label exactly; labels are measurements, never repaired
  no_new_rows           every returned row carries a row_id of the input; nothing is invented or duplicated
  keeps_most_rows       at most `max_dropped` of the rows may disappear (dropping rows is the one thing that
                        always "fixes" a problem, so it is capped and reported)
  identity_kept         protein, chain and the mutant residue of a row are not rewritten; a repair may change
                        the position it maps to, not which mutation the row is
  problem_fixed         the finding that asked for the repair no longer holds (the caller supplies the test)

A repair that passes is still only a proposal the first time that program is seen: memory records it as
"proposed" and a person reads it before it is trusted again (knowledge/repair_programs.json).
"""
from __future__ import annotations

import hashlib

KEEPS = ("pdb", "chain", "mt_aa", "wt_aa", "label")   # a row's identity and its measurement
MAX_DROPPED_FRACTION = 0.02


def program_id(program: str) -> str:
    """Stable name of a repair program, so a reviewed one is recognised when it comes back."""
    return hashlib.sha256(program.strip().encode()).hexdigest()[:16]


def check(before: list[dict], after: list[dict], problem_fixed=None,
          max_dropped_fraction: float = MAX_DROPPED_FRACTION) -> dict:
    """{"ok", "problems", "summary"} for what a repair program returned, against the rows it was given."""
    problems: list[str] = []
    by_id = {str(r.get("row_id")): r for r in before}
    seen: set[str] = set()
    changed: dict[str, int] = {}
    for row in after:
        rid = str(row.get("row_id"))
        original = by_id.get(rid)
        if original is None:
            problems.append(f"row_id {rid!r} is not one of the rows the program was given")
            continue
        if rid in seen:
            problems.append(f"row_id {rid!r} is returned more than once")
            continue
        seen.add(rid)
        for field in KEEPS:
            if field in original and str(row.get(field, "")) != str(original[field]):
                problems.append(f"row {rid}: {field} was changed from {original[field]!r} to {row.get(field)!r}")
        for field in set(original) | set(row):
            if field not in KEEPS and str(row.get(field, "")) != str(original.get(field, "")):
                changed[field] = changed.get(field, 0) + 1
    dropped = [rid for rid in by_id if rid not in seen]
    if len(dropped) > max_dropped_fraction * max(len(before), 1):
        problems.append(f"{len(dropped)} of {len(before)} rows were dropped, more than the "
                        f"{max_dropped_fraction:.0%} a repair may drop")
    summary = {"rows_in": len(before), "rows_out": len(after), "dropped": len(dropped),
               "dropped_row_ids": dropped[:20], "fields_changed": changed}
    if problem_fixed is not None and not problems:
        verdict = problem_fixed(after)
        summary["problem_fixed"] = bool(verdict)
        if not verdict:
            problems.append("the problem the repair was written for is still there afterwards")
    return {"ok": not problems, "problems": problems, "summary": summary}
