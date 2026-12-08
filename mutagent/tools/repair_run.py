"""Try to repair a data-check finding with a program the language model writes (design phase F).

One attempt per finding, and only for findings the rules could not already repair:

  1. the model is shown the finding, a few rows and what the table means, and writes repair(table, context)
  2. the program runs in the sandbox, on a copy of the rows (tools/sandbox.py)
  3. code checks what came back (tools/repair_check.py): labels unchanged, no invented rows, identity kept, at
     most 2% of rows dropped, and the finding's own test satisfied afterwards
  4. a repair that passes every check is applied to the annotated table and recorded with the program, its id and
     what it changed; the program enters memory as "proposed", so a person reads it before it is reused

Anything else leaves the table untouched and the finding for the QC gate, which is where it would have gone
without this step. A repair never decides whether a finding is acceptable: it either removes the problem or not.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import repair_check, sandbox

REPAIRABLE = {"mapping"}   # checks whose findings are about rows of the annotated table
SHOW_ROWS = 8


def affected(rows: list[dict], finding: dict) -> list[dict]:
    """The rows a finding is about: the ones carrying a row problem, else all of them."""
    from .qc import ROW_PROBLEMS
    hit = [r for r in rows if r.get("status") in ROW_PROBLEMS]
    return hit or rows


ANNOTATED_TO_ROW = {"pdb": "protein", "wt_aa": "wt", "mt_aa": "mt"}   # the annotated table's names vs read_rows'


def still_a_problem(row: dict, spec: dict | None) -> str | None:
    """The row problem of an annotated row, recomputed from its fields by the same code preparation used. The repair
    program only rewrites the fields; what that means for the row's status is decided here, not by the program."""
    from .prepare import row_problem
    r = {ANNOTATED_TO_ROW.get(k, k): v for k, v in row.items()}
    r.setdefault("position", 0)
    r["excluded"] = row.get("status") == "excluded_by_spec"
    return row_problem(r, spec or {})


def settle_status(rows: list[dict], spec: dict | None) -> list[dict]:
    """After a repair, a row whose problem is gone gets its ordinary status back: mapped when it sits on a residue
    of the processed structure (it has a model index), otherwise the status the mapping gave it."""
    from .qc import ROW_PROBLEMS
    out = []
    for row in rows:
        if row.get("status") in ROW_PROBLEMS and not still_a_problem(row, spec):
            row = {**row, "status": "mapped" if str(row.get("model_index", "")).strip() else "residue_not_in_structure"}
        out.append(row)
    return out


def problem_test(finding: dict, spec: dict | None = None):
    """What must be true after the repair for the finding to be gone. None when no repair is attempted.

    Only findings the table itself settles are offered to the model. Whether a residue exists in the processed
    structure is decided by the structure, not by the table, so a row that did not map cannot be repaired from the
    rows alone: a program that set those rows to 'mapped' would be inventing the mapping.
    What the table does settle is how its own fields are written: a pH with a comma decimal, a label that is not a
    number, an identifier the pattern could not parse."""
    if finding.get("problem") != "row_status":
        return None
    return lambda rows: not any(still_a_problem(r, spec) for r in rows)


def context_for(finding: dict, dataset: str, spec: dict | None, rows: list[dict]) -> dict:
    return {"dataset": dataset, "finding": finding.get("message", ""), "check": finding.get("check"),
            "columns": sorted(rows[0]) if rows else [],
            "statuses": sorted({str(r.get("status")) for r in rows}),
            "numbering": (spec or {}).get("numbering"), "label": (spec or {}).get("label", {}),
            "note": "status 'mapped' means the row sits on a residue of the processed structure and its wild-type "
                    "residue matches; any other status means it could not be used."}


def attempt(llm, finding: dict, table_path: str | Path, dataset: str, spec: dict | None,
            known: dict[str, dict] | None = None) -> dict:
    """One repair attempt for one finding. Returns a record: {"status", "program", "program_id", "checks", ...}.
    status is "repaired", "refused" (ran but failed a check), "declined" (the model says it cannot), "no_program"
    or "error". Only "repaired" means the table on disk was changed."""
    path = Path(table_path)
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields, rows = reader.fieldnames or [], list(reader)
    test = problem_test(finding, spec)
    if test is None or test(rows):
        return {"status": "not_attempted", "reason": "the finding has no row-level test, or nothing is wrong now"}
    context = context_for(finding, dataset, spec, rows)
    try:
        answer = llm.write_repair(finding, affected(rows, finding)[:SHOW_ROWS] or rows[:SHOW_ROWS], context) or {}
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    if not answer.get("program"):
        return {"status": "no_program", "reason": "no repair program was written"}
    if answer.get("cannot_fix"):
        return {"status": "declined", "reason": answer.get("explanation", "")[:400],
                "program_id": repair_check.program_id(answer["program"])}
    program = answer["program"]
    pid = repair_check.program_id(program)
    record = {"program": program, "program_id": pid, "explanation": answer.get("explanation", "")[:600],
              "what_it_changes": answer.get("what_it_changes", "")[:400], "dataset": dataset,
              "finding": finding.get("message", "")[:300],
              "known": (known or {}).get(pid, {}).get("status", "new")}
    run = sandbox.run_repair(program, rows, context)
    if not run["ok"]:
        return {**record, "status": "error", "reason": run["error"], "stderr": run["stderr"][-600:]}
    repaired_rows = settle_status(run["rows"], spec)   # code decides what the repaired fields mean for the status
    checks = repair_check.check(rows, repaired_rows, problem_fixed=test)
    record["checks"] = checks
    if not checks["ok"]:
        return {**record, "status": "refused", "reason": "; ".join(checks["problems"][:4])}
    repaired = {str(r["row_id"]): r for r in repaired_rows}
    kept = [repaired.get(str(r["row_id"]), r) for r in rows if str(r["row_id"]) in repaired]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**{k: "" for k in fields}, **r} for r in kept)
    return {**record, "status": "repaired", "rows_before": len(rows), "rows_after": len(kept),
            "dropped": checks["summary"]["dropped"], "fields_changed": checks["summary"]["fields_changed"]}


def memory_entry(record: dict) -> dict:
    """What memory keeps about a program that was used: enough for a person to read and approve it later."""
    return {"id": record["program_id"], "status": "proposed", "program": record["program"],
            "explanation": record.get("explanation", ""), "what_it_changes": record.get("what_it_changes", ""),
            "first_finding": record.get("finding", ""), "first_dataset": record.get("dataset", ""),
            "checks": json.loads(json.dumps(record.get("checks", {}), default=str))}
