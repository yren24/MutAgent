"""Draft a dataset spec from a raw table and a one-line statement of the task (design phase E).

A user brings a table and says what it is ("dTm in degrees C, Tm(mutant) - Tm(wild type), PDB codes and chains");
the language model reads the first lines of the table with the statement and drafts the spec (the layout of
configs/datasets/*.json, documented in tools/prepare.py). Code then checks the draft by reading the whole table with
the real reader (tools/prepare.read_rows) and testing every row: residues, labels, pH, PDB codes, and the sign
convention against the task card (most single mutations destabilize). The problems go back to the model, at most
MAX_TRIES times. The model names what it cannot tell from the statement and the table; such questions, a draft that
still fails, or a task without a task card stop the run for a person.

The draft never edits the table: labels are copied as they are and a reversed sign is declared, not flipped.
Spreadsheets (.xlsx) are converted once to a TSV next to the draft (first sheet, cell values as shown).
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from . import prepare as prepare_tools

MAX_TRIES = 3
SIGNS = ("negative_is_destabilizing", "positive_is_destabilizing")
REQUIRED = ("name", "task", "table", "columns", "numbering", "label", "structures", "role")
COLUMN_NAMES = ("protein", "chain", "partners", "wt", "position", "insertion", "mt", "mutation", "ph", "label")
ROW_PROBLEM_LIMIT = 0.01   # at most 1% of the rows: data problems, reported; more: the spec is probably wrong
ROW_PROBLEM_TEXT = {"id_not_parsed": "whose compound id the fields.pattern does not match",
                    "nonstandard_residue": "whose wild-type or mutant residue is not one of the 20 amino acids",
                    "not_a_substitution": "where the mutant equals the wild type",
                    "ph_not_a_number": "with a pH that is not a number between 0 and 14",
                    "label_not_a_number": "whose label is not a number",
                    "label_not_in_classes": "whose label is not one of the declared classes"}
# questions about these fields are answered by preparation (every row mapped onto its structure, wild type compared;
# QC stops the run on mismatches or missing structures), so they do not stop the drafting
VERIFIED_BY_MAPPING = ("numbering", "mutation_format", "structures", "columns.protein", "columns.chain", "columns.partners",
                       "columns.position", "columns.insertion", "columns.wt", "columns.mt", "columns.mutation")
DELIMITERS = {",": ",", "\t": "\t", "\\t": "\t", "tab": "\t", ";": ";", "whitespace": "whitespace"}

# what the model fills in; table, role, name and the structure folder come from the request, not from the model
SPEC_SCHEMA = {"type": "object", "required": ["task", "header", "delimiter", "columns", "numbering", "label", "structures",
                                              "questions", "rationale"], "properties": {
    "task": {"type": "string", "description": "id of an existing task card, or a new snake_case id for a new task"},
    "header": {"type": "boolean"},
    "delimiter": {"type": "string", "enum": [",", "\\t", ";", "whitespace"]},
    "columns": {"type": "object", "description": "column index (0-based, as a string) or header name for each field used",
                "properties": {k: {"type": "string"} for k in COLUMN_NAMES}},
    "mutation_format": {"type": "string", "enum": ["wt_pos_mt", "wt_chain_pos_mt"]},
    "fields": {"type": "object", "description": "only when one column packs several fields (an id such as "
               "rcsb_1A0N_B_A132F_8): the column and a Python regex whose named groups are the fields "
               "(protein, chain, wt, position, mt, ph, ...). Use it instead of columns for those fields.",
               "required": ["from", "pattern"],
               "properties": {"from": {"type": "string", "description": "column index (as a string) or header name"},
                              "pattern": {"type": "string"}}},
    "numbering": {"type": "string", "enum": ["author", "sequence"]},
    "label": {"type": "object", "required": ["name", "type"], "properties": {
        "name": {"type": "string"}, "unit": {"type": "string"}, "type": {"type": "string", "enum": ["regression", "classification"]},
        "sign": {"type": "string", "enum": list(SIGNS)},
        "classes": {"type": "object", "description": "label value -> meaning (classification)", "additionalProperties": {"type": "string"}}}},
    "structures": {"type": "object", "required": ["source"], "properties": {
        "source": {"type": "string", "enum": ["pdb", "alphafold", "local"]}}},
    "default_ph": {"type": "string"},
    "task_card": {"type": "object", "description": "only for a new task: what the label means and the physics behind it",
                  "properties": {"label": {"type": "string"}, "physics": {"type": "string"},
                                 "label_type": {"type": "string", "enum": ["regression", "classification"]},
                                 "antisymmetric": {"type": "boolean"}, "metric": {"type": "string", "enum": ["pearson", "spearman", "balanced_accuracy"]},
                                 "sign_check": {"type": "string"}}},
    "questions": {"type": "array", "description": "what the statement and the table do not settle (empty when nothing)",
                  "items": {"type": "object", "required": ["field", "question", "spec_depends_on_it"],
                            "properties": {"field": {"type": "string"}, "question": {"type": "string"},
                                           "spec_depends_on_it": {"type": "boolean", "description":
                                               "true when the spec you gave could be wrong depending on the answer"}}}},
    "rationale": {"type": "string"}}}

EXAMPLES = {
    "no header, column indices (S669)": {
        "task": "stability", "header": False, "delimiter": ",",
        "columns": {"protein": "0", "partners": "1", "chain": "2", "wt": "3", "position": "4", "mt": "5", "ph": "6", "label": "7"},
        "numbering": "author", "label": {"name": "ddG", "unit": "kcal/mol", "sign": "negative_is_destabilizing", "type": "regression"},
        "structures": {"source": "pdb"}},
    "header names, one mutation token": {
        "task": "stability", "header": True, "delimiter": "\\t",
        "columns": {"protein": "PDB", "chain": "Chain", "mutation": "Mutation", "label": "ddG_exp"},
        "mutation_format": "wt_pos_mt", "numbering": "author",
        "label": {"name": "ddG", "unit": "kcal/mol", "sign": "positive_is_destabilizing", "type": "regression"},
        "structures": {"source": "pdb"}},
}


# ---------------------------------------------------------------- spreadsheets

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def xlsx_rows(path: str | Path) -> list[list[str]]:
    """Cell values of the first sheet of an .xlsx file (standard library only; numbers as stored, shared strings
    resolved, empty cells as '')."""
    with zipfile.ZipFile(path) as book:
        names = set(book.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            for si in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
        sheet = "xl/worksheets/sheet1.xml" if "xl/worksheets/sheet1.xml" in names else sorted(
            n for n in names if n.startswith("xl/worksheets/sheet"))[0]
        rows = []
        for row in ElementTree.fromstring(book.read(sheet)).iter(f"{{{_NS['m']}}}row"):
            values: dict[int, str] = {}
            for cell in row.findall("m:c", _NS):
                col = _column_index(re.match(r"[A-Z]+", cell.get("r", "A")).group(0))
                kind, v = cell.get("t"), cell.find("m:v", _NS)
                if kind == "s" and v is not None:
                    text = shared[int(v.text)]
                elif kind == "inlineStr":
                    text = "".join(t.text or "" for t in cell.iter(f"{{{_NS['m']}}}t"))
                else:
                    text = v.text if v is not None and v.text is not None else ""
                values[col] = text.strip()
            if values:
                rows.append([values.get(i, "") for i in range(max(values) + 1)])
    return rows


def _column_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def text_table(source: str | Path, out_dir: str | Path) -> Path:
    """The table as text the reader understands: a .xlsx becomes <out_dir>/<stem>.tsv (once); other files are used
    where they are."""
    source = Path(source)
    if source.suffix.lower() != ".xlsx":
        return source
    target = Path(out_dir) / f"{source.stem}.tsv"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = xlsx_rows(source)
        width = max(len(r) for r in rows)
        with open(target, "w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, delimiter="\t", lineterminator="\n").writerows(r + [""] * (width - len(r)) for r in rows)
    return target


# ---------------------------------------------------------------- what the model sees

def preview(path: str | Path, head: int = 15, tail: int = 3) -> dict:
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    first = lines[0] if lines else ""
    guess = "\t" if "\t" in first else "," if "," in first else "whitespace"
    split = (lambda l: l.split()) if guess == "whitespace" else (lambda l: next(csv.reader([l], delimiter=guess)))
    records = [split(l) for l in lines]
    width = min((len(r) for r in records), default=0)
    constant = {i: records[1][i] for i in range(width) if len(records) > 2 and len({r[i] for r in records[1:]}) == 1}
    return {"lines": len(lines), "delimiter_guess": "\\t" if guess == "\t" else guess,
            "fields_per_line": dict(Counter(len(r) for r in records).most_common(3)),
            "constant_columns": {f"column {i}": f"{v!r} in every row after the first" for i, v in constant.items()},
            "first_lines": lines[:head], "last_lines": lines[-tail:] if len(lines) > head + tail else []}


def prompt(request: dict, task_cards: dict, attempts: list[dict]) -> str:
    cards = {k: {x: v.get(x) for x in ("label", "label_type", "antisymmetric", "sign_check", "status") if v.get(x) is not None}
             for k, v in task_cards.items()}
    text = (f"Dataset name: {request['name']} (role: {request.get('role', 'train')})\n"
            f"The user's statement of the task: {request['statement']}\n\n"
            f"Spec format (from the data-preparation code):\n{prepare_tools.__doc__}\n"
            f"Examples of filled-in specs: {json.dumps(EXAMPLES)}\n\n"
            f"Existing task cards (use one when the label is the same quantity; propose task_card only for a new task): "
            f"{json.dumps(cards)}\n\n"
            f"The table ({json.dumps(preview(request['table']))})\n\n"
            "Fill in the spec for this table. Column positions are 0-based indices as strings when there is no header. "
            "Labels are copied as they are: declare the sign convention the table uses (label.sign), never ask to flip "
            "values.\n"
            "What code checks for you: preparation maps every row onto its structure and compares the wild-type residue, "
            "so the protein, chain, position, wild-type and mutant columns, the numbering and the structure source are "
            "verified (a mismatch stops the run). Do not ask about them: take the most plausible reading (PDB residue "
            "numbers when proteins are PDB codes or model files). The whole-table checks also test that most rows are "
            "destabilizing under the declared sign.\n"
            "Ask (under questions) only what no check can settle: the sign convention when the statement does not give "
            "it, the unit, the meaning of the label or its classes, or a column whose content you cannot identify. Do not "
            "guess these.")
    for k, a in enumerate(attempts, 1):
        text += (f"\n\nAttempt {k} was {json.dumps(a['draft'])}\nThe checks that read the whole table found:\n- "
                 + "\n- ".join(a["check"]["errors"]) + "\nCorrect the spec.")
    return text


# ---------------------------------------------------------------- model answer -> spec

def normalize(draft: dict, request: dict) -> dict:
    """The model's answer as a spec the reader takes: column indices as integers without a header, empty fields
    dropped, and the table, role, name and structure folder from the request."""
    header = bool(draft.get("header"))
    columns = {}
    for k, v in (draft.get("columns") or {}).items():
        v = str(v).strip()
        if k in COLUMN_NAMES and v != "":
            columns[k] = int(v) if not header and v.lstrip("-").isdigit() else v
    label = {k: v for k, v in (draft.get("label") or {}).items() if v not in ("", None, {})}
    spec = {"name": request["name"], "task": draft.get("task", ""), "table": str(request["table"]), "header": header,
            "delimiter": DELIMITERS.get(draft.get("delimiter", ""), draft.get("delimiter")), "columns": columns,
            "numbering": draft.get("numbering", ""), "label": label,
            "structures": {"source": (draft.get("structures") or {}).get("source", ""), "dir": str(request["structures_dir"])},
            "role": request.get("role", "train")}
    if draft.get("fields", {}).get("pattern"):
        spec["fields"] = {"from": str(draft["fields"]["from"]).strip(), "pattern": draft["fields"]["pattern"]}
    if draft.get("mutation_format"):
        spec["mutation_format"] = draft["mutation_format"]
    if draft.get("default_ph"):
        spec["default_ph"] = draft["default_ph"]
    return spec


def check_spec(spec: dict, task_cards: dict) -> dict:
    """{"errors", "warnings", "summary"} of a spec, read against its whole table. Errors go back to the model."""
    errors, warnings, summary = [], [], {}
    out = lambda: {"errors": errors, "warnings": warnings, "summary": summary}
    missing = [k for k in REQUIRED if spec.get(k) in (None, "", {}, [])]
    if missing:
        errors.append(f"missing fields: {', '.join(missing)}")
        return out()
    label, cols = spec["label"], spec["columns"]
    if label.get("type") not in ("regression", "classification"):
        errors.append("label.type must be regression or classification")
    if spec["numbering"] not in ("author", "sequence"):
        errors.append("numbering must be author or sequence")
    elif spec["numbering"] == "sequence" and not (spec.get("sequences") or spec.get("sequences_table")):
        errors.append("numbering 'sequence' needs the sequences; tables with PDB codes are usually numbered as in the PDB file (author)")
    if spec["structures"].get("source") not in ("pdb", "alphafold", "local"):
        errors.append("structures.source must be pdb, alphafold or local")
    card = task_cards.get(spec["task"], {})
    stability_like = label.get("name") in ("ddG", "dTm") or bool(card.get("sign_check"))
    if label.get("type") == "classification" and not label.get("classes"):
        errors.append("label.classes is needed for a classification label")
    groups: set = set()
    if spec.get("fields"):
        try:
            compiled = re.compile(spec["fields"]["pattern"])
        except re.error as exc:
            errors.append(f"fields.pattern is not a valid regular expression: {exc}")
            return out()
        groups = set(compiled.groupindex)
        unknown = groups - set(prepare_tools.FIELD_NAMES)
        if unknown:
            errors.append(f"fields.pattern has named groups that are not fields: {sorted(unknown)}; "
                          f"the names are {', '.join(prepare_tools.FIELD_NAMES)}")
        if not groups:
            errors.append("fields.pattern has no named groups: write them as (?P<protein>...), (?P<position>...), ...")
    have = set(cols) | groups
    need = ["protein", "label"] + (["mutation"] if "mutation" in have else ["wt", "position", "mt"])
    if spec.get("mutation_format") != "wt_chain_pos_mt":
        need.append("chain")
    if [c for c in need if c not in have]:
        errors.append(f"fields needed but not given (as a column or a named group): {', '.join(c for c in need if c not in have)}")
    if errors:
        return out()
    try:
        header, records = prepare_tools.table_records(spec, spec["table"])
    except Exception as exc:
        errors.append(f"the table cannot be read with this layout: {exc}")
        return out()
    width = min(len(r) for r in records) if records else 0
    checked = dict(cols)
    if spec.get("fields"):
        checked["fields.from"] = spec["fields"]["from"]
    for name, where in checked.items():
        if header is not None and where not in header:
            errors.append(f"column {name}: no header named {where!r} (the header is {header})")
        elif header is None and not (isinstance(where, (int, str)) and str(where).lstrip("-").isdigit()
                                     and 0 <= int(where) < width):
            errors.append(f"column {name}: {where!r} is not a column index below {width}")
    if errors:
        return out()
    try:
        rows = prepare_tools.read_rows(spec)
    except Exception as exc:
        errors.append(f"the reader fails: {exc}")
        return out()
    excluded = [r for r in rows if r.get("excluded")]
    if excluded:
        summary["excluded_by_spec"] = len(excluded)
        rows = [r for r in rows if not r.get("excluded")]
    show = lambda rs: "; ".join(f"row {r['row_id']}: {r['protein']} {r['chain']} {r['wt']}{r['position']}{r['icode']}{r['mt']} "
                                f"label {r['label']!r} pH {r['ph']!r}" for r in rs[:3])
    # rows the preparation marks unusable (prepare.row_problem): a few are data problems that later checks report and
    # leave out; many point at a wrong column or convention, so the draft goes back to the model
    problems: dict[str, list] = {}
    for r in rows:
        status = prepare_tools.row_problem(r, spec)
        if status:
            problems.setdefault(status, []).append(r)
    for status, rs in problems.items():
        text = f"{len(rs)} rows {ROW_PROBLEM_TEXT[status]} (status {status}), e.g. {show(rs)}"
        if len(rs) <= ROW_PROBLEM_LIMIT * len(rows):
            warnings.append(f"data: {text}; they are kept in the table and left out of the run")
        else:
            errors.append(text)
    summary["unusable_rows"] = {k: len(v) for k, v in problems.items()}
    # a majority failing means the columns or the pattern are wrong (back to the model); a minority is a mixed table,
    # where those rows simply have no structure: preparation marks them structure_missing and the QC gate stops for a
    # person (pitfall failed_jobs_summarized / missing structures), which no redraft could fix
    def mixed(bad: list, text: str) -> None:
        if not bad:
            return
        where = errors if len(bad) > len(rows) / 2 else warnings
        where.append(f"{len(bad)} of {len(rows)} rows {text}, e.g. {show(bad)}"
                     + ("" if where is errors else "; they get no structure and the run stops for a person"))
    if spec.get("mutation_format") != "wt_chain_pos_mt":
        mixed([r for r in rows if r["protein"] and not r["chain"]], "have no chain id")
    if spec["structures"]["source"] == "pdb":
        mixed([r for r in rows if r["protein"] and not re.fullmatch(r"[0-9][A-Z0-9]{3}", r["protein"])],
              "have a protein that is not a 4-character PDB code")
    if "ph" not in have and not spec.get("default_ph") and not spec.get("ph_lookup"):
        warnings.append("no pH column: the features are computed at pH 7.0")
    unlabelled = sum(r["label"] in ("", None) for r in rows)
    if unlabelled:
        (warnings if unlabelled <= ROW_PROBLEM_LIMIT * len(rows) else errors).append(f"{unlabelled} rows without a label")
    values = []
    if label.get("type") == "regression":
        values = [float(r["label"]) for r in rows if _is_number(r["label"])]
        if values:
            summary["label"] = {"mean": round(float(np.mean(values)), 3), "min": min(values), "max": max(values)}
        if stability_like and label.get("sign") not in SIGNS:
            errors.append(f"label.sign must be one of {', '.join(SIGNS)} for a stability label")
            if values:   # most single mutations destabilize (task card sign_check): the labels suggest the convention
                negative, positive = float(np.mean([v < 0 for v in values])), float(np.mean([v > 0 for v in values]))
                summary["sign_suggestion"] = {"sign": SIGNS[0] if negative > positive else SIGNS[1],
                                              "negative_share": round(negative, 3), "positive_share": round(positive, 3)}
        if values and stability_like and label.get("sign") in SIGNS:
            destabilizing = float(np.mean([(v < 0) if label["sign"] == "negative_is_destabilizing" else (v > 0) for v in values]))
            summary["destabilizing_fraction"] = round(destabilizing, 3)
            if destabilizing < 0.5:   # the rule of qc.check_label_convention (pitfall sign_convention)
                errors.append(f"under label.sign={label['sign']} only {destabilizing:.0%} of rows are destabilizing, but most "
                              "single mutations destabilize; check the sign convention against the statement and the column")
    elif label.get("type") == "classification":
        summary["classes"] = dict(Counter(r["label"] for r in rows))
    keys: dict[tuple, set] = {}
    for r in rows:
        keys.setdefault((r["protein"], r["chain"], r["wt"], r["position"], r["icode"], r["mt"], r["ph"]), set()).add(r["label"])
    conflicting = sum(len(v) > 1 for v in keys.values())
    if conflicting:
        warnings.append(f"{conflicting} mutations appear more than once with different labels (same protein, site and pH)")
    summary.update(rows=len(rows), proteins=len({r["protein"] for r in rows}),
                   chains=len({(r["protein"], r["chain"]) for r in rows}), header=header)
    return out()


def _is_number(text: str) -> bool:
    try:
        return np.isfinite(float(text))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- the loop

def draft_spec(llm, request: dict, task_cards: dict, max_tries: int = MAX_TRIES) -> dict:
    """Draft, check, and redraft with the problems, until the spec passes or max_tries drafts were made.

    request: {"name", "table" (text table), "statement", "role", "structures_dir"}
    Returns {"status": "ok" | "needs_person", "spec", "check", "questions", "task_card", "attempts", "model"}:
    needs_person when errors remain, the model asked what no check can settle, or the task has no task card (a new card
    is a proposal that a person approves). Questions about what preparation verifies (numbering, chain, ...) are kept
    under settled_by_checks, and questions the spec does not depend on (an unused column) under notes; neither stops
    the run."""
    attempts: list[dict] = []
    answer: dict = {}
    model = getattr(llm, "model", None) or getattr(getattr(llm, "shadow", None), "model", None)
    stop = lambda question: {"status": "needs_person", "spec": attempts[-1]["spec"] if attempts else None,
                             "check": attempts[-1]["check"] if attempts else None, "attempts": attempts, "task_card": None,
                             "questions": [{"field": "spec", "question": question}], "model": model}
    for _ in range(max_tries):
        try:
            answer = llm.draft_spec(prompt(request, task_cards, attempts), SPEC_SCHEMA) or {}
        except Exception as exc:
            return stop(f"the language model could not draft the spec ({type(exc).__name__}: {str(exc)[:300]}); write it")
        if not answer:   # no language model (rules only)
            return stop("no language model is configured; write the dataset spec")
        spec = normalize(answer, request)
        check = check_spec(spec, task_cards)
        attempts.append({"draft": answer, "spec": spec, "check": check})
        asked = {f.strip() for q in answer.get("questions", []) for f in str(q.get("field", "")).split(",") if f.strip()}
        if not check["errors"] or all(any(f in e for f in asked) for e in check["errors"]):
            break   # passed, or what is left is what the model asked a person: another draft cannot settle it
    questions, settled, notes = [], [], []
    for q in answer.get("questions", []):
        if not q.get("question"):
            continue
        fields = [f.strip() for f in str(q.get("field", "")).split(",") if f.strip()]
        if fields and all(f.startswith(VERIFIED_BY_MAPPING) for f in fields):
            settled.append(q)
        elif q.get("spec_depends_on_it") is False and not any(f in e for f in fields for e in check["errors"]):
            notes.append(q)   # e.g. a column the spec does not use
        else:
            questions.append(q)
    suggestion = check["summary"].get("sign_suggestion")
    if suggestion:
        hint = (f"The labels suggest {suggestion['sign']} ({suggestion['negative_share']:.0%} negative, "
                f"{suggestion['positive_share']:.0%} positive; most single mutations destabilize).")
        sign_q = next((q for q in questions if "label.sign" in str(q.get("field"))), None)
        if sign_q:
            sign_q["question"] += " " + hint
        else:
            questions.append({"field": "label.sign", "question": f"Which sign convention does the label use? {hint}"})
    new_card, card = None, task_cards.get(spec["task"], {})
    if spec["task"] and not card:
        new_card = {**(answer.get("task_card") or {}), "status": "proposed", "proposed_by": model, "first_dataset": request["name"]}
    if spec["task"] and (new_card or card.get("status") == "proposed"):   # proposed: by an earlier table of this run
        questions.append({"field": "task", "question": f"'{spec['task']}' is a new task: approve its drafted task card "
                                                      "(label meaning, physics, antisymmetry, metric)"})
    status = "ok" if not check["errors"] and not questions else "needs_person"
    return {"status": status, "spec": spec, "check": check, "questions": questions, "settled_by_checks": settled,
            "notes": notes, "task_card": new_card, "attempts": attempts, "model": model}
