"""Data preparation: a user's mutation table -> one standard table mapped onto processed structures.

A dataset is described by a small spec (see configs/datasets/*.json):
  table        path of the user's file (csv / tsv, with or without header)
  columns      where to find protein, chain, wt, position, mt, label (and optional partners, ph, insertion);
               either column indices (no header) or header names; "mutation" may replace wt/position/mt
               with tokens such as G12A or Q27BA (insertion code B)
  exclude      optional {"from": column, "keep": regex, "reason": text}: rows whose column does not match `keep`
               are kept in the table with the status excluded_by_spec and left out of the run. A person writes
               this (never the model), and the reason is recorded in the report
  fields       optional {"from": column, "pattern": regex}: fields taken from one compound column by named
               groups, for ids such as rcsb_1A0N_B_A132F_8 (named groups: protein, chain, wt, position, mt, ph, ...);
               "defaults": {field: value} gives a field the id of a row does not carry (uniprot_P0CG48__K48R_7 names
               no chain: {"chain": "A"}, the one chain of an AlphaFold model)
  numbering    "author" (PDB residue numbers, the usual case) or "sequence" (1-based positions in the
               sequence given per protein under "sequences")
  label        name, unit and sign convention (e.g. "negative_is_destabilizing"); labels are copied, never changed
  structures   source "pdb" (code = protein) or "alphafold" (UniProt accession under "uniprot"), and a folder
               of local files; downloads only when allowed. An AlphaFold model holds one chain, A, whatever the
               chain of the dataset. When no row of a chain can use its deposited structure (file missing, chain
               absent, or only C-alpha atoms), the agent looks for another structure of the same protein by itself
               (its AlphaFold model, then other PDB entries of the same accession), keeps one only if it maps every
               row, and records it; "alphafold": {protein: accession} pins that choice by hand, and is also how the
               rows of a table that name a UniProt accession instead of a PDB entry get their structure. The
               feature tools open <protein>.pdb of that folder, so a protein read from an AlphaFold model that has
               no such file gets the model there under its own identifier (an existing file is never replaced)

Output (out_dir): structures/<protein>_<chain>.pdb renumbered chains, mutations_annotated.tsv with one row per
input row (status mapped / wt_mismatch_saw_X / residue_not_in_structure / excluded_by_spec, or a row problem: id_not_parsed,
not_a_substitution, nonstandard_residue, ph_not_a_number, label_not_a_number, label_not_in_classes) and
prepare_report.json. Rows are
never dropped; unusable rows keep their status so later steps and the report can account for them. Proteins
with mismatches go through the repair tools (tools/repair.py); a repair is applied only when it maps every
row of the protein, and it is recorded.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import repair
from .structures import chains_in, global_align, read_chain, structure_path, write_chain

MUTATION_RE = re.compile(r"^([A-Z])(-?\d+)([A-Z]?)([A-Z])$")
CHAIN_MUTATION_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+)([A-Z]?)([A-Z])$")   # e.g. SA11A: S, chain A, 11, A
POSITION_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")
ANNOTATED_FIELDS = ["pdb", "chain", "mut", "row_id", "partner_chains", "author_resid", "model_index", "wt_aa", "mt_aa",
                    "ph", "label", "status", "repair", "input_resid"]


def table_records(spec: dict, path: str | Path) -> tuple[list[str] | None, list[list[str]]]:
    """Header (or None) and data rows of a table in the layout the spec describes; comment and blank lines are
    skipped, so the i-th record is row_id i."""
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    delimiter = spec.get("delimiter") or ("\t" if "\t" in lines[0] else ",")
    reader = [l.split() for l in lines] if delimiter == "whitespace" else list(csv.reader(lines, delimiter=delimiter))
    if spec.get("header", False):
        return [h.strip() for h in reader[0]], reader[1:]
    return None, reader


def official_split(spec: dict) -> dict[str, list[int]] | None:
    """Row ids of a published train / test split (spec["official_split"]: {"train": table, "test": table}, tables in
    the layout of the main table). Each split row is matched to the main-table row with the same cells apart from
    the label, and each main row is used once; a split row without a match stops the preparation."""
    split = spec.get("official_split")
    if not split:
        return None
    header, main = table_records(spec, spec["table"])
    label = spec["columns"].get("label")
    drop = None if label is None else (header.index(label) if header else int(label))
    key = lambda values: tuple(v.strip() for i, v in enumerate(values) if i != drop)
    where: dict[tuple, list[int]] = {}
    for i, values in enumerate(main):
        where.setdefault(key(values), []).append(i)
    used, out = set(), {}
    for part in ("train", "test"):
        ids = []
        for values in table_records(spec, split[part])[1]:
            free = [i for i in where.get(key(values), []) if i not in used]
            if not free:
                raise ValueError(f"{split[part]}: row {values} has no match in {spec['table']}")
            ids.append(free[0])
            used.add(free[0])
        out[part] = ids
    return out


AMINO = set("ACDEFGHIKLMNPQRSTVWY")


def _number(text: str, lo: float = -np.inf, hi: float = np.inf) -> bool:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(value)) and lo <= value <= hi


def row_problem(r: dict, spec: dict) -> str | None:
    """Why an input row (read_rows) cannot be used as it is, as its status in the annotated table; None when it can.
    Such rows are kept with that status and left out downstream, like unmapped rows. An empty label is not a problem
    here (tables to predict have none)."""
    if r.get("excluded"):
        return "excluded_by_spec"
    if not r["protein"] and not r["wt"]:
        return "id_not_parsed"
    if r["wt"] not in AMINO or r["mt"] not in AMINO:
        return "nonstandard_residue"
    if r["wt"] == r["mt"]:
        return "not_a_substitution"
    if r["ph"] and not _number(r["ph"], 0, 14):
        return "ph_not_a_number"
    label = spec.get("label", {})
    if r["label"] not in ("", None):
        if label.get("type") == "regression" and not _number(r["label"]):
            return "label_not_a_number"
        if label.get("type") == "classification" and label.get("classes") and r["label"] not in {str(c) for c in label["classes"]}:
            return "label_not_in_classes"
    return None


SUBSET_MATCH = {"pdb": 0, "chain": 2, "wt": 3, "resid": 4, "mt": 5}   # SheafLapNet table layout (S350.txt)


def subset_split(annotated: str | Path, table: str | Path, match: dict | None = None, delimiter: str = ",") -> dict:
    """Row ids of a test set cut from the training table (S350 in S2648). Each row of `table` is found in the prepared
    training table by protein, chain, wild type, author residue number and mutant (columns given by `match`); every
    other row is the training part. Rows without a match are counted, not guessed."""
    match = match or SUBSET_MATCH
    with open(annotated, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    where: dict[tuple, list[int]] = {}
    for r in rows:
        where.setdefault((r["pdb"], r["chain"], r["wt_aa"], r["author_resid"], r["mt_aa"]), []).append(int(r["row_id"]))
    lines = [l for l in Path(table).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    records = [l.split() for l in lines] if delimiter == "whitespace" else list(csv.reader(lines, delimiter=delimiter))
    test, unmatched = [], 0
    for values in records:
        key = tuple(values[match[k]].strip() for k in ("pdb", "chain", "wt", "resid", "mt"))
        ids = [i for i in where.get(key, []) if i not in test]
        if ids:
            test.append(ids[0])
        else:
            unmatched += 1
    chosen = set(test)
    return {"train": [int(r["row_id"]) for r in rows if int(r["row_id"]) not in chosen], "test": test, "unmatched": unmatched}


FIELD_NAMES = ("protein", "chain", "partners", "wt", "position", "icode", "mt", "mutation", "ph", "label")


def read_rows(spec: dict) -> list[dict]:
    """The user's table in the standard form: row_id, protein, chain, wt, position, icode, mt, label, ...

    "fields" ({"from": column, "pattern": regex}) takes fields out of one compound column with named groups, for
    tables that pack protein, chain, mutation and pH into one identifier (GeoStab: rcsb_1A0N_B_A132F_8). A group
    with no value, and a row the pattern does not match, leave the fields empty: the row keeps the status
    id_not_parsed instead of being dropped or guessed. "defaults" under "fields" fills a field that the identifier
    of a matched row does not carry (the chain of a UniProt row); it never fills a row the pattern does not match."""
    cols = spec["columns"]
    header, reader = table_records(spec, spec["table"])
    fields = spec.get("fields")
    pattern = re.compile(fields["pattern"]) if fields else None
    drop = spec.get("exclude")
    keep = re.compile(drop["keep"]) if drop else None
    found: dict[str, str] = {}   # the named groups of the current row, when "fields" is used

    def column(values: list[str], where) -> str:
        return values[header.index(where) if header else int(where)].strip()

    def get(values: list[str], name: str, default: str = "") -> str:
        if name in cols:
            return column(values, cols[name])
        return found.get(name) or default

    def has(name: str) -> bool:
        return name in cols or bool(found.get(name))

    rows = []
    for values in reader:
        found.clear()
        excluded = keep is not None and not keep.search(column(values, drop["from"]))
        if pattern is not None:
            m = pattern.search(column(values, fields["from"]))
            if not m:   # kept with empty fields; row_problem marks it id_not_parsed
                rows.append({"row_id": len(rows), "protein": "", "chain": "", "partners": "", "wt": "", "position": 0,
                             "icode": "", "mt": "", "ph": "", "label": get(values, "label"), "excluded": excluded})
                continue
            found.update({k: v.strip() for k, v in m.groupdict().items() if v and k in FIELD_NAMES})
            for k, v in (fields.get("defaults") or {}).items():
                if k in FIELD_NAMES:
                    found.setdefault(k, str(v))
        chain = get(values, "chain")
        if has("mutation") and spec.get("mutation_format") == "wt_chain_pos_mt":
            m = CHAIN_MUTATION_RE.match(get(values, "mutation"))
            if not m:
                raise ValueError(f"cannot parse mutation {get(values, 'mutation')!r} in row {len(rows)}")
            wt, chain, pos, icode, mt = m.group(1), m.group(2), int(m.group(3)), m.group(4).upper(), m.group(5)
        elif has("mutation"):
            m = MUTATION_RE.match(get(values, "mutation").upper())
            if not m:
                raise ValueError(f"cannot parse mutation {get(values, 'mutation')!r} in row {len(rows)}")
            wt, pos, icode, mt = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        else:
            p = POSITION_RE.match(get(values, "position"))
            if not p:
                raise ValueError(f"cannot parse position {get(values, 'position')!r} in row {len(rows)}")
            wt, pos, icode, mt = get(values, "wt").upper(), int(p.group(1)), p.group(2).upper(), get(values, "mt").upper()
            icode = get(values, "insertion", found.get("icode", icode)).upper()
        rows.append({"row_id": len(rows), "protein": get(values, "protein").upper(), "chain": chain,
                     "partners": get(values, "partners", chain), "wt": wt, "position": pos, "icode": icode,
                     "mt": mt, "ph": get(values, "ph"), "label": get(values, "label"), "excluded": excluded})
    table = {}
    if spec.get("ph_lookup"):   # pH missing from the table: take it from another table with the same mutations
        lk = spec["ph_lookup"]
        for line in Path(lk["table"]).read_text(encoding="utf-8").splitlines():
            v = [x.strip() for x in line.split(lk.get("delimiter", ","))]
            if len(v) > max(lk["key_columns"] + [lk["value_column"]]):
                table[tuple(v[i].upper() for i in lk["key_columns"])] = v[lk["value_column"]]
    if table or spec.get("default_ph"):   # a row keeps its own pH; otherwise the lookup, otherwise the spec's default
        for r in rows:
            r["ph"] = r["ph"] or table.get((r["protein"], r["chain"].upper(), r["wt"], f"{r['position']}{r['icode']}", r["mt"]),
                                           spec.get("default_ph", ""))
    return rows


def _sequences(spec: dict) -> dict[str, str]:
    """Reference sequences for numbering "sequence": inline under "sequences", or a table under "sequences_table"
    ({"path", "key", "sequence"} column names)."""
    if "sequences" in spec:
        return spec["sequences"]
    t = spec["sequences_table"]
    with open(t["path"], encoding="utf-8") as handle:
        return {r[t["key"]]: r[t["sequence"]] for r in csv.DictReader(handle, delimiter="\t")}


def _map(rows: list[dict], index: dict[tuple[int, str], int], seq: str, offset: int = 0) -> list[tuple[int | None, str]]:
    out = []
    for r in rows:
        idx = index.get((r["position"] + offset, r["icode"]))
        if idx is None:
            out.append((None, "residue_not_in_structure"))
        elif seq[idx - 1] != r["wt"]:
            out.append((None, f"wt_mismatch_saw_{seq[idx - 1]}"))
        else:
            out.append((idx, "mapped"))
    return out


def _replacement_structure(st: dict, protein: str, chain: str, members: list[dict], key: str, why: str,
                           allow_download: bool, read_and_map):
    """Another structure of the same protein, when no row of the chain can use the deposited one.

    The UniProt accession comes from the DBREF records of that file itself (tools/repair.accession), so nothing is
    guessed. Tried in order: the AlphaFold model of the protein, then other PDB entries holding the same protein
    (tools/repair.related_entries), each of their chains. A replacement is kept only when it maps every row of the
    chain with the right wild-type residue (the numbering shift is found and verified as usual), and it is recorded.
    Returns (chain, mapped, repair note, record), or None when nothing verified."""
    if not allow_download or st.get("source") == "alphafold":
        return None
    path = Path(st["dir"]) / f"{protein.upper()}.pdb"
    acc = repair.accession(path.read_text(errors="ignore"), chain) if path.exists() else None
    if not acc:
        return None

    def attempt(source: str, ident: str, chain_id: str, label: str):
        try:
            ch, mapped, fix = read_and_map(source, ident, chain_id, members, key)
        except (FileNotFoundError, ValueError, RuntimeError):
            return None
        if not all(s == "mapped" for _, s in mapped):   # not verified: do not use it
            return None
        return ch, mapped, fix, {"replacement_structure": label, "replacement_reason": why[:200], "uniprot": acc,
                                 "repair": f"structure replaced by {label}" + (f", {fix}" if fix else "")}

    verified = attempt("alphafold", acc, "A", f"AlphaFold model of {acc}")
    if verified:
        return verified
    for other in repair.related_entries(acc, exclude=protein):
        try:
            file = structure_path("pdb", other, st["dir"], allow_download)
        except (FileNotFoundError, RuntimeError):
            continue
        for chain_id in chains_in(file):
            verified = attempt("pdb", other, chain_id, f"{other} chain {chain_id}")
            if verified:
                return verified
    return None


def _model_under_identifier(model: Path, target: Path, chain: str) -> bool:
    """Leave an AlphaFold model in the structures folder as <protein>.pdb, the name under which the feature tools open
    the structure of a protein (the PDB entry, for a deposited structure). A protein whose rows name a UniProt
    accession has no entry of that name, and the tools would find nothing to read. The model's atoms are copied as
    they are, with the chain letter of the rows (a model holds one chain, A) and a first line that says where the
    file came from. An existing file is never replaced: when a model stands in for a deposited entry by hand
    (structures.alphafold with a PDB code), the entry stays. Returns whether the file was written."""
    if target.exists():
        return False
    lines = [f"REMARK 950 {model.name}, the AlphaFold model, under the identifier of the dataset rows (chain {chain})"]
    for line in model.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(("ATOM  ", "HETATM", "ANISOU", "TER   ")) and len(line) > 21:
            line = f"{line[:21]}{chain[:1] or ' '}{line[22:]}"
        lines.append(line)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(target)
    return True


def prepare(spec: dict, out_dir: str | Path, allow_download: bool = False) -> dict:
    out_dir = Path(out_dir)
    rows = read_rows(spec)
    by_chain: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_chain[(r["protein"], r["chain"])].append(r)
    st = spec.get("structures", {"source": "pdb"})
    proteins, results = {}, {}
    files: dict[str, Path] = {}   # chain key -> the structure file last read for it

    def read_and_map(source: str, ident: str, chain_id: str, members: list[dict], key: str):
        """Read one chain and map its rows onto it. Returns (chain, mapped, repair note)."""
        files[key] = structure_path(source, ident, st["dir"], allow_download)
        ch = read_chain(files[key], chain_id, key)
        index, seq = ch.index_of(), ch.sequence
        if spec.get("numbering", "author") == "sequence":   # positions in a given sequence -> structure residues
            given = _sequences(spec)[key]
            to_model = {i + 1: j + 1 for i, j in enumerate(global_align(given, seq)) if j is not None}
            mapped = [(to_model.get(r["position"]), "") for r in members]
            return ch, [(i, "mapped") if i and seq[i - 1] == r["wt"] else
                        (None, "residue_not_in_structure" if i is None else f"wt_mismatch_saw_{seq[i - 1]}")
                        for (i, _), r in zip(mapped, members)], ""
        mapped, fix = _map(members, index, seq), ""
        if any(s.startswith("wt_mismatch") for _, s in mapped):
            found = repair.find_offset(members, index, seq)
            if found is not None:
                mapped, fix = _map(members, index, seq, found["offset"]), f"offset {found['offset']:+d}"
        return ch, mapped, fix

    for (protein, chain), members in by_chain.items():
        key = f"{protein}_{chain}"
        model = (st.get("alphafold") or {}).get(protein) if st.get("source") != "alphafold" else None
        source = "alphafold" if model else st.get("source", "pdb")
        ident = model or (st.get("uniprot", {}).get(protein, protein) if source == "alphafold" else protein)
        ch = mapped = None
        fix, note, failure = "", {}, ""
        try:
            ch, mapped, fix = read_and_map(source, ident, "A" if source == "alphafold" else chain, members, key)
        except (FileNotFoundError, ValueError) as exc:
            failure = str(exc)
        if source != "alphafold" and not any(s == "mapped" for _, s in mapped or []):
            # the deposited structure cannot be used for any row of this chain (missing, wrong chain, or only
            # C-alpha atoms, so every residue is dropped): look for another structure of the same protein.
            # Accepted only when it maps every row, and recorded; otherwise the rows stay unmapped for the QC gate.
            ch, mapped, fix, note = _replacement_structure(st, protein, chain, members, key, failure or
                                                           "no row maps onto the deposited structure",
                                                           allow_download, read_and_map) or (ch, mapped, fix, {})
        if ch is None:
            proteins[key] = {"error": failure, "mutations": len(members), "mapped": 0, **note}
            for r in members:
                results[r["row_id"]] = (None, "structure_missing", "", None)
            continue
        write_chain(ch, out_dir / "structures" / f"{key}.pdb", chain, title=f"{spec.get('name', 'dataset')} chain-only PDB")
        if source == "alphafold":   # the feature tools open <protein>.pdb of the structures folder
            _model_under_identifier(files[key], Path(st["dir"]) / f"{protein}.pdb", chain)
        author = {i: f"{x.resseq}{x.icode}" for i, x in enumerate(ch.residues, start=1)}
        for (idx, status), r in zip(mapped, members):
            results[r["row_id"]] = (idx, status, fix, author.get(idx))
        proteins[key] = {"chain_length": len(ch.residues), "dropped_residues": ch.dropped, "repair": fix,
                         **({"alphafold_model": ident} if source == "alphafold" and st.get("alphafold") else {}), **note,
                         "insertion_coded_residues": sum(1 for x in ch.residues if x.icode),
                         "mutations": len(members), "mapped": sum(s == "mapped" for _, s in mapped)}

    annotated = []
    for r in rows:
        idx, status, fix, author_resid = results[r["row_id"]]
        status = row_problem(r, spec) or status
        given = f"{r['position']}{r['icode']}"
        annotated.append({"pdb": r["protein"], "chain": r["chain"], "mut": f"{r['wt']}{idx}{r['mt']}" if idx else "",
                          "row_id": r["row_id"], "partner_chains": r["partners"], "author_resid": author_resid or given,
                          "model_index": idx or "", "wt_aa": r["wt"], "mt_aa": r["mt"], "ph": r["ph"], "label": r["label"],
                          "status": status, "repair": fix, "input_resid": given})
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / "mutations_annotated.tsv"
    with open(table, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANNOTATED_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(annotated)
    mapped_rows = [a for a in annotated if a["status"] == "mapped"]
    with open(out_dir / "saafec_input.tsv", "w", encoding="utf-8") as handle:
        handle.write("# mapped rows; mut uses the model index of structures/<pdb>_<chain>.pdb\npdb\tchain\tmut\n")
        handle.writelines(f"{a['pdb']}\t{a['chain']}\t{a['mut']}\n" for a in mapped_rows)
    with open(out_dir / "sheaflapnet_table.txt", "w", encoding="utf-8") as handle:   # CANet / SheafLapNet layout
        handle.writelines(f"{a['pdb']},{a['partner_chains']},{a['chain']},{a['wt_aa']},{a['author_resid']},{a['mt_aa']},"
                          f"{a['ph'] or '7.0'},{a['label'] or 0}\n" for a in mapped_rows)
    counts = Counter(a["status"].split("_saw_")[0] for a in annotated)
    report = {"dataset": spec.get("name"), "rows": len(rows), "proteins": len(proteins), "status_counts": dict(counts),
              "excluded_by_spec": ({**spec["exclude"], "rows": counts.get("excluded_by_spec", 0)} if spec.get("exclude") else None),
              "label": spec.get("label", {}), "numbering": spec.get("numbering", "author"),
              "repairs": {k: p["repair"] for k, p in proteins.items() if p.get("repair")}, "per_protein": proteins}
    split = official_split(spec)
    if split:   # the published split as row ids, next to the annotated table (it travels to the cluster with it)
        (out_dir / "official_split.json").write_text(json.dumps(split), encoding="utf-8")
        report["official_split"] = {"file": "official_split.json", **{k: len(v) for k, v in split.items()},
                                    "note": spec["official_split"].get("note", "")}
    (out_dir / "prepare_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    out = {"annotated": str(table), "structures": str(out_dir / "structures"), "report": report}
    if split:
        out["official_split"] = str(out_dir / "official_split.json")
    return out
