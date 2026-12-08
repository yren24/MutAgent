"""Repair tools for the data-preparation step. Each tool proposes a change; prepare.py applies it only when
the result passes the check written next to it, and records it in the report. Labels are never changed.

find_offset  the dataset numbers residues with a constant shift from the structure (e.g. counted from
             the start of a construct or after a signal peptide). Accepted only when one single shift
             makes the wild-type residue of every row match, with at least `min_positions` distinct
             positions (so a chance match is very unlikely).
accession    the UniProt accession of a chain, read from the DBREF records of the structure file itself,
             so that another structure of the same protein can be fetched when this one cannot be used.
related_entries
             other PDB entries of that accession, to try when the deposited file is unusable (e.g. holds
             only C-alpha atoms) and no predicted model exists. prepare.py decides and verifies both:
             a replacement is kept only when every row of the chain maps onto it with the right wild type.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

DBREF = re.compile(r"^DBREF[ 0-9]\s+\S+\s+(\S)\s+.*\bUNP\s+(\S+)", re.MULTILINE)


def accession(structure_text: str, chain: str) -> str | None:
    """UniProt accession of `chain` from the DBREF records; the file's only accession when the chain is not named.
    None when the file gives none or names several different ones for that chain."""
    found = DBREF.findall(structure_text)
    if not found:
        return None
    wanted = {a for c, a in found if c == chain} or {a for _, a in found}
    return wanted.pop() if len(wanted) == 1 else None


def find_offset(rows: list[dict], index: dict[tuple[int, str], int], seq: str, max_shift: int = 300,
                min_positions: int = 5) -> dict | None:
    positions = {(r["position"], r["icode"], r["wt"]) for r in rows}
    if len(positions) < min_positions:
        return None
    perfect = []
    for shift in range(-max_shift, max_shift + 1):
        if shift == 0:
            continue
        ok = 0
        for pos, icode, wt in positions:
            idx = index.get((pos + shift, icode))
            if idx is None or seq[idx - 1] != wt:
                break
            ok += 1
        if ok == len(positions):
            perfect.append(shift)
    if len(perfect) != 1:   # none, or ambiguous: leave it to a person
        return None
    return {"offset": perfect[0], "positions": len(positions)}


RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"


def related_entries(accession: str, exclude: str = "", limit: int = 5) -> list[str]:
    """PDB ids of other entries holding the same UniProt protein, most relevant first. An empty list when the search
    cannot be reached or finds nothing; the caller then leaves the rows unmapped for a person."""
    query = {"query": {"type": "terminal", "service": "text", "parameters": {
        "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
        "operator": "exact_match", "value": accession.upper()}},
        "return_type": "polymer_entity", "request_options": {"paginate": {"start": 0, "rows": limit + 5}}}
    request = urllib.request.Request(RCSB_SEARCH, data=json.dumps(query).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            found = json.load(response).get("result_set", [])
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return []
    out = []
    for item in found:
        pdb = str(item.get("identifier", "")).split("_")[0].upper()
        if pdb and pdb != exclude.upper() and pdb not in out:
            out.append(pdb)
    return out[:limit]
