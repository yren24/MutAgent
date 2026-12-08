"""Check that a ProteinGym assay's mutation positions land on the right residue of its AlphaFold model.

A position that lands on the wrong residue corrupts every structure-based feature without any error, so nothing is
featurized here until this check passes. For each assay:

  1. the wild-type sequence is recovered from the rows themselves -- every `mutated_sequence` with its
     one substitution put back must give the same string, which also catches rows whose stated
     wild-type residue disagrees with their own sequence
  2. the residues of the AlphaFold model are read with their numbers
  3. the two are lined up three ways -- by residue number, by position in the chain, and by the offset
     that fits best -- and the wild-type letter of every row is checked against the residue it lands on

A position is only usable when its letter matches; anything else is reported with examples.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
import re

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}
MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def read_rows(folder: str) -> list[dict]:
    """The fold file is the authoritative row set: it holds exactly the single substitutions."""
    hits = glob.glob(os.path.join(folder, "cv_folds*"))
    with open(hits[0], encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def wild_type(rows: list[dict]) -> tuple[str, list[str]]:
    """Put each row's substitution back and keep the sequence the rows agree on."""
    votes: collections.Counter = collections.Counter()
    disagree = []
    for r in rows:
        m = MUT.match(r["mutant"])
        if not m:
            disagree.append(f"{r['mutant']} (not a single substitution)")
            continue
        wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
        seq = r["mutated_sequence"]
        if pos > len(seq):
            disagree.append(f"{r['mutant']} (position beyond the sequence, length {len(seq)})")
            continue
        if seq[pos - 1] != mt:
            disagree.append(f"{r['mutant']} (sequence carries {seq[pos - 1]} at {pos}, not {mt})")
            continue
        votes[seq[:pos - 1] + wt + seq[pos:]] += 1
    return (votes.most_common(1)[0][0] if votes else ""), disagree


def model_residues(path: str) -> list[tuple[int, str]]:
    """(residue number, one-letter) for the first chain of the model, in file order."""
    out, seen, chain = [], set(), None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if chain is None:
                chain = line[21]
            if line[21] != chain:
                continue
            key = (line[22:27].strip(),)
            if key in seen:
                continue
            seen.add(key)
            aa = AA3_TO_1.get(line[17:20].strip().upper())
            if aa:
                out.append((int(line[22:26]), aa))
    return out


def score(rows: list[dict], lookup: dict[int, str]) -> tuple[int, int, list[str]]:
    ok = bad = 0
    examples: list[str] = []
    for r in rows:
        m = MUT.match(r["mutant"])
        if not m:
            continue
        wt, pos = m.group(1), int(m.group(2))
        if lookup.get(pos) == wt:
            ok += 1
        else:
            bad += 1
            if len(examples) < 4:
                examples.append(f"{r['mutant']}: model has {lookup.get(pos, '-')} at {pos}")
    return ok, bad, examples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset-dir", required=True)
    args = p.parse_args()
    verdicts = []
    for assay in sorted(os.listdir(args.subset_dir)):
        folder = os.path.join(args.subset_dir, assay)
        if not os.path.isdir(folder):
            continue
        pdbs = glob.glob(os.path.join(folder, "*.pdb"))
        rows = read_rows(folder)
        wt, disagree = wild_type(rows)
        print(f"\n### {assay}")
        print(f"    rows {len(rows)}   reconstructed wild type: {len(wt)} residues")
        if disagree:
            print(f"    rows whose own sequence disagrees: {len(disagree)} e.g. {disagree[:3]}")
        if not pdbs:
            print("    NO STRUCTURE")
            verdicts.append((assay, "no structure"))
            continue
        res = model_residues(pdbs[0])
        print(f"    model {os.path.basename(pdbs[0])}: {len(res)} residues, "
              f"numbered {res[0][0]}-{res[-1][0]}")

        by_number = {n: a for n, a in res}
        by_order = {i + 1: a for i, (_, a) in enumerate(res)}
        ok_n, bad_n, ex_n = score(rows, by_number)
        ok_o, bad_o, ex_o = score(rows, by_order)
        print(f"    by residue number : {ok_n}/{ok_n + bad_n} match" + (f"  e.g. {ex_n[:2]}" if bad_n else ""))
        print(f"    by position in chain: {ok_o}/{ok_o + bad_o} match" + (f"  e.g. {ex_o[:2]}" if bad_o else ""))

        best = None
        if bad_n and bad_o:
            for off in range(-60, 61):
                shifted = {i + 1 + off: a for i, (_, a) in enumerate(res)}
                ok, bad, _ = score(rows, shifted)
                if best is None or ok > best[1]:
                    best = (off, ok, bad)
            print(f"    best offset {best[0]:+d}: {best[1]}/{best[1] + best[2]} match")

        exact = max(ok_n, ok_o)
        total = len(rows)
        if exact == total:
            verdict = "clean (by residue number)" if ok_n == total else "clean (by position in chain)"
        elif best and best[1] == total:
            verdict = f"clean after offset {best[0]:+d}"
        else:
            verdict = f"MISMATCH: best {max(exact, best[1] if best else 0)}/{total}"
        print(f"    -> {verdict}")
        verdicts.append((assay, verdict))

    print("\n=== summary ===")
    for assay, v in verdicts:
        print(f"  {assay:<28} {v}")


if __name__ == "__main__":
    main()
