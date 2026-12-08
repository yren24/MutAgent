"""Turn a ProteinGym assay into the table the agent's prepare step reads, plus its position groups.

ProteinGym ships one CSV per assay with `mutant`, `mutated_sequence`, `DMS_score` and the prescribed folds,
and no protein or chain column -- each file is one protein, so the identity sits in the file name. This writes
that identity into the rows and nothing else: the mutation string, the label and the folds are copied through
untouched, so the rows stay the ones the published baselines were scored on.

The rows come from the `cv_folds_singles_substitutions` file rather than the assay file, because that one holds
exactly the single substitutions; the assay file also carries multi-point variants (avGFP has 51,714 rows of
which 1,084 are single), and the agent only handles one substitution at a time.

Two files per assay, and one sequence table shared by all of them:

  <assay>.csv            protein, chain, mutant, DMS_score and the two fold columns, in the original row order,
                         so that prepare.py's row_id is the line number here
  <assay>_positions.tsv  row_id -> the mutated position, the group table for the unseen-position scenario. A
                         scan is one protein, so grouping by chain would leave one group; grouping by position
                         is what makes a held-out fold a part of the protein the model has not been fitted on.
  sequences.tsv          chain key -> wild-type sequence, which "sequence" numbering aligns to the model. The
                         sequence is recovered from the rows themselves: every `mutated_sequence` with its one
                         substitution put back has to give the same string, and a row that disagrees with its own
                         sequence stops the conversion rather than being written out.

The structures are the AlphaFold models of the same release, copied under the identifier the rows now carry.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import shutil

MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")
FOLDS = ("fold_random_5", "fold_modulo_5", "fold_contiguous_5")


def uniprot_of(assay: str) -> str:
    """ProteinGym names an assay <UniProt id>_<first author>_<year>[_extra]; the model file is <UniProt id>.pdb."""
    return "_".join(assay.split("_")[:2])


def wild_type(assay: str, rows: list[dict]) -> str:
    """The one sequence every row agrees on once its substitution is put back."""
    seen: set[str] = set()
    for row_id, r in enumerate(rows):
        m = MUT.match(r["mutant"])
        seq, pos = r["mutated_sequence"], int(m.group(2))
        if seq[pos - 1] != m.group(3):
            raise SystemExit(f"{assay} row {row_id}: {r['mutant']} but the sequence has {seq[pos - 1]} at {pos}")
        seen.add(seq[:pos - 1] + m.group(1) + seq[pos:])
    if len(seen) != 1:
        raise SystemExit(f"{assay}: the rows imply {len(seen)} different wild-type sequences")
    return seen.pop()


def convert(assay: str, folder: str, out_dir: str, structures: str) -> dict:
    fold_file = glob.glob(os.path.join(folder, "cv_folds*"))[0]
    with open(fold_file, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    protein, chain = uniprot_of(assay), "A"

    table = os.path.join(out_dir, f"{assay}.csv")
    groups = os.path.join(out_dir, f"{assay}_positions.tsv")
    positions: dict[str, int] = {}
    with open(table, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["protein", "chain", "mutant", "DMS_score", *FOLDS])
        for row_id, r in enumerate(rows):
            m = MUT.match(r["mutant"])
            if not m:
                raise SystemExit(f"{assay} row {row_id}: {r['mutant']!r} is not a single substitution")
            positions[str(row_id)] = int(m.group(2))
            writer.writerow([protein, chain, r["mutant"], r["DMS_score"], *(r[f] for f in FOLDS)])

    with open(groups, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["row_id", "group", "mutations"])
        counts: dict[int, int] = {}
        for pos in positions.values():
            counts[pos] = counts.get(pos, 0) + 1
        for row_id, pos in positions.items():
            writer.writerow([row_id, f"P{pos:04d}", counts[pos]])

    model = os.path.join(folder, f"{protein}.pdb")
    if os.path.exists(model):
        os.makedirs(structures, exist_ok=True)
        shutil.copy2(model, os.path.join(structures, f"{protein}.pdb"))
    return {"assay": assay, "protein": protein, "rows": len(rows), "positions": len(set(positions.values())),
            "structure": os.path.exists(model), "key": f"{protein}_{chain}", "sequence": wild_type(assay, rows)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset-dir", required=True, help="one folder per assay, as pg_subset.py leaves them")
    p.add_argument("--out-dir", required=True, help="where the tables and group files are written")
    args = p.parse_args()
    structures = os.path.join(args.out_dir, "structures")
    os.makedirs(args.out_dir, exist_ok=True)

    sequences: dict[str, str] = {}
    print("%-28s %-14s %6s %6s %6s %s" % ("assay", "protein", "rows", "sites", "len", "model"))
    for assay in sorted(os.listdir(args.subset_dir)):
        folder = os.path.join(args.subset_dir, assay)
        if not os.path.isdir(folder):
            continue
        info = convert(assay, folder, args.out_dir, structures)
        seen = sequences.setdefault(info["key"], info["sequence"])
        if seen != info["sequence"]:   # the same protein scanned twice has to be the same protein
            raise SystemExit(f"{info['key']}: two assays imply different wild-type sequences")
        print("%-28s %-14s %6d %6d %6d %s" % (info["assay"][:28], info["protein"], info["rows"], info["positions"],
                                              len(info["sequence"]), "yes" if info["structure"] else "MISSING"))

    table = os.path.join(args.out_dir, "sequences.tsv")
    with open(table, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["key", "sequence"])
        for key, seq in sorted(sequences.items()):
            writer.writerow([key, seq])
    print(f"\ntables and group files in {args.out_dir}, models in {structures}, "
          f"{len(sequences)} wild-type sequences in {table}")


if __name__ == "__main__":
    main()
