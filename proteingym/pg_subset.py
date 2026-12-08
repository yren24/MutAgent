"""Pull the twelve TopFit assays out of a downloaded ProteinGym release and check what came with them.

The selection rule was fixed before the data was opened: a TopFit dataset that maps cleanly onto a
ProteinGym assay, with at least 1,000 single mutants, a sequence no longer than 250 residues, and a
selection type other than Stability. Twelve assays satisfy it.

For each assay this reports what the agent will actually be given -- rows, how many are single
substitutions, which cross-validation folds ProteinGym prescribes, and whether a structure is present --
and copies the three files into one directory per assay. Nothing is executed from the download.
"""
from __future__ import annotations

import argparse
import csv
import collections
import re
import shutil
from pathlib import Path

ASSAYS = [
    "IF1_ECOLI_Kelsic_2016",
    "SUMO1_HUMAN_Weile_2017",
    "RL40A_YEAST_Roscoe_2013",
    "RL40A_YEAST_Roscoe_2014",
    "RL40A_YEAST_Mavor_2016",
    "CALM1_HUMAN_Weile_2017",
    "UBC9_HUMAN_Weile_2017",
    "RASH_HUMAN_Bandaru_2017",
    "GFP_AEQVI_Sarkisyan_2016",
    "TPK1_HUMAN_Weile_2017",
    "TPMT_HUMAN_Matreyek_2018",
    "TRPC_SACS2_Chan_2017",
]

SINGLE = re.compile(r"^[A-Z]\d+[A-Z]$")


def find(root: Path, name: str) -> Path | None:
    """The one file called `name` anywhere under `root`; releases nest their CSVs differently."""
    hits = list(root.rglob(name))
    return hits[0] if hits else None


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fold_columns(rows: list[dict]) -> list[str]:
    return [c for c in (rows[0] if rows else {}) if "fold" in c.lower()]


def describe(assay: str, dms_root: Path, fold_root: Path, pdb_root: Path) -> dict:
    out: dict = {"assay": assay}
    dms = find(dms_root, f"{assay}.csv")
    if dms is None:
        return {**out, "problem": "no assay csv"}
    rows = read(dms)
    muts = [r.get("mutant", "") for r in rows]
    out["rows"] = len(rows)
    out["singles"] = sum(1 for m in muts if SINGLE.match(m))
    out["columns"] = sorted(rows[0]) if rows else []
    folds = find(fold_root, f"{assay}.csv")
    if folds is None:
        out["folds"] = "MISSING"
    else:
        frows = read(folds)
        cols = fold_columns(frows)
        out["folds"] = {c: dict(sorted(collections.Counter(r[c] for r in frows).items())) for c in cols}
        out["fold_rows"] = len(frows)
    uniprot = "_".join(assay.split("_")[:2])
    pdb = find(pdb_root, f"{uniprot}.pdb")
    out["structure"] = pdb.name if pdb else "MISSING"
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--download-dir", required=True, help="directory holding the unzipped releases")
    p.add_argument("--out-dir", required=True, help="where the twelve assays are copied")
    args = p.parse_args()
    base = Path(args.download_dir)
    dms_root = base / "DMS_ProteinGym_substitutions"
    fold_root = base / "cv_folds_singles_substitutions"
    pdb_root = base / "ProteinGym_AF2_structures"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for assay in ASSAYS:
        info = describe(assay, dms_root, fold_root, pdb_root)
        print(f"\n### {assay}")
        if "problem" in info:
            print("   ", info["problem"])
            continue
        print(f"    rows {info['rows']}  single substitutions {info['singles']}")
        print(f"    columns: {', '.join(info['columns'])}")
        if info["folds"] == "MISSING":
            print("    folds: MISSING")
        else:
            print(f"    fold file rows {info['fold_rows']}")
            for col, counts in info["folds"].items():
                print(f"      {col}: {counts}")
        print(f"    structure: {info['structure']}")

        dest = out / assay
        dest.mkdir(exist_ok=True)
        for src in (find(dms_root, f"{assay}.csv"), find(fold_root, f"{assay}.csv")):
            if src:
                shutil.copy2(src, dest / f"{src.parent.name}__{src.name}")
        uniprot = "_".join(assay.split("_")[:2])
        pdb = find(pdb_root, f"{uniprot}.pdb")
        if pdb:
            shutil.copy2(pdb, dest / pdb.name)
    print(f"\ncopied into {out}")


if __name__ == "__main__":
    main()
