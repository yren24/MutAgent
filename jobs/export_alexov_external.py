#!/usr/bin/env python3
"""Alexov-lab structure-context columns (strctx) for a prepared dataset, with exactly the columns fixed on S2648.

Runs export_sampdi_features.py (DSSP) and export_saambe_features.py (AAindex) on the mapped rows of the annotated
table, builds the candidate columns (alexov_columns.py), keeps the columns listed as kept in
inputs/alexov_families_report.json, and writes X_<dataset>_<family>.npy in the row order of the annotated table.
Rows that are not mapped get NaN rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from alexov_columns import aaindex_candidates, strctx_candidates

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="S669")
    parser.add_argument("--annotated-table", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--sampdi-repo", required=True)
    parser.add_argument("--mkdssp", required=True)
    parser.add_argument("--libcifpp-data", default="", help="LIBCIFPP_DATA_DIR for mkdssp 4.x")
    parser.add_argument("--aaindex-dir", required=True)
    parser.add_argument("--sampdi-repo-python", default=sys.executable)
    parser.add_argument("--report", required=True, help="inputs/alexov_families_report.json (the columns fixed on S2648)")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.annotated_table, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    mapped = [i for i, r in enumerate(rows) if r["status"] == "mapped"]
    report = json.loads(Path(args.report).read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        table = tmp / "mapped.tsv"   # the export scripts need row_id = 0..n-1
        with open(table, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            for new_id, i in enumerate(mapped):
                writer.writerow({**rows[i], "row_id": new_id})
        run = lambda script, *extra: subprocess.run([args.sampdi_repo_python, str(HERE / script), "--annotated-table", str(table),
                                                     "--pdb-dir", args.pdb_dir, *extra], check=True)
        run("export_sampdi_features.py", "--sampdi-repo", args.sampdi_repo, "--mkdssp", args.mkdssp, "--output", str(tmp / "sampdi.npy"),
            *(["--libcifpp-data", args.libcifpp_data] if args.libcifpp_data else []))
        run("export_saambe_features.py", "--raw-dir", args.raw_dir, "--aaindex-dir", args.aaindex_dir, "--out-dir", str(tmp / "saambe"))
        sampdi = np.load(tmp / "sampdi.npy")
        a1, a2, a3 = (np.load(tmp / "saambe" / f"X_aaindex{k}.npy") for k in (1, 2, 3))
        families = {"aaindex": aaindex_candidates(a1, a2, sampdi), "strctx": strctx_candidates(sampdi, a3)}

    for name, (X, names) in families.items():
        columns = report["families"][name]["columns"]
        if [c["name"] for c in columns] != names:
            raise ValueError(f"{name}: candidate columns differ from the S2648 build")
        kept = [c["column"] for c in columns if c["status"] == "kept"]
        full = np.full((len(rows), len(kept)), np.nan, dtype=np.float32)
        full[mapped] = X[:, kept]
        np.save(out / f"X_{args.dataset}_{name}.npy", full)
        print(f"{name}: {full.shape}, rows without features {len(rows) - len(mapped)}")


if __name__ == "__main__":
    main()
