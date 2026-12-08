#!/usr/bin/env python3
"""Compute and assemble the five topology features for a SheafLapNet-layout table.

Methods (construct_topology_feature in the topology code): homology (PH), lap (PL), facet (CA), forman (FPRC),
curvature (EIC). They use C/N/O atoms within 10 A of the mutated residue, read from the existing
<PDB>_WT.pqr / <PDB>_MT.pqr of each mutation folder (no charges are used), so the jackal/scap mutant
structures of the SheafLapNet pipeline are reused as they are.

compute:  one Slurm array task handles rows task, task + n_tasks, ... of the table; each mutation folder
          <PDB>_<chain>_<wt>_<resid>_<mt> receives <name>_topo_<method>.npy (forward) and the inverse file.
assemble: stacks the files into X_<dataset>_topo_<method>.npy with interleaved forward/reverse rows
          (same layout as the other SheafLapNet blocks) and reports missing mutations.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


METHODS = ("homology", "lap", "facet", "forman", "curvature")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["compute", "assemble"])
    parser.add_argument("--table", required=True, help="SheafLapNet table, e.g. S2648.txt")
    parser.add_argument("--work-dir", required=True, help="folder holding one sub-folder per mutation")
    parser.add_argument("--code-dir", help="folder with structure.py, protein.py (compute only)")
    parser.add_argument("--dataset", help="dataset name for output files, e.g. S2648 (assemble only)")
    parser.add_argument("--out-dir", help="where X_<dataset>_topo_<method>.npy are written (assemble only)")
    parser.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    parser.add_argument("--task-offset", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0)))
    return parser.parse_args()


def read_table(path: str) -> list[list[str]]:
    return [line.strip().split(",") for line in Path(path).read_text().splitlines() if line.strip()]


def names(row: list[str]) -> tuple[str, str]:
    pdb, _, chain, wt, resid, mt = row[:6]
    return f"{pdb}_{chain}_{wt}_{resid}_{mt}", f"{pdb}_{chain}_{mt}_{resid}_{wt}"


def compute(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(args.code_dir).resolve()))
    from structure import get_structure  # noqa: E402  (SheafLapNet structure code)
    from protein import construct_topology_feature, protein  # noqa: E402

    rows = read_table(args.table)
    task = args.task - args.task_offset
    done = failed = 0
    for i in range(task, len(rows), args.n_tasks):
        row = rows[i]
        forward, inverse = names(row)
        folder = Path(args.work_dir) / forward
        if all((folder / f"{forward}_topo_{m}.npy").exists() for m in METHODS):
            continue
        start = time.time()
        cwd = os.getcwd()
        try:
            os.chdir(folder)
            # Silence the pipeline's progress prints; errors still raise.
            with contextlib.redirect_stdout(io.StringIO()):
                s = get_structure(row[0], row[1], row[2], row[3], row[4], row[5], pH=row[6])
                s.generateMutedPDBs()
                s.generateMutedPQRs()
                s.readFASTA()
                wt, mt = protein(s, "WT"), protein(s, "MT")
                for method in METHODS:
                    feature, feature_inv = construct_topology_feature(wt, mt, method)
                    np.save(f"{forward}_topo_{method}.npy", feature)
                    np.save(f"{inverse}_topo_{method}.npy", feature_inv)
            done += 1
            print(f"row {i} {forward}: {time.time() - start:.1f} s", flush=True)
        except Exception:
            failed += 1
            print(f"row {i} {forward}: FAILED\n{traceback.format_exc()}", flush=True)
        finally:
            os.chdir(cwd)
    print(f"task {args.task}: computed {done}, failed {failed}")


def assemble(args: argparse.Namespace) -> None:
    rows = read_table(args.table)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        blocks, missing = [], []
        for i, row in enumerate(rows):
            forward, inverse = names(row)
            folder = Path(args.work_dir) / forward
            paths = [folder / f"{forward}_topo_{method}.npy", folder / f"{inverse}_topo_{method}.npy"]
            if not all(p.exists() for p in paths):
                missing.append(f"row {i} {forward}")
                continue
            blocks += [np.load(p) for p in paths]
        if missing:
            raise SystemExit(f"{method}: {len(missing)} mutations missing, e.g. {missing[:5]}")
        X = np.stack(blocks).astype(np.float32)
        if not np.isfinite(X).all():
            raise SystemExit(f"{method}: non-finite values")
        np.save(out_dir / f"X_{args.dataset}_topo_{method}.npy", X)
        print(f"X_{args.dataset}_topo_{method}.npy {X.shape}")


def main() -> None:
    args = parse_args()
    compute(args) if args.mode == "compute" else assemble(args)


if __name__ == "__main__":
    main()
