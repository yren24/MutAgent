#!/usr/bin/env python3
"""Recompute the SheafLapNet charge sheaf Laplacian with one force field for both WT and MT.

The SheafLapNet pipeline (CANet/code/structure.py) writes the WT PQR with --ff=amber and the MT PQR
with --ff=charmm, so MT - WT charge features mix the mutation with force-field differences. This
script regenerates both PQRs with pdb2pqr (AMBER, PROPKA protonation at the row's pH) in an
`amber/` sub-folder of each mutation folder, then evaluates the unchanged feature code
(rips_complex_sheaf_spectra + alpha_complex_sheaf_spectra in charge mode, as in feature_Lap.py; the
discarded 'en' mode is skipped). With the original PQRs this code reproduces
X_S2648_Lap_sheaf_charge01betti.npy exactly, so the only change is the charges.

compute:  rows task, task + n_tasks, ... -> amber/<name>_Lap_sheaf_fixed.npy (forward and inverse)
assemble: X_<dataset>_Lap_sheaf_charge01betti_fixed.npy, interleaved forward/reverse rows
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["compute", "assemble"])
    parser.add_argument("--table", required=True)
    parser.add_argument("--work-dir", required=True, help="folder holding one sub-folder per mutation")
    parser.add_argument("--code-dir", help="CANet/code copy with structure.py and protein.py (compute only)")
    parser.add_argument("--pdb2pqr", help="pdb2pqr 3 executable (compute only)")
    parser.add_argument("--dataset", help="dataset name for the output file (assemble only)")
    parser.add_argument("--out-dir", help="output folder (assemble only)")
    parser.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    parser.add_argument("--task-offset", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0)))
    return parser.parse_args()


def read_table(path: str) -> list[list[str]]:
    return [line.strip().split(",") for line in Path(path).read_text().splitlines() if line.strip()]


def names(row: list[str]) -> tuple[str, str]:
    pdb, _, chain, wt, resid, mt = row[:6]
    return f"{pdb}_{chain}_{wt}_{resid}_{mt}", f"{pdb}_{chain}_{mt}_{resid}_{wt}"


def prepare_amber_folder(folder: Path, row: list[str], pdb2pqr: str) -> Path:
    """Link the structure files into folder/amber and write both PQRs with the AMBER force field.

    Safe when two families (lapfix and auxphys) prepare the same folder at the same time: an existing link
    is kept, and each PQR is written to a private temporary file and then renamed into place, so a reader
    never sees a half-written PQR.
    """
    pdb = row[0]
    amber = folder / "amber"
    amber.mkdir(exist_ok=True)
    for src in folder.iterdir():
        if src.is_file() and (src.suffix in {".pdb", ".fasta", ".propka"}) and not (amber / src.name).exists():
            try:
                (amber / src.name).symlink_to(src.resolve())
            except FileExistsError:   # the other family linked it first
                pass
    for kind in ("WT", "MT"):
        pqr = amber / f"{pdb}_{kind}.pqr"
        if not pqr.exists():
            tmp = amber / f".{pdb}_{kind}.{os.getpid()}.pqr"
            cmd = [pdb2pqr, "--ff=AMBER", "--titration-state-method=propka", f"--with-ph={row[6]}", "--keep-chain",
                   str(folder / f"{pdb}_{kind}.pdb"), str(tmp)]
            subprocess.run(cmd, check=True, capture_output=True, cwd=amber)
            os.replace(tmp, pqr)
    return amber


def compute(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(args.code_dir).resolve()))
    from structure import get_structure  # noqa: E402  (SheafLapNet structure code)
    import protein as protein_module  # noqa: E402

    # The pairwise Coulomb/VdW/FRI terms need a compiled module and are not used by the sheaf Laplacian.
    protein_module.protein.setup_pairwise_interaction = lambda self, *a, **k: None

    rows = read_table(args.table)
    task = args.task - args.task_offset
    done = failed = 0
    for i in range(task, len(rows), args.n_tasks):
        row = rows[i]
        forward, inverse = names(row)
        folder = Path(args.work_dir) / forward
        if (folder / "amber" / f"{forward}_Lap_sheaf_fixed.npy").exists():
            continue
        start = time.time()
        cwd = os.getcwd()
        try:
            amber = prepare_amber_folder(folder, row, args.pdb2pqr)
            os.chdir(amber)
            with contextlib.redirect_stdout(io.StringIO()):
                s = get_structure(row[0], row[1], row[2], row[3], row[4], row[5], pH=row[6])
                s.generateMutedPDBs()
                s.generateMutedPQRs()  # both PQRs exist, so CHARMM charges are never written
                s.readFASTA()
                feats = {}
                for kind in ("WT", "MT"):
                    p = protein_module.protein(s, kind, mode="charge")
                    feats[kind] = np.concatenate([p.rips_complex_sheaf_spectra(), p.alpha_complex_sheaf_spectra()])
            wt, mt = feats["WT"], feats["MT"]
            np.save(f"{forward}_Lap_sheaf_fixed.npy", np.concatenate([mt, wt, mt - wt]))
            np.save(f"{inverse}_Lap_sheaf_fixed.npy", np.concatenate([wt, mt, wt - mt]))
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
    blocks, missing = [], []
    for i, row in enumerate(rows):
        forward, inverse = names(row)
        amber = Path(args.work_dir) / forward / "amber"
        paths = [amber / f"{forward}_Lap_sheaf_fixed.npy", amber / f"{inverse}_Lap_sheaf_fixed.npy"]
        if not all(p.exists() for p in paths):
            missing.append(f"row {i} {forward}")
            continue
        blocks += [np.load(p) for p in paths]
    if missing:
        raise SystemExit(f"{len(missing)} mutations missing, e.g. {missing[:5]}")
    X = np.stack(blocks)
    out = Path(args.out_dir) / f"X_{args.dataset}_Lap_sheaf_charge01betti_fixed.npy"
    np.save(out, X)
    print(f"{out.name} {X.shape}")


def main() -> None:
    args = parse_args()
    compute(args) if args.mode == "compute" else assemble(args)


if __name__ == "__main__":
    main()
