#!/usr/bin/env python3
"""Feature computation for a dataset prepared by mutagent/tools/prepare.py, one family at a time.

Every family ends in --out-dir/X_<dataset>_<family>.npy with one row per row of the annotated table, in its
order (forward direction: MT, WT, MT - WT for families that describe both), and NaN rows for rows that are not
mapped. The feature code itself is not changed; this script only feeds it.

  folders  compute  CANet / SheafLapNet mutation folders for the mapped rows: get_structure() builds the WT and
                    MT models (jackal profix + scap), PQRs and FASTA, and sequences.json keeps the WT / MT
                    sequences that SheafLapNet's transformer() embeds. Shared by lapfix and esm. No downloads:
                    <PDB>.pdb and <PDB>.fasta are copied from --raw-dir.
  lapfix   compute  compute_lap_fixed.py on the folders (AMBER PQRs for WT and MT, charge sheaf Laplacian)
           assemble
  esm      compute  ESM-2 650M (esm2_t33_650M_UR50D), layer 33, mean over the residue tokens (BOS / EOS
           assemble excluded), as transformer(); WT embeddings are computed once per sequence
  topo     compute  compute_topology_features.py on the folders: the five topology invariants of the C/N/O atoms
                    within 10 A of the site (only coordinates of the PQRs are used)
  ph pl ca fprc eic
           assemble one matrix per invariant: homology, lap, facet, forman, curvature
  auxphys  compute  SheafLapNet aux without MIBPB and BLAST columns (599 columns): PyProtein charge sums,
           assemble FRI, VdW and Coulomb on the AMBER PQRs, residue properties, pKa shifts (propka3 on the WT / MT
                    models), environment, and the DSSP secondary structure of the site in MT, WT and MT - WT
  auxphys2 compute  auxphys with corrected pairwise terms (pairwise_terms.py): the 45 VdW columns with ratio
           assemble (r_i + r_j) / d and without 1-2 / 1-3 bonded pairs, and for structures whose PQR the C++ reader
                    misreads (residue numbers >= 1000) also the FRI and Coulomb columns at the right coordinates.
                    Each structure is first checked: the reimplemented original VdW must match PyProtein atom by atom.
                    Writes <row>_auxphys2.npy next to <row>_auxphys.npy (the original terms, kept for comparison).
  pssmwt   compute  WT PSSM of every chain (PSI-BLAST, 3 iterations, E-value 5000, as SheafLapNet) against UniRef50;
  pssmsp            the same against Swiss-Prot (about 40 times faster). One search per protein: the mutant shares the
           assemble wild-type PSSM. Ten site columns, as aux 731-740: log-odds of MT, WT, MT - WT and the row sum;
                    weighted percentages of MT, WT, MT - WT and the row sum; information and gapless-match weight
  strctx   run      export_alexov_external.py (DSSP + AAindex3 columns kept for S2648; also writes aaindex)
  saafec   run      SAAFEC-STAIR SaProt + ProteinMPNN caches (run_saafec_cache.slurm) and the
                    per-row export (export_saafec_mutation_features.py)

compute stages handle rows task, task + n_tasks, ... (Slurm array); assemble / run stages are single tasks.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ESM_MAX = 1022


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family", choices=["folders", "lapfix", "esm", "auxphys", "auxphys2", "topo", "ph", "pl", "ca", "fprc", "eic", "pssmwt", "pssmsp",
                                           "strctx", "saafec"])
    parser.add_argument("stage", choices=["compute", "assemble", "run"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prepared", required=True, help="output folder of prepare(): mutations_annotated.tsv, structures/, ...")
    parser.add_argument("--raw-dir", help="raw PDB files (<PDB>.pdb, optional <PDB>.fasta)")
    parser.add_argument("--work-dir", help="mutation folders (folders / lapfix / esm)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--code-dir", default=str(HERE / "lap_code"), help="CANet / SheafLapNet code (structure.py, protein.py)")
    parser.add_argument("--topology-code-dir", default=str(HERE / "topology_code"), help="topology feature code (construct_topology_feature)")
    parser.add_argument("--jackal-dir", default=str(HERE / "bin_jackal"))
    parser.add_argument("--pdb2pqr", default=str(HERE / "envs/topo/bin/pdb2pqr30"))
    parser.add_argument("--sequence-source", choices=["observed", "canet"], default="observed",
                        help="esm: residues present in the CANet chain file (as SheafLapNet's ESM features of S2648 / S669 were "
                             "computed), or the current CANet readFASTA, which adds residues missing from the crystal")
    parser.add_argument("--mkdssp", default=str(Path.home() / "envs/sampdi_feat/bin/mkdssp"))
    parser.add_argument("--libcifpp-data", default=str(Path.home() / "envs/sampdi_feat/share/libcifpp"))
    parser.add_argument("--pssm-dir", default="", help="pssmwt / pssmsp: <PDB>_<chain>.pssm files (existing ones are reused)")
    parser.add_argument("--blast-db", default="", help="pssmwt / pssmsp: BLAST database (default by family)")
    parser.add_argument("--alexov-args", default="", help="extra arguments for export_alexov_external.py (strctx)")
    parser.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    parser.add_argument("--task-offset", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0)))
    return parser.parse_args()


def annotated(prepared: Path) -> list[dict]:
    with open(prepared / "mutations_annotated.tsv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def canet_row(a: dict) -> list[str]:
    """The SheafLapNet / CANet table row of an annotated row (author numbering of the structure)."""
    return [a["pdb"], a["partner_chains"], a["chain"], a["wt_aa"], a["author_resid"], a["mt_aa"], a["ph"] or "7.0", a["label"] or "0"]


def names(row: list[str]) -> tuple[str, str]:
    pdb, _, chain, wt, resid, mt = row[:6]
    return f"{pdb}_{chain}_{wt}_{resid}_{mt}", f"{pdb}_{chain}_{mt}_{resid}_{wt}"


def my_rows(rows: list, args: argparse.Namespace) -> list:
    return rows[args.task - args.task_offset::args.n_tasks]


def one_per_folder(rows: list[dict]) -> list[dict]:
    """The mapped rows, one for each mutation folder. Rows that give the same substitution at another pH share a
    folder, because its name carries no pH. Dealt out over the array tasks they went to two tasks, which then wrote
    the same files at the same moment and could leave the folder broken for both. The first row of a folder now
    builds it and computes its vectors; the assembly gives every row of the folder those vectors, as before."""
    seen, out = set(), []
    for r in rows:
        if r["status"] != "mapped":
            continue
        name = names(canet_row(r))[0]
        if name not in seen:
            seen.add(name)
            out.append(r)
    return out


MAX_MISSING_FRACTION = 0.01   # failed rows tolerated per matrix; more stops the assembly


def assemble(rows: list[dict], vector_of, width: int | None, out: Path) -> None:
    """Stack per-row vectors in annotated order; unmapped rows and missing files become NaN rows.

    A mapped row without a vector failed in the compute step. Up to MAX_MISSING_FRACTION of the mapped rows may
    fail: they become NaN rows and are listed in <matrix>_missing.txt, so the feature checks report them.
    More failures stop here, because then something is wrong with the run rather than with a few structures.
    """
    vectors, missing = [], []
    for a in rows:
        v = vector_of(a) if a["status"] == "mapped" else None
        if v is None and a["status"] == "mapped":
            missing.append(a["row_id"])
        vectors.append(v)
    n_mapped = sum(a["status"] == "mapped" for a in rows)
    if len(missing) > MAX_MISSING_FRACTION * n_mapped:
        raise SystemExit(f"{len(missing)} of {n_mapped} mapped rows have no features (more than "
                         f"{MAX_MISSING_FRACTION:.0%}), e.g. rows {missing[:10]}")
    width = width or next(len(v) for v in vectors if v is not None)
    X = np.stack([np.full(width, np.nan) if v is None else np.asarray(v, float) for v in vectors]).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, X)
    listing = out.with_name(out.stem + "_missing.txt")
    if missing:
        listing.write_text("".join(f"{r}\n" for r in missing))
        print(f"WARNING: {len(missing)} mapped rows failed and are NaN: {missing}")
    elif listing.exists():
        listing.unlink()
    print(f"{out.name}: {X.shape}, NaN rows {int(np.isnan(X).all(axis=1).sum())}")


# ----------------------------------------------------------------------------------------- folders

def folders(args: argparse.Namespace, rows: list[dict]) -> None:
    sys.path.insert(0, str(Path(args.code_dir).resolve()))
    from structure import get_structure  # noqa: E402  (SheafLapNet / CANet pipeline, unchanged)
    jackal = Path(args.jackal_dir).resolve()
    os.environ["PATH"] = f"{jackal}:{Path(args.pdb2pqr).resolve().parent}:" + os.environ["PATH"]
    done = failed = 0
    for a in my_rows(one_per_folder(rows), args):
        row = canet_row(a)
        folder = Path(args.work_dir) / names(row)[0]
        if (folder / "sequences.json").exists() and all((folder / f"{row[0]}_{k}.pqr").exists() for k in ("WT", "MT")):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for suffix in (".pdb", ".fasta"):
            src = Path(args.raw_dir) / f"{row[0]}{suffix}"
            if src.exists() and not (folder / src.name).exists():
                shutil.copy(src, folder / src.name)
        (folder / "jackal.dir").write_text(f"pdb: .\nlibrary: {jackal / 'library'}\nkey:XIANG2002\n")
        cwd = os.getcwd()
        try:
            os.chdir(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                s = get_structure(row[0], row[1], row[2], row[3], row[4], row[5], pH=row[6])
                s.generateMutedPDBs()
                # pdb2pqr 3 rejects the lower-case force-field names of generateMutedPQRs (and its MT used CHARMM):
                # write both PQRs with AMBER first, as compute_lap_fixed.py does, so generateMutedPQRs skips them
                for kind in ("WT", "MT"):
                    if not Path(f"{row[0]}_{kind}.pqr").exists():
                        subprocess.run([args.pdb2pqr, "--ff=AMBER", "--titration-state-method=propka", f"--with-ph={row[6]}",
                                        "--keep-chain", f"{row[0]}_{kind}.pdb", f"{row[0]}_{kind}.pqr"], check=True, capture_output=True)
                s.generateMutedPQRs()
                s.readFASTA()
                s.writeFASTA()
            Path("sequences.json").write_text(json.dumps({"WT": s.fasta["WT"], "MT": s.fasta["MT"],
                                                          "resID_fasta": getattr(s, "resID_fasta", None)}))
            done += 1
        except Exception:
            failed += 1
            print(f"row {a['row_id']} {folder.name}: FAILED\n{traceback.format_exc()}", flush=True)
        finally:
            os.chdir(cwd)
    print(f"task {args.task}: folders built {done}, failed {failed}")


# ----------------------------------------------------------------------------------------- lapfix

def lapfix_compute(args: argparse.Namespace, rows: list[dict]) -> None:
    import compute_lap_fixed as lap
    table = Path(args.out_dir) / f"canet_table_task{args.task}.txt"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("".join(",".join(canet_row(a)) + "\n" for a in my_rows(one_per_folder(rows), args)))
    lap.compute(argparse.Namespace(table=str(table), work_dir=args.work_dir, code_dir=args.code_dir, pdb2pqr=args.pdb2pqr,
                                   task=0, n_tasks=1, task_offset=0))
    table.unlink()


def lapfix_vector(args: argparse.Namespace):
    def vector(a: dict):
        forward = names(canet_row(a))[0]
        path = Path(args.work_dir) / forward / "amber" / f"{forward}_Lap_sheaf_fixed.npy"
        return np.load(path) if path.exists() else None
    return vector


# ----------------------------------------------------------------------------------------- auxphys

SS_INDEX = {"H": 1, "E": 2, "G": 3, "S": 4, "B": 5, "T": 6, "I": 7, "P": 8, "-": 0}   # protein.py ss2index


def dssp_line(line: str) -> str:
    """mkdssp 4 reads columns 77-80 as element and charge. CANet writes '<pdb>_WT' / '<pdb>_MT' after the B-factor; a
    4-character PDB code stays clear of the charge columns, but longer identifiers (such as GenBank protein ids) run
    into them and mkdssp stops. Such a tail is replaced by the element symbol; standard lines are returned unchanged."""
    tail = line[66:80].ljust(14)
    element, charge = tail[10:12].strip(), tail[12:14].strip()
    if len(line) <= 80 and (element == "" or element.isalpha()) and (
            charge == "" or (len(charge) == 2 and charge[0].isdigit() and charge[1] in "+-")):
        return line
    symbol = next((c for c in line[12:16] if c.isalpha()), "X")
    return f"{line[:66]:<66s}          {symbol:>2s}"


def dssp_code(pdb: Path, chain: str, resid: int, mkdssp: str, libcifpp: str) -> int:
    """DSSP secondary structure index of one residue (construct_feature_seq without the SPIDER2 part)."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp) / "in.pdb"
        clean.write_text("HEADER    PROTEIN                                 01-JAN-00   XXXX              \n"
                         "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1          \n"
                         + "".join(dssp_line(l) + "\n" for l in pdb.read_text().splitlines() if l.startswith(("ATOM", "END"))))
        subprocess.run([mkdssp, "--output-format", "dssp", str(clean), str(Path(tmp) / "out.dssp")], check=True, capture_output=True,
                       env=dict(os.environ, LIBCIFPP_DATA_DIR=libcifpp))
        lines = (Path(tmp) / "out.dssp").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("  #  RESIDUE"))
    for l in lines[start + 1:]:
        if l[11:12] == chain and l[5:10].strip() == str(resid):
            return SS_INDEX.get(l[16:17].strip() or "-", 0)
    return 0   # missing in the DSSP output, as protein.py


def clean_propka(path: Path) -> int:
    """Drop pKa lines whose residue number is not an integer; return how many were dropped.

    Newer propka3 also reports capping groups, e.g. 'NH2   N B' for a C-terminal NH2 (S2648 1K9Q). protein.get_pka_info
    reads columns 3-7 as an integer and stops on such a line; propka 3.0, which produced the original features, did not
    report these groups, so dropping them keeps the old behaviour. The dropped lines are kept in *.propka_dropped.
    """
    keep, dropped = [], []
    for line in path.read_text().splitlines(keepends=True):
        if len(line) >= 24 and line[23] == "%":
            try:
                int(line[3:7])
            except ValueError:
                dropped.append(line)
                continue
        keep.append(line)
    if dropped:
        if path.is_symlink():   # write a cleaned copy here, leave the linked file alone
            path.unlink()
        path.write_text("".join(keep))
        path.with_suffix(".propka_dropped").write_text("".join(dropped))
    return len(dropped)


PROPKA_TIMEOUT = 600   # seconds per propka3 call


def auxphys_tools(args: argparse.Namespace):
    sys.path.insert(0, str(Path(args.code_dir).resolve()))
    from structure import get_structure  # noqa: E402  (SheafLapNet / CANet pipeline, unchanged)
    import protein as P  # noqa: E402
    from compute_lap_fixed import prepare_amber_folder
    os.environ["PATH"] = f"{Path(args.jackal_dir).resolve()}:{Path(args.pdb2pqr).resolve().parent}:" + os.environ["PATH"]
    return get_structure, P, prepare_amber_folder


def auxphys_row(args: argparse.Namespace, row: list[str], folder: Path, tools) -> tuple[np.ndarray, dict, Path]:
    """CANet auxphys of one row: the 599 values, the WT / MT protein objects and the amber folder."""
    get_structure, P, prepare_amber_folder = tools
    propka = str(Path(args.pdb2pqr).parent / "propka3")
    amber = prepare_amber_folder(folder, row, args.pdb2pqr)   # AMBER PQRs for WT and MT, as for lapfix
    for kind in ("WT", "MT"):
        if not (amber / f"{row[0]}_{kind}.propka").exists():   # pKa of the WT / MT models (pdb2pqr 3 keeps no .propka)
            # propka3 normally takes about a second, but it looped for hours on one model (S2648 1KDX Y640F MT);
            # the time limit turns that into a failed row instead of a stuck task.
            subprocess.run([propka, f"{row[0]}_{kind}.pdb"], cwd=amber, check=True, capture_output=True,
                           timeout=PROPKA_TIMEOUT)
            (amber / f"{row[0]}_{kind}.pka").rename(amber / f"{row[0]}_{kind}.propka")
        clean_propka(amber / f"{row[0]}_{kind}.propka")
    cwd = os.getcwd()
    os.chdir(amber)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            s = get_structure(row[0], row[1], row[2], row[3], row[4], row[5], pH=row[6])
            s.generateMutedPDBs()
            s.generateMutedPQRs()
            s.readFASTA()
            ps = {}
            for kind in ("WT", "MT"):
                ps[kind] = P.protein(s, kind)
                ps[kind].construct_feature_global()
                ps[kind].construct_feature_env()
            feat = list(P.construct_feature_aux(ps["WT"], ps["MT"], flag_MIBPB=False, flag_BLAST=False))
    finally:
        os.chdir(cwd)
    ss = {k: dssp_code(amber / f"{row[0]}_{k}.pdb", row[2], ps[k].ResID, args.mkdssp, args.libcifpp_data) for k in ("MT", "WT")}
    return np.array(feat + [ss["MT"], ss["WT"], ss["MT"] - ss["WT"]], dtype=np.float64), ps, amber


def auxphys_compute(args: argparse.Namespace, rows: list[dict], corrected: bool = False) -> None:
    """auxphys (CANet as is) or auxphys2 (corrected pairwise terms). auxphys2 recomputes the row (the models, PQRs
    and propka files are reused), saves <row>_auxphys.npy too when it is missing, and reports rows whose recomputed
    legacy vector differs from the saved one."""
    import pairwise_terms as PT
    tools = auxphys_tools(args)
    done = failed = differ = 0
    for a in my_rows(one_per_folder(rows), args):
        row = canet_row(a)
        forward = names(row)[0]
        folder = Path(args.work_dir) / forward
        legacy = folder / "amber" / f"{forward}_auxphys.npy"
        out = folder / "amber" / f"{forward}_auxphys2.npy" if corrected else legacy
        if out.exists():
            continue
        try:
            feat, ps, amber = auxphys_row(args, row, folder, tools)
            if corrected:
                if legacy.exists() and not np.allclose(np.load(legacy), feat, rtol=1e-6, atol=1e-8, equal_nan=True):
                    differ += 1
                    print(f"row {a['row_id']} {forward}: recomputed legacy vector differs from the saved one", flush=True)
                elif not legacy.exists():
                    np.save(legacy, feat)
                feat = PT.splice(feat, {k: PT.corrected_columns((amber / f"{row[0]}_{k}.pqr").read_text(), ps[k].VDW,
                                                                ps[k].IndexList, ps[k].FeatureGLB) for k in ("MT", "WT")})
            np.save(out, feat)
            done += 1
        except Exception:
            failed += 1
            print(f"row {a['row_id']} {forward}: FAILED\n{traceback.format_exc()}", flush=True)
    print(f"task {args.task}: {'auxphys2' if corrected else 'auxphys'} computed {done}, failed {failed}"
          + (f", legacy differs {differ}" if corrected else ""))


def auxphys_vector(args: argparse.Namespace, family: str = "auxphys"):
    def vector(a: dict):
        forward = names(canet_row(a))[0]
        path = Path(args.work_dir) / forward / "amber" / f"{forward}_{family}.npy"
        return np.load(path) if path.exists() else None
    return vector


# ----------------------------------------------------------------------------------------- topology

TOPO_METHODS = {"ph": "homology", "pl": "lap", "ca": "facet", "fprc": "forman", "eic": "curvature"}


def topo_compute(args: argparse.Namespace, rows: list[dict]) -> None:
    import compute_topology_features as topo
    table = Path(args.out_dir) / f"canet_table_topo_task{args.task}.txt"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("".join(",".join(canet_row(a)) + "\n" for a in my_rows(one_per_folder(rows), args)))
    topo.compute(argparse.Namespace(table=str(table), work_dir=args.work_dir, code_dir=args.topology_code_dir,
                                    task=0, n_tasks=1, task_offset=0))
    table.unlink()


def topo_vector(args: argparse.Namespace, family: str):
    def vector(a: dict):
        forward = names(canet_row(a))[0]
        path = Path(args.work_dir) / forward / f"{forward}_topo_{TOPO_METHODS[family]}.npy"
        return np.load(path) if path.exists() else None
    return vector


# ----------------------------------------------------------------------------------------- PSSM (wild type only)

PSSM_DB = {"pssmwt": os.environ.get("UNIREF50_DB", f"/scratch/{os.environ.get('USER', 'user')}/blastdb/uniref50/uniref50"),
           "pssmsp": os.environ.get("SWISSPROT_DB", str(Path.home() / "blastdb/swissprot/swissprot"))}


def _pssm_dir(args: argparse.Namespace) -> Path:
    return Path(args.pssm_dir) if args.pssm_dir else Path(args.out_dir) / f"pssm_{args.family}"


def pssm_compute(args: argparse.Namespace, rows: list[dict]) -> None:
    import tempfile
    import time
    # the chain comes from the row, not from the key: a protein id may itself contain underscores (a deep
    # mutational scan is named after its UniProt entry, TRPC_SACS2), and splitting the key would take the
    # wrong field, leaving an empty query sequence
    chains = {f"{r['pdb']}_{r['chain']}": r["chain"] for r in rows if r["status"] == "mapped"}
    out = _pssm_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    db = args.blast_db or PSSM_DB[args.family]
    for key in my_rows(list(chains), args):
        if (out / f"{key}.pssm").exists():
            continue
        seq = _chain_sequence(Path(args.prepared) / "structures" / f"{key}.pdb", chains[key])
        if not seq:
            raise ValueError(f"{key}: no residues for chain {chains[key]} in the prepared structure")
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "q.fasta").write_text(f">{key}\n{seq}\n")
            start = time.perf_counter()
            subprocess.run(["psiblast", "-query", "q.fasta", "-db", db, "-num_iterations", "3", "-evalue", "5000",
                            "-num_threads", "1", "-out_ascii_pssm", "q.pssm", "-out", "q.out"], cwd=tmp, check=True, capture_output=True)
            (out / f"{key}.pssm").write_text(Path(tmp, "q.pssm").read_text())
        with open(out / "timings.jsonl", "a") as handle:
            handle.write(json.dumps({"chain": key, "length": len(seq), "seconds": time.perf_counter() - start, "database": db}) + "\n")


def read_pssm(path: Path):
    """Residues, the 20 log-odds, the 20 weighted percentages and the last two columns per position, and the column order."""
    header, seq, rows = None, [], []
    for line in path.read_text().splitlines():
        info = line.split()
        if header is None and len(info) == 40:
            header = info[:20]
        elif header and len(info) == 44 and info[0].isdigit():
            seq.append(info[1])
            rows.append([float(v) for v in info[2:]])
    m = np.array(rows)
    return "".join(seq), m[:, :20], m[:, 20:40], m[:, 40:42], header


def pssm_vector(args: argparse.Namespace):
    from sequence_utils import global_align
    cache: dict[str, tuple] = {}

    def vector(a: dict):
        key = f"{a['pdb']}_{a['chain']}"
        path = _pssm_dir(args) / f"{key}.pssm"
        if not path.exists():
            return None
        if key not in cache:
            seq, odds, pct, extra, header = read_pssm(path)
            chain_seq = _chain_sequence(Path(args.prepared) / "structures" / f"{key}.pdb", a["chain"])
            to_row = {m: i for i, m in enumerate(global_align(seq, chain_seq)) if m is not None}   # model index - 1 -> PSSM row
            cache[key] = (seq, odds, pct, extra, header, to_row)
        seq, odds, pct, extra, header, to_row = cache[key]
        site = to_row.get(int(a["model_index"]) - 1)
        if site is None or seq[site] != a["wt_aa"]:
            raise ValueError(f"{key} row {a['row_id']}: residue {a['author_resid']} not found in the PSSM")
        w, m = header.index(a["wt_aa"]), header.index(a["mt_aa"])
        return [odds[site, m], odds[site, w], odds[site, m] - odds[site, w], odds[site].sum(),
                pct[site, m], pct[site, w], pct[site, m] - pct[site, w], pct[site].sum(), extra[site, 0], extra[site, 1]]
    return vector


# ----------------------------------------------------------------------------------------- esm

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
       "MSE": "M", "SEC": "C", "PYL": "K", "HYP": "P", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C", "CME": "C", "CSD": "C", "KCX": "K"}


def _chain_sequence(path: Path, chain: str) -> str:
    keys, seq = set(), []
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")) and line[21] == chain and line[17:20] in AA3 and line[22:27] not in keys:
            keys.add(line[22:27])
            seq.append(AA3[line[17:20]])
    return "".join(seq)


def observed_sequences(folder: Path, a: dict, prepared: Path) -> dict:
    """WT / MT sequences of the residues present in the CANet chain file <PDB>_<chain>.pdb; this reproduces the
    WT FASTA of SheafLapNet's original S2648 folders for 131 of 132 proteins (1AM7_A differs). The chain file
    may be renumbered, so the site is found by aligning it to the prepared chain, whose model index is known."""
    from sequence_utils import global_align
    seq = _chain_sequence(folder / f"{a['pdb']}_{a['chain']}.pdb", a["chain"])
    prepared_seq = _chain_sequence(prepared / "structures" / f"{a['pdb']}_{a['chain']}.pdb", a["chain"])
    model_to_seq = {m: i for i, m in enumerate(global_align(seq, prepared_seq)) if m is not None}   # prepared -> chain file
    site = model_to_seq.get(int(a["model_index"]) - 1)
    if site is None or seq[site] != a["wt_aa"]:
        raise ValueError(f"{folder.name}: cannot place residue {a['author_resid']} ({a['wt_aa']}) in the chain file sequence")
    return {"WT": seq, "MT": seq[:site] + a["mt_aa"] + seq[site + 1:], "resID_fasta": site + 1}


def esm_compute(args: argparse.Namespace, rows: list[dict]) -> None:
    import esm
    import torch
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    convert = alphabet.get_batch_converter()

    def window(seq: str, site: int | None) -> str:
        """transformer(): sequences over 1022 residues keep the last 1022 when the site is within 500 of 1022."""
        if len(seq) <= ESM_MAX:
            return seq
        if site is None:
            raise ValueError("long sequence without resID_fasta")
        return seq[-ESM_MAX:] if abs(site - ESM_MAX) < 500 else seq[:ESM_MAX]

    def embed(seq: str) -> np.ndarray:
        _, _, tokens = convert([("s", seq)])
        with torch.no_grad():
            rep = model(tokens, repr_layers=[33])["representations"][33][0]
        return rep[1:len(seq) + 1].mean(0).numpy()

    cache: dict[str, np.ndarray] = {}
    for a in my_rows(one_per_folder(rows), args):
        forward = names(canet_row(a))[0]
        folder = Path(args.work_dir) / forward
        out = folder / f"{forward}_esm2_650M_{args.sequence_source}.npy"
        if out.exists():
            continue
        seqs = (observed_sequences(folder, a, Path(args.prepared)) if args.sequence_source == "observed"
                else json.loads((folder / "sequences.json").read_text()))
        wt_seq, mt_seq = window(seqs["WT"], seqs.get("resID_fasta")), window(seqs["MT"], seqs.get("resID_fasta"))
        if wt_seq not in cache:
            cache = {wt_seq: embed(wt_seq)}   # rows of one protein are consecutive in most tables
        wt, mt = cache[wt_seq], embed(mt_seq)
        np.save(out, np.concatenate([mt, wt, mt - wt]).astype(np.float32))
    print(f"task {args.task}: esm done")


def esm_vector(args: argparse.Namespace):
    def vector(a: dict):
        forward = names(canet_row(a))[0]
        path = Path(args.work_dir) / forward / f"{forward}_esm2_650M_{args.sequence_source}.npy"
        return np.load(path) if path.exists() else None
    return vector


# ----------------------------------------------------------------------------------------- strctx, saafec

def strctx_run(args: argparse.Namespace) -> None:
    subprocess.run([sys.executable, str(HERE / "export_alexov_external.py"), "--dataset", args.dataset,
                    "--annotated-table", str(Path(args.prepared) / "mutations_annotated.tsv"),
                    "--pdb-dir", str(Path(args.prepared) / "structures"), "--raw-dir", args.raw_dir,
                    "--out-dir", args.out_dir, *args.alexov_args.split()], check=True)


def saafec_run(args: argparse.Namespace) -> None:
    prepared, out = Path(args.prepared).resolve(), Path(args.out_dir).resolve()
    cache = out / f"saafec_cache_{args.dataset}"
    env = dict(os.environ, MUTATION_TABLE=str(prepared / "saafec_input.tsv"), PDB_DIR=str(prepared / "structures"),
               OUT_ROOT=str(cache))
    subprocess.run(["bash", str(HERE / "run_saafec_cache.slurm")], check=True, env=env, cwd=HERE)
    subprocess.run([sys.executable, str(HERE / "export_saafec_mutation_features.py"), "--batch", str(cache / "saafec_feature_batch.pt"),
                    "--annotated-table", str(prepared / "mutations_annotated.tsv"), "--allow-unmapped",
                    "--output", str(out / f"X_{args.dataset}_saafec.npy")], check=True, cwd=HERE)


def main() -> None:
    args = parse_args()
    for name in ("prepared", "raw_dir", "work_dir", "out_dir", "code_dir", "topology_code_dir", "jackal_dir", "pdb2pqr"):   # the tools change directory
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).resolve()))
    rows = annotated(Path(args.prepared))
    out = Path(args.out_dir) / f"X_{args.dataset}_{args.family}.npy"
    if args.family == "folders":
        folders(args, rows)
    elif args.family in ("lapfix", "esm"):
        if args.stage == "compute":
            (lapfix_compute if args.family == "lapfix" else esm_compute)(args, rows)
        else:
            assemble(rows, (lapfix_vector if args.family == "lapfix" else esm_vector)(args), None, out)
    elif args.family in ("auxphys", "auxphys2"):
        if args.stage == "compute":
            auxphys_compute(args, rows, corrected=args.family == "auxphys2")
        else:
            assemble(rows, auxphys_vector(args, args.family), 599, out)
    elif args.family in PSSM_DB:
        if args.stage == "compute":
            pssm_compute(args, rows)
        else:
            assemble(rows, pssm_vector(args), 10, out)
    elif args.family == "topo":
        topo_compute(args, rows)
    elif args.family in TOPO_METHODS:
        assemble(rows, topo_vector(args, args.family), None, out)
    elif args.family == "strctx":
        strctx_run(args)
    else:
        saafec_run(args)


if __name__ == "__main__":
    main()
