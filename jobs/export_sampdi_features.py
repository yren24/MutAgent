#!/usr/bin/env python3
"""Export SAMPDI-3Dv2 protein-mutation features that SheafLapNet does not have, for the rows of an annotated table.

Feature definitions follow SAMPDI-3Dv2 (Rimal et al., Genes 2025, 16, 101;
github.com/delphi001/sampdi3dv2). Residue tables and the mutation-class functions are imported
from its utils/sequence.py; the DSSP parsing mirrors utils/structure.py
(protein_acc_bb_torisons_ss_ratios). Protein-DNA contact features are omitted (single proteins).

Per mutation row (annotated-table order):
  numeric   net_volume, net_hydrophobicity (Moon scale), net_flexibility (Dunbrack rotamers),
            wt_acc, wt_phi, wt_psi (DSSP at the site), SS ratios H, B, E, G, T, S over the chain
  one-hot   hydrophobicity 3x3, polarity 4x4, size 5x5, H-bonding 4x4, chemical type 7x7 classes,
            wt SS label (8), and the mutation type as wt one-hot + mutant one-hot (20 + 20)
  optional  PSSM: 20 normalized mean odds over the chain + (mutant - wt) odds at the site
DSSP runs on the prepared wild-type chain (--pdb-dir), where residue number = model index.
SAMPDI-3Dv2 builds its PSSM from the SEQRES-completed sequence; here WT PSSMs given with --pssm-dir
(UniRef50, 3 PSI-BLAST iterations, observed-residue sequence) are used, so the chain-level mean
covers the observed residues only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

from sequence_utils import AA3_TO_1, global_align


AA = "ACDEFGHIKLMNPQRSTVWY"
SS_RATIO_LABELS = ["1", "2", "3", "4", "6", "7"]  # H, B, E, G, T, S (SAMPDI-3Dv2 drops 0 and I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated-table", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--sampdi-repo", required=True, help="checkout of github.com/delphi001/sampdi3dv2")
    parser.add_argument("--mkdssp", required=True)
    parser.add_argument("--libcifpp-data", default=None, help="LIBCIFPP_DATA_DIR for mkdssp 4.x")
    parser.add_argument("--pssm-dir", default=None, help="optional folder of <PDB>_<CHAIN>.pssm (PSI-BLAST ASCII PSSM)")
    parser.add_argument("--output", default="X_sampdi.npy")
    return parser.parse_args()


def import_sampdi_sequence(repo: Path):
    """Import utils.sequence; only its tables and label functions are used, so ProDy may be stubbed."""
    try:
        import prody  # noqa: F401
    except ImportError:
        sys.modules["prody"] = types.SimpleNamespace(confProDy=lambda **kwargs: None)
    sys.path.insert(0, str(repo))
    from utils import sequence  # noqa: WPS433
    from utils.common import mutation_ss_label  # noqa: WPS433
    return sequence, mutation_ss_label


def run_dssp(pdb_path: Path, mkdssp: str, libcifpp: str | None, workdir: Path) -> list[str]:
    """Run mkdssp in classic format on a header-complete copy of a chain PDB."""
    clean = workdir / pdb_path.name
    with open(pdb_path) as src, open(clean, "w") as dst:
        dst.write("HEADER    PROTEIN                                 01-JAN-00   XXXX              \n")
        dst.write("CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1          \n")
        dst.writelines(line for line in src if line.startswith(("ATOM", "END")))
    out = workdir / f"pdb_dssp_{pdb_path.stem}"
    env = dict(os.environ, **({"LIBCIFPP_DATA_DIR": libcifpp} if libcifpp else {}))
    subprocess.run([mkdssp, "--output-format", "dssp", str(clean), str(out)], check=True, env=env, capture_output=True)
    lines = out.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("  #  RESIDUE"))
    return lines[start + 1:]


def site_and_ratios(dssp_lines: list[str], chain: str, position: int, wild: str, mutation_ss_label):
    """Same column slicing and site/ratio logic as SAMPDI-3Dv2 protein_acc_bb_torisons_ss_ratios."""
    ss_ratio, site = [], None
    for line in dssp_lines:
        chain_match = line[11:12].strip() == chain
        if chain_match and line[5:10].strip() == str(position):
            if line[13:14].strip() != wild:
                raise ValueError(f"WT {wild} does not match DSSP residue {line[13:14]} at {chain}{position}")
            site = (int(mutation_ss_label(line[16:17])), float(line[35:38].strip() or 0),
                    float(line[103:109].strip() or 0), float(line[109:115].strip() or 0))
        elif chain_match:
            ss_ratio.append(mutation_ss_label(line[16:17]))
    if site is None:
        raise ValueError(f"residue {chain}{position} missing from DSSP output")
    ratios = [ss_ratio.count(i) / len(ss_ratio) if ss_ratio else 0.0 for i in SS_RATIO_LABELS]
    return site, ratios


def read_pssm(path: Path) -> tuple[list[str], np.ndarray]:
    """Return the residue string and the n x 20 odds block of an ASCII PSSM (columns in PSSM header order)."""
    rows, residues, header = [], [], None
    for line in path.read_text().splitlines():
        info = line.split()
        if len(info) == 40 and header is None:
            header = info[:20]
        elif header and len(info) > 43 and info[1].isupper():
            residues.append(info[1])
            rows.append([int(v) for v in info[2:22]])
    order = [header.index(a) for a in AA]
    return "".join(residues), np.array(rows, float)[:, order]


def chain_sequence(pdb_path: Path) -> str:
    """One-letter sequence of a renumbered chain PDB (residue number = model index)."""
    residues = {}
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            residues[int(line[22:26])] = AA3_TO_1[line[17:20].strip()]
    return "".join(residues[i] for i in sorted(residues))


def one_hot(index: int, size: int) -> list[float]:
    vec = [0.0] * size
    vec[index] = 1.0
    return vec


def main() -> None:
    args = parse_args()
    seq, mutation_ss_label = import_sampdi_sequence(Path(args.sampdi_repo))
    aa1 = seq.aa1_map
    n_hyd, n_pol, n_size = len(seq.AAHydrophobicityClass), len(seq.AAPolarity), len(seq.AASize)
    n_hb, n_chem = len(seq.AAHydrogenBonding), len(seq.AAChemicalProperty)

    with open(args.annotated_table, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if [int(r["row_id"]) for r in rows] != list(range(len(rows))):
        raise ValueError("annotated table is not in SheafLapNet row order")

    dssp_cache: dict[str, list[str]] = {}
    pssm_cache: dict[str, tuple[str, np.ndarray]] = {}
    features, raw = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            key = f"{row['pdb']}_{row['chain']}"
            wt, mt, pos = row["wt_aa"], row["mt_aa"], int(row["model_index"])
            if key not in dssp_cache:
                dssp_cache[key] = run_dssp(Path(args.pdb_dir) / f"{key}.pdb", args.mkdssp, args.libcifpp_data, Path(tmp))
            (ss, acc, phi, psi), ratios = site_and_ratios(dssp_cache[key], row["chain"], pos, wt, mutation_ss_label)

            numeric = [float(seq.net_volume(aa1, wt, mt)), float(seq.net_hydrophobicity(aa1, wt, mt)),
                       float(seq.net_flexibility(aa1, wt, mt)), acc, phi, psi, *ratios]
            categorical = (
                one_hot(seq.mutation_hydrophobicity(aa1, wt, mt), n_hyd * n_hyd)
                + one_hot(seq.mutation_polarity(aa1, wt, mt), n_pol * n_pol)
                + one_hot(seq.mutation_size(aa1, wt, mt), n_size * n_size)
                + one_hot(seq.mutation_hbonds(aa1, wt, mt), n_hb * n_hb)
                + one_hot(seq.mutation_chemical(aa1, wt, mt), n_chem * n_chem)
                + one_hot(ss, 8)
                + one_hot(AA.index(wt), 20)
                + one_hot(AA.index(mt), 20)
            )
            pssm_part = []
            if args.pssm_dir:
                if key not in pssm_cache:
                    pssm_seq, odds = read_pssm(Path(args.pssm_dir) / f"{key}.pssm")
                    # The PSSM sequence need not equal the renumbered chain (e.g. SheafLapNet PSSMs keep residues
                    # with incomplete backbones), so map chain model indices to PSSM rows by global alignment.
                    model_to_row = {m: r for r, m in enumerate(global_align(pssm_seq, chain_sequence(Path(args.pdb_dir) / f"{key}.pdb"))) if m is not None}
                    pssm_cache[key] = (pssm_seq, odds, model_to_row)
                pssm_seq, odds, model_to_row = pssm_cache[key]
                site_row = model_to_row.get(pos - 1)
                if site_row is None or pssm_seq[site_row] != wt:
                    raise ValueError(f"PSSM residue mismatch for row {row['row_id']}")
                norm_mean = (1.0 / (1.0 + np.exp(-odds))).mean(axis=0)
                pssm_part = [*norm_mean.tolist(), odds[site_row, AA.index(mt)] - odds[site_row, AA.index(wt)]]
            features.append(numeric + categorical + pssm_part)
            raw.append({"row_id": row["row_id"], "protein": key, "mutation": f"{wt}{row['author_resid']}{mt}",
                        "net_volume": numeric[0], "net_hydrophobicity": numeric[1], "net_flexibility": numeric[2],
                        "wt_acc": acc, "wt_phi": phi, "wt_psi": psi, "wt_ss_label": ss,
                        **{f"ss_ratio_{l}": r for l, r in zip("HBEGTS", ratios)}})

    X = np.array(features, dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("non-finite feature values")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, X)
    blocks = {"numeric": 12, "hydrophobicity_class": n_hyd ** 2, "polarity_class": n_pol ** 2, "size_class": n_size ** 2,
              "hbond_class": n_hb ** 2, "chemical_class": n_chem ** 2, "wt_ss_label": 8, "wt_onehot": 20, "mt_onehot": 20}
    if args.pssm_dir:
        blocks["pssm_norm_mean"] = 20
        blocks["pssm_site_odds_diff"] = 1
    output.with_suffix(".columns.json").write_text(json.dumps(blocks, indent=2), encoding="utf-8")
    with open(output.with_suffix(".values.tsv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(raw)
    print(f"Wrote {output}: {X.shape}; blocks {blocks}")


if __name__ == "__main__":
    main()
