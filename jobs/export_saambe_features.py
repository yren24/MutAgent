#!/usr/bin/env python3
"""Export SAAMBE-MEM and SAAMBE-3D features (adapted to single proteins) for the rows of an annotated table.

Groups, each saved as its own npy so they can be tested separately:
  aaindex1   SAAMBE-MEM: mutant - wild-type value for every AAindex1 index without missing values
  aaindex2   SAAMBE-MEM: wild-type -> mutant score in every AAindex2 substitution matrix
  aaindex3   SAAMBE-MEM lists AAindex3 contact potentials (it dropped them for lacking structure); here, for
             each potential, sum over structural contacts j of M(mut, aa_j) - M(wt, aa_j); contacts are
             residues whose CB (CA for Gly) lies within 8 A of the site CB, excluding i +/- 1
  ph         SAAMBE-MEM / SAAMBE-3D experimental condition: pH of the measurement (ph column of the table)
  crystal    SAAMBE-3D: resolution, crystallization temperature and pH from the raw PDB header, with
             missing-value indicators (NMR entries lack them) and an X-ray flag; missing values -> median
  spatial    SAAMBE-3D distance-based labels, adapted to one chain: identities of the 10 residues closest
             to the site (minimum heavy-atom distance <= 10 A) excluding sequence neighbours |i - j| <= 5,
             ordered by distance, one-hot with a padding symbol (10 x 21)
Structures are the renumbered crystal chains (residue number = model index).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from sequence_utils import AA3_TO_1
from export_sampdi_features import AA, one_hot


CONTACT_CUTOFF = 8.0
SPATIAL_CUTOFF = 10.0
SPATIAL_N = 10
SPATIAL_MIN_SEQ_SEP = 6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated-table", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--aaindex-dir", required=True, help="folder with aaindex1, aaindex2, aaindex3 from GenomeNet")
    parser.add_argument("--out-dir", default="saambe")
    return parser.parse_args()


def aaindex_entries(path: Path) -> list[list[str]]:
    entries, current = [], []
    for line in path.read_text().splitlines():
        if line.startswith("//"):
            entries.append(current)
            current = []
        else:
            current.append(line)
    return entries


def read_aaindex1(path: Path) -> dict[str, dict[str, float]]:
    order = "ARNDCQEGHILKMFPSTWYV"
    out = {}
    for entry in aaindex_entries(path):
        key = next(l.split()[1] for l in entry if l.startswith("H "))
        i = next(k for k, l in enumerate(entry) if l.startswith("I "))
        values = (entry[i + 1] + " " + entry[i + 2]).split()
        if len(values) == 20 and "NA" not in values:
            out[key] = {aa: float(v) for aa, v in zip(order, values)}
    return out


def read_aaindex_matrices(path: Path) -> dict[str, dict[tuple[str, str], float]]:
    out = {}
    for entry in aaindex_entries(path):
        key = next(l.split()[1] for l in entry if l.startswith("H "))
        i = next(k for k, l in enumerate(entry) if l.startswith("M "))
        match = re.match(r"M rows = (\S+), cols = (\S+)", entry[i])
        rows, cols = match.group(1), match.group(2)
        matrix: dict[tuple[str, str], float] = {}
        for r, line in zip(rows, entry[i + 1:i + 1 + len(rows)]):
            for c, v in zip(cols, line.split()):
                if v not in {"NA", "-"}:
                    matrix[(r, c)] = float(v)
        for (r, c), v in list(matrix.items()):
            matrix.setdefault((c, r), v)  # lower-triangular matrices are symmetric
        out[key] = matrix
    return out


def residue_atoms(pdb: Path) -> dict[int, dict]:
    residues: dict[int, dict] = {}
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM"):
            res = residues.setdefault(int(line[22:26]), {"aa": AA3_TO_1[line[17:20].strip()], "atoms": {}})
            name = line[12:16].strip()
            if not name.startswith("H"):
                res["atoms"][name] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return residues


def header_metadata(raw_pdb: Path) -> dict[str, float | None]:
    resolution = temperature = cryst_ph = None
    xray = False
    for line in raw_pdb.read_text(errors="ignore").splitlines():
        if line.startswith("EXPDTA") and "X-RAY" in line:
            xray = True
        if line.startswith("REMARK   2 RESOLUTION.") and resolution is None:
            m = re.search(r"([\d.]+)\s+ANGSTROM", line)
            resolution = float(m.group(1)) if m else None
        if line.startswith("REMARK 200  TEMPERATURE") and temperature is None:
            m = re.search(r":\s*([\d.]+)", line)
            temperature = float(m.group(1)) if m else None
        if line.startswith("REMARK 200  PH") and cryst_ph is None:
            m = re.search(r":\s*([\d.]+)", line)
            cryst_ph = float(m.group(1)) if m else None
        if line.startswith("REMARK 280") and cryst_ph is None:
            m = re.search(r"\bPH\s*([\d.]+)", line.upper())
            cryst_ph = float(m.group(1).rstrip(".")) if m and m.group(1).rstrip(".") else None
    return {"resolution": resolution, "temperature": temperature, "cryst_ph": cryst_ph, "xray": float(xray)}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    aax1 = read_aaindex1(Path(args.aaindex_dir) / "aaindex1")
    aax2 = read_aaindex_matrices(Path(args.aaindex_dir) / "aaindex2")
    aax3 = read_aaindex_matrices(Path(args.aaindex_dir) / "aaindex3")
    aax2 = {k: m for k, m in aax2.items() if all((a, b) in m for a in AA for b in AA)}
    aax3 = {k: m for k, m in aax3.items() if all((a, b) in m for a in AA for b in AA)}

    with open(args.annotated_table, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if [int(r["row_id"]) for r in rows] != list(range(len(rows))):
        raise ValueError("annotated table is not in SheafLapNet row order")

    structures: dict[str, dict[int, dict]] = {}
    metadata: dict[str, dict] = {}
    groups: dict[str, list] = {g: [] for g in ("aaindex1", "aaindex2", "aaindex3", "ph", "crystal", "spatial")}
    for row in rows:
        key = f"{row['pdb']}_{row['chain']}"
        wt, mt, site = row["wt_aa"], row["mt_aa"], int(row["model_index"])
        if key not in structures:
            structures[key] = residue_atoms(Path(args.pdb_dir) / f"{key}.pdb")
            metadata[key] = header_metadata(Path(args.raw_dir) / f"{row['pdb']}.pdb")
        residues = structures[key]
        if residues[site]["aa"] != wt:
            raise ValueError(f"WT mismatch for row {row['row_id']}")

        groups["aaindex1"].append([aax1[k][mt] - aax1[k][wt] for k in aax1])
        groups["aaindex2"].append([aax2[k][(wt, mt)] for k in aax2])

        def anchor(res: dict) -> np.ndarray:
            return res["atoms"].get("CB", res["atoms"].get("CA"))

        site_anchor = anchor(residues[site])
        contacts = [r["aa"] for j, r in residues.items()
                    if abs(j - site) > 1 and anchor(r) is not None and np.linalg.norm(anchor(r) - site_anchor) <= CONTACT_CUTOFF]
        groups["aaindex3"].append([sum(m[(mt, aa)] - m[(wt, aa)] for aa in contacts) for m in aax3.values()])

        groups["ph"].append([float(row["ph"])])
        meta = metadata[key]
        groups["crystal"].append([meta["resolution"], meta["temperature"], meta["cryst_ph"], meta["xray"]])

        site_atoms = np.stack(list(residues[site]["atoms"].values()))
        near = []
        for j, r in residues.items():
            if abs(j - site) < SPATIAL_MIN_SEQ_SEP or not r["atoms"]:
                continue
            d = np.min(np.linalg.norm(np.stack(list(r["atoms"].values()))[:, None] - site_atoms[None], axis=-1))
            if d <= SPATIAL_CUTOFF:
                near.append((d, r["aa"]))
        labels = [aa for _, aa in sorted(near)[:SPATIAL_N]]
        groups["spatial"].append(sum((one_hot(AA.index(aa), 21) for aa in labels), [])
                                 + sum((one_hot(20, 21) for _ in range(SPATIAL_N - len(labels))), []))

    # crystal metadata: impute missing values with the median and add missing indicators
    crystal = np.array(groups["crystal"], dtype=object)
    columns = []
    for c in range(3):
        values = np.array([np.nan if v is None else v for v in crystal[:, c]], dtype=float)
        missing = np.isnan(values)
        # the median of the structures that have the value; 0 when none has it (e.g. predicted models only)
        fill = np.nanmedian(values) if (~missing).any() else 0.0
        columns += [np.where(missing, fill, values), missing.astype(float)]
    groups["crystal"] = np.column_stack(columns + [crystal[:, 3].astype(float)]).tolist()

    summary = {}
    for name, values in groups.items():
        X = np.array(values, dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError(f"non-finite values in {name}")
        np.save(out_dir / f"X_{name}.npy", X)
        summary[name] = list(X.shape)
    summary["aaindex1_indices"] = len(aax1)
    summary["aaindex2_matrices"] = len(aax2)
    summary["aaindex3_matrices"] = len(aax3)
    summary["structures_missing_resolution"] = sum(m["resolution"] is None for m in metadata.values())
    summary["structures_missing_temperature"] = sum(m["temperature"] is None for m in metadata.values())
    summary["structures_missing_cryst_ph"] = sum(m["cryst_ph"] is None for m in metadata.values())
    (out_dir / "saambe_features_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
