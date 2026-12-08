"""Pairwise atom terms of CANet's PyProtein (lap_code/src/lib/Protein.cpp, atomwise_interaction), reimplemented.

For every atom PyProtein sums a van der Waals (VdW), a Coulomb (CLB) and five flexibility-rigidity (FRI) terms over
the other atoms, one column per partner element (C, N, O, S, H); protein.construct_feature_global then sums these rows
over atom groups (mutation site, nearby residues, whole protein x C, N, O, S, heavy). Two problems in the C++ code:

1. VdW. Line 109 computes ratio = (r_i + r_j)**2 / d; the intended ratio = (r_i + r_j) / d is commented out below
   it. With the squared radius sum every pair inside the 10 A cutoff is repulsive (ratio > 1 up to about 14 A), and
   covalently bonded pairs dominate: one C-C bond contributes about 1e11 and the site sums reach 1e13. Bonded pairs
   are also counted at all, which a Lennard-Jones term between atoms normally leaves out.
2. Reading. Protein::loadPQRFile splits the lines on whitespace. From residue 1000 on, the chain letter and the
   residue number run together ('A1000'); operator>> then takes the integer part of x as the residue number and the
   rest as x (27.132 -> 0.132, -4.670 -> 0.670), so those atoms sit at wrong coordinates in every pairwise term.

read_pqr_legacy + legacy=True reproduce the C++ results (checked against PyProtein's arrays atom by atom before any
value is replaced). The corrected terms read the fixed PDB columns, as protein.loadPQRFile does, and compute VdW with
ratio = (r_i + r_j) / d over pairs that are neither bonded (1-2) nor bonded to a common atom (1-3). Bonds are inferred
from distances and covalent radii within a residue, plus the peptide C-N bond to the next residue and S-S bridges.
CLB and FRI keep their form; they change only where the coordinates do.

construct_feature_global uses rows of heavy atoms only, and partner columns C, N, O, S for VdW and FRI (all five for
CLB). VdW is therefore computed over heavy atoms only and its H column stays 0.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

ELEMENT_INDEX = {"C": 0, "N": 1, "O": 2, "S": 3, "H": 4}   # Atom.cpp: by the first letter of the atom name
COVALENT_RADIUS = {"C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}   # A, Cordero et al. 2008 (C sp3)
BOND_TOLERANCE = 0.45   # A added to the sum of covalent radii, the usual distance rule for bonds
SHORT_CUTOFF, LONG_CUTOFF = 10.0, 40.0   # protein.setup_pairwise_interaction(sCut=10., lCut=40)
FRI_KERNELS = [("lorentz", 0.5, 5), ("lorentz", 1.0, 5), ("lorentz", 2.0, 5), ("exp", 1.0, 15), ("exp", 2.0, 15)]

# construct_feature_global of one structure: 162 global values + 17 residue properties; construct_feature_aux puts
# MT, then WT, then MT - WT.
BLOCK = 179
COLUMNS = {"fri": slice(42, 117), "vdw": slice(117, 132), "clb": slice(132, 162)}
ROW_GROUPS = [0, 1, 2, 3, 5]   # IndexList second index: C, N, O, S, heavy
HEAVY_COLUMNS = [0, 1, 2, 3]   # IndexArray[5]


@dataclass
class Atoms:
    xyz: np.ndarray
    radius: np.ndarray
    charge: np.ndarray
    itype: np.ndarray
    names: list[str]
    residues: list[tuple[str, str]] = field(default_factory=list)   # (chain, number + insertion code)


def _atoms(xyz, radius, charge, names, residues=None) -> Atoms:
    return Atoms(np.array(xyz, float).reshape(-1, 3), np.array(radius, float), np.array(charge, float),
                 np.array([ELEMENT_INDEX[n[0]] for n in names], int), names, residues or [])


# ------------------------------------------------------------------------------------------------------------ reading

_STRING = re.compile(r"\s*(\S+)")
_INT = re.compile(r"\s*([+-]?\d+)")
_DOUBLE = re.compile(r"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


def read_pqr_legacy(text: str) -> Atoms:
    """Atoms as Protein::loadPQRFile reads them: 'in >> field' for PQR number, name, residue, chain, residue number,
    x, y, z, charge, radius on ATOM / HETATM records (not WAT), 'in.ignore(255, newline)' after any other first word.
    An integer field takes the leading digits of a token and leaves the rest to the next field, as operator>> does."""
    pos, xyz, radius, charge, names = 0, [], [], [], []

    def take(pattern: re.Pattern) -> str | None:
        nonlocal pos
        m = pattern.match(text, pos)
        if m is None:
            return None
        pos = m.end()
        return m.group(1)

    while (word := take(_STRING)) is not None:
        if word in ("ATOM", "HETATM"):
            fields = [take(_INT), take(_STRING), take(_STRING), take(_STRING), take(_INT)]
            values = [take(_DOUBLE) for _ in range(5)]
            if None in fields or None in values:   # the stream fails and the C++ loop ends
                break
            if fields[2] != "WAT":
                xyz.append([float(v) for v in values[:3]])
                charge.append(float(values[3]))
                radius.append(float(values[4]))
                names.append(fields[1])
        else:
            end = text.find("\n", pos, pos + 255)
            pos = pos + 255 if end < 0 else end + 1
    return _atoms(xyz, radius, charge, names)


def read_pqr(text: str) -> Atoms:
    """Atoms from the fixed PDB columns of the ATOM records, as protein.loadPQRFile reads them (coordinates in columns
    31-54); charge and radius are the two fields after the coordinates."""
    xyz, radius, charge, names, residues = [], [], [], [], []
    for line in text.splitlines():
        if line[:4] == "ATOM":
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            q, r = line[54:].split()[:2]
            charge.append(float(q))
            radius.append(float(r))
            names.append(line[12:16].strip())
            residues.append((line[21], line[22:27]))
    return _atoms(xyz, radius, charge, names, residues)


# ------------------------------------------------------------------------------------------------------------ bonds

def covalent_bonds(atoms: Atoms) -> list[tuple[int, int]]:
    """Bonded heavy-atom pairs (atom indices): closer than the sum of covalent radii plus BOND_TOLERANCE, and in the
    same residue, or C of a residue with N of the next residue of its chain, or two SG atoms."""
    from scipy.spatial import cKDTree
    heavy = np.flatnonzero(atoms.itype < 4)
    if len(heavy) < 2:
        return []
    following, previous = {}, None
    for key in dict.fromkeys(atoms.residues[i] for i in heavy):   # residues in file order
        if previous is not None and previous[0] == key[0]:
            following[previous] = key
        previous = key
    reach = 2 * max(COVALENT_RADIUS.values()) + BOND_TOLERANCE
    bonds = []
    for a, b in cKDTree(atoms.xyz[heavy]).query_pairs(reach, output_type="ndarray"):
        i, j = int(heavy[a]), int(heavy[b])
        ni, nj = atoms.names[i], atoms.names[j]
        limit = COVALENT_RADIUS[ni[0]] + COVALENT_RADIUS[nj[0]] + BOND_TOLERANCE
        if np.linalg.norm(atoms.xyz[i] - atoms.xyz[j]) >= limit:
            continue
        ri, rj = atoms.residues[i], atoms.residues[j]
        if (ri == rj or (ni == "C" and nj == "N" and following.get(ri) == rj)
                or (nj == "C" and ni == "N" and following.get(rj) == ri) or ni == nj == "SG"):
            bonds.append((min(i, j), max(i, j)))
    return sorted(bonds)


def excluded_partners(atoms: Atoms, bonds: list[tuple[int, int]]) -> dict[int, set[int]]:
    """Per atom, the atoms bonded to it (1-2) or bonded to one of its bonded atoms (1-3)."""
    neighbours: dict[int, set[int]] = {}
    for i, j in bonds:
        neighbours.setdefault(i, set()).add(j)
        neighbours.setdefault(j, set()).add(i)
    excluded = {i: set(n) for i, n in neighbours.items()}
    for middle, ends in neighbours.items():
        for a in ends:
            excluded[a] |= ends - {a}
    return excluded


# ------------------------------------------------------------------------------------------------------------ sums

def vdw_sums(atoms: Atoms, legacy: bool, excluded: dict[int, set[int]] | None = None, cutoff: float = SHORT_CUTOFF,
             chunk: int = 128) -> np.ndarray:
    """Per atom and partner element, the sum of (r0/d)**12 - 2 (r0/d)**6 over heavy partners closer than the cutoff,
    with r0 = (r_i + r_j)**2 (legacy) or r_i + r_j; heavy-atom rows only, excluded pairs left out."""
    out = np.zeros((len(atoms.radius), 5))
    heavy = np.flatnonzero(atoms.itype < 4)
    position = {int(i): k for k, i in enumerate(heavy)}
    xyz, radius, itype = atoms.xyz[heavy], atoms.radius[heavy], atoms.itype[heavy]
    for start in range(0, len(heavy), chunk):
        rows = np.arange(start, min(start + chunk, len(heavy)))
        d = np.sqrt(((xyz[rows, None, :] - xyz[None, :, :]) ** 2).sum(axis=2))
        keep = d < cutoff
        keep[np.arange(len(rows)), rows] = False
        for k, r in enumerate(rows):
            gone = [position[j] for j in (excluded or {}).get(int(heavy[r]), ()) if j in position]
            keep[k, gone] = False
        r0 = radius[rows, None] + radius[None, :]
        ratio = np.where(keep, (r0 ** 2 if legacy else r0) / np.where(keep, d, 1.0), 0.0)
        r6 = ratio ** 6
        terms = np.where(keep, r6 * r6 - 2.0 * r6, 0.0)
        for t in HEAVY_COLUMNS:
            out[heavy[rows], t] = terms[:, itype == t].sum(axis=1)
    return out


def clb_fri_sums(atoms: Atoms, cutoff: float = LONG_CUTOFF, chunk: int = 64) -> tuple[np.ndarray, list[np.ndarray]]:
    """Coulomb q_i q_j / d and the five FRI kernels of d / (r_i + r_j), per heavy atom and partner element, over all
    partners closer than the long cutoff (atomwise_interaction without VdW)."""
    n = len(atoms.radius)
    clb, fri = np.zeros((n, 5)), [np.zeros((n, 5)) for _ in FRI_KERNELS]
    heavy = np.flatnonzero(atoms.itype < 4)
    for start in range(0, len(heavy), chunk):
        rows = heavy[start:start + chunk]
        d = np.sqrt(((atoms.xyz[rows, None, :] - atoms.xyz[None, :, :]) ** 2).sum(axis=2))
        keep = d < cutoff
        keep[np.arange(len(rows)), rows] = False
        dd = np.where(keep, d, 1.0)
        terms = [np.where(keep, atoms.charge[rows, None] * atoms.charge[None, :] / dd, 0.0)]
        with np.errstate(divide="ignore", over="ignore"):
            scaled = dd / (atoms.radius[rows, None] + atoms.radius[None, :])
            for kind, tau, nu in FRI_KERNELS:
                value = 1.0 / (1.0 + (scaled / tau) ** nu) if kind == "lorentz" else np.exp(-(scaled / tau) ** nu)
                terms.append(np.where(keep, value, 0.0))
        for t in range(5):
            columns = atoms.itype == t
            for target, term in zip([clb] + fri, terms):
                target[rows, t] = term[:, columns].sum(axis=1)
    return clb, fri


# ------------------------------------------------------------------------------------------------------------ features

def group_vdw(vdw: np.ndarray, index_list) -> list[float]:
    """The 15 VdW values of construct_feature_global."""
    return [float(np.sum(vdw[index_list[i][j], :][:, HEAVY_COLUMNS])) for i in range(3) for j in ROW_GROUPS]


def group_fri(fri: list[np.ndarray], index_list) -> list[float]:
    """The 75 FRI values of construct_feature_global (FRI1 ... FRI5, each over the 15 groups)."""
    return [float(np.sum(f[index_list[i][j], :][:, HEAVY_COLUMNS])) for f in fri for i in range(3) for j in ROW_GROUPS]


def group_clb(clb: np.ndarray, index_list) -> list[float]:
    """The 30 Coulomb values of construct_feature_global (sum and sum of absolute values per group)."""
    out = []
    for i in range(3):
        for j in ROW_GROUPS:
            rows = clb[index_list[i][j]]
            out += [float(np.sum(rows)), float(np.sum(np.abs(rows)))]
    return out


def corrected_columns(pqr_text: str, cpp_vdw: np.ndarray, index_list, feature_glb: list[float],
                      rtol: float = 1e-7) -> dict[str, list[float]]:
    """Corrected group sums of one structure (protein object of CANet): VdW always; FRI and CLB too when the C++
    reader put atoms at wrong coordinates. First checks that the reimplementation sees the same atoms: the legacy
    VdW must match PyProtein's array on every heavy atom, and its group sums must be the stored VdW columns."""
    legacy, atoms = read_pqr_legacy(pqr_text), read_pqr(pqr_text)
    if not len(legacy.radius) == len(atoms.radius) == len(cpp_vdw):
        raise ValueError(f"atom counts differ: C++ reader {len(legacy.radius)}, columns {len(atoms.radius)}, "
                         f"PyProtein {len(cpp_vdw)}")
    heavy = atoms.itype < 4
    mine = vdw_sums(legacy, legacy=True)
    if not np.allclose(mine[heavy][:, HEAVY_COLUMNS], cpp_vdw[heavy][:, HEAVY_COLUMNS], rtol=rtol, atol=1e-6):
        worst = np.max(np.abs(mine[heavy][:, HEAVY_COLUMNS] - cpp_vdw[heavy][:, HEAVY_COLUMNS]))
        raise ValueError(f"legacy VdW does not reproduce PyProtein (largest difference {worst:.3g})")
    if not np.allclose(group_vdw(cpp_vdw, index_list), feature_glb[COLUMNS["vdw"]], rtol=rtol):
        raise ValueError("VdW group sums are not at the expected feature columns")
    out = {"vdw": group_vdw(vdw_sums(atoms, legacy=False, excluded=excluded_partners(atoms, covalent_bonds(atoms))),
                               index_list)}
    if np.abs(legacy.xyz - atoms.xyz).max() > 1e-3:
        clb, fri = clb_fri_sums(atoms)
        out["fri"], out["clb"] = group_fri(fri, index_list), group_clb(clb, index_list)
    return out


def splice(feature: np.ndarray, replaced: dict[str, dict[str, list[float]]]) -> np.ndarray:
    """The auxphys vector with corrected columns: replaced["MT"] / ["WT"] (term -> values) go into the MT and WT
    blocks, and the MT - WT block is recomputed for the same columns."""
    out = np.array(feature, float)
    for kind, base in (("MT", 0), ("WT", BLOCK)):
        for term, values in replaced[kind].items():
            cols = COLUMNS[term]
            out[base + cols.start:base + cols.stop] = values
    for term in set(replaced["MT"]) | set(replaced["WT"]):
        cols = COLUMNS[term]
        out[2 * BLOCK + cols.start:2 * BLOCK + cols.stop] = out[cols] - out[BLOCK + cols.start:BLOCK + cols.stop]
    return out
