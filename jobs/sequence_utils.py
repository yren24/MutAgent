"""Sequence helpers shared by the feature and clustering scripts."""
from __future__ import annotations


AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "C",
    "PYL": "K",
    "HYP": "P",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "CSO": "C",
    "CME": "C",
    "CSD": "C",
    "KCX": "K",
}


def global_align(reference: str, model: str) -> list[int | None]:
    """Map 0-based reference positions to 0-based model positions (match +3, mismatch -3, gap -2)."""
    n, m = len(reference), len(model)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0], trace[i][0] = -2 * i, "up"
    for j in range(1, m + 1):
        score[0][j], trace[0][j] = -2 * j, "left"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = score[i - 1][j - 1] + (3 if reference[i - 1] == model[j - 1] else -3)
            up, left = score[i - 1][j] - 2, score[i][j - 1] - 2
            best = max(diag, up, left)
            score[i][j] = best
            trace[i][j] = "diag" if best == diag else ("up" if best == up else "left")
    mapping: list[int | None] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and trace[i][j] == "diag":
            mapping[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif j == 0 or (i > 0 and trace[i][j] == "up"):
            i -= 1
        else:
            j -= 1
    return mapping


def clusters_from_hits(chains: list[str], identity: dict[tuple[str, str], float], threshold: float) -> dict[str, str]:
    """Connected components of the graph linking chains with identity >= threshold; labels C000, C001, ... ordered by first chain."""
    parent = {c: c for c in chains}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), v in identity.items():
        if v >= threshold:
            parent[find(a)] = find(b)
    roots: dict[str, str] = {}
    for c in chains:
        roots.setdefault(find(c), f"C{len(roots):03d}")
    return {c: roots[find(c)] for c in chains}
