"""Feature vectors of the reverse mutation (MT -> WT, ddG -> -ddG) from the forward vectors, per family.

Used for SheafLapNet's S669 protocol: the training set is augmented with the reverse of every mutation and the test
set is scored in both directions (forward, reverse, total, anti-symmetry). Families whose vector is [MT, WT, MT - WT]
invert exactly by swapping the first two blocks and negating the third; this reproduces the reverse rows of the
published SheafLapNet matrices (ESM, the charge sheaf Laplacian, the five topology invariants and the first 537 aux
columns, checked on all 669 S669 pairs). The other families:

  auxphys, auxphys2  the 537 global columns swapped as above; the 28 pKa columns as construct_feature_aux(MT, WT)
                     gives them (checked on the original aux: largest positive and negative shift trade places with
                     a sign change, site / C- / N-terminal pKa of WT and MT swap, net shifts change sign, absolute
                     ones stay); the DSSP code of MT, WT, MT - WT swapped. The 31 environment counts are kept: the
                     original reverse rows take them from the MT model, which is not stored here (approximation).
  pssmwt, pssmsp     log-odds and weighted percentages of MT and WT swapped, their differences negated; row sums,
                     information and gapless weight kept (the WT PSSM stands in for the mutant's).
  saafec             WT / MT one-hot swapped; ln p(wt) and ln p(mut) swapped and their difference negated; SaProt
                     embeddings and ProteinMPNN logits of the WT structure kept (approximation: the exact reverse
                     needs SaProt on the MT model).
  strctx             the WT-site structure columns (DSSP accessibility, phi, psi, chain SS composition) kept; the
                     AAindex3 contact sums, which are MT - WT differences, negated.
Every rule is an involution: inverting twice returns the forward vector.
"""
from __future__ import annotations

import numpy as np

SWAP3 = {"esm", "lapfix", "lap", "ph", "pl", "ca", "fprc", "eic"}
AUX_BLOCK, AUX_GLOBAL, AUX_PKA, AUX_ENV = 179, 537, 28, 31
# reverse pKa column j = sign * forward pKa column k: absmax, abssum, maxpos, maxneg, netchange, wild / mut / diff of
# the site, C terminus and N terminus, net shift of 7 residue types, absolute shift of 7 residue types
PKA_RULE = ([(0, 1), (1, 1), (3, -1), (2, -1), (4, -1), (6, 1), (5, 1), (7, -1), (9, 1), (8, 1), (10, -1), (12, 1),
             (11, 1), (13, -1)] + [(k, -1) for k in range(14, 21)] + [(k, 1) for k in range(21, 28)])
PSSM_ORDER = [1, 0, 2, 3, 5, 4, 6, 7, 8, 9]
PSSM_SIGN = np.array([1, 1, -1, 1, 1, 1, -1, 1, 1, 1], float)
SAAFEC = {"mpnn_sub": 3860, "wt_onehot": 3864, "mt_onehot": 3884, "dims": 3904}   # site, global, neighbor, mpnn first
STRCTX_STRUCTURE = 9


def swap3(X: np.ndarray, block: int) -> np.ndarray:
    return np.concatenate([X[:, block:2 * block], X[:, :block], -X[:, 2 * block:3 * block]], axis=1)


def invert(family: str, X: np.ndarray) -> np.ndarray:
    """Reverse-mutation features of one family (rows = mutations)."""
    X = np.asarray(X, dtype=np.float64)
    if family in SWAP3:
        if X.shape[1] % 3:
            raise ValueError(f"{family}: {X.shape[1]} columns are not three equal blocks")
        return swap3(X, X.shape[1] // 3)
    if family in ("auxphys", "auxphys2"):
        if X.shape[1] != AUX_GLOBAL + AUX_PKA + AUX_ENV + 3:
            raise ValueError(f"{family}: expected 599 columns, got {X.shape[1]}")
        pka = np.stack([s * X[:, AUX_GLOBAL + k] for k, s in PKA_RULE], axis=1)
        env = X[:, AUX_GLOBAL + AUX_PKA:AUX_GLOBAL + AUX_PKA + AUX_ENV]
        return np.concatenate([swap3(X[:, :AUX_GLOBAL], AUX_BLOCK), pka, env, swap3(X[:, -3:], 1)], axis=1)
    if family in ("pssmwt", "pssmsp"):
        return X[:, PSSM_ORDER] * PSSM_SIGN
    if family == "saafec":
        if X.shape[1] != SAAFEC["dims"]:
            raise ValueError(f"saafec: expected {SAAFEC['dims']} columns, got {X.shape[1]}")
        out, s, w, m = X.copy(), SAAFEC["mpnn_sub"], SAAFEC["wt_onehot"], SAAFEC["mt_onehot"]
        out[:, s], out[:, s + 1], out[:, s + 2] = X[:, s + 1], X[:, s], -X[:, s + 2]
        out[:, w:m], out[:, m:m + 20] = X[:, m:m + 20], X[:, w:m]
        return out
    if family == "strctx":
        out = X.copy()
        out[:, STRCTX_STRUCTURE:] = -X[:, STRCTX_STRUCTURE:]
        return out
    raise ValueError(f"no reverse rule for family {family}")
