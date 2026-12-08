"""Candidate columns of the strctx family (and of the AAindex substitution scales computed with it).

strctx: DSSP accessibility, phi and psi at the wild-type site and the chain's secondary-structure composition
(SAMPDI-3Dv2, 9 columns), and AAindex3 contact potentials summed over the residues within 8 A of the site (SAAMBE,
43 columns). Which of these columns are kept is fixed by inputs/alexov_families_report.json, built once on S2648:
constant columns, near-copies inside the family and columns with |r| >= 0.95 to an existing physicochemical
descriptor were dropped (46 of 52 kept). Labels were not used. export_alexov_external.py applies the same columns to
every dataset.
"""
from __future__ import annotations

import numpy as np


def aaindex_candidates(a1: np.ndarray, a2: np.ndarray, sampdi: np.ndarray) -> tuple[np.ndarray, list[str]]:
    return (np.hstack([a1, a2, sampdi[:, [2]]]),
            [f"AAindex1 #{k}" for k in range(a1.shape[1])] + [f"AAindex2 #{k}" for k in range(a2.shape[1])] + ["net rotamer flexibility"])


def strctx_candidates(sampdi: np.ndarray, a3: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """SAMPDI numeric columns 3-11 (the same in its _full and _nopssm exports) and the AAindex3 contact sums."""
    return (np.hstack([sampdi[:, 3:12], a3]),
            ["DSSP accessibility", "DSSP phi", "DSSP psi"] + [f"SS composition {s}" for s in "HBEGTS"]
            + [f"AAindex3 contacts #{k}" for k in range(a3.shape[1])])
