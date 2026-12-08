"""Data and feature checks. Each returns a list of findings (possibly empty) for the curation node.

The checks encode problems found by hand in S2648 / S669 (see the pitfall catalog in long-term memory):
residue numbering and wild-type mismatches, residues without backbone atoms, WT and MT inputs that
differ far from the mutation (WT PQR with AMBER, MT PQR with CHARMM), extreme feature values, protein
overlap between training and test sets, and exploding predictions.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from ..state import Finding


ROW_PROBLEMS = ("id_not_parsed", "not_a_substitution", "nonstandard_residue", "ph_not_a_number", "label_not_a_number", "label_not_in_classes")


def check_mapping(annotated_table: str | Path, dataset: str) -> list[Finding]:
    """Rows of an annotated mapping table (prepare) whose status is not 'mapped'."""
    with open(annotated_table, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    status = Counter(r["status"].split("_saw_")[0] for r in rows)
    findings: list[Finding] = []
    if status.get("wt_mismatch"):
        findings.append({"check": "mapping", "dataset": dataset, "severity": "block", "pitfall_id": "numbering",
                         "message": f"{status['wt_mismatch']} rows whose wild-type residue does not match the structure",
                         "evidence": {"status_counts": dict(status)}})
    absent = [r for r in rows if r["status"] in ("residue_not_in_crystal", "residue_not_in_structure")]
    if absent:
        missing = [f"{r['pdb']}_{r['chain']}:{r['wt_aa']}{r['author_resid']}{r['mt_aa']}" for r in absent]
        findings.append({"check": "mapping", "dataset": dataset, "severity": "warn", "pitfall_id": "missing_backbone",
                         "problem": "unmapped",
                         "message": f"{len(missing)} rows sit on residues absent from the processed structure",
                         "evidence": {"rows": missing[:20]}})
    by_spec = [r for r in rows if r["status"] == "excluded_by_spec"]
    if by_spec:
        findings.append({"check": "mapping", "dataset": dataset, "severity": "info",
                         "message": f"{len(by_spec)} rows left out by the dataset spec (reason in prepare_report.json)",
                         "evidence": {"rows": len(by_spec)}})
    unusable = [r for r in rows if r["status"] in ROW_PROBLEMS]
    if unusable:
        findings.append({"check": "mapping", "dataset": dataset, "severity": "warn", "problem": "row_status",
                         "message": f"{len(unusable)} input rows are not usable as given ("
                                    + ", ".join(f"{k}: {v}" for k, v in Counter(r["status"] for r in unusable).items()) + ")",
                         "evidence": {"rows": [f"row {r['row_id']} {r['pdb']}_{r['chain']}:{r['wt_aa']}{r['input_resid']}{r['mt_aa']} "
                                               f"label {r['label']} -> {r['status']}" for r in unusable[:20]]}})
    no_structure = sorted({f"{r['pdb']}_{r['chain']}" for r in rows if r["status"] == "structure_missing"})
    if no_structure:
        findings.append({"check": "mapping", "dataset": dataset, "severity": "block",
                         "message": f"no usable structure for {len(no_structure)} chains",
                         "evidence": {"chains": no_structure[:20]}})
    repaired = Counter(r["repair"] for r in rows if r.get("repair"))
    if repaired:
        findings.append({"check": "mapping", "dataset": dataset, "severity": "info", "pitfall_id": "numbering",
                         "message": f"{sum(repaired.values())} rows repaired and verified (renumbering, or a predicted model in place of "
                                    "an unusable structure; every row of the chain then matches)",
                         "evidence": {"repairs": dict(repaired)}})
    return findings


MAX_FAILED_FRACTION = 0.01   # same limit as the assembly step on the cluster (featurize.py)


def check_feature_matrix(matrix: str | Path, annotated_table: str | Path, family: str, dataset: str) -> list[Finding]:
    """An assembled feature matrix must have one row per annotated row and NaN rows only where a row is not mapped
    or (for at most MAX_FAILED_FRACTION of the mapped rows) where its computation failed; extreme values are
    reported as for the other blocks."""
    with open(annotated_table, encoding="utf-8") as handle:
        mapped = np.array([r["status"] == "mapped" for r in csv.DictReader(handle, delimiter="\t")])
    X = np.load(matrix, mmap_mode="r")
    where = f"{family} features"
    if X.shape[0] != len(mapped):
        return [{"check": "feature_matrix", "dataset": dataset, "severity": "block",
                 "message": f"{where}: {X.shape[0]} rows for {len(mapped)} annotated rows", "evidence": {"shape": list(X.shape)}}]
    X = np.asarray(X, dtype=np.float64)
    bad = np.where(mapped & ~np.isfinite(X).all(axis=1))[0]
    findings: list[Finding] = []
    if len(bad):
        # A few rows whose computation failed are tolerated (they are dropped wherever this family is used);
        # more than MAX_FAILED_FRACTION means the run itself went wrong.
        severity = "warn" if len(bad) <= MAX_FAILED_FRACTION * mapped.sum() else "block"
        findings.append({"check": "feature_matrix", "dataset": dataset, "severity": severity,
                         "message": f"{where}: {len(bad)} of {int(mapped.sum())} mapped rows contain NaN or inf"
                                    + (" (dropped wherever this family is used)" if severity == "warn" else ""),
                         "evidence": {"rows": bad[:20].tolist()}})
    filled = np.where(~mapped & np.isfinite(X).any(axis=1))[0]
    if len(filled):
        findings.append({"check": "feature_matrix", "dataset": dataset, "severity": "warn",
                         "message": f"{where}: {len(filled)} unmapped rows have values", "evidence": {"rows": filled[:20].tolist()}})
    findings += check_value_range(np.where(np.isfinite(X), X, 0.0)[mapped], family, dataset)
    return findings


def check_label_classes(annotated_table: str | Path, label: dict, dataset: str) -> list[Finding]:
    """A classification label must be one of the declared classes; the class counts are reported, and a class
    with almost no rows is flagged because balanced accuracy then rests on a handful of mutations."""
    if label.get("type") != "classification":
        return []
    classes = {float(c): name for c, name in label["classes"].items()}
    with open(annotated_table, encoding="utf-8") as handle:
        values = [r["label"] for r in csv.DictReader(handle, delimiter="\t") if r["label"] not in ("", None)]
    unknown = sorted({v for v in values if float(v) not in classes})
    if unknown:
        return [{"check": "label_classes", "dataset": dataset, "severity": "block",
                 "message": f"labels {unknown[:10]} are not among the declared classes {sorted(classes)}",
                 "evidence": {"rows": sum(float(v) not in classes for v in values)}}]
    counts = {classes[c]: sum(float(v) == c for v in values) for c in classes}
    findings: list[Finding] = [{"check": "label_classes", "dataset": dataset, "severity": "info",
                                "message": "class counts: " + ", ".join(f"{k} {n}" for k, n in counts.items()),
                                "evidence": counts}]
    rare = [k for k, n in counts.items() if n < max(20, 0.02 * len(values))]
    if rare:
        findings.append({"check": "label_classes", "dataset": dataset, "severity": "warn",
                         "message": f"classes with very few rows: {rare}", "evidence": counts})
    return findings


def check_label_convention(annotated_table: str | Path, label: dict, dataset: str) -> list[Finding]:
    """Stability data are mostly destabilizing; a majority of the other sign suggests a reversed convention."""
    if label.get("name") not in ("ddG", "dTm") or "sign" not in label:
        return []
    with open(annotated_table, encoding="utf-8") as handle:
        values = [float(r["label"]) for r in csv.DictReader(handle, delimiter="\t") if r["label"] not in ("", None)]
    if not values:
        return []
    destabilizing = np.mean([(v < 0) if label["sign"] == "negative_is_destabilizing" else (v > 0) for v in values])
    if destabilizing >= 0.5:
        return []
    return [{"check": "label_convention", "dataset": dataset, "severity": "block", "pitfall_id": "sign_convention",
             "message": f"only {destabilizing:.0%} of rows are destabilizing under the declared sign '{label['sign']}'; "
                        "the sign convention may be reversed",
             "evidence": {"rows": len(values), "mean_label": float(np.mean(values))}}]


def _read_pqr(path: str | Path) -> dict[tuple[str, str, str], tuple[np.ndarray, float]]:
    atoms = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("ATOM"):
            key = (line[21], line[22:27].strip(), line[12:16].strip())
            atoms[key] = (np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]), float(line[54:62]))
    return atoms


def check_far_atom_invariance(wt_pqr: str | Path, mt_pqr: str | Path, chain: str, resid: str, dataset: str,
                              radius: float = 10.0, tolerance: float = 0.01, max_share: float = 0.01) -> list[Finding]:
    """Heavy atoms farther than `radius` from the mutated residue must carry the same charge in WT and MT."""
    wt, mt = _read_pqr(wt_pqr), _read_pqr(mt_pqr)
    site = [pos for (c, r, _), (pos, _) in wt.items() if c == chain and r == str(resid)]
    if not site:
        return [{"check": "far_atom_invariance", "dataset": dataset, "severity": "warn",
                 "message": f"site {chain}{resid} not found in {Path(wt_pqr).name}", "evidence": {}}]
    center = np.mean(site, axis=0)
    far = [k for k in wt if k in mt and k[2][:1] in "CNOS" and np.linalg.norm(wt[k][0] - center) > radius]
    dq = np.array([abs(wt[k][1] - mt[k][1]) for k in far])
    share = float(np.mean(dq > tolerance)) if len(dq) else 0.0
    if share <= max_share:
        return []
    return [{"check": "far_atom_invariance", "dataset": dataset, "severity": "block", "pitfall_id": "force_field_mix",
             "message": f"{share:.0%} of heavy atoms >{radius:g} A from the site differ in charge between WT and MT "
                        f"(mean |dq| {dq.mean():.3f} e)",
             "evidence": {"wt_pqr": str(wt_pqr), "mt_pqr": str(mt_pqr), "far_atoms": len(far), "share": share}}]


def check_value_range(X: np.ndarray, block: str, dataset: str, limit: float = 1e8) -> list[Finding]:
    """Columns with huge magnitudes destabilize neural-network training (trees are unaffected)."""
    big = np.where(np.nanmax(np.abs(X), axis=0) > limit)[0]
    if len(big) == 0:
        return []
    return [{"check": "value_range", "dataset": dataset, "severity": "warn", "pitfall_id": "extreme_values",
             "message": f"{len(big)} columns of {block} exceed {limit:.0e} in magnitude (max {np.nanmax(np.abs(X)):.2e})",
             "evidence": {"columns": big[:50].tolist()}}]


def check_protein_overlap(train_rows: list[list[str]], test_rows: list[list[str]], y_train: np.ndarray,
                          y_test: np.ndarray, dataset: str) -> list[Finding]:
    """Share of test mutations whose protein is in training, and how far a per-protein mean alone gets.

    Uses test labels, so it runs inside the deterministic tool; only the aggregate number leaves it.
    """
    chain = lambda r: f"{r[0]}_{r[2]}"
    means: dict[str, list[float]] = {}
    for r, v in zip(train_rows, y_train):
        means.setdefault(chain(r), []).append(float(v))
    seen = np.array([chain(r) in means for r in test_rows])
    pred = np.array([np.mean(means.get(chain(r), [float(np.mean(y_train))])) for r in test_rows])
    baseline = float(np.corrcoef(pred, y_test)[0, 1]) if np.std(pred) > 0 else 0.0
    severity = "warn" if seen.mean() > 0.5 else "info"
    return [{"check": "protein_overlap", "dataset": dataset, "severity": severity, "pitfall_id": "seen_proteins",
             "message": f"{seen.mean():.0%} of test mutations come from training proteins; "
                        f"per-protein mean alone reaches Pearson {baseline:.3f}",
             "evidence": {"share_seen": float(seen.mean()), "protein_mean_pearson": baseline}}]


def check_prediction_sanity(pred: np.ndarray, y_train: np.ndarray, where: str, factor: float = 10.0) -> list[Finding]:
    """Predictions far outside the label range point at a pipeline bug (e.g. scaling blow-up)."""
    bound = factor * float(np.max(np.abs(y_train)))
    bad = int(np.sum(np.abs(pred) > bound))
    if bad == 0:
        return []
    return [{"check": "prediction_sanity", "dataset": where, "severity": "block", "pitfall_id": "scaler_blowup",
             "message": f"{bad} predictions exceed {bound:.1f} (max |pred| {np.max(np.abs(pred)):.3g})",
             "evidence": {"n_bad": bad}}]
