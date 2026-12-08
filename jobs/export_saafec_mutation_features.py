#!/usr/bin/env python3
"""Export one fixed-length SAAFEC-STAIR feature vector per mutation row of an annotated table.

The vector mirrors the inputs of the SAAFEC-STAIR mutation-aware head, but uses the frozen
features directly (no trained fusion layer):
  site      SaProt embedding at the mutated residue                      (1280)
  global    mean SaProt embedding over the chain                          (1280)
  neighbor  SaProt embeddings of residues within 10 A of the site, weighted
            by exp(-d / 4 A), top 16 weights, excluding the site itself   (1280)
  mpnn      ProteinMPNN logits at the site                                (20)
  mpnn_sub  ln p(wt), ln p(mut), ln p(mut) - ln p(wt), entropy           (4)
  wt_onehot, mt_onehot                                                    (20 + 20)
Rows follow the annotated table (row_id).

A protein the SaProt step could not process (SaProt reads at most 1,024 residues)
has no entry in the batch: its rows become NaN rows listed in <output>_missing.txt, as long as they are at most
--max-missing-fraction of the mapped rows (the limit of featurize.py's assembly); more stops the export.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


AA = "ACDEFGHIKLMNPQRSTVWY"
NEIGHBOR_CUTOFF = 10.0
NEIGHBOR_SCALE = 4.0
NEIGHBOR_TOP_K = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, help="feature batch written by run_saafec_cache.slurm")
    parser.add_argument("--annotated-table", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-unmapped", action="store_true",
                        help="write NaN rows for annotated rows whose status is not 'mapped' (e.g. 2 S669 rows)")
    parser.add_argument("--max-missing-fraction", type=float, default=0.01,
                        help="mapped rows whose protein is missing from the batch, tolerated as NaN rows")
    return parser.parse_args()


def neighbor_mean(embeddings: torch.Tensor, ca: torch.Tensor, site: int) -> torch.Tensor:
    distances = torch.linalg.norm(ca - ca[site], dim=-1)
    weights = torch.exp(-distances / NEIGHBOR_SCALE)
    weights[(distances > NEIGHBOR_CUTOFF) | ~torch.isfinite(distances)] = 0.0
    weights[site] = 0.0
    if NEIGHBOR_TOP_K < weights.numel():
        threshold = torch.topk(weights, NEIGHBOR_TOP_K).values[-1]
        weights[weights < threshold] = 0.0
    total = weights.sum()
    if total <= 0:
        return torch.zeros(embeddings.shape[1])
    return (weights[:, None] * embeddings).sum(0) / total


def main() -> None:
    args = parse_args()
    batch = torch.load(args.batch, map_location="cpu")
    index = {name: i for i, name in enumerate(batch["names"])}
    with open(args.annotated_table, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if [int(r["row_id"]) for r in rows] != list(range(len(rows))):
        raise ValueError("annotated table is not in SheafLapNet row order")

    width = 3 * 1280 + 20 + 4 + 20 + 20
    features, missing = [], []
    for row in rows:
        if row["status"] != "mapped":
            if not args.allow_unmapped:
                raise ValueError(f"row {row['row_id']} is not mapped ({row['status']})")
            features.append(np.full(width, np.nan, dtype=np.float32))
            continue
        key = f"{row['pdb']}_{row['chain']}"
        if key not in index:   # the SaProt step failed for this protein (e.g. longer than 1,024 residues)
            missing.append(row["row_id"])
            features.append(np.full(width, np.nan, dtype=np.float32))
            continue
        i = index[key]
        length = batch["lengths"][i]
        site = int(row["model_index"]) - 1
        wt, mt = row["wt_aa"], row["mt_aa"]
        if batch["sequences"][i][site] != wt:
            raise ValueError(f"WT mismatch for row {row['row_id']}")

        embeddings = batch["saprot_embeddings"][i, :length].float()
        ca = batch["ca_coordinates"][i, :length].float()
        logits = batch["proteinmpnn_logits"][i, site].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        mpnn_sub = torch.tensor([
            log_probs[AA.index(wt)],
            log_probs[AA.index(mt)],
            log_probs[AA.index(mt)] - log_probs[AA.index(wt)],
            -(probs * log_probs).sum(),
        ])
        wt_onehot = torch.zeros(20)
        wt_onehot[AA.index(wt)] = 1.0
        mt_onehot = torch.zeros(20)
        mt_onehot[AA.index(mt)] = 1.0
        features.append(torch.cat([
            embeddings[site],
            embeddings.mean(0),
            neighbor_mean(embeddings, ca, site),
            logits,
            mpnn_sub,
            wt_onehot,
            mt_onehot,
        ]).numpy())

    X = np.stack(features).astype(np.float32)
    mapped = np.array([row["status"] == "mapped" for row in rows])
    if len(missing) > args.max_missing_fraction * mapped.sum():
        proteins = sorted({f"{rows[int(r)]['pdb']}_{rows[int(r)]['chain']}" for r in missing})
        raise SystemExit(f"{len(missing)} of {int(mapped.sum())} mapped rows have no SaProt features (proteins {proteins})")
    computed = mapped.copy()
    computed[[int(r) for r in missing]] = False
    if not np.isfinite(X[computed]).all():
        raise ValueError("non-finite values in exported features")
    output = Path(args.output)
    np.save(output, X)
    listing = output.with_name(output.stem + "_missing.txt")
    if missing:
        listing.write_text("".join(f"{r}\n" for r in missing))
        print(f"WARNING: {len(missing)} mapped rows have no SaProt features and are NaN: {missing}")
    elif listing.exists():
        listing.unlink()
    blocks = {"site": 1280, "global": 1280, "neighbor": 1280, "mpnn": 20, "mpnn_sub": 4, "wt_onehot": 20, "mt_onehot": 20}
    output.with_suffix(".columns.json").write_text(json.dumps(blocks, indent=2), encoding="utf-8")
    print(f"Wrote {output}: {X.shape}; unmapped NaN rows: {int((~mapped).sum())}")


if __name__ == "__main__":
    main()
