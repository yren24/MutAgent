#!/usr/bin/env python3
"""Export the SAAFEC-STAIR feature batch of a mutation table after cache generation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saafec-repo", required=True)
    parser.add_argument("--mutation-table", required=True)
    parser.add_argument("--saprot-cache-dir", required=True)
    parser.add_argument("--proteinmpnn-cache-dir", required=True)
    parser.add_argument("--output-pt", required=True)
    parser.add_argument("--summary-json", required=True)
    return parser.parse_args()


def serializable_resolution(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): serializable_resolution(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serializable_resolution(v) for v in value]
    if isinstance(value, tuple):
        return [serializable_resolution(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def main() -> None:
    args = parse_args()
    repo = Path(args.saafec_repo).expanduser().resolve()
    scripts = repo / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))

    from core.saprot_proteinmpnn_dataset import (  # noqa: WPS433
        SaProtProteinMPNNDataset,
        saprot_proteinmpnn_collate_fn,
    )

    dataset = SaProtProteinMPNNDataset(
        mutations_table=args.mutation_table,
        saprot_embeddings_dir=args.saprot_cache_dir,
        proteinmpnn_cache_dir=args.proteinmpnn_cache_dir,
    )
    samples = [dataset[idx] for idx in range(len(dataset))]
    batch = saprot_proteinmpnn_collate_fn(samples)

    output_pt = Path(args.output_pt).expanduser().resolve()
    summary_json = Path(args.summary_json).expanduser().resolve()
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    torch.save(batch, output_pt)
    resolved = batch["mutation_resolutions"]
    summary = {
        "output_pt": str(output_pt),
        "mutation_table": str(Path(args.mutation_table).expanduser().resolve()),
        "n_proteins": len(batch["names"]),
        "names": batch["names"],
        "lengths": batch["lengths"],
        "saprot_embeddings_shape": list(batch["saprot_embeddings"].shape),
        "proteinmpnn_logits_shape": list(batch["proteinmpnn_logits"].shape),
        "proteinmpnn_masks_shape": list(batch["proteinmpnn_masks"].shape),
        "ca_coordinates_shape": list(batch["ca_coordinates"].shape),
        "mutation_masks_shape": list(batch["mutation_masks"].shape),
        "requested_mutation_channels": int(batch["mutation_masks"].sum().item()),
        "mutation_resolutions": serializable_resolution(resolved),
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote feature tensor batch: {output_pt}")
    print(f"Wrote summary: {summary_json}")
    print(json.dumps({k: summary[k] for k in [
        "n_proteins",
        "saprot_embeddings_shape",
        "proteinmpnn_logits_shape",
        "mutation_masks_shape",
        "requested_mutation_channels",
    ]}, indent=2))


if __name__ == "__main__":
    main()
