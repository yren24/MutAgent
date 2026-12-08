#!/usr/bin/env python3
"""Sequence-identity groups for agent-prepared datasets.

Sequences are the processed chains of prepared/<dataset>/structures. One MMseqs2 all-vs-all search over the chains
of all datasets gives identity = identical residues / length of the shorter chain. Then:
  - within each dataset, chains linked at identity >= threshold form clusters (single linkage), written to
    features/<dataset>/<dataset>_clusters_id<NN>.tsv for the cluster split;
  - for the training dataset, every chain with identity >= threshold to a chain of another dataset is listed in
    features/<train>/exclude_for_<other>.txt, the training chains to leave out before testing on that dataset.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import subprocess
from pathlib import Path

from sequence_utils import clusters_from_hits

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", required=True, help="folder with one prepared/<dataset> folder per dataset")
    parser.add_argument("--datasets", required=True, help="comma-separated dataset names")
    parser.add_argument("--train", default="", help="training dataset: write its exclusion lists against the others")
    parser.add_argument("--out-root", required=True, help="features/ folder of the run")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--threads", type=int, default=2)
    return parser.parse_args()


def chain_sequence(pdb: Path) -> str:
    seq, seen = [], set()
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM") and line[22:27] not in seen:
            seen.add(line[22:27])
            seq.append(AA3.get(line[17:20], "X"))
    return "".join(seq)


def main() -> None:
    args = parse_args()
    root, out_root = Path(args.prepared_root), Path(args.out_root)
    names = args.datasets.split(",")
    chains, mutations = {}, {}
    for name in names:
        with open(root / name / "mutations_annotated.tsv", encoding="utf-8") as handle:
            counts = collections.Counter(f"{r['pdb']}_{r['chain']}" for r in csv.DictReader(handle, delimiter="\t"))
        for key, n in counts.items():
            path = root / name / "structures" / f"{key}.pdb"
            if path.exists():
                chains[(name, key)] = chain_sequence(path)
                mutations[(name, key)] = n
    # Scratch of this run alone. Runs of different datasets may share an output root -- the twelve deep mutational
    # scans do -- and they would otherwise overwrite one another's fasta, hit table and mmseqs tmp directory.
    work = out_root / "_clusters" / "+".join(sorted(names))
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "chains.fasta"
    fasta.write_text("".join(f">{n}|{k}\n{s}\n" for (n, k), s in chains.items()))
    m8 = work / "allvsall.m8"
    subprocess.run([args.mmseqs, "easy-search", str(fasta), str(fasta), str(m8), str(work / "tmp"), "--exhaustive-search", "1",
                    "-s", "7.5", "-e", "10", "--threads", str(args.threads), "--format-output", "query,target,qlen,tlen,alnlen,fident"],
                   check=True, capture_output=True)
    identity: dict[tuple[str, str], float] = {}
    for line in m8.read_text().splitlines():
        q, t, qlen, tlen, alnlen, fident = line.split("\t")
        if q != t:
            pair = tuple(sorted((q, t)))
            identity[pair] = max(identity.get(pair, 0.0), float(fident) * int(alnlen) / min(int(qlen), int(tlen)))

    tag = f"id{round(args.threshold * 100)}"
    summary = {"threshold": args.threshold, "datasets": {}}
    for name in names:
        keys = [k for (n, k) in chains if n == name]
        within = {(a.split("|")[1], b.split("|")[1]): v for (a, b), v in identity.items()
                  if a.startswith(f"{name}|") and b.startswith(f"{name}|")}
        label = clusters_from_hits(keys, within, args.threshold)
        (out_root / name).mkdir(parents=True, exist_ok=True)
        (out_root / name / f"{name}_clusters_{tag}.tsv").write_text(
            "chain\tcluster\tmutations\n" + "".join(f"{k}\t{label[k]}\t{mutations[(name, k)]}\n" for k in keys))
        summary["datasets"][name] = {"chains": len(keys), "clusters": len(set(label.values()))}
    if args.train:
        for other in (n for n in names if n != args.train):
            similar = set()
            for (a, b), v in identity.items():
                for x, y in ((a, b), (b, a)):
                    if x.startswith(f"{args.train}|") and y.startswith(f"{other}|") and v >= args.threshold:
                        similar.add(x.split("|")[1])
            similar |= {k for (n, k) in chains if n == args.train} & {k for (n, k) in chains if n == other}   # same chain
            (out_root / args.train / f"exclude_for_{other}.txt").write_text(",".join(sorted(similar)) + "\n")
            summary[f"exclude_{args.train}_for_{other}"] = {"chains": len(similar),
                                                            "mutations": sum(mutations[(args.train, k)] for k in similar)}
    (out_root / "_clusters" / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
