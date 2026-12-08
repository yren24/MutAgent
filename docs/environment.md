# Environment

The agent itself needs only `requirements.txt`. The feature, selection, and validation jobs run on a Slurm cluster and use the programs below, placed inside `jobs/` or found through environment variables.

| Location | Contents | Used for |
| --- | --- | --- |
| `jobs/lap_code/` | Feature code of [SheafLapNet](https://github.com/yren24/SheafLapNet) (its `code/` folder) | mutant structures, `auxphys2` |
| `jobs/bin_jackal/` | Jackal programs `profix` and `scap` (SheafLapNet, `bin/` folder) | mutant structures |
| `jobs/topology_code/` | Topological feature code (`construct_topology_feature`) | `ph`, `pl` |
| `jobs/envs/topo/` or `TOPO_ENV` | Python with Biopython, pdb2pqr, and propka3 | mutant structures, `ph`, `pl`, `auxphys2` |
| `SAMPDI_ENV` (default `~/envs/sampdi_feat`) | Python with mkdssp 4 and its libcifpp data | `strctx` |
| `jobs/third_party/sampdi3dv2/`, `jobs/third_party/aaindex/` | [SAMPDI-3Dv2](https://github.com/delphi001/sampdi3dv2) code and the AAindex files `aaindex1` to `aaindex3` | `strctx` |
| `ESM_ENV` (default `~/envs/esm`) | fair-esm 2.0.0 with PyTorch, created by `jobs/setup_esm.slurm` | `esm` |
| `jobs/saafec-stair/` | SAAFEC-STAIR code, ProteinMPNN weights, Foldseek, and SaProt 650M, set up by `jobs/setup_saafec_assets.sh` | `saafec` |
| `UNIREF50_DB`, `SWISSPROT_DB` | BLAST databases built by `jobs/build_uniref50.slurm` and `jobs/build_swissprot.slurm` | conservation profiles |
| MMseqs2 | Sequence-identity clusters (`jobs/prepared_clusters.py`) | data splits |

The job scripts load the environment modules of the cluster the study ran on, such as `PyTorch/2.1.2-foss-2023a`. On another cluster, replace the `module load` lines in `jobs/*.slurm`, and the same lines in `mutagent/tools/evaluation.py` and `mutagent/tools/technique_check.py`, with the local equivalents.
