# MutAgent

**A multi-agent system for automated feature selection in protein mutation-effect prediction**

## Overview

**MutAgent** is a multi-agent system that builds predictors of how single mutations change a protein. Starting from a table of mutations with measured effects, it checks the data, plans the study, computes candidate features, selects the combination of feature families that predicts best for its computational cost, and validates the final model on held-out data.

The work is divided among five agents, responsible for data curation, study planning, featurization, feature selection, and validation. They share a knowledge base of tasks, features, techniques, and known failure modes. The study protocol is fixed before any result is seen. A language model assists the curation, planning, and validation agents, whose decisions can be reviewed by a person; featurization and selection are deterministic.

The manuscript applies MutAgent to three tasks: folding stability (ΔΔG), melting temperature (ΔTm), and fitness from deep mutational scanning (12 ProteinGym assays). This repository contains the agent, its knowledge base, the cluster job scripts, and the final run configurations of these three tasks.

<p align="center">
  <img src="assets/mutagent_workflow.png" alt="MutAgent workflow" width="78%">
</p>

The seven feature families MutAgent selects from (panel C above):

| Code | Feature family | Category |
| --- | --- | --- |
| `esm` | ESM-2 embeddings | protein language models |
| `saafec` | SaProt and ProteinMPNN | protein language models |
| `ph` | Persistent homology | algebraic topology |
| `pl` | Persistent Laplacian | algebraic topology |
| `strctx` | Structural context | structure, physics and evolution |
| `auxphys2` | Electrostatics and van der Waals | structure, physics and evolution |
| `pssmsp` | Evolutionary conservation | structure, physics and evolution |

## Repository Structure

```text
MutAgent/
|-- assets/                # Workflow figure used by the README
|-- configs/
|   |-- datasets/          # Dataset specifications
|   `-- runs/              # Final run configurations of the three tasks
|-- data/                  # Data sources and expected layout
|-- docs/                  # External programs and cluster setup
|-- jobs/                  # Slurm job scripts for features, selection, and validation
|-- mutagent/              # The agent: workflow, knowledge base, protocols, and tools
|-- proteingym/            # Conversion of ProteinGym assays into tables
|-- run_agent.slurm        # Runs the agent as a Slurm job
|-- requirements.txt
|-- LICENSE
`-- README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/yren24/MutAgent.git
cd MutAgent
```

Create a Python environment (Python 3.10 or newer) and install the requirements:

```bash
python -m venv ~/envs/mutagent
source ~/envs/mutagent/bin/activate
pip install -r requirements.txt
```

MutAgent reaches its language model through the OpenAI API. Set your key before running:

```bash
export OPENAI_API_KEY=<your key>
```

The feature computations run as Slurm jobs and use several external programs, such as ESM-2, SaProt, ProteinMPNN, BLAST+, and DSSP. They are listed in `docs/environment.md`.

## Preparing the Data

The datasets are public and are not stored in this repository. `data/README.md` lists where to download them and where to place them.

## Running MutAgent

Run MutAgent from the repository root. A run goes from the data to a report:

```bash
python -m mutagent.cli run --config configs/runs/stability.json --thread stability
```

On a Slurm cluster, the same run can be submitted as a job:

```bash
mkdir -p logs
sbatch --export=ALL,CONFIG=configs/runs/stability.json,THREAD=stability run_agent.slurm
```

The final runs of the manuscript:

| Task | Training data | Test data | Configuration |
| --- | --- | --- | --- |
| Folding stability | S2648 | S669, S461, S96, S350 | `configs/runs/stability.json` |
| Melting temperature | S4346 | S571 | `configs/runs/melting_temperature.json` |
| Fitness | one ProteinGym assay per run | cross-validation within the assay | `configs/runs/fitness/<assay>.json` |

The twelve fitness runs can be submitted together:

```bash
for config in configs/runs/fitness/*.json; do
    sbatch --export=ALL,CONFIG=$config,THREAD=$(basename "$config" .json) run_agent.slurm
done
```

A run pauses only when it needs a person, for example when a data check fails, and prints what it needs. To see where a run stands, and to continue it with an answer:

```bash
python -m mutagent.cli show   --config configs/runs/stability.json --thread stability
python -m mutagent.cli resume --config configs/runs/stability.json --thread stability --answer '{"resolved": true}'
```

Each run writes its report, `report.md`, under `runs/`.

## Citation

If you use this repository, please cite the MutAgent manuscript:

```bibtex
@misc{ren2026mutagent,
  title  = {MutAgent: a multi-agent system for automated feature selection in protein mutation-effect prediction},
  author = {Ren, Yiming and Alexov, Emil},
  year   = {2026}
}
```
