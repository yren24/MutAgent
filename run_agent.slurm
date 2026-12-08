#!/usr/bin/env bash
#SBATCH --job-name=mutagent
#SBATCH --output=logs/mutagent_%j.out
#SBATCH --error=logs/mutagent_%j.err
#SBATCH --partition=batch
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

# The agent itself as a small, long Slurm job on the cluster (executor mode "slurm"): it submits the feature, selection
# and validation jobs, waits for them, and stops only where a person is needed. Submitting it again continues the
# thread from its checkpoint.
#   sbatch --export=ALL,CONFIG=configs/runs/stability.json,THREAD=stability run_agent.slurm   (REVIEW=1: stop for approval)
# The language-model key is read from OPENAI_API_KEY or from ~/.config/mutagent/openai-api-key (chmod 600).
# MUTAGENT_ENV names the Python environment of the agent (requirements.txt).
set -euo pipefail
mkdir -p logs
source "${MUTAGENT_ENV:-$HOME/envs/mutagent}/bin/activate"
python -m mutagent.cli run --config "${CONFIG:?set CONFIG}" --thread "${THREAD:?set THREAD}" \
  --poll-minutes "${POLL_MINUTES:-5}" ${REVIEW:+--review}
