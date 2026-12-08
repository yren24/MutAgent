#!/usr/bin/env bash
#SBATCH --job-name=gbt_eval
#SBATCH --output=logs/gbt_eval_%A_%a.out
#SBATCH --error=logs/gbt_eval_%A_%a.err
#SBATCH --partition=batch
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G

# Each array task runs one line of TASK_FILE: "cv5 <feature_set> <split> <repeat> [extra args]" or
# "external <feature_set> <test> - [extra args]"; the extra args (written by the agent: prepared data, metric,
# technique options) go to gbt_eval.py.
#   sbatch --array=1-40%50 --export=ALL,TASK_FILE=$PWD/validation_tasks.txt,OUT_DIR=$PWD/output/stability/validation run_gbt.slurm
set -euo pipefail

module load PyTorch/2.1.2-foss-2023a
module load scikit-learn/1.3.1-gfbf-2023a

TASK_FILE="${TASK_FILE:?set TASK_FILE}"
OUT_DIR="${OUT_DIR:-$PWD/output/gbt}"
read -r MODE FEATURE_SET ARG3 ARG4 REST <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASK_FILE")"

if [ "$MODE" = "cv5" ]; then
  python gbt_eval.py cv5 --feature-set "$FEATURE_SET" --split "$ARG3" --repeat "$ARG4" --out-dir "$OUT_DIR" --n-jobs 5 ${REST:-}
else
  python gbt_eval.py external --feature-set "$FEATURE_SET" --test "$ARG3" --out-dir "$OUT_DIR" --n-jobs 5 ${REST:-}
fi
