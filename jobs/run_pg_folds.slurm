#!/usr/bin/env bash
#SBATCH --job-name=pg_folds
#SBATCH --output=logs/pg_folds_%A_%a.out
#SBATCH --error=logs/pg_folds_%A_%a.err
#SBATCH --partition=batch
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G

# Each array task runs one line of TASK_FILE: "<dataset> <scheme> <feature_set>", fitted on ProteinGym's own folds
# with pg_folds_eval.py (10 seeds per fold, in parallel). Submit it from jobs/: the prepared data and features are
# those of the fitness runs (RUNS), the fold tables those of proteingym/pg_to_table.py (TABLES).
#   sbatch --array=1-72%50 --export=ALL,TASK_FILE=$PWD/pg_folds_tasks.txt,OUT_DIR=$PWD/output/pg_folds run_pg_folds.slurm
set -euo pipefail

module load scikit-learn/1.3.1-gfbf-2023a

TASK_FILE="${TASK_FILE:?set TASK_FILE}"
OUT_DIR="${OUT_DIR:?set OUT_DIR}"
RUNS="${RUNS:-$PWD/output/fitness}"
TABLES="${TABLES:-$PWD/../data/external/ProteinGym/tables}"
read -r DATASET SCHEME FEATURE_SET <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASK_FILE")"
mkdir -p "$OUT_DIR"

python pg_folds_eval.py fit --prepared "$RUNS/prepared/$DATASET" --feature-dir "$RUNS/features/$DATASET" \
  --dataset "$DATASET" --fold-table "$TABLES/$DATASET.csv" --scheme "$SCHEME" --feature-set "$FEATURE_SET" \
  --out-dir "$OUT_DIR" --n-jobs 10 ${EXTRA:-}
