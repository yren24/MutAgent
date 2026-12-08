#!/usr/bin/env bash
#SBATCH --job-name=select
#SBATCH --output=logs/select_%A_%a.out
#SBATCH --error=logs/select_%A_%a.err
#SBATCH --partition=batch
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=64G   # category-level tasks concatenate several families; mutagent/tools/jobs.py retries an
#                    out-of-memory task with twice the memory

# One array task = one outer fold of one repeat: task t -> repeat t / OUTER_K, fold t % OUTER_K. The agent submits it
# with FAMILIES, LEVEL, PREPARED, FEATURE_DIR, DATASET, SPLIT, CLUSTERS, COSTS, CRITERION and TAG; afterwards it runs
#   python select_features.py summarize ... --tag $TAG
# METRIC / CLASSES / DECISION / WEIGHT_CAP make it a classification run; TRAIN_ROWS keeps test rows out;
# ANTISYMMETRIC adds reverse mutations to every training part (see select_features.py); BOOT_GROUPS (random split)
# names the groups the gain intervals resample when protein chains will not do (a deep mutational scan is one chain)
set -euo pipefail

module load PyTorch/2.1.2-foss-2023a
module load scikit-learn/1.3.1-gfbf-2023a

OUTER_K="${OUTER_K:-5}"
REPEAT=$(( SLURM_ARRAY_TASK_ID / OUTER_K ))
FOLD=$(( SLURM_ARRAY_TASK_ID % OUTER_K ))

python select_features.py run --prepared "${PREPARED:?set PREPARED}" --feature-dir "${FEATURE_DIR:?set FEATURE_DIR}" \
  --dataset "${DATASET:?set DATASET}" \
  --families "${FAMILIES:?set FAMILIES}" \
  --level "${LEVEL:-family}" \
  --costs "${COSTS:-$PWD/mutagent/knowledge/costs.json}" \
  --evaluator "${EVALUATOR:-late}" \
  --learner "${LEARNER:-gbt}" \
  --criterion "${CRITERION:-ratio}" \
  --stop-rule "${STOP_RULE:-ci}" \
  --split "${SPLIT:-protein}" \
  ${CLUSTERS:+--clusters "$CLUSTERS"} \
  ${BOOT_GROUPS:+--boot-groups "$BOOT_GROUPS"} \
  --repeat "$REPEAT" --outer-fold "$FOLD" --outer-k "$OUTER_K" \
  --n-jobs 5 \
  --out-dir "$PWD/output/selection" \
  --tag "${TAG:-}" \
  --metric "${METRIC:-pearson}" ${CLASSES:+--classes="$CLASSES"} ${DECISION:+--decision "$DECISION"} --score-weight-cap "${WEIGHT_CAP:-0}" \
  ${TRAIN_ROWS:+--train-rows "$TRAIN_ROWS"} ${ANTISYMMETRIC:+--antisymmetric}
