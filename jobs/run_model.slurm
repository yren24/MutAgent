#!/usr/bin/env bash
#SBATCH --job-name=mutagent_model
#SBATCH --output=logs/mutagent_model_%j.out
#SBATCH --error=logs/mutagent_model_%j.err
#SBATCH --partition=batch
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G

# Final model (MODE=train) or predictions (MODE=predict) of train_predict.py on agent-prepared data.
#   MODE=train   PREPARED FEATURE_DIR DATASET MODEL_DIR FAMILIES [EXCLUDE] [CLASSES, e.g. -1,0,1] [DECISION=prior]
#   MODE=predict PREPARED FEATURE_DIR DATASET MODEL_DIR OUT
set -euo pipefail
module load scikit-learn/1.3.1-gfbf-2023a

COMMON=(--prepared "${PREPARED:?}" --feature-dir "${FEATURE_DIR:?}" --dataset "${DATASET:?}" --model-dir "${MODEL_DIR:?}")
if [ "${MODE:?}" = train ]; then
  python train_predict.py train "${COMMON[@]}" --families "${FAMILIES:?}" --exclude-chains "${EXCLUDE:-}" --n-jobs 10 \
    ${CLASSES:+--classes="$CLASSES"} ${DECISION:+--decision "$DECISION"} ${ANTISYMMETRIC:+--antisymmetric}
else
  python train_predict.py predict "${COMMON[@]}" --out "${OUT:?}"
fi
