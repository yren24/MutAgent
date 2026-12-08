#!/usr/bin/env bash
#SBATCH --job-name=saafec_cache
#SBATCH --output=logs/saafec_cache_%j.out
#SBATCH --error=logs/saafec_cache_%j.err
#SBATCH --partition=batch
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G

# SaProt structure-aware embeddings and ProteinMPNN logits for every mutation of MUTATION_TABLE (the SAAFEC-STAIR
# cache scripts), then one feature batch for export_saafec_mutation_features.py. featurize.py (family saafec) runs
# it with bash inside its own job; setup_saafec_assets.sh installs the repository and models first.
set -euo pipefail

module load PyTorch/2.1.2-foss-2023b
module load Transformers/4.44.0-gfbf-2023b
module load Foldseek/10-941cd33

WORKDIR="$PWD"

SAAFEC_REPO="${SAAFEC_REPO:-$PWD/saafec-stair}"
MUTATION_TABLE="${MUTATION_TABLE:?set MUTATION_TABLE}"
PDB_DIR="${PDB_DIR:?set PDB_DIR}"
OUT_ROOT="${OUT_ROOT:?set OUT_ROOT}"

SAPROT_MODEL_DIR="${SAPROT_MODEL_DIR:-$SAAFEC_REPO/assets/external/models/SaProt_650M_PDB}"
FOLDSEEK_BIN="${FOLDSEEK_BIN:-$(command -v foldseek)}"
PROTEINMPNN_CHECKPOINT="${PROTEINMPNN_CHECKPOINT:-$SAAFEC_REPO/assets/external/models/proteinmpnn/v_48_020.pt}"
PROTEINMPNN_SOURCE="${PROTEINMPNN_SOURCE:-$SAAFEC_REPO/assets/external/source/ThermoMPNN/protein_mpnn_utils.py}"
FEATURE_TENSOR="${FEATURE_TENSOR:-$OUT_ROOT/saafec_feature_batch.pt}"
FEATURE_SUMMARY="${FEATURE_SUMMARY:-$OUT_ROOT/saafec_feature_batch.summary.json}"

CACHE_DEVICE=cpu
TABLE_SHEET="${TABLE_SHEET:-text_input}"

mkdir -p logs "$OUT_ROOT"

cd "$SAAFEC_REPO"

python scripts/inference/validate_pdb_inputs.py --pdb-dir "$PDB_DIR"

python scripts/cache/generate_saprot_structure_aware_cache.py \
  --dataset-csv "$MUTATION_TABLE" \
  --pdb-dir "$PDB_DIR" \
  --output-dir "$OUT_ROOT/saprot_embeddings" \
  --saprot-model-dir "$SAPROT_MODEL_DIR" \
  --foldseek-bin "$FOLDSEEK_BIN" \
  --model-name SaProt \
  --table-sheet "$TABLE_SHEET" \
  --device "$CACHE_DEVICE"

python scripts/cache/generate_proteinmpnn_logits_cache.py \
  --dataset-csv "$MUTATION_TABLE" \
  --pdb-dir "$PDB_DIR" \
  --output-dir "$OUT_ROOT/proteinmpnn_logits" \
  --reference-cache-dir "$OUT_ROOT/saprot_embeddings/by_protein" \
  --proteinmpnn-checkpoint "$PROTEINMPNN_CHECKPOINT" \
  --proteinmpnn-source "$PROTEINMPNN_SOURCE" \
  --table-sheet "$TABLE_SHEET" \
  --device "$CACHE_DEVICE"

python "$WORKDIR/export_saafec_feature_tensor.py" \
  --saafec-repo "$SAAFEC_REPO" \
  --mutation-table "$MUTATION_TABLE" \
  --saprot-cache-dir "$OUT_ROOT/saprot_embeddings/by_protein" \
  --proteinmpnn-cache-dir "$OUT_ROOT/proteinmpnn_logits" \
  --output-pt "$FEATURE_TENSOR" \
  --summary-json "$FEATURE_SUMMARY"

echo "SAAFEC-STAIR feature cache complete:"
echo "  SaProt:      $OUT_ROOT/saprot_embeddings/by_protein"
echo "  ProteinMPNN: $OUT_ROOT/proteinmpnn_logits/by_protein"
echo "  Feature PT:  $FEATURE_TENSOR"
echo "  Summary:     $FEATURE_SUMMARY"
