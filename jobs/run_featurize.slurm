#!/usr/bin/env bash
#SBATCH --job-name=featurize
#SBATCH --output=logs/featurize_%A_%a.out
#SBATCH --error=logs/featurize_%A_%a.err
#SBATCH --partition=batch
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# One featurize.py stage for one family of one prepared dataset; compute stages run as arrays. Tool locations can be
# set with TOPO_ENV (Python with Biopython and pdb2pqr for the topology and physics code), SAMPDI_ENV (mkdssp and
# libcifpp) and ESM_ENV (fair-esm); see docs/environment.md.
#   sbatch --array=0-19 --export=ALL,FAMILY=folders,STAGE=compute,DATASET=S96,PREPARED=$PWD/output/prepared/S96,\
#          RAW_DIR=$PWD/raw/S96,WORK_DIR=$PWD/topo_work/S96,OUT_DIR=$PWD/output/features/S96 run_featurize.slurm
# (export the variables in the shell and pass --export=ALL when a value contains commas)
set -euo pipefail

FAMILY="${FAMILY:?}" STAGE="${STAGE:?}"
if [ "$FAMILY" = clusters ]; then   # identity clusters of every prepared dataset of the run, and exclusion lists
  module load MMseqs2/17-b804f-gompi-2024a scikit-learn/1.3.1-gfbf-2023a
  python prepared_clusters.py --prepared-root "${PREPARED_ROOT:?}" --datasets "${DATASETS:?}" --train "${TRAIN:-}" --out-root "${OUT_ROOT:?}"
  exit 0
fi
DATASET="${DATASET:?}" PREPARED="${PREPARED:?}" OUT_DIR="${OUT_DIR:?}"
COMMON=(--dataset "$DATASET" --prepared "$PREPARED" --out-dir "$OUT_DIR")
[ -n "${WORK_DIR:-}" ] && COMMON+=(--work-dir "$WORK_DIR")
[ -n "${RAW_DIR:-}" ] && COMMON+=(--raw-dir "$RAW_DIR")
mkdir -p "$OUT_DIR"

case "$FAMILY" in
  folders|lapfix|auxphys|auxphys2|topo|ph|pl|ca|fprc|eic)
    module load Biopython/1.80-foss-2023a
    "${TOPO_ENV:-envs/topo}/bin/python" featurize.py "$FAMILY" "$STAGE" "${COMMON[@]}" ;;
  pssmwt|pssmsp)
    module load BLAST+/2.16.0-gompi-2024a SciPy-bundle/2024.05-gfbf-2024a   # one toolchain for psiblast and numpy
    python featurize.py "$FAMILY" "$STAGE" "${COMMON[@]}" ${PSSM_DIR:+--pssm-dir "$PSSM_DIR"} ;;
  strctx)
    E="${SAMPDI_ENV:-$HOME/envs/sampdi_feat}"
    ARGS="--sampdi-repo third_party/sampdi3dv2 --mkdssp $E/bin/mkdssp --libcifpp-data $E/share/libcifpp --aaindex-dir third_party/aaindex"
    ARGS+=" --sampdi-repo-python $E/bin/python --report inputs/alexov_families_report.json"
    "$E/bin/python" featurize.py strctx run "${COMMON[@]}" --alexov-args "$ARGS" ;;
  saafec)
    module load PyTorch/2.1.2-foss-2023b Transformers/4.44.0-gfbf-2023b Foldseek/10-941cd33
    python featurize.py saafec run "${COMMON[@]}" ;;
  esm)
    module load PyTorch/2.1.2-foss-2023a   # ESM_ENV adds fair-esm 2.0.0 on top (setup_esm.slurm)
    "${ESM_ENV:-$HOME/envs/esm}/bin/python" featurize.py esm "$STAGE" "${COMMON[@]}" ;;
  *) echo "unknown family $FAMILY" >&2; exit 2 ;;
esac
