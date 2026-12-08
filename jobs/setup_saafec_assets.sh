#!/usr/bin/env bash
# One-time setup of the SAAFEC-STAIR code and model assets used by the saafec family: the repository, the
# ProteinMPNN weights and helper, a Foldseek link and the SaProt 650M (PDB) model. Run it inside jobs/.
set -euo pipefail

SAAFEC_REPO="${SAAFEC_REPO:-$PWD/saafec-stair}"
SAPROT_MODEL_DIR="${SAPROT_MODEL_DIR:-$SAAFEC_REPO/assets/external/models/SaProt_650M_PDB}"
PROTEINMPNN_CHECKPOINT="${PROTEINMPNN_CHECKPOINT:-$SAAFEC_REPO/assets/external/models/proteinmpnn/v_48_020.pt}"
PROTEINMPNN_SOURCE="${PROTEINMPNN_SOURCE:-$SAAFEC_REPO/assets/external/source/ThermoMPNN/protein_mpnn_utils.py}"
export SAPROT_MODEL_DIR

module load PyTorch/2.1.2-foss-2023b
module load Transformers/4.44.0-gfbf-2023b
module load Foldseek/10-941cd33

if [[ ! -d "$SAAFEC_REPO/.git" ]]; then
  git clone https://github.com/cosmicprawin-ux/saafec-stair.git "$SAAFEC_REPO"
fi

cd "$SAAFEC_REPO"
bash scripts/setup/prepare_asset_directories.sh

mkdir -p "$(dirname "$PROTEINMPNN_CHECKPOINT")" "$(dirname "$PROTEINMPNN_SOURCE")" assets/external/bin

if [[ ! -s "$PROTEINMPNN_CHECKPOINT" ]]; then
  curl -L --fail \
    https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/vanilla_model_weights/v_48_020.pt \
    -o "$PROTEINMPNN_CHECKPOINT"
fi

if [[ ! -s "$PROTEINMPNN_SOURCE" ]]; then
  curl -L --fail \
    https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/13569795daa7689b6a6df0279b383e08c6212e79/protein_mpnn_utils.py \
    -o "$PROTEINMPNN_SOURCE"
fi

ln -sf "$(which foldseek)" assets/external/bin/foldseek

if [[ ! -s "$SAPROT_MODEL_DIR/config.json" || ! -s "$SAPROT_MODEL_DIR/pytorch_model.bin" ]]; then
  mkdir -p "$SAPROT_MODEL_DIR"
  python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
import os

target = Path(os.environ.get("SAPROT_MODEL_DIR", "assets/external/models/SaProt_650M_PDB")).expanduser().resolve()
target.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="westlake-repl/SaProt_650M_PDB",
    local_dir=str(target),
    allow_patterns=[
        "config.json",
        "pytorch_model.bin",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.txt",
    ],
)
print(target)
PY
fi

python scripts/tools/check_installation.py --mode single || {
  echo "check_installation.py reports missing prediction checkpoints; feature-cache generation can still run without the trained DDG heads." >&2
}
