#!/usr/bin/env bash
#SBATCH --job-name=setup_esm
#SBATCH --output=logs/setup_esm_%j.out
#SBATCH --error=logs/setup_esm_%j.err
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

# One-time setup: ESM-2 650M weights from Meta's public mirror into the torch hub
# cache, then a load-and-embed test with fair-esm 2.0.0 (installed beforehand in ~/envs/esm, see below;
# run_featurize.slurm reads ESM_ENV, default ~/envs/esm).
#   module load PyTorch/2.1.2-foss-2023a && python -m venv --system-site-packages ~/envs/esm && ~/envs/esm/bin/pip install fair-esm==2.0.0
set -euo pipefail
module load PyTorch/2.1.2-foss-2023a

HUB="$HOME/.cache/torch/hub/checkpoints"
mkdir -p "$HUB"
BASE=https://dl.fbaipublicfiles.com/fair-esm
for f in models/esm2_t33_650M_UR50D.pt regression/esm2_t33_650M_UR50D-contact-regression.pt; do
  name=$(basename "$f")
  if [ ! -s "$HUB/$name" ]; then
    wget -q -O "$HUB/$name.part" "$BASE/$f"
    mv "$HUB/$name.part" "$HUB/$name"
  fi
  ls -l "$HUB/$name"
done

~/envs/esm/bin/python - <<'PY'
import esm, torch
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval()
_, _, tokens = alphabet.get_batch_converter()([("t", "MKTAYIAKQRQISFVKSHFSRQ")])
with torch.no_grad():
    rep = model(tokens, repr_layers=[33])["representations"][33]
print("esm2_t33_650M_UR50D loaded; layer 33 shape", tuple(rep.shape), "parameters", sum(p.numel() for p in model.parameters()))
PY
