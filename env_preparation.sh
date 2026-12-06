#!/usr/bin/env bash
# Prepare everything SALD needs inside this folder:
#   .venv/    Python 3.12 virtual environment (torch + requirements.txt)
#   models/   diffusers checkpoints at the revisions used for this release
#   data/     the Flickr30k-1k demo dataset (optional, DEMO_DATA=1)
#
#   bash env_preparation.sh                                   # environment + all 8 checkpoint repos (~120 GB)
#   SKIP_MODELS=1 bash env_preparation.sh                     # environment only (models stream from the Hub)
#   MODELS="sana_0.6b_512 pixart_sigma_512" bash env_preparation.sh   # only the repos these presets need
#   DEMO_DATA=1 bash env_preparation.sh                       # also build data/flickr1k for a quick test
#   PYTHON=/path/to/python3.12 bash env_preparation.sh        # interpreter used to create .venv
#   TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash env_preparation.sh
#
# Uses uv when it is on PATH (fast), else $PYTHON -m venv + pip.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV=${VENV:-$HERE/.venv}
MODELS_DIR=${MODELS_DIR:-$HERE/models}
PYTHON=${PYTHON:-python3.12}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

# preset -> Hub repositories it needs (sald/models/__init__.py pins their revisions)
declare -A PRESET_REPOS=(
  [sana_0.6b_512]="Efficient-Large-Model/Sana_600M_512px_diffusers"
  [sana_1.6b_512]="Efficient-Large-Model/Sana_1600M_512px_diffusers"
  [sana_0.6b_1024]="Efficient-Large-Model/Sana_600M_1024px_diffusers"
  [sana_1.6b_1024]="Efficient-Large-Model/Sana_1600M_1024px_diffusers"
  [pixart_sigma_512]="PixArt-alpha/PixArt-Sigma-XL-2-512-MS PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers"
  [pixart_sigma_1024]="PixArt-alpha/PixArt-Sigma-XL-2-1024-MS PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers"
  [flux2_klein_base_4b]="black-forest-labs/FLUX.2-klein-base-4B"
)
MODELS=${MODELS:-"${!PRESET_REPOS[*]}"}

echo "== 1/4 virtual environment: $VENV"
if command -v uv >/dev/null 2>&1; then
  [ -x "$VENV/bin/python" ] || uv venv --python "$PYTHON" --seed "$VENV"
  PIP=(uv pip install --python "$VENV/bin/python")
else
  if [ ! -x "$VENV/bin/python" ]; then
    command -v "$PYTHON" >/dev/null 2>&1 || { echo "No '$PYTHON' found; set PYTHON=/path/to/python3.12" >&2; exit 1; }
    "$PYTHON" -m venv "$VENV"
  fi
  "$VENV/bin/python" -m pip install --upgrade pip
  PIP=("$VENV/bin/python" -m pip install)
fi
"${PIP[@]}" torch==2.14.1 torchvision==0.29.1 --index-url "$TORCH_INDEX"
"${PIP[@]}" -r "$HERE/requirements.txt"

# Some images put a CUDA forward-compat libcuda (/usr/local/cuda/compat) on
# LD_LIBRARY_PATH; with a newer host driver CUDA then fails (cudaGetDeviceCount error 803).
# Drop it only when CUDA does not initialize with it.
if [[ "${LD_LIBRARY_PATH:-}" == *cuda/compat* ]] && \
   ! "$VENV/bin/python" -c "import torch; torch.cuda.init()" 2>/dev/null; then
  export LD_LIBRARY_PATH=$(tr ':' '\n' <<<"$LD_LIBRARY_PATH" | grep -v 'cuda/compat' | paste -sd: -)
fi

echo "== 2/4 models -> $MODELS_DIR"
if [ "${SKIP_MODELS:-0}" = "1" ]; then
  echo "skipped (SKIP_MODELS=1); checkpoints will be fetched from the Hub at their pinned revisions"
else
  declare -A WANT=()
  for preset in $MODELS; do
    [ -n "${PRESET_REPOS[$preset]:-}" ] || { echo "Unknown preset '$preset'" >&2; exit 1; }
    for repo in ${PRESET_REPOS[$preset]}; do WANT[$repo]=1; done
  done
  for repo in "${!WANT[@]}"; do
    name=${repo##*/}
    if [ -e "$MODELS_DIR/$name/model_index.json" ] || [ -d "$MODELS_DIR/$name/transformer" ]; then
      echo "$name already present"; continue
    fi
    rev=$("$VENV/bin/python" -c "import sys; sys.path.insert(0, '$HERE'); from sald.models import REVISIONS; print(REVISIONS['$repo'])")
    "$VENV/bin/hf" download "$repo" --revision "$rev" --local-dir "$MODELS_DIR/$name"
  done
fi

echo "== 3/4 demo data"
if [ "${DEMO_DATA:-0}" = "1" ]; then
  "$VENV/bin/python" "$HERE/data/prepare_flickr1k.py" --out "$HERE/data/flickr1k"
else
  echo "skipped (DEMO_DATA=1 builds data/flickr1k)"
fi

echo "== 4/4 versions"
"$VENV/bin/python" - <<'EOF'
import importlib
import torch
for m in ["torch", "diffusers", "transformers", "accelerate", "torchmetrics", "open_clip"]:
    print(f"{m:13s}", importlib.import_module(m).__version__)
print(f"{'cuda':13s}", torch.cuda.is_available(), torch.cuda.device_count(), "GPU(s)")
EOF
echo "Done. Train with: DATA=data/flickr1k bash run.sh   (see README for MODELS / METHODS / GPUS)"
