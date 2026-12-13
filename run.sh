#!/usr/bin/env bash
# Train (and evaluate) every (model, method) combination sequentially.
#
#   DATA=data/flickr1k bash run.sh                                   # SALD, SANA 0.6B 512, all visible GPUs
#   DATA=data/flickr1k MODELS="sana_0.6b_512 pixart_sigma_512" METHODS="sft sald" bash run.sh
#   DATA=data/flickr1k GPUS=4,5,6,7 STEPS=2000 EVAL=0 bash run.sh
#   DATA=data/flickr1k bash run.sh --tau 0.1 --delta_max 100              # extra flags go to sald.train
#
# Results go to results/<dataset>/<model>/<method>/ (one directory per combination); an
# interrupted run resumes from its latest checkpoint, a finished one is skipped (FORCE=1 deletes it and retrains).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR=${ENV_DIR:-$HERE/.venv}          # created by env_preparation.sh
export SALD_MODELS_DIR=${SALD_MODELS_DIR:-$HERE/models}   # filled by env_preparation.sh (else the Hub is used)

# ---------------------------------------------------------------------------
# What to run. MODELS are presets (configs/<preset>.yaml); METHODS are `sald` and/or
# `sft` (Base SFT: standard uniform flow-matching / DDPM fine-tuning, the "Base SFT" rows of the paper).
#   sana_0.6b_512 sana_1.6b_512 sana_0.6b_1024 sana_1.6b_1024
#   pixart_sigma_512 pixart_sigma_1024 flux2_klein_base_4b
# ---------------------------------------------------------------------------
: "${DATA:?set DATA to a dataset directory (see data/README.md), e.g. DATA=data/flickr1k}"
MODELS=${MODELS:-"sana_0.6b_512"}
METHODS=${METHODS:-"sald"}

# ---------------------------------------------------------------------------
# Budget (paper: 10k steps, global batch 8). The global batch is fixed: it is split
# evenly over the GPUs and AGD normalizes its weights over all 8 samples, so the
# update does not depend on the number of GPUs (use 1, 2, 4 or 8).
# ---------------------------------------------------------------------------
STEPS=${STEPS:-10000}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
if [ -z "${GPUS:-}" ]; then
  N=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  [ "$N" -ge 8 ] && N=8; [ "$N" -ge 1 ] || { echo "no GPU found" >&2; exit 1; }
  GPUS=$(seq -s, 0 $((N - 1)))
fi
NPROC=$(tr ',' '\n' <<<"$GPUS" | wc -l)
(( GLOBAL_BATCH_SIZE % NPROC == 0 )) || { echo "GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE is not divisible by $NPROC GPUs" >&2; exit 1; }
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-2000}
VALIDATION_EVERY=${VALIDATION_EVERY:-0}     # >0 saves a sample grid every N steps

# ---------------------------------------------------------------------------
# Evaluation on <DATA>/caption_val.json after training: FID / CLIP / LPIPS with the
# paper's sampler settings (20 steps, guidance 5; FLUX.2 klein 50 / 4).
# ---------------------------------------------------------------------------
EVAL=${EVAL:-1}
EVAL_LIMIT=${EVAL_LIMIT:-}                  # evaluate only the first N validation pairs
EVAL_STEPS=${EVAL_STEPS:-}                  # override the number of sampling steps
BASE_PORT=${BASE_PORT:-29530}               # each combination gets its own port

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
[ -x "$ENV_DIR/bin/python" ] || { echo "No environment at $ENV_DIR; run: bash env_preparation.sh" >&2; exit 1; }
source "$ENV_DIR/bin/activate"
# Some images put a CUDA forward-compat libcuda (/usr/local/cuda/compat) on
# LD_LIBRARY_PATH; with a newer host driver it fails (cudaGetDeviceCount error 803).
# Drop it only when CUDA does not initialize with it.
if [[ "${LD_LIBRARY_PATH:-}" == *cuda/compat* ]] && ! python -c "import torch; torch.cuda.init()" 2>/dev/null; then
  export LD_LIBRARY_PATH=$(tr ':' '\n' <<<"$LD_LIBRARY_PATH" | grep -v 'cuda/compat' | paste -sd: -)
fi
export CUDA_VISIBLE_DEVICES=$GPUS
cd "$HERE"

# --- validate the requested combinations before launching anything ----------
[ -f "$DATA/caption_train.json" ] || { echo "$DATA/caption_train.json not found (see data/README.md)" >&2; exit 1; }
RUNS=()
for model in $MODELS; do
  [ -f "configs/$model.yaml" ] || { echo "Unknown model '$model' (no configs/$model.yaml)" >&2; exit 1; }
  for m in $METHODS; do
    case "$m" in
      sald|sft) RUNS+=("$model|$m") ;;
      *) echo "Unknown method '$m' (sald | sft)" >&2; exit 1 ;;
    esac
  done
done
DATASET=$(basename "$(cd "$DATA" && pwd)")
echo "dataset=$DATASET  GPUs=$GPUS ($NPROC x $((GLOBAL_BATCH_SIZE / NPROC)) = $GLOBAL_BATCH_SIZE)  steps=$STEPS  runs=${#RUNS[@]}"

i=0
for run in "${RUNS[@]}"; do
  IFS='|' read -r model name <<<"$run"
  OUT="results/$DATASET/$model/$name"
  PORT=$((BASE_PORT + i)); i=$((i + 1))
  CFG=(--config "configs/$model.yaml" --method "$name")
  echo "=================== $model / $name -> $OUT"

  if [ -d "$OUT/transformer" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "already trained (FORCE=1 to retrain)"
  else
    [ "${FORCE:-0}" = "1" ] && rm -rf "$OUT"     # FORCE=1 retrains from scratch
    RESUME=(); ls -d "$OUT"/checkpoint-* >/dev/null 2>&1 && RESUME=(--resume latest)
    accelerate launch --num_processes "$NPROC" --num_machines 1 --mixed_precision bf16 \
      --dynamo_backend no --main_process_port "$PORT" -m sald.train \
      "${CFG[@]}" --data_dir "$DATA" --output_dir "$OUT" \
      --max_train_steps "$STEPS" --global_batch_size "$GLOBAL_BATCH_SIZE" \
      --checkpoint_every "$CHECKPOINT_EVERY" --validation_every "$VALIDATION_EVERY" \
      "${RESUME[@]}" "$@"
  fi

  if [ "$EVAL" = "1" ] && [ -f "$DATA/caption_val.json" ]; then
    EARGS=(--run_dir "$OUT" --data_dir "$DATA")
    [ -n "$EVAL_LIMIT" ] && EARGS+=(--limit "$EVAL_LIMIT")
    [ -n "$EVAL_STEPS" ] && EARGS+=(--num_inference_steps "$EVAL_STEPS")
    accelerate launch --num_processes "$NPROC" --num_machines 1 --mixed_precision bf16 \
      --dynamo_backend no --main_process_port "$PORT" -m sald.evaluate "${EARGS[@]}"
  fi
done
echo "Done. Results in results/$DATASET/"
