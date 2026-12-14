#!/bin/bash
set -euo pipefail
# Activate your own Python environment before running this script.
# Use `swanlab login` or export your own SWANLAB_API_KEY for online tracking.

export PYTHONUNBUFFERED=1
export RAY_memory_usage_threshold=0.99999

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

REPORT_TO="${REPORT_TO:-none}"
export SWANLAB_MODE="${SWANLAB_MODE:-disabled}"
export SWANLAB_PROJ_NAME="${SWANLAB_PROJ_NAME:-latent-sft}"

# Proxy, Hugging Face authentication, and offline settings are inherited.
MODEL_SIZE='7B'
MODEL_NAME="${MODEL_NAME:-/path/to/Qwen2.5-VL-7B-Instruct}"
LATENT_ENCODER="${LATENT_ENCODER:-/path/to/siglip2-so400m-patch14-384}"
DATA_PATH="${DATA_PATH:-/path/to/Zebra-CoT}"

PATTERN="vl"
GRAD_CHECK=True
RANDOM_SEED=42

GLOBAL_BATCH_SIZE=128
BATCH_PER_DEVICE=1
NUM_DEVICES="${NUM_DEVICES:-1}" # Set this to the actual GPU count.
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

LR=1e-5
LATENT_LR=1e-4
LATENT_LOSS=mse
LATENT_LAMBDA=0.5
LATENT_TOKEN_NUM=16
USE_LATENT_COMPRESSOR=True
COMPRESSOR_N_HEADS=8
COMPRESSOR_N_LAYERS=2

MAX_TOKEN=8192
MIN_TOKEN=128

RUN_NAME="latent/siglipvit_${PATTERN}_latent${LATENT_TOKEN_NUM}_${LATENT_LAMBDA}${LATENT_LOSS}_${MODEL_SIZE}_lr${LR}_bsz${GLOBAL_BATCH_SIZE}_maxImgToken${MAX_TOKEN}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_NAME}"

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
deepspeed src/train/train_latent.py \
    --run_name "$RUN_NAME" \
    --deepspeed scripts/zero2.json \
    --pattern $PATTERN \
    --model_id "$MODEL_NAME" \
    --latent_encoder "$LATENT_ENCODER" \
    --data_path "$DATA_PATH" \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_merger True \
    --freeze_llm False \
    --max_grad_norm 1.0 \
    --learning_rate $LR \
    --latent_lr $LATENT_LR \
    --latent_loss $LATENT_LOSS \
    --latent_lambda $LATENT_LAMBDA \
    --use_latent_compressor $USE_LATENT_COMPRESSOR \
    --compressor_n_heads $COMPRESSOR_N_HEADS \
    --compressor_n_layers $COMPRESSOR_N_LAYERS \
    --latent_token_num $LATENT_TOKEN_NUM \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 True \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 1 \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels $((MIN_TOKEN * 28 * 28)) \
    --image_max_pixels $((MAX_TOKEN * 28 * 28)) \
    --weight_decay 0.1 \
    --warmup_ratio 0.1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 3 \
    --tf32 False \
    --gradient_checkpointing $GRAD_CHECK \
    --lazy_preprocess True \
    --save_strategy "steps" \
    --save_steps 100 \
    --save_total_limit 10 \
    --dataloader_num_workers 32 \
    --random_seed $RANDOM_SEED \
    --report_to "$REPORT_TO"
