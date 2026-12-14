#!/bin/bash
set -euo pipefail
# Activate your own Python environment before running this script.
# Use `swanlab login` or export your own SWANLAB_API_KEY for online tracking.

export PYTHONUNBUFFERED=1
export RAY_memory_usage_threshold=0.99999
export TOKENIZERS_PARALLELISM=false

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

REPORT_TO="${REPORT_TO:-none}"
export SWANLAB_MODE="${SWANLAB_MODE:-disabled}"
export SWANLAB_PROJ_NAME="${SWANLAB_PROJ_NAME:-latent-sft-retrieval}"

# Proxy, Hugging Face authentication, and offline settings are inherited.
MODEL_SIZE='7B'
MODEL_NAME="${MODEL_NAME:-/path/to/Qwen2.5-VL-7B-Instruct}"
DATA_PATH="${DATA_PATH:-/path/to/Zebra-CoT}"

PATTERN="vl"
GRAD_CHECK=True
RANDOM_SEED=42

GLOBAL_BATCH_SIZE=128
BATCH_PER_DEVICE=1
NUM_DEVICES="${NUM_DEVICES:-8}" # Set this to the actual GPU count.
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

LR=1e-5
LATENT_LR=1e-4
LATENT_TOKEN_NUM=16

USE_VRCA=True
VRCA_N_HEADS=16
VRCA_N_LAYERS=2
USE_QWEN_LATENT_GT=True
COMPRESSOR_N_HEADS=16
COMPRESSOR_N_LAYERS=2
ALIGN_LOSS=mse_cos
COS_GAMMA=1.0
LAMBDA_ALIGN=1.0
LAMBDA_REG=0.0

MAX_TOKEN=4096
MIN_TOKEN=128

RUN_NAME="vilar/vrca${VRCA_N_LAYERS}_qwengt_latent${LATENT_TOKEN_NUM}_${ALIGN_LOSS}_${MODEL_SIZE}_lr${LR}_bsz${GLOBAL_BATCH_SIZE}_maxImgToken${MAX_TOKEN}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_NAME}"

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
deepspeed src/train/train_latent.py \
    --run_name "$RUN_NAME" \
    --deepspeed scripts/zero2.json \
    --pattern $PATTERN \
    --model_id "$MODEL_NAME" \
    --data_path "$DATA_PATH" \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_merger True \
    --freeze_llm False \
    --max_grad_norm 1.0 \
    --learning_rate $LR \
    --latent_lr $LATENT_LR \
    --latent_token_num $LATENT_TOKEN_NUM \
    --use_vrca $USE_VRCA \
    --vrca_n_heads $VRCA_N_HEADS \
    --vrca_n_layers $VRCA_N_LAYERS \
    --use_qwen_latent_gt $USE_QWEN_LATENT_GT \
    --compressor_n_heads $COMPRESSOR_N_HEADS \
    --compressor_n_layers $COMPRESSOR_N_LAYERS \
    --align_loss $ALIGN_LOSS \
    --cos_gamma $COS_GAMMA \
    --lambda_align $LAMBDA_ALIGN \
    --lambda_reg $LAMBDA_REG \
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
