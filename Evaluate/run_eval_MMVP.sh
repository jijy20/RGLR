#!/bin/bash

# Set environment variables
export PYTHONPATH=$(pwd)/SFT
# Set visible GPUs (adjust based on your hardware)
export CUDA_VISIBLE_DEVICES=0

# Model configuration: the newly trained ViLaR/VRCA checkpoint
MODEL_PATH="./SFT/vilar/vrca2_qwengt_canvas16_mse_cos_7B_lr1e-5_bsz128_maxImgToken4096/checkpoint-700"

# MMVP dataset (CSV + image directory)
DATA_PATH="/group/40061/junyangji/latent/benchmark/MMVP/Questions.csv"
IMAGE_DIR="/group/40061/junyangji/latent/benchmark/MMVP/MMVPImages"

# Image token configuration
MIN_TOKEN=128
MAX_TOKEN=16384

# Maximum number of latent reasoning steps during inference
MAX_LATENT_STEPS=8

# Output directory for evaluation results
OUTPUT_PATH="./eval_results/MMVP_latent_step_${MAX_LATENT_STEPS}"

# Number of GPUs for parallel inference
NUM_GPUS=1

# VRCA checking switches
# STRICT_VRCA=1: fail fast if checkpoint is not actually VRCA-enabled or no VRCA weights loaded
STRICT_VRCA=1
# DEBUG_VRCA=1: print per-sample VRCA call debug (for first DEBUG_VRCA_MAX_SAMPLES per GPU)
DEBUG_VRCA=1
DEBUG_VRCA_MAX_SAMPLES=2

EXTRA_ARGS=()
if [ "$STRICT_VRCA" -eq 1 ]; then
  EXTRA_ARGS+=(--strict_vrca)
fi
if [ "$DEBUG_VRCA" -eq 1 ]; then
  EXTRA_ARGS+=(--debug_vrca --debug_vrca_max_samples "$DEBUG_VRCA_MAX_SAMPLES")
fi

# Run evaluation
python Evaluate/eval_MMVP.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --image_dir "$IMAGE_DIR" \
    --output_path "$OUTPUT_PATH" \
    --max_new_tokens 1024 \
    --image_min_pixels $((MIN_TOKEN * 28 * 28)) \
    --image_max_pixels $((MAX_TOKEN * 28 * 28)) \
    --num_gpus $NUM_GPUS \
    --max_latent_steps $MAX_LATENT_STEPS \
    --num_samples 300 \
    "${EXTRA_ARGS[@]}"
