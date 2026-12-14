#!/bin/bash

# Set environment variables
export PYTHONPATH=$(pwd)/SFT
# Set visible GPUs (adjust based on your hardware)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Model configuration: the stage-2 (VRCA) checkpoint
MODEL_PATH="path/to/your/stage2/checkpoint"

# BLINK benchmark root directory (contains <Task>/ subdirs)
DATA_PATH="/group/40061/junyangji/latent/benchmark/BLINK"

# Which split to evaluate: 'val' (has answers) or 'test' (no answers)
SPLIT="val"

# Image token configuration
MIN_TOKEN=128
MAX_TOKEN=16384

# Maximum number of latent reasoning steps during inference
MAX_LATENT_STEPS=32

# Output directory for evaluation results
OUTPUT_PATH="./eval_results/BLINK_latent_step_${MAX_LATENT_STEPS}"

# Number of GPUs for parallel inference
NUM_GPUS=8

# Run evaluation
python Evaluate/eval_BLINK.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --split "$SPLIT" \
    --output_path "$OUTPUT_PATH" \
    --max_new_tokens 1024 \
    --image_min_pixels $((MIN_TOKEN * 28 * 28)) \
    --image_max_pixels $((MAX_TOKEN * 28 * 28)) \
    --num_gpus $NUM_GPUS \
    --max_latent_steps $MAX_LATENT_STEPS \
    --num_samples -1
