#!/bin/bash

# Set environment variables
conda activate sft1
export PYTHONPATH=$(pwd)/SFT
# Set visible GPUs (adjust based on your hardware)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Base model directory (stage-3 VRCA checkpoint root)
MODEL_ROOT="/group/40059/junyangji/emnlplvr/Hylar_my0702/SFT/stage3/closedloop_vrca2_canvas16_causal0.1_align0.5_7B_lr1e-5_bsz128_maxImgToken4096"

# HR-Bench dataset (4K)
DATA_PATH="/group/40061/junyangji/latent/benchmark/HR-Bench/hr_bench_4k.parquet"

# Image token configuration
MIN_TOKEN=128
MAX_TOKEN=56384

# Maximum number of latent reasoning steps during inference
MAX_LATENT_STEPS=32

# Number of GPUs for parallel inference
NUM_GPUS=8

# Checkpoints to evaluate
CHECKPOINTS=(775 500 400 200 100)

# Run evaluation for each checkpoint sequentially
for CKPT in "${CHECKPOINTS[@]}"; do
    MODEL_PATH="${MODEL_ROOT}/checkpoint-${CKPT}"
    OUTPUT_PATH="./eval_results/newstage3_HRBench4k_8gpu_stage3_${CKPT}"

    echo "=================================================="
    echo "Evaluating checkpoint-${CKPT}"
    echo "  model_path : ${MODEL_PATH}"
    echo "  output_path: ${OUTPUT_PATH}"
    echo "=================================================="

    python Evaluate/eval_HRBench.py \
        --model_path "$MODEL_PATH" \
        --data_path "$DATA_PATH" \
        --output_path "$OUTPUT_PATH" \
        --max_new_tokens 2048 \
        --image_min_pixels $((MIN_TOKEN * 28 * 28)) \
        --image_max_pixels $((MAX_TOKEN * 28 * 28)) \
        --num_gpus $NUM_GPUS \
        --num_samples -1 \
        --strict_vrca --debug_vrca

    echo "Done checkpoint-${CKPT}, results saved to ${OUTPUT_PATH}"
    echo ""
done

echo "All checkpoints evaluated."
