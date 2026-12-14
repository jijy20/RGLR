#!/bin/bash
# Run HyLar (Hylar_my0702) evaluation on four benchmarks using a single GPU (GPU 3)
# and the `hylar` conda environment.
set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hylar

export CUDA_VISIBLE_DEVICES=3
NUM_GPUS=1
ROOT="/group/40059/junyangji/emnlplvr/Hylar_my0702"
export PYTHONPATH="${ROOT}/SFT:${PYTHONPATH}"

EVA_DIR="${ROOT}/Evaluate"
MODEL_PATH="/group/40059/junyangji/emnlplvr/Hylar_my0702/RL/checkpoints/HyLar-7B-RL-ideaH/HyLar_RL_training_ideaH_fresh/global_step_30/actor/huggingface"
MAX_LATENT_STEPS=16
OUT_ROOT="${ROOT}/eval_results"
MIN_PIXELS=$((128 * 28 * 28))
MAX_PIXELS=$((16384 * 28 * 28))

BENCH_ROOT="/group/40061/junyangji/latent/benchmark"

echo ">>> HyLar on GPU ${CUDA_VISIBLE_DEVICES} (env: hylar)"

echo ">>> [1/4] VStar-Bench"
python "${EVA_DIR}/eval_vstar_bench.py" \
    --model_path "${MODEL_PATH}" \
    --data_path "${BENCH_ROOT}/vstar_bench/test_questions.jsonl" \
    --image_root "${BENCH_ROOT}/vstar_bench" \
    --output_path "${OUT_ROOT}/vstar_bench_latent_step_${MAX_LATENT_STEPS}" \
    --num_gpus ${NUM_GPUS} --max_new_tokens 1024 \
    --image_min_pixels ${MIN_PIXELS} --image_max_pixels ${MAX_PIXELS} \
    --max_latent_steps ${MAX_LATENT_STEPS} --num_samples -1

echo ">>> [2/4] HallusionBench"
python "${EVA_DIR}/eval_HallusionBench.py" \
    --model_path "${MODEL_PATH}" \
    --data_path "${BENCH_ROOT}/HallusionBench/data" \
    --output_path "${OUT_ROOT}/HallusionBench_latent_step_${MAX_LATENT_STEPS}" \
    --num_gpus ${NUM_GPUS} --max_new_tokens 1024 \
    --image_min_pixels ${MIN_PIXELS} --image_max_pixels ${MAX_PIXELS} \
    --max_latent_steps ${MAX_LATENT_STEPS} --num_samples -1

echo ">>> [3/4] SEED-Bench-2-Plus"
python "${EVA_DIR}/eval_SEEDBench2Plus.py" \
    --model_path "${MODEL_PATH}" \
    --data_path "${BENCH_ROOT}/SEED-Bench-2-plus/SEED-Bench-2-plus-text-rich.json" \
    --image_dir "${BENCH_ROOT}/SEED-Bench-2-plus" \
    --output_path "${OUT_ROOT}/SEEDBench2Plus_latent_step_${MAX_LATENT_STEPS}" \
    --num_gpus ${NUM_GPUS} --max_new_tokens 1024 \
    --image_min_pixels ${MIN_PIXELS} --image_max_pixels ${MAX_PIXELS} \
    --max_latent_steps ${MAX_LATENT_STEPS} --num_samples -1

echo ">>> [4/4] BLINK"
python "${EVA_DIR}/eval_BLINK.py" \
    --model_path "${MODEL_PATH}" \
    --data_path "${BENCH_ROOT}/BLINK" \
    --split val \
    --output_path "${OUT_ROOT}/BLINK_latent_step_${MAX_LATENT_STEPS}" \
    --num_gpus ${NUM_GPUS} --max_new_tokens 1024 \
    --image_min_pixels ${MIN_PIXELS} --image_max_pixels ${MAX_PIXELS} \
    --max_latent_steps ${MAX_LATENT_STEPS} --num_samples -1

echo ">>> HyLar finished. Results under: ${OUT_ROOT}"
