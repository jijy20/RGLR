python /group/40059/junyangji/emnlplvr/Hylar_my0702/Evaluate/eval_HRBench.py \
    --model_path /group/40059/junyangji/emnlplvr/Hylar_my0702/RL/checkpoints/HyLar-7B-RL-ideaH/HyLar_RL_training_ideaH/global_step_5_zhiqian/actor/huggingface \
    --data_path /group/40061/junyangji/latent/benchmark/HR-Bench/hr_bench_4k.parquet \
    --output_path /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/4k_rl_HRBench \
    --num_gpus 1


python /group/40059/junyangji/emnlplvr/Hylar_my0702/Evaluate/eval_HRBench.py \
    --model_path /group/40059/junyangji/emnlplvr/Hylar_my0702/RL/checkpoints/HyLar-7B-RL-ideaH/HyLar_RL_training_ideaH/global_step_5_zhiqian/actor/huggingface \
    --data_path /group/40061/junyangji/latent/benchmark/HR-Bench/hr_bench_8k.parquet \
    --output_path /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/8k_rl_HRBench \
    --num_gpus 1