# Beyond Hidden-State Recycling: Visual-Token Cache Retrieval for Grounded Latent Reasoning

This repository implements visual-token cache retrieval for grounded latent reasoning with Qwen2.5-VL. Instead of directly recycling language-model hidden states as latent embeddings, Visual Retrieval Cross-Attention (VRCA) uses them as queries over the original image-token cache.

The SFT pipeline has three stages: learning to consume supervised latent targets, learning retrieval alignment, and training with retrieved latents injected into the reasoning sequence. See [METHOD.md](METHOD.md) for the method description.

## Repository structure

```text
SFT/
├── requirements_clean.txt
├── scripts/
│   ├── train_stage1.sh
│   ├── train_stage2.sh
│   ├── train_stage3.sh
│   ├── train_stage3_lora.sh
│   ├── train_vilar.sh
│   ├── train_latent.sh
│   └── train_latent_taiji.sh
└── src/
    ├── dataset/
    ├── model/
    ├── train/
    └── trainer/
Evaluate/
compare_eval_results.py
```

Datasets and checkpoints are provided separately. This repository contains SFT code and evaluation utilities.

## Installation

Clone this repository using its GitHub URL and activate your own Python environment before running the scripts. The example below uses Python 3.11 and CUDA 12.6 PyTorch wheels:

```bash
conda create -n sft python=3.11 -y
conda activate sft
cd SFT
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements_clean.txt pyarrow==17.0.0 peft==0.15.2
```

The launchers use the active environment. They do not assume a particular Conda installation path. FlashAttention is optional because the supplied launchers set `--disable_flash_attn2 True`.

## Configure your paths

Set the following environment variables, or edit their defaults in the `.sh` file you intend to run:

| Variable | What to supply |
|---|---|
| `MODEL_NAME` | Your local Qwen2.5-VL model directory, or a compatible Hugging Face model ID |
| `DATA_PATH` | Your local Zebra-CoT dataset root |
| `LATENT_ENCODER` | Your SigLIP2 model directory or model ID; needed only for `train_latent*.sh` |
| `CHECKPOINT_NAME` | Your previous-stage model checkpoint directory; needed for stages 2 and 3 |
| `OUTPUT_DIR` | Your chosen output directory; defaults to a relative stage directory |
| `NUM_DEVICES` | The actual number of GPUs used by DeepSpeed |

The `/path/to/...` defaults are placeholders. Replace them with your own paths. Relative paths are resolved from `SFT`, because each script enters that directory before launching training.

The current dataset loader expects a local root containing task subdirectories, each loadable with a `train` split. Samples use `Question`, `Text Reasoning Trace`, `Final Answer`, and fields such as `problem_image_1` and `reasoning_image_1`. Obtain [Zebra-CoT](https://huggingface.co/datasets/multimodal-reasoning-lab/Zebra-CoT) from its upstream release and follow its data-use terms.

Set `NUM_DEVICES` to match your GPU allocation. The original batch settings are retained: gradient accumulation is `GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE × NUM_DEVICES)`.

## Log in with your own account

Online tracking is optional; the scripts default to `REPORT_TO=none`.

To use SwanLab, log in with your own account:

```bash
swanlab login
```

Alternatively, set your own `SWANLAB_API_KEY` in your environment. Then enable reporting and select your project:

```bash
export REPORT_TO=swanlab
export SWANLAB_MODE=cloud
export SWANLAB_PROJ_NAME=your-project-name
```

For Hugging Face resources that require authentication, use your own account:

```bash
huggingface-cli login
```

You can also provide `HF_TOKEN` through your environment. The scripts inherit your proxy, endpoint, and offline settings; no internal proxy or account credentials are embedded in them.

## Three-stage SFT

The latent markers are `<|latent_start|>`, `<|latent|>`, and `<|latent_end|>`. The stage scripts use 16 latent positions per reference image by default.

| Stage | Training goal | Launcher |
|---|---|---|
| 1 | Learn to consume supervised latent targets with answer CE and a causal margin | [train_stage1.sh](SFT/scripts/train_stage1.sh) |
| 2 | Freeze the LLM and target compressor; train VRCA retrieval alignment | [train_stage2.sh](SFT/scripts/train_stage2.sh) |
| 3 | Train the LLM and VRCA with a scheduled mixture of retrieved and supervised latents | [train_stage3.sh](SFT/scripts/train_stage3.sh) |
| 3, LoRA | Use LLM adapters while training VRCA | [train_stage3_lora.sh](SFT/scripts/train_stage3_lora.sh) |

From `SFT`, launch each stage with your paths:

```bash
MODEL_NAME="/path/to/Qwen2.5-VL-7B-Instruct" DATA_PATH="/path/to/Zebra-CoT" NUM_DEVICES=8 bash scripts/train_stage1.sh
```

```bash
MODEL_NAME="/path/to/Qwen2.5-VL-7B-Instruct" DATA_PATH="/path/to/Zebra-CoT" CHECKPOINT_NAME="/path/to/stage1/checkpoint-STEP" NUM_DEVICES=8 bash scripts/train_stage2.sh
```

```bash
MODEL_NAME="/path/to/Qwen2.5-VL-7B-Instruct" DATA_PATH="/path/to/Zebra-CoT" CHECKPOINT_NAME="/path/to/stage2/checkpoint-STEP" NUM_DEVICES=8 bash scripts/train_stage3.sh
```

```bash
MODEL_NAME="/path/to/Qwen2.5-VL-7B-Instruct" DATA_PATH="/path/to/Zebra-CoT" CHECKPOINT_NAME="/path/to/stage2/checkpoint-STEP" NUM_DEVICES=8 bash scripts/train_stage3_lora.sh
```

Replace `checkpoint-STEP` with an existing checkpoint directory. For stage transitions, use a saved training checkpoint containing the target compressor; the final full-model export removes GT-only extractors.

The additional scripts retain the single-stage VRCA setup (`train_vilar.sh`) and SigLIP latent baseline (`train_latent.sh`, `train_latent_taiji.sh`). Configure their paths and account login in the same way.

## Implementation

- [Training entry](SFT/src/train/train_latent.py)
- [Three-stage trainer](SFT/src/trainer/latent_trainer.py)
- [VRCA and visual-token cache](SFT/src/model/vrca.py)
- [Latent target extractor](SFT/src/model/latent_extractor.py)
- [Latent forward pass](SFT/src/train/monkey_patch_forward_latent.py)

## Acknowledgements

The code builds on [HyLaR](https://github.com/EthenCheng/HyLar), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [Zebra-CoT](https://huggingface.co/datasets/multimodal-reasoning-lab/Zebra-CoT), and [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch14-384). Consult the upstream projects for their original papers and licenses.
