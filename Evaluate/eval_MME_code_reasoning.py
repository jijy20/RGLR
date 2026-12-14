"""
MME `code_reasoning` evaluation script for the ViLaR/VRCA (Canvas) model, with
multi-GPU parallel inference.

This script mirrors the structure of `eval_MMHalBench.py` (same Canvas/VRCA
model loading, multi-GPU worker design) but is adapted to the MME
`code_reasoning` data format. Unlike HR-Bench (multiple-choice A/B/C/D), MME
code_reasoning is a *closed-form yes/no* benchmark:

    {"image": <local path>, "question": "...", "answer": "Yes"/"No"}

The model's free-form answer is parsed into yes/no and scored with the standard
MME balanced accuracy:

    score = (TP - FP + TN - FN) / total * 100

which penalizes models that always answer "yes" (the metric MME reports).

Data:
    /group/40061/junyangji/dataset/MME/MME_Benchmark_release_version/MME_Benchmark/
        code_reasoning/code_reasoning.jsonl

Example usage:
CUDA_VISIBLE_DEVICES=0 python /group/40059/junyangji/emnlplvr/Hylar_my0702/Evaluate/eval_MME_code_reasoning.py \
    --model_path /group/40059/junyangji/emnlplvr/Hylar_my0702/RL/checkpoints/HyLar-7B-RL-ideaH/HyLar_RL_training_ideaH_fresh/global_step_30/actor/huggingface \
    --data_path /group/40061/junyangji/dataset/MME/MME_Benchmark_release_version/MME_Benchmark/code_reasoning/code_reasoning.jsonl \
    --output_path /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/MME_code_reasoning \
    --num_gpus 1 \
    --max_latent_steps 16
"""

import os
import sys
import argparse
import json
import glob
import math
import random
import numpy as np
from collections import defaultdict

import torch
import torch.multiprocessing as mp
from tqdm import tqdm
from PIL import Image

from transformers import AutoProcessor, AutoConfig

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "SFT"))

from src.model.canvas import Canvas
from src.train.monkey_patch_forward_canvas import replace_qwen2_5_with_canvas_forward
from src.constants import CANVAS_TOKEN, CANVAS_START_TOKEN, CANVAS_END_TOKEN


# ---------------------------------------------------------------------------
# MME yes/no parsing & balanced-accuracy metric
# ---------------------------------------------------------------------------
def parse_pred_ans(pred):
    """Parse the model's free-form answer into a yes/no/unknown label (MME style)."""
    if pred is None:
        return "unknown"
    p = str(pred).lower()
    if "yes" in p:
        return "yes"
    if "no" in p:
        return "no"
    return "unknown"


def compute_mme_accuracy(records):
    """records: list of (gt_answer, pred_answer). Returns (score, confusion).

    score = (TP - FP + TN - FN) / total * 100  (MME balanced accuracy).
    """
    tp = tn = fp = fn = unk = 0
    for gt, pred in records:
        g = str(gt).strip().lower()
        p = parse_pred_ans(pred)
        if g == "yes" and p == "yes":
            tp += 1
        elif g == "no" and p == "no":
            tn += 1
        elif g == "yes" and p == "no":
            fn += 1
        elif g == "no" and p == "yes":
            fp += 1
        else:
            unk += 1
    total = tp + tn + fp + fn
    score = (tp - fp + tn - fn) / total * 100.0 if total > 0 else 0.0
    return score, dict(tp=tp, tn=tn, fp=fp, fn=fn, unknown=unk, total=total)


def set_seed(seed: int = 42):
    """Make runs reproducible: seed python/numpy/torch and the (per-GPU) CUDA RNG."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic CUDA convolution algorithms.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[seed={seed}] python/numpy/torch RNGs seeded; cudnn.deterministic=True")


def _load_submodule_weights(module, model_path, prefix):
    """
    Load weights for a submodule (e.g. VRCA) from a checkpoint directory.

    The submodule is not part of the base Canvas class, so its weights are
    skipped as "unexpected" during Canvas.from_pretrained. We extract the
    `prefix`-keyed tensors from the shard files and load them here.
    """
    state = {}
    safetensor_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if safetensor_files:
        from safetensors.torch import load_file as _safe_load
        for f in safetensor_files:
            shard = _safe_load(f)
            for k, v in shard.items():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = v
    else:
        bin_files = sorted(glob.glob(os.path.join(model_path, "*.bin")))
        for f in bin_files:
            shard = torch.load(f, map_location="cpu")
            for k, v in shard.items():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = v
    missing, unexpected = module.load_state_dict(state, strict=False)
    return state, missing, unexpected


def _attach_vrca_debug_hook(model, gpu_id: int):
    """Attach a forward hook to VRCA and collect runtime call statistics."""
    stats = {
        "vrca_calls": 0,
        "last_query_shape": None,
        "last_cache_shape": None,
    }

    def _hook(_module, hook_inputs, _hook_output):
        stats["vrca_calls"] += 1
        if len(hook_inputs) >= 2:
            query, cache = hook_inputs[0], hook_inputs[1]
            if isinstance(query, torch.Tensor):
                stats["last_query_shape"] = list(query.shape)
            if isinstance(cache, torch.Tensor):
                stats["last_cache_shape"] = list(cache.shape)

    handle = model.vrca.register_forward_hook(_hook)
    print(f"[GPU {gpu_id}] VRCA debug hook attached")
    return handle, stats


def parse_args():
    parser = argparse.ArgumentParser(description="MME code_reasoning Evaluation Script for VRCA model (Multi-GPU)")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained HyLar/ViLaR model checkpoint (with VRCA weights)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="/group/40061/junyangji/dataset/MME/MME_Benchmark_release_version/MME_Benchmark/code_reasoning/code_reasoning.jsonl",
        help="Path to the MME code_reasoning.jsonl file"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Directory to save the model responses JSON"
    )
    parser.add_argument(
        "--output_filename",
        type=str,
        default="result.json",
        help="Name of the output JSON file inside --output_path"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help="Maximum number of new tokens to generate"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=-1,
        help="Number of samples to evaluate (-1 for all)"
    )
    parser.add_argument(
        "--image_min_pixels",
        type=int,
        default=128 * 28 * 28,
        help="Minimum image pixels"
    )
    parser.add_argument(
        "--image_max_pixels",
        type=int,
        default=16384 * 28 * 28,
        help="Maximum image pixels"
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=8,
        help="Number of GPUs to use for parallel inference"
    )
    parser.add_argument(
        "--max_latent_steps",
        type=int,
        default=None,
        help="Maximum number of latent steps during inference. If not set, defaults to canvas_token_num * 2 from model config."
    )
    parser.add_argument(
        "--strict_vrca",
        action="store_true",
        help="Fail fast if the checkpoint is not configured to use VRCA, or VRCA weights are not loaded."
    )
    parser.add_argument(
        "--debug_vrca",
        action="store_true",
        help="Enable VRCA runtime debug logging (forward-call counter and tensor shapes)."
    )
    parser.add_argument(
        "--debug_vrca_max_samples",
        type=int,
        default=2,
        help="How many samples per GPU to print detailed VRCA runtime debug info for."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (python/numpy/torch/CUDA RNGs)."
    )
    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "eval_results", "MME_code_reasoning"
        )
        print(f"Warning: --output_path not specified, using default: {args.output_path}")

    return args


def load_model_and_processor(model_path: str, args, gpu_id: int):
    """Load the model and processor onto the specified GPU, including the VRCA submodule."""
    device = f"cuda:{gpu_id}"
    print(f"[GPU {gpu_id}] Loading model from: {model_path}")

    replace_qwen2_5_with_canvas_forward()

    config = AutoConfig.from_pretrained(model_path)

    model = Canvas.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=device
    )

    model._vrca_loaded_tensors = 0

    # ViLaR: rebuild and load the VRCA module (not part of the base Canvas class).
    use_vrca = bool(getattr(config, "use_vrca", False))
    print(f"[GPU {gpu_id}] Config use_vrca={use_vrca}")

    if use_vrca:
        from src.model.vrca import VRCA
        model.vrca = VRCA(
            d_model=config.hidden_size,
            n_heads=getattr(config, "vrca_n_heads", 16),
            n_layers=getattr(config, "vrca_n_layers", 2),
            torch_dtype=torch.bfloat16,
        )
        state, missing, unexpected = _load_submodule_weights(model.vrca, model_path, "vrca.")
        model._vrca_loaded_tensors = len(state)
        model.vrca.to(device=device, dtype=torch.bfloat16)
        print(f"[GPU {gpu_id}] Loaded VRCA: {len(state)} tensors "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

        if getattr(args, "strict_vrca", False) and len(state) == 0:
            raise RuntimeError(
                f"[GPU {gpu_id}] strict_vrca=True, but no VRCA weights were loaded from checkpoint: {model_path}"
            )
    elif getattr(args, "strict_vrca", False):
        raise RuntimeError(
            f"[GPU {gpu_id}] strict_vrca=True, but config.use_vrca=False for checkpoint: {model_path}"
        )

    model.eval()

    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=args.image_min_pixels,
        max_pixels=args.image_max_pixels
    )

    canvas_tokens = [CANVAS_TOKEN, CANVAS_START_TOKEN, CANVAS_END_TOKEN]
    existing_tokens = set(processor.tokenizer.get_vocab().keys())
    tokens_to_add = [t for t in canvas_tokens if t not in existing_tokens]
    if tokens_to_add:
        processor.tokenizer.add_tokens(tokens_to_add, special_tokens=False)
        print(f"[GPU {gpu_id}] Added special tokens: {tokens_to_add}")

    print(f"[GPU {gpu_id}] Model config - canvas_id: {config.canvas_id}, canvas_start_id: {config.canvas_start_id}, canvas_end_id: {config.canvas_end_id}")
    print(f"[GPU {gpu_id}] Tokenizer - canvas_id: {processor.tokenizer.convert_tokens_to_ids(CANVAS_TOKEN)}")

    vrca_debug = None
    if args.debug_vrca and hasattr(model, "vrca"):
        hook_handle, vrca_debug = _attach_vrca_debug_hook(model, gpu_id)
        model._vrca_hook_handle = hook_handle

    return model, processor, vrca_debug


def load_image(item):
    """Load the image for an MME code_reasoning item from its local `image` path."""
    image_path = item.get("image")
    if image_path is None or (isinstance(image_path, float) and math.isnan(image_path)):
        raise ValueError("Empty image field in MME code_reasoning item.")
    if isinstance(image_path, str):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path
    return image


def prepare_input(item, processor):
    """Prepare model inputs for MME code_reasoning format (single local image + question)."""
    image = load_image(item)

    # MME code_reasoning is closed-form yes/no; we pass the question verbatim
    # (no A/B/C/D options). Image is passed to the processor separately from the
    # text template (Canvas convention).
    question = str(item["question"]).strip()
    content = [
        {"type": "image"},
        {"type": "text", "text": question}
    ]

    messages = [
        {
            "role": "user",
            "content": content
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True
    )

    return inputs


@torch.no_grad()
def generate_response(model, inputs, processor, max_new_tokens: int = 512, max_latent_steps: int = None):
    """Generate a response using the model with latent reasoning."""
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    generate_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )
    if max_latent_steps is not None:
        model.config.max_latent_steps = max_latent_steps

    output_ids = model.generate(**generate_kwargs)

    input_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[:, input_len:]
    response = processor.tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )[0]

    return response.strip()


def worker_fn(gpu_id, args, data_subset, return_dict):
    """
    Worker function for a single GPU.
    Loads the VRCA model on the assigned GPU and processes a data subset.
    Returns a list of {idx, question, gt_answer, model_answer} dicts.
    """
    try:
        torch.cuda.set_device(gpu_id)
        set_seed(args.seed)

        model, processor, vrca_debug = load_model_and_processor(args.model_path, args, gpu_id)

        results = []

        desc = f"GPU {gpu_id}"
        for local_i, entry in enumerate(tqdm(data_subset, total=len(data_subset), desc=desc, position=gpu_id)):
            idx = entry["__idx__"]
            try:
                inputs = prepare_input(entry, processor)

                prev_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None
                response = generate_response(model, inputs, processor, args.max_new_tokens, args.max_latent_steps)
                post_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None

                results.append({
                    "idx": idx,
                    "question": entry.get("question"),
                    "gt_answer": entry.get("answer"),
                    "model_answer": response,
                })

                if vrca_debug is not None and local_i < args.debug_vrca_max_samples:
                    step_calls = (post_vrca_calls - prev_vrca_calls) if (prev_vrca_calls is not None and post_vrca_calls is not None) else None
                    print(
                        f"[GPU {gpu_id}] VRCA debug | sample={idx} | "
                        f"delta_calls={step_calls} | total_calls={vrca_debug['vrca_calls']} | "
                        f"last_query_shape={vrca_debug['last_query_shape']} | "
                        f"last_cache_shape={vrca_debug['last_cache_shape']}"
                    )

                print(f"\n[GPU {gpu_id}] Sample {idx} | "
                      f"Progress: {local_i + 1}/{len(data_subset)}")

            except Exception as e:
                print(f"[GPU {gpu_id}] Error processing sample {idx}: {str(e)}")
                import traceback
                traceback.print_exc()
                results.append({
                    "idx": idx,
                    "question": entry.get("question"),
                    "gt_answer": entry.get("answer"),
                    "model_answer": f"Error: {str(e)}",
                })

        return_dict[gpu_id] = {
            "results": results,
            "vrca_loaded_tensors": int(getattr(model, "_vrca_loaded_tensors", 0)),
            "vrca_debug": vrca_debug,
        }
        print(f"\n[GPU {gpu_id}] Finished processing {len(data_subset)} samples.")

    except Exception as e:
        print(f"[GPU {gpu_id}] Worker failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return_dict[gpu_id] = {
            "results": [],
            "vrca_loaded_tensors": 0,
            "vrca_debug": None,
        }


def evaluate(args):
    """Main evaluation loop with multi-GPU parallel inference for MME code_reasoning."""
    os.makedirs(args.output_path, exist_ok=True)
    set_seed(args.seed)

    # Load the MME code_reasoning JSONL dataset.
    print(f"Loading dataset from: {args.data_path}")
    data = []
    with open(args.data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    if args.num_samples > 0:
        data = data[:args.num_samples]
    print(f"Loaded {len(data)} samples")

    # Annotate each entry with a global index so results can be merged back.
    data_with_idx = []
    for i, entry in enumerate(data):
        e = dict(entry)
        e["__idx__"] = i
        data_with_idx.append(e)

    available_gpus = torch.cuda.device_count()
    num_gpus = min(args.num_gpus, available_gpus)
    print(f"Available GPUs: {available_gpus}, Using: {num_gpus}")

    if num_gpus < 1:
        raise RuntimeError("No GPU available!")

    total_samples = len(data_with_idx)

    # Split dataset across GPUs
    data_splits = []
    chunk_size = (total_samples + num_gpus - 1) // num_gpus
    for i in range(num_gpus):
        start_idx = i * chunk_size
        end_idx = min(start_idx + chunk_size, total_samples)
        if start_idx < total_samples:
            data_splits.append(data_with_idx[start_idx:end_idx])

    actual_num_gpus = len(data_splits)
    print(f"Dataset split into {actual_num_gpus} chunks: {[len(s) for s in data_splits]}")

    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    return_dict = manager.dict()

    processes = []
    for gpu_id in range(actual_num_gpus):
        p = mp.Process(
            target=worker_fn,
            args=(gpu_id, args, data_splits[gpu_id], return_dict)
        )
        p.start()
        processes.append(p)
        print(f"Started worker on GPU {gpu_id} with {len(data_splits[gpu_id])} samples")

    for p in processes:
        p.join()

    # Collect results keyed by global index.
    merged_results = {}
    vrca_debug_summary = []
    for gpu_id in range(actual_num_gpus):
        if gpu_id in return_dict:
            for r in return_dict[gpu_id]["results"]:
                merged_results[r["idx"]] = r

            vrca_dbg = return_dict[gpu_id].get("vrca_debug")
            vrca_debug_summary.append({
                "gpu_id": gpu_id,
                "vrca_loaded_tensors": return_dict[gpu_id].get("vrca_loaded_tensors", 0),
                "vrca_calls": (vrca_dbg.get("vrca_calls", 0) if isinstance(vrca_dbg, dict) else 0),
                "last_query_shape": (vrca_dbg.get("last_query_shape") if isinstance(vrca_dbg, dict) else None),
                "last_cache_shape": (vrca_dbg.get("last_cache_shape") if isinstance(vrca_dbg, dict) else None),
            })

    # Assemble per-sample output (question, gt_answer, model_answer). Keep original fields too.
    output_records = []
    for i in range(total_samples):
        r = merged_results.get(i, {})
        rec = dict(data[i])  # keep original fields
        rec["model_answer"] = r.get("model_answer", "")
        output_records.append(rec)

    output_file = os.path.join(args.output_path, args.output_filename)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_records, f, ensure_ascii=False, indent=2)

    # Compute MME balanced accuracy.
    records = [(rec.get("answer"), rec.get("model_answer")) for rec in output_records]
    score, conf = compute_mme_accuracy(records)

    print("\n" + "=" * 50)
    print(f"MME code_reasoning evaluation complete! (ViLaR/VRCA)")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.data_path}")
    print(f"Total Samples: {total_samples}")
    print(f"MME balanced accuracy = {score:.2f}%  ({conf})")
    if args.debug_vrca:
        total_vrca_calls = sum(x.get("vrca_calls", 0) for x in vrca_debug_summary)
        print(f"VRCA Debug: total_vrca_calls={total_vrca_calls}")
        print(f"VRCA Debug by GPU: {vrca_debug_summary}")
    print(f"Result saved to: {output_file}")
    print("=" * 50)


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
