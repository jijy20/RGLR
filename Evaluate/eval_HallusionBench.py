"""
HallusionBench evaluation script for the ViLaR/VRCA model, with multi-GPU parallel
inference.

This script mirrors the structure of eval_MMStar.py / eval_BLINK.py (same model /
VRCA loading and multi-GPU worker machinery), but adapts the data handling to the
HallusionBench benchmark format.

HallusionBench is a Yes/No diagnostic suite. The dataset ships as two parquet splits
under `data/`:
  - image-*.parquet     (951 samples, each with an image)
  - non_image-*.parquet (178 samples, text-only)
Each row has a `question`, a `gt_answer` ('1' -> Yes, '0' -> No), and (for the image
split) an HF-style image dict {'bytes': ..., 'path': ...}.

The output JSON keeps, for every sample, the `question` and its `options`
(["Yes", "No"]) together with the ground-truth / predicted answers.

Example usage:
python /group/40059/junyangji/emnlplvr/Hylar_my0702/Evaluate/eval_HallusionBench.py \
    --model_path /path/to/stage2/checkpoint \
    --data_path /group/40061/junyangji/latent/benchmark/HallusionBench/data \
    --output_path /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/HallusionBench \
    --num_gpus 8
"""

import os
import sys
import argparse
import re
import glob
import json
from io import BytesIO
from tqdm import tqdm
from collections import defaultdict

import torch
import torch.multiprocessing as mp
import pandas as pd
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoConfig

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "SFT"))

from src.model.canvas import Canvas
from src.train.monkey_patch_forward_canvas import replace_qwen2_5_with_canvas_forward
from src.constants import CANVAS_TOKEN, CANVAS_START_TOKEN, CANVAS_END_TOKEN


# HallusionBench questions are answered Yes / No.
OPTIONS = ["Yes", "No"]


# --------------------------------------------------------------------------- #
# VRCA submodule loading (identical to eval_MMStar.py / eval_BLINK.py)
# --------------------------------------------------------------------------- #
def _load_submodule_weights(module, model_path, prefix):
    """Load weights for a submodule (e.g. VRCA) from a checkpoint directory."""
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
    stats = {"vrca_calls": 0, "last_query_shape": None, "last_cache_shape": None}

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
    parser = argparse.ArgumentParser(description="HallusionBench Evaluation Script for VRCA model (Multi-GPU)")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the trained HyLar/ViLaR model checkpoint (with VRCA weights)")
    parser.add_argument("--data_path", type=str,
                        default="/group/40061/junyangji/latent/benchmark/HallusionBench/data",
                        help="Directory containing the HallusionBench parquet split(s), or a single parquet file.")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--image_min_pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--image_max_pixels", type=int, default=16384 * 28 * 28)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--max_latent_steps", type=int, default=None)
    parser.add_argument("--strict_vrca", action="store_true")
    parser.add_argument("--debug_vrca", action="store_true")
    parser.add_argument("--debug_vrca_max_samples", type=int, default=2)
    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "eval_results", "HallusionBench")
        print(f"Warning: --output_path not specified, using default: {args.output_path}")
    return args


def load_model_and_processor(model_path: str, args, gpu_id: int):
    """Load the model and processor onto the specified GPU, including the VRCA submodule."""
    device = f"cuda:{gpu_id}"
    print(f"[GPU {gpu_id}] Loading model from: {model_path}")

    replace_qwen2_5_with_canvas_forward()

    config = AutoConfig.from_pretrained(model_path)

    model = Canvas.from_pretrained(
        model_path, config=config, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", device_map=device,
    )

    model._vrca_loaded_tensors = 0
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
                f"[GPU {gpu_id}] strict_vrca=True, but no VRCA weights were loaded from checkpoint: {model_path}")
    elif getattr(args, "strict_vrca", False):
        raise RuntimeError(
            f"[GPU {gpu_id}] strict_vrca=True, but config.use_vrca=False for checkpoint: {model_path}")

    model.eval()

    processor = AutoProcessor.from_pretrained(
        model_path, min_pixels=args.image_min_pixels, max_pixels=args.image_max_pixels)

    canvas_tokens = [CANVAS_TOKEN, CANVAS_START_TOKEN, CANVAS_END_TOKEN]
    existing_tokens = set(processor.tokenizer.get_vocab().keys())
    tokens_to_add = [t for t in canvas_tokens if t not in existing_tokens]
    if tokens_to_add:
        processor.tokenizer.add_tokens(tokens_to_add, special_tokens=False)
        print(f"[GPU {gpu_id}] Added special tokens: {tokens_to_add}")

    print(f"[GPU {gpu_id}] Model config - canvas_id: {config.canvas_id}, "
          f"canvas_start_id: {config.canvas_start_id}, canvas_end_id: {config.canvas_end_id}")

    vrca_debug = None
    if args.debug_vrca and hasattr(model, "vrca"):
        hook_handle, vrca_debug = _attach_vrca_debug_hook(model, gpu_id)
        model._vrca_hook_handle = hook_handle

    return model, processor, vrca_debug


def decode_image_field(image_field):
    """Decode an HF-style image cell into a PIL.Image, or None if absent."""
    if image_field is None or (isinstance(image_field, float) and pd.isna(image_field)):
        return None
    if isinstance(image_field, Image.Image):
        return image_field.convert("RGB")
    if isinstance(image_field, dict):
        b = image_field.get("bytes")
        if b:
            return Image.open(BytesIO(b)).convert("RGB")
        p = image_field.get("path")
        if p and os.path.isfile(p):
            return Image.open(p).convert("RGB")
        return None
    if isinstance(image_field, (bytes, bytearray)):
        return Image.open(BytesIO(image_field)).convert("RGB")
    if isinstance(image_field, str) and os.path.isfile(image_field):
        return Image.open(image_field).convert("RGB")
    return None


def load_dataset(data_path: str, num_samples: int = -1):
    print(f"Loading HallusionBench dataset from: {data_path}")
    if os.path.isdir(data_path):
        files = sorted(glob.glob(os.path.join(data_path, "*.parquet")))
        if not files:
            raise FileNotFoundError(f"No parquet files found under {data_path}")
        frames = []
        for f in files:
            sub = pd.read_parquet(f)
            sub["__split__"] = os.path.basename(f).split("-")[0]
            frames.append(sub)
            print(f"  loaded {len(sub)} rows from {os.path.basename(f)}")
        df = pd.concat(frames, ignore_index=True)
    else:
        df = pd.read_parquet(data_path)
        df["__split__"] = "image"
    df = df.reset_index(drop=True)
    if num_samples > 0:
        df = df.head(num_samples)
    print(f"Loaded {len(df)} samples; columns: {df.columns.tolist()}")
    return df


def normalize_gt(gt_answer):
    s = str(gt_answer).strip().lower()
    if s in ("1", "yes", "true"):
        return "Yes"
    if s in ("0", "no", "false"):
        return "No"
    return s.capitalize() if s else ""


def extract_yes_no(response):
    if not response:
        return None
    t = str(response)
    m = re.search(r"\\boxed\s*\{\s*(yes|no)\s*\}", t, flags=re.IGNORECASE)
    if m:
        return m.group(1).capitalize()
    m = re.search(r"(?:answer|final answer)\s*[:：\-]?\s*(yes|no)\b", t, flags=re.IGNORECASE)
    if m:
        return m.group(1).capitalize()
    m = re.search(r"\b(yes|no)\b", t, flags=re.IGNORECASE)
    if m:
        return m.group(1).capitalize()
    return None


def prepare_input(row, processor):
    """Prepare model inputs for HallusionBench (optional image + Yes/No question)."""
    image = decode_image_field(row["image"]) if "image" in row.index else None
    question = str(row["question"]).strip()
    prompt = f"{question}\nPlease answer the question with Yes or No."

    if image is not None:
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        images = [image]
    else:
        content = [{"type": "text", "text": prompt}]
        images = None

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    return inputs


@torch.no_grad()
def generate_response(model, inputs, processor, max_new_tokens: int = 512, max_latent_steps: int = None):
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    generate_kwargs = dict(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )
    if max_latent_steps is not None:
        model.config.max_latent_steps = max_latent_steps

    output_ids = model.generate(**generate_kwargs)
    input_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[:, input_len:]
    response = processor.tokenizer.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
    return response


def worker_fn(gpu_id, args, df_subset, return_dict):
    try:
        torch.cuda.set_device(gpu_id)
        model, processor, vrca_debug = load_model_and_processor(args.model_path, args, gpu_id)

        results = []
        correct = 0
        total = 0
        cat_correct = defaultdict(int)
        cat_total = defaultdict(int)

        desc = f"GPU {gpu_id}"
        for local_i, (idx, row) in enumerate(tqdm(df_subset.iterrows(), total=len(df_subset), desc=desc, position=gpu_id)):
            category = str(row["category"]) if "category" in row.index and pd.notna(row["category"]) else "unknown"
            gt_answer = normalize_gt(row["gt_answer"]) if "gt_answer" in row.index else ""
            try:
                inputs = prepare_input(row, processor)

                prev_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None
                response = generate_response(model, inputs, processor, args.max_new_tokens, args.max_latent_steps)
                post_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None

                pred_answer = extract_yes_no(response)

                is_correct = (pred_answer == gt_answer) if pred_answer else False
                if is_correct:
                    correct += 1
                total += 1
                cat_total[category] += 1
                if is_correct:
                    cat_correct[category] += 1

                result = {
                    "idx": int(idx),
                    "question_id": str(row["question_id"]) if "question_id" in row.index else str(idx),
                    "question": str(row["question"]),
                    "options": OPTIONS,
                    "category": category,
                    "subcategory": str(row["subcategory"]) if "subcategory" in row.index else "",
                    "gt_answer": gt_answer,
                    "pred_answer": pred_answer,
                    "response": response,
                    "is_correct": is_correct,
                }
                results.append(result)

                if vrca_debug is not None and local_i < args.debug_vrca_max_samples:
                    step_calls = (post_vrca_calls - prev_vrca_calls) if (prev_vrca_calls is not None and post_vrca_calls is not None) else None
                    print(f"[GPU {gpu_id}] VRCA debug | sample={result['idx']} | "
                          f"delta_calls={step_calls} | total_calls={vrca_debug['vrca_calls']}")

                print(f"\n[GPU {gpu_id}] Sample {result['idx']} | GT: {gt_answer} | Pred: {pred_answer} | "
                      f"Correct: {is_correct} | Progress: {total}/{len(df_subset)}")

            except Exception as e:
                print(f"[GPU {gpu_id}] Error processing sample {idx}: {str(e)}")
                import traceback
                traceback.print_exc()
                results.append({
                    "idx": int(idx),
                    "question_id": str(row["question_id"]) if "question_id" in row.index else str(idx),
                    "question": str(row.get("question", "")),
                    "options": OPTIONS,
                    "category": category,
                    "subcategory": str(row["subcategory"]) if "subcategory" in row.index else "",
                    "gt_answer": gt_answer,
                    "pred_answer": None,
                    "response": f"Error: {str(e)}",
                    "is_correct": False,
                })
                cat_total[category] += 1
                total += 1

        accuracy = correct / total if total > 0 else 0
        return_dict[gpu_id] = {
            "results": results, "correct": correct, "total": total, "accuracy": accuracy,
            "cat_correct": dict(cat_correct), "cat_total": dict(cat_total),
            "vrca_loaded_tensors": int(getattr(model, "_vrca_loaded_tensors", 0)),
            "vrca_debug": vrca_debug,
        }
        print(f"\n[GPU {gpu_id}] Finished processing {total} samples. Accuracy: {accuracy:.4f}")

    except Exception as e:
        print(f"[GPU {gpu_id}] Worker failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return_dict[gpu_id] = {
            "results": [], "correct": 0, "total": 0, "accuracy": 0,
            "cat_correct": {}, "cat_total": {}, "vrca_loaded_tensors": 0, "vrca_debug": None,
        }


def evaluate(args):
    os.makedirs(args.output_path, exist_ok=True)
    available_gpus = torch.cuda.device_count()
    num_gpus = min(args.num_gpus, available_gpus)
    print(f"Available GPUs: {available_gpus}, Using: {num_gpus}")
    if num_gpus < 1:
        raise RuntimeError("No GPU available!")

    df = load_dataset(args.data_path, args.num_samples)
    total_samples = len(df)

    df_splits = []
    chunk_size = (total_samples + num_gpus - 1) // num_gpus
    for i in range(num_gpus):
        start_idx = i * chunk_size
        end_idx = min(start_idx + chunk_size, total_samples)
        if start_idx < total_samples:
            df_splits.append(df.iloc[start_idx:end_idx])

    actual_num_gpus = len(df_splits)
    print(f"Dataset split into {actual_num_gpus} chunks: {[len(s) for s in df_splits]}")

    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    for gpu_id in range(actual_num_gpus):
        p = mp.Process(target=worker_fn, args=(gpu_id, args, df_splits[gpu_id], return_dict))
        p.start()
        processes.append(p)
        print(f"Started worker on GPU {gpu_id} with {len(df_splits[gpu_id])} samples")
    for p in processes:
        p.join()

    all_results = []
    total_correct = 0
    total_samples = 0
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    vrca_debug_summary = []

    for gpu_id in range(actual_num_gpus):
        if gpu_id in return_dict:
            all_results.extend(return_dict[gpu_id]["results"])
            total_correct += return_dict[gpu_id]["correct"]
            total_samples += return_dict[gpu_id]["total"]
            for k, v in return_dict[gpu_id]["cat_correct"].items():
                cat_correct[k] += v
            for k, v in return_dict[gpu_id]["cat_total"].items():
                cat_total[k] += v
            vrca_dbg = return_dict[gpu_id].get("vrca_debug")
            vrca_debug_summary.append({
                "gpu_id": gpu_id,
                "vrca_loaded_tensors": return_dict[gpu_id].get("vrca_loaded_tensors", 0),
                "vrca_calls": (vrca_dbg.get("vrca_calls", 0) if isinstance(vrca_dbg, dict) else 0),
            })

    all_results.sort(key=lambda x: x["idx"])
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0

    category_accuracy = {}
    for cat in sorted(cat_total.keys()):
        c = cat_correct.get(cat, 0)
        t = cat_total.get(cat, 0)
        category_accuracy[cat] = {"correct": c, "total": t, "accuracy": (c / t if t > 0 else 0)}

    result_file = os.path.join(args.output_path, "eval_results.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump({
            "total": total_samples,
            "correct": total_correct,
            "accuracy": overall_accuracy,
            "category_accuracy": category_accuracy,
            "num_gpus": actual_num_gpus,
            "model_path": args.model_path,
            "data_path": args.data_path,
            "strict_vrca": args.strict_vrca,
            "debug_vrca": args.debug_vrca,
            "vrca_debug_summary": vrca_debug_summary,
            "results": all_results,
        }, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 50)
    print(f"Testing Complete! (HallusionBench)")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.data_path}")
    print(f"Total Samples: {total_samples}")
    print(f"Correct: {total_correct}")
    print(f"Overall Accuracy: {overall_accuracy:.4f} ({total_correct}/{total_samples})")
    print("-" * 50)
    print("Per-category Accuracy:")
    for cat, info in category_accuracy.items():
        print(f"  {cat}: {info['accuracy']:.4f} ({info['correct']}/{info['total']})")
    print(f"GPUs Used: {actual_num_gpus}")
    print(f"Results saved to: {result_file}")
    print("=" * 50)

    return all_results, overall_accuracy, category_accuracy


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
