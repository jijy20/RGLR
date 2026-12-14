"""
TreeBench evaluation script for the ViLaR/VRCA model, with multi-GPU parallel
inference.

This script mirrors the structure of eval_MMStar.py / eval_HallusionBench.py /
eval_CVBench_2d.py (same model / VRCA loading and multi-GPU worker machinery),
but adapts the data handling to the TreeBench benchmark.

Data format (TreeBench.tsv):
    index, image, question, answer, multi-choice options, category,
    l2-category, target_instances, A, B, C, D, E, F, G, H, I, J, K
  - `image`               : base64-encoded JPEG string of the image
  - `question`            : the question text
  - `answer`              : ground-truth option letter, e.g. "C"
  - `multi-choice options`: pre-formatted options, e.g.
                            "A. To the left \nB. To the right\nC. Front right\nD. Front left"
  - `category` / `l2-category`: capability category, e.g.
                            "Perception/OCR", "Reasoning/Perspective Transform", ...
                            (the 10 fine-grained categories used for the breakdown,
                             matching the README)
  - `target_instances`    : ground-truth bounding boxes (traceable-evidence / IoU);
                            this script focuses on the multiple-choice accuracy
                            breakdown (the analog of the CV-Bench category accuracy).
                            IoU over `target_instances` is left as a separate step
                            because it requires parsing bounding boxes from the model
                            output (the ViLaR model may emit <box> tokens / coordinates).

Prompt construction: the benchmark has no single `prompt` column, so the text prompt
is built from `question` + `multi-choice options` (the pre-formatted choice string),
with a short directive asking for the option letter. This is the TreeBench equivalent
of "using the prompt text directly".

Accuracy is reported overall and broken down per `l2-category`, plus grouped by the
top-level capability (Perception / Reasoning), e.g.
    Overall Accuracy:              0.4938 (200/405)
    Perception/Attributes:         0.6207 (18/29)
    Perception/Material:           0.5385 (7/13)
    ...
    Reasoning/Comparison:          0.4545 (20/44)
    [Top-level] Perception:        0.6329 (109/172)
    [Top-level] Reasoning:         0.4010 (91/233)

Example usage:
python /group/40059/junyangji/emnlplvr/Hylar_my0702/Evaluate/eval_TreeBench.py \
    --model_path /group/40059/junyangji/emnlplvr/Hylar_my0702/RL/checkpoints/HyLar-7B-RL-ideaH/HyLar_RL_training_ideaH_fresh/global_step_30/actor/huggingface  \
    --data_path /group/40061/junyangji/latent/benchmark/TreeBench/TreeBench.tsv \
    --output_path /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/TreeBench \
    --num_gpus 1
"""

import os
import sys
import argparse
import re
import glob
import json
import base64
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
    parser = argparse.ArgumentParser(description="TreeBench Evaluation Script for VRCA model (Multi-GPU)")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the trained HyLar/ViLaR model checkpoint (with VRCA weights)")
    parser.add_argument("--data_path", type=str,
                        default="/group/40061/junyangji/latent/benchmark/TreeBench/TreeBench.tsv",
                        help="Path to the TreeBench data file (.tsv/.csv/.jsonl/.parquet)")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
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
            "eval_results", "TreeBench")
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
    """Decode an image cell into a PIL.Image.

    Handles: PIL image, HF-style dict {'bytes','path'}, raw bytes, a file path
    string, and a base64-encoded JPEG string (as used by TreeBench.tsv).
    """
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
    if isinstance(image_field, str):
        s = image_field.strip()
        if os.path.isfile(s):
            return Image.open(s).convert("RGB")
        # Try base64 (TreeBench stores images as base64 JPEG strings)
        if len(s) > 64:
            try:
                raw = base64.b64decode(s)
                return Image.open(BytesIO(raw)).convert("RGB")
            except Exception:
                pass
        return None
    return None


def load_dataset(data_path: str, num_samples: int = -1):
    """Load TreeBench dataset from .tsv / .csv / .jsonl / .parquet."""
    print(f"Loading dataset from: {data_path}")
    ext = os.path.splitext(data_path)[1].lower()
    if ext in (".tsv",):
        df = pd.read_csv(data_path, sep="\t")
    elif ext in (".csv",):
        df = pd.read_csv(data_path, sep=",")
    elif ext == ".jsonl":
        df = pd.read_json(data_path, lines=True)
    elif ext == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        raise ValueError(f"Unsupported data format: {ext}.")

    if num_samples > 0:
        df = df.head(num_samples)

    df = df.reset_index(drop=True)
    print(f"Loaded {len(df)} samples (format: {ext})")
    print(f"Columns: {df.columns.tolist()}")
    if "l2-category" in df.columns:
        print(f"l2-category distribution: {df['l2-category'].value_counts().to_dict()}")
    elif "category" in df.columns:
        print(f"category distribution: {df['category'].value_counts().to_dict()}")
    return df


def prepare_input(row, processor):
    """
    Prepare model inputs for TreeBench.

    Build the text prompt from `question` + `multi-choice options` (the
    pre-formatted choice string), with a short directive to answer with the
    option letter. The image is decoded from the `image` column (base64).
    """
    image = decode_image_field(row["image"]) if "image" in row.index else None

    question = str(row["question"]).strip() if "question" in row.index and pd.notna(row["question"]) else ""
    options = str(row["multi-choice options"]).strip() if "multi-choice options" in row.index and pd.notna(row.get("multi-choice options")) else ""

    if not options:
        # Fallback: build options from the A..K columns if present
        opt_parts = []
        for col in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]:
            if col in row.index and pd.notna(row[col]):
                v = str(row[col]).strip()
                if v:
                    opt_parts.append(f"{col}. {v}")
        options = "\n".join(opt_parts)

    prompt = f"{question}\n{options}"

    if image is not None:
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        images = [image]
    else:
        content = [{"type": "text", "text": prompt}]
        images = None

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    return inputs, prompt, options, text


def extract_answer(response: str):
    """Extract the answer letter (A..K) from the model's response."""
    response_lower = response.lower().strip()

    # Pattern 1: (a) / (b) / ...
    match = re.search(r'\(([a-k])\)', response_lower)
    if match:
        return match.group(1).upper()

    # Pattern 2: "answer: (a)" or "answer: a" or "answer: A."
    match = re.search(r'answer\s*[:\-]\s*\(?([a-k])\)?', response_lower)
    if match:
        return match.group(1).upper()

    # Pattern 3: "<letter>." or "<letter>)" at the start (e.g. "C." or "C)")
    match = re.search(r'^([a-k])[.)]', response_lower)
    if match:
        return match.group(1).upper()

    # Pattern 4: standalone a..k word
    match = re.search(r'\b([a-k])\b', response_lower)
    if match:
        return match.group(1).upper()

    # Pattern 5: first character is a..k
    first_char = response_lower[0] if response_lower else ''
    if first_char in list("abcdefghijk"):
        return first_char.upper()

    return None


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

    return response


def _category_key(row):
    """Return (l2_category, top_level_category) for a row."""
    l2 = str(row["l2-category"]).strip() if "l2-category" in row.index and pd.notna(row.get("l2-category")) else (
        str(row["category"]).strip() if "category" in row.index and pd.notna(row.get("category")) else "unknown")
    top = l2.split("/")[0] if "/" in l2 else l2
    return l2, top


def worker_fn(gpu_id, args, df_subset, return_dict):
    """Worker function for a single GPU: loads the model and processes a data subset."""
    try:
        torch.cuda.set_device(gpu_id)

        model, processor, vrca_debug = load_model_and_processor(args.model_path, args, gpu_id)

        results = []
        correct = 0
        total = 0
        # per l2-category and per top-level category counters
        l2_correct = defaultdict(int)
        l2_total = defaultdict(int)
        top_correct = defaultdict(int)
        top_total = defaultdict(int)

        desc = f"GPU {gpu_id}"
        for local_i, (idx, row) in enumerate(tqdm(df_subset.iterrows(), total=len(df_subset), desc=desc, position=gpu_id)):
            try:
                l2, top = _category_key(row)
                gt_answer = str(row["answer"]).strip().upper() if "answer" in row.index and pd.notna(row.get("answer")) else ""

                inputs, full_prompt, full_options, full_chat_text = prepare_input(row, processor)

                prev_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None
                response = generate_response(model, inputs, processor, args.max_new_tokens, args.max_latent_steps)
                post_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None

                pred_answer = extract_answer(response)

                sample_idx_for_log = int(row["index"]) if "index" in row.index and pd.notna(row.get("index")) else int(idx)
                print(f"\n[GPU {gpu_id}] ===== Sample {sample_idx_for_log} PROMPT =====")
                print(full_prompt)
                print(f"[GPU {gpu_id}] ===== Sample {sample_idx_for_log} RESPONSE =====")
                print(response)
                print(f"[GPU {gpu_id}] ===== End Sample {sample_idx_for_log} =====")

                is_correct = (pred_answer == gt_answer) if (pred_answer and gt_answer) else False
                if is_correct:
                    correct += 1
                total += 1

                l2_total[l2] += 1
                top_total[top] += 1
                if is_correct:
                    l2_correct[l2] += 1
                    top_correct[top] += 1

                result = {
                    "idx": int(row["index"]) if "index" in row.index and pd.notna(row.get("index")) else int(idx),
                    "category": l2,
                    "top_category": top,
                    "question": str(row["question"]) if "question" in row.index else "",
                    "options": full_options,
                    "prompt": full_prompt,
                    "gt_answer": gt_answer,
                    "pred_answer": pred_answer,
                    "response": response,
                    "is_correct": is_correct,
                }
                results.append(result)

                if vrca_debug is not None and local_i < args.debug_vrca_max_samples:
                    step_calls = (post_vrca_calls - prev_vrca_calls) if (prev_vrca_calls is not None and post_vrca_calls is not None) else None
                    print(
                        f"[GPU {gpu_id}] VRCA debug | sample={result['idx']} | "
                        f"delta_calls={step_calls} | total_calls={vrca_debug['vrca_calls']}"
                    )

                print(f"\n[GPU {gpu_id}] Sample {result['idx']} | Cat: {l2} | GT: {gt_answer} | "
                      f"Pred: {pred_answer} | Correct: {is_correct} | Progress: {total}/{len(df_subset)}")

            except Exception as e:
                print(f"[GPU {gpu_id}] Error processing sample {idx}: {str(e)}")
                import traceback
                traceback.print_exc()
                l2, top = _category_key(row)
                gt_answer = str(row["answer"]).strip().upper() if "answer" in row.index and pd.notna(row.get("answer")) else ""
                err_options = str(row["multi-choice options"]).strip() if "multi-choice options" in row.index and pd.notna(row.get("multi-choice options")) else ""
                err_question = str(row["question"]).strip() if "question" in row.index and pd.notna(row.get("question")) else ""
                err_prompt = f"{err_question}\n{err_options}"
                error_result = {
                    "idx": int(row["index"]) if "index" in row.index and pd.notna(row.get("index")) else int(idx),
                    "category": l2,
                    "top_category": top,
                    "question": str(row["question"]) if "question" in row.index else "",
                    "options": err_options,
                    "prompt": err_prompt,
                    "gt_answer": gt_answer,
                    "pred_answer": None,
                    "response": f"Error: {str(e)}",
                    "is_correct": False,
                }
                results.append(error_result)
                l2_total[l2] += 1
                top_total[top] += 1
                total += 1

        accuracy = correct / total if total > 0 else 0
        return_dict[gpu_id] = {
            "results": results,
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "l2_correct": dict(l2_correct),
            "l2_total": dict(l2_total),
            "top_correct": dict(top_correct),
            "top_total": dict(top_total),
            "vrca_loaded_tensors": int(getattr(model, "_vrca_loaded_tensors", 0)),
            "vrca_debug": vrca_debug,
        }
        print(f"\n[GPU {gpu_id}] Finished processing {total} samples. Accuracy: {accuracy:.4f}")

    except Exception as e:
        print(f"[GPU {gpu_id}] Worker failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return_dict[gpu_id] = {
            "results": [],
            "correct": 0,
            "total": 0,
            "accuracy": 0,
            "l2_correct": {},
            "l2_total": {},
            "top_correct": {},
            "top_total": {},
            "vrca_loaded_tensors": 0,
            "vrca_debug": None,
        }


def evaluate(args):
    """Main evaluation loop with multi-GPU parallel inference."""
    os.makedirs(args.output_path, exist_ok=True)

    available_gpus = torch.cuda.device_count()
    num_gpus = min(args.num_gpus, available_gpus)
    print(f"Available GPUs: {available_gpus}, Using: {num_gpus}")

    if num_gpus < 1:
        raise RuntimeError("No GPU available!")

    df = load_dataset(args.data_path, args.num_samples)
    total_samples = len(df)

    # Split dataset across GPUs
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
        p = mp.Process(
            target=worker_fn,
            args=(gpu_id, args, df_splits[gpu_id], return_dict)
        )
        p.start()
        processes.append(p)
        print(f"Started worker on GPU {gpu_id} with {len(df_splits[gpu_id])} samples")

    for p in processes:
        p.join()

    # Collect results
    all_results = []
    total_correct = 0
    total_samples = 0
    l2_correct = defaultdict(int)
    l2_total = defaultdict(int)
    top_correct = defaultdict(int)
    top_total = defaultdict(int)
    vrca_debug_summary = []

    for gpu_id in range(actual_num_gpus):
        if gpu_id in return_dict:
            gpu_results = return_dict[gpu_id]["results"]
            all_results.extend(gpu_results)
            total_correct += return_dict[gpu_id]["correct"]
            total_samples += return_dict[gpu_id]["total"]
            for k, v in return_dict[gpu_id]["l2_correct"].items():
                l2_correct[k] += v
            for k, v in return_dict[gpu_id]["l2_total"].items():
                l2_total[k] += v
            for k, v in return_dict[gpu_id]["top_correct"].items():
                top_correct[k] += v
            for k, v in return_dict[gpu_id]["top_total"].items():
                top_total[k] += v

            vrca_dbg = return_dict[gpu_id].get("vrca_debug")
            vrca_debug_summary.append({
                "gpu_id": gpu_id,
                "vrca_loaded_tensors": return_dict[gpu_id].get("vrca_loaded_tensors", 0),
                "vrca_calls": (vrca_dbg.get("vrca_calls", 0) if isinstance(vrca_dbg, dict) else 0),
            })

    all_results.sort(key=lambda x: x["idx"])

    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0

    # Per l2-category accuracy
    l2_accuracy = {}
    for cat in sorted(l2_total.keys()):
        c = l2_correct.get(cat, 0)
        t = l2_total.get(cat, 0)
        l2_accuracy[cat] = {"correct": c, "total": t, "accuracy": (c / t if t > 0 else 0)}

    # Per top-level category accuracy (Perception / Reasoning)
    top_accuracy = {}
    for cat in sorted(top_total.keys()):
        c = top_correct.get(cat, 0)
        t = top_total.get(cat, 0)
        top_accuracy[cat] = {"correct": c, "total": t, "accuracy": (c / t if t > 0 else 0)}

    # Save results
    result_file = os.path.join(args.output_path, "eval_results.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump({
            "total": total_samples,
            "correct": total_correct,
            "accuracy": overall_accuracy,
            "l2_accuracy": l2_accuracy,
            "top_accuracy": top_accuracy,
            "num_gpus": actual_num_gpus,
            "model_path": args.model_path,
            "data_path": args.data_path,
            "strict_vrca": args.strict_vrca,
            "debug_vrca": args.debug_vrca,
            "vrca_debug_summary": vrca_debug_summary,
            "results": all_results
        }, f, ensure_ascii=False, indent=2)

    # Print summary (README-style)
    print("\n" + "=" * 50)
    print(f"Testing Complete! (TreeBench)")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.data_path}")
    print(f"Total Samples: {total_samples}")
    print(f"Correct: {total_correct}")
    print(f"Overall Accuracy: {overall_accuracy:.4f} ({total_correct}/{total_samples})")
    print("-" * 50)
    print("Per l2-category Accuracy:")
    for cat, info in l2_accuracy.items():
        print(f"  {cat}: {info['accuracy']:.4f} ({info['correct']}/{info['total']})")
    print("-" * 50)
    print("Per top-level category Accuracy:")
    for cat, info in top_accuracy.items():
        print(f"  [Top-level] {cat}: {info['accuracy']:.4f} ({info['correct']}/{info['total']})")
    print(f"GPUs Used: {actual_num_gpus}")
    print(f"Results saved to: {result_file}")
    print("=" * 50)

    return all_results, overall_accuracy, l2_accuracy, top_accuracy


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
