"""
BLINK evaluation script for the ViLaR/VRCA model, with multi-GPU parallel
inference.

This script mirrors the structure of eval_HRBench.py (same model/VRCA loading,
multi-GPU spawn logic) but ingests the BLINK benchmark layout:

    BLINK/
        <Task>/val-00000-of-00001.parquet   (has `answer`)
        <Task>/test-00000-of-00001.parquet  (no `answer`)
        assets/

Each parquet row has columns:
    idx, question, sub_task, image_1, image_2, image_3, image_4,
    choices, answer, prompt, explanation
  - `image_1`..`image_4`: dict {"bytes": <jpg bytes>} or None. We decode the
    non-null ones (in order) and feed them to the model.
  - `prompt`: a fully self-contained instruction string that already embeds the
    lettered options, e.g.
        "Which image shares the same style as the reference image?
         Select from the following choices.
         (A) the second image
         (B) the third image"
  - `answer`: ground-truth option, e.g. "(A)".
  - `sub_task`: task name (used for per-category accuracy).

We evaluate on the `val` split (the `test` split has no answers).

Example usage:
python /group/40059/junyangji/emnlplvr/Hylar_my0702/Evaluate/eval_BLINK.py \
    --model_path /path/to/stage2/checkpoint \
    --data_path /group/40061/junyangji/latent/benchmark/BLINK \
    --output_path /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/BLINK \
    --split val \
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


# --------------------------------------------------------------------------- #
# VRCA submodule loading (identical to eval_HRBench.py)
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
    parser = argparse.ArgumentParser(description="BLINK Evaluation Script for VRCA model (Multi-GPU)")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained HyLar/ViLaR model checkpoint (with VRCA weights)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="/group/40061/junyangji/latent/benchmark/BLINK",
        help="Path to the BLINK benchmark root directory (contains <Task>/ subdirs)."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Which BLINK split to evaluate. 'val' has answers; 'test' does not."
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Path to save evaluation results"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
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
        default=45120 * 28 * 28,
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
    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "eval_results", "BLINK"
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


def decode_blink_image(image_cell):
    """Decode a BLINK image cell (dict with 'bytes') into a PIL RGB Image."""
    if image_cell is None:
        return None
    if isinstance(image_cell, Image.Image):
        return image_cell.convert("RGB")
    if isinstance(image_cell, dict):
        if "bytes" in image_cell and image_cell["bytes"] is not None:
            return Image.open(BytesIO(image_cell["bytes"])).convert("RGB")
        # Some exports store a 'path' instead; fall back gracefully.
        raise ValueError(f"Unsupported BLINK image cell dict keys: {list(image_cell.keys())}")
    raise ValueError(f"Unsupported BLINK image cell type: {type(image_cell)}")


def load_dataset(data_path: str, split: str = "val", num_samples: int = -1):
    """
    Load BLINK dataset from the per-task parquet files.

    Returns a pandas DataFrame with columns:
        index, question (prompt text), answer, category (sub_task),
        image_1, image_2, image_3, image_4   (PIL Image or None)
    """
    print(f"Loading BLINK dataset from: {data_path} (split={split})")

    parquet_files = sorted(glob.glob(os.path.join(data_path, "*", f"{split}-*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(
            f"No BLINK parquet files found for split='{split}' under {data_path}. "
            f"Looked for <Task>/{split}-*.parquet"
        )

    rows = []
    for pf in parquet_files:
        task_name = os.path.basename(os.path.dirname(pf))
        print(f"  Loading task '{task_name}' from {pf}")
        df_task = pd.read_parquet(pf)
        for _, r in df_task.iterrows():
            images = []
            for k in ("image_1", "image_2", "image_3", "image_4"):
                cell = r.get(k)
                if cell is None:
                    images.append(None)
                else:
                    images.append(decode_blink_image(cell))
            # Keep at least one image; skip rows that somehow have none.
            if all(im is None for im in images):
                print(f"  WARNING: row {r.get('idx')} in task {task_name} has no images; skipping.")
                continue
            raw_choices = r.get("choices")
            try:
                choices_list = list(raw_choices) if raw_choices is not None else []
            except TypeError:
                choices_list = []
            rows.append({
                "index": str(r.get("idx")),
                "question": str(r.get("prompt")) if pd.notna(r.get("prompt")) else str(r.get("question")),
                "question_text": str(r.get("question")) if pd.notna(r.get("question")) else "",
                "choices": [str(c) for c in choices_list],
                "answer": str(r.get("answer")),
                "category": str(r.get("sub_task")) if pd.notna(r.get("sub_task")) else task_name,
                "image_1": images[0],
                "image_2": images[1],
                "image_3": images[2],
                "image_4": images[3],
            })

    if num_samples > 0:
        rows = rows[:num_samples]

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df)} samples across {df['category'].nunique()} tasks (split={split})")
    print(f"Columns: {df.columns.tolist()}")
    return df


def prepare_input(row, processor):
    """Prepare model inputs for BLINK format (1..4 images + self-contained prompt)."""
    images = []
    for k in ("image_1", "image_2", "image_3", "image_4"):
        im = row.get(k)
        if im is not None:
            images.append(im)

    prompt = str(row["question"]).strip()

    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=images,
        return_tensors="pt",
        padding=True
    )

    return inputs


def extract_answer(response: str):
    """Extract the answer (A/B/C/D) from the model's response."""
    response_lower = response.lower().strip()

    # Pattern 1: (a) / (b) / ...
    match = re.search(r'\(([a-d])\)', response_lower)
    if match:
        return match.group(1).upper()

    # Pattern 2: "answer: (a)" or "answer: a"
    match = re.search(r'answer\s*[:\-]\s*\(?([a-d])\)?', response_lower)
    if match:
        return match.group(1).upper()

    # Pattern 3: standalone a/b/c/d word
    match = re.search(r'\b([a-d])\b', response_lower)
    if match:
        return match.group(1).upper()

    # Pattern 4: first character is a/b/c/d
    first_char = response_lower[0] if response_lower else ''
    if first_char in ['a', 'b', 'c', 'd']:
        return first_char.upper()

    return None


def parse_gt_answer(answer: str):
    """Normalize a BLINK ground-truth answer like '(A)' to a single uppercase letter."""
    if answer is None:
        return None
    m = re.search(r'([A-Da-d])', str(answer))
    return m.group(1).upper() if m else None


def build_options(row):
    """Return a dict {'A': text, ...} from the row's `choices` list."""
    letters = ["A", "B", "C", "D", "E"]
    choices = row["choices"] if "choices" in row.index and row["choices"] is not None else []
    options = {}
    for i, text in enumerate(list(choices)):
        if i < len(letters):
            options[letters[i]] = str(text)
    return options


@torch.no_grad()
def generate_response(model, inputs, processor, max_new_tokens: int = 512, max_latent_steps: int = None):
    """Generate a response using the model with latent reasoning."""
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    generate_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        do_sample=False,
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


def worker_fn(gpu_id, args, df_subset, return_dict):
    """Worker function for a single GPU."""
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
            try:
                inputs = prepare_input(row, processor)

                prev_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None
                response = generate_response(model, inputs, processor, args.max_new_tokens, args.max_latent_steps)
                post_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None

                gt_answer = parse_gt_answer(row["answer"])
                pred_answer = extract_answer(response)

                is_correct = (pred_answer == gt_answer) if (pred_answer and gt_answer) else False
                if is_correct:
                    correct += 1
                total += 1

                category = str(row["category"]) if "category" in row.index and pd.notna(row["category"]) else "unknown"
                cat_total[category] += 1
                if is_correct:
                    cat_correct[category] += 1

                result = {
                    "idx": int(row["index"]) if str(row["index"]).isdigit() else row["index"],
                    "category": category,
                    "question": str(row["question_text"]) if "question_text" in row.index else str(row["question"]),
                    "options": build_options(row),
                    "gt_answer": gt_answer,
                    "pred_answer": pred_answer,
                    "response": response,
                    "is_correct": is_correct
                }
                results.append(result)

                if vrca_debug is not None and local_i < args.debug_vrca_max_samples:
                    step_calls = (post_vrca_calls - prev_vrca_calls) if (prev_vrca_calls is not None and post_vrca_calls is not None) else None
                    print(
                        f"[GPU {gpu_id}] VRCA debug | sample={result['idx']} | "
                        f"delta_calls={step_calls} | total_calls={vrca_debug['vrca_calls']} | "
                        f"last_query_shape={vrca_debug['last_query_shape']} | "
                        f"last_cache_shape={vrca_debug['last_cache_shape']}"
                    )

                print(f"\n[GPU {gpu_id}] Sample {result['idx']} | GT: {gt_answer} | Pred: {pred_answer} | "
                      f"Correct: {is_correct} | Progress: {total}/{len(df_subset)}")

            except Exception as e:
                print(f"[GPU {gpu_id}] Error processing sample {idx}: {str(e)}")
                import traceback
                traceback.print_exc()
                gt_answer = parse_gt_answer(row["answer"]) if "answer" in row.index and pd.notna(row["answer"]) else ""
                category = str(row["category"]) if "category" in row.index and pd.notna(row["category"]) else "unknown"
                error_result = {
                    "idx": int(row["index"]) if str(row["index"]).isdigit() else row["index"],
                    "category": category,
                    "question": str(row["question_text"]) if "question_text" in row.index else str(row.get("question", "")),
                    "options": build_options(row),
                    "gt_answer": gt_answer,
                    "pred_answer": None,
                    "response": f"Error: {str(e)}",
                    "is_correct": False
                }
                results.append(error_result)
                cat_total[category] += 1
                total += 1

        accuracy = correct / total if total > 0 else 0
        return_dict[gpu_id] = {
            "results": results,
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "cat_correct": dict(cat_correct),
            "cat_total": dict(cat_total),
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
            "cat_correct": {},
            "cat_total": {},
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

    df = load_dataset(args.data_path, args.split, args.num_samples)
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
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    vrca_debug_summary = []

    for gpu_id in range(actual_num_gpus):
        if gpu_id in return_dict:
            gpu_results = return_dict[gpu_id]["results"]
            all_results.extend(gpu_results)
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
                "last_query_shape": (vrca_dbg.get("last_query_shape") if isinstance(vrca_dbg, dict) else None),
                "last_cache_shape": (vrca_dbg.get("last_cache_shape") if isinstance(vrca_dbg, dict) else None),
            })

    all_results.sort(key=lambda x: str(x["idx"]))

    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0

    # Per-category accuracy
    category_accuracy = {}
    for cat in sorted(cat_total.keys()):
        c = cat_correct.get(cat, 0)
        t = cat_total.get(cat, 0)
        category_accuracy[cat] = {
            "correct": c,
            "total": t,
            "accuracy": (c / t if t > 0 else 0)
        }

    # Save results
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
            "split": args.split,
            "strict_vrca": args.strict_vrca,
            "debug_vrca": args.debug_vrca,
            "vrca_debug_summary": vrca_debug_summary,
            "results": all_results
        }, f, ensure_ascii=False, indent=2)

    # Print summary
    print("\n" + "=" * 50)
    print(f"Testing Complete!")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.data_path} (split={args.split})")
    print(f"Total Samples: {total_samples}")
    print(f"Correct: {total_correct}")
    print(f"Overall Accuracy: {overall_accuracy:.4f} ({total_correct}/{total_samples})")
    print("-" * 50)
    print("Per-category Accuracy:")
    for cat, info in category_accuracy.items():
        print(f"  {cat}: {info['accuracy']:.4f} ({info['correct']}/{info['total']})")
    print(f"GPUs Used: {actual_num_gpus}")
    if args.debug_vrca:
        total_vrca_calls = sum(x.get("vrca_calls", 0) for x in vrca_debug_summary)
        print(f"VRCA Debug: total_vrca_calls={total_vrca_calls}")
        print(f"VRCA Debug by GPU: {vrca_debug_summary}")
    print(f"Results saved to: {result_file}")
    print("=" * 50)

    return all_results, overall_accuracy, category_accuracy


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
