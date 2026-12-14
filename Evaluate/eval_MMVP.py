"""
MMVP Benchmark evaluation script with multi-GPU parallel inference.
Each GPU loads a full copy of the model (including the ViLaR/VRCA submodule);
the dataset is evenly split across GPUs for parallel processing.
"""

import os
import sys
import csv
import argparse
import re
import json
from io import BytesIO
from tqdm import tqdm
from collections import Counter

import torch
import torch.multiprocessing as mp
import pandas as pd
from PIL import Image
from transformers import AutoProcessor, AutoConfig

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "SFT"))

from src.model.canvas import Canvas
from src.train.monkey_patch_forward_canvas import replace_qwen2_5_with_canvas_forward
from src.constants import CANVAS_TOKEN, CANVAS_START_TOKEN, CANVAS_END_TOKEN


# Default checkpoint of the newly trained ViLaR/VRCA model.
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "SFT", "vilar",
    "vrca2_qwengt_canvas16_mse_cos_7B_lr1e-5_bsz128_maxImgToken4096",
    "checkpoint-400",
)


def _load_submodule_weights(module, model_path, prefix):
    """
    Load weights for a submodule (e.g. VRCA) from a checkpoint directory.

    The submodule is not part of the base Canvas class, so its weights are
    skipped as "unexpected" during Canvas.from_pretrained. We extract the
    `prefix`-keyed tensors from the shard files and load them here.
    """
    import glob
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
    parser = argparse.ArgumentParser(description="MMVP Benchmark Evaluation Script (Multi-GPU)")
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained HyLar/ViLaR model checkpoint"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="/group/40061/junyangji/latent/benchmark/MMVP/Questions.csv",
        help="Path to the MMVP Questions.csv file"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default="/group/40061/junyangji/latent/benchmark/MMVP/MMVP Images",
        help="Directory containing MMVP images"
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
        default=2048,
        help="Maximum number of new tokens to generate"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for inference (currently only supports 1)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use for inference"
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
    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "eval_results", "MMVP"
        )
        print(f"Warning: --output_path not specified, using default: {args.output_path}")

    return args


def load_model_and_processor(model_path: str, args, gpu_id: int):
    """Load the model and processor onto the specified GPU."""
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


def load_dataset(data_path: str, image_dir: str, num_samples: int = -1):
    """Load MMVP dataset from CSV file."""
    print(f"Loading dataset from: {data_path}")
    print(f"Image directory: {image_dir}")
    
    df = pd.read_csv(data_path)
    
    if num_samples > 0:
        df = df.head(num_samples)
    
    print(f"Loaded {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    return df, image_dir


def prepare_input(row, processor, image_dir: str):
    """Prepare model inputs for MMVP format."""
    # Get image path
    index = row["Index"]
    image_path = os.path.join(image_dir, f"{index}.jpg")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = Image.open(image_path).convert("RGB")
    
    # Get question and options
    question = row["Question"]
    options = row["Options"]
    
    # Construct prompt: the model should choose between (a) and (b)
    prompt = f"{question}\n{options}\n\n"
    sysprompt = "You are a helpful multimodal assistant. You are required to answer the question based on the image provided."
    content = [
        {"type": "text", "text": sysprompt},
        {"type": "image"},
        {"type": "text", "text": prompt}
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


def normalize_choice(text) -> str:
    """Normalize an option string like '(A)', 'a', ' A ' to a single letter 'A'/'B'."""
    if text is None:
        return ""
    m = re.search(r'[ab]', str(text).lower())
    return m.group(0).upper() if m else ""


def extract_answer(response: str):
    """Extract the choice (A or B) from the model's response.

    Priority:
      1. Content inside <answer>...</answer>
      2. Content inside \\boxed{...}
      3. Explicit (a)/(b)
      4. 'answer: a' patterns
      5. bare a/b token
    Returns 'A'/'B' or None.
    """
    if not response:
        return None
    resp = response.strip()
    resp_lower = resp.lower()

    # 1. <answer>...</answer>
    m = re.search(r'<answer>(.*?)</answer>', resp_lower, flags=re.DOTALL)
    if m:
        c = normalize_choice(m.group(1))
        if c:
            return c

    # 2. \boxed{...}
    m = re.search(r'\\boxed\{(.*?)\}', resp_lower, flags=re.DOTALL)
    if m:
        c = normalize_choice(m.group(1))
        if c:
            return c

    # 3. Direct (a) or (b)
    m = re.search(r'\(([ab])\)', resp_lower)
    if m:
        return m.group(1).upper()

    # 4. "answer: (a)" or similar
    m = re.search(r'answer\s*[:：]?\s*\(?([ab])\)?', resp_lower)
    if m:
        return m.group(1).upper()

    # 5. bare a/b token
    m = re.search(r'\b([ab])\b', resp_lower)
    if m:
        return m.group(1).upper()

    return None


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
        temperature=None,
        top_p=None,
        top_k=None,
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


def worker_fn(gpu_id, args, df_subset, image_dir, return_dict):
    """
    Worker function for a single GPU.
    Loads the model on the assigned GPU and processes a data subset.
    """
    try:
        torch.cuda.set_device(gpu_id)
        
        model, processor, vrca_debug = load_model_and_processor(args.model_path, args, gpu_id)

        results = []
        correct = 0
        total = 0

        desc = f"GPU {gpu_id}"
        for local_i, (_, row) in enumerate(tqdm(df_subset.iterrows(), total=len(df_subset), desc=desc, position=gpu_id)):
            try:
                inputs = prepare_input(row, processor, image_dir)

                prev_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None
                response = generate_response(model, inputs, processor, args.max_new_tokens, args.max_latent_steps)
                post_vrca_calls = vrca_debug["vrca_calls"] if vrca_debug is not None else None
                
                # Get ground truth (normalized to single letter, e.g. '(A)' -> 'A')
                gt_raw = str(row["Correct Answer"]).strip()
                gt_answer = normalize_choice(gt_raw)

                # Extract predicted answer (already normalized to 'A'/'B')
                pred_answer = extract_answer(response)

                # Check if correct
                is_correct = bool(pred_answer) and (pred_answer == gt_answer)
                if is_correct:
                    correct += 1
                total += 1
                
                result = {
                    "idx": int(row["Index"]),
                    "question": row["Question"],
                    "options": row["Options"],
                    "gt_answer": gt_answer,
                    "gt_raw": gt_raw,
                    "pred_answer": pred_answer,
                    "response": response,
                    "is_correct": is_correct
                }
                results.append(result)
                
                if vrca_debug is not None and local_i < args.debug_vrca_max_samples:
                    step_calls = (post_vrca_calls - prev_vrca_calls) if (prev_vrca_calls is not None and post_vrca_calls is not None) else None
                    print(
                        f"[GPU {gpu_id}] VRCA debug | sample={row['Index']} | "
                        f"delta_calls={step_calls} | total_calls={vrca_debug['vrca_calls']} | "
                        f"last_query_shape={vrca_debug['last_query_shape']} | "
                        f"last_cache_shape={vrca_debug['last_cache_shape']}"
                    )

                print(f"\n[GPU {gpu_id}] Sample {row['Index']} | GT: {gt_answer} | Pred: {pred_answer} | Correct: {is_correct} | Progress: {total}/{len(df_subset)}")
                
            except Exception as e:
                print(f"[GPU {gpu_id}] Error processing sample {row['Index']}: {str(e)}")
                import traceback
                traceback.print_exc()
                error_result = {
                    "idx": int(row["Index"]),
                    "question": row["Question"],
                    "options": row["Options"],
                    "gt_answer": normalize_choice(row["Correct Answer"]),
                    "gt_raw": str(row["Correct Answer"]).strip(),
                    "pred_answer": None,
                    "response": f"Error: {str(e)}",
                    "is_correct": False
                }
                results.append(error_result)
                total += 1
        
        accuracy = correct / total if total > 0 else 0
        return_dict[gpu_id] = {
            "results": results,
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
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
    
    df, image_dir = load_dataset(args.data_path, args.image_dir, args.num_samples)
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
    
    # Start multi-GPU processing
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    return_dict = manager.dict()
    
    processes = []
    for gpu_id in range(actual_num_gpus):
        p = mp.Process(
            target=worker_fn,
            args=(gpu_id, args, df_splits[gpu_id], image_dir, return_dict)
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
    vrca_debug_summary = []

    for gpu_id in range(actual_num_gpus):
        if gpu_id in return_dict:
            worker_out = return_dict[gpu_id]
            gpu_results = worker_out["results"]
            all_results.extend(gpu_results)
            total_correct += worker_out["correct"]
            total_samples += worker_out["total"]

            vrca_dbg = worker_out.get("vrca_debug")
            vrca_debug_summary.append({
                "gpu_id": gpu_id,
                "vrca_loaded_tensors": worker_out.get("vrca_loaded_tensors", 0),
                "vrca_calls": (vrca_dbg.get("vrca_calls", 0) if isinstance(vrca_dbg, dict) else 0),
                "last_query_shape": (vrca_dbg.get("last_query_shape") if isinstance(vrca_dbg, dict) else None),
                "last_cache_shape": (vrca_dbg.get("last_cache_shape") if isinstance(vrca_dbg, dict) else None),
            })
    
    all_results.sort(key=lambda x: x["idx"])
    
    # Calculate overall accuracy
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0
    
    # Save results
    result_file = os.path.join(args.output_path, "eval_results.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump({
            "total": total_samples,
            "correct": total_correct,
            "accuracy": overall_accuracy,
            "num_gpus": actual_num_gpus,
            "model_path": args.model_path,
            "data_path": args.data_path,
            "strict_vrca": args.strict_vrca,
            "debug_vrca": args.debug_vrca,
            "vrca_debug_summary": vrca_debug_summary,
            "results": all_results
        }, f, ensure_ascii=False, indent=2)
    
    # Print summary
    print("\n" + "=" * 50)
    print(f"Testing Complete!")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.data_path}")
    print(f"Total Samples: {total_samples}")
    print(f"Correct: {total_correct}")
    print(f"Accuracy: {overall_accuracy:.4f} ({total_correct}/{total_samples})")
    print(f"GPUs Used: {actual_num_gpus}")
    if args.debug_vrca:
        total_vrca_calls = sum(x.get("vrca_calls", 0) for x in vrca_debug_summary)
        print(f"VRCA Debug: total_vrca_calls={total_vrca_calls}")
        print(f"VRCA Debug by GPU: {vrca_debug_summary}")
    print(f"Results saved to: {result_file}")
    print("=" * 50)
    
    return all_results, overall_accuracy


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
