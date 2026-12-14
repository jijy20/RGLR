"""
Multi-GPU evaluation for testmini_text_only.parquet.

The dataset contains text-only multiple-choice geometry questions. Its `image`
column is empty, so the processor receives text only. Consequently, no visual
cache is built and VRCA cross-attention should not be invoked.

Example:
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python /mnt/bn/toutiao-ai/junyangji/code/latent/Evaluate/eval_TextOnly.py \
    --model_path /mnt/bn/toutiao-ai/junyangji/model/vrca \
    --data_path /mnt/bn/toutiao-ai/junyangji/data/testmini_text_only.parquet \
    --output_path /mnt/bn/toutiao-ai/junyangji/output/text_only \
    --num_gpus 8 \
    --prompt_type question \
    --max_new_tokens 1024
"""

import argparse
import json
import os
import re
import sys
import traceback
from collections import defaultdict

import pandas as pd
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_HRBench import load_model_and_processor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Text-only testmini evaluation (multi-GPU)."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--data_path",
        type=str,
        default="/mnt/bn/toutiao-ai/junyangji/data/testmini_text_only.parquet",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="/mnt/bn/toutiao-ai/junyangji/output/text_only",
    )
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=-1,
        help="Number of rows to evaluate; -1 evaluates all rows.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--max_latent_steps", type=int, default=16)
    parser.add_argument(
        "--prompt_type",
        choices=("cot", "direct", "question"),
        default="question",
        help="Use query_cot, query_wo, or the raw question column.",
    )
    parser.add_argument("--image_min_pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--image_max_pixels", type=int, default=16384 * 28 * 28)
    parser.add_argument(
        "--strict_vrca",
        action="store_true",
        help="Require VRCA weights to be present, even though text-only inference does not call VRCA.",
    )
    parser.add_argument(
        "--debug_vrca",
        action="store_true",
        help="Attach the VRCA call-count hook. Expected call count is zero.",
    )
    parser.add_argument("--debug_vrca_max_samples", type=int, default=2)
    return parser.parse_args()


def load_dataset(path, num_samples=-1):
    dataframe = pd.read_parquet(path)
    required = {"question", "answer"}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if num_samples > 0:
        dataframe = dataframe.head(num_samples)
    return dataframe


def get_prompt(row, prompt_type):
    column = {
        "cot": "query_cot",
        "direct": "query_wo",
        "question": "question",
    }[prompt_type]
    value = row.get(column)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        value = row["question"]
    return str(value).strip()


def prepare_text_input(row, processor, prompt_type):
    prompt = get_prompt(row, prompt_type)
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return processor(
        text=[text],
        return_tensors="pt",
        padding=True,
    )


def extract_answer(response):
    """Extract the final A/B/C/D choice, preferring explicit answer tags."""
    if not response:
        return None

    patterns = [
        r"<answer>\s*\(?([A-D])\)?\s*</answer>",
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:|-)?\s*\(?([A-D])\)?",
        r"\\boxed\{\s*([A-D])\s*\}",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, response, flags=re.IGNORECASE | re.DOTALL)
        if matches:
            return matches[-1].upper()

    # CoT prompts request the option at the end, so the last standalone letter
    # is safer than the first one mentioned during reasoning.
    matches = re.findall(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", response.upper())
    return matches[-1] if matches else None


def metadata_value(row, key):
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get(key)
        return str(value) if value is not None else "unknown"
    return "unknown"


@torch.no_grad()
def generate_response(model, inputs, processor, args):
    device = next(model.parameters()).device
    inputs = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    model.config.max_latent_steps = args.max_latent_steps
    output_ids = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )
    input_length = inputs["input_ids"].shape[1]
    generated_ids = output_ids[:, input_length:]
    return processor.tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0]


def worker_fn(gpu_id, args, dataframe, return_dict):
    try:
        torch.cuda.set_device(gpu_id)
        model, processor, vrca_debug = load_model_and_processor(
            args.model_path, args, gpu_id
        )

        results = []
        group_total = defaultdict(int)
        group_correct = defaultdict(int)
        correct = 0

        iterator = tqdm(
            dataframe.iterrows(),
            total=len(dataframe),
            desc=f"GPU {gpu_id}",
            position=gpu_id,
        )
        for local_index, (row_index, row) in enumerate(iterator):
            try:
                inputs = prepare_text_input(row, processor, args.prompt_type)
                calls_before = (
                    vrca_debug["vrca_calls"] if vrca_debug is not None else 0
                )
                response = generate_response(model, inputs, processor, args)
                calls_after = (
                    vrca_debug["vrca_calls"] if vrca_debug is not None else 0
                )

                ground_truth = str(row["answer"]).strip().upper()
                prediction = extract_answer(response)
                is_correct = prediction == ground_truth
                correct += int(is_correct)

                source = metadata_value(row, "source")
                subject = metadata_value(row, "subject")
                subfield = metadata_value(row, "subfield")
                for group in (
                    f"source::{source}",
                    f"subject::{subject}",
                    f"subfield::{subfield}",
                ):
                    group_total[group] += 1
                    group_correct[group] += int(is_correct)

                sample_index = str(row.get("sample_index", row_index))
                result = {
                    "sample_index": sample_index,
                    "problem_index": str(row.get("problem_index", "")),
                    "question": str(row["question"]),
                    "prompt_type": args.prompt_type,
                    "ground_truth": ground_truth,
                    "prediction": prediction,
                    "response": response,
                    "is_correct": is_correct,
                    "question_type": str(row.get("question_type", "")),
                    "source": source,
                    "subject": subject,
                    "subfield": subfield,
                    "vrca_calls": calls_after - calls_before,
                }
                results.append(result)

                if (
                    args.debug_vrca
                    and local_index < args.debug_vrca_max_samples
                ):
                    print(
                        f"[GPU {gpu_id}] sample={sample_index}, "
                        f"VRCA calls={result['vrca_calls']}, "
                        f"GT={ground_truth}, pred={prediction}"
                    )
            except Exception as error:
                traceback.print_exc()
                results.append(
                    {
                        "sample_index": str(row.get("sample_index", row_index)),
                        "question": str(row.get("question", "")),
                        "ground_truth": str(row.get("answer", "")).strip().upper(),
                        "prediction": None,
                        "response": f"Error: {error}",
                        "is_correct": False,
                        "error": str(error),
                        "vrca_calls": 0,
                    }
                )

        return_dict[gpu_id] = {
            "ok": True,
            "results": results,
            "correct": correct,
            "total": len(results),
            "group_total": dict(group_total),
            "group_correct": dict(group_correct),
            "vrca_calls": (
                vrca_debug["vrca_calls"] if vrca_debug is not None else 0
            ),
        }
    except Exception as error:
        traceback.print_exc()
        return_dict[gpu_id] = {
            "ok": False,
            "error": str(error),
            "results": [],
            "correct": 0,
            "total": 0,
            "group_total": {},
            "group_correct": {},
            "vrca_calls": 0,
        }


def evaluate(args):
    available_gpus = torch.cuda.device_count()
    num_gpus = min(args.num_gpus, available_gpus)
    if num_gpus < 1:
        raise RuntimeError("No CUDA GPU is available.")

    dataframe = load_dataset(args.data_path, args.num_samples)
    if len(dataframe) == 0:
        raise ValueError("The dataset is empty.")

    num_gpus = min(num_gpus, len(dataframe))
    chunk_size = (len(dataframe) + num_gpus - 1) // num_gpus
    splits = [
        dataframe.iloc[start : min(start + chunk_size, len(dataframe))]
        for start in range(0, len(dataframe), chunk_size)
    ]

    print(
        f"Loaded {len(dataframe)} text-only samples; "
        f"using {len(splits)} GPUs with split sizes {[len(x) for x in splits]}"
    )

    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    for gpu_id, split in enumerate(splits):
        process = mp.Process(
            target=worker_fn,
            args=(gpu_id, args, split, return_dict),
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()

    failed = {
        gpu_id: return_dict.get(gpu_id, {"error": "No worker result"})
        for gpu_id in range(len(splits))
        if not return_dict.get(gpu_id, {}).get("ok", False)
    }
    if failed:
        messages = [
            f"GPU {gpu_id}: {result.get('error', 'unknown error')}"
            for gpu_id, result in failed.items()
        ]
        raise RuntimeError("Worker failure: " + "; ".join(messages))

    all_results = []
    total = 0
    correct = 0
    total_vrca_calls = 0
    group_total = defaultdict(int)
    group_correct = defaultdict(int)
    for gpu_id in range(len(splits)):
        worker_result = return_dict[gpu_id]
        all_results.extend(worker_result["results"])
        total += worker_result["total"]
        correct += worker_result["correct"]
        total_vrca_calls += worker_result["vrca_calls"]
        for key, value in worker_result["group_total"].items():
            group_total[key] += value
        for key, value in worker_result["group_correct"].items():
            group_correct[key] += value

    all_results.sort(
        key=lambda item: (
            0,
            int(item["sample_index"]),
        )
        if str(item["sample_index"]).isdigit()
        else (1, str(item["sample_index"]))
    )
    group_accuracy = {
        key: {
            "correct": group_correct[key],
            "total": value,
            "accuracy": group_correct[key] / value if value else 0.0,
        }
        for key, value in sorted(group_total.items())
    }
    accuracy = correct / total if total else 0.0

    os.makedirs(args.output_path, exist_ok=True)
    result_path = os.path.join(args.output_path, "eval_results.json")
    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "model_path": args.model_path,
                "data_path": args.data_path,
                "prompt_type": args.prompt_type,
                "num_gpus": len(splits),
                "total": total,
                "correct": correct,
                "accuracy": accuracy,
                "total_vrca_calls": total_vrca_calls,
                "group_accuracy": group_accuracy,
                "results": all_results,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 72)
    print(f"Text-only evaluation complete: {correct}/{total} = {accuracy:.4f}")
    print(f"Prompt type: {args.prompt_type}")
    print(f"Total VRCA calls: {total_vrca_calls} (expected: 0)")
    for key, value in group_accuracy.items():
        print(
            f"{key}: {value['accuracy']:.4f} "
            f"({value['correct']}/{value['total']})"
        )
    print(f"Results saved to: {result_path}")
    print("=" * 72)


if __name__ == "__main__":
    evaluate(parse_args())