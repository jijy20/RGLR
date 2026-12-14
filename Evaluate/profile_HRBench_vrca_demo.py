"""
Multi-GPU HRBench A/B benchmark for direct feedback versus VRCA.

By default, 8 GPUs process 10 distinct samples each (80 samples in total).
Each sample is decoded once with direct feedback and once with VRCA.
"""

import argparse
import gc
import json
import os
import statistics
import traceback
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp

from eval_HRBench import (
    extract_answer,
    load_dataset,
    load_model_and_processor,
    prepare_input,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile direct-feedback and VRCA decoding on HRBench."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--data_path",
        type=str,
        default="/mnt/bn/toutiao-ai/junyangji/data/hr_bench_4k.parquet",
    )
    parser.add_argument("--sample_offset", type=int, default=0)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--samples_per_gpu", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max_latent_steps", type=int, default=16)
    parser.add_argument(
        "--warmup_runs",
        type=int,
        default=1,
        help="Warmup runs per mode on each GPU's first sample.",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--image_min_pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--image_max_pixels", type=int, default=16384 * 28 * 28)
    parser.add_argument(
        "--output_path",
        type=str,
        default="./hrbench_vrca_overhead_8gpu.json",
    )
    args = parser.parse_args()
    if args.sample_offset < 0:
        parser.error("--sample_offset must be non-negative")
    if args.num_gpus < 1 or args.samples_per_gpu < 1:
        parser.error("--num_gpus and --samples_per_gpu must be >= 1")
    if args.warmup_runs < 0 or args.repeats < 1:
        parser.error("--warmup_runs must be >= 0 and --repeats must be >= 1")
    return args


def clear_vrca_cache(model):
    for name in ("_vrca_image_cache", "_vrca_image_cache_mask"):
        if hasattr(model, name):
            delattr(model, name)


def build_generate_kwargs(inputs, processor, args):
    return {
        **inputs,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": processor.tokenizer.pad_token_id,
        "eos_token_id": processor.tokenizer.eos_token_id,
    }


def estimate_vrca_flops(model, measured_run):
    query_shape = measured_run.get("query_shape")
    cache_shape = measured_run.get("cache_shape")
    calls = measured_run.get("vrca_calls", 0)
    if not query_shape or not cache_shape or calls == 0:
        return None

    # Dense-operation estimate, counting one multiply-add as two FLOPs.
    t = query_shape[1]
    p = cache_shape[1]
    d = query_shape[2]
    layers = len(model.vrca.layers)
    macs_per_call = layers * ((14 * t + 2 * p) * d * d + 2 * t * p * d)
    macs_per_call += d * d
    flops_per_call = 2 * macs_per_call
    return {
        "image_cache_tokens": p,
        "approx_gflops_per_vrca_call": flops_per_call / 1e9,
        "approx_total_gflops": flops_per_call * calls / 1e9,
    }


@torch.no_grad()
def run_once(model, generate_kwargs, processor, use_vrca, vrca_stats):
    model.config.use_vrca = use_vrca
    clear_vrca_cache(model)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    calls_before = vrca_stats["vrca_calls"]
    memory_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output_ids = model.generate(**generate_kwargs)
    end.record()
    torch.cuda.synchronize()

    latency_ms = start.elapsed_time(end)
    peak_memory = torch.cuda.max_memory_allocated()
    memory_after = torch.cuda.memory_allocated()
    input_length = generate_kwargs["input_ids"].shape[1]
    generated_ids = output_ids[:, input_length:]
    generated_steps = generated_ids.shape[1]
    response = processor.tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0]

    return {
        "latency_ms": latency_ms,
        "generated_steps": generated_steps,
        "latency_per_step_ms": latency_ms / max(generated_steps, 1),
        "memory_before_generate_mib": memory_before / 1024**2,
        "peak_memory_mib": peak_memory / 1024**2,
        "incremental_peak_memory_mib": (peak_memory - memory_before) / 1024**2,
        "retained_memory_delta_mib": (memory_after - memory_before) / 1024**2,
        "vrca_calls": vrca_stats["vrca_calls"] - calls_before,
        "query_shape": vrca_stats["last_query_shape"] if use_vrca else None,
        "cache_shape": vrca_stats["last_cache_shape"] if use_vrca else None,
        "response": response,
        "pred_answer": extract_answer(response),
    }


def worker_fn(gpu_id, args, rows, return_dict):
    try:
        torch.cuda.set_device(gpu_id)
        loader_args = SimpleNamespace(
            image_min_pixels=args.image_min_pixels,
            image_max_pixels=args.image_max_pixels,
            strict_vrca=True,
            debug_vrca=True,
        )
        model, processor, vrca_stats = load_model_and_processor(
            args.model_path, loader_args, gpu_id
        )
        if vrca_stats is None:
            raise RuntimeError("VRCA debug hook was not attached.")
        model.config.max_latent_steps = args.max_latent_steps
        device = next(model.parameters()).device

        runs = {"direct_feedback": [], "vrca": []}
        sample_records = []
        for local_index, (row_offset, row) in enumerate(rows):
            sample_id = int(row["index"]) if "index" in row.index else row_offset
            ground_truth = str(row["answer"]).strip().upper()
            inputs = prepare_input(row, processor)
            inputs = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in inputs.items()
            }
            generate_kwargs = build_generate_kwargs(inputs, processor, args)

            if local_index == 0:
                for use_vrca in (False, True):
                    for _ in range(args.warmup_runs):
                        run_once(
                            model, generate_kwargs, processor, use_vrca, vrca_stats
                        )

            sample_record = {
                "gpu_id": gpu_id,
                "offset": row_offset,
                "index": sample_id,
                "question": str(row["question"]),
                "ground_truth": ground_truth,
                "category": (
                    str(row["category"])
                    if "category" in row.index
                    else "unknown"
                ),
            }
            sample_records.append(sample_record)

            for repeat in range(args.repeats):
                modes = [("direct_feedback", False), ("vrca", True)]
                if (local_index + repeat) % 2 == 1:
                    modes.reverse()
                for mode, use_vrca in modes:
                    result = run_once(
                        model, generate_kwargs, processor, use_vrca, vrca_stats
                    )
                    result.update(
                        {
                            "gpu_id": gpu_id,
                            "sample_offset": row_offset,
                            "sample_index": sample_id,
                            "ground_truth": ground_truth,
                            "is_correct": result["pred_answer"] == ground_truth,
                        }
                    )
                    result["vrca_flops_estimate"] = estimate_vrca_flops(
                        model, result
                    )
                    runs[mode].append(result)

            print(
                f"[GPU {gpu_id}] {local_index + 1}/{len(rows)} "
                f"offset={row_offset}, index={sample_id}"
            )

        vrca_params = sum(parameter.numel() for parameter in model.vrca.parameters())
        vrca_param_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.vrca.parameters()
        )
        return_dict[gpu_id] = {
            "ok": True,
            "device": torch.cuda.get_device_name(gpu_id),
            "samples": sample_records,
            "runs": runs,
            "vrca_module": {
                "parameters": vrca_params,
                "parameters_millions": vrca_params / 1e6,
                "parameter_memory_mib": vrca_param_bytes / 1024**2,
            },
        }
    except Exception as error:
        traceback.print_exc()
        return_dict[gpu_id] = {
            "ok": False,
            "error": str(error),
            "samples": [],
            "runs": {"direct_feedback": [], "vrca": []},
        }


def summarize_runs(runs):
    latency = [run["latency_ms"] for run in runs]
    latency_per_step = [run["latency_per_step_ms"] for run in runs]
    whole_peak = [run["peak_memory_mib"] for run in runs]
    incremental_peak = [run["incremental_peak_memory_mib"] for run in runs]
    extra_gflops = [
        run["vrca_flops_estimate"]["approx_total_gflops"]
        for run in runs
        if run.get("vrca_flops_estimate")
    ]
    gflops_per_call = [
        run["vrca_flops_estimate"]["approx_gflops_per_vrca_call"]
        for run in runs
        if run.get("vrca_flops_estimate")
    ]
    cache_tokens = [
        run["vrca_flops_estimate"]["image_cache_tokens"]
        for run in runs
        if run.get("vrca_flops_estimate")
    ]
    return {
        "num_measurements": len(runs),
        "accuracy": statistics.mean(run["is_correct"] for run in runs),
        "mean_latency_ms": statistics.mean(latency),
        "median_latency_ms": statistics.median(latency),
        "mean_latency_per_step_ms": statistics.mean(latency_per_step),
        "mean_generated_steps": statistics.mean(
            run["generated_steps"] for run in runs
        ),
        "mean_whole_peak_memory_mib": statistics.mean(whole_peak),
        "max_whole_peak_memory_mib": max(whole_peak),
        "mean_incremental_peak_memory_mib": statistics.mean(incremental_peak),
        "max_incremental_peak_memory_mib": max(incremental_peak),
        "mean_vrca_calls": statistics.mean(run["vrca_calls"] for run in runs),
        "mean_image_cache_tokens": (
            statistics.mean(cache_tokens) if cache_tokens else 0.0
        ),
        "mean_extra_vrca_gflops_per_call": (
            statistics.mean(gflops_per_call) if gflops_per_call else 0.0
        ),
        "mean_extra_vrca_gflops_per_sample": (
            statistics.mean(extra_gflops) if extra_gflops else 0.0
        ),
    }


def main():
    args = parse_args()
    available_gpus = torch.cuda.device_count()
    if available_gpus < args.num_gpus:
        raise RuntimeError(
            f"Requested {args.num_gpus} GPUs, but only {available_gpus} are visible."
        )

    dataset = load_dataset(args.data_path)
    total_samples = args.num_gpus * args.samples_per_gpu
    end_offset = args.sample_offset + total_samples
    if end_offset > len(dataset):
        raise IndexError(
            f"Requested rows [{args.sample_offset}, {end_offset}), "
            f"but dataset has {len(dataset)} rows."
        )

    # Materialize each row before spawning so every worker gets exactly its
    # assigned non-overlapping range.
    worker_rows = []
    for gpu_id in range(args.num_gpus):
        start = args.sample_offset + gpu_id * args.samples_per_gpu
        end = start + args.samples_per_gpu
        worker_rows.append(
            [(offset, dataset.iloc[offset]) for offset in range(start, end)]
        )
        print(f"GPU {gpu_id}: rows [{start}, {end})")

    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    for gpu_id in range(args.num_gpus):
        process = mp.Process(
            target=worker_fn,
            args=(gpu_id, args, worker_rows[gpu_id], return_dict),
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()

    failures = {
        gpu_id: return_dict.get(gpu_id, {"error": "Worker returned no result"})
        for gpu_id in range(args.num_gpus)
        if not return_dict.get(gpu_id, {}).get("ok", False)
    }
    if failures:
        raise RuntimeError(
            "One or more workers failed: "
            + "; ".join(
                f"GPU {gpu_id}: {result.get('error', 'unknown error')}"
                for gpu_id, result in failures.items()
            )
        )

    all_samples = []
    all_runs = {"direct_feedback": [], "vrca": []}
    per_gpu = []
    for gpu_id in range(args.num_gpus):
        worker_result = return_dict[gpu_id]
        all_samples.extend(worker_result["samples"])
        for mode in all_runs:
            all_runs[mode].extend(worker_result["runs"][mode])
        per_gpu.append(
            {
                "gpu_id": gpu_id,
                "device": worker_result["device"],
                "num_samples": len(worker_result["samples"]),
                "row_offsets": [
                    sample["offset"] for sample in worker_result["samples"]
                ],
            }
        )

    summaries = {
        mode: summarize_runs(mode_runs) for mode, mode_runs in all_runs.items()
    }
    direct = summaries["direct_feedback"]
    vrca = summaries["vrca"]
    module_info = return_dict[0]["vrca_module"]
    memory_comparison = {
        "direct_feedback_estimated_whole_peak_mib": (
            direct["mean_whole_peak_memory_mib"]
            - module_info["parameter_memory_mib"]
        ),
        "vrca_measured_whole_peak_mib": vrca["mean_whole_peak_memory_mib"],
    }
    overhead = {
        "latency_ms": vrca["mean_latency_ms"] - direct["mean_latency_ms"],
        "latency_percent": (
            (vrca["mean_latency_ms"] / direct["mean_latency_ms"] - 1) * 100
        ),
        "latency_per_step_percent": (
            (
                vrca["mean_latency_per_step_ms"]
                / direct["mean_latency_per_step_ms"]
                - 1
            )
            * 100
        ),
        "generation_incremental_peak_memory_mib": (
            vrca["mean_incremental_peak_memory_mib"]
            - direct["mean_incremental_peak_memory_mib"]
        ),
        "estimated_deployment_peak_memory_mib": (
            memory_comparison["vrca_measured_whole_peak_mib"]
            - memory_comparison["direct_feedback_estimated_whole_peak_mib"]
        ),
        "extra_vrca_gflops_per_sample": (
            vrca["mean_extra_vrca_gflops_per_sample"]
        ),
    }

    print("\n" + "=" * 72)
    print(f"HRBench profiling complete: {total_samples} distinct samples")
    print(
        f"Direct feedback: {direct['mean_latency_ms']:.2f} ms/sample, "
        f"{direct['mean_latency_per_step_ms']:.2f} ms/step"
    )
    print(
        f"VRCA: {vrca['mean_latency_ms']:.2f} ms/sample, "
        f"{vrca['mean_latency_per_step_ms']:.2f} ms/step"
    )
    print(
        f"Latency overhead: {overhead['latency_ms']:+.2f} ms/sample "
        f"({overhead['latency_percent']:+.2f}%)"
    )
    print(
        "Estimated deployment peak-memory overhead: "
        f"{overhead['estimated_deployment_peak_memory_mib']:+.2f} MiB"
    )
    print(
        "Mean extra VRCA compute: "
        f"{overhead['extra_vrca_gflops_per_sample']:.2f} GFLOPs/sample"
    )
    print("=" * 72)

    output = {
        "settings": {
            "model_path": args.model_path,
            "data_path": args.data_path,
            "sample_offset": args.sample_offset,
            "num_gpus": args.num_gpus,
            "samples_per_gpu": args.samples_per_gpu,
            "total_distinct_samples": total_samples,
            "warmup_runs_per_gpu": args.warmup_runs,
            "repeats": args.repeats,
            "max_new_tokens": args.max_new_tokens,
            "max_latent_steps": args.max_latent_steps,
            "dtype": "torch.bfloat16",
        },
        "per_gpu_assignment": per_gpu,
        "samples": sorted(all_samples, key=lambda item: item["offset"]),
        "runs": all_runs,
        "summary": summaries,
        "overhead": overhead,
        "vrca_module": module_info,
        "deployment_memory_comparison": memory_comparison,
        "metric_definitions": {
            "peak_memory_mib": (
                "Whole CUDA allocated-memory peak during generate. VRCA "
                "parameters remain resident in both paired A/B modes."
            ),
            "incremental_peak_memory_mib": (
                "Peak allocated memory minus memory allocated immediately "
                "before generate; this is generation-time dynamic memory."
            ),
            "estimated_deployment_peak_memory_mib": (
                "VRCA measured peak minus direct-feedback peak after subtracting "
                "the disabled but resident VRCA BF16 parameter storage."
            ),
            "extra_vrca_gflops": (
                "Analytical FLOPs of VRCA only, not total backbone FLOPs."
            ),
        },
    }
    output_path = os.path.abspath(args.output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    print(f"Detailed results saved to: {output_path}")


if __name__ == "__main__":
    main()